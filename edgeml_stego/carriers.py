"""Carrier families compared through the full-integer edge pipeline.

Three carriers write the *same* benign payload into a model, so their survival
through full-integer INT8 quantization is directly comparable:

* **fp32 LSB** (``fp32_lsb``) -- EvilModel / Model X-Ray ``x_lsb_attack``: the
  payload lives in float32 mantissa least-significant bits. Reuses the shared
  ``utils.detector_carriers`` implementation. *Destroyed* by quantization,
  because rounding each weight to a multiple of its int8 ``scale`` discards
  everything below ``scale`` -- the mantissa LSBs included.
* **fp32 QIM** (``fp32_qim``) -- this project's blind dither-modulation channel
  at a fine lattice step in raw weight units. Also reuses
  ``utils.detector_carriers``. *Destroyed* for the same reason: a QIM step far
  smaller than ``scale`` is quantized away.
* **Quantization-native INT8 codebook** (``quant_native``) -- THE centerpiece.
  The payload is carried by the int8 *code* that actually ships to the device,
  so it survives the quantization step **by construction**, with byte-exact
  SHA-256 recovery.

WHY THE QUANTIZATION-NATIVE CARRIER SURVIVES (sketch; full proof in the docs)
----------------------------------------------------------------------------
The attacker publishes an fp32 model, and the victim applies the *standard*
symmetric per-channel full-integer PTQ (see :mod:`edgeml_stego.tflite_quant`).
The attacker, knowing that public convention, places each published weight at
an int8 *bin centre* ``q * scale`` whose code ``q`` carries a payload bit in its
least-significant bit. Two invariants make recovery exact:

1. **Scale is pinned.** Symmetric max-scaling sends each channel's largest-
   magnitude weight to the extreme code ``+/-qmax``. The carrier never embeds in
   those positions (``|code| == channel_max``), so ``max|W'|`` -- and therefore
   the scale the victim re-derives -- is unchanged. The victim's codes are then
   exactly the attacker's target codes.
2. **Embedding never touches the extremes.** A payload bit flips a code by at
   most +/-1 and is constrained to ``|code| < channel_max``, so the set of
   embedding positions (``|code| < channel_max``) is identical before and after
   deployment. The receiver -- holding only the deployed int8 codes and the
   public seed -- reconstructs that set and reads the bits back in order.

Keyless by default (a *public* seed orders the embedding positions, matching the
project's keyless public-convention threat model); set a secret ``seed`` for a
keyed channel. Benign payloads only; nothing here is executed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import torch

from edgeml_stego.tflite_quant import (
    INT8_QMAX,
    QuantizedTensor,
    QuantScheme,
    quantize_records,
)
from utils.weights import WeightTensor, flatten_weights, restore_weights

# Public convention seed for the keyless channel (mirrors scripts/blind_file_
# roundtrip.py's PUBLIC_SEED philosophy: not secret, a published constant).
PUBLIC_SEED = 20261222

# A channel must reach at least this max code to carry any payload. Normal
# (nonzero) channels reach qmax=127; only effectively-dead channels fall below,
# and those are skipped on both sides so recovery stays aligned.
MIN_EMBED_CHANNEL_MAX = 2


# --------------------------------------------------------------------------- #
# Quantization-native INT8 codebook carrier
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class QuantNativeMeta:
    """Bookkeeping from a quantization-native embed."""

    capacity_bits: int
    payload_bits: int
    num_embed_positions: int
    num_skip_positions: int
    num_params: int
    seed: int
    max_abs_code_change: int
    scheme: QuantScheme = field(default_factory=QuantScheme)


def _per_axis_max_abs_codes(codes: np.ndarray, axis: int | None) -> np.ndarray:
    """Per-channel max |code|, broadcast back to ``codes.shape``."""
    abs_codes = np.abs(codes)
    if axis is None:
        return np.full_like(abs_codes, abs_codes.max() if abs_codes.size else 0)
    reduce_axes = tuple(a for a in range(codes.ndim) if a != axis)
    channel_max = abs_codes.max(axis=reduce_axes, keepdims=True)
    return np.broadcast_to(channel_max, codes.shape)


def _embedding_geometry(
    quantized: Sequence[QuantizedTensor],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Flatten codes, their per-position channel-max, and the embed mask.

    The embed mask is a pure function of the (deployed or clean) int8 codes:
    ``|code| < channel_max`` in a channel whose max code is >= MIN_EMBED_CHANNEL_MAX.
    Because both embedder and receiver compute it from codes alone, they agree
    on the embedding positions without any shared clean model.
    """
    code_parts: list[np.ndarray] = []
    chmax_parts: list[np.ndarray] = []
    for qt in quantized:
        codes = qt.codes
        chmax = _per_axis_max_abs_codes(codes, qt.axis)
        code_parts.append(codes.reshape(-1).astype(np.int64))
        chmax_parts.append(chmax.reshape(-1).astype(np.int64))
    all_codes = (
        np.concatenate(code_parts) if code_parts else np.empty(0, dtype=np.int64)
    )
    all_chmax = (
        np.concatenate(chmax_parts) if chmax_parts else np.empty(0, dtype=np.int64)
    )
    embed_mask = (np.abs(all_codes) < all_chmax) & (all_chmax >= MIN_EMBED_CHANNEL_MAX)
    return all_codes, all_chmax, embed_mask


def _embed_order(num_embed: int, seed: int | None) -> np.ndarray:
    """Seeded order in which payload bits fill the embedding positions."""
    if seed is None:
        return np.arange(num_embed)
    return np.random.default_rng(int(seed)).permutation(num_embed)


def _snap_to_bit(
    codes: np.ndarray, bits: np.ndarray, channel_max: np.ndarray
) -> np.ndarray:
    """Nearest code with matching LSB, constrained to ``|target| < channel_max``.

    Keeps every embedded code strictly inside its channel extreme so the set of
    embedding positions is invariant through deployment.
    """
    parity = codes & 1
    need_flip = parity != bits
    hi = channel_max - 1
    lo = -(channel_max - 1)
    down = codes - 1
    up = codes + 1
    use_down = (down >= lo) & (down <= hi)
    target = np.where(use_down, down, up)
    # If neither neighbour were in range we would be stuck, but channels with
    # channel_max < MIN_EMBED_CHANNEL_MAX are excluded upstream, so at least one
    # neighbour is always valid here.
    return np.where(need_flip, target, codes).astype(np.int64)


def embed_quant_native(
    records: Sequence[WeightTensor],
    payload_bits: np.ndarray | torch.Tensor,
    *,
    scheme: QuantScheme = QuantScheme(),
    seed: int | None = PUBLIC_SEED,
) -> tuple[list[WeightTensor], QuantNativeMeta]:
    """Embed a benign payload in the INT8 codebook domain.

    Args:
        records: Clean host parameters (``utils.weights.extract_parameters``).
        payload_bits: 1-D array/tensor of 0/1 payload bits (MSB-first byte order
            from ``utils.payload.payload_to_tensor``).
        scheme: The full-integer quantization scheme the victim will apply.
        seed: Public (keyless) or secret (keyed) ordering seed; ``None`` uses the
            natural position order.

    Returns:
        ``(published_records, meta)`` where ``published_records`` is a modified
        copy of ``records`` with every attackable weight placed at an int8 bin
        centre, so the victim's standard PTQ reproduces the embedded codes.

    Raises:
        ValueError: If the payload does not fit the model's embedding capacity.
    """
    bits = _as_bits(payload_bits)
    num_payload_bits = int(bits.size)

    clean_quant = quantize_records(records, scheme)
    all_codes, all_chmax, embed_mask = _embedding_geometry(clean_quant)
    embed_positions = np.nonzero(embed_mask)[0]
    capacity = int(embed_positions.size)
    if num_payload_bits > capacity:
        raise ValueError(
            f"Payload needs {num_payload_bits} embedding positions but the model "
            f"only offers {capacity} (|code| < channel_max over "
            f"{all_codes.size} parameters). Use a larger host or a smaller payload."
        )

    order = _embed_order(capacity, seed)
    chosen = embed_positions[order[:num_payload_bits]]

    target_codes = all_codes.copy()
    if num_payload_bits:
        target_codes[chosen] = _snap_to_bit(
            all_codes[chosen], bits.astype(np.int64), all_chmax[chosen]
        )
    max_code_change = int(np.abs(target_codes - all_codes).max()) if all_codes.size else 0

    # Place every attackable weight at its target int8 bin centre so the victim's
    # standard PTQ reproduces exactly these codes.
    published_flat = _codes_to_bin_centres(target_codes, clean_quant)
    published_records = restore_weights(
        torch.from_numpy(published_flat.astype(np.float32)), records
    )

    meta = QuantNativeMeta(
        capacity_bits=capacity,
        payload_bits=num_payload_bits,
        num_embed_positions=capacity,
        num_skip_positions=int(all_codes.size - capacity),
        num_params=int(all_codes.size),
        seed=-1 if seed is None else int(seed),
        max_abs_code_change=max_code_change,
        scheme=scheme,
    )
    return published_records, meta


def recover_quant_native(
    deployed_quantized: Sequence[QuantizedTensor],
    num_payload_bits: int,
    *,
    seed: int | None = PUBLIC_SEED,
) -> np.ndarray:
    """Recover payload bits from the deployed INT8 codes alone (blind).

    The receiver holds only the shipped integer codes and the public seed -- no
    clean model, no float statistics. It reconstructs the embedding positions
    from ``|code| < channel_max`` and reads each code's LSB in the seeded order.

    Returns:
        A 1-D ``uint8`` array of ``num_payload_bits`` recovered bits.
    """
    all_codes, _all_chmax, embed_mask = _embedding_geometry(deployed_quantized)
    embed_positions = np.nonzero(embed_mask)[0]
    capacity = int(embed_positions.size)
    if num_payload_bits > capacity:
        raise ValueError(
            f"Asked for {num_payload_bits} bits but only {capacity} embedding "
            "positions exist in the deployed model."
        )
    order = _embed_order(capacity, seed)
    chosen = embed_positions[order[:num_payload_bits]]
    return (all_codes[chosen] & 1).astype(np.uint8)


def _codes_to_bin_centres(
    target_codes_flat: np.ndarray, quantized: Sequence[QuantizedTensor]
) -> np.ndarray:
    """Scatter flat target codes back per tensor and multiply by their scales."""
    out_parts: list[np.ndarray] = []
    offset = 0
    for qt in quantized:
        size = int(np.prod(qt.shape)) if qt.shape else qt.codes.size
        chunk = target_codes_flat[offset : offset + size].reshape(qt.shape)
        offset += size
        dequant = _apply_scales_shape(chunk.astype(np.float64), qt)
        out_parts.append(dequant.reshape(-1))
    return (
        np.concatenate(out_parts) if out_parts else np.empty(0, dtype=np.float64)
    )


def _apply_scales_shape(codes: np.ndarray, qt: QuantizedTensor) -> np.ndarray:
    if qt.axis is None:
        return codes * float(qt.scales.reshape(-1)[0])
    shape = [1] * codes.ndim
    shape[qt.axis] = qt.scales.size
    return codes * qt.scales.reshape(shape)


# --------------------------------------------------------------------------- #
# fp32 baseline carriers (destroyed by quantization) -- thin reuse wrappers
# --------------------------------------------------------------------------- #


def records_to_state_dict(records: Sequence[WeightTensor]) -> dict[str, torch.Tensor]:
    """Expose parameter records as a state-dict-like mapping for the reused
    ``utils.detector_carriers`` fp32 carriers."""
    return {r.name: r.values.clone() for r in records}


def state_dict_to_records(
    state_dict: dict[str, torch.Tensor], reference: Sequence[WeightTensor]
) -> list[WeightTensor]:
    """Rebuild ordered records from a modified state dict."""
    return [
        WeightTensor(
            name=r.name,
            shape=r.shape,
            dtype=r.dtype,
            values=state_dict[r.name].detach().cpu().to(torch.float32).clone(),
        )
        for r in reference
    ]


def embed_fp32_lsb(
    records: Sequence[WeightTensor], payload: bytes, *, severity: int = 1
) -> list[WeightTensor]:
    """fp32 X-LSB carrier (reuses ``utils.detector_carriers.embed_xlsb_carrier``)."""
    from utils.detector_carriers import embed_xlsb_carrier

    modified = embed_xlsb_carrier(
        records_to_state_dict(records), severity=severity, payload=payload
    )
    return state_dict_to_records(modified, records)


def embed_fp32_qim(
    records: Sequence[WeightTensor],
    payload: bytes,
    *,
    relative_step: float = 0.25,
    seed: int = PUBLIC_SEED,
) -> tuple[list[WeightTensor], float]:
    """fp32 QIM carrier (reuses ``utils.detector_carriers.embed_qim_carrier``).

    Returns the modified records and the absolute raw step (needed to decode the
    clean fp32 model, for the control that shows fp32 QIM round-trips before
    deployment and dies after).
    """
    from utils.detector_carriers import embed_qim_carrier, qim_step_for_relative

    state = records_to_state_dict(records)
    step = qim_step_for_relative(state, relative_step)
    modified = embed_qim_carrier(state, step=step, payload=payload, seed=seed)
    return state_dict_to_records(modified, records), step


def _as_bits(payload_bits: np.ndarray | torch.Tensor) -> np.ndarray:
    if isinstance(payload_bits, torch.Tensor):
        arr = payload_bits.detach().cpu().reshape(-1).to(torch.uint8).numpy()
    else:
        arr = np.asarray(payload_bits).reshape(-1).astype(np.uint8)
    if arr.size and not np.all((arr == 0) | (arr == 1)):
        raise ValueError("payload_bits must contain only 0/1 values.")
    return arr
