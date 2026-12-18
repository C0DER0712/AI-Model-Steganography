"""Comparable weight-steganography carriers for the SRNet evasion study.

Two carrier families write a benign payload into the *same* set of float32
parameters of a clean checkpoint, so their Grayscale-Fourpart (GF) images are
directly comparable as detector input:

* **X-LSB (EvilModel / Model X-Ray ``x_lsb_attack``).** Replaces the ``X``
  least-significant mantissa bits of every parameter with payload bits. This
  is the published baseline carrier. Implemented in
  :func:`utils.detector_data.embed_lsb_payload_bytes`; re-exported here as
  :func:`embed_xlsb_carrier` for a uniform interface.

* **QIM (dither-modulation, this project's blind channel).** Snaps every
  parameter onto one of two interleaved dithered lattices chosen by its
  payload bit, in **raw weight units** with a public absolute step and dither
  seed (Kerckhoffs: keyless by default). The receiver reads the bit from the
  modified weights alone — no clean model, no per-model statistics — so it is
  a true blind channel. See :mod:`models.qim` for the pipeline's learned-gate
  version; this module is the fixed-strength, state-dict-level carrier used
  for detector comparison and exact-recovery proofs.

Both carriers tile the payload across all attackable parameters (one payload
bit per parameter for QIM; ``X`` bits per parameter for X-LSB), matching the
paper's "fill the whole cover" procedure, so the two methods share a
perturbation footprint that the study compares along a measured
mean-absolute-change axis.

No malware is created, transformed, or executed. Payloads are benign byte
sequences supplied by the caller.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import torch

from models.qim import lattice_dither
from utils.detector_data import _is_parameter_tensor, embed_lsb_payload_bytes

__all__ = [
    "embed_xlsb_carrier",
    "attackable_flat_weights",
    "qim_step_for_relative",
    "embed_qim_carrier",
    "decode_qim_carrier",
    "perturbation_stats",
]


# --------------------------------------------------------------------------- #
# X-LSB carrier (thin alias for a uniform interface)
# --------------------------------------------------------------------------- #


def embed_xlsb_carrier(
    state_dict: Mapping[str, Any],
    *,
    severity: int,
    payload: bytes | bytearray | memoryview,
) -> dict[str, Any]:
    """EvilModel-style X-LSB carrier (see :func:`embed_lsb_payload_bytes`)."""
    return embed_lsb_payload_bytes(state_dict, severity=severity, payload=payload)


# --------------------------------------------------------------------------- #
# Shared helpers
# --------------------------------------------------------------------------- #


def _attackable_names(state_dict: Mapping[str, Any]) -> list[str]:
    names = [n for n, v in state_dict.items() if _is_parameter_tensor(n, v)]
    if not names:
        raise ValueError("Checkpoint has no floating-point parameter tensors")
    return names


def attackable_flat_weights(state_dict: Mapping[str, Any]) -> np.ndarray:
    """Flatten the attackable float32 parameters in state-dict order."""
    names = _attackable_names(state_dict)
    parts = [
        state_dict[n].detach().cpu().float().contiguous().numpy().reshape(-1)
        for n in names
    ]
    return np.concatenate(parts).astype(np.float32, copy=False)


def qim_step_for_relative(state_dict: Mapping[str, Any], relative: float) -> float:
    """Pick a raw QIM step as ``relative`` times the attackable-weight std.

    A convenience for choosing a perturbation strength that is comparable
    across models of different weight scales. ``relative = 0.5`` makes the
    maximum per-weight change (``step / 2``) about a quarter of the weight std.
    """
    if relative <= 0:
        raise ValueError("relative must be positive")
    flat = attackable_flat_weights(state_dict)
    std = float(np.std(flat.astype(np.float64)))
    return max(std, 1e-12) * float(relative)


# --------------------------------------------------------------------------- #
# QIM carrier
# --------------------------------------------------------------------------- #


def embed_qim_carrier(
    state_dict: Mapping[str, Any],
    *,
    step: float,
    payload: bytes | bytearray | memoryview,
    seed: int,
) -> dict[str, Any]:
    """Return a copy with a benign payload embedded by fixed-strength QIM.

    Every attackable parameter carries one payload bit (the payload is tiled
    across all parameters). Each weight is snapped onto the bit-selected
    dithered lattice in raw units::

        offset  = dither[i] + bit[i] * (step / 2)
        w'[i]   = offset + step * round((w[i] - offset) / step)

    Decoding (:func:`decode_qim_carrier`) needs only ``step`` and ``seed``.

    Args:
        state_dict: Clean source checkpoint.
        step: Absolute lattice step in raw weight units (``> 0``).
        payload: Benign payload bytes (tiled to fill all parameters).
        seed: Public (keyless) or secret (keyed) dither seed.

    Returns:
        A modified state dict with the same keys, shapes and dtypes.
    """
    if step <= 0:
        raise ValueError("step must be positive")
    payload = bytes(payload)
    if len(payload) < 1:
        raise ValueError("payload must be at least one byte")

    result = dict(state_dict)
    names = _attackable_names(state_dict)
    flat_parts = [
        state_dict[n].detach().cpu().float().contiguous().numpy().reshape(-1)
        for n in names
    ]
    lengths = [p.size for p in flat_parts]
    flat = np.concatenate(flat_parts).astype(np.float64, copy=False)
    if not np.isfinite(flat).all():
        raise ValueError("Checkpoint parameters contain NaN/Inf; refusing QIM embed")

    n = flat.size
    dither = lattice_dither(n, float(step), int(seed)).numpy().astype(np.float64)

    payload_bits = np.unpackbits(
        np.frombuffer(payload, dtype=np.uint8), bitorder="big"
    ).astype(np.float64)
    bit = payload_bits[np.arange(n) % payload_bits.size]

    offset = dither + bit * (step / 2.0)
    modified = offset + step * np.round((flat - offset) / step)
    modified = modified.astype(np.float32, copy=False)

    out_offset = 0
    for name, length in zip(names, lengths):
        original = state_dict[name]
        chunk = modified[out_offset:out_offset + length]
        restored = torch.from_numpy(chunk.reshape(tuple(original.shape)).copy())
        result[name] = restored.to(dtype=original.dtype)
        out_offset += length
    return result


def decode_qim_carrier(
    state_dict: Mapping[str, Any],
    *,
    step: float,
    seed: int,
    num_payload_bytes: int,
) -> bytes:
    """Blind-decode the tiled payload from a QIM carrier's modified weights.

    Uses only the public ``step`` and ``seed``; the clean model is never
    needed. Each payload bit is recovered by a sign vote of ``-cos(phase)``
    over every parameter that carried that bit (all tiled repeats), which is
    robust to the handful of parameters pushed across a lattice cell by FP32
    rounding.

    Args:
        state_dict: Modified (carrier) checkpoint.
        step: The public absolute lattice step used at embedding.
        seed: The public/secret dither seed used at embedding.
        num_payload_bytes: Length of the original payload to recover.

    Returns:
        The recovered payload bytes (length ``num_payload_bytes``).
    """
    if step <= 0:
        raise ValueError("step must be positive")
    if num_payload_bytes < 1:
        raise ValueError("num_payload_bytes must be positive")

    flat = attackable_flat_weights(state_dict).astype(np.float64)
    n = flat.size
    dither = lattice_dither(n, float(step), int(seed)).numpy().astype(np.float64)

    phase = (2.0 * np.pi / step) * (flat - dither)
    score = -np.cos(phase)  # > 0 => bit 1, < 0 => bit 0

    num_bits = num_payload_bytes * 8
    idx = np.arange(n) % num_bits
    vote = np.zeros(num_bits, dtype=np.float64)
    np.add.at(vote, idx, score)
    bits = (vote > 0.0).astype(np.uint8)
    return np.packbits(bits, bitorder="big").tobytes()


# --------------------------------------------------------------------------- #
# Perturbation accounting (the matched-strength axis for the evasion study)
# --------------------------------------------------------------------------- #


def perturbation_stats(
    clean: Mapping[str, Any], modified: Mapping[str, Any]
) -> dict[str, float]:
    """Mean/max absolute parameter change over the attackable set.

    Both carriers are compared along ``mean_abs_change`` so the evasion delta
    is read at a matched perturbation budget rather than at a nominal,
    method-specific strength knob.
    """
    a = attackable_flat_weights(clean).astype(np.float64)
    b = attackable_flat_weights(modified).astype(np.float64)
    if a.size != b.size:
        raise ValueError("clean and modified have different attackable sizes")
    diff = np.abs(a - b)
    # Relative change is only meaningful for weights that are not ~0 (a model
    # has many near-zero parameters whose relative change is unboundedly large
    # and uninformative), so report the median over sizeable weights.
    scale = max(float(np.std(a)), 1e-12)
    sizeable = np.abs(a) > 0.01 * scale
    if sizeable.any():
        median_rel = float(np.median(diff[sizeable] / np.abs(a[sizeable])))
    else:
        median_rel = float("nan")
    return {
        "mean_abs_change": float(diff.mean()),
        "max_abs_change": float(diff.max()),
        "l2_change": float(np.sqrt((diff ** 2).sum())),
        "median_relative_change": median_rel,
        "num_params_changed": int((diff > 0).sum()),
        "num_params": int(a.size),
    }
