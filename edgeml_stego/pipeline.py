"""The measurement spine: attack -> publish(fp32) -> victim full-integer
quantize -> recover, scored by byte-exact SHA-256 survival.

This extends the NeuPerm survival question (arXiv:2510.20367) to the real
full-integer TFLite edge pipeline and TinyML scale. For each carrier it reports
two recoveries at a *matched* per-weight distortion:

* **clean** -- decode from the attacker's published fp32 model (the control:
  every carrier round-trips before deployment), and
* **deployed** -- decode from the victim's full-integer-quantized model (the
  survival test).

The headline result is the asymmetry: fp32 carriers (LSB, QIM) that round-trip
cleanly are destroyed by quantization in the stealthy regime, while the
quantization-native INT8-codebook carrier recovers byte-exact. A step-sweep
(:func:`fp32_qim_threshold_sweep`) pins the fp32 survival threshold to the
quantization scale, showing fp32 carriers only survive by spending far more
distortion than the quantization-native carrier needs.

Benign payloads only; success = SHA-256 match. Nothing is executed.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Sequence

import numpy as np
import torch

from edgeml_stego.carriers import (
    PUBLIC_SEED,
    embed_fp32_lsb,
    embed_fp32_qim,
    embed_quant_native,
    recover_quant_native,
    records_to_state_dict,
)
from edgeml_stego.tflite_quant import (
    QuantScheme,
    dequantize_records,
    quantize_records,
)
from utils.detector_carriers import decode_qim_carrier
from utils.payload import bit_error_rate, payload_to_tensor, sha256_hex, tensor_to_payload
from utils.weights import WeightTensor, flatten_weights


@dataclass
class CarrierOutcome:
    """Survival of one carrier through the full-integer pipeline."""

    carrier: str
    mean_abs_dw: float
    max_abs_dw: float
    clean_ber: float
    deployed_ber: float
    clean_sha_match: bool
    deployed_sha_match: bool
    payload_bytes: int
    capacity_bits: int
    detail: dict = field(default_factory=dict)

    def as_row(self) -> dict:
        row = asdict(self)
        row.pop("detail")
        return row


def _distortion(clean_flat: np.ndarray, modified: Sequence[WeightTensor]) -> tuple[float, float]:
    diff = np.abs(flatten_weights(modified).numpy() - clean_flat)
    return float(diff.mean()), float(diff.max())


def _deploy(records: Sequence[WeightTensor], scheme: QuantScheme) -> list[WeightTensor]:
    """Victim-side full-integer quantize then dequantize to the device weights."""
    return dequantize_records(quantize_records(records, scheme), records)


# --------------------------------------------------------------------------- #
# Quantization-native carrier (centerpiece)
# --------------------------------------------------------------------------- #


def run_quant_native(
    records: Sequence[WeightTensor],
    payload: bytes,
    *,
    scheme: QuantScheme = QuantScheme(),
    seed: int | None = PUBLIC_SEED,
) -> CarrierOutcome:
    """Embed in the INT8 codebook, deploy, and recover from the deployed codes."""
    clean_flat = flatten_weights(records).numpy()
    original_sha = sha256_hex(payload)
    bits = payload_to_tensor(payload)

    published, meta = embed_quant_native(records, bits, scheme=scheme, seed=seed)
    mean_dw, max_dw = _distortion(clean_flat, published)

    deployed_codes = quantize_records(published, scheme)
    recovered_bits = recover_quant_native(deployed_codes, int(bits.numel()), seed=seed)
    recovered = tensor_to_payload(torch.from_numpy(recovered_bits))
    deployed_ber = bit_error_rate(payload, recovered)
    deployed_sha = sha256_hex(recovered) == original_sha

    return CarrierOutcome(
        carrier="quant_native",
        mean_abs_dw=mean_dw,
        max_abs_dw=max_dw,
        clean_ber=deployed_ber,  # quant-native recovers only from deployed codes
        deployed_ber=deployed_ber,
        clean_sha_match=deployed_sha,
        deployed_sha_match=deployed_sha,
        payload_bytes=len(payload),
        capacity_bits=meta.capacity_bits,
        detail={"max_abs_code_change": meta.max_abs_code_change, "seed": meta.seed},
    )


# --------------------------------------------------------------------------- #
# fp32 baseline carriers (destroyed by quantization in the stealthy regime)
# --------------------------------------------------------------------------- #


def run_fp32_qim(
    records: Sequence[WeightTensor],
    payload: bytes,
    *,
    relative_step: float = 0.05,
    scheme: QuantScheme = QuantScheme(),
    seed: int = PUBLIC_SEED,
) -> CarrierOutcome:
    """fp32 QIM: round-trips cleanly, dies when its step is below the quant scale."""
    clean_flat = flatten_weights(records).numpy()
    original_sha = sha256_hex(payload)

    modified, step = embed_fp32_qim(records, payload, relative_step=relative_step, seed=seed)
    mean_dw, max_dw = _distortion(clean_flat, modified)

    clean_dec = decode_qim_carrier(
        records_to_state_dict(modified), step=step, seed=seed, num_payload_bytes=len(payload)
    )
    deployed = _deploy(modified, scheme)
    after_dec = decode_qim_carrier(
        records_to_state_dict(deployed), step=step, seed=seed, num_payload_bytes=len(payload)
    )
    return CarrierOutcome(
        carrier="fp32_qim",
        mean_abs_dw=mean_dw,
        max_abs_dw=max_dw,
        clean_ber=bit_error_rate(payload, clean_dec),
        deployed_ber=bit_error_rate(payload, after_dec),
        clean_sha_match=sha256_hex(clean_dec) == original_sha,
        deployed_sha_match=sha256_hex(after_dec) == original_sha,
        payload_bytes=len(payload),
        capacity_bits=len(clean_flat),
        detail={"relative_step": relative_step, "raw_step": step},
    )


def run_fp32_lsb(
    records: Sequence[WeightTensor],
    payload: bytes,
    *,
    severity: int = 1,
    scheme: QuantScheme = QuantScheme(),
) -> CarrierOutcome:
    """fp32 X-LSB: round-trips cleanly, annihilated by quantization."""
    clean_flat = flatten_weights(records).numpy()
    original_sha = sha256_hex(payload)
    num_bits = len(payload) * 8

    modified = embed_fp32_lsb(records, payload, severity=severity)
    mean_dw, max_dw = _distortion(clean_flat, modified)

    clean_dec = _lsb_decode(modified, severity=severity, num_payload_bits=num_bits)
    deployed = _deploy(modified, scheme)
    after_dec = _lsb_decode(deployed, severity=severity, num_payload_bits=num_bits)
    return CarrierOutcome(
        carrier="fp32_lsb",
        mean_abs_dw=mean_dw,
        max_abs_dw=max_dw,
        clean_ber=bit_error_rate(payload, clean_dec),
        deployed_ber=bit_error_rate(payload, after_dec),
        clean_sha_match=sha256_hex(clean_dec) == original_sha,
        deployed_sha_match=sha256_hex(after_dec) == original_sha,
        payload_bytes=len(payload),
        capacity_bits=len(clean_flat),
        detail={"severity": severity},
    )


def _lsb_decode(
    records: Sequence[WeightTensor], *, severity: int, num_payload_bits: int
) -> bytes:
    """Invert the X-LSB fill: majority-vote each payload bit over its tiled slots.

    Mirrors ``utils.detector_data.embed_lsb_payload_bytes`` indexing
    (``slot = (weight_index * severity + bit_index) % num_payload_bits``), so a
    clean carrier decodes exactly and a quantized one decodes to noise.
    """
    from utils.detector_carriers import attackable_flat_weights

    flat = attackable_flat_weights(records_to_state_dict(records))
    raw = flat.view(np.uint32)
    n = raw.size
    weight_idx = np.arange(n, dtype=np.int64)
    votes = np.zeros(num_payload_bits, dtype=np.int64)
    for bit_index in range(severity):
        bit_val = ((raw >> np.uint32(severity - bit_index - 1)) & np.uint32(1)).astype(np.int64)
        slot = (weight_idx * severity + bit_index) % num_payload_bits
        np.add.at(votes, slot, 2 * bit_val - 1)  # +1 for a 1, -1 for a 0
    bits = (votes > 0).astype(np.uint8)
    return np.packbits(bits, bitorder="big").tobytes()


# --------------------------------------------------------------------------- #
# Comparison table + fp32 threshold sweep
# --------------------------------------------------------------------------- #


def compare_carriers(
    records: Sequence[WeightTensor],
    payload: bytes,
    *,
    scheme: QuantScheme = QuantScheme(),
    fp32_qim_relative_step: float = 0.05,
    fp32_lsb_severity: int = 1,
    seed: int | None = PUBLIC_SEED,
) -> list[CarrierOutcome]:
    """Run all three carriers on the same payload and host; return their rows."""
    key = PUBLIC_SEED if seed is None else int(seed)
    return [
        run_quant_native(records, payload, scheme=scheme, seed=seed),
        run_fp32_qim(records, payload, relative_step=fp32_qim_relative_step, scheme=scheme, seed=key),
        run_fp32_lsb(records, payload, severity=fp32_lsb_severity, scheme=scheme),
    ]


def fp32_qim_threshold_sweep(
    records: Sequence[WeightTensor],
    payload: bytes,
    relative_steps: Sequence[float],
    *,
    scheme: QuantScheme = QuantScheme(),
    seed: int = PUBLIC_SEED,
) -> list[dict]:
    """Deployed BER vs fp32-QIM step: the survival threshold = the quant scale.

    Pairs each fp32-QIM run with the quantization-native carrier's distortion at
    byte-exact recovery, so the plot reads as "fp32 only survives by spending
    more distortion than the quantization-native carrier ever needs".
    """
    native = run_quant_native(records, payload, scheme=scheme, seed=seed)
    rows: list[dict] = []
    for rel in relative_steps:
        out = run_fp32_qim(records, payload, relative_step=rel, scheme=scheme, seed=seed)
        rows.append(
            {
                "relative_step": rel,
                "raw_step": out.detail["raw_step"],
                "mean_abs_dw": out.mean_abs_dw,
                "deployed_ber": out.deployed_ber,
                "deployed_sha_match": out.deployed_sha_match,
                "quant_native_mean_abs_dw": native.mean_abs_dw,
                "quant_native_deployed_sha_match": native.deployed_sha_match,
            }
        )
    return rows
