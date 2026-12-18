"""Tests for the hybrid QIM + detector-aware shaping carrier.

The contract under test is the one that makes the hybrid usable in the
malware-stego threat model: the shaping layer may move weights only *inside*
their QIM decision region, so recovery stays **byte-exact** (SHA-256 verified)
while the perturbation is spent on evading the detector.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pytest
import torch

from evaluation.differentiable_detector import (
    DifferentiableDetectorConfig,
    build_differentiable_detector,
)
from utils.detector_carriers import (
    decode_qim_carrier,
    embed_qim_carrier,
    qim_step_for_relative,
)
from utils.hybrid_shaping import (
    HybridShapingConfig,
    embed_hybrid_carrier,
    quantize_qim_flat,
    safe_margin_ok,
    shape_quantized_weights,
)


def _tiny_state_dict(seed: int = 0) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    return {
        "c1.weight": torch.randn(16, 3, 3, 3, generator=g) * 0.1,
        "c2.weight": torch.randn(32, 16, 3, 3, generator=g) * 0.1,
        "fc.weight": torch.randn(10, 32, generator=g) * 0.1,
    }


def _tiny_detector():
    # Small but real HPF front-end so residual shaping has something to act on.
    return build_differentiable_detector(
        DifferentiableDetectorConfig(
            base_channels=8, hpf_channels=16, num_type1_blocks=1, num_type2_blocks=2
        )
    )


def test_hybrid_config_rejects_unsafe_margin():
    with pytest.raises(ValueError):
        HybridShapingConfig(margin=0.25)
    with pytest.raises(ValueError):
        HybridShapingConfig(margin=0.3)


def test_hybrid_recovery_is_byte_exact_and_hash_matches():
    sd = _tiny_state_dict()
    payload = b"exact-recovery under shaping \x00\x01\xff" * 5
    step = qim_step_for_relative(sd, 1.0)
    det = _tiny_detector()
    cfg = HybridShapingConfig(margin=0.2, steps=20, lr=0.05, objective="residual")

    modified, info = embed_hybrid_carrier(
        sd, step=step, payload=payload, seed=20261216, detector=det, config=cfg
    )
    recovered = decode_qim_carrier(
        modified, step=step, seed=20261216, num_payload_bytes=len(payload)
    )

    assert info["recovery_guaranteed"] is True
    assert recovered == payload
    assert hashlib.sha256(recovered).hexdigest() == hashlib.sha256(payload).hexdigest()


def test_shaping_decodes_identically_to_plain_qim():
    # The whole point: shaping never changes a decoded bit vs plain QIM.
    sd = _tiny_state_dict(seed=3)
    payload = b"same bits as plain QIM" * 7
    step = qim_step_for_relative(sd, 1.0)
    det = _tiny_detector()

    plain = embed_qim_carrier(sd, step=step, payload=payload, seed=99)
    hybrid, _ = embed_hybrid_carrier(
        sd, step=step, payload=payload, seed=99, detector=det,
        config=HybridShapingConfig(steps=25),
    )
    rec_plain = decode_qim_carrier(plain, step=step, seed=99, num_payload_bytes=len(payload))
    rec_hybrid = decode_qim_carrier(hybrid, step=step, seed=99, num_payload_bytes=len(payload))

    assert rec_plain == payload
    assert rec_hybrid == payload


def test_shaping_stays_within_decision_region():
    sd = _tiny_state_dict(seed=7)
    payload = b"box constraint" * 4
    step = qim_step_for_relative(sd, 1.0)
    flat = np.concatenate(
        [v.numpy().reshape(-1) for v in sd.values()]
    ).astype(np.float64)
    q, _ = quantize_qim_flat(flat, step=step, payload=payload, seed=5)
    det = _tiny_detector()
    cfg = HybridShapingConfig(margin=0.2, steps=30, lr=0.08)
    shaped, info = shape_quantized_weights(q, step=step, detector=det, config=cfg)

    # Every weight is within margin*step of its QIM point, hence < step/4.
    assert safe_margin_ok(q, shaped, step=step, margin=cfg.margin)
    assert info["max_abs_perturbation"] <= 0.25 * step


def test_zero_steps_reduces_to_plain_qim():
    sd = _tiny_state_dict(seed=1)
    payload = b"no shaping" * 3
    step = qim_step_for_relative(sd, 1.0)
    det = _tiny_detector()
    hybrid, info = embed_hybrid_carrier(
        sd, step=step, payload=payload, seed=11, detector=det,
        config=HybridShapingConfig(steps=0),
    )
    plain = embed_qim_carrier(sd, step=step, payload=payload, seed=11)
    for k in hybrid:
        if hybrid[k].is_floating_point():
            assert torch.allclose(hybrid[k], plain[k], atol=0, rtol=0), k
    assert info["max_abs_perturbation"] == 0.0


def test_residual_objective_does_not_increase_residual():
    # Shaping should lower (or at least not raise) the SRNet HPF residual.
    sd = _tiny_state_dict(seed=2)
    payload = b"\xde\xad\xbe\xef" * 64
    step = qim_step_for_relative(sd, 1.0)
    det = _tiny_detector()
    _, info = embed_hybrid_carrier(
        sd, step=step, payload=payload, seed=20261216, detector=det,
        config=HybridShapingConfig(margin=0.2, steps=40, lr=0.05, objective="residual"),
    )
    assert info["residual_energy_after"] <= info["residual_energy_before"] + 1e-6
