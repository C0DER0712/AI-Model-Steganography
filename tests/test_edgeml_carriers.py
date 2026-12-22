"""Tests for the carriers and the measurement spine: the quantization-native
carrier survives full-integer quantization byte-exactly; fp32 carriers die in
the stealthy regime."""

from __future__ import annotations

import os

import numpy as np
import pytest
import torch

from edgeml_stego.carriers import (
    embed_quant_native,
    recover_quant_native,
)
from edgeml_stego.pipeline import (
    compare_carriers,
    fp32_qim_threshold_sweep,
    run_fp32_lsb,
    run_fp32_qim,
    run_quant_native,
)
from edgeml_stego.tflite_quant import QuantScheme, quantize_records
from models.host_models import build_host_model
from utils.payload import payload_to_tensor, tensor_to_payload, bit_error_rate, sha256_hex
from utils.weights import extract_parameters


def _tiny_records():
    torch.manual_seed(0)
    model = build_host_model("tiny", num_classes=10, pretrained=False)
    return extract_parameters(model.model)


def _payload(n=120, seed=1):
    return np.random.default_rng(seed).integers(0, 256, size=n, dtype=np.uint8).tobytes()


def test_quant_native_byte_exact_survival():
    records = _tiny_records()
    payload = _payload()
    bits = payload_to_tensor(payload)
    published, meta = embed_quant_native(records, bits, scheme=QuantScheme())
    # Each embedded code moves by at most one LSB.
    assert meta.max_abs_code_change <= 1
    deployed = quantize_records(published, QuantScheme())
    recovered = tensor_to_payload(torch.from_numpy(recover_quant_native(deployed, len(bits))))
    assert bit_error_rate(payload, recovered) == 0.0
    assert sha256_hex(recovered) == sha256_hex(payload)


def test_quant_native_pipeline_outcome():
    out = run_quant_native(_tiny_records(), _payload())
    assert out.deployed_sha_match is True
    assert out.deployed_ber == 0.0


def test_quant_native_capacity_overflow_raises():
    records = _tiny_records()
    too_big = payload_to_tensor(os.urandom(4096))  # far beyond the tiny model
    with pytest.raises(ValueError):
        embed_quant_native(records, too_big, scheme=QuantScheme())


def test_fp32_lsb_round_trips_clean_but_dies_deployed():
    out = run_fp32_lsb(_tiny_records(), _payload(), severity=1)
    assert out.clean_sha_match is True          # control: fp32 round-trip works
    assert out.deployed_sha_match is False       # destroyed by quantization
    assert out.deployed_ber > 0.4                # ~chance


def test_fp32_qim_dies_in_stealthy_regime():
    out = run_fp32_qim(_tiny_records(), _payload(), relative_step=0.01)
    assert out.clean_sha_match is True
    assert out.deployed_sha_match is False


def test_quant_native_beats_fp32_at_matched_distortion():
    records = _tiny_records()
    payload = _payload()
    rows = {o.carrier: o for o in compare_carriers(records, payload, fp32_qim_relative_step=0.02)}
    native = rows["quant_native"]
    qim = rows["fp32_qim"]
    # At comparable per-weight distortion, only the quantization-native carrier
    # survives byte-exact.
    assert native.deployed_sha_match is True
    assert qim.deployed_sha_match is False
    assert native.mean_abs_dw <= qim.mean_abs_dw * 2.0


def test_threshold_sweep_shows_quant_scale_boundary():
    records = _tiny_records()
    rows = fp32_qim_threshold_sweep(records, _payload(), [0.01, 0.05, 0.25])
    # Small step (below the quant scale) dies; large step survives but at higher
    # distortion than the quantization-native carrier ever needs.
    assert rows[0]["deployed_sha_match"] is False
    assert rows[-1]["deployed_sha_match"] is True
    assert all(r["quant_native_deployed_sha_match"] for r in rows)
    assert rows[-1]["mean_abs_dw"] > rows[-1]["quant_native_mean_abs_dw"]


def test_keyed_channel_needs_the_seed():
    records = _tiny_records()
    payload = _payload()
    bits = payload_to_tensor(payload)
    published, _ = embed_quant_native(records, bits, seed=4242)
    deployed = quantize_records(published, QuantScheme())
    right = tensor_to_payload(torch.from_numpy(recover_quant_native(deployed, len(bits), seed=4242)))
    wrong = tensor_to_payload(torch.from_numpy(recover_quant_native(deployed, len(bits), seed=9999)))
    assert sha256_hex(right) == sha256_hex(payload)
    assert sha256_hex(wrong) != sha256_hex(payload)
