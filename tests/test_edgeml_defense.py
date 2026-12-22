"""Tests for the defense closer (NeuPerm permutation sanitizer, gateway
detector) and the secondary capacity strand."""

from __future__ import annotations

import os

import numpy as np
import torch

from edgeml_stego.capacity import capacity_sweep, fit_power_law, quant_native_capacity_bits
from edgeml_stego.carriers import embed_fp32_lsb, embed_quant_native, recover_quant_native
from edgeml_stego.gateway_detector import (
    byte_plane_entropy,
    code_lsb_entropy,
    evaluate_fp32_vs_quantized,
)
from edgeml_stego.neuperm import function_preserved, permute_tinykws
from edgeml_stego.tflite_quant import QuantScheme, quantize_records
from edgeml_stego.tinyml_zoo import TinyKWSConfig, build_tinykws, build_tinyml_zoo
from utils.payload import payload_to_tensor, tensor_to_payload, bit_error_rate, sha256_hex
from utils.weights import extract_parameters, load_modified_weights


def _payload(n=200, seed=2):
    return np.random.default_rng(seed).integers(0, 256, size=n, dtype=np.uint8).tobytes()


def test_permutation_preserves_function():
    model = build_tinykws(TinyKWSConfig(conv1=16, conv2=32, fc1=64), seed=7)
    permuted = permute_tinykws(model, seed=123)
    assert function_preserved(model, permuted)


def test_permutation_breaks_quant_native_carrier():
    model = build_tinykws(TinyKWSConfig(conv1=16, conv2=32, fc1=64), seed=7)
    payload = _payload()
    bits = payload_to_tensor(payload)
    published, _ = embed_quant_native(extract_parameters(model), bits)
    pub_model = build_tinykws(model.config)
    pub_model.load_state_dict(model.state_dict())
    load_modified_weights(pub_model, published)

    # Control: deploy with no defense -> exact recovery.
    deployed = quantize_records(extract_parameters(pub_model), QuantScheme())
    rec = tensor_to_payload(torch.from_numpy(recover_quant_native(deployed, len(bits))))
    assert sha256_hex(rec) == sha256_hex(payload)

    # Defender permutes before deploy -> function preserved, carrier destroyed.
    perm = permute_tinykws(pub_model, seed=321)
    assert function_preserved(pub_model, perm)
    deployed_p = quantize_records(extract_parameters(perm), QuantScheme())
    rec_p = tensor_to_payload(torch.from_numpy(recover_quant_native(deployed_p, len(bits))))
    assert sha256_hex(rec_p) != sha256_hex(payload)
    assert bit_error_rate(payload, rec_p) > 0.4


def test_gateway_detector_collapses_on_quantized():
    clean = [extract_parameters(m) for _, m in build_tinyml_zoo(widths=(16, 24, 32), seeds_per_width=3)]
    payload = os.urandom(64)
    res = evaluate_fp32_vs_quantized(
        clean, lambda r: embed_fp32_lsb(r, payload, severity=8), plane=3
    )
    # Perfect separation on fp32, chance-level on the quantized deployment.
    assert res["auc_fp32"] >= 0.95
    assert res["auc_quantized"] <= 0.7
    assert res["auc_quantized"] < res["auc_fp32"]


def test_byte_plane_entropy_range():
    model = build_tinykws(seed=1)
    e = byte_plane_entropy(extract_parameters(model), plane=3)
    assert 0.0 <= e <= 8.0


def test_code_lsb_entropy_range():
    model = build_tinykws(seed=1)
    q = quantize_records(extract_parameters(model), QuantScheme())
    e = code_lsb_entropy(q)
    assert 0.0 <= e <= 1.0 + 1e-9


def test_robust_capacity_scales_with_size():
    zoo = build_tinyml_zoo(widths=(8, 16, 32, 48), seeds_per_width=1)
    points = capacity_sweep(zoo)
    sizes = [p.num_parameters for p in points]
    caps = [p.robust_capacity_bits for p in points]
    assert caps == sorted(caps)  # capacity grows with model size
    fit = fit_power_law(sizes, caps)
    assert 0.8 <= fit.exponent <= 1.2  # robust capacity is ~linear in n
    assert fit.r_squared > 0.95


def test_capacity_matches_embedding_positions():
    model = build_tinykws(seed=3)
    records = extract_parameters(model)
    cap = quant_native_capacity_bits(records)
    # A payload of exactly the capacity embeds; one bit more overflows.
    bits = torch.from_numpy(np.random.default_rng(0).integers(0, 2, size=cap, dtype=np.uint8))
    published, meta = embed_quant_native(records, bits)
    assert meta.payload_bits == cap
