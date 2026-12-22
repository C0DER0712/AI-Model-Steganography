"""Tests for the full-integer quantization simulator and its TFLite fidelity."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from edgeml_stego.tflite_quant import (
    QuantScheme,
    QuantizedTensor,
    dequantize_records,
    quantize_records,
    quantize_tensor,
    quantization_error,
    symmetric_scales,
    tflite_available,
    tflite_reference_int8_weights,
)
from models.host_models import build_host_model
from utils.weights import extract_parameters


def test_symmetric_scale_maps_max_to_qmax():
    w = np.array([[0.1, -0.4, 0.2], [0.05, 0.3, -0.25]], dtype=np.float32)
    qt = quantize_tensor(w, QuantScheme(), axis=0)
    # The per-row max-abs weight must map to exactly +/-qmax.
    assert np.abs(qt.codes).max(axis=1).tolist() == [127, 127]
    # Scale is max|row| / 127.
    expected = np.abs(w).max(axis=1) / 127
    assert np.allclose(qt.scales, expected)


def test_rounding_error_within_half_scale():
    model = build_host_model("tiny", num_classes=10, pretrained=False)
    records = extract_parameters(model.model)
    quant = quantize_records(records, QuantScheme())
    err = quantization_error(records, quant)
    # Correct symmetric rounding never exceeds half a scale step.
    assert err["max_abs_error"] <= err["half_scale_bound"] + 1e-9


def test_per_tensor_for_1d():
    bias = np.array([0.1, -0.5, 0.3, 0.2], dtype=np.float32)
    qt = quantize_tensor(bias, QuantScheme())
    assert qt.axis is None
    assert qt.scales.size == 1
    assert np.abs(qt.codes).max() == 127


def test_dequantize_records_roundtrips_shapes():
    model = build_host_model("tiny", num_classes=10, pretrained=False)
    records = extract_parameters(model.model)
    quant = quantize_records(records, QuantScheme())
    deq = dequantize_records(quant, records)
    assert [r.shape for r in deq] == [r.shape for r in records]
    assert all(r.values.dtype == torch.float32 for r in deq)


def test_all_zero_channel_is_safe():
    w = np.zeros((3, 4), dtype=np.float32)
    w[1] = [0.1, -0.2, 0.3, 0.05]
    qt = quantize_tensor(w, QuantScheme(), axis=0)
    # Dead channels quantize to all-zero codes without dividing by zero.
    assert np.all(qt.codes[0] == 0)
    assert np.all(qt.codes[2] == 0)
    assert np.abs(qt.codes[1]).max() == 127


@pytest.mark.slow
def test_simulator_matches_real_tflite():
    """The NumPy quantizer reproduces tf.lite int8 codes/scales exactly."""
    if not tflite_available():
        pytest.skip("TensorFlow not available")
    import tensorflow as tf

    tf.random.set_seed(0)
    np.random.seed(0)
    model = tf.keras.Sequential(
        [tf.keras.layers.Input((8,)), tf.keras.layers.Dense(6, use_bias=True)]
    )
    kernel = model.layers[0].get_weights()[0]  # (in=8, out=6)
    rep = np.random.randn(64, 8).astype(np.float32)
    ref = tflite_reference_int8_weights(model, rep)

    assert len(ref["weights"]) == 1
    (name, w), = ref["weights"].items()
    tfl_codes, tfl_scales = w["codes"], w["scales"]
    # TFLite stores the Dense kernel transposed (out, in), per-axis along out.
    sim = quantize_tensor(kernel.T, QuantScheme(), axis=0)
    assert np.allclose(np.sort(sim.scales), np.sort(tfl_scales), atol=1e-6)
    assert np.array_equal(
        np.sort(sim.codes.reshape(-1)), np.sort(tfl_codes.reshape(-1))
    )
