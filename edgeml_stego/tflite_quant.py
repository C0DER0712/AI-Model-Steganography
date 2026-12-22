"""Full-integer INT8 quantization: the forced edge-compression step.

WHY THIS EXISTS
---------------
Every edge/TinyML deployment first *compresses* the model, and the mandatory
step for microcontroller and edge-TPU targets is **full-integer** conversion:
TFLite rewrites every float32 weight tensor as signed 8-bit integers with a
per-(output-)channel scale, so the device never touches a float. This is the
transformation the FYP measures payload survival through.

TFLite's weight convention (the one this module reproduces exactly):

* **Symmetric, signed int8** for weights: ``zero_point = 0`` and the code range
  is ``[-127, 127]`` (``-128`` is reserved so negation is exact).
* **Per-axis (per output channel)** scale for conv/matmul kernels -- axis 0 of
  the PyTorch weight tensor ``(out_channels, in_channels, ...)``. 1-D tensors
  (bias, BatchNorm affine) use a single per-tensor scale.
* ``scale_c = max(|W[c]|) / 127``;  ``q = clip(round(W / scale), -127, 127)``;
  the device computes with the dequantized value ``W_hat = q * scale``.

The key fact for the whole project: ``W_hat`` is ``W`` rounded to the nearest
multiple of ``scale`` (``scale`` is ~1/127 of a channel's weight range, i.e.
far larger than a float32 mantissa LSB or a fine fp32 QIM step). So **any**
payload living below ``scale`` -- fp32 mantissa LSBs, a sub-``scale`` QIM
lattice -- is annihilated, while a payload that is a function of the int8
*code itself* survives untouched. That asymmetry is the measurement spine.

SIMULATOR vs REAL TFLITE
------------------------
The NumPy :class:`QuantScheme` here is the measurement instrument: it is
deterministic, dependency-light (no TF), runs on CPU for every PyTorch zoo
model, and reproduces TFLite's int8 codes/scales bit-for-bit for the symmetric
per-axis weight path. :func:`tflite_reference_int8_weights` performs the *real*
``tf.lite`` full-integer conversion on a Keras model and reads the deployed
int8 weight tensors back out, so the simulator can be validated against
ground-truth TFLite on a genuine full-integer conversion (see the notebook's
validation stage and ``tests/test_edgeml_quant.py``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch

from utils.weights import WeightTensor

# Symmetric signed int8: -128 is reserved (so -q is always representable), as
# in TFLite's weight quantization. Codes live in [-127, 127].
INT8_QMAX = 127


@dataclass(frozen=True)
class QuantScheme:
    """Full-integer weight-quantization scheme (TFLite-faithful defaults).

    Attributes:
        num_bits: Integer bit-width (8 reproduces TFLite full-integer).
        per_channel: Per-output-channel (axis 0) scale for >=2-D tensors when
            True (TFLite default); a single per-tensor scale otherwise.
        min_channel_scale: Floor on a channel scale so an all-zero channel does
            not divide by zero (its codes are all 0 regardless).
    """

    num_bits: int = 8
    per_channel: bool = True
    min_channel_scale: float = 1e-12

    def __post_init__(self) -> None:
        if not 2 <= self.num_bits <= 16:
            raise ValueError("num_bits must be in [2, 16].")

    @property
    def qmax(self) -> int:
        return (1 << (self.num_bits - 1)) - 1  # 127 for int8


@dataclass(frozen=True)
class QuantizedTensor:
    """A symmetric per-axis integer-quantized tensor (the codebook domain).

    Attributes:
        codes: Integer codes in ``[-qmax, qmax]`` with the tensor's shape.
        scales: Per-channel scales (shape ``(num_channels,)`` when ``axis`` is
            set, else a single-element array).
        axis: Quantization axis (0 for kernels), or ``None`` for per-tensor.
        shape: Original tensor shape.
        qmax: The positive code limit used (e.g. 127).
    """

    codes: np.ndarray
    scales: np.ndarray
    axis: int | None
    shape: tuple[int, ...]
    qmax: int

    def dequantize(self) -> np.ndarray:
        """Reconstruct the float32 values the device computes with."""
        return _apply_scales(self.codes.astype(np.float64), self.scales, self.axis).astype(
            np.float32
        )


def default_axis(shape: tuple[int, ...], per_channel: bool) -> int | None:
    """TFLite per-axis convention: axis 0 for kernels, per-tensor for 1-D."""
    if per_channel and len(shape) >= 2:
        return 0
    return None


def _move_axis_first(values: np.ndarray, axis: int | None) -> tuple[np.ndarray, int]:
    if axis is None:
        return values.reshape(1, -1), 1
    moved = np.moveaxis(values, axis, 0)
    num_channels = moved.shape[0]
    return moved.reshape(num_channels, -1), num_channels


def symmetric_scales(values: np.ndarray, axis: int | None, scheme: QuantScheme) -> np.ndarray:
    """Per-axis symmetric scales ``max(|W[c]|) / qmax`` (TFLite weight rule)."""
    flat, num_channels = _move_axis_first(values.astype(np.float64), axis)
    max_abs = np.abs(flat).max(axis=1)
    scales = np.maximum(max_abs / scheme.qmax, scheme.min_channel_scale)
    return scales.astype(np.float64).reshape(num_channels)


def _apply_scales(codes: np.ndarray, scales: np.ndarray, axis: int | None) -> np.ndarray:
    if axis is None:
        return codes * float(scales.reshape(-1)[0])
    shape = [1] * codes.ndim
    shape[axis] = scales.size
    return codes * scales.reshape(shape)


def _divide_by_scales(values: np.ndarray, scales: np.ndarray, axis: int | None) -> np.ndarray:
    if axis is None:
        return values / float(scales.reshape(-1)[0])
    shape = [1] * values.ndim
    shape[axis] = scales.size
    return values / scales.reshape(shape)


def quantize_tensor(
    tensor: np.ndarray | torch.Tensor,
    scheme: QuantScheme = QuantScheme(),
    *,
    axis: int | None = "auto",  # type: ignore[assignment]
    scales: np.ndarray | None = None,
) -> QuantizedTensor:
    """Symmetric per-axis int8 quantization of one weight tensor.

    Args:
        tensor: Float weight tensor.
        scheme: Quantization scheme.
        axis: Quantization axis; ``"auto"`` uses :func:`default_axis`.
        scales: Optional pre-computed per-axis scales (used by the carrier so
            the published model is placed on the *same* scales the victim's
            standard PTQ will derive). When ``None`` the scales are computed
            from ``tensor`` by the standard symmetric max rule.

    Returns:
        A :class:`QuantizedTensor`.
    """
    values = _to_np(tensor)
    shape = tuple(values.shape)
    resolved_axis = default_axis(shape, scheme.per_channel) if axis == "auto" else axis
    if scales is None:
        scales = symmetric_scales(values, resolved_axis, scheme)
    reciprocal = _divide_by_scales(values.astype(np.float64), scales, resolved_axis)
    codes = np.clip(np.round(reciprocal), -scheme.qmax, scheme.qmax).astype(np.int32)
    return QuantizedTensor(
        codes=codes,
        scales=np.asarray(scales, dtype=np.float64).reshape(-1),
        axis=resolved_axis,
        shape=shape,
        qmax=scheme.qmax,
    )


def quantize_records(
    records: Sequence[WeightTensor], scheme: QuantScheme = QuantScheme()
) -> list[QuantizedTensor]:
    """Quantize every parameter tensor (``extract_parameters`` order)."""
    return [quantize_tensor(r.values.numpy(), scheme) for r in records]


def dequantize_records(
    quantized: Sequence[QuantizedTensor], reference: Sequence[WeightTensor]
) -> list[WeightTensor]:
    """Dequantize back to float32 ``WeightTensor`` records (device weights)."""
    if len(quantized) != len(reference):
        raise ValueError("quantized and reference must have equal length.")
    out: list[WeightTensor] = []
    for qt, ref in zip(quantized, reference):
        values = torch.from_numpy(qt.dequantize().reshape(ref.shape).copy())
        out.append(
            WeightTensor(name=ref.name, shape=ref.shape, dtype=ref.dtype, values=values)
        )
    return out


def full_integer_quantize_flat(
    flat: np.ndarray | torch.Tensor,
    reference: Sequence[WeightTensor],
    scheme: QuantScheme = QuantScheme(),
) -> tuple[list[QuantizedTensor], torch.Tensor]:
    """Quantize a flat weight vector laid out in ``reference`` order.

    Returns the per-tensor integer codes (the deployed codebook) and the
    flattened dequantized float32 weights the device runs.
    """
    from utils.weights import flatten_weights, restore_weights

    records = restore_weights(torch.as_tensor(flat, dtype=torch.float32), reference)
    quantized = quantize_records(records, scheme)
    dequant = dequantize_records(quantized, records)
    return quantized, flatten_weights(dequant)


def quantization_error(
    original: Sequence[WeightTensor], quantized: Sequence[QuantizedTensor]
) -> dict[str, float]:
    """Max/mean abs weight change and the per-channel ``scale/2`` bound.

    The max abs error of correct symmetric rounding never exceeds ``scale/2``;
    this reports both so a test can assert the simulator rounds correctly.
    """
    max_err = 0.0
    sum_err = 0.0
    count = 0
    max_bound = 0.0
    for ref, qt in zip(original, quantized):
        w = ref.values.numpy().astype(np.float64)
        dq = qt.dequantize().reshape(ref.shape).astype(np.float64)
        diff = np.abs(w - dq)
        max_err = max(max_err, float(diff.max()) if diff.size else 0.0)
        sum_err += float(diff.sum())
        count += diff.size
        max_bound = max(max_bound, float(qt.scales.max()) / 2.0)
    return {
        "max_abs_error": max_err,
        "mean_abs_error": sum_err / max(count, 1),
        "half_scale_bound": max_bound,
    }


def _to_np(tensor: np.ndarray | torch.Tensor) -> np.ndarray:
    if isinstance(tensor, torch.Tensor):
        return tensor.detach().cpu().to(torch.float32).numpy()
    return np.asarray(tensor, dtype=np.float32)


# --------------------------------------------------------------------------- #
# Real TFLite validation hook (optional; requires TensorFlow)
# --------------------------------------------------------------------------- #


def tflite_available() -> bool:
    """True if TensorFlow (and tf.lite) can be imported."""
    try:
        import tensorflow  # noqa: F401
    except Exception:
        return False
    return True


def tflite_reference_int8_weights(
    keras_model, representative_data: np.ndarray, *, batch: int = 8
) -> dict:
    """Convert a Keras model to a real full-integer TFLite model and read back
    its deployed int8 weight tensors.

    This is the ground-truth the NumPy simulator is validated against: a genuine
    ``tf.lite`` full-integer conversion (``INT8`` ops, int8 in/out). Returns a
    dict with the raw ``tflite`` bytes and, for each quantized weight tensor,
    its int8 codes and per-channel scales as read from the interpreter's tensor
    details.

    Requires TensorFlow. Raises ``RuntimeError`` if it is unavailable.
    """
    if not tflite_available():
        raise RuntimeError("TensorFlow is required for tflite_reference_int8_weights().")
    import tensorflow as tf

    rep = np.asarray(representative_data, dtype=np.float32)

    def representative_dataset():
        for i in range(0, len(rep), batch):
            yield [rep[i : i + batch]]

    converter = tf.lite.TFLiteConverter.from_keras_model(keras_model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative_dataset
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    tflite_bytes = converter.convert()

    interpreter = tf.lite.Interpreter(model_content=tflite_bytes)
    interpreter.allocate_tensors()
    weights: dict[str, dict] = {}
    for detail in interpreter.get_tensor_details():
        params = detail.get("quantization_parameters", {})
        scales = np.asarray(params.get("scales", []), dtype=np.float64)
        # Per-axis int8 tensors with more than one scale are the quantized
        # conv/dense weight kernels (activations are per-tensor, one scale).
        if detail["dtype"] == np.int8 and scales.size > 1:
            try:
                codes = interpreter.get_tensor(detail["index"])
            except ValueError:
                continue
            weights[detail["name"]] = {
                "codes": np.asarray(codes, dtype=np.int32),
                "scales": scales,
                "zero_points": np.asarray(
                    params.get("zero_points", []), dtype=np.int64
                ),
            }
    return {"tflite_bytes": tflite_bytes, "weights": weights}
