"""Edge Model-Stego: quantization-native weight steganography for the TinyML
full-integer deployment pipeline.

This package implements the reframed FYP (see ``docs/edgeml_stego_reframing.md``):

* ``tflite_quant``  -- the forced edge-compression step: full-integer
  symmetric INT8 quantization matching TFLite's weight convention, with a
  faithful NumPy simulator and an optional real ``tf.lite`` validation hook.
* ``carriers``      -- the carrier families compared through that step: the
  fp32-domain baselines (LSB, QIM) that the pipeline destroys, and the
  **quantization-native INT8-codebook carrier** that survives by construction.
* ``pipeline``      -- attack -> publish(fp32) -> victim full-integer quantize
  -> on-device recover, scored by byte-exact SHA-256 survival.
* ``neuperm``       -- a function-preserving permutation-symmetry sanitizer
  (the NeuPerm, arXiv:2510.20367, mechanism) applied to a tiny full-integer
  model, for the defense closer.
* ``gateway_detector`` -- an edge-budget steganalysis statistic and the
  fp32-trained-detector-collapses-on-quantized-deployment measurement.
* ``tinyml_zoo``    -- TinyML-scale host models (keyword-spotting CNN) used as
  the carriers, with an optional Keras twin for real-TFLite validation.

Benign payloads only; success is byte-exact SHA-256 recovery. No malware is
created, transformed, or executed anywhere in this package.
"""

from __future__ import annotations

__all__ = [
    "tflite_quant",
    "carriers",
    "pipeline",
    "neuperm",
    "gateway_detector",
    "tinyml_zoo",
]
