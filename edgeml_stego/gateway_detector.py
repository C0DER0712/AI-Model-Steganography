"""Edge-gateway steganalysis under an edge compute budget, and the
fp32-detector-collapses-on-quantized-deployment measurement.

Motivated by the Dec-2025 backdoor-defense-under-quantization benchmark
(arXiv:2512.06243), which finds INT8 quantization drops detectors to near-zero
while attacks survive. The reframing asks whether a gateway detector run on the
deployed, quantized model still catches a carrier.

Two pieces:

* :class:`MantissaGatewayDetector` -- a *lightweight* steganalysis statistic
  suitable for an edge-gateway budget: the Shannon entropy of a float32 byte
  plane (the IEEE754 mantissa low byte ``p3`` by default) over the attackable
  weights. fp32-domain carriers (LSB, QIM) push this plane toward uniform
  randomness and are easily flagged. No SRNet, no GPU.
* :func:`evaluate_fp32_vs_quantized` -- fit the detector on fp32 models, then
  measure its ROC-AUC on fp32 inputs (high) vs on the *quantized deployments*
  of the same models (collapses toward chance), because full-integer
  quantization wipes the mantissa planes for clean and stego alike. This is the
  concrete "don't rely on an fp32-trained gateway for a quantized deployment"
  finding, and the motivation for moving detection into the codebook domain.

The heavy SRNet / FSL detector in ``models/srnet_detector.py`` and
``scripts/train_detector.py`` is the strong-baseline counterpart on the GPU
path; this module is the deployable edge-budget detector the proposal calls for.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

from edgeml_stego.carriers import records_to_state_dict
from edgeml_stego.tflite_quant import QuantScheme, QuantizedTensor, dequantize_records, quantize_records
from utils.detector_carriers import attackable_flat_weights
from utils.representation import weights_to_channels
from utils.weights import WeightTensor


def _byte_entropy(byte_values: np.ndarray) -> float:
    """Shannon entropy in bits (0..8) of a uint8 stream."""
    if byte_values.size == 0:
        return 0.0
    counts = np.bincount(byte_values.astype(np.uint8), minlength=256).astype(np.float64)
    probs = counts / counts.sum()
    nz = probs[probs > 0]
    return float(-(nz * np.log2(nz)).sum())


def byte_plane_entropy(records: Sequence[WeightTensor], plane: int = 3) -> float:
    """Entropy (bits) of IEEE754 byte ``plane`` over attackable float weights.

    ``plane`` indexes the four bytes of each float32: 0 = sign+exponent MSB,
    3 = mantissa low byte (the one fp32-LSB carriers fill). Clean models have
    structured mantissa low bytes; a maximum-entropy payload drives it to 8 bits.
    """
    if not 0 <= plane <= 3:
        raise ValueError("plane must be in [0, 3].")
    flat = attackable_flat_weights(records_to_state_dict(records))
    channels = weights_to_channels(flat)  # (4, S, S) uint8
    return _byte_entropy(channels[plane].reshape(-1))


def code_lsb_entropy(quantized: Sequence[QuantizedTensor]) -> float:
    """Entropy (bits, 0..1) of the int8 code LSBs -- the codebook-domain probe.

    The quantization-native carrier lives in these LSBs. This measures how much
    it stands out in the codebook domain (clean quantized code LSBs are already
    near-random, which is exactly what makes the carrier stealthy there).
    """
    lsbs = np.concatenate([(qt.codes.reshape(-1) & 1) for qt in quantized]).astype(np.uint8)
    if lsbs.size == 0:
        return 0.0
    p1 = float(lsbs.mean())
    if p1 in (0.0, 1.0):
        return 0.0
    return float(-(p1 * np.log2(p1) + (1 - p1) * np.log2(1 - p1)))


@dataclass
class MantissaGatewayDetector:
    """A one-statistic edge-budget detector: threshold on a byte-plane entropy."""

    plane: int = 3
    threshold: float = 0.0
    polarity: int = 1  # +1: score > threshold => stego (entropy rises with payload)

    def score(self, records: Sequence[WeightTensor]) -> float:
        return byte_plane_entropy(records, self.plane)

    def fit(
        self,
        clean: Sequence[Sequence[WeightTensor]],
        stego: Sequence[Sequence[WeightTensor]],
    ) -> "MantissaGatewayDetector":
        clean_scores = np.array([self.score(r) for r in clean])
        stego_scores = np.array([self.score(r) for r in stego])
        self.polarity = 1 if stego_scores.mean() >= clean_scores.mean() else -1
        self.threshold = float((clean_scores.mean() + stego_scores.mean()) / 2.0)
        return self

    def predict(self, records: Sequence[WeightTensor]) -> int:
        s = self.score(records)
        return int((self.polarity * (s - self.threshold)) > 0)


def _auc(labels: np.ndarray, scores: np.ndarray) -> float:
    try:
        from sklearn.metrics import roc_auc_score

        if len(np.unique(labels)) < 2:
            return float("nan")
        return float(roc_auc_score(labels, scores))
    except Exception:
        # Rank-based fallback (Mann-Whitney U) if sklearn is unavailable.
        pos = scores[labels == 1]
        neg = scores[labels == 0]
        if pos.size == 0 or neg.size == 0:
            return float("nan")
        order = scores.argsort()
        ranks = np.empty_like(order, dtype=np.float64)
        ranks[order] = np.arange(1, scores.size + 1)
        auc = (ranks[labels == 1].sum() - pos.size * (pos.size + 1) / 2) / (pos.size * neg.size)
        return float(auc)


def evaluate_fp32_vs_quantized(
    clean_records: Sequence[Sequence[WeightTensor]],
    embed_fn: Callable[[Sequence[WeightTensor]], list[WeightTensor]],
    *,
    scheme: QuantScheme = QuantScheme(),
    plane: int = 3,
) -> dict:
    """ROC-AUC of an fp32-fit mantissa detector on fp32 vs quantized deployments.

    Args:
        clean_records: Clean host parameter records (one per model).
        embed_fn: Maps clean records to stego records (e.g. an fp32-LSB carrier).
        scheme: Full-integer quantization scheme.
        plane: Byte plane to score.

    Returns:
        Dict with fp32 and quantized AUCs, mean scores per class/domain, and the
        fp32-fit detector's accuracy when applied to the quantized deployments.
    """
    clean_list = [list(r) for r in clean_records]
    stego_list = [embed_fn(r) for r in clean_list]

    detector = MantissaGatewayDetector(plane=plane).fit(clean_list, stego_list)

    def deploy(recs: Sequence[WeightTensor]) -> list[WeightTensor]:
        return dequantize_records(quantize_records(recs, scheme), recs)

    # Orient scores by the fitted polarity so a higher oriented score means
    # "more stego-like"; the AUC then reads ~1.0 for perfect separation
    # regardless of whether the payload raised or lowered the plane entropy.
    pol = detector.polarity
    fp32_scores = pol * np.array(
        [detector.score(r) for r in clean_list] + [detector.score(r) for r in stego_list]
    )
    quant_clean = [deploy(r) for r in clean_list]
    quant_stego = [deploy(r) for r in stego_list]
    quant_scores = pol * np.array(
        [detector.score(r) for r in quant_clean] + [detector.score(r) for r in quant_stego]
    )
    labels = np.array([0] * len(clean_list) + [1] * len(stego_list))

    quant_preds = np.array(
        [detector.predict(r) for r in quant_clean] + [detector.predict(r) for r in quant_stego]
    )
    return {
        "plane": plane,
        "auc_fp32": _auc(labels, fp32_scores),
        "auc_quantized": _auc(labels, quant_scores),
        "fp32_clean_mean": float(np.mean([detector.score(r) for r in clean_list])),
        "fp32_stego_mean": float(np.mean([detector.score(r) for r in stego_list])),
        "quant_clean_mean": float(np.mean([detector.score(r) for r in quant_clean])),
        "quant_stego_mean": float(np.mean([detector.score(r) for r in quant_stego])),
        "fp32_detector_accuracy_on_quantized": float((quant_preds == labels).mean()),
        "threshold": detector.threshold,
    }
