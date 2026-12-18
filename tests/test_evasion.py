import numpy as np
import torch
import torch.nn as nn

from evaluation.evasion import (
    EvasionConfig,
    detection_metrics,
    evasion_delta,
    run_evasion_sweep,
)
from utils.gf_image import gf_image_to_channels


def test_detection_metrics_perfect_separation() -> None:
    clean = [0.1, 0.2, 0.15]
    carrier = [0.9, 0.8, 0.95]
    m = detection_metrics(clean, carrier, fpr_targets=(0.01, 0.05))
    assert m["roc_auc"] == 1.0
    assert m["tpr_at_fpr"]["0.05"] == 1.0


def test_detection_metrics_reversed_is_zero_auc() -> None:
    clean = [0.9, 0.8, 0.95]
    carrier = [0.1, 0.2, 0.15]
    m = detection_metrics(clean, carrier)
    assert m["roc_auc"] == 0.0


def test_detection_metrics_balanced_accuracy() -> None:
    m = detection_metrics(
        [0.1, 0.2], [0.8, 0.9],
        clean_pred=[False, False], carrier_pred=[True, True],
    )
    assert m["balanced_accuracy"] == 1.0


class _ToyDetector:
    """Anomaly = std of the mantissa-LSByte plane (plumbing only, uncalibrated)."""

    class _R:
        def __init__(self, m: bool, a: float):
            self.is_malicious = m
            self.anomaly_score = a

    def predict_gf(self, gf: np.ndarray):
        score = float(gf_image_to_channels(gf)[3].astype(np.float64).std())
        return _ToyDetector._R(score > 73.0, score)


def _tiny_sd(seed: int):
    torch.manual_seed(seed)
    model = nn.Sequential(
        nn.Conv2d(3, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(),
        nn.Conv2d(16, 16, 3, padding=1), nn.Flatten(), nn.Linear(16 * 8 * 8, 10),
    )
    return model.state_dict()


def test_run_evasion_sweep_structure_and_finiteness() -> None:
    cleans = [_tiny_sd(s) for s in range(3)]
    cfg = EvasionConfig(
        payload_bytes=2048, imsize=64,
        xlsb_severities=(1, 23), qim_relatives=(0.1, 3.0),
        entropies=(1.0, 8.0),
    )
    res = run_evasion_sweep(_ToyDetector(), cleans, cfg)
    assert set(res) >= {"perturbation_sweep", "entropy_sweep", "evasion_delta", "config"}
    for method in ("xlsb", "qim"):
        for pt in res["perturbation_sweep"][method]:
            assert np.isfinite(pt["roc_auc"])
            assert pt["mean_abs_change"] >= 0.0
        for pt in res["entropy_sweep"][method]:
            assert "target_entropy" in pt
    assert res["evasion_delta"]["status"] in {"ok", "no_perturbation_overlap"}


def test_evasion_delta_reports_overlap_gap() -> None:
    # Construct synthetic perturbation sweeps with a clear overlap and gap.
    results = {
        "perturbation_sweep": {
            "xlsb": [
                {"mean_abs_change": 1e-4, "roc_auc": 0.9},
                {"mean_abs_change": 1e-3, "roc_auc": 0.95},
                {"mean_abs_change": 1e-2, "roc_auc": 0.99},
            ],
            "qim": [
                {"mean_abs_change": 1e-4, "roc_auc": 0.5},
                {"mean_abs_change": 1e-3, "roc_auc": 0.55},
                {"mean_abs_change": 1e-2, "roc_auc": 0.6},
            ],
        }
    }
    delta = evasion_delta(results)
    assert delta["status"] == "ok"
    assert delta["max_gap"] > 0.3


def test_evasion_delta_detects_no_overlap() -> None:
    results = {
        "perturbation_sweep": {
            "xlsb": [
                {"mean_abs_change": 1e-9, "roc_auc": 0.9},
                {"mean_abs_change": 1e-8, "roc_auc": 0.9},
            ],
            "qim": [
                {"mean_abs_change": 1e-2, "roc_auc": 0.5},
                {"mean_abs_change": 1e-1, "roc_auc": 0.5},
            ],
        }
    }
    delta = evasion_delta(results)
    assert delta["status"] == "no_perturbation_overlap"
