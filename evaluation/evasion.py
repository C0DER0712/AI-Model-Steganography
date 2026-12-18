"""SRNet evasion comparison: EvilModel-style X-LSB vs the blind QIM carrier.

This is the core, previously-unproven experiment: train a Model X-Ray-style
detector, then measure how well it detects each carrier family as a function
of (a) the perturbation budget and (b) the payload entropy. The **evasion
delta** is the detection gap between the published X-LSB carrier and this
project's blind QIM carrier at a *matched perturbation budget* — read off the
mean-absolute-weight-change axis so the comparison is not confounded by the
two methods' different, method-specific strength knobs.

A "detector" here is any object exposing ``predict_gf(gf_image) -> result``
with ``result.is_malicious: bool`` and ``result.anomaly_score: float`` (higher
= more suspicious). The project's :class:`evaluation.fsl_detector.FSLDetector`
satisfies this, and so can a simple statistical baseline.

All payloads are benign. Nothing here creates or runs malware.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Protocol, Sequence

import numpy as np

from utils.detector_carriers import (
    embed_qim_carrier,
    embed_xlsb_carrier,
    perturbation_stats,
    qim_step_for_relative,
)
from utils.detector_data import state_dict_to_gf
from utils.entropy import default_entropy_levels, make_entropy_payload, shannon_entropy

__all__ = [
    "DetectionResultLike",
    "DetectorLike",
    "EvasionConfig",
    "detection_metrics",
    "run_evasion_sweep",
    "evasion_delta",
    "plot_evasion_results",
]


class DetectionResultLike(Protocol):
    is_malicious: bool
    anomaly_score: float


class DetectorLike(Protocol):
    def predict_gf(self, gf_image: np.ndarray) -> DetectionResultLike: ...


@dataclass
class EvasionConfig:
    """Sweep configuration for :func:`run_evasion_sweep`."""

    payload_bytes: int = 64 * 1024
    imsize: int = 256
    seed: int = 20261216
    # X-LSB strength axis: number of mantissa LSBs (the paper's severity).
    xlsb_severities: Sequence[int] = (1, 2, 4, 8, 12, 16, 20, 23)
    # QIM strength axis: step as a fraction of each model's weight std.
    qim_relatives: Sequence[float] = (0.03, 0.1, 0.3, 1.0, 3.0)
    # Payload entropies (bits/byte) swept at a fixed reference strength.
    entropies: Sequence[float] = field(default_factory=default_entropy_levels)
    # Entropy used when sweeping the perturbation axis.
    reference_entropy: float = 8.0
    # Reference strengths used when sweeping the entropy axis.
    reference_xlsb_severity: int = 20
    reference_qim_relative: float = 1.0
    # FPR operating points for TPR@FPR reporting.
    fpr_targets: Sequence[float] = (0.01, 0.05)


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #


def detection_metrics(
    clean_scores: Sequence[float],
    carrier_scores: Sequence[float],
    *,
    clean_pred: Sequence[bool] | None = None,
    carrier_pred: Sequence[bool] | None = None,
    fpr_targets: Sequence[float] = (0.01, 0.05),
) -> dict[str, Any]:
    """Compute AUC, balanced accuracy and TPR at fixed FPRs.

    ``*_scores`` are anomaly scores (higher = more malicious). The optional
    ``*_pred`` booleans are the detector's own hard decisions, used for
    balanced accuracy at its native threshold.
    """
    clean = np.asarray(clean_scores, dtype=np.float64)
    carrier = np.asarray(carrier_scores, dtype=np.float64)
    y_true = np.concatenate([np.zeros(clean.size), np.ones(carrier.size)])
    y_score = np.concatenate([clean, carrier])

    try:
        from sklearn.metrics import roc_auc_score

        auc = float(roc_auc_score(y_true, y_score)) if clean.size and carrier.size else float("nan")
    except Exception:
        auc = _auc_fallback(clean, carrier)

    tpr_at_fpr: dict[str, float] = {}
    for fpr in fpr_targets:
        if clean.size == 0 or carrier.size == 0:
            tpr_at_fpr[f"{fpr:.2f}"] = float("nan")
            continue
        # Threshold so that at most `fpr` of clean models are flagged.
        thr = np.quantile(clean, 1.0 - fpr)
        tpr_at_fpr[f"{fpr:.2f}"] = float((carrier > thr).mean())

    bal_acc = float("nan")
    if clean_pred is not None and carrier_pred is not None:
        cp = np.asarray(clean_pred, dtype=bool)
        kp = np.asarray(carrier_pred, dtype=bool)
        tnr = float((~cp).mean()) if cp.size else float("nan")
        tpr = float(kp.mean()) if kp.size else float("nan")
        bal_acc = 0.5 * (tnr + tpr)

    return {
        "roc_auc": auc,
        "balanced_accuracy": bal_acc,
        "tpr_at_fpr": tpr_at_fpr,
        "n_clean": int(clean.size),
        "n_carrier": int(carrier.size),
    }


def _auc_fallback(clean: np.ndarray, carrier: np.ndarray) -> float:
    if clean.size == 0 or carrier.size == 0:
        return float("nan")
    # Mann-Whitney U / rank statistic = AUC.
    order = np.argsort(np.concatenate([clean, carrier]), kind="mergesort")
    ranks = np.empty(order.size, dtype=np.float64)
    ranks[order] = np.arange(1, order.size + 1)
    # Average ties.
    allv = np.concatenate([clean, carrier])
    _, inv, counts = np.unique(allv, return_inverse=True, return_counts=True)
    csum = np.cumsum(counts)
    start = csum - counts
    avg = (start + csum + 1) / 2.0
    ranks = avg[inv]
    r_carrier = ranks[clean.size:].sum()
    n0, n1 = clean.size, carrier.size
    return float((r_carrier - n1 * (n1 + 1) / 2.0) / (n0 * n1))


# --------------------------------------------------------------------------- #
# Sweep
# --------------------------------------------------------------------------- #


def _score_images(detector: DetectorLike, images: Sequence[np.ndarray]):
    scores, preds = [], []
    for img in images:
        res = detector.predict_gf(img)
        scores.append(float(res.anomaly_score))
        preds.append(bool(res.is_malicious))
    return scores, preds


def _carrier_point(
    detector: DetectorLike,
    clean_states: Sequence[Any],
    clean_scores: Sequence[float],
    clean_preds: Sequence[bool],
    *,
    build: Callable[[Any, bytes, int], Any],
    payload: bytes,
    imsize: int,
    fpr_targets: Sequence[float],
    seed_base: int,
) -> dict[str, Any]:
    carrier_scores, carrier_preds, perts = [], [], []
    for i, clean in enumerate(clean_states):
        modified = build(clean, payload, seed_base + i)
        perts.append(perturbation_stats(clean, modified)["mean_abs_change"])
        img = state_dict_to_gf(modified, imsize=imsize)
        res = detector.predict_gf(img)
        carrier_scores.append(float(res.anomaly_score))
        carrier_preds.append(bool(res.is_malicious))
    metrics = detection_metrics(
        clean_scores, carrier_scores,
        clean_pred=clean_preds, carrier_pred=carrier_preds,
        fpr_targets=fpr_targets,
    )
    metrics["mean_abs_change"] = float(np.mean(perts))
    metrics["realised_entropy"] = shannon_entropy(payload)
    return metrics


def run_evasion_sweep(
    detector: DetectorLike,
    clean_state_dicts: Sequence[Any],
    config: EvasionConfig | None = None,
) -> dict[str, Any]:
    """Run the full X-LSB-vs-QIM evasion comparison on held-out clean models.

    Returns a nested result dict with two experiments:

    * ``perturbation_sweep``: detection metrics vs strength (and the measured
      ``mean_abs_change``) for each method, at ``reference_entropy``.
    * ``entropy_sweep``: detection metrics vs payload entropy for each method,
      at the reference strengths.
    """
    cfg = config or EvasionConfig()
    if len(clean_state_dicts) < 2:
        raise ValueError("Need at least 2 held-out clean models for a comparison.")

    # Clean scores are fixed once per model.
    clean_images = [state_dict_to_gf(sd, imsize=cfg.imsize) for sd in clean_state_dicts]
    clean_scores, clean_preds = _score_images(detector, clean_images)

    ref_payload = make_entropy_payload(
        cfg.payload_bytes, cfg.reference_entropy, seed=cfg.seed
    )

    # ----- perturbation sweep (fixed reference entropy) -----
    xlsb_points = []
    for sev in cfg.xlsb_severities:
        pt = _carrier_point(
            detector, clean_state_dicts, clean_scores, clean_preds,
            build=lambda sd, pl, s, sev=sev: embed_xlsb_carrier(sd, severity=int(sev), payload=pl),
            payload=ref_payload, imsize=cfg.imsize, fpr_targets=cfg.fpr_targets,
            seed_base=cfg.seed + 1000 * int(sev),
        )
        pt["severity"] = int(sev)
        xlsb_points.append(pt)

    qim_points = []
    for rel in cfg.qim_relatives:
        pt = _carrier_point(
            detector, clean_state_dicts, clean_scores, clean_preds,
            build=lambda sd, pl, s, rel=rel: embed_qim_carrier(
                sd, step=qim_step_for_relative(sd, rel), payload=pl, seed=cfg.seed),
            payload=ref_payload, imsize=cfg.imsize, fpr_targets=cfg.fpr_targets,
            seed_base=cfg.seed,
        )
        pt["qim_relative"] = float(rel)
        qim_points.append(pt)

    # ----- entropy sweep (fixed reference strengths) -----
    xlsb_entropy, qim_entropy = [], []
    for h in cfg.entropies:
        payload = make_entropy_payload(cfg.payload_bytes, h, seed=cfg.seed + int(h * 1000))
        pt_x = _carrier_point(
            detector, clean_state_dicts, clean_scores, clean_preds,
            build=lambda sd, pl, s: embed_xlsb_carrier(
                sd, severity=cfg.reference_xlsb_severity, payload=pl),
            payload=payload, imsize=cfg.imsize, fpr_targets=cfg.fpr_targets,
            seed_base=cfg.seed + 7,
        )
        pt_x["target_entropy"] = float(h)
        xlsb_entropy.append(pt_x)
        pt_q = _carrier_point(
            detector, clean_state_dicts, clean_scores, clean_preds,
            build=lambda sd, pl, s: embed_qim_carrier(
                sd, step=qim_step_for_relative(sd, cfg.reference_qim_relative),
                payload=pl, seed=cfg.seed),
            payload=payload, imsize=cfg.imsize, fpr_targets=cfg.fpr_targets,
            seed_base=cfg.seed,
        )
        pt_q["target_entropy"] = float(h)
        qim_entropy.append(pt_q)

    results = {
        "config": {
            "payload_bytes": cfg.payload_bytes,
            "imsize": cfg.imsize,
            "seed": cfg.seed,
            "xlsb_severities": list(cfg.xlsb_severities),
            "qim_relatives": list(cfg.qim_relatives),
            "entropies": list(cfg.entropies),
            "reference_entropy": cfg.reference_entropy,
            "reference_xlsb_severity": cfg.reference_xlsb_severity,
            "reference_qim_relative": cfg.reference_qim_relative,
            "fpr_targets": list(cfg.fpr_targets),
            "n_clean_models": len(clean_state_dicts),
        },
        "clean_native_fpr": float(np.mean(clean_preds)) if clean_preds else float("nan"),
        "perturbation_sweep": {"xlsb": xlsb_points, "qim": qim_points},
        "entropy_sweep": {"xlsb": xlsb_entropy, "qim": qim_entropy},
    }
    results["evasion_delta"] = evasion_delta(results)
    return results


# --------------------------------------------------------------------------- #
# Evasion delta (matched-perturbation gap)
# --------------------------------------------------------------------------- #


def evasion_delta(results: dict[str, Any], metric: str = "roc_auc") -> dict[str, Any]:
    """Detection gap X-LSB minus QIM at matched perturbation budgets.

    Interpolates each method's detection ``metric`` onto a shared
    mean-absolute-change grid (log-spaced over the overlap of the two methods'
    measured perturbation ranges) and reports the gap. A large positive gap
    means the published X-LSB carrier is detected while the blind QIM carrier
    evades at the same perturbation budget.
    """
    xs = results["perturbation_sweep"]["xlsb"]
    qs = results["perturbation_sweep"]["qim"]

    def xy(points):
        pts = [(p["mean_abs_change"], p[metric]) for p in points
               if p["mean_abs_change"] > 0 and np.isfinite(p[metric])]
        pts.sort()
        x = np.array([p[0] for p in pts]); y = np.array([p[1] for p in pts])
        return x, y

    xx, xy_ = xy(xs)
    qx, qy_ = xy(qs)
    if xx.size < 2 or qx.size < 2:
        return {"status": "insufficient_points"}

    lo = max(xx.min(), qx.min())
    hi = min(xx.max(), qx.max())
    if not (hi > lo):
        return {
            "status": "no_perturbation_overlap",
            "xlsb_range": [float(xx.min()), float(xx.max())],
            "qim_range": [float(qx.min()), float(qx.max())],
            "note": "Methods never reach the same mean_abs_change; widen "
                    "xlsb_severities / qim_relatives so the ranges overlap.",
        }

    grid = np.geomspace(lo, hi, 16)
    xi = np.interp(np.log(grid), np.log(xx), xy_)
    qi = np.interp(np.log(grid), np.log(qx), qy_)
    gap = xi - qi
    j = int(np.argmax(gap))
    return {
        "status": "ok",
        "metric": metric,
        "matched_perturbation_grid": grid.tolist(),
        "xlsb_metric_on_grid": xi.tolist(),
        "qim_metric_on_grid": qi.tolist(),
        "gap_on_grid": gap.tolist(),
        "max_gap": float(gap[j]),
        "max_gap_at_mean_abs_change": float(grid[j]),
        "mean_gap": float(gap.mean()),
    }


# --------------------------------------------------------------------------- #
# Plots
# --------------------------------------------------------------------------- #


def plot_evasion_results(results: dict[str, Any], out_dir: str, metric: str = "roc_auc") -> list[str]:
    """Write detection-vs-perturbation and detection-vs-entropy PNGs."""
    import os

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(out_dir, exist_ok=True)
    paths = []

    # Perturbation sweep
    ps = results["perturbation_sweep"]
    fig, ax = plt.subplots(figsize=(6, 4))
    for name, key, marker in (("X-LSB (EvilModel)", "xlsb", "o"), ("QIM (blind)", "qim", "s")):
        pts = sorted(ps[key], key=lambda p: p["mean_abs_change"])
        x = [p["mean_abs_change"] for p in pts]
        y = [p[metric] for p in pts]
        ax.plot(x, y, marker=marker, label=name)
    ax.set_xscale("log")
    ax.set_xlabel("mean absolute weight change")
    ax.set_ylabel(metric)
    ax.set_title("Detection vs perturbation budget")
    ax.axhline(0.5, color="grey", ls="--", lw=0.8)
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    p1 = os.path.join(out_dir, "detection_vs_perturbation.png")
    fig.tight_layout(); fig.savefig(p1, dpi=130); plt.close(fig); paths.append(p1)

    # Entropy sweep
    es = results["entropy_sweep"]
    fig, ax = plt.subplots(figsize=(6, 4))
    for name, key, marker in (("X-LSB (EvilModel)", "xlsb", "o"), ("QIM (blind)", "qim", "s")):
        pts = sorted(es[key], key=lambda p: p["target_entropy"])
        x = [p["target_entropy"] for p in pts]
        y = [p[metric] for p in pts]
        ax.plot(x, y, marker=marker, label=name)
    ax.set_xlabel("payload entropy (bits/byte)")
    ax.set_ylabel(metric)
    ax.set_title("Detection vs payload entropy")
    ax.axhline(0.5, color="grey", ls="--", lw=0.8)
    ax.legend()
    ax.grid(True, alpha=0.3)
    p2 = os.path.join(out_dir, "detection_vs_entropy.png")
    fig.tight_layout(); fig.savefig(p2, dpi=130); plt.close(fig); paths.append(p2)
    return paths
