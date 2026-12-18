#!/usr/bin/env python3
"""Head-to-head SRNet evasion: clean vs X-LSB vs plain QIM vs hybrid (QIM+shaping).

The hybrid carrier (:mod:`utils.hybrid_shaping`) keeps QIM's byte-exact recovery
and adds a detector-aware shaping pass that nudges each weight *inside* its QIM
decision region to lower the steganalytic residual. This script measures, on a
**held-out** clean model zoo, whether that shaping actually buys evasion against
a trained Model X-Ray SRNet detector — compared at a *fixed QIM strength*, so
plain QIM and hybrid share an identical recovery guarantee and base perturbation
footprint and differ only by the shaping.

Honest adversary model: the shaping optimises against a white-box
``DifferentiableDetector`` **surrogate** (its fixed SRNet high-pass front-end);
the scoring detector is the independently *trained* FSL SRNet. A positive
hybrid-over-QIM gap is therefore a *transfer* result, not a train-on-test one.

All payloads are benign bytes. Nothing here creates or runs malware.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluation.differentiable_detector import (
    DifferentiableDetectorConfig,
    build_differentiable_detector,
)
from evaluation.evasion import detection_metrics
from evaluation.fsl_detector import FSLConfig, FSLDetector
from utils.detector_carriers import (
    decode_qim_carrier,
    embed_qim_carrier,
    embed_xlsb_carrier,
    perturbation_stats,
    qim_step_for_relative,
)
from utils.detector_data import list_checkpoints, load_state_dict, state_dict_to_gf
from utils.entropy import make_entropy_payload
from utils.hybrid_shaping import HybridShapingConfig, embed_hybrid_carrier
from utils.payload import SUPPORTED_PAYLOAD_SIZES


def _score(detector: FSLDetector, state_dict, imsize: int) -> tuple[float, bool]:
    res = detector.predict_gf(state_dict_to_gf(state_dict, imsize=imsize))
    return float(res.anomaly_score), bool(res.is_malicious)


def main() -> int:
    p = argparse.ArgumentParser(description="Hybrid QIM+shaping vs QIM vs X-LSB evasion.")
    p.add_argument("--detector-dir", type=Path, required=True,
                   help="Directory with srnet.pt + classifier.pt (from train_detector.py).")
    p.add_argument("--clean-dir", type=Path, required=True,
                   help="Held-out clean checkpoints (disjoint from detector training).")
    p.add_argument("--payload-size", choices=tuple(SUPPORTED_PAYLOAD_SIZES), default="64KB")
    p.add_argument("--imsize", type=int, default=256)
    p.add_argument("--qim-relative", type=float, default=1.0,
                   help="QIM step as a fraction of each model's weight std (same for QIM and hybrid).")
    p.add_argument("--xlsb-severity", type=int, default=20,
                   help="Matched X-LSB severity (mantissa LSBs) for the published baseline.")
    p.add_argument("--entropy", type=float, default=8.0, help="Payload entropy (bits/byte).")
    p.add_argument("--margin", type=float, default=0.2,
                   help="Shaping bound as a fraction of step (<0.25 keeps recovery exact).")
    p.add_argument("--shaping-steps", type=int, default=40)
    p.add_argument("--shaping-lr", type=float, default=0.05)
    p.add_argument("--shaping-objective", default="residual",
                   choices=("residual", "logit", "both"))
    p.add_argument("--seed", type=int, default=20261216)
    p.add_argument("--device", default="auto")
    p.add_argument("--output-dir", type=Path, default=Path("outputs/hybrid_evasion"))
    p.add_argument("--no-plots", action="store_true")
    args = p.parse_args()

    srnet_path = args.detector_dir / "srnet.pt"
    classifier_path = args.detector_dir / "classifier.pt"
    for path in (srnet_path, classifier_path):
        if not path.exists():
            raise SystemExit(f"Missing detector artefact: {path}")

    detector = FSLDetector.load(
        srnet_path, classifier_path,
        config=FSLConfig(imsize=args.imsize, device=args.device),
    )

    device = args.device
    if device == "auto":
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
    surrogate = build_differentiable_detector(DifferentiableDetectorConfig())
    shaping_cfg = HybridShapingConfig(
        margin=args.margin, steps=args.shaping_steps, lr=args.shaping_lr,
        objective=args.shaping_objective,
    )

    clean_paths = list_checkpoints(args.clean_dir)
    if len(clean_paths) < 2:
        raise SystemExit(f"Found {len(clean_paths)} held-out checkpoint(s); need >= 2.")
    clean_states = [load_state_dict(path) for path in clean_paths]
    print(f"Loaded {len(clean_states)} held-out clean models from {args.clean_dir}")

    payload_bytes = SUPPORTED_PAYLOAD_SIZES[args.payload_size]
    payload = make_entropy_payload(payload_bytes, args.entropy, seed=args.seed)

    clean_scores, clean_preds = [], []
    xlsb_scores, xlsb_preds, xlsb_pert = [], [], []
    qim_scores, qim_preds, qim_pert = [], [], []
    hyb_scores, hyb_preds, hyb_pert = [], [], []
    shaping_reports, recovery_ok = [], []

    for i, clean in enumerate(clean_states):
        cs, cp = _score(detector, clean, args.imsize)
        clean_scores.append(cs); clean_preds.append(cp)

        xl = embed_xlsb_carrier(clean, severity=args.xlsb_severity, payload=payload)
        xs, xp = _score(detector, xl, args.imsize)
        xlsb_scores.append(xs); xlsb_preds.append(xp)
        xlsb_pert.append(perturbation_stats(clean, xl)["mean_abs_change"])

        step = qim_step_for_relative(clean, args.qim_relative)
        qm = embed_qim_carrier(clean, step=step, payload=payload, seed=args.seed)
        qs, qp = _score(detector, qm, args.imsize)
        qim_scores.append(qs); qim_preds.append(qp)
        qim_pert.append(perturbation_stats(clean, qm)["mean_abs_change"])

        hy, info = embed_hybrid_carrier(
            clean, step=step, payload=payload, seed=args.seed,
            detector=surrogate, config=shaping_cfg, device=device,
        )
        hs, hp = _score(detector, hy, args.imsize)
        hyb_scores.append(hs); hyb_preds.append(hp)
        hyb_pert.append(perturbation_stats(clean, hy)["mean_abs_change"])
        shaping_reports.append(info)

        # Receiver-only exact-recovery check on every hybrid carrier.
        rec = decode_qim_carrier(hy, step=step, seed=args.seed, num_payload_bytes=len(payload))
        recovery_ok.append(rec == payload)
        print(f"  [{i+1}/{len(clean_states)}] {clean_paths[i].name}: "
              f"clean={cs:.3f} xlsb={xs:.3f} qim={qs:.3f} hybrid={hs:.3f} "
              f"| exact_recovery={rec == payload} resid_drop="
              f"{info['residual_drop_frac']*100:.1f}%")

    def metrics(carrier_scores, carrier_preds):
        return detection_metrics(
            clean_scores, carrier_scores,
            clean_pred=clean_preds, carrier_pred=carrier_preds,
            fpr_targets=(0.01, 0.05),
        )

    m_x, m_q, m_h = (
        metrics(xlsb_scores, xlsb_preds),
        metrics(qim_scores, qim_preds),
        metrics(hyb_scores, hyb_preds),
    )

    results = {
        "config": {
            "payload_size": args.payload_size, "imsize": args.imsize,
            "qim_relative": args.qim_relative, "xlsb_severity": args.xlsb_severity,
            "entropy": args.entropy, "margin": args.margin,
            "shaping_steps": args.shaping_steps, "shaping_lr": args.shaping_lr,
            "shaping_objective": args.shaping_objective, "seed": args.seed,
            "n_clean_models": len(clean_states),
        },
        "all_hybrid_recovery_exact": bool(all(recovery_ok)),
        "mean_abs_change": {
            "xlsb": float(np.mean(xlsb_pert)),
            "qim": float(np.mean(qim_pert)),
            "hybrid": float(np.mean(hyb_pert)),
        },
        "mean_residual_drop_frac": float(
            np.mean([r["residual_drop_frac"] for r in shaping_reports])
        ),
        "detection": {"xlsb": m_x, "qim": m_q, "hybrid": m_h},
        "evasion": {
            # Positive = the named carrier evades better (lower detector AUC).
            "qim_over_xlsb_auc_gain": float(m_x["roc_auc"] - m_q["roc_auc"]),
            "hybrid_over_qim_auc_gain": float(m_q["roc_auc"] - m_h["roc_auc"]),
            "hybrid_over_xlsb_auc_gain": float(m_x["roc_auc"] - m_h["roc_auc"]),
        },
        "held_out_sources": [str(p) for p in clean_paths],
        "detector_dir": str(args.detector_dir),
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_json = args.output_dir / "hybrid_evasion_results.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("\n=== Detection AUC (held-out, lower = better evasion) ===")
    for name, m in (("X-LSB", m_x), ("QIM", m_q), ("Hybrid", m_h)):
        print(f"  {name:7s}: AUC={m['roc_auc']:.3f}  TPR@1%={m['tpr_at_fpr']['0.01']:.2f}  "
              f"TPR@5%={m['tpr_at_fpr']['0.05']:.2f}")
    print(f"\n  hybrid over QIM  AUC gain: {results['evasion']['hybrid_over_qim_auc_gain']:+.3f}")
    print(f"  hybrid over XLSB AUC gain: {results['evasion']['hybrid_over_xlsb_auc_gain']:+.3f}")
    print(f"  all hybrid carriers recovered byte-exact: {results['all_hybrid_recovery_exact']}")
    print(f"  mean SRNet residual drop from shaping: {results['mean_residual_drop_frac']*100:.1f}%")

    if not args.no_plots:
        _plot(results, args.output_dir)
    print(f"\nWrote {out_json}")
    return 0


def _plot(results: dict, out_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = ["X-LSB", "QIM", "Hybrid"]
    auc = [results["detection"][k]["roc_auc"] for k in ("xlsb", "qim", "hybrid")]
    tpr = [results["detection"][k]["tpr_at_fpr"]["0.01"] for k in ("xlsb", "qim", "hybrid")]
    x = np.arange(len(names)); w = 0.38
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(x - w / 2, auc, w, label="ROC-AUC")
    ax.bar(x + w / 2, tpr, w, label="TPR@1%FPR")
    ax.axhline(0.5, color="grey", ls="--", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(names)
    ax.set_ylabel("detectability (lower = better evasion)")
    ax.set_title("SRNet detection: X-LSB vs QIM vs Hybrid (matched QIM strength)")
    ax.legend(); ax.grid(True, axis="y", alpha=0.3)
    path = out_dir / "hybrid_detection_bars.png"
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)
    print(f"Wrote {path}")


if __name__ == "__main__":
    raise SystemExit(main())
