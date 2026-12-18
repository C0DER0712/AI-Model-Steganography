#!/usr/bin/env python3
"""Run the X-LSB-vs-QIM SRNet evasion comparison on a held-out model zoo.

Given a trained Model X-Ray FSL detector and a directory of **held-out** clean
checkpoints (independent of the detector's training sources — see
:mod:`scripts.build_model_zoo`), this sweeps both carrier families across a
perturbation budget and a payload-entropy range, then reports the evasion
delta (detection gap at matched perturbation) and writes plots.

Example::

    python scripts/run_evasion_experiment.py \
        --detector-dir outputs/detector/fsl_detector \
        --clean-dir outputs/model_zoo_heldout \
        --payload-size 64KB --output-dir outputs/evasion

The detector is loaded and run in inference only, so this stage is CPU-capable;
training the detector (scripts/train_detector.py) is the GPU-heavy step.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluation.evasion import EvasionConfig, plot_evasion_results, run_evasion_sweep
from evaluation.fsl_detector import FSLConfig, FSLDetector
from utils.detector_data import list_checkpoints, load_state_dict
from utils.entropy import default_entropy_levels
from utils.payload import SUPPORTED_PAYLOAD_SIZES


def _int_list(text: str) -> list[int]:
    return [int(x) for x in text.split(",") if x.strip()]


def _float_list(text: str) -> list[float]:
    return [float(x) for x in text.split(",") if x.strip()]


def main() -> int:
    p = argparse.ArgumentParser(description="SRNet evasion: X-LSB vs blind QIM.")
    p.add_argument("--detector-dir", type=Path, required=True,
                   help="Directory with srnet.pt + classifier.pt (from train_detector.py).")
    p.add_argument("--clean-dir", type=Path, required=True,
                   help="Directory of held-out clean checkpoints (disjoint from detector training).")
    p.add_argument("--payload-size", choices=tuple(SUPPORTED_PAYLOAD_SIZES), default="64KB")
    p.add_argument("--imsize", type=int, default=256)
    p.add_argument("--output-dir", type=Path, default=Path("outputs/evasion"))
    p.add_argument("--xlsb-severities", default="1,2,4,8,12,16,20,23")
    p.add_argument("--qim-relatives", default="0.03,0.1,0.3,1.0,3.0")
    p.add_argument("--entropies", default=",".join(str(h) for h in default_entropy_levels()))
    p.add_argument("--reference-entropy", type=float, default=8.0)
    p.add_argument("--reference-xlsb-severity", type=int, default=20)
    p.add_argument("--reference-qim-relative", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=20261216)
    p.add_argument("--device", default="auto")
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

    clean_paths = list_checkpoints(args.clean_dir)
    if len(clean_paths) < 2:
        raise SystemExit(
            f"Found {len(clean_paths)} held-out checkpoint(s); need >= 2 for a comparison."
        )
    clean_states = [load_state_dict(path) for path in clean_paths]
    print(f"Loaded {len(clean_states)} held-out clean models from {args.clean_dir}")

    cfg = EvasionConfig(
        payload_bytes=SUPPORTED_PAYLOAD_SIZES[args.payload_size],
        imsize=args.imsize, seed=args.seed,
        xlsb_severities=tuple(_int_list(args.xlsb_severities)),
        qim_relatives=tuple(_float_list(args.qim_relatives)),
        entropies=tuple(_float_list(args.entropies)),
        reference_entropy=args.reference_entropy,
        reference_xlsb_severity=args.reference_xlsb_severity,
        reference_qim_relative=args.reference_qim_relative,
    )
    results = run_evasion_sweep(detector, clean_states, cfg)
    results["held_out_sources"] = [str(p) for p in clean_paths]
    results["payload_size"] = args.payload_size
    results["detector_dir"] = str(args.detector_dir)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_json = args.output_dir / "evasion_results.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")

    plots: list[str] = []
    if not args.no_plots:
        plots = plot_evasion_results(results, str(args.output_dir))

    delta = results["evasion_delta"]
    print("\n=== Evasion delta (X-LSB detection minus QIM detection, matched perturbation) ===")
    if delta.get("status") == "ok":
        print(f"  max gap          : {delta['max_gap']:.3f} (AUC) "
              f"at mean|dw|={delta['max_gap_at_mean_abs_change']:.2e}")
        print(f"  mean gap on grid : {delta['mean_gap']:.3f}")
    else:
        print(f"  status: {delta.get('status')} — {delta.get('note', '')}")
    print(f"\nWrote {out_json}")
    for pth in plots:
        print(f"Wrote {pth}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
