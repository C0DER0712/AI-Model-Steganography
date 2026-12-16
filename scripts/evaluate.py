#!/usr/bin/env python3
"""Evaluation entry point for the steganographic embedding pipeline.

Loads a trained checkpoint, runs the full evaluation suite, and writes all
metrics and figures to an output directory.  Evaluation covers:

  1. Payload recovery — BER, reconstruction accuracy.
  2. Optional clean-vs-modified detection metrics from a trained SRNet/FSL detector.
  3. Embedding capacity — bits per parameter, embedding rate.
  4. Accuracy drop — top-1 / top-5 classification accuracy change (when an
     image dataset is available).

Usage
-----

    python scripts/evaluate.py \\
        --checkpoint outputs/run_01/checkpoints/best.pt \\
        --host-model resnet18 \\
        --payload-size 128KB \\
        --num-samples 64 \\
        --output-dir outputs/run_01/eval

The script also supports evaluating the pipeline in its initial (untrained)
state to provide a baseline comparison:

    python scripts/evaluate.py \\
        --host-model resnet18 \\
        --payload-size 128KB \\
        --baseline-only

Include real accuracy-drop metrics on CIFAR-10's held-out test set:

    python scripts/evaluate.py \\
        --checkpoint outputs/run_01/checkpoints/best.pt \\
        --host-model resnet18 \\
        --num-classes 10 \\
        --dataset cifar10 \\
        --data-root ./data \\
        --output-dir outputs/run_01/eval

"""

from __future__ import annotations

import argparse
import io
import json
import logging
import re
import sys
from dataclasses import fields
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import copy

import torch
import numpy as np
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import CIFAR10

from evaluation.accuracy import evaluate_accuracy_drop
from evaluation.capacity import compute_capacity
from evaluation.detector import ModelXRayDetector
from evaluation.metrics import evaluate_detector_from_weights
from evaluation.plotting import plot_metrics_summary
from models.decoder import DecoderConfig
from models.encoder import EncoderConfig
from models.pipeline import EmbeddingPipeline, PipelineConfig
from evaluation.differentiable_detector import DifferentiableDetectorConfig
from training.dataset import SyntheticWeightDataset
from utils.config import load_config
from utils.logging import configure_logging
from utils.payload import SUPPORTED_PAYLOAD_SIZES, generate_payload, payload_to_tensor
from utils.seed import set_seed
from utils.weights import extract_parameters, flatten_weights, load_modified_weights, restore_weights
from utils.representation import weights_to_float_image, weights_to_channels


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a trained steganographic embedding pipeline.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Path to a trained pipeline checkpoint (.pt).  "
             "If omitted, evaluates the untrained baseline.",
    )
    parser.add_argument(
        "--config", type=Path, default=None,
        help="Training TOML config used to construct the matching encoder/decoder architecture.",
    )
    parser.add_argument(
        "--host-model",
        choices=["resnet18", "resnet50", "mobilenet_v2", "vgg16"],
        default="resnet18",
    )
    parser.add_argument(
        "--payload-size",
        choices=["64KB", "128KB", "256KB", "512KB", "1MB"],
        default="128KB",
    )
    parser.add_argument(
        "--num-classes",
        type=int,
        default=1000,
        help="Number of host model output classes. Set to 10 when using "
             "--dataset cifar10.",
    )
    parser.add_argument(
        "--host-checkpoint", type=Path, default=None,
        help="Trained host-model checkpoint (required for task-specific class heads).",
    )
    parser.add_argument(
        "--detector-srnet", type=Path, default=None,
        help="Optional trained Model X-Ray SRNet checkpoint.",
    )
    parser.add_argument(
        "--detector-classifier", type=Path, default=None,
        help="Optional trained Model X-Ray FSL classifier/centroid checkpoint.",
    )
    parser.add_argument(
        "--detector-image-size", type=int, default=256,
        help="GF image side used by the trained detector (train_detector.py defaults to 256).",
    )
    parser.add_argument(
        "--detector-training-distribution",
        choices=["unspecified", "benign_random_lsb_surrogate", "learned_encoder_carriers", "other"],
        default="unspecified",
        help="Provenance label for the supplied detector checkpoint; this is metadata, not verified automatically.",
    )
    parser.add_argument(
        "--dataset",
        choices=["synthetic", "cifar10"],
        default="synthetic",
        help="Image source for the accuracy-drop metric. 'synthetic' skips "
             "accuracy-drop entirely (no real images available). 'cifar10' "
             "evaluates top-1/top-5 accuracy drop on the real CIFAR-10 test "
             "split. (default: synthetic)",
    )
    parser.add_argument(
        "--image-size", type=int, default=None,
        help="Host input image side; defaults to the training TOML value or 224.",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("./data"),
        help="Directory to download/cache CIFAR-10 into. Ignored for "
             "'synthetic'. (default: ./data)",
    )
    parser.add_argument(
        "--accuracy-batch-size",
        type=int,
        default=64,
        help="Batch size for the CIFAR-10 accuracy-drop pass.",
    )
    parser.add_argument(
        "--accuracy-max-batches",
        type=int,
        default=None,
        help="Optional cap on the number of CIFAR-10 test batches evaluated "
             "for accuracy drop (full 10k-image test set if omitted — can "
             "be slow on CPU).",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=32,
        help="Number of payload samples to evaluate.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/eval"),
        help="Directory for evaluation results and figures.",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument(
        "--baseline-only",
        action="store_true",
        help="Evaluate the untrained pipeline as a baseline.",
    )

    return parser.parse_args(argv)


def _error_pattern_metrics(
    payload_bits_list: list[torch.Tensor],
    decoded_bits_list: list[torch.Tensor],
) -> dict[str, object]:
    """Summarize BER dependence and payload-position variation descriptively.

    This is a diagnostic, not a formal independence test. Each sequence is
    analyzed separately so adjacent pairs and runs never cross sample edges.
    """
    if len(payload_bits_list) != len(decoded_bits_list) or not payload_bits_list:
        raise ValueError("Expected equally sized, non-empty payload and decoded lists")

    run_count_by_length: dict[int, int] = {}
    position_error_counts: np.ndarray | None = None
    position_error_rates_by_run: np.ndarray | None = None
    position_widths: np.ndarray | None = None
    bit_count = 0
    error_count = 0
    pair_count = 0
    pair_slots = 0
    run_count = 0
    max_run_length = 0
    expected_iid_pair_count = 0.0
    sequence_length: int | None = None
    for run_index, (original, recovered) in enumerate(
        zip(payload_bits_list, decoded_bits_list)
    ):
        original_np = original.detach().cpu().numpy().reshape(-1)
        recovered_np = recovered.detach().cpu().numpy().reshape(-1)
        n = min(original_np.size, recovered_np.size)
        if n == 0:
            raise ValueError("Payload sequences must contain at least one bit")
        if sequence_length is None:
            sequence_length = n
            num_position_bins = min(256, n)
            position_edges = np.linspace(
                0, n, num_position_bins + 1, dtype=np.int64
            )
            position_widths = np.diff(position_edges)
            position_error_counts = np.zeros(num_position_bins, dtype=np.float64)
            position_error_rates_by_run = np.zeros(
                (len(payload_bits_list), num_position_bins), dtype=np.float64
            )
        elif n != sequence_length:
            raise ValueError("All payload runs must have the same bit length")
        errors = (original_np[:n] != recovered_np[:n]).astype(np.uint8)
        sample_error_count = int(errors.sum())
        sample_ber = sample_error_count / n
        error_count += sample_error_count
        bit_count += n
        expected_iid_pair_count += max(0, n - 1) * sample_ber ** 2
        pair_count += int(np.count_nonzero(errors[:-1] & errors[1:]))
        pair_slots += max(0, n - 1)
        assert position_widths is not None
        for bin_index, (start, end) in enumerate(zip(position_edges[:-1], position_edges[1:])):
            position_error_counts[bin_index] += errors[start:end].sum()
            position_error_rates_by_run[run_index, bin_index] = float(
                errors[start:end].mean()
            )
        padded = np.pad(errors, (1, 1), constant_values=0)
        padded = padded.astype(np.int8, copy=False)
        starts = np.flatnonzero(np.diff(padded) == 1)
        ends = np.flatnonzero(np.diff(padded) == -1)
        lengths, counts = np.unique(ends - starts, return_counts=True)
        run_count += int(counts.sum())
        if lengths.size:
            max_run_length = max(max_run_length, int(lengths[-1]))
        for length, count in zip(lengths, counts):
            key = int(length)
            run_count_by_length[key] = run_count_by_length.get(key, 0) + int(count)

    sample_count = len(payload_bits_list)
    assert (
        sequence_length is not None
        and position_widths is not None
        and position_error_counts is not None
        and position_error_rates_by_run is not None
    )
    observed_ber = error_count / bit_count
    pair_rate = pair_count / pair_slots if pair_slots else 0.0
    iid_pair_rate = expected_iid_pair_count / pair_slots if pair_slots else 0.0
    conditional_pair_rate = pair_count / error_count if error_count else 0.0
    iid_conditional_pair_rate = (
        expected_iid_pair_count / error_count if error_count else 0.0
    )
    position_error_rates = position_error_counts / (position_widths * sample_count)
    iid_position_sampling_std = float(
        np.sqrt(
            observed_ber * (1.0 - observed_ber)
            / float(np.mean(position_widths * sample_count))
        )
    )
    half = sample_count // 2
    split_half_stability: dict[str, object] | None = None
    if half > 0 and sample_count - half > 0:
        first_half_rates = position_error_rates_by_run[:half].mean(axis=0)
        second_half_rates = position_error_rates_by_run[half:].mean(axis=0)
        if first_half_rates.std() > 0 and second_half_rates.std() > 0:
            correlation = float(np.corrcoef(first_half_rates, second_half_rates)[0, 1])
        else:
            correlation = None
        top_count = max(1, int(np.ceil(position_error_rates.size * 0.1)))
        first_top = set(np.argsort(first_half_rates)[-top_count:].tolist())
        second_top = set(np.argsort(second_half_rates)[-top_count:].tolist())
        first_bottom = set(np.argsort(first_half_rates)[:top_count].tolist())
        second_bottom = set(np.argsort(second_half_rates)[:top_count].tolist())
        split_half_stability = {
            "runs_per_half": [half, sample_count - half],
            "pearson_correlation_of_bin_rates": correlation,
            "top_decile_bin_overlap_fraction": len(first_top & second_top) / top_count,
            "bottom_decile_bin_overlap_fraction": len(first_bottom & second_bottom) / top_count,
        }
    p95_rank = int(np.ceil(0.95 * run_count))
    cumulative_runs = 0
    run_length_p95 = 0
    for length, count in sorted(run_count_by_length.items()):
        cumulative_runs += count
        if cumulative_runs >= p95_rank:
            run_length_p95 = length
            break
    expected_iid_run_p95 = (
        int(np.ceil(np.log(0.05) / np.log(observed_ber)))
        if 0.0 < observed_ber < 1.0 else None
    )

    return {
        "status": "descriptive_diagnostic_not_a_formal_independence_test",
        "payload_runs": sample_count,
        "bits_per_run": int(sequence_length),
        "adjacent_error_pair_rate": pair_rate,
        "iid_expected_adjacent_pair_rate_at_observed_ber": iid_pair_rate,
        "adjacent_error_pair_rate_excess_over_iid": pair_rate - iid_pair_rate,
        "probability_next_bit_is_error_given_error": conditional_pair_rate,
        "iid_expected_next_bit_error_probability": iid_conditional_pair_rate,
        "error_run_lengths": {
            "count": run_count,
            "mean": error_count / run_count if run_count else 0.0,
            "p95": run_length_p95,
            "max": max_run_length,
            "iid_expected_mean_at_observed_ber": (
                1.0 / (1.0 - observed_ber) if observed_ber < 1.0 else None
            ),
            "iid_expected_p95_at_observed_ber": expected_iid_run_p95,
        },
        "per_position_error_rate_across_payload_runs": {
            "equal_width_bins": int(position_error_rates.size),
            "bits_per_bin": position_widths.astype(int).tolist(),
            "mean": float(position_error_rates.mean()),
            "std": float(position_error_rates.std()),
            "iid_sampling_std_reference": iid_position_sampling_std,
            "std_to_iid_sampling_std_ratio": (
                float(position_error_rates.std() / iid_position_sampling_std)
                if iid_position_sampling_std > 0 else None
            ),
            "p95": float(np.quantile(position_error_rates, 0.95)),
            "p99": float(np.quantile(position_error_rates, 0.99)),
            "max": float(position_error_rates.max()),
            "bin_error_rates": position_error_rates.round(8).tolist(),
            "split_half_stability": split_half_stability,
            "note": "Position rates are noisy when few payload runs are evaluated.",
        },
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    configure_logging(level="DEBUG" if args.verbose else "INFO")
    logger = logging.getLogger(__name__)
    set_seed(args.seed)

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "figures").mkdir(exist_ok=True)

    payload_size_str = args.payload_size
    payload_bits = SUPPORTED_PAYLOAD_SIZES[payload_size_str] * 8

    # Load the trainer metadata before construction so the architecture
    # (notably bits_per_pixel and adaptive-capacity layers) matches training.
    ckpt = None
    if args.checkpoint is not None and not args.baseline_only:
        logger.info("Loading checkpoint metadata from %s", args.checkpoint)
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    saved_pipeline_cfg = (
        ckpt.get("config", {}).get("pipeline", {}) if isinstance(ckpt, dict) else {}
    )
    experiment_config = None
    if args.config is not None:
        experiment_config = load_config(args.config)
        pipeline_cfg = _pipeline_config_from_toml(
            experiment_config,
            host_model=args.host_model,
            num_classes=args.num_classes,
            host_checkpoint=args.host_checkpoint,
            payload_bits=payload_bits,
        )
        logger.info("Constructed evaluation architecture from %s", args.config)
    else:
        if not saved_pipeline_cfg.get("encoder"):
            logger.info(
                "Checkpoint has no saved PipelineConfig; inferring encoder/decoder "
                "structure from its tensor shapes."
            )
        pipeline_cfg = _pipeline_config_for_evaluation(
            saved_pipeline_cfg,
            state_dict=(ckpt.get("model", ckpt) if isinstance(ckpt, dict) else None),
            host_model=args.host_model,
            num_classes=args.num_classes,
            host_checkpoint=args.host_checkpoint,
            payload_bits=payload_bits,
        )
    if saved_pipeline_cfg and saved_pipeline_cfg.get("payload_bits") not in (None, payload_bits):
        raise ValueError(
            f"Requested {payload_size_str} ({payload_bits:,} bits), but the checkpoint "
            f"was trained for {saved_pipeline_cfg['payload_bits']:,} bits. Use the "
            "matching --payload-size."
        )
    pipeline = EmbeddingPipeline(pipeline_cfg)
    device = _resolve_device(args.device)
    pipeline = pipeline.to(device)
    pipeline.eval()

    if ckpt is not None:
        state = ckpt.get("model", ckpt)
        pipeline.load_state_dict(state, strict=True)
        logger.info("Checkpoint loaded.")
    else:
        logger.info("No checkpoint provided — evaluating untrained baseline.")

    # ---- Generate payloads and encode them ----
    logger.info("Encoding %d payloads…", args.num_samples)

    original_weight_list: list[torch.Tensor] = []
    modified_weight_list: list[torch.Tensor] = []
    payload_bits_list: list[torch.Tensor] = []
    decoded_bits_list: list[torch.Tensor] = []

    weight_records = extract_parameters(pipeline.host_model.model)
    flat_weights_cpu = flatten_weights(weight_records)
    _, norm_stats = weights_to_float_image(flat_weights_cpu)

    with torch.no_grad():
        for i in range(args.num_samples):
            payload = generate_payload(payload_size_str, seed=args.seed + i)
            bits = payload_to_tensor(payload).to(device=device, dtype=torch.float32)

            modified_repr, original_repr = pipeline.encode(bits)
            original_weight_list.append(flat_weights_cpu.clone())

            # Reconstruct flat modified weights for detector evaluation.
            # The representation is now a single-channel float image in
            # normalised [-1, 1] space; invert with the host model's stats.
            from utils.representation import float_image_to_weights
            modified_flat = float_image_to_weights(
                modified_repr[0].detach().cpu(),
                mean=norm_stats.mean,
                scale=norm_stats.scale,
                num_values=flat_weights_cpu.numel(),
            )
            # Simulate a saved FP32 state_dict: load the reconstructed
            # parameters into a fresh host model, then re-extract them before
            # decoding. This prevents the in-memory encoder tensor from
            # bypassing serialization/reconstruction effects.
            roundtrip_model = copy.deepcopy(pipeline.host_model.model)
            load_modified_weights(
                roundtrip_model,
                restore_weights(modified_flat, weight_records),
                strict=True,
            )
            serialized = io.BytesIO()
            torch.save(roundtrip_model.state_dict(), serialized)
            serialized.seek(0)
            saved_state = torch.load(serialized, map_location="cpu", weights_only=True)
            roundtrip_model = copy.deepcopy(pipeline.host_model.model).cpu()
            roundtrip_model.load_state_dict(saved_state, strict=True)
            roundtrip_flat = flatten_weights(extract_parameters(roundtrip_model))
            if pipeline.config.reference_decoding:
                # Keyed/reference mode uses the original host's normalization
                # and subtracts the original representation in pipeline.decode.
                reference_side = original_repr.shape[-1]
                normalized_flat = (
                    roundtrip_flat - norm_stats.mean
                ) / norm_stats.scale
                if normalized_flat.numel() < reference_side * reference_side:
                    normalized_flat = torch.nn.functional.pad(
                        normalized_flat,
                        (0, reference_side * reference_side - normalized_flat.numel()),
                    )
                roundtrip_repr = normalized_flat.reshape(
                    1, 1, reference_side, reference_side
                ).to(device)
            if pipeline.config.reference_decoding:
                roundtrip_decoded = pipeline.decode(
                    roundtrip_repr, original_repr, payload_bits
                )
            else:
                # Blind mode: exactly what scripts/decode_blind.py does. The
                # decoder receives only the reloaded modified FP32 weights
                # (plus its own trained parameters / shared key).
                roundtrip_decoded = pipeline.decode_flat_weights(
                    roundtrip_flat, payload_bits
                )
            decoded = roundtrip_decoded
            modified_weight_list.append(roundtrip_flat.cpu())
            payload_bits_list.append(bits.cpu().to(dtype=torch.uint8))
            decoded_bits_list.append(decoded[0])

    # ---- Payload recovery metrics ----
    bers: list[float] = []
    for orig, rec in zip(payload_bits_list, decoded_bits_list):
        orig_trim = orig[:payload_bits]
        rec_trim = rec[:payload_bits]
        n = min(orig_trim.numel(), rec_trim.numel())
        errors = int((orig_trim[:n] != rec_trim[:n]).sum().item())
        bers.append(errors / n if n > 0 else 0.0)

    mean_ber = float(np.mean(bers))
    mean_accuracy = 1.0 - mean_ber
    error_structure = _error_pattern_metrics(payload_bits_list, decoded_bits_list)

    logger.info("Payload recovery — BER: %.4f, Accuracy: %.4f", mean_ber, mean_accuracy)
    logger.info(
        "Error dependence — adjacent pair rate: %.5f (i.i.d. reference %.5f), "
        "error-run stats: %s",
        error_structure["adjacent_error_pair_rate"],
        error_structure["iid_expected_adjacent_pair_rate_at_observed_ber"],
        error_structure["error_run_lengths"],
    )

    # ---- Embedding capacity ----
    capacity = compute_capacity(
        pipeline.host_model.model,
        payload_bits,
        bit_error_rate=mean_ber,
    )
    logger.info("%s", capacity)

    # ---- Optional trained detector evaluation ----
    trained_detector = args.detector_srnet is not None or args.detector_classifier is not None
    if trained_detector and (args.detector_srnet is None or args.detector_classifier is None):
        raise ValueError("Pass both --detector-srnet and --detector-classifier for trained FSL evaluation.")
    det_metrics = None
    if trained_detector:
        logger.info("Running trained Model X-Ray SRNet/FSL detector…")
        detector = ModelXRayDetector(
            srnet_weights_path=args.detector_srnet,
            centroid_path=args.detector_classifier,
            device=args.device,
            image_size=args.detector_image_size,
        )
        # The wrapper can fall back after missing files, unavailable modules, or
        # load errors. Never report that fallback as trained-detector evidence.
        if not detector.use_srnet:
            raise RuntimeError(
                "Trained detector evaluation was requested, but SRNet/FSL did not "
                "load. Check the checkpoint paths and Model X-Ray dependencies."
            )
        try:
            det_metrics = evaluate_detector_from_weights(
                detector,
                clean_weights=original_weight_list,
                modified_weights=modified_weight_list,
                verbose=args.verbose,
            )
            logger.info("%s", det_metrics)
            det_figures = plot_metrics_summary(
                det_metrics,
                output_dir=output_dir / "figures",
                prefix="detector",
            )
            logger.info("Detection figures saved: %s", [str(p) for p in det_figures])
        except Exception as exc:  # noqa: BLE001
            logger.warning("Trained detector evaluation failed: %s", exc)
            det_metrics = None
    else:
        logger.info(
            "Skipping detection metrics: no trained SRNet/FSL checkpoints supplied. "
            "The statistical fallback is a heuristic and is not valid detection evidence."
        )

    # ---- Accuracy drop (only when a real image dataset is available) ----
    accuracy_result = None
    if args.dataset == "cifar10":
        if args.num_classes != 10:
            logger.warning(
                "--dataset cifar10 expects --num-classes 10 (got %d); "
                "the host model's class head won't match CIFAR-10 labels.",
                args.num_classes,
            )
        logger.info("Evaluating accuracy drop on the real CIFAR-10 test set…")
        image_size = args.image_size or (
            experiment_config.get("data", {}).get("image_size", 224)
            if experiment_config is not None
            else 224
        )
        transform_ops = []
        if image_size != 32:
            transform_ops.append(transforms.Resize((image_size, image_size)))
        transform_ops.append(transforms.ToTensor())
        if args.host_model != "tiny":
            transform_ops.append(transforms.Normalize(
                mean=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225),
            ))
        transform = transforms.Compose(transform_ops)
        test_ds = CIFAR10(
            root=str(args.data_root), train=False, download=True, transform=transform
        )
        test_loader = DataLoader(
            test_ds, batch_size=args.accuracy_batch_size, shuffle=False
        )

        # Build a modified copy of the host model from the first payload
        # sample's modified weights (mirrors how pipeline.forward() reconstructs
        # weights from modified_repr_batch[0] during training).
        modified_records = restore_weights(modified_weight_list[0], weight_records)
        modified_host_model = copy.deepcopy(pipeline.host_model.model).to(device)
        load_modified_weights(modified_host_model, modified_records, strict=True)

        accuracy_result = evaluate_accuracy_drop(
            original_model=pipeline.host_model.model,
            modified_model=modified_host_model,
            data_loader=test_loader,
            device=device,
            verbose=args.verbose,
            max_batches=args.accuracy_max_batches,
        )
        logger.info("%s", accuracy_result)
    else:
        logger.info(
            "Skipping accuracy drop — pass --dataset cifar10 for real "
            "top-1/top-5 accuracy metrics."
        )

    # ---- Persist results ----
    results: dict = {
        "payload_recovery": {
            "mean_ber": mean_ber,
            "mean_accuracy": mean_accuracy,
            "num_samples": args.num_samples,
            "payload_bits": payload_bits,
            "error_structure": error_structure,
        },
        "capacity": {k: v for k, v in capacity.to_dict().items() if v is not None},
        "evaluation_protocol": {
            "reference_decoding": pipeline.config.reference_decoding,
            "post_fp32_roundtrip": True,
            "detector": "trained_srnet_fsl_single_host_pilot" if trained_detector and det_metrics is not None else "not_evaluated",
            "detector_training_distribution": args.detector_training_distribution if trained_detector else None,
            "detector_test_design": "one_clean_host_repeated_across_payload_variants" if trained_detector else None,
            "fallback_detector_used_for_metrics": False,
            "detector_results_are_malware_validation": False,
        },
    }
    results["evaluation_protocol"]["blind_scheme"] = (
        None if pipeline.config.reference_decoding else pipeline.config.blind_scheme
    )
    if getattr(pipeline, "blind_qim", False) and pipeline.encoder.capacity_gate is not None:
        with torch.no_grad():
            gate = pipeline.encoder.capacity_gate(pipeline.encoder.gate_features)
            gate = gate.reshape(-1)[: pipeline._num_weight_values].float().cpu()
        results["adaptive_gate"] = {
            "mean": float(gate.mean()),
            "std": float(gate.std()),
            "fraction_above_0.5": float((gate > 0.5).float().mean()),
            "min": float(gate.min()),
            "max": float(gate.max()),
        }
        logger.info("Adaptive gate statistics: %s", results["adaptive_gate"])
    if det_metrics is not None:
        results["detection"] = det_metrics.to_dict()
    if accuracy_result is not None:
        results["accuracy_drop"] = accuracy_result.to_dict()

    metrics_path = output_dir / "eval_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info("Evaluation results saved to %s", metrics_path)

    return 0


def _resolve_device(device: str) -> torch.device:
    if device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device)


def _pipeline_config_for_evaluation(
    saved_config: dict,
    *,
    state_dict: dict | None,
    host_model: str,
    num_classes: int,
    host_checkpoint: Path | None,
    payload_bits: int,
) -> PipelineConfig:
    """Rebuild the pipeline architecture recorded in a trainer checkpoint."""
    def make_config(config_type, values: dict, **overrides):
        accepted = {field.name for field in fields(config_type)}
        arguments = {key: value for key, value in values.items() if key in accepted}
        arguments.update(overrides)
        return config_type(**arguments)

    saved = saved_config if isinstance(saved_config, dict) else {}
    inferred_encoder, inferred_decoder = _infer_encoder_decoder_config(state_dict or {})
    encoder_values = inferred_encoder
    encoder_values.update(saved.get("encoder") or {})
    decoder_values = inferred_decoder
    decoder_values.update(saved.get("decoder") or {})
    detector_values = _infer_detector_config(state_dict or {})
    detector_values.update(saved.get("detector") or {})
    encoder = make_config(EncoderConfig, encoder_values, payload_dim=payload_bits)
    decoder = make_config(DecoderConfig, decoder_values)
    reference_decoding = saved.get(
        "reference_decoding", inferred_decoder.get("input_channels", 1) == 1
    )
    if not reference_decoding and decoder.input_channels != 2:
        decoder = make_config(DecoderConfig, decoder_values, input_channels=2)
    if encoder.bits_per_pixel != decoder.bits_per_pixel:
        raise ValueError(
            "Checkpoint/config disagrees on bits_per_pixel: "
            f"encoder={encoder.bits_per_pixel}, decoder={decoder.bits_per_pixel}."
        )
    detector = make_config(DifferentiableDetectorConfig, detector_values)

    pipeline_fields = {field.name for field in fields(PipelineConfig)}
    arguments = {
        key: value
        for key, value in saved.items()
        if key in pipeline_fields and key not in {"encoder", "decoder", "detector"}
    }
    arguments.update({
        "host_model_name": host_model,
        "host_model_num_classes": num_classes,
        "host_model_pretrained": False,
        "host_model_checkpoint": str(host_checkpoint) if host_checkpoint else None,
        "payload_bits": payload_bits,
        "encoder": encoder,
        "decoder": decoder,
        "detector": detector,
        "reference_decoding": reference_decoding,
    })
    return PipelineConfig(**arguments)


def _infer_encoder_decoder_config(state: dict) -> tuple[dict, dict]:
    """Infer structural settings from a model state dict when metadata is absent.

    Trainer checkpoints currently store optimizer/trainer metadata but not the
    experiment's PipelineConfig. Parameter shapes provide the required model
    widths, block counts, payload bits-per-location, and adaptive-gate setting.
    """
    if not state:
        return {}, {}

    def shape(key: str) -> tuple[int, ...] | None:
        value = state.get(key)
        return tuple(value.shape) if isinstance(value, torch.Tensor) else None

    def block_count(prefix: str) -> int:
        indexes = [
            int(match.group(1))
            for key in state
            if (match := re.match(rf"{re.escape(prefix)}\.blocks\.(\d+)\.conv1\.conv\.weight$", key))
        ]
        return max(indexes) + 1 if indexes else 4

    def attention_reduction(prefix: str, key_suffix: str) -> int:
        weight_shape = shape(f"{prefix}.blocks.0.{key_suffix}.weight")
        stem_shape = shape(f"{prefix}.stem.conv.weight")
        if weight_shape and stem_shape and weight_shape[0] > 0:
            return max(1, stem_shape[0] // weight_shape[0])
        return 8

    encoder_stem = shape("encoder.stem.conv.weight")
    message_first = shape("encoder.message_prep.net.0.conv.weight")
    output_projection = shape("encoder.output_projection.weight")
    message_layers = [
        int(match.group(1))
        for key in state
        if (match := re.match(r"encoder\.message_prep\.net\.(\d+)\.conv\.weight$", key))
    ]
    encoder = {
        "input_channels": encoder_stem[1] if encoder_stem else 1,
        "output_channels": output_projection[0] if output_projection else 1,
        "base_channels": encoder_stem[0] if encoder_stem else 64,
        "num_residual_blocks": block_count("encoder"),
        "message_channels": message_first[0] if message_first else 32,
        "message_prep_layers": max(message_layers) + 1 if message_layers else 2,
        "attention_reduction": attention_reduction("encoder", "attention.channel_reduce"),
        "bits_per_pixel": message_first[1] if message_first else 1,
        "adaptive_capacity": any(key.startswith("encoder.capacity_gate.") for key in state),
        "max_delta": 0.05,
    }

    decoder_stem = shape("decoder.stem.conv.weight")
    projection = shape("decoder.logit_projection.weight")
    local_key = shape("decoder.local_attention.key.weight")
    decoder = {
        "input_channels": decoder_stem[1] if decoder_stem else 1,
        "base_channels": decoder_stem[0] if decoder_stem else 64,
        "num_residual_blocks": block_count("decoder"),
        "attention_reduction": attention_reduction("decoder", "attention.reduce"),
        "bits_per_pixel": projection[0] if projection else 1,
        "gate_conditioned_local_attention": any(
            key.startswith("decoder.local_attention.") for key in state
        ),
        "local_attention_dim": local_key[0] if local_key else 16,
    }
    return encoder, decoder


def _infer_detector_config(state: dict) -> dict:
    """Infer differentiable-detector dimensions from a pipeline state dict."""
    def shape(key: str) -> tuple[int, ...] | None:
        value = state.get(key)
        return tuple(value.shape) if isinstance(value, torch.Tensor) else None

    def block_count(prefix: str) -> int:
        indexes = [
            int(match.group(1))
            for key in state
            if (match := re.match(rf"detector\.{prefix}\.(\d+)\.conv1\.weight$", key))
        ]
        if indexes:
            return max(indexes) + 1
        if any(key.startswith(f"detector.{prefix}.") for key in state):
            return 0
        return 4 if prefix == "type1_blocks" else 3

    hpf_shape = shape("detector.hpf.weight")
    stem_shape = shape("detector.stem.0.weight")
    classifier_shape = shape("detector.classifier.1.weight")
    return {
        "input_channels": hpf_shape[1] if hpf_shape and len(hpf_shape) >= 2 else 4,
        "hpf_channels": hpf_shape[0] if hpf_shape else 30,
        "base_channels": stem_shape[0] if stem_shape else 32,
        "num_type1_blocks": block_count("type1_blocks"),
        "num_type2_blocks": block_count("type2_blocks"),
        "fc_hidden_dim": classifier_shape[0] if classifier_shape else 128,
    }


def _pipeline_config_from_toml(
    config: dict,
    *,
    host_model: str,
    num_classes: int,
    host_checkpoint: Path | None,
    payload_bits: int,
) -> PipelineConfig:
    """Construct an evaluation pipeline from the same TOML as training."""
    host = config.get("host_model", {})
    encoder_values = config.get("encoder", {})
    decoder_values = config.get("decoder", {})
    detector_values = config.get("detector", {})
    training = config.get("training", {})
    pipeline_values = config.get("pipeline", {})

    bpp = encoder_values.get(
        "bits_per_pixel", decoder_values.get("bits_per_pixel", 1)
    )
    encoder = EncoderConfig(
        payload_dim=payload_bits,
        base_channels=encoder_values.get("base_channels", 64),
        num_residual_blocks=encoder_values.get("num_residual_blocks", 4),
        message_channels=encoder_values.get("message_channels", 32),
        message_prep_layers=encoder_values.get("message_prep_layers", 2),
        attention_reduction=encoder_values.get("attention_reduction", 8),
        max_delta=encoder_values.get("max_delta", 0.05),
        gradient_checkpointing=encoder_values.get("gradient_checkpointing", False),
        bits_per_pixel=bpp,
        adaptive_capacity=encoder_values.get("adaptive_capacity", False),
    )
    reference_decoding = pipeline_values.get("reference_decoding", True)
    pipeline_sec = pipeline_values
    qim_sec = config.get("qim", {})
    decoder = DecoderConfig(
        input_channels=1 if reference_decoding else 2,
        base_channels=decoder_values.get("base_channels", 64),
        num_residual_blocks=decoder_values.get("num_residual_blocks", 4),
        attention_reduction=decoder_values.get("attention_reduction", 8),
        gradient_checkpointing=decoder_values.get("gradient_checkpointing", False),
        bits_per_pixel=bpp,
        gate_conditioned_local_attention=decoder_values.get(
            "gate_conditioned_local_attention", False
        ),
        local_attention_dim=decoder_values.get("local_attention_dim", 16),
    )
    detector = DifferentiableDetectorConfig(
        **{
            field.name: detector_values[field.name]
            for field in fields(DifferentiableDetectorConfig)
            if field.name in detector_values
        }
    )
    return PipelineConfig(
        host_model_name=host_model,
        host_model_num_classes=num_classes,
        host_model_pretrained=False,
        host_model_checkpoint=str(host_checkpoint) if host_checkpoint else None,
        train_host_model=host.get("train_host_model", False),
        encoder=encoder,
        decoder=decoder,
        detector=detector,
        payload_bits=payload_bits,
        payload_replicas=training.get("payload_replicas", 1),
        run_classification=True,
        run_detector=False,
        reference_decoding=reference_decoding,
        blind_scheme=pipeline_sec.get("blind_scheme", "learned"),
        qim_step=qim_sec.get("step", 0.001),
        qim_seed=qim_sec.get("seed", 0),
        qim_temperature=qim_sec.get("temperature", 10.0),
        qim_gate_hidden=qim_sec.get("gate_hidden", 16),
        qim_gate_init_logit=qim_sec.get("gate_init_logit", 2.0),
    )


if __name__ == "__main__":
    sys.exit(main())
