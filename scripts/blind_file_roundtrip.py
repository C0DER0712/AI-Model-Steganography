#!/usr/bin/env python3
"""Keyless, blind, file-level QIM round-trip with SHA-256 verification.

This script demonstrates the threat model the research targets:

  * KEYLESS / public convention. The embedder and extractor share only a
    *public* seed (``--seed``), not a secret key. Anyone who follows the
    convention can decode, which is the stated assumption: the sender only
    modifies the model to embed a payload; the receiver uses the public
    convention to read it back.

  * REAL FILE in, REAL FILE out. ``--file`` is an actual file on disk. It is
    packed (with an 8-byte length header) into the fixed payload capacity,
    embedded into the host model's weights via keyed-dither QIM, decoded
    *blind* from the modified weights alone (no clean host, no reference
    statistics beyond the public affine key), and written back to a file.

  * HASH-VERIFIED round-trip. The SHA-256 of the original file and of the
    recovered file are compared to prove an exact byte-for-byte recovery.

Nothing here trains anything: the QIM channel needs no training to decode. It
runs on CPU and makes no assumptions about Kaggle paths, so it is runnable as
is both locally and on Kaggle.

Example::

    python scripts/blind_file_roundtrip.py --file README.md \
        --payload-size 256KB --output-dir outputs/roundtrip
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from models.host_models import build_host_model
from models.qim import QIMDecoder, QIMEmbedder
from utils.payload import (
    SUPPORTED_PAYLOAD_SIZES,
    bit_error_rate,
    file_to_payload,
    payload_to_file,
    payload_to_tensor,
    sha256_hex,
    tensor_to_payload,
)
from utils.representation import float_image_to_weights, weights_to_float_image
from utils.weights import extract_parameters, flatten_weights

# Public convention seed. This is intentionally NOT secret: in the keyless
# threat model it is a published constant everyone uses. Override with --seed
# only to experiment; decoding needs the same value the sender used.
PUBLIC_SEED = 20261216


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                      formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--file", type=Path, required=True,
                        help="Real file whose bytes are embedded and recovered.")
    parser.add_argument("--payload-size", choices=list(SUPPORTED_PAYLOAD_SIZES),
                        default="256KB",
                        help="Fixed carrier capacity. The file (plus an 8-byte "
                             "header) must fit inside it.")
    parser.add_argument("--host-model", default="mobilenet_v2")
    parser.add_argument("--num-classes", type=int, default=10)
    parser.add_argument("--host-checkpoint", type=Path, default=None,
                        help="Optional task checkpoint to use as the carrier. "
                             "If omitted, torchvision pretrained weights are "
                             "used (falling back to randomly initialised "
                             "weights if they cannot be downloaded).")
    parser.add_argument("--seed", type=int, default=PUBLIC_SEED,
                        help="Public convention seed for the QIM dither.")
    parser.add_argument("--step", type=float, default=0.001,
                        help="QIM lattice step in normalised weight units.")
    parser.add_argument("--adaptive-gate", action="store_true",
                        help="Use the (untrained) learned capacity gate, which "
                             "embeds at alpha<1 on some weights. By default the "
                             "gate is full-on (alpha=1), which snaps every "
                             "weight exactly onto its lattice for a "
                             "deterministic exact round-trip.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/roundtrip"))
    return parser.parse_args()


def _build_host(args: argparse.Namespace) -> tuple[torch.nn.Module, str]:
    if args.host_checkpoint is not None:
        host = build_host_model(args.host_model, num_classes=args.num_classes,
                                pretrained=False)
        ckpt = torch.load(args.host_checkpoint, map_location="cpu", weights_only=False)
        state = ckpt
        if isinstance(ckpt, dict):
            for key in ("state_dict", "model_state_dict", "model"):
                if key in ckpt and isinstance(ckpt[key], dict):
                    state = ckpt[key]
                    break
        cleaned = {(k[len("model."):] if k.startswith("model.") else k): v
                   for k, v in state.items()}
        host.model.load_state_dict(cleaned, strict=True)
        return host.model, f"checkpoint:{args.host_checkpoint}"

    try:
        host = build_host_model(args.host_model, num_classes=args.num_classes,
                                pretrained=True)
        return host.model, "torchvision-pretrained"
    except Exception as exc:  # offline / download blocked
        print(f"[warn] pretrained weights unavailable ({exc}); using random init.")
        host = build_host_model(args.host_model, num_classes=args.num_classes,
                                pretrained=False)
        return host.model, "random-init"


def main() -> int:
    args = parse_args()
    torch.manual_seed(0)

    capacity_bytes = SUPPORTED_PAYLOAD_SIZES[args.payload_size]
    payload_bits = capacity_bytes * 8

    # 1. Pack the real file into the fixed payload capacity (+length header).
    original_sha = sha256_hex(args.file)
    file_bytes_len = args.file.stat().st_size
    payload = file_to_payload(args.file, capacity_bytes)
    payload_bit_tensor = payload_to_tensor(payload).unsqueeze(0)

    # 2. Build the host carrier and its normalised weight image.
    model, host_source = _build_host(args)
    records = extract_parameters(model)
    flat = flatten_weights(records)
    image_np, stats = weights_to_float_image(flat)
    clean_image = torch.from_numpy(image_np).unsqueeze(0).float()

    # 3. Keyless QIM embed (public seed only; no secret key).
    embedder = QIMEmbedder(
        payload_bits=payload_bits,
        step=args.step,
        seed=args.seed,
        adaptive=args.adaptive_gate,
    )
    raw_step = embedder.prepare(
        clean_image, records, stats.mean, stats.scale, stats.num_values
    )
    with torch.no_grad():
        modified_image, _ = embedder(clean_image, payload_bit_tensor)
    modified_flat = float_image_to_weights(
        modified_image, mean=stats.mean, scale=stats.scale,
        num_values=stats.num_values,
    )
    max_abs_change = float((modified_flat - flat).abs().max())

    # 4. Blind decode from the MODIFIED raw weights alone. The only shared
    #    parameters are the PUBLIC lattice step and seed -- no secret key, no
    #    clean model, no normalisation statistics.
    decoder = QIMDecoder(raw_step=raw_step, seed=args.seed)
    recovered_bits = decoder.decode_flat_weights(modified_flat, payload_bits)[0]
    recovered_payload = tensor_to_payload(recovered_bits)

    ber = bit_error_rate(payload, recovered_payload)

    # 5. Reconstruct the file and verify by hash.
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_file = args.output_dir / f"recovered_{args.file.name}"
    recovered_path, recovered_len = payload_to_file(recovered_payload, out_file)
    recovered_sha = sha256_hex(recovered_path)
    exact = original_sha == recovered_sha

    summary = {
        "file": str(args.file),
        "payload_size": args.payload_size,
        "file_bytes": file_bytes_len,
        "recovered_bytes": recovered_len,
        "host_model": args.host_model,
        "host_source": host_source,
        "keyless": True,
        "public_seed": args.seed,
        "qim_step_normalised": args.step,
        "qim_step_raw": raw_step,
        "adaptive_gate": args.adaptive_gate,
        "max_abs_weight_change": max_abs_change,
        "payload_bit_error_rate": ber,
        "sha256_original": original_sha,
        "sha256_recovered": recovered_sha,
        "sha256_match": exact,
        "recovered_file": str(recovered_path),
    }
    print(json.dumps(summary, indent=2))
    print()
    verdict = "EXACT MATCH" if exact else "MISMATCH"
    print(f"SHA-256 {verdict}: original={original_sha}")
    print(f"              recovered={recovered_sha}")
    return 0 if exact else 1


if __name__ == "__main__":
    raise SystemExit(main())
