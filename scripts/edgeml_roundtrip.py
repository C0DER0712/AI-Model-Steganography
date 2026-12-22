#!/usr/bin/env python3
"""Keyless quantization-native file round-trip through full-integer quantization.

Demonstrates the EdgeML-stego centerpiece end to end, mirroring
``scripts/blind_file_roundtrip.py`` but through the forced edge step:

  * KEYLESS / public convention. Embedder and recoverer share only a *public*
    seed (``--seed``), no secret key.
  * REAL FILE in, REAL FILE out. ``--file`` is packed (with an 8-byte length
    header) into the host's INT8 codebook capacity, deployed through a standard
    full-integer quantization, recovered *blind* from the deployed int8 codes
    alone, and written back.
  * HASH-VERIFIED. SHA-256 of the original and recovered files are compared to
    prove byte-exact recovery **after** quantization — the step that destroys
    fp32 carriers.

Runs on CPU and needs no TensorFlow (the NumPy quantizer is a bit-exact stand-in
for tf.lite; see ``edgeml_stego/tflite_quant.py``).

Example::

    python scripts/edgeml_roundtrip.py --file README.md --host tinykws
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from edgeml_stego.capacity import quant_native_capacity_bits
from edgeml_stego.carriers import PUBLIC_SEED, embed_quant_native, recover_quant_native
from edgeml_stego.tflite_quant import QuantScheme, quantize_records
from edgeml_stego.tinyml_zoo import TinyKWSConfig, build_tinykws
from models.host_models import build_host_model
from utils.payload import (
    file_to_payload,
    payload_to_file,
    payload_to_tensor,
    sha256_hex,
    tensor_to_payload,
)
from utils.weights import extract_parameters


def _build_host(name: str):
    if name == "tinykws":
        model = build_tinykws(TinyKWSConfig(conv1=48, conv2=96, fc1=192), seed=7)
        return extract_parameters(model), "tinykws(w96)"
    # Any torchvision host from the existing zoo (random init; no download needed).
    adapter = build_host_model(name, num_classes=10, pretrained=False)
    return extract_parameters(adapter.model), f"{name}(random-init)"


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--file", type=Path, required=True)
    parser.add_argument("--host", default="tinykws",
                        help="tinykws (default) or a torchvision host: "
                             "mobilenet_v2, resnet18, resnet50, vgg16.")
    parser.add_argument("--seed", type=int, default=PUBLIC_SEED,
                        help="Public (keyless) convention seed.")
    parser.add_argument("--bits", type=int, default=8, help="Quantization bit-width.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/edgeml_roundtrip"))
    args = parser.parse_args()

    scheme = QuantScheme(num_bits=args.bits)
    records, host_source = _build_host(args.host)

    capacity_bits = quant_native_capacity_bits(records, scheme)
    capacity_bytes = capacity_bits // 8
    if capacity_bytes <= 8:
        print(f"[error] host {host_source} capacity is only {capacity_bytes} bytes.")
        return 2

    # Pack the file (or a capacity-sized prefix) with an 8-byte length header.
    file_bytes = args.file.read_bytes()
    budget = capacity_bytes - 8
    used = file_bytes[:budget]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    sample = args.output_dir / f"source_{args.file.name}.bin"
    sample.write_bytes(used)
    payload = file_to_payload(sample, capacity_bytes)
    # Hash the actual embedded file bytes (header/padding are packing, not payload),
    # so the comparison is file-to-file like scripts/blind_file_roundtrip.py.
    original_sha = sha256_hex(sample)
    bits = payload_to_tensor(payload)

    # Embed in the INT8 codebook, deploy (full-integer quantize), recover blind.
    published, meta = embed_quant_native(records, bits, scheme=scheme, seed=args.seed)
    deployed = quantize_records(published, scheme)
    recovered_bits = recover_quant_native(deployed, int(bits.numel()), seed=args.seed)
    recovered = tensor_to_payload(torch.from_numpy(recovered_bits))

    out_file = args.output_dir / f"recovered_{args.file.name}.bin"
    recovered_path, _ = payload_to_file(recovered, out_file)
    recovered_sha = sha256_hex(recovered_path)
    exact = original_sha == recovered_sha

    summary = {
        "file": str(args.file),
        "host": host_source,
        "num_params": meta.num_params,
        "quant_bits": args.bits,
        "keyless": True,
        "public_seed": args.seed,
        "capacity_bytes": capacity_bytes,
        "embedded_bytes": len(used),
        "truncated_prefix": len(used) < len(file_bytes),
        "max_abs_code_change": meta.max_abs_code_change,
        "sha256_original": original_sha,
        "sha256_recovered": recovered_sha,
        "sha256_match_after_quantization": exact,
        "recovered_file": str(recovered_path),
    }
    print(json.dumps(summary, indent=2))
    print()
    print(f"SHA-256 {'EXACT MATCH' if exact else 'MISMATCH'} after full-integer quantization")
    return 0 if exact else 1


if __name__ == "__main__":
    raise SystemExit(main())
