#!/usr/bin/env python3
"""Build a zoo of independent clean model checkpoints to train/test SRNet.

A valid Model X-Ray-style detector study must be *held out by source model*:
clean and payload-modified variants of the same checkpoint must never span the
train/test split, or the detector just memorises one model's weights. This
script produces a set of **independent** clean CIFAR-10 checkpoints — varied by
architecture and random seed — that :mod:`scripts.train_detector` and
:mod:`scripts.run_evasion_experiment` then split by source identity.

Each checkpoint is a plain ``state_dict`` saved as ``<arch>_seed<k>.pt`` plus a
``manifest.json`` recording provenance (architecture, seed, epochs, parameter
count, and train/val accuracy) so results are reproducible and auditable.

The models are benign classifiers. No payload is embedded here; embedding and
detection happen downstream. Training needs a GPU for the larger backbones;
use ``--specs tiny_bn:5 --epochs 1 --fake-data`` for a CPU pipeline smoke test
(clearly *not* a task-trained zoo).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

# Allow ``python scripts/build_model_zoo.py``.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from models.host_models import build_host_model
from utils.seed import set_seed

IMAGENET_NORMALIZE_MEAN = (0.485, 0.456, 0.406)
IMAGENET_NORMALIZE_STD = (0.229, 0.224, 0.225)

# Backbones that expect ImageNet-scale inputs train better upsampled to 224;
# the compact CIFAR nets run natively at 32x32.
_LARGE_BACKBONES = {"resnet18", "resnet50", "mobilenet_v2", "vgg16"}

DEFAULT_SPECS = "tiny_bn:3,mobilenet_v2:3,resnet18:2"


def _parse_specs(text: str) -> list[tuple[str, int]]:
    specs: list[tuple[str, int]] = []
    for chunk in text.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        name, _, count = chunk.partition(":")
        specs.append((name.strip(), int(count) if count else 1))
    if not specs:
        raise SystemExit("No model specs parsed from --specs")
    return specs


def _make_loaders(args, image_size: int):
    if args.fake_data:
        g = torch.Generator().manual_seed(args.seed)
        n = args.fake_samples
        x = torch.rand(n, 3, image_size, image_size, generator=g)
        y = torch.randint(0, 10, (n,), generator=g)
        ds = TensorDataset(x, y)
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True)
        return loader, loader
    from torchvision import transforms
    from torchvision.datasets import CIFAR10

    tf = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_NORMALIZE_MEAN, IMAGENET_NORMALIZE_STD),
    ])
    train = CIFAR10(root=str(args.data_root), train=True, download=args.download, transform=tf)
    test = CIFAR10(root=str(args.data_root), train=False, download=args.download, transform=tf)
    if args.max_train_samples:
        train = torch.utils.data.Subset(train, range(min(args.max_train_samples, len(train))))
    if args.max_val_samples:
        test = torch.utils.data.Subset(test, range(min(args.max_val_samples, len(test))))
    return (
        DataLoader(train, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers),
        DataLoader(test, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers),
    )


@torch.no_grad()
def _accuracy(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct = total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        pred = model(x).argmax(1)
        correct += int((pred == y).sum())
        total += int(y.numel())
    return correct / max(total, 1)


def _train_one(arch: str, seed: int, args, device: torch.device) -> tuple[nn.Module, float, float]:
    set_seed(seed)
    image_size = args.image_size or (224 if arch in _LARGE_BACKBONES else 32)
    model = build_host_model(
        arch, num_classes=10, pretrained=args.pretrained and arch in _LARGE_BACKBONES
    ).to(device)
    train_loader, val_loader = _make_loaders(args, image_size)

    train_acc = val_acc = float("nan")
    if args.epochs > 0:
        opt = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
        loss_fn = nn.CrossEntropyLoss()
        model.train()
        for epoch in range(args.epochs):
            for x, y in train_loader:
                x, y = x.to(device), y.to(device)
                opt.zero_grad()
                loss_fn(model(x), y).backward()
                opt.step()
        train_acc = _accuracy(model, train_loader, device)
        val_acc = _accuracy(model, val_loader, device)
    return model, train_acc, val_acc


def main() -> int:
    p = argparse.ArgumentParser(description="Build a clean CIFAR-10 model zoo for SRNet.")
    p.add_argument("--output-dir", type=Path, default=Path("outputs/model_zoo"))
    p.add_argument("--specs", default=DEFAULT_SPECS,
                   help="Comma list of arch:count, e.g. 'tiny_bn:3,mobilenet_v2:3,resnet18:2'.")
    p.add_argument("--epochs", type=int, default=8,
                   help="Training epochs per model (0 = random init, smoke only).")
    p.add_argument("--data-root", type=Path, default=Path("data"))
    p.add_argument("--download", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--image-size", type=int, default=0,
                   help="0 = auto (224 for large backbones, 32 for compact nets).")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--learning-rate", type=float, default=1e-3)
    p.add_argument("--pretrained", action=argparse.BooleanOptionalAction, default=True,
                   help="Use ImageNet weights for large backbones (ignored for compact nets).")
    p.add_argument("--max-train-samples", type=int, default=0, help="0 = full training set.")
    p.add_argument("--max-val-samples", type=int, default=2000)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--fake-data", action="store_true",
                   help="Random tensors instead of CIFAR-10 (CPU pipeline smoke only).")
    p.add_argument("--fake-samples", type=int, default=256)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    args = p.parse_args()

    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    )
    specs = _parse_specs(args.specs)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.epochs == 0 or args.fake_data:
        print("WARNING: producing a NON-task-trained zoo (random init and/or fake data). "
              "Use this only to validate the pipeline, never for reported results.",
              file=sys.stderr)

    manifest: list[dict] = []
    index = 0
    for arch, count in specs:
        for rep in range(count):
            seed = args.seed + 1000 * index + rep
            t0 = time.time()
            model, train_acc, val_acc = _train_one(arch, seed, args, device)
            sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            name = f"{arch}_seed{seed}.pt"
            torch.save(sd, args.output_dir / name)
            n_params = sum(int(v.numel()) for v in sd.values() if v.is_floating_point())
            entry = {
                "file": name, "arch": arch, "seed": seed, "epochs": args.epochs,
                "float_param_count": n_params, "train_acc": train_acc, "val_acc": val_acc,
                "task_trained": bool(args.epochs > 0 and not args.fake_data),
                "image_size": args.image_size or (224 if arch in _LARGE_BACKBONES else 32),
                "seconds": round(time.time() - t0, 1),
            }
            manifest.append(entry)
            print(f"[{index+1}] {name}  val_acc={val_acc:.3f}  params={n_params}  "
                  f"({entry['seconds']}s)")
            index += 1

    manifest_obj = {
        "dataset": "cifar10" if not args.fake_data else "fake_random",
        "num_models": len(manifest),
        "specs": args.specs,
        "note": "Independent clean source models; split by source identity for SRNet "
                "held-out evaluation. No payload embedded here.",
        "models": manifest,
    }
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest_obj, indent=2), encoding="utf-8")
    print(f"\nWrote {len(manifest)} checkpoints + manifest.json to {args.output_dir}")
    if len(manifest) < 5:
        print("NOTE: scripts/train_detector.py needs >=5 independent clean sources "
              "for a source-held-out split.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
