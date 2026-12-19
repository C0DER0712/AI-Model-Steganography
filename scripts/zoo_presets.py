"""Shared model-zoo specs for the Kaggle experiments — single source of truth.

All three Kaggle notebooks (the SRNet evasion study and the two Baluja ports)
build their clean model zoo from these specs, so the split-granularity decision
lives in one place on ``main`` and both feature branches inherit it.

Two requirements shaped these defaults:

* **Exclude tiny test backbones.** ``tiny_bn`` is a ~590-parameter unit-test
  network; it cannot hold the 64 KB experiment payload (``train_detector.py``
  auto-sizes the X-LSB severity to the smallest source model, which would need
  >23 mantissa bits), so the detector-training zoo must use real backbones only.

* **Cross-architecture generalization split.** Following Model X-Ray's
  "Famous CNNs" protocol (Gilkarov & Dubin, arXiv:2409.19310), the held-out zoo
  uses an architecture the detector never saw in training. This is the stronger
  generalization claim than holding out different seeds of the same
  architectures: a detector that flags stego in an *unseen* architecture is not
  merely memorising one family's weight statistics.

Each spec is a comma list of ``arch:count`` (see ``scripts/build_model_zoo.py``).
Supported real backbones: ``mobilenet_v2`` (2.2M params), ``resnet18`` (11.2M),
``resnet50`` (25M), ``vgg16`` (138M) — all hold 64 KB comfortably.
"""

from __future__ import annotations

# --- Real GPU run: cross-architecture split -------------------------------- #
# Detector + Baluja train on these architectures...
ZOO_TRAIN = "mobilenet_v2:4,resnet18:4"
# ...and are evaluated on an UNSEEN architecture (resnet50 is in neither the
# training zoo nor the Baluja cover pool), the Model X-Ray "Famous CNNs" split.
ZOO_HELDOUT = "resnet50:3"

# --- SMOKE wiring check (CPU, random-init fake data) ----------------------- #
# Still cross-architecture (mobilenet train, resnet18 held-out) so the plumbing
# of the generalization split is exercised, but tiny and fast.
# NOTE: train_detector.py requires >= 5 independent source checkpoints in the
# TRAIN zoo (it does its own internal train/held-out split), so the smoke train
# count must stay >= 5 even though it is only a wiring check.
ZOO_SMOKE_TRAIN = "mobilenet_v2:6"
ZOO_SMOKE_HELDOUT = "resnet18:2"

__all__ = ["ZOO_TRAIN", "ZOO_HELDOUT", "ZOO_SMOKE_TRAIN", "ZOO_SMOKE_HELDOUT"]
