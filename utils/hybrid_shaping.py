"""Hybrid carrier: QIM exact-recovery channel + a detector-aware shaping layer.

Motivation
----------
The project's blind **QIM** carrier (:mod:`utils.detector_carriers`) gives
*byte-exact*, SHA-256-verifiable recovery: every attackable parameter is snapped
onto a bit-selected dithered lattice, and the receiver reads each payload bit
from the modified weights alone. That hard guarantee is the whole point of the
malware-stego threat model — a single flipped bit corrupts the payload.

Baluja's "Hiding Images in Plain Sight" (2017) shows that a *learned,
detector-aware* embedding hides information far less visibly than a fixed rule.
But a learned net recovers the secret only **approximately** (lossy), which
collides with the byte-exact bar. This module takes the useful half of that
idea and drops the lossy half:

* **QIM still owns recovery.** Quantisation is unchanged, so decoding is the
  exact same :func:`utils.detector_carriers.decode_qim_carrier`.
* **A learned shaping layer owns stealth.** After quantisation, each weight is
  nudged by a perturbation ``delta`` that is optimised (via gradients from a
  frozen differentiable SRNet detector) to look benign — Baluja's
  detector-in-the-loop idea as a *shaping* loss (the ``delta`` detector term
  that was dormant/zero in the fixed carrier).

The key invariant that keeps recovery exact: QIM's correct-decode region for a
weight is ``|delta| < step/4`` (the two interleaved lattices are offset by
``step/2``, so the decision boundary sits a quarter-step away). The shaping
perturbation is **box-projected to** ``|delta| <= margin * step`` with
``margin < 0.25`` on every step of the optimisation, so by construction *no*
weight can cross its lattice decision boundary. Recovery therefore stays
bit-for-bit identical to plain QIM, while the perturbation inside that slack is
spent on evading the detector.

No malware is created, transformed, or executed. Payloads are benign bytes.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from models.pipeline import _WeightsToChannelsSTE
from models.qim import lattice_dither
from utils.detector_carriers import _attackable_names

__all__ = [
    "HybridShapingConfig",
    "quantize_qim_flat",
    "shape_quantized_weights",
    "embed_hybrid_carrier",
    "safe_margin_ok",
]


@dataclass
class HybridShapingConfig:
    """Settings for the detector-aware shaping pass.

    Attributes:
        margin: Perturbation bound as a fraction of ``step``. Must be
            ``< 0.25`` so a shaped weight can never cross a QIM decision
            boundary (exact recovery stays guaranteed). The default leaves a
            comfortable FP32 safety gap below the 0.25 limit.
        steps: Number of projected-gradient shaping iterations.
        lr: Step size as a fraction of ``step`` per iteration.
        imsize: Unused placeholder for API symmetry; shaping runs on the full
            attackable-weight image, not a resized one.
    """

    margin: float = 0.2
    steps: int = 40
    lr: float = 0.05
    imsize: int = 0
    # Shaping objective. "residual" minimises the SRNet high-pass residual
    # energy (the fixed steganalytic front-end every such detector keys on) and
    # is the robust default; "logit" minimises the detector's own output logit;
    # "both" sums them with ``logit_weight``.
    objective: str = "residual"
    logit_weight: float = 1.0

    def __post_init__(self) -> None:
        if not 0.0 < self.margin < 0.25:
            raise ValueError("margin must be in (0, 0.25) to keep QIM recovery exact")
        if self.steps < 0:
            raise ValueError("steps must be non-negative")
        if self.lr <= 0:
            raise ValueError("lr must be positive")
        if self.objective not in ("residual", "logit", "both"):
            raise ValueError("objective must be 'residual', 'logit' or 'both'")


def _square_side(n: int) -> int:
    side = int(np.ceil(np.sqrt(n)))
    return side


def quantize_qim_flat(
    flat: np.ndarray, *, step: float, payload: bytes, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """QIM-quantise a flat weight vector; return (quantised, per-weight offset).

    Identical lattice maths to :func:`utils.detector_carriers.embed_qim_carrier`,
    exposed at the flat-array level so the shaping pass can reason about each
    weight's decision region. The returned ``offset`` is the lattice origin for
    each weight; the correct-decode region is ``|w - quantised| < step/4``
    around the quantised point.
    """
    flat = flat.astype(np.float64, copy=False)
    n = flat.size
    dither = lattice_dither(n, float(step), int(seed)).numpy().astype(np.float64)
    payload_bits = np.unpackbits(
        np.frombuffer(bytes(payload), dtype=np.uint8), bitorder="big"
    ).astype(np.float64)
    bit = payload_bits[np.arange(n) % payload_bits.size]
    offset = dither + bit * (step / 2.0)
    quantised = offset + step * np.round((flat - offset) / step)
    return quantised.astype(np.float32), offset.astype(np.float64)


def safe_margin_ok(
    original_q: np.ndarray, shaped: np.ndarray, *, step: float, margin: float
) -> bool:
    """True iff every shaped weight stays within ``margin * step`` of its QIM point.

    This is the invariant that guarantees byte-exact recovery. It is checked in
    float32 (the stored dtype), not just in the optimiser's working precision.
    The true recovery boundary is ``step/4`` (the lattice decision edge); the
    bound used here is ``margin * step`` plus a small FP32 round-off slack from
    storing ``q + delta`` back into float32. With ``margin < 0.25`` that slack
    never reaches the ``step/4`` edge, so recovery stays exact.
    """
    diff = np.abs(shaped.astype(np.float64) - original_q.astype(np.float64))
    # Float32 storing of (q + delta) rounds by up to a few float32 ULPs of the
    # stored magnitude; allow that as slack (still far below the step/4 decode
    # edge). The ULP must be measured in float32 (the stored dtype), not float64.
    mag32 = (np.abs(shaped).astype(np.float64) + step).astype(np.float32)
    fp32_slack = 8.0 * np.spacing(mag32).astype(np.float64)
    within_design = bool(np.all(diff <= margin * step + fp32_slack))
    within_decode = bool(np.all(diff < 0.25 * step))
    return within_design and within_decode


def shape_quantized_weights(
    quantised_flat: np.ndarray,
    *,
    step: float,
    detector: torch.nn.Module,
    config: HybridShapingConfig,
    device: str | torch.device = "cpu",
) -> tuple[np.ndarray, dict[str, Any]]:
    """Box-projected gradient descent that shapes QIM weights to evade a detector.

    Starting from the QIM-quantised weights, iteratively perturb them to lower
    the frozen detector's "malicious" logit, projecting every weight back into
    ``[q - margin*step, q + margin*step]`` after each step. The projection is
    what preserves exact recovery.

    Args:
        quantised_flat: QIM-quantised weights (1-D float array).
        step: The QIM lattice step (raw weight units).
        detector: A frozen, differentiable detector exposing
            ``forward((B,4,side,side)) -> (B,1)`` logits (higher = malicious),
            e.g. :class:`evaluation.differentiable_detector.DifferentiableDetector`.
        config: Shaping hyper-parameters.
        device: Torch device for the optimisation.

    Returns:
        ``(shaped_flat_float32, info)`` where ``info`` records the detector
        logit before/after and the realised max perturbation.
    """
    device = torch.device(device)
    detector = detector.to(device).eval()
    for p in detector.parameters():
        p.requires_grad_(False)

    n = quantised_flat.size
    side = _square_side(n)
    padded = side * side

    q = np.asarray(quantised_flat, dtype=np.float32)
    base = torch.from_numpy(q).to(device)
    bound = float(config.margin * step)

    # delta is the only free variable; box-constrained to +/- bound.
    delta = torch.zeros(n, dtype=torch.float32, device=device, requires_grad=True)

    has_hpf = hasattr(detector, "hpf")
    if config.objective in ("residual", "both") and not has_hpf:
        raise ValueError(
            "objective needs a detector with a .hpf high-pass front-end "
            "(e.g. DifferentiableDetector)"
        )

    def _image(weights_flat_1d: torch.Tensor) -> torch.Tensor:
        # Pad to a square and byte-pack through the STE (the single
        # non-differentiable hop; gradient passes straight through).
        if padded != n:
            pad = torch.zeros(padded - n, dtype=weights_flat_1d.dtype, device=device)
            packed = torch.cat([weights_flat_1d, pad]).unsqueeze(0)
        else:
            packed = weights_flat_1d.unsqueeze(0)
        return _WeightsToChannelsSTE.apply(packed, side)  # (1,4,side,side)

    def detector_logit(weights_flat_1d: torch.Tensor) -> torch.Tensor:
        return detector(_image(weights_flat_1d)).squeeze(-1)  # (1,)

    def residual_energy(weights_flat_1d: torch.Tensor) -> torch.Tensor:
        # Energy of the SRNet high-pass residual — the steganalytic feature the
        # fixed front-end extracts. Lower = smoother = less stego-like.
        img = _image(weights_flat_1d).float() / 255.0
        resid = detector.hpf(img)
        return (resid ** 2).mean()

    def shaping_loss(weights_flat_1d: torch.Tensor) -> torch.Tensor:
        if config.objective == "residual":
            return residual_energy(weights_flat_1d)
        if config.objective == "logit":
            return detector_logit(weights_flat_1d).mean()
        return residual_energy(weights_flat_1d) + config.logit_weight * detector_logit(
            weights_flat_1d
        ).mean()

    with torch.no_grad():
        logit_before = float(detector_logit(base).item())
        resid_before = float(residual_energy(base).item()) if has_hpf else float("nan")

    lr = float(config.lr * step)
    # Sign-PGD on the straight-through gradient is not monotone, so keep the
    # best (lowest-loss) iterate. Starting best = delta 0 means the shaped
    # weights can never be *more* detectable than plain QIM on this objective.
    with torch.no_grad():
        best_loss = float(shaping_loss(base).item())
    best_delta = torch.zeros_like(delta)
    for _ in range(config.steps):
        if delta.grad is not None:
            delta.grad.zero_()
        weights = base + delta
        loss = shaping_loss(weights)
        loss.backward()
        with torch.no_grad():
            grad = delta.grad
            if torch.isfinite(grad).all() and grad.abs().sum() > 0:
                delta -= lr * torch.sign(grad)  # sign step = L_inf PGD
                delta.clamp_(-bound, bound)
            cur = float(shaping_loss(base + delta).item())
            if cur < best_loss:
                best_loss = cur
                best_delta = delta.detach().clone()

    with torch.no_grad():
        shaped = (base + best_delta).detach().cpu().numpy().astype(np.float32)
        shaped_t = torch.from_numpy(shaped).to(device)
        logit_after = float(detector_logit(shaped_t).item())
        resid_after = float(residual_energy(shaped_t).item()) if has_hpf else float("nan")

    realised = float(np.max(np.abs(shaped.astype(np.float64) - q.astype(np.float64))))
    info = {
        "detector_logit_before": logit_before,
        "detector_logit_after": logit_after,
        "logit_drop": logit_before - logit_after,
        "residual_energy_before": resid_before,
        "residual_energy_after": resid_after,
        "residual_drop_frac": (
            (resid_before - resid_after) / resid_before
            if resid_before and np.isfinite(resid_before) and resid_before > 0
            else float("nan")
        ),
        "objective": config.objective,
        "max_abs_perturbation": realised,
        "margin_bound": bound,
        "steps": config.steps,
    }
    return shaped, info


def embed_hybrid_carrier(
    state_dict: Mapping[str, Any],
    *,
    step: float,
    payload: bytes | bytearray | memoryview,
    seed: int,
    detector: torch.nn.Module,
    config: HybridShapingConfig | None = None,
    device: str | torch.device = "cpu",
) -> tuple[dict[str, Any], dict[str, Any]]:
    """QIM-embed a benign payload, then shape the weights to evade a detector.

    Recovery is **identical** to the plain QIM carrier: decode with
    :func:`utils.detector_carriers.decode_qim_carrier` using the same ``step``
    and ``seed``. The shaping only moves weights inside their QIM decision
    region, so it never changes a decoded bit.

    Args:
        state_dict: Clean source checkpoint.
        step: Absolute QIM lattice step in raw weight units (``> 0``).
        payload: Benign payload bytes (tiled to fill all parameters).
        seed: Public (keyless) or secret dither seed.
        detector: Frozen differentiable detector to shape against.
        config: Shaping hyper-parameters (defaults if ``None``).
        device: Torch device for the shaping optimisation.

    Returns:
        ``(modified_state_dict, info)``. ``info`` carries the shaping report and
        ``recovery_guaranteed`` (the verified box invariant).
    """
    if step <= 0:
        raise ValueError("step must be positive")
    payload = bytes(payload)
    if len(payload) < 1:
        raise ValueError("payload must be at least one byte")
    cfg = config or HybridShapingConfig()

    result = dict(state_dict)
    names = _attackable_names(state_dict)
    flat_parts = [
        state_dict[n].detach().cpu().float().contiguous().numpy().reshape(-1)
        for n in names
    ]
    lengths = [p.size for p in flat_parts]
    flat = np.concatenate(flat_parts).astype(np.float64, copy=False)
    if not np.isfinite(flat).all():
        raise ValueError("Checkpoint parameters contain NaN/Inf; refusing hybrid embed")

    quantised, _offset = quantize_qim_flat(flat, step=step, payload=payload, seed=seed)
    shaped, info = shape_quantized_weights(
        quantised, step=step, detector=detector, config=cfg, device=device
    )

    # Hard invariant: shaped weights never leave their QIM decision region.
    guaranteed = safe_margin_ok(quantised, shaped, step=step, margin=cfg.margin)
    info["recovery_guaranteed"] = guaranteed
    if not guaranteed:
        raise RuntimeError(
            "Shaping breached the QIM safe margin; exact recovery not guaranteed"
        )

    out_offset = 0
    for name, length in zip(names, lengths):
        original = state_dict[name]
        chunk = shaped[out_offset:out_offset + length]
        restored = torch.from_numpy(chunk.reshape(tuple(original.shape)).copy())
        result[name] = restored.to(dtype=original.dtype)
        out_offset += length
    return result, info
