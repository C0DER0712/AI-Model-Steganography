"""Full Baluja-style port: weights as cover images, payload as secret images.

This implements the learned embedding Mohamed proposed, following Baluja,
*"Hiding Images in Plain Sight: Deep Steganography"* (NeurIPS 2017):

* a **prep** network conditions the secret,
* a **hide** network tucks the prepared secret into the cover to make a
  *container* that should look like the cover, and
* a **reveal** network recovers the secret from the container **alone**
  (blind, keyless — the public convention is the trained reveal net).

Ported to model-weight steganography: the cover "images" are a host model's
float32 parameters, mean/scale-normalised to ``[-1, 1]`` and tiled into square
patches; the secret "images" are the benign payload bits laid out as binary
patches (1 bit per pixel). The container patches are written back into the
weights, giving a modified checkpoint.

**The honest catch (measured, not assumed).** Unlike QIM, a learned reveal net
recovers the secret only *approximately*: its output is a per-pixel probability,
thresholded back to bits, so a fraction of bits are wrong. That is a non-zero
**bit-error rate (BER)**, which collides with the byte-exact SHA-256 bar this
threat model needs. This module exposes the recovery as probabilities/bits so
the experiment can measure the BER and per-byte error directly, and
:func:`rs_overhead_for_error_rate` estimates the Reed–Solomon redundancy that
would be needed to close the gap to byte-exact, with its overhead cost.

No malware is created, transformed, or executed. Payloads are benign bytes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

__all__ = [
    "BalujaConfig",
    "PrepNetwork",
    "HideNetwork",
    "RevealNetwork",
    "BalujaStego",
    "payload_to_secret_patches",
    "secret_patches_to_payload",
    "weights_to_cover_patches",
    "cover_patches_to_weights",
    "rs_overhead_for_error_rate",
]


@dataclass
class BalujaConfig:
    """Architecture / capacity settings for the Baluja port.

    Attributes:
        patch: Side length ``P`` of the square cover/secret patches.
        base_channels: Feature width of the three sub-networks.
        depth: Number of conv blocks per sub-network.
        max_delta: Bound on the container-minus-cover residual in normalised
            weight units ``[-1, 1]``. Small keeps the host-accuracy drop low
            (the cover-fidelity half of Baluja's objective).
        bits_per_pixel: Secret bits encoded per pixel (1 = binary secret image).
    """

    patch: int = 32
    base_channels: int = 32
    depth: int = 4
    max_delta: float = 0.05
    bits_per_pixel: int = 1

    def __post_init__(self) -> None:
        if self.patch < 4:
            raise ValueError("patch must be >= 4")
        if self.bits_per_pixel != 1:
            # Keep the port to the clean binary-secret case; multi-bit pixels
            # would need a quantised reveal and muddy the BER story.
            raise ValueError("only bits_per_pixel=1 is supported")
        if not 0.0 < self.max_delta <= 1.0:
            raise ValueError("max_delta must be in (0, 1]")


# --------------------------------------------------------------------------- #
# Sub-networks
# --------------------------------------------------------------------------- #


def _conv_block(in_ch: int, out_ch: int) -> nn.Module:
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )


class PrepNetwork(nn.Module):
    """Condition the secret image into feature maps for hiding."""

    def __init__(self, cfg: BalujaConfig) -> None:
        super().__init__()
        ch = cfg.base_channels
        layers = [_conv_block(1, ch)]
        for _ in range(cfg.depth - 1):
            layers.append(_conv_block(ch, ch))
        self.body = nn.Sequential(*layers)

    def forward(self, secret: torch.Tensor) -> torch.Tensor:
        return self.body(secret)


class HideNetwork(nn.Module):
    """Produce a bounded container residual from cover + prepared secret."""

    def __init__(self, cfg: BalujaConfig) -> None:
        super().__init__()
        ch = cfg.base_channels
        self.max_delta = cfg.max_delta
        layers = [_conv_block(1 + ch, ch)]
        for _ in range(cfg.depth - 1):
            layers.append(_conv_block(ch, ch))
        self.body = nn.Sequential(*layers)
        self.head = nn.Conv2d(ch, 1, kernel_size=3, padding=1)

    def forward(self, cover: torch.Tensor, prepared: torch.Tensor) -> torch.Tensor:
        x = torch.cat([cover, prepared], dim=1)
        residual = torch.tanh(self.head(self.body(x))) * self.max_delta
        return (cover + residual).clamp(-1.0, 1.0)


class RevealNetwork(nn.Module):
    """Recover secret-bit logits from the container alone (blind)."""

    def __init__(self, cfg: BalujaConfig) -> None:
        super().__init__()
        ch = cfg.base_channels
        layers = [_conv_block(1, ch)]
        for _ in range(cfg.depth - 1):
            layers.append(_conv_block(ch, ch))
        self.body = nn.Sequential(*layers)
        self.head = nn.Conv2d(ch, 1, kernel_size=3, padding=1)

    def forward(self, container: torch.Tensor) -> torch.Tensor:
        return self.head(self.body(container))  # logits


class BalujaStego(nn.Module):
    """The prep + hide + reveal triple, trained jointly."""

    def __init__(self, cfg: BalujaConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or BalujaConfig()
        self.prep = PrepNetwork(self.cfg)
        self.hide = HideNetwork(self.cfg)
        self.reveal = RevealNetwork(self.cfg)

    def embed(self, cover: torch.Tensor, secret: torch.Tensor) -> torch.Tensor:
        """Cover + secret -> container patches (same shape as cover)."""
        return self.hide(cover, self.prep(secret))

    def recover_logits(self, container: torch.Tensor) -> torch.Tensor:
        """Container -> secret-bit logits (blind, receiver-only)."""
        return self.reveal(container)

    def forward(
        self, cover: torch.Tensor, secret: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        container = self.embed(cover, secret)
        return container, self.recover_logits(container)


# --------------------------------------------------------------------------- #
# Payload <-> secret-image packing (1 bit per pixel)
# --------------------------------------------------------------------------- #


def payload_to_secret_patches(
    payload: bytes, *, patch: int, num_patches: int
) -> torch.Tensor:
    """Tile payload bits across ``num_patches`` binary secret images.

    Returns a ``(num_patches, 1, patch, patch)`` float tensor of 0/1 pixels.
    The payload is repeated (tiled) to fill all patches, matching the
    fill-the-cover convention used by the other carriers.
    """
    bits = np.unpackbits(np.frombuffer(bytes(payload), dtype=np.uint8), bitorder="big")
    total = num_patches * patch * patch
    if bits.size == 0:
        raise ValueError("payload must be non-empty")
    tiled = bits[np.arange(total) % bits.size].astype(np.float32)
    return torch.from_numpy(tiled.reshape(num_patches, 1, patch, patch))


def secret_patches_to_payload(
    logits_or_bits: torch.Tensor, *, num_payload_bytes: int
) -> bytes:
    """Majority-vote the tiled secret patches back to the payload bytes.

    Accepts either reveal logits or hard 0/1 bits; thresholds logits at 0.
    Each payload bit is decided by averaging every tiled copy that carried it.
    """
    t = logits_or_bits.detach().cpu().float().reshape(-1)
    bits_hat = (t > 0).float() if t.min() < 0 or t.max() > 1 else (t > 0.5).float()
    num_bits = num_payload_bytes * 8
    n = bits_hat.numel()
    idx = np.arange(n) % num_bits
    vote = np.zeros(num_bits, dtype=np.float64)
    count = np.zeros(num_bits, dtype=np.float64)
    np.add.at(vote, idx, bits_hat.numpy())
    np.add.at(count, idx, 1.0)
    bits = (vote / np.maximum(count, 1.0) >= 0.5).astype(np.uint8)
    return np.packbits(bits, bitorder="big").tobytes()


# --------------------------------------------------------------------------- #
# Weights <-> cover-patch packing
# --------------------------------------------------------------------------- #


def weights_to_cover_patches(
    flat_norm: np.ndarray, *, patch: int
) -> tuple[torch.Tensor, int]:
    """Tile a normalised ``[-1,1]`` weight vector into ``(N,1,P,P)`` patches.

    Returns ``(patches, num_real)`` where ``num_real`` is the unpadded length so
    the inverse can drop the zero padding.
    """
    v = np.asarray(flat_norm, dtype=np.float32).reshape(-1)
    num_real = v.size
    per = patch * patch
    num_patches = int(np.ceil(num_real / per))
    padded = np.zeros(num_patches * per, dtype=np.float32)
    padded[:num_real] = v
    patches = padded.reshape(num_patches, 1, patch, patch)
    return torch.from_numpy(patches), num_real


def cover_patches_to_weights(
    patches: torch.Tensor, *, num_real: int
) -> np.ndarray:
    """Inverse of :func:`weights_to_cover_patches` (drops padding)."""
    v = patches.detach().cpu().float().reshape(-1).numpy()
    return v[:num_real].astype(np.float32)


# --------------------------------------------------------------------------- #
# Reed-Solomon overhead to reach byte-exact from a measured error rate
# --------------------------------------------------------------------------- #


def rs_overhead_for_error_rate(
    byte_error_rate: float,
    *,
    block: int = 255,
    failure_target: float = 1e-6,
    sigma: float = 6.0,
) -> dict[str, float]:
    """Estimate the RS redundancy needed to make lossy recovery byte-exact.

    A Reed–Solomon ``RS(block, k)`` code over GF(256) corrects
    ``t = (block - k) // 2`` symbol (byte) errors per ``block``-byte block.
    With an independent per-byte error rate ``p``, the expected errors per block
    are ``block * p`` with standard deviation ``sqrt(block * p * (1-p))``; we
    size ``t`` to ``mean + sigma * std`` (a conservative tail bound) so a block
    almost never exceeds its correction budget.

    Returns the implied ``t``, parity bytes ``2t``, code rate ``k/block`` and
    the storage/capacity **overhead** ``(block-k)/k`` — i.e. how many extra
    payload-carrying weights the byte-exact wrapper would cost.

    Note: this is a *design estimate*; a real RS encode/decode (e.g. the
    ``reedsolo`` package) confirms it on actual recovered bytes in the notebook.
    """
    p = float(byte_error_rate)
    if p < 0:
        raise ValueError("byte_error_rate must be >= 0")
    if p == 0.0:
        return {
            "byte_error_rate": 0.0, "t_errors_per_block": 0.0, "parity_bytes": 0.0,
            "k": float(block), "code_rate": 1.0, "overhead_frac": 0.0,
            "feasible": True, "note": "already byte-exact; no RS needed",
        }
    mean = block * p
    std = float(np.sqrt(block * p * (1.0 - p)))
    t = mean + sigma * std
    import math
    t = int(math.ceil(t))
    parity = 2 * t
    k = block - parity
    feasible = k > 0
    return {
        "byte_error_rate": p,
        "t_errors_per_block": float(t),
        "parity_bytes": float(parity),
        "k": float(k),
        "code_rate": float(k) / block if feasible else float("nan"),
        "overhead_frac": float(parity) / float(k) if feasible else float("inf"),
        "failure_target": failure_target,
        "feasible": bool(feasible),
        "note": (
            "RS(255,k) over GF(256) closes the gap"
            if feasible
            else "error rate too high for a single RS(255,*) block; needs "
            "concatenation / a stronger code or a smaller payload"
        ),
    }
