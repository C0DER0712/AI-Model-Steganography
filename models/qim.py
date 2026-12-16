"""Keyed dither-modulation (QIM) blind channel with a learned capacity gate.

WHY THIS EXISTS
---------------
The learned blind decoder (``DensePayloadDecoder`` with
``reference_decoding=False``) has to find a small additive edit ``delta``
inside host weights that look like noise to a CNN. For MobileNetV2 the
normalised weights have std ~0.023, flattened neighbours are only weakly
correlated (~0.26 along a row, ~0 down a column), and a 64 KB payload gives
each bit only ~4.3 weights. With additive embedding the per-bit SNR is
``4.3 * delta**2 / 0.023**2``; reaching even 99.9 % bit accuracy needs
``delta`` above the weights' own std, which destroys the classifier. No reveal
network can beat that limit, because the host weights themselves are the
interference.

Quantisation index modulation (Chen & Wornell, 2001) removes the host
interference instead of fighting it: the sender, who knows the clean
weights, moves each weight onto one of two interleaved lattices chosen by the
bit. The receiver only checks which lattice a weight sits on, so the clean
weights never need to be known. A secret per-weight dither (from a seed)
keeps the lattice unpredictable without the key.

WHAT IS LEARNED
---------------
``QIMCapacityGate`` predicts a per-weight embedding strength ``alpha`` in
[0, 1] (distortion-compensated QIM)::

    modified = w + alpha * (Q_bit(w) - w)

``alpha`` is differentiable for both objectives: the classification loss
pushes it down on sensitive weights, the payload loss pushes it up (the
decoded phase error is ``(1 - alpha) * phi0``, monotone in ``alpha``) and the
capacity term rewards using more weights. Unlike the old gate, which
multiplied a zero-initialised residual and so got no gradient at step 0, this
gate gets a useful gradient immediately. Its inputs are standardised so the
tiny raw weight values do not leave it near-constant.

The receiver decodes each payload cell by averaging ``-cos(phase)`` over the
weights in that cell: weights the gate skipped have a random phase and
contribute ~0, so they act as soft erasures rather than wrong votes.
"""

from __future__ import annotations

import math
from typing import Sequence

import torch
from torch import nn
from torch.nn import functional as F

from utils.weights import WeightTensor


def pixel_to_cell_index(
    height: int, width: int, grid_side: int, device: torch.device | None = None
) -> torch.Tensor:
    """Map every weight pixel to its payload grid cell (row-major).

    Uses the same floor(i * grid / size) rule as nearest-neighbour upsampling,
    but computed in integers so the sender and receiver agree exactly.
    """
    if grid_side > min(height, width):
        raise ValueError(
            f"Payload grid {grid_side}x{grid_side} does not fit the "
            f"{height}x{width} weight image; use a smaller payload."
        )
    rows = torch.arange(height, device=device) * grid_side // height
    cols = torch.arange(width, device=device) * grid_side // width
    return (rows[:, None] * grid_side + cols[None, :]).reshape(-1)


def keyed_dither(num_pixels: int, step: float, seed: int) -> torch.Tensor:
    """Secret per-weight lattice offset in [0, step), reproducible from seed."""
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    return torch.rand(num_pixels, generator=generator, dtype=torch.float64) * step


def layer_features(
    weight_records: Sequence[WeightTensor], scale: float, side: int
) -> torch.Tensor:
    """Per-weight sensitivity cues for the gate, shape ``(2, side, side)``.

    Channel 0: log std of the weight's own parameter tensor (layer scale).
    Channel 1: |w| / layer std (magnitude-pruning style importance cue).
    Both are standardised over the real weights. Padding cells are 0.
    """
    log_std_parts = []
    rel_mag_parts = []
    for record in weight_records:
        values = record.values.reshape(-1).double() / scale
        std = float(values.std()) if values.numel() > 1 else float(values.abs().mean())
        std = max(std, 1e-8)
        log_std_parts.append(torch.full_like(values, math.log(std)))
        rel_mag_parts.append(values.abs() / std)
    log_std = torch.cat(log_std_parts)
    rel_mag = torch.cat(rel_mag_parts)
    features = []
    for feature in (log_std, rel_mag):
        feature = (feature - feature.mean()) / feature.std().clamp_min(1e-8)
        padded = F.pad(feature, (0, side * side - feature.numel()))
        features.append(padded.reshape(side, side))
    return torch.stack(features).float()


class QIMCapacityGate(nn.Module):
    """Per-weight embedding strength alpha in [0, 1]."""

    def __init__(self, input_channels: int = 3, hidden_channels: int = 16,
                 init_logit: float = 2.0) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(input_channels, hidden_channels, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(hidden_channels, 1, kernel_size=1),
        )
        last = self.net[-1]
        # Start mostly "on" (sigmoid(2) ~ 0.88 > 0.5, so every bit decodes on
        # step 0) but not saturated, so gradients from the classification and
        # payload losses can move individual weights from the first step.
        nn.init.normal_(last.weight, std=0.01)
        nn.init.constant_(last.bias, init_logit)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.net(features.float()))


class QIMEmbedder(nn.Module):
    """Sender: keyed dither-modulation QIM with a learned per-weight gate.

    Call :meth:`prepare` once with the clean host's weight image before use.
    The forward signature matches ``WeightPayloadEncoder`` so the pipeline,
    trainer and evaluator can use either.
    """

    def __init__(
        self,
        payload_bits: int,
        step: float = 0.001,
        seed: int = 0,
        adaptive: bool = True,
        gate_hidden: int = 16,
        gate_init_logit: float = 2.0,
    ) -> None:
        super().__init__()
        if step <= 0:
            raise ValueError("qim_step must be positive.")
        self.payload_bits = int(payload_bits)
        self.grid_side = math.ceil(math.sqrt(self.payload_bits))
        self.step = float(step)
        self.seed = int(seed)
        self.capacity_gate: QIMCapacityGate | None = (
            QIMCapacityGate(3, gate_hidden, gate_init_logit) if adaptive else None
        )
        # Host-specific, recomputed from the clean host at construction time,
        # so they are not saved in checkpoints.
        self.register_buffer("dither", torch.empty(0), persistent=False)
        self.register_buffer("cell_index", torch.empty(0, dtype=torch.long), persistent=False)
        self.register_buffer("valid_mask", torch.empty(0), persistent=False)
        self.register_buffer("gate_features", torch.empty(0), persistent=False)

    @torch.no_grad()
    def prepare(
        self,
        clean_image: torch.Tensor,
        weight_records: Sequence[WeightTensor],
        scale: float,
        num_values: int,
    ) -> None:
        """Precompute dither, cell map and gate features for one clean host."""
        side = clean_image.shape[-1]
        device = self.dither.device
        self.dither = keyed_dither(side * side, self.step, self.seed).float().reshape(
            1, 1, side, side
        ).to(device)
        self.cell_index = pixel_to_cell_index(side, side, self.grid_side).to(device)
        valid = torch.zeros(side * side)
        valid[:num_values] = 1.0
        self.valid_mask = valid.reshape(1, 1, side, side).to(device)
        image = clean_image.reshape(1, 1, side, side).float()
        real = image.reshape(-1)[:num_values]
        standardized = (image - real.mean()) / real.std().clamp_min(1e-8)
        extra = layer_features(weight_records, scale, side).unsqueeze(0)
        self.gate_features = torch.cat([standardized, extra], dim=1).to(device)
        counts = torch.zeros(self.grid_side * self.grid_side).index_add(
            0, self.cell_index.cpu(), valid
        )
        empty = int((counts[: self.payload_bits] == 0).sum())
        if empty:
            raise ValueError(
                f"{empty} payload cells fall entirely in the weight image's "
                "padding and could never be recovered; use a smaller payload."
            )

    def forward(
        self, weight_representation: torch.Tensor, payload: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.dither.numel() == 0:
            raise RuntimeError("QIMEmbedder.prepare() must be called before use.")
        if payload.shape[-1] != self.payload_bits:
            raise ValueError(
                f"Expected payload of {self.payload_bits} bits, got {payload.shape[-1]}."
            )
        device_type = weight_representation.device.type
        with torch.autocast(device_type=device_type, enabled=False):
            x = weight_representation.float()
            batch, _, height, width = x.shape
            bits = payload.float()
            padded = F.pad(bits, (0, self.grid_side * self.grid_side - self.payload_bits))
            pixel_bits = padded[:, self.cell_index].reshape(batch, 1, height, width)
            # Coset offset: bit 0 -> dither, bit 1 -> dither + step/2.
            offset = self.dither + pixel_bits * (self.step / 2)
            target = offset + self.step * torch.round((x - offset) / self.step)
            if self.capacity_gate is not None:
                gate = self.capacity_gate(self.gate_features).expand(batch, -1, -1, -1)
            else:
                gate = torch.ones_like(x)
            # Padding cells are not real weights: never modify them.
            modified = x + gate * (target - x) * self.valid_mask
        out_gate = gate if self.capacity_gate is not None else None
        return modified.to(weight_representation.dtype), out_gate


class QIMDecoder(nn.Module):
    """Receiver: blind QIM decoding from the modified weights alone.

    Persistent buffers hold the shared key: lattice step, dither seed, and the
    affine map (mean, scale) that defines the lattice in raw weight units. The
    clean weights are never needed. The decoder has no learned parameters;
    ``temperature`` only scales logits for the training BCE.
    """

    def __init__(self, step: float = 0.001, seed: int = 0, temperature: float = 10.0):
        super().__init__()
        self.register_buffer("qim_step", torch.tensor(float(step), dtype=torch.float64))
        self.register_buffer("qim_seed", torch.tensor(int(seed), dtype=torch.long))
        self.register_buffer("key_mean", torch.tensor(0.0, dtype=torch.float64))
        self.register_buffer("key_scale", torch.tensor(1.0, dtype=torch.float64))
        self.register_buffer("temperature", torch.tensor(float(temperature)))
        self._cache: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}

    @torch.no_grad()
    def set_key(self, mean: float, scale: float) -> None:
        self.key_mean.fill_(float(mean))
        self.key_scale.fill_(float(scale))

    def _layout(self, side: int, grid_side: int, device: torch.device):
        key = (side, grid_side, str(device), float(self.qim_step), int(self.qim_seed))
        if key not in self._cache:
            dither = keyed_dither(side * side, float(self.qim_step), int(self.qim_seed))
            cells = pixel_to_cell_index(side, side, grid_side)
            self._cache[key] = (dither.float().to(device), cells.to(device))
        return self._cache[key]

    def cell_scores(
        self, x: torch.Tensor, num_bits: int, num_values: int | None = None
    ) -> torch.Tensor:
        """Mean ``-cos(phase)`` per cell in [-1, 1]; positive means bit 1."""
        batch, _, height, width = x.shape
        grid_side = math.ceil(math.sqrt(num_bits))
        dither, cells = self._layout(height, grid_side, x.device)
        step = float(self.qim_step)
        flat = x.reshape(batch, -1).float()
        phase = (2 * math.pi / step) * (flat - dither)
        score = -torch.cos(phase)
        valid = torch.ones(height * width, device=x.device)
        if num_values is not None:
            valid[num_values:] = 0.0
        score = score * valid
        sums = torch.zeros(batch, grid_side * grid_side, device=x.device)
        sums = sums.index_add(1, cells, score)
        counts = torch.zeros(grid_side * grid_side, device=x.device).index_add(0, cells, valid)
        return sums / counts.clamp_min(1.0)

    def forward(
        self,
        weight_representation: torch.Tensor,
        num_bits: int,
        num_values: int | None = None,
    ) -> torch.Tensor:
        """Bit logits from a key-normalised weight image ``(B, 1, H, W)``."""
        device_type = weight_representation.device.type
        with torch.autocast(device_type=device_type, enabled=False):
            scores = self.cell_scores(weight_representation, num_bits, num_values)
        return scores * self.temperature

    @torch.no_grad()
    def decode(
        self,
        weight_representation: torch.Tensor,
        num_bits: int,
        threshold: float = 0.0,
        num_values: int | None = None,
    ) -> torch.Tensor:
        logits = self.forward(weight_representation, num_bits, num_values)
        return (logits[:, :num_bits] > threshold).to(torch.uint8).cpu()

    @torch.no_grad()
    def decode_flat_weights(
        self, modified_weights: torch.Tensor, num_bits: int, threshold: float = 0.0
    ) -> torch.Tensor:
        """Blind decode from flattened modified float32 weights only."""
        flat = modified_weights.reshape(-1).double().to(self.key_mean.device)
        num_values = flat.numel()
        side = math.ceil(math.sqrt(num_values))
        normalized = (flat - self.key_mean) / self.key_scale
        normalized = F.pad(normalized, (0, side * side - num_values))
        # Phase in float64 so large weights keep full lattice precision.
        grid_side = math.ceil(math.sqrt(num_bits))
        dither, cells = self._layout(side, grid_side, normalized.device)
        phase = (2 * math.pi / float(self.qim_step)) * (normalized - dither.double())
        score = (-torch.cos(phase)).float()
        score[num_values:] = 0.0
        valid = torch.ones(side * side, device=score.device)
        valid[num_values:] = 0.0
        sums = torch.zeros(grid_side * grid_side, device=score.device).index_add(0, cells, score)
        counts = torch.zeros(grid_side * grid_side, device=score.device).index_add(0, cells, valid)
        cell_scores = (sums / counts.clamp_min(1.0)).unsqueeze(0)
        return (cell_scores[:, :num_bits] > threshold).to(torch.uint8).cpu()
