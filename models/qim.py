"""Keyless/keyed dither-modulation (QIM) blind channel with a learned gate.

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
interference instead of fighting it: the sender moves each weight onto one of
two interleaved lattices chosen by the bit. The receiver only checks which
lattice a weight sits on, so the clean weights are never needed.

THREAT MODEL / KEY
------------------
The lattice lives in **raw weight units** with an absolute step, so the
receiver decodes from the modified float32 weights alone — it needs no clean
model and no per-model normalisation statistics.

* **Keyless (default):** step and dither seed are *public* parameters of the
  method (Kerckhoffs: public algorithm, no secret). Anyone who knows the
  convention — including the sender later, with no prior contact with whoever
  holds the model — can extract. There is no shared secret, matching the
  "sender only perturbs the model" threat model. Recovery is still exact; the
  payload is simply not private and the grid is, in principle, detectable.
* **Keyed:** set a non-public ``seed`` and the per-weight dither becomes
  unpredictable, so the pattern looks like noise and only a holder of the seed
  can read it. Recovery is identical with the right seed, ~50 % with a wrong
  one. The seed is agreed sender<->extractor ahead of time, never stored in
  the model.

Either way, ``step`` and ``seed`` fully define decoding; the clean model does
not enter the receiver.

WHAT IS LEARNED
---------------
``QIMCapacityGate`` predicts a per-weight embedding strength ``alpha`` in
[0, 1] (distortion-compensated QIM)::

    modified = w + alpha * (Q_bit(w) - w)

``alpha`` is differentiable for both objectives: the classification loss
pushes it down on sensitive weights, the payload loss pushes it up, and the
capacity term rewards using more weights. Its inputs are standardised so the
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


def lattice_dither(num_pixels: int, raw_step: float, seed: int) -> torch.Tensor:
    """Per-weight lattice offset in [0, raw_step), reproducible from seed.

    Public when ``seed`` is a documented constant (keyless), secret otherwise.
    """
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    return torch.rand(num_pixels, generator=generator, dtype=torch.float64) * raw_step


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
    """Sender: dither-modulation QIM in raw weight units with a learned gate.

    Call :meth:`prepare` once with the clean host's weight image before use.
    The forward signature matches ``WeightPayloadEncoder`` so the pipeline,
    trainer and evaluator can use either. The pipeline works in the clean
    host's normalised float space; this module converts to raw weight units
    internally so the lattice the receiver reads is model-independent.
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
        # ``step`` is given in normalised units (fraction of the clean weight
        # range); prepare() converts it once to the absolute raw step the
        # receiver uses.
        self.step_norm = float(step)
        self.seed = int(seed)
        self.raw_step = 0.0
        self.norm_mean = 0.0
        self.norm_scale = 1.0
        self.capacity_gate: QIMCapacityGate | None = (
            QIMCapacityGate(3, gate_hidden, gate_init_logit) if adaptive else None
        )
        # Host-specific, recomputed from the clean host at construction time,
        # so they are not saved in checkpoints.
        self.register_buffer("dither_raw", torch.empty(0), persistent=False)
        self.register_buffer("cell_index", torch.empty(0, dtype=torch.long), persistent=False)
        self.register_buffer("valid_mask", torch.empty(0), persistent=False)
        self.register_buffer("gate_features", torch.empty(0), persistent=False)

    @torch.no_grad()
    def prepare(
        self,
        clean_image: torch.Tensor,
        weight_records: Sequence[WeightTensor],
        mean: float,
        scale: float,
        num_values: int,
    ) -> float:
        """Precompute the raw lattice, cell map and gate features.

        Returns the absolute ``raw_step`` the receiver must be told (public).
        """
        side = clean_image.shape[-1]
        device = self.dither_raw.device
        self.norm_mean = float(mean)
        self.norm_scale = float(scale)
        self.raw_step = self.step_norm * self.norm_scale
        self.dither_raw = lattice_dither(side * side, self.raw_step, self.seed).reshape(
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
        return self.raw_step

    def forward(
        self, weight_representation: torch.Tensor, payload: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.dither_raw.numel() == 0:
            raise RuntimeError("QIMEmbedder.prepare() must be called before use.")
        if payload.shape[-1] != self.payload_bits:
            raise ValueError(
                f"Expected payload of {self.payload_bits} bits, got {payload.shape[-1]}."
            )
        device_type = weight_representation.device.type
        with torch.autocast(device_type=device_type, enabled=False):
            x_norm = weight_representation.float()
            batch, _, height, width = x_norm.shape
            # Work in raw weight units so the lattice matches the receiver.
            x_raw = x_norm * self.norm_scale + self.norm_mean
            bits = payload.float()
            padded = F.pad(bits, (0, self.grid_side * self.grid_side - self.payload_bits))
            pixel_bits = padded[:, self.cell_index].reshape(batch, 1, height, width)
            step = self.raw_step
            # Coset offset: bit 0 -> dither, bit 1 -> dither + step/2.
            offset = self.dither_raw + pixel_bits * (step / 2)
            target_raw = offset + step * torch.round((x_raw - offset) / step)
            if self.capacity_gate is not None:
                gate = self.capacity_gate(self.gate_features).expand(batch, -1, -1, -1)
            else:
                gate = torch.ones_like(x_raw)
            # Blend in raw space, skip padding cells, convert back to the
            # pipeline's normalised space.
            modified_raw = x_raw + gate * (target_raw - x_raw) * self.valid_mask
            modified_norm = (modified_raw - self.norm_mean) / self.norm_scale
        out_gate = gate if self.capacity_gate is not None else None
        return modified_norm.to(weight_representation.dtype), out_gate


class QIMDecoder(nn.Module):
    """Receiver: blind QIM decoding from the modified weights alone.

    Persistent buffers hold only the *public* lattice parameters: the absolute
    raw step and the dither seed. The clean model and its normalisation are
    never needed. There are no learned parameters; ``temperature`` only scales
    logits for the training BCE.
    """

    def __init__(self, raw_step: float = 0.0, seed: int = 0, temperature: float = 10.0):
        super().__init__()
        self.register_buffer("qim_step", torch.tensor(float(raw_step), dtype=torch.float64))
        self.register_buffer("qim_seed", torch.tensor(int(seed), dtype=torch.long))
        self.register_buffer("temperature", torch.tensor(float(temperature)))
        self._cache: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}

    @torch.no_grad()
    def set_lattice(self, raw_step: float) -> None:
        self.qim_step.fill_(float(raw_step))
        self._cache.clear()

    def _layout(self, side: int, grid_side: int, device: torch.device):
        key = (side, grid_side, str(device), float(self.qim_step), int(self.qim_seed))
        if key not in self._cache:
            dither = lattice_dither(side * side, float(self.qim_step), int(self.qim_seed))
            cells = pixel_to_cell_index(side, side, grid_side)
            self._cache[key] = (dither.to(device), cells.to(device))
        return self._cache[key]

    def _scores_from_raw(
        self, raw: torch.Tensor, num_bits: int, num_values: int | None
    ) -> torch.Tensor:
        """Mean ``-cos(phase)`` per cell from raw weights; positive => bit 1."""
        if float(self.qim_step) <= 0:
            raise RuntimeError("QIM lattice step is unset; call set_lattice().")
        batch = raw.shape[0]
        total = raw.shape[-1]
        side = int(math.isqrt(total))
        grid_side = math.ceil(math.sqrt(num_bits))
        dither, cells = self._layout(side, grid_side, raw.device)
        phase = (2 * math.pi / float(self.qim_step)) * (raw.double() - dither)
        score = (-torch.cos(phase)).to(torch.float64)
        valid = torch.ones(total, device=raw.device, dtype=torch.float64)
        if num_values is not None:
            valid[num_values:] = 0.0
        score = score * valid
        sums = torch.zeros(batch, grid_side * grid_side, device=raw.device, dtype=torch.float64)
        sums = sums.index_add(1, cells, score)
        counts = torch.zeros(
            grid_side * grid_side, device=raw.device, dtype=torch.float64
        ).index_add(0, cells, valid)
        return sums / counts.clamp_min(1.0)

    def forward(
        self,
        weight_representation: torch.Tensor,
        num_bits: int,
        num_values: int | None = None,
        mean: float = 0.0,
        scale: float = 1.0,
    ) -> torch.Tensor:
        """Training-path logits from the pipeline's normalised image.

        The pipeline keeps weights in the clean host's normalised space for the
        differentiable classification path, so convert back to raw units here
        with the (training-time available) ``mean``/``scale``. The real
        receiver never uses this path — it calls :meth:`decode_flat_weights`
        on raw weights with no normalisation.
        """
        device_type = weight_representation.device.type
        with torch.autocast(device_type=device_type, enabled=False):
            flat = weight_representation.reshape(weight_representation.shape[0], -1)
            raw = flat * float(scale) + float(mean)
            scores = self._scores_from_raw(raw, num_bits, num_values)
        return (scores * self.temperature.double()).to(weight_representation.dtype)

    @torch.no_grad()
    def decode(
        self,
        weight_representation: torch.Tensor,
        num_bits: int,
        threshold: float = 0.0,
        num_values: int | None = None,
        mean: float = 0.0,
        scale: float = 1.0,
    ) -> torch.Tensor:
        logits = self.forward(weight_representation, num_bits, num_values, mean, scale)
        return (logits[:, :num_bits] > threshold).to(torch.uint8).cpu()

    @torch.no_grad()
    def decode_flat_weights(
        self, modified_weights: torch.Tensor, num_bits: int, threshold: float = 0.0
    ) -> torch.Tensor:
        """Blind decode from flattened modified float32 weights only.

        No clean model, mean or scale is used — only the public raw step and
        seed. ``modified_weights`` must be the learnable weights in
        ``extract_parameters`` order.
        """
        flat = modified_weights.reshape(-1).double().to(self.qim_step.device)
        num_values = flat.numel()
        side = math.ceil(math.sqrt(num_values))
        padded = F.pad(flat, (0, side * side - num_values)).unsqueeze(0)
        scores = self._scores_from_raw(padded, num_bits, num_values)
        return (scores[:, :num_bits] > threshold).to(torch.uint8).cpu()
