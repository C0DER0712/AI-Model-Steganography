"""End-to-end steganographic embedding pipeline.

Wires together the host model, weight extraction, Model X-Ray representation,
encoder, decoder, and frozen differentiable detector into a single
:class:`torch.nn.Module`.

Gradient flow
-------------
* **Payload recovery**: decoder loss → decoder parameters, encoder parameters.
* **Weight distortion**: MSE on representations → encoder parameters.
* **Detector evasion**: frozen-detector loss → (flows through frozen activations)
  → modified representation → encoder parameters.
* **Classification preservation**: cross-entropy on host model logits →
  (via STE through weight reconstruction) → encoder parameters.

The frozen detector's *parameters* never receive gradient updates.  The
encoder's parameters do, because the modified representation tensor produced
by the encoder carries ``requires_grad=True`` and the detector's activations
are differentiable with respect to their *inputs*.

Representation spaces
---------------------
The encoder and decoder operate in **float weight space**: a single-channel
image holding one normalised float32 value per weight. Reconstructing weights
for the classification objective is therefore an ordinary differentiable
affine map (``float_image_to_weights``) with no STE required.

The detector still consumes the **4-channel IEEE754 byte image**. That byte
packing is non-differentiable, so a Straight-Through Estimator
(``_WeightsToChannelsSTE``) bridges the modified float weights into the
detector's byte input, letting the detector-evasion loss still reach the
encoder.
"""

from __future__ import annotations

import math
import logging
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from evaluation.differentiable_detector import DifferentiableDetector, DifferentiableDetectorConfig
from models.decoder import DensePayloadDecoder, DecoderConfig, build_decoder
from models.encoder import EncoderConfig, WeightPayloadEncoder, build_encoder
from models.qim import QIMDecoder, QIMEmbedder
from models.host_models import HostModelAdapter, HostModelConfig, HostModelName, build_host_model
from training.losses import LossInputs
from utils.representation import (
    float_image_to_weights,
    weights_to_channels,
    weights_to_float_image,
)
from utils.weights import WeightTensor, extract_parameters, flatten_weights

logger = logging.getLogger(__name__)
MAX_ENCODER_DECODER_PARAMETERS = 1_000_000


@dataclass(frozen=True)
class PipelineConfig:
    """Full pipeline configuration."""

    host_model_name: HostModelName = "resnet18"
    host_model_num_classes: int = 1000
    host_model_pretrained: bool = False
    host_model_checkpoint: str | None = None
    train_host_model: bool = False
    encoder: EncoderConfig = None          # type: ignore[assignment]
    decoder: DecoderConfig = None          # type: ignore[assignment]
    detector: DifferentiableDetectorConfig = None  # type: ignore[assignment]
    payload_bits: int = 8192  # 1024 bytes
    payload_replicas: int = 1
    run_classification: bool = True
    run_detector: bool = True
    # True: keyed decode from modified-minus-clean representation.
    # False: blind reveal from the modified weights after receiver-side
    # normalization; no clean host representation enters the decoder.
    reference_decoding: bool = True
    # Blind-mode channel (only used when reference_decoding=False):
    #   "qim"     keyed dither-modulation QIM + learned capacity gate
    #             (models/qim.py). Host-interference free; recommended.
    #   "learned" CNN encoder + CNN/attention reveal network on raw modified
    #             weights. Kept as the baseline; limited by host interference.
    blind_scheme: str = "learned"
    qim_step: float = 0.001
    qim_seed: int = 0
    qim_temperature: float = 10.0
    qim_gate_hidden: int = 16
    qim_gate_init_logit: float = 2.0

    def __post_init__(self) -> None:
        if self.blind_scheme not in {"learned", "qim"}:
            raise ValueError("blind_scheme must be 'learned' or 'qim'.")
        if self.encoder is None:
            object.__setattr__(self, "encoder", EncoderConfig(payload_dim=self.payload_bits))
        if self.decoder is None:
            object.__setattr__(self, "decoder", DecoderConfig())
        if self.detector is None:
            object.__setattr__(self, "detector", DifferentiableDetectorConfig())
        expected_decoder_channels = 1 if self.reference_decoding else 2
        if self.decoder.input_channels != expected_decoder_channels:
            object.__setattr__(
                self, "decoder",
                replace(self.decoder, input_channels=expected_decoder_channels),
            )


class EmbeddingPipeline(nn.Module):
    """Full steganographic embedding pipeline."""

    def __init__(self, config: PipelineConfig | None = None) -> None:
        super().__init__()
        cfg = config or PipelineConfig()
        self.config = cfg

        self.host_model: HostModelAdapter = build_host_model(
            cfg.host_model_name,
            num_classes=cfg.host_model_num_classes,
            # A task checkpoint fully replaces initialization weights. Avoid
            # downloading ImageNet weights (and creating a random task head)
            # when the checkpoint will be loaded immediately afterward.
            pretrained=cfg.host_model_pretrained and cfg.host_model_checkpoint is None,
        )
        if cfg.host_model_checkpoint is not None:
            self._load_host_checkpoint(cfg.host_model_checkpoint)
        elif (
            cfg.host_model_name not in {"tiny", "tiny_bn"}
            and
            cfg.host_model_num_classes != 1000
            and not cfg.train_host_model
        ):
            raise ValueError(
                "A non-ImageNet host with a task-specific class count must be "
                "initialized from a trained --host-checkpoint or trained with "
                "train_host_model=True. Refusing to evaluate random classifier weights."
            )
        self.blind_qim = (not cfg.reference_decoding) and cfg.blind_scheme == "qim"
        if self.blind_qim:
            if cfg.train_host_model:
                raise ValueError("blind_scheme='qim' requires a frozen host model.")
            self.encoder = QIMEmbedder(
                payload_bits=cfg.payload_bits,
                step=cfg.qim_step,
                seed=cfg.qim_seed,
                adaptive=cfg.encoder.adaptive_capacity,
                gate_hidden=cfg.qim_gate_hidden,
                gate_init_logit=cfg.qim_gate_init_logit,
            )
            # raw_step is set from the clean host in the prepare() block below.
            self.decoder = QIMDecoder(
                raw_step=0.0, seed=cfg.qim_seed, temperature=cfg.qim_temperature
            )
        else:
            self.encoder = build_encoder(cfg.encoder)
            self.decoder = build_decoder(cfg.decoder)
        if (
            not self.blind_qim
            and cfg.decoder.gate_conditioned_local_attention
            and self.encoder.capacity_gate is not None
            and self.decoder.local_attention is not None
        ):
            self.decoder.local_attention.capacity_gate.load_state_dict(
                self.encoder.capacity_gate.state_dict()
            )
        trainable_payload_params = sum(
            parameter.numel()
            for module in (self.encoder, self.decoder)
            for parameter in module.parameters()
        )
        if trainable_payload_params > MAX_ENCODER_DECODER_PARAMETERS:
            raise ValueError(
                "Encoder plus decoder exceed the 1,000,000-parameter project "
                f"limit ({trainable_payload_params:,}). Reduce their widths or "
                "residual-block counts."
            )
        self.detector: DifferentiableDetector = DifferentiableDetector(cfg.detector)

        if not cfg.train_host_model:
            for param in self.host_model.parameters():
                param.requires_grad_(False)
            # Keep frozen host permanently in eval so BatchNorm never runs
            # its in-place running-stat update during functional_call.
            # In train mode each forward corrupts running_mean/running_var,
            # dropping host accuracy from ~95 % to random within one epoch.
            self.host_model.eval()

        self.detector.freeze()

        self._cached_weight_records: list[WeightTensor] | None = None
        self._cached_original_repr: torch.Tensor | None = None
        # Normalisation stats for the float weight image, needed to map
        # encoder outputs back to real weights (classification) and to bytes
        # (detector). Set when the host model is frozen and its weights fixed.
        self._norm_mean: float = 0.0
        self._norm_scale: float = 1.0
        self._num_weight_values: int = 0
        self.register_buffer(
            "_cached_original_repr_buf", torch.empty(0), persistent=False
        )
        if not cfg.train_host_model:
            self._cache_host_representation()

    def _cache_host_representation(self) -> None:
        """Snapshot the (frozen) host's normalised weight image and, in blind
        QIM mode, anchor the lattice to these exact weights.

        Must be re-run whenever the host weights change (e.g. after
        ``load_state_dict`` loads a different host), because the QIM lattice is
        defined in the carrier's own raw weight units.
        """
        with torch.no_grad():
            weight_records = extract_parameters(self.host_model.model)
            flat_weights = flatten_weights(weight_records)
            float_image, stats = weights_to_float_image(flat_weights)
            cached_repr = torch.from_numpy(float_image).float().to(
                self._cached_original_repr_buf.device
            )
        self._cached_weight_records = weight_records
        self._norm_mean = stats.mean
        self._norm_scale = stats.scale
        self._num_weight_values = stats.num_values
        # Buffer name kept for backward compatibility; now holds the
        # single-channel float image rather than the byte channels.
        self._cached_original_repr_buf = cached_repr
        if self.blind_qim:
            raw_step = self.encoder.prepare(
                cached_repr, weight_records,
                stats.mean, stats.scale, stats.num_values,
            )
            # The receiver needs only the public raw lattice step (and the
            # public seed already in the decoder): it reads the modified
            # float32 weights directly, with no clean model or per-model
            # normalisation statistics.
            self.decoder.set_lattice(raw_step)

    def _load_host_checkpoint(self, checkpoint_path: str) -> None:
        """Load a converged task-model checkpoint before payload embedding."""
        raw_path = checkpoint_path or "/kaggle/input/models/cs23b2013/mobile-net-pretrained/pytorch/default/1/mobilenet_v2_cifar10.pt"
        path = Path(raw_path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Host-model checkpoint not found: {path}")
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        state_dict = checkpoint
        if isinstance(checkpoint, dict):
            for key in ("state_dict", "model_state_dict", "model"):
                if key in checkpoint and isinstance(checkpoint[key], dict):
                    state_dict = checkpoint[key]
                    break
        if not isinstance(state_dict, dict):
            raise ValueError("Host-model checkpoint must contain a state dictionary.")
        # The backbone lives at self.host_model.model, whose keys are NOT
        # "model."-prefixed. Strip that prefix if the checkpoint was saved
        # from the adapter so the keys line up, then load into the backbone.
        cleaned = {
            (k[len("model."):] if k.startswith("model.") else k): v
            for k, v in state_dict.items()
        }
        self.host_model.model.load_state_dict(cleaned, strict=True)
        logger.info("Loaded task host checkpoint from %s", path)

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        """Load weights, keeping the QIM key consistent with this host.

        The QIM key (clean mean/scale) is saved with the decoder so the
        standalone receiver can use it. The sender, however, always embeds
        relative to the host loaded here, so if this host differs from the
        training host the key is reset to match it (otherwise every decoded
        bit would be noise).
        """
        result = super().load_state_dict(state_dict, strict=strict, assign=assign)
        if not self.config.train_host_model and self._cached_weight_records is not None:
            # load_state_dict may have replaced the host weights (e.g. an
            # evaluate run that built a placeholder host, then loaded the
            # trained checkpoint). Re-snapshot so the cached normalisation and,
            # for blind QIM, the lattice stay anchored to the actual carrier.
            previous_scale = self._norm_scale
            self._cache_host_representation()
            if self.blind_qim and not math.isclose(
                previous_scale, self._norm_scale, rel_tol=1e-6
            ):
                logger.info(
                    "Re-anchored QIM lattice to the loaded host (weight scale "
                    "%.6g -> %.6g).",
                    previous_scale, self._norm_scale,
                )
        return result

    # ------------------------------------------------------------------
    # Training-mode override
    # ------------------------------------------------------------------

    def train(self, mode: bool = True) -> "EmbeddingPipeline":
        """Set training mode, but keep a frozen host model in eval.

        ``nn.Module.train()`` recurses into every child including
        ``self.host_model``.  For a frozen host that must not have
        its BatchNorm running statistics corrupted by functional_call
        during training, we immediately restore eval mode afterward.
        """
        super().train(mode)
        if not self.config.train_host_model:
            self.host_model.eval()
        return self

    def forward(
        self,
        images: torch.Tensor,
        labels: torch.Tensor,
        payload_bits: torch.Tensor,
    ) -> LossInputs:
        """Run the full pipeline for one training step."""
        device = images.device
        image_batch_size = images.shape[0]

        num_replicas = max(1, min(self.config.payload_replicas, image_batch_size))

        if payload_bits.ndim == 1:
            payload_bits = payload_bits.unsqueeze(0).expand(num_replicas, -1)
        else:
            payload_bits = payload_bits[:num_replicas]
        payload_bits = payload_bits.to(device=device, dtype=torch.float32)

        if self._cached_weight_records is not None:
            weight_records = self._cached_weight_records
            original_repr = self._cached_original_repr_buf.to(device)
            norm_mean = self._norm_mean
            norm_scale = self._norm_scale
        else:
            weight_records = extract_parameters(self.host_model.model)
            flat_weights = flatten_weights(weight_records)
            float_image, stats = weights_to_float_image(flat_weights)
            original_repr = torch.from_numpy(float_image).float().to(device)
            norm_mean = stats.mean
            norm_scale = stats.scale

        num_weight_values = sum(record.values.numel() for record in weight_records)
        # original_repr is a single-channel float image (1, side, side).
        side = original_repr.shape[-1]
        bits_per_location = (
            1 if self.blind_qim else self.encoder.config.bits_per_pixel
        )
        max_payload_bits = (
            bits_per_location
            * original_repr.shape[-2]
            * original_repr.shape[-1]
        )
        if self.config.payload_bits > max_payload_bits:
            raise ValueError(
                f"Payload has {self.config.payload_bits:,} bits, but this host "
                f"representation supports at most {max_payload_bits:,} bits "
                f"with bits_per_pixel={bits_per_location}. "
                "Increase bits_per_pixel or use a larger host model."
            )
        if self.encoder.grid_side > min(original_repr.shape[-2:]):
            raise ValueError(
                f"Payload grid is {self.encoder.grid_side}x{self.encoder.grid_side}, "
                f"but the host representation is only {original_repr.shape[-2]}x"
                f"{original_repr.shape[-1]}. The encoder would spatially downsample "
                "payload cells and lose bits; increase bits_per_pixel or use a "
                "larger host model."
            )
        original_repr_batch = original_repr.unsqueeze(0).expand(num_replicas, -1, -1, -1)

        # ---- Encoder: produce modified representation ----
        modified_repr_batch = self.encoder(original_repr_batch, payload_bits)

        # Unpack tuple output if encoder returned (modified_repr, capacity_gate).
        if isinstance(modified_repr_batch, tuple):
            modified_repr_batch, capacity_gate = modified_repr_batch
        else:
            capacity_gate = None

        # No byte quantization: encoder/decoder stay in continuous float space.

        # ---- Decoder: recover payload from each replica ----
        if self.config.reference_decoding:
            decoder_input = modified_repr_batch - original_repr_batch
        elif self.blind_qim:
            # Normalised modified image; the decoder converts back to raw
            # units with the (training-time available) clean mean/scale.
            decoder_input = modified_repr_batch
        else:
            decoder_input = _normalize_modified_weights(
                modified_repr_batch,
                mean=norm_mean,
                scale=norm_scale,
                num_values=num_weight_values,
            )

        if self.blind_qim:
            payload_logits = self.decoder(
                decoder_input, self.config.payload_bits,
                num_values=num_weight_values, mean=norm_mean, scale=norm_scale,
            )
        else:
            payload_logits = self.decoder(decoder_input, self.config.payload_bits)
        payload_logits_flat = payload_logits.reshape(num_replicas, -1)[
            :, : self.config.payload_bits
        ]

        # ---- Detector: score the modified weights in byte space ----
        # The detector consumes the 4-channel IEEE754 image, so denormalise
        # the modified float weights back to real values and byte-pack them
        # through the STE (the only non-differentiable hop; gradient passes
        # straight through it back to the encoder).
        if self.config.run_detector:
            modified_flat_batch = (
                modified_repr_batch.reshape(num_replicas, side * side) * norm_scale
                + norm_mean
            )
            detector_image = _WeightsToChannelsSTE.apply(modified_flat_batch, side)
            detector_logits = self.detector(detector_image).squeeze(-1)
            detector_targets = torch.zeros_like(detector_logits)
        else:
            detector_logits = None
            detector_targets = None

        # ---- Classification with modified weights (differentiable) ----
        # float_image_to_weights is a plain affine map, so reconstruction is
        # differentiable end-to-end — no STE needed on this path.
        if self.config.run_classification:
            modified_flat = float_image_to_weights(
                modified_repr_batch[0],
                mean=norm_mean,
                scale=norm_scale,
                num_values=num_weight_values,
            )
            modified_params = _rebuild_params(
                modified_flat, weight_records, self.host_model.model
            )
            classification_logits = self.host_model.functional_forward(images, modified_params)
            classification_targets = labels
        else:
            classification_logits = None
            classification_targets = None

        return LossInputs(
            classification_logits=classification_logits,
            classification_targets=classification_targets,
            payload_logits=payload_logits_flat,
            payload_targets=payload_bits.reshape(num_replicas, -1)[
                :, : self.config.payload_bits
            ],
            modified_weights=modified_repr_batch,
            original_weights=original_repr_batch.detach(),
            detector_logits=detector_logits,
            detector_targets=detector_targets,
            capacity_gate=capacity_gate,
        )

    def encode(
        self,
        payload_bits: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode a payload into the host model weights (inference only)."""
        self.eval()
        with torch.no_grad():
            device = next(self.parameters()).device
            if payload_bits.ndim == 1:
                payload_bits = payload_bits.unsqueeze(0)
            payload_bits = payload_bits.to(device=device, dtype=torch.float32)
            weight_records = extract_parameters(self.host_model.model)
            flat_weights = flatten_weights(weight_records)
            float_image, _stats = weights_to_float_image(flat_weights)
            original_repr = torch.from_numpy(float_image).float().to(device)
            original_repr_batch = original_repr.unsqueeze(0)
            modified_repr = self.encoder(original_repr_batch, payload_bits)
            if isinstance(modified_repr, tuple):
                modified_repr, _ = modified_repr
        return modified_repr, original_repr_batch

    def decode(
        self,
        modified_repr: torch.Tensor,
        original_repr: torch.Tensor | None = None,
        num_bits: int | None = None,
    ) -> torch.Tensor:
        """Decode payload bits from a modified representation."""
        self.eval()
        with torch.no_grad():
            bits = num_bits or self.config.payload_bits
            if self.config.reference_decoding:
                if original_repr is None:
                    device = modified_repr.device
                    if self._cached_original_repr_buf.numel() > 0:
                        orig = self._cached_original_repr_buf.to(device).float()
                    else:
                        weight_records = extract_parameters(self.host_model.model)
                        flat = flatten_weights(weight_records)
                        float_image, _stats = weights_to_float_image(flat)
                        orig = torch.from_numpy(float_image).float().to(device)
                    orig = orig.unsqueeze(0).expand_as(modified_repr)
                else:
                    orig = original_repr.to(modified_repr.device).float()
                decoder_input = modified_repr.float() - orig
            elif self.blind_qim:
                return self.decoder.decode(
                    modified_repr, bits,
                    num_values=self._num_weight_values or None,
                    mean=self._norm_mean, scale=self._norm_scale,
                )
            else:
                decoder_input = modified_repr
            return self.decoder.decode(decoder_input, bits)

    def decode_flat_weights(
        self,
        modified_weights: torch.Tensor,
        num_bits: int | None = None,
    ) -> torch.Tensor:
        """Blind-decoding API: recover bits from modified weights alone.

        The caller supplies only the flattened modified float32 parameters in
        the same order used by ``extract_parameters``. This API is available
        only when the pipeline was configured with ``reference_decoding=False``.
        """
        if self.config.reference_decoding:
            raise ValueError(
                "decode_flat_weights requires reference_decoding=False."
            )
        return self.decoder.decode_flat_weights(
            modified_weights, num_bits or self.config.payload_bits
        )


def build_pipeline(config: PipelineConfig | None = None) -> EmbeddingPipeline:
    return EmbeddingPipeline(config)


def _normalize_modified_weights(
    modified_repr: torch.Tensor,
    *,
    mean: float,
    scale: float,
    num_values: int,
) -> torch.Tensor:
    """Differentiably apply the receiver's normalization to modified weights.

    ``modified_repr`` uses the clean host's affine normalization internally
    so the classifier path can reconstruct weights. A blind receiver has only
    the modified model, so derive fresh mean/max-abs statistics from those
    reconstructed weights, matching ``weights_to_float_image`` without a
    detach or CPU conversion.
    """
    batch, channels, height, width = modified_repr.shape
    flat = modified_repr.reshape(batch, -1) * scale + mean
    real_values = flat[:, :num_values]
    modified_mean = real_values.mean(dim=1, keepdim=True)
    centered = real_values - modified_mean
    modified_scale = centered.abs().amax(dim=1, keepdim=True).clamp_min(1e-12)
    normalized = centered / modified_scale
    if normalized.shape[1] < height * width:
        normalized = torch.nn.functional.pad(
            normalized, (0, height * width - normalized.shape[1])
        )
    return normalized[:, : height * width].reshape(batch, channels, height, width)


class _WeightsToChannelsSTE(torch.autograd.Function):
    """Byte-pack modified float32 weights into the 4-channel detector image.

    Only the detector consumes the byte representation; the encoder/decoder
    stay in float space. This STE bridges the two so the detector-evasion
    gradient still reaches the encoder.

    Forward:
        Denormalised modified weights (float32, shape ``(R, N)`` where
        ``N = side * side``) are byte-decomposed via
        :func:`utils.representation.weights_to_channels` (left unchanged) into
        the 4-channel IEEE754 image the SRNet-style detector expects, returned
        as float in ``[0, 255]`` with shape ``(R, 4, side, side)``.

    Backward (STE):
        Byte packing is a non-differentiable step function, so gradient is
        propagated straight through: each weight's gradient is the sum of the
        four byte channels that encode it, divided by the number of channels
        (4) to preserve scale.
    """

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        weights_flat: torch.Tensor,
        side: int,
    ) -> torch.Tensor:
        num_replicas, num_values = weights_flat.shape
        ctx.shape = (num_replicas, num_values)
        ctx.side = side

        weights_np = weights_flat.detach().cpu().numpy()
        channels = np.stack(
            [
                weights_to_channels(weights_np[r]).astype(np.float32)
                for r in range(num_replicas)
            ],
            axis=0,
        )  # (R, 4, side, side)
        return torch.from_numpy(channels).to(weights_flat.device)

    @staticmethod
    def backward(ctx: Any, grad_channels: torch.Tensor):  # type: ignore[override]
        num_replicas, num_values = ctx.shape
        side = ctx.side
        num_channels = grad_channels.shape[1]

        # STE: treat byte-packing as identity. Sum the per-channel gradients
        # back onto each weight pixel, then average across channels to keep
        # the gradient scale comparable to the forward magnitude.
        grad_pixels = grad_channels.sum(dim=1).reshape(num_replicas, side * side)
        grad_flat = grad_pixels[:, :num_values] / float(num_channels)
        return grad_flat, None


def _rebuild_params(
    modified_flat: torch.Tensor,
    weight_records: list[WeightTensor],
    model: nn.Module,
) -> dict[str, torch.Tensor]:
    """Reconstruct a parameter dict for ``functional_call`` from a flat tensor."""
    params: dict[str, torch.Tensor] = {}
    state = model.state_dict()
    device = modified_flat.device

    learnable_names: frozenset[str] = frozenset(
        name for name, _ in model.named_parameters()
    )

    offset = 0
    float_index = {rec.name: rec for rec in weight_records}

    for name, tensor in state.items():
        if name in float_index:
            rec = float_index[name]
            size = rec.values.numel()
            if name in learnable_names:
                values = modified_flat[offset: offset + size].reshape(rec.shape)
                params[name] = values.to(device=device, dtype=tensor.dtype)
            else:
                params[name] = tensor.to(device=device).detach()
            offset += size
        else:
            params[name] = tensor.to(device=device)

    return params
