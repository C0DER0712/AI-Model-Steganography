"""Tests for the keyed QIM blind channel (models/qim.py)."""

from __future__ import annotations

import pytest
import torch

from models.encoder import EncoderConfig
from models.pipeline import EmbeddingPipeline, PipelineConfig
from models.qim import QIMDecoder, pixel_to_cell_index
from training.losses import CompositeLoss, LossWeights
from utils.representation import float_image_to_weights

BITS = 389  # tiny host: 20x20 grid, last row stops before its padding


def _pipeline(seed: int = 7, adaptive: bool = True) -> EmbeddingPipeline:
    torch.manual_seed(0)
    return EmbeddingPipeline(
        PipelineConfig(
            host_model_name="tiny",
            host_model_num_classes=10,
            encoder=EncoderConfig(payload_dim=BITS, adaptive_capacity=adaptive),
            payload_bits=BITS,
            reference_decoding=False,
            blind_scheme="qim",
            qim_seed=seed,
            run_detector=False,
        )
    )


def _raw_modified(pipeline: EmbeddingPipeline, payload: torch.Tensor) -> torch.Tensor:
    modified, _ = pipeline.encode(payload)
    return float_image_to_weights(
        modified[0],
        mean=pipeline._norm_mean,
        scale=pipeline._norm_scale,
        num_values=pipeline._num_weight_values,
    )


def test_cell_index_covers_every_cell() -> None:
    cells = pixel_to_cell_index(42, 42, 20)
    assert cells.unique().numel() == 400


def test_blind_roundtrip_from_raw_weights_is_exact() -> None:
    pipeline = _pipeline()
    payload = torch.randint(0, 2, (BITS,)).float()
    raw = _raw_modified(pipeline, payload)
    recovered = pipeline.decode_flat_weights(raw, BITS)[0]
    assert torch.equal(recovered.float(), payload)


def test_perturbation_is_bounded_by_half_step() -> None:
    pipeline = _pipeline()
    payload = torch.randint(0, 2, (BITS,)).float()
    raw = _raw_modified(pipeline, payload)
    clean = torch.cat([r.values.reshape(-1) for r in pipeline._cached_weight_records])
    raw_step = pipeline.config.qim_step * pipeline._norm_scale
    assert (raw - clean).abs().max() <= raw_step / 2 + 1e-6


def test_wrong_key_reads_noise() -> None:
    pipeline = _pipeline(seed=7)
    payload = torch.randint(0, 2, (BITS,)).float()
    raw = _raw_modified(pipeline, payload)
    raw_step = pipeline.config.qim_step * pipeline._norm_scale
    wrong = QIMDecoder(raw_step=raw_step, seed=8)  # wrong seed, same public step
    accuracy = (wrong.decode_flat_weights(raw, BITS)[0].float() == payload).float().mean()
    assert 0.35 < accuracy < 0.65


def test_gate_receives_gradient_from_first_step() -> None:
    pipeline = _pipeline()
    pipeline.train()
    payload = torch.randint(0, 2, (BITS,)).float()
    images = torch.randn(4, 3, 32, 32)
    labels = torch.randint(0, 10, (4,))
    outputs = pipeline(images, labels, payload)
    loss = CompositeLoss(
        LossWeights(classification=1.0, payload=2.0, distortion=0.0, detector=0.0, capacity=0.1)
    )(outputs)
    loss.total.backward()
    first = pipeline.encoder.capacity_gate.net[0].weight.grad
    assert first is not None and first.abs().sum() > 0


def test_decoder_needs_only_public_step_and_seed() -> None:
    """A fresh receiver with just the public raw step + seed decodes exactly.

    No clean model, mean or scale is supplied to the receiver.
    """
    pipeline = _pipeline()
    raw_step = pipeline.config.qim_step * pipeline._norm_scale
    receiver = QIMDecoder(raw_step=raw_step, seed=pipeline.config.qim_seed)
    payload = torch.randint(0, 2, (BITS,)).float()
    raw = _raw_modified(pipeline, payload)
    assert torch.equal(receiver.decode_flat_weights(raw, BITS)[0].float(), payload)


def test_payload_cells_in_padding_are_rejected() -> None:
    with pytest.raises(ValueError, match="padding"):
        EmbeddingPipeline(
            PipelineConfig(
                host_model_name="tiny",
                host_model_num_classes=10,
                encoder=EncoderConfig(payload_dim=512, adaptive_capacity=True),
                payload_bits=512,
                reference_decoding=False,
                blind_scheme="qim",
                run_detector=False,
            )
        )
