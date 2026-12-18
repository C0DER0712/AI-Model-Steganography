import numpy as np
import pytest
import torch
import torch.nn as nn

from utils.detector_carriers import (
    attackable_flat_weights,
    decode_qim_carrier,
    embed_qim_carrier,
    embed_xlsb_carrier,
    perturbation_stats,
    qim_step_for_relative,
)
from utils.detector_data import embed_random_lsb_payload
from utils.entropy import make_entropy_payload


def _tiny_state_dict(seed: int = 0):
    torch.manual_seed(seed)
    model = nn.Sequential(
        nn.Conv2d(3, 8, 3, padding=1),
        nn.BatchNorm2d(8),
        nn.ReLU(),
        nn.Conv2d(8, 8, 3, padding=1),
        nn.Flatten(),
        nn.Linear(8 * 16 * 16, 10),
    )
    return model.state_dict()


def test_xlsb_byte_core_matches_random_wrapper() -> None:
    sd = _tiny_state_dict()
    payload_bytes = 2048
    seed = 5
    rng_payload = np.random.default_rng(seed).bytes(payload_bytes)
    a = embed_xlsb_carrier(sd, severity=6, payload=rng_payload)
    b = embed_random_lsb_payload(sd, severity=6, payload_bytes=payload_bytes, seed=seed)
    for k in a:
        assert torch.equal(a[k], b[k]), k


def test_qim_carrier_exact_blind_recovery() -> None:
    sd = _tiny_state_dict(1)
    payload = make_entropy_payload(1024, 8.0, seed=2)
    step = qim_step_for_relative(sd, 0.5)
    mod = embed_qim_carrier(sd, step=step, payload=payload, seed=20261216)
    rec = decode_qim_carrier(mod, step=step, seed=20261216, num_payload_bytes=len(payload))
    assert rec == payload


def test_qim_carrier_survives_fp32_save_reload(tmp_path) -> None:
    sd = _tiny_state_dict(2)
    payload = make_entropy_payload(1024, 6.0, seed=9)
    step = qim_step_for_relative(sd, 0.5)
    mod = embed_qim_carrier(sd, step=step, payload=payload, seed=123)
    path = tmp_path / "carrier.pt"
    torch.save(mod, path)
    reloaded = torch.load(path, weights_only=False)
    rec = decode_qim_carrier(reloaded, step=step, seed=123, num_payload_bytes=len(payload))
    assert rec == payload


def test_qim_wrong_seed_is_near_chance() -> None:
    sd = _tiny_state_dict(3)
    payload = make_entropy_payload(1024, 8.0, seed=4)
    step = qim_step_for_relative(sd, 0.5)
    mod = embed_qim_carrier(sd, step=step, payload=payload, seed=1000)
    bad = decode_qim_carrier(mod, step=step, seed=2000, num_payload_bytes=len(payload))
    ok_bits = np.unpackbits(np.frombuffer(payload, dtype=np.uint8))
    bad_bits = np.unpackbits(np.frombuffer(bad, dtype=np.uint8))
    acc = float((ok_bits == bad_bits).mean())
    assert 0.4 < acc < 0.6


def test_perturbation_stats_sane() -> None:
    sd = _tiny_state_dict(4)
    step = qim_step_for_relative(sd, 1.0)
    mod = embed_qim_carrier(sd, step=step, payload=b"hello world", seed=7)
    stats = perturbation_stats(sd, mod)
    assert stats["num_params"] == attackable_flat_weights(sd).size
    assert 0.0 < stats["max_abs_change"] <= step / 2 + 1e-6
    assert stats["mean_abs_change"] > 0.0


def test_qim_step_for_relative_positive() -> None:
    sd = _tiny_state_dict(5)
    assert qim_step_for_relative(sd, 0.1) > 0.0
    with pytest.raises(ValueError):
        qim_step_for_relative(sd, 0.0)
