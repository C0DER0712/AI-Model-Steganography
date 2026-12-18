"""Tests for the full Baluja-style weight-stego port.

These cover the deterministic plumbing (packing, shapes, RS math). The learned
recovery itself is *lossy by design* — its bit-error rate is an empirical result
measured in the Kaggle notebook, not something to assert here.
"""

from __future__ import annotations

import numpy as np
import torch

from models.baluja import (
    BalujaConfig,
    BalujaStego,
    cover_patches_to_weights,
    payload_to_secret_patches,
    rs_overhead_for_error_rate,
    secret_patches_to_payload,
    weights_to_cover_patches,
)


def test_secret_pack_unpack_roundtrip_when_bits_perfect():
    payload = b"a perfectly revealed secret \x00\xff\x10" * 3
    patch, num_patches = 16, 20
    secret = payload_to_secret_patches(payload, patch=patch, num_patches=num_patches)
    assert secret.shape == (num_patches, 1, patch, patch)
    assert set(torch.unique(secret).tolist()) <= {0.0, 1.0}
    # If the reveal net were perfect (returns the secret bits), vote recovers exactly.
    recovered = secret_patches_to_payload(secret, num_payload_bytes=len(payload))
    assert recovered == payload


def test_cover_patch_roundtrip_preserves_weights():
    rng = np.random.default_rng(0)
    v = (rng.random(5000).astype(np.float32) * 2 - 1)  # normalised [-1,1]
    patches, num_real = weights_to_cover_patches(v, patch=32)
    assert patches.shape[1:] == (1, 32, 32)
    back = cover_patches_to_weights(patches, num_real=num_real)
    assert back.shape == v.shape
    assert np.allclose(back, v, atol=0, rtol=0)


def test_container_residual_is_bounded():
    cfg = BalujaConfig(patch=16, base_channels=8, depth=2, max_delta=0.05)
    model = BalujaStego(cfg).eval()
    cover = torch.rand(4, 1, 16, 16) * 2 - 1
    secret = torch.randint(0, 2, (4, 1, 16, 16)).float()
    with torch.no_grad():
        container = model.embed(cover, secret)
    assert container.shape == cover.shape
    # Hide net bounds |container - cover| by max_delta (pre-clamp).
    assert float((container - cover).abs().max()) <= cfg.max_delta + 1e-5


def test_reveal_is_blind_container_only():
    cfg = BalujaConfig(patch=16, base_channels=8, depth=2)
    model = BalujaStego(cfg).eval()
    container = torch.rand(3, 1, 16, 16) * 2 - 1
    with torch.no_grad():
        logits = model.recover_logits(container)
    assert logits.shape == (3, 1, 16, 16)


def test_rs_overhead_zero_error_needs_no_parity():
    r = rs_overhead_for_error_rate(0.0)
    assert r["overhead_frac"] == 0.0
    assert r["feasible"] is True


def test_rs_overhead_grows_with_error_rate():
    low = rs_overhead_for_error_rate(0.001)
    high = rs_overhead_for_error_rate(0.05)
    assert low["feasible"]
    assert high["parity_bytes"] >= low["parity_bytes"]
    assert high["overhead_frac"] >= low["overhead_frac"]


def test_rs_overhead_infeasible_for_extreme_error():
    r = rs_overhead_for_error_rate(0.45)
    # Nearly half the bytes wrong cannot be fixed by one RS(255,*) block.
    assert r["feasible"] is False
