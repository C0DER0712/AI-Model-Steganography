import math

import numpy as np
import pytest

from utils.entropy import (
    byte_entropy_of_source,
    default_entropy_levels,
    make_entropy_payload,
    shannon_entropy,
    solve_mix_weight,
)


def test_shannon_entropy_bounds() -> None:
    assert shannon_entropy(b"") == 0.0
    assert shannon_entropy(b"\x00" * 1000) == pytest.approx(0.0)
    uniform = np.arange(256, dtype=np.uint8).tobytes() * 8
    assert shannon_entropy(uniform) == pytest.approx(8.0, abs=1e-9)


def test_source_entropy_monotonic_and_endpoints() -> None:
    assert byte_entropy_of_source(0.0) == pytest.approx(0.0)
    assert byte_entropy_of_source(1.0) == pytest.approx(8.0, abs=1e-9)
    vals = [byte_entropy_of_source(q) for q in np.linspace(0, 1, 50)]
    assert all(b >= a - 1e-12 for a, b in zip(vals, vals[1:]))


@pytest.mark.parametrize("target", [0.5, 1.0, 2.5, 4.0, 6.0, 7.5])
def test_solve_mix_weight_inverts_source_entropy(target: float) -> None:
    q = solve_mix_weight(target)
    assert byte_entropy_of_source(q) == pytest.approx(target, abs=1e-6)


@pytest.mark.parametrize("target", default_entropy_levels())
def test_make_entropy_payload_realises_target(target: float) -> None:
    payload = make_entropy_payload(32 * 1024, target, seed=11)
    assert len(payload) == 32 * 1024
    # A finite 32 KiB sample tracks the target source entropy closely.
    assert shannon_entropy(payload) == pytest.approx(target, abs=0.15)


def test_make_entropy_payload_is_deterministic() -> None:
    a = make_entropy_payload(4096, 5.0, seed=3)
    b = make_entropy_payload(4096, 5.0, seed=3)
    c = make_entropy_payload(4096, 5.0, seed=4)
    assert a == b
    assert a != c


def test_make_entropy_payload_validates() -> None:
    assert make_entropy_payload(0, 4.0) == b""
    with pytest.raises(ValueError):
        make_entropy_payload(10, 9.0)
    with pytest.raises(ValueError):
        make_entropy_payload(-1, 4.0)


def test_zero_entropy_is_all_filler() -> None:
    payload = make_entropy_payload(500, 0.0, seed=1, filler=7)
    assert payload == bytes([7]) * 500
