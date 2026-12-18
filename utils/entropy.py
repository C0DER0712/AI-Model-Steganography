"""Entropy-controlled benign payloads for detector sensitivity studies.

The Model X-Ray SRNet keys off the *residual statistics* of the modified
weights. Those statistics depend on what bytes the payload writes into the
carrier, which in turn depends on the payload's entropy:

* A **low-entropy** payload (e.g. plain ASCII text, a README, a config file)
  writes structured, non-uniform bytes into the mantissa LSBs.
* A **high-entropy** payload (e.g. compressed or encrypted data, or the
  random-byte surrogate the paper uses) writes near-uniform bytes.

A detector tuned on one end of that range need not generalise to the other,
so a defensible evasion study must sweep payload entropy rather than only
testing the max-entropy random case. This module generates reproducible
benign payloads at a *target Shannon entropy* and measures realised entropy.

Nothing here creates, transforms, or executes malware. All payloads are
benign byte sequences drawn from an explicit, documented i.i.d. source.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

__all__ = [
    "shannon_entropy",
    "byte_entropy_of_source",
    "solve_mix_weight",
    "make_entropy_payload",
    "default_entropy_levels",
]


def shannon_entropy(data: bytes | bytearray | memoryview | np.ndarray) -> float:
    """Return the empirical Shannon entropy of ``data`` in bits per byte.

    Args:
        data: Raw bytes (or a ``uint8`` array) to measure.

    Returns:
        Entropy in ``[0.0, 8.0]``. An empty input returns ``0.0``.
    """
    arr = np.frombuffer(bytes(data), dtype=np.uint8) if not isinstance(data, np.ndarray) \
        else np.asarray(data, dtype=np.uint8).reshape(-1)
    if arr.size == 0:
        return 0.0
    counts = np.bincount(arr, minlength=256).astype(np.float64)
    probs = counts[counts > 0] / arr.size
    return float(-(probs * np.log2(probs)).sum())


def byte_entropy_of_source(q: float) -> float:
    """Per-byte entropy of the mixture source used by :func:`make_entropy_payload`.

    The source emits a byte by drawing, independently:

    * with probability ``1 - q``: the fixed filler byte ``0``;
    * with probability ``q``: a byte uniform over all 256 values.

    So ``P(0) = (1 - q) + q / 256`` and ``P(k) = q / 256`` for ``k = 1..255``.
    Entropy increases monotonically from ``0`` bits (``q = 0``) to exactly
    ``8`` bits (``q = 1``, i.e. uniform over all 256 symbols), which makes
    ``q`` a clean, invertible knob for the whole ``[0, 8]`` range.

    Args:
        q: Mixture weight in ``[0, 1]``.

    Returns:
        Expected entropy in bits per byte for the given ``q``.
    """
    if not 0.0 <= q <= 1.0:
        raise ValueError("q must be in [0, 1]")
    if q <= 0.0:
        return 0.0
    p0 = (1.0 - q) + q / 256.0
    pk = q / 256.0
    terms = [p0] + [pk] * 255
    return float(-sum(p * math.log2(p) for p in terms if p > 0.0))


def solve_mix_weight(target_entropy: float, *, tol: float = 1e-10) -> float:
    """Invert :func:`byte_entropy_of_source`: find ``q`` giving ``target_entropy``.

    Uses bisection because the entropy is strictly increasing in ``q``.

    Args:
        target_entropy: Desired entropy in bits per byte, ``[0.0, 8.0]``.
        tol: Bisection tolerance on ``q``.

    Returns:
        The mixture weight ``q`` whose source entropy matches the target.

    Raises:
        ValueError: If ``target_entropy`` is outside ``[0, 8]``.
    """
    if not 0.0 <= target_entropy <= 8.0:
        raise ValueError("target_entropy must be in [0.0, 8.0] bits/byte")
    if target_entropy <= 0.0:
        return 0.0
    if target_entropy >= 8.0:
        return 1.0
    lo, hi = 0.0, 1.0
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if byte_entropy_of_source(mid) < target_entropy:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def make_entropy_payload(
    num_bytes: int,
    target_entropy: float,
    *,
    seed: int | None = None,
    filler: int = 0,
) -> bytes:
    """Generate a benign payload of ``num_bytes`` at a target Shannon entropy.

    The bytes are i.i.d. draws from the mixture source in
    :func:`byte_entropy_of_source`, so the *realised* entropy of a finite
    sample is close to, but not exactly, ``target_entropy`` (measure it with
    :func:`shannon_entropy`). ``target_entropy = 8.0`` reproduces the uniform
    random-byte payload the Model X-Ray paper uses; ``target_entropy`` near
    ``0`` produces a highly repetitive, text-like low-entropy payload.

    Args:
        num_bytes: Payload length in bytes (``>= 0``).
        target_entropy: Target entropy in bits per byte, ``[0.0, 8.0]``.
        seed: Optional seed for reproducibility.
        filler: The low-entropy filler byte value (``0..255``), default ``0``.

    Returns:
        Payload bytes of length ``num_bytes``.
    """
    if num_bytes < 0:
        raise ValueError("num_bytes must be non-negative")
    if not 0 <= filler <= 255:
        raise ValueError("filler must be a byte value in 0..255")
    if num_bytes == 0:
        return b""

    rng = np.random.default_rng(seed)
    q = solve_mix_weight(target_entropy)
    # Draw which positions are "random" vs "filler", then fill them.
    out = np.full(num_bytes, filler, dtype=np.uint8)
    if q > 0.0:
        is_random = rng.random(num_bytes) < q
        n_random = int(is_random.sum())
        if n_random:
            out[is_random] = rng.integers(0, 256, size=n_random, dtype=np.uint8)
    return out.tobytes()


def default_entropy_levels() -> list[float]:
    """A reasonable default entropy sweep for detector studies (bits/byte).

    Spans structured/low-entropy payloads through the uniform-random extreme
    the paper uses, so a detection-vs-entropy curve can be drawn.
    """
    return [0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
