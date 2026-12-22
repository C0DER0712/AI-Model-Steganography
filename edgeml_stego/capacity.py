"""Secondary strand: covert capacity of the quantized carrier vs model size.

Two distinct capacities, kept separate on purpose (this is the old RQ3, retained
as the secondary quantitative result per the reframing):

* **Robust capacity** -- the number of INT8 codebook positions the
  quantization-native carrier can embed in and recover byte-exact
  (``|code| < channel_max``). This scales ~linearly with the parameter count and
  is what the notebook's CPU smoke path sweeps.
* **Detectability-constrained (square-root-law) capacity** -- the largest payload
  that is *both* recoverable *and* undetectable below a strong detector's ROC
  threshold. The square-root law (Ker 2008) predicts this grows like ``n**0.5``
  for additive image covers; whether it holds for *weights* at TinyML scale is
  the open question. It needs the strong SRNet/FSL detector, so it is computed on
  the GPU path (reusing ``scripts/train_detector.py`` /
  ``evaluation/fsl_detector.py``); this module supplies the sweep harness and the
  power-law fit that the notebook applies to the measured series.

:func:`fit_power_law` returns the fitted exponent so the notebook can report it
descriptively (the reframing explicitly allows dropping √n to a descriptive
result if the TinyML-scale fit is noisy -- we do not assert 0.5).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from edgeml_stego.carriers import _embedding_geometry
from edgeml_stego.tflite_quant import QuantScheme, quantize_records
from utils.weights import WeightTensor, extract_parameters


@dataclass(frozen=True)
class CapacityPoint:
    label: str
    num_parameters: int
    robust_capacity_bits: int
    bits_per_parameter: float


def quant_native_capacity_bits(
    records: Sequence[WeightTensor], scheme: QuantScheme = QuantScheme()
) -> int:
    """Byte-exact embedding capacity of the quantization-native carrier (bits)."""
    _codes, _chmax, mask = _embedding_geometry(quantize_records(records, scheme))
    return int(mask.sum())


def capacity_sweep(
    zoo: Sequence[tuple[str, object]], scheme: QuantScheme = QuantScheme()
) -> list[CapacityPoint]:
    """Robust capacity vs parameter count across a model zoo.

    Each zoo entry is ``(label, model)`` where ``model`` exposes
    ``named_parameters`` (a torch ``nn.Module``).
    """
    points: list[CapacityPoint] = []
    for label, model in zoo:
        records = extract_parameters(model)  # type: ignore[arg-type]
        n = sum(int(r.values.numel()) for r in records)
        cap = quant_native_capacity_bits(records, scheme)
        points.append(
            CapacityPoint(
                label=label,
                num_parameters=n,
                robust_capacity_bits=cap,
                bits_per_parameter=cap / max(n, 1),
            )
        )
    return points


@dataclass(frozen=True)
class PowerLawFit:
    """``capacity ~= coefficient * n ** exponent`` fitted in log-log space."""

    exponent: float
    coefficient: float
    r_squared: float

    def predict(self, n: float) -> float:
        return self.coefficient * (n ** self.exponent)


def fit_power_law(sizes: Sequence[float], capacities: Sequence[float]) -> PowerLawFit:
    """Least-squares fit of ``log(capacity)`` on ``log(size)``.

    Returns the exponent (0.5 would be the classic square-root law), the
    coefficient, and the R^2 of the log-log fit. Needs >= 2 distinct sizes.
    """
    n = np.asarray(sizes, dtype=np.float64)
    c = np.asarray(capacities, dtype=np.float64)
    mask = (n > 0) & (c > 0)
    n, c = n[mask], c[mask]
    if n.size < 2 or np.unique(n).size < 2:
        raise ValueError("Need at least two distinct positive sizes to fit a power law.")
    logn, logc = np.log(n), np.log(c)
    slope, intercept = np.polyfit(logn, logc, 1)
    pred = slope * logn + intercept
    ss_res = float(((logc - pred) ** 2).sum())
    ss_tot = float(((logc - logc.mean()) ** 2).sum())
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return PowerLawFit(exponent=float(slope), coefficient=float(np.exp(intercept)), r_squared=r2)
