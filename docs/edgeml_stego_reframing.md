# Edge Model-Stego: the quantization-native reframing

*Branch `EdgeML-stego`. Implements the reframed FYP from "Edge Model-Stego FYP:
Prior-Art Check and Reframing" (2026-12-22) on top of the existing proposal
`proposals/fyp_proposal_edge_model_stego.md`. Benign payloads only; the sole
success criterion is byte-exact SHA-256 recovery.*

---

## 1. Why reframe

The original proposal's headline was a "first systematic measurement" of whether
hidden payloads survive the edge compression pipeline, and whether compression is
a free sanitizer. The prior-art check showed that cell is now partly occupied and
partly contested by **NeuPerm** (arXiv:2510.20367), whose actual finding is the
*opposite* of the draft's assumption: mild 8-bit PyTorch PTQ leaves MaleficNet
**intact**; only stronger 4-bit quantization disrupts it, at an accuracy cost.
Resting novelty on "compression sanitizes robust carriers" is therefore weak.

What NeuPerm does **not** touch — and where this project now sits:

- the mandatory **full-integer TFLite / edge-TPU** pipeline (not PyTorch QDQ fake
  quantization),
- **TinyML / microcontroller scale**, where there is far less parameter headroom
  than an ImageNet ResNet,
- a carrier that lives in the **quantized representation itself**, and
- byte-exact **SHA-256** survival as the success metric.

The reframed arc (reuses the existing QIM / SRNet / zoo harness):

1. **Attack** — a quantization-native INT8-codebook carrier (centerpiece).
2. **Deployment measurement** — extend NeuPerm's survival question to the real
   full-integer TFLite pipeline at TinyML scale: fp32 carriers die where NeuPerm's
   8-bit PTQ left MaleficNet alive; the quantized-domain carrier survives.
3. **Defense closer** — does NeuPerm's permutation sanitizer still work on a tiny
   full-integer model, and does a gateway detector on the deployed quantized model
   still catch the carrier?
4. **Secondary** — detectability-constrained √n covert capacity at TinyML scale.

---

## 2. Threat model (delta from the proposal)

Unchanged: the attacker publishes a functional model under a **public, keyless**
embedding convention (no shared secret), **cannot** choose or alter the victim's
pipeline, and the victim compresses for the edge **after** publication. Success =
byte-exact SHA-256 recovery of a benign file on the deployed model.

Sharpened: the victim's compression is specifically **full-integer INT8
quantization** (TFLite's symmetric per-output-channel weight convention), the step
that is mandatory for microcontroller / edge-TPU targets. This is the transform
whose effect on each carrier we measure, and the one the quantization-native
carrier is engineered to pass through.

---

## 3. The full-integer quantization step (`edgeml_stego/tflite_quant.py`)

Full-integer TFLite rewrites every float32 weight tensor as signed int8 with a
per-(output-)channel scale:

- symmetric, signed int8 weights, zero-point 0, code range `[-127, 127]`;
- per-axis scale for conv/matmul kernels (axis 0 of the PyTorch weight), per-tensor
  for 1-D tensors;
- `scale_c = max(|W[c]|) / 127`, `q = clip(round(W / scale), -127, 127)`, device
  value `W_hat = q * scale`.

The NumPy `QuantScheme` reproduces this exactly and is the measurement instrument
(deterministic, CPU, no TF). `tflite_reference_int8_weights()` runs a **real**
`tf.lite` full-integer conversion and reads back the deployed int8 tensors;
on a dense layer the simulator's int8 codes and per-channel scales match TFLite
**bit-for-bit** (see `tests/test_edgeml_quant.py::test_simulator_matches_real_tflite`
and the notebook's Stage 4).

Key consequence: `W_hat` is `W` rounded to the nearest multiple of `scale`
(≈ 1/127 of a channel's range). Anything below `scale` — a float32 mantissa LSB, a
sub-`scale` QIM lattice — is annihilated; anything that is a function of the int8
*code itself* survives.

*Scope note.* We measure in the learnable-parameter domain
(`utils.weights.extract_parameters`), consistent with the rest of the harness.
Activation and BatchNorm folding are deployment details outside this
parameter-domain measurement.

---

## 4. Carriers (`edgeml_stego/carriers.py`)

### 4.1 fp32 baselines (destroyed by quantization)

- **fp32 LSB** — EvilModel / Model X-Ray `x_lsb_attack`; payload in mantissa LSBs.
- **fp32 QIM** — this project's blind dither-modulation channel in raw weight units.

Both reuse `utils/detector_carriers.py`. Both round-trip cleanly on the published
fp32 model and are destroyed by full-integer quantization in the stealthy regime.

### 4.2 Quantization-native INT8-codebook carrier (centerpiece)

The attacker publishes an fp32 model whose weights sit at int8 **bin centres**
`q · scale`, with the code `q` carrying a payload bit in its least-significant bit.
Because the victim applies the standard symmetric per-channel PTQ (which the
attacker can compute), the deployed int8 codes are exactly the attacker's codes, so
recovery is **byte-exact by construction**. Two invariants:

1. **Scale is pinned.** Symmetric max-scaling sends each channel's largest-magnitude
   weight to `±127`. The carrier never embeds in positions with `|code| ==
   channel_max`, so `max|W'|` — hence the re-derived scale — is unchanged.
2. **Embedding never touches the extremes.** A payload bit flips a code by at most
   ±1 and is constrained to `|code| < channel_max`, so the embedding-position set
   (`|code| < channel_max`) is identical before and after deployment. The receiver,
   holding only the deployed int8 codes and the public seed, reconstructs that set
   and reads the LSBs back in a seeded order.

Keyless by default (public ordering seed, matching the project's public-convention
threat model); a secret seed gives a keyed channel (a wrong seed recovers noise —
`tests/test_edgeml_carriers.py::test_keyed_channel_needs_the_seed`).

**Capacity** ≈ one bit per non-extreme parameter (`quant_native_capacity_bits`): a
few KB for a TinyML model, hundreds of KB for a MobileNet — enough for the small
payloads the MCU-memory setting implies.

---

## 5. Measurement spine (`edgeml_stego/pipeline.py`)

`compare_carriers` runs all three on one host/payload; `fp32_qim_threshold_sweep`
sweeps the fp32-QIM step. Representative result on a 7.7 K-parameter TinyKWS,
120-byte payload (reproduced by the notebook):

| carrier       | mean \|ΔW\| | clean SHA | deployed SHA | deployed BER |
|---------------|-------------|-----------|--------------|--------------|
| quant_native  | 4.2e-04     | ✓         | **✓**        | 0.000        |
| fp32_qim      | ~1e-03      | ✓         | ✗            | (dies)       |
| fp32_lsb      | 2.9e-09     | ✓         | ✗            | ~0.50        |

The threshold sweep shows fp32 QIM only survives once its step exceeds the int8
scale, at which point it spends **≥ 2.5×** the distortion the quantization-native
carrier needs for exact recovery. The fp32 survival threshold is the quantization
scale — the falsifiable spine.

This is the concrete delta from NeuPerm: where NeuPerm's 8-bit PyTorch PTQ left a
robust fp32 carrier (MaleficNet) alive, full-integer TFLite quantization destroys
stealthy fp32 carriers, while the quantized-domain carrier survives.

---

## 6. Defense closer

### 6.1 Permutation sanitizer (`edgeml_stego/neuperm.py`)

Reproduces the NeuPerm (arXiv:2510.20367 / 2509.20399) permutation-symmetry
mechanism on a tiny, known-connectivity full-integer model (`TinyKWS`): matched
output-channel permutations preserve the function **exactly** (a pure reindexing of
int8 codes), while the position-dependent carrier's recovery collapses to chance
(BER ≈ 0.5, SHA ✗). Finding: permutation sanitization **transfers** to the tiny
full-integer setting and defeats the quantization-native carrier — so *passive*
compression-as-sanitizer does not catch it (the whole point of the attack), but an
*active* permutation pass does. Arms-race / future work: a permutation-invariant
embedding would evade this.

### 6.2 Gateway detector (`edgeml_stego/gateway_detector.py`)

An edge-budget steganalysis statistic (IEEE754 byte-plane entropy) separates clean
from fp32-stego perfectly on fp32 (AUC ≈ 1.0) but **collapses toward chance** on the
quantized deployments (AUC ≈ 0.5), because full-integer quantization wipes the
mantissa planes for both classes — reproducing the Dec-2025
backdoor-defense-under-quantization finding (arXiv:2512.06243). Recommendation:
do not trust an fp32-trained gateway on a quantized deployment; move detection into
the codebook domain. Exploratory probe: the quantization-native carrier's int8 code
LSBs are already near-uniform (entropy ≈ 0.999 bits for clean and stego alike), so
it is also stealthy in the codebook domain — a result, not a goal. The strong
SRNet/FSL detector (`scripts/train_detector.py`) is the GPU-path counterpart.

---

## 7. Secondary: covert capacity (`edgeml_stego/capacity.py`)

Two capacities, kept separate:

- **Robust capacity** — byte-exact embedding positions; scales ~linearly with
  parameters (fitted exponent ≈ 1.0, R² ≈ 1.0 across a decade of TinyML sizes).
- **Detectability-constrained √n capacity** (Ker 2008; old RQ3) — the largest
  payload both recoverable and undetectable below a strong detector's ROC
  threshold. This needs the SRNet/FSL detector, so it is the GPU-path extension;
  `fit_power_law` fits whatever series is measured and reports the exponent
  descriptively (we do not assert 0.5 — the reframing permits a descriptive result
  if the TinyML-scale fit is noisy).

---

## 8. Reproducing

- CPU smoke (fast, no GPU, no TF needed): `kaggle_edgeml_stego_experiment.ipynb`
  with `SMOKE = True`; runs all stages end-to-end. Tests:
  `pytest tests/test_edgeml_quant.py tests/test_edgeml_carriers.py tests/test_edgeml_defense.py`.
- Full GPU run (Kaggle T4): set `SMOKE = False` — larger TinyML zoo, the real
  `tf.lite` validation (Stage 4), and more detector models. TensorFlow is required
  only for the real-TFLite validation and is optional elsewhere.

---

## 9. References and prior-art corrections (from the check)

- **Model X-Ray** — Gilkarov & Dubin, arXiv:2409.19310. Journal version is **IEEE
  Transactions on Information Forensics and Security** (not Computers & Security).
- **"Do You Trust Your Model?" / MaleficNet 2.0** — IEEE TDSC 2025, 22(6),
  6504–6521, DOI 10.1109/TDSC.2025.3586703.
- **NeuPerm** — arXiv:2510.20367 (extended) and arXiv:2509.20399 (short, "Defending
  against Stegomalware in DNNs with Permutation Symmetry"); both real and distinct.
- Post-dating the draft: **GrayShield** (arXiv:2610.04319), **PermaNet**
  (arXiv:2609.16193, explicitly *not* robust to pruning/quantization),
  backdoor-defense-under-quantization benchmark (arXiv:2512.06243).
- **TinyML Security survey** (arXiv:2411.07114) — flagged *unverified*; confirm
  before final citing.
- EvilModel, StegoNet, MaleficNet, and Ker's square-root law — as in the proposal.
