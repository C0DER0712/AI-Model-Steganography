# SRNet evasion, payload entropy, and carrier-architecture analysis

_Date: 2026-12-17. Scope: defensive red-team research with benign payloads only._

This document covers four things the project needed and did not yet have:

1. A **precise threat model** that keeps the extractor-and-runner separate from
   the weights (so no claim implies a model "runs itself").
2. The design and reading of the **SRNet evasion experiment** — the core,
   previously-unproven comparison between the EvilModel-style X-LSB carrier and
   this project's blind QIM carrier, including a **payload-entropy sweep**.
3. An **architecture stress-test** of the learned encoder–decoder against the
   SOTA alternatives, with a concrete recommendation.
4. What must run on a GPU, and how to position the work against prior art.

It describes code added on the `blind-decoder` branch: `utils/entropy.py`,
`utils/detector_carriers.py`, `evaluation/evasion.py`,
`scripts/build_model_zoo.py`, `scripts/run_evasion_experiment.py`, and
`kaggle_srnet_evasion_experiment.ipynb`. All payloads are benign bytes; nothing
here creates, packages, or executes malware.

---

## 1. Threat model (precise)

The modelled attack, after [EvilModel 2.0](https://arxiv.org/abs/2109.04344)
and [StegoNet](https://doi.org/10.1145/3427228.3427268), has four distinct
stages, and the weights perform **none** of them on their own:

1. **Embed.** A sender writes a benign payload into a trained model's float32
   parameters, keeping the model's task accuracy.
2. **Distribute.** The modified model is uploaded to a model hub (e.g. Hugging
   Face) and downloaded by a victim as an ordinary checkpoint.
3. **Extract.** A **separate** extractor component — not the model, not its
   `forward()` — reads the modified weights and reconstructs the payload as a
   file. In this project the extractor needs only the modified weights plus two
   public numbers (QIM step and dither seed); it never loads or runs the model.
4. **Run.** A **separate** runner executes the recovered file.

The research question is confined to stages 1–3: *can an AI/blind embedding
evade the [Model X-Ray](https://arxiv.org/abs/2409.19310) SRNet detector while
still recovering the payload byte-exactly?* Loading the model does not execute
a payload; detection operates on the stored parameters. This separation is why
"detecting a carrier" and "stopping execution" are different defenses, and why
the write-up must never say a downloaded model "runs" the payload.

### A note on "AI-learned" vs deterministic embedding

A fair framing of Mohamed's own caveat: **truly blind decoding without a
deterministic lattice or a shared key is hard**, and this is a structural fact,
not a tuning failure (§3). The current blind channel is deterministic-lattice
QIM, so "AI/blind embedding" here means *blind, host-interference-free
extraction with an optional learned capacity gate*, not a learned network that
recovers bytes from raw modified weights. §3 explains why that distinction is
forced by the signal-to-interference ratio in weight space.

---

## 2. The SRNet evasion experiment

### 2.1 Two carriers on one comparable axis

Both carriers modify the **same** set of float32 parameters of a clean
checkpoint (excluding BatchNorm running buffers), so their Grayscale-Fourpart
(GF) detector images are directly comparable:

| Carrier | What it does | Recovery | Detectability prior |
|---|---|---|---|
| **X-LSB** (`embed_xlsb_carrier`) | Replace the `X` least-significant mantissa bits of every weight with payload bits — the published [EvilModel / Model X-Ray `x_lsb_attack`](https://arxiv.org/abs/2409.19310) carrier | Trivial (read the bits) | SRNet is designed to catch this |
| **QIM** (`embed_qim_carrier`) | Snap every weight onto one of two dithered lattices chosen by its bit, in raw weight units with a public step + seed | Blind, byte-exact (`decode_qim_carrier`); ~50% with the wrong seed | Unknown — this is what we measure |

The two methods have different, incomparable strength knobs (mantissa-bit count
vs lattice step). The experiment therefore sweeps each knob and compares
detection along the **measured mean absolute weight change**
(`perturbation_stats`), so the evasion result is read at a *matched perturbation
budget*, not at a nominal setting. Byte-exact blind recovery of the QIM carrier
is verified before and after FP32 save/reload in
`tests/test_detector_carriers.py`.

### 2.2 Payload-entropy sweep

SRNet is a steganalysis residual network: it keys off the statistics of the
modified weights' low-order bytes. Those statistics depend on **payload
entropy**:

- A low-entropy payload (text, config, README) writes structured, non-uniform
  mantissa LSBs.
- A high-entropy payload (compressed/encrypted data, or the paper's random
  bytes) writes near-uniform LSBs.

`utils/entropy.py` generates benign payloads at a **target Shannon entropy**
across the full 0–8 bits/byte range (an i.i.d. mixture source with an
invertible entropy knob) and measures realised entropy. The sweep answers a
defender's question the paper's random-only evaluation cannot: *does the
detector's power hold across the payload entropies a real attacker would use?*
Expected structure: X-LSB detectability should vary with entropy (its LSB-byte
histogram is the payload's); QIM should be far less entropy-sensitive, because
the payload bit only selects a lattice coset and the residual's shape is set by
the step and dither, not by the payload's byte distribution. The experiment
confirms or refutes this per-method.

### 2.3 Metrics and the evasion delta

`evaluation/evasion.py` scores a trained detector against clean models and each
carrier, reporting, per (method, strength, entropy): **ROC-AUC**, **balanced
accuracy** at the detector's native threshold, and **TPR at fixed low FPR**
(1%, 5%) — the operating points a deployed scanner cares about. The headline is
the **evasion delta**: X-LSB detection minus QIM detection, interpolated onto a
shared mean-perturbation grid. A large positive delta means the published
carrier is caught while the blind QIM carrier evades *at the same perturbation
budget* — the project's core claim, now measurable.

### 2.4 Honest limits of this test

- **Cross-family transfer is only half the story.** Training SRNet on X-LSB and
  testing on QIM measures whether a detector tuned for the known attack
  generalises. A serious defender would *retrain* on QIM. The notebook's
  training stage is carrier-agnostic (swap the training carrier to QIM to get
  the adaptive-adversary number); report both. Evasion against an X-LSB-trained
  detector is a weaker claim than evasion against a QIM-trained detector.
- **No adversarial shaping yet.** The embedding pipeline's detector-loss weight
  is `delta = 0` (see `configs/experiment_blind.toml`), so the QIM carrier is
  **not** optimised to fool SRNet. Any evasion observed is *structural* (the
  lattice residual simply looks different from LSB substitution), which is a
  cleaner result than adversarial evasion but also a weaker one to defend
  against — §3 proposes closing this with the `delta` term.
- **Source-held-out or it's nothing.** Clean and carrier variants of one
  checkpoint must never span the train/test split. `scripts/build_model_zoo.py`
  produces independent sources and `scripts/train_detector.py` splits by source
  identity; the held-out zoo for evaluation uses a disjoint seed range.

---

## 3. Architecture stress-test and SOTA comparison

**Is the learned encoder–decoder the right architecture for this task?** For
*blind, byte-exact* recovery from weights: **no**, and the reason is
information-theoretic, not a training artifact.

### 3.1 Why learned additive embedding fails blind in weight space

A HiDDeN-style ([Zhu et al., ECCV 2018](https://arxiv.org/abs/1807.09937))
encoder writes a bounded additive residual `delta` and a decoder reads it back.
In images this works because the encoder can exploit a known cover and
perceptual masking. In **blind** weight space the receiver sees `w + delta`,
and the host weights `w` are the interference. Measured on MobileNetV2
(`docs/blind_decoder_review.md`): normalised weights have std ≈ 0.023,
flattened neighbours are barely correlated, and a 64 KB payload gives each bit
≈ 4.3 weights. The per-bit SNR is `4.3 · delta² / 0.023²`; pushing bit accuracy
to the ~99.99% needed for byte-exact recovery requires `delta` larger than the
weights themselves, which destroys the classifier. The blind learned decoder
accordingly stalled at ~56% bit accuracy (chance for random bits). **No reveal
architecture fixes this** — the host weights, not the network, are the limit.

This is the stress-test conclusion: a learned encoder–decoder is well-suited to
*reference-based* recovery (decode `delta` against the known clean model) but
not to *blind* recovery, because blind recovery in weight space is a
dirty-paper/host-interference problem, and additive coding does not cancel the
host.

### 3.2 The SOTA landscape, mapped to this threat model

| Approach | Blind? | Byte-exact? | Evades SRNet? | Fit for this threat model |
|---|---|---|---|---|
| Direct X-LSB / value-mapping ([StegoNet](https://doi.org/10.1145/3427228.3427268), [EvilModel 2.0](https://arxiv.org/abs/2109.04344)) | Yes | Yes | **No** — Model X-Ray targets exactly this | Baseline attacker; the thing to beat |
| Learned additive, blind ([HiDDeN](https://arxiv.org/abs/1807.09937)-style) | Yes | No (~56% bits) | — | **Unsuitable** (§3.1) |
| Learned additive, reference-based (this repo's earlier mode) | No (needs clean model) | No (~85% bits) | — | Not blind; side-info cost |
| **QIM / dither modulation** ([Chen & Wornell, 2001](https://doi.org/10.1109/18.923725)) | **Yes** | **Yes** | measured here | **Best structural fit**: cancels host interference by construction |
| Keyed QIM / spread-spectrum | Yes (with key) | Yes | likely (noise-like) | Adds secrecy at the cost of a shared key |
| Purified/Unified StegoNet ([Li et al., CVPR 2024](https://arxiv.org/abs/2402.17210)) | — | — | — | Different threat model (hides the *stego-network* itself), noted for completeness |

QIM is the right channel because it **removes** host interference instead of
fighting it: the receiver tests which lattice a weight sits on, so the clean
weight never enters. That is precisely why it recovers byte-exactly and blindly
where the learned additive decoder cannot.

### 3.3 Recommended architecture: QIM lattice + a learned, detector-aware gate

The learned network's value is **not** blind recovery — it is *shaping the
perturbation*. The recommendation (which extends what is already half-built in
`models/qim.py::QIMCapacityGate`) is a hybrid:

- **Deterministic QIM lattice** carries the payload and guarantees blind,
  byte-exact recovery (keyless by convention, or keyed by a secret seed).
- **A learned per-weight capacity gate** `alpha ∈ [0,1]` decides *where* to
  embed, trained against three objectives already in the pipeline plus one that
  is currently off:
  - host classification loss (protect sensitive weights),
  - payload loss (keep enough weights per bit to decode),
  - capacity term (use more weights),
  - **detector-evasion loss `delta` (currently 0)** — add the frozen
    differentiable SRNet (`evaluation/differentiable_detector.py`) so the gate
    learns to place the lattice shift where it least perturbs SRNet's residual
    statistics.

This directly answers "pick the best": the best carrier for *blind byte-exact
recovery that evades SRNet* is a QIM channel with a detector-aware learned gate,
not a pure learned encoder–decoder and not pure X-LSB. It also turns §2.4's
"no adversarial shaping yet" into a concrete next experiment: switch on `delta`
and re-measure the evasion delta against a QIM-trained SRNet.

### 3.4 Structural limits to state plainly

- **Capacity** is ~1 bit per weight (~273 KB on MobileNetV2-CIFAR); more needs
  multi-level QIM.
- **Robustness** to quantization, pruning, and fine-tuning scales with the step
  and is untested — a defender's most promising lever, since these transforms
  move weights off the lattice. This should be measured (it is listed as an
  open item below).
- **Keyless QIM is, in principle, detectable**: the dither lattice is a public,
  regular structure. Whether SRNet actually sees it is exactly the §2
  experiment; a null evasion delta would itself be a useful defensive result.

---

## 4. What needs a GPU, and open items

**CPU-capable (runs on Mohamed's machine or any Kaggle CPU):** payload/entropy
generation, carrier embedding, blind recovery proofs, GF conversion, detector
*inference*, the whole evasion sweep given a trained detector, and all unit
tests.

**Needs a GPU (Kaggle):** building a diverse clean model zoo
(`scripts/build_model_zoo.py`) and training the SRNet FSL detector
(`scripts/train_detector.py`). The notebook `kaggle_srnet_evasion_experiment.ipynb`
runs all three stages end to end, with a `SMOKE=True` CPU path for validation.

**Open items that strengthen this into a publishable result:**

1. Run the evasion sweep with SRNet trained on **X-LSB** and, separately, on
   **QIM**, and report both deltas (transfer vs adaptive adversary).
2. Switch on the `delta` detector-evasion loss (§3.3) and measure whether the
   learned gate widens the evasion delta against a QIM-trained SRNet.
3. The still-open **host-accuracy vs payload-size curve** after QIM embedding,
   on Mohamed's trained CIFAR-10 checkpoint (utility side of the trade-off).
4. **Robustness** of QIM recovery under quantization, pruning, and fine-tuning.
5. A **novelty positioning** table vs [StegoNet](https://doi.org/10.1145/3427228.3427268),
   [EvilModel 2.0](https://arxiv.org/abs/2109.04344),
   [Model X-Ray](https://arxiv.org/abs/2409.19310),
   [QIM watermarking](https://doi.org/10.1109/18.923725),
   [HiDDeN](https://arxiv.org/abs/1807.09937), and
   [parameter-space steganography capacity](https://arxiv.org/abs/2308.15502):
   the contribution is not "a new carrier" but a **measured blind-recovery /
   detectability / utility trade-off** between a learned additive carrier and a
   QIM carrier under a precise threat model.

Repeat every reported number across seeds and independent source models, with
confidence intervals and TPR at a predeclared low FPR, per
`RESEARCH_READINESS.md`.
