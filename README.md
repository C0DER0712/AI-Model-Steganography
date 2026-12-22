# Neural Network Weight Data-Hiding Research

This repository studies whether benign data can be embedded in a neural
network's learned parameters and recovered later, while the model continues
to perform its original task. The project compares learned additive edits
with a blind quantization-index-modulation (QIM) channel, measures the effect
on host-model accuracy, and develops evaluation tools for detecting altered
model weights.

The experiments use random bytes or benign files as payloads. They do not
create, execute, or test malware. A random payload is a controlled way to
measure a communication channel; it is not evidence that a real malicious
model or executable payload has been detected or recovered.

## Research question

The central question is:

> How much benign data can be carried by a trained model's parameters, and
> what trade-offs arise between recovery, model utility, perturbation,
> detectability, and receiver side information?

The project also asks whether a receiver can recover data from the modified
model alone (blind decoding), or whether it needs the original clean model as
a reference. Weight-to-image representations provide a convenient way to
apply spatial neural networks to a flattened parameter vector; they are an
indexing and modeling choice, not an intrinsic image of the model.

## Current state

There are two distinct embedding approaches in the repository:

1. **Learned additive encoder and decoder.** A CNN writes a bounded residual
   into a normalized parameter image. In reference mode, the decoder receives
   modified-minus-clean weights. In blind mode, a learned reveal network sees
   only modified weights and local detail. The blind learned-decoder pilot
   reached about 56% bit accuracy at a 256 KB payload after 300 epochs, close
   to chance for random bits. That result shows this additive blind setup did
   not recover payloads reliably at that setting.
2. **Blind QIM channel (current blind configuration).** The sender moves each
   parameter toward one of two dithered quantization lattices selected by the
   payload bit. The receiver tests lattice phase directly, so it does not
   need the clean model. An optional learned capacity gate changes the
   embedding strength across weights to balance payload recovery and host
   classification loss. The configured public step and seed make the default
   channel keyless: anyone who knows the convention can decode it. A secret
   seed would make it keyed, but key distribution and security require
   separate evaluation.

The QIM prototype has reported exact CPU round-trip checks: 64 KB and 256 KB
random bit payloads recovered after FP32 save/reload, and a file-level test
reported a matching SHA-256 at 64 KB. These establish that the implemented
encoding/decoding path can round-trip under the tested conditions. They do
**not** establish preserved CIFAR-10 accuracy, robustness to quantization or
fine-tuning, or resistance to a detector. Host-task accuracy after QIM
embedding still needs measurement on the intended trained checkpoint and
held-out dataset.

Earlier reference-decoder experiments reported about 85.07% raw bit accuracy
for a 1 MiB payload, with a small task-accuracy drop on one MobileNetV2
checkpoint. That is a useful pilot, but raw BER was still too high for exact
file recovery. A separate interleaved RS(255,223) experiment reported exact
file recovery in 32 of 32 trials for a 225,280-byte user file within a
256 KiB coded carrier. These are results from different protocol/experiment
versions; do not combine them with the current QIM results as if they were
one matched benchmark.

## Pipeline overview

```text
trained host parameters
        │
        ├── flatten learnable FP32 parameters in a fixed order
        ├── encode random bits or a benign file
        │      ├── learned mode: add a bounded learned residual
        │      └── QIM mode: move weights onto bit-selected dithered lattices
        ├── save/reload the modified checkpoint
        ├── decode from modified weights, or use a clean reference in the
        │   explicitly reference-based learned mode
        └── measure BER, exact file hash, host accuracy, perturbation, and
            detector performance
```

The learned pipeline supports host-task classification loss, payload loss,
distortion and detector terms, adaptive capacity gating, and a configurable
parameter budget. The provided project constraint keeps the learned encoder
and decoder together below 1,000,000 trainable parameters. QIM uses a
different, direct lattice channel and has its own small learned gate.

## Quick start

Use Python 3.11 or a compatible version supported by the dependencies.

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e .
```

### Run a blind file round trip

This CPU-capable demonstration embeds a benign file and checks whether the
recovered file has the same SHA-256 hash. For a task-trained carrier, supply
its checkpoint and matching host architecture/class count.

```bash
python scripts/blind_file_roundtrip.py \
  --file README.md \
  --payload-size 64KB \
  --host-model mobilenet_v2 \
  --num-classes 10 \
  --host-checkpoint /path/to/mobilenet_v2_cifar10.pt \
  --output-dir outputs/qim_roundtrip
```

The script prints BER, maximum weight change, and original/recovered SHA-256.
It uses a public seed by default, so this demonstrates extraction rather than
secrecy. The input file, including the length header, must fit in the selected
carrier capacity.

### Edge Model-Stego: surviving full-integer quantization (`EdgeML-stego` branch)

The `edgeml_stego/` package implements the reframed edge-steganography study
(see [docs/edgeml_stego_reframing.md](docs/edgeml_stego_reframing.md)): a
**quantization-native INT8-codebook carrier** that survives the full-integer
TFLite deployment step *by construction* (byte-exact SHA-256), where the fp32
carriers (LSB, QIM) are destroyed. It includes a TFLite-faithful quantization
simulator (validated bit-for-bit against a real `tf.lite` conversion), a
permutation-symmetry (NeuPerm) defense closer on a tiny full-integer model, an
edge-budget gateway detector, and a covert-capacity sweep.

```bash
python scripts/edgeml_roundtrip.py --file README.md --host tinykws
```

This embeds a real file into the host's INT8 codebook, runs a standard
full-integer quantization, recovers the payload blind from the deployed int8
codes, and verifies the SHA-256 matches *after* quantization. The full study
(CPU smoke + Kaggle GPU) is in
[kaggle_edgeml_stego_experiment.ipynb](kaggle_edgeml_stego_experiment.ipynb).

### Train and evaluate the experiment

The Kaggle notebook [kaggle_blind_decoder_experiment.ipynb](kaggle_blind_decoder_experiment.ipynb)
clones the `blind-decoder` branch and trains/evaluates the blind QIM
configuration using a trained CIFAR-10 MobileNetV2 checkpoint and CIFAR-10
data. Set `PAYLOAD_SIZE` and output paths consistently. Train a new checkpoint
for each payload size; a smaller payload prefix from a larger checkpoint is
not a trained capacity measurement.

The corresponding command-line entry points are:

```bash
python scripts/train.py \
  --config configs/experiment_blind.toml \
  --host-model mobilenet_v2 --num-classes 10 \
  --host-checkpoint /path/to/mobilenet_v2_cifar10.pt \
  --dataset cifar10 --data-root /path/to/cifar10 \
  --payload-size 64KB --output-dir outputs/blind_64kb

python scripts/evaluate.py \
  --checkpoint outputs/blind_64kb/checkpoints/best.pt \
  --host-model mobilenet_v2 --num-classes 10 \
  --host-checkpoint /path/to/mobilenet_v2_cifar10.pt \
  --dataset cifar10 --data-root /path/to/cifar10 \
  --payload-size 64KB --num-samples 32 \
  --output-dir outputs/blind_64kb_evaluation
```

For blind extraction from a saved modified host checkpoint, use
`scripts/decode_blind.py` with the matching experiment checkpoint and
payload-size setting. The receiver needs the model architecture, parameter
ordering, and the QIM step/seed convention; it does not need the clean host
weights. In a keyed deployment the seed must be supplied securely and must
not be treated as public metadata.

## Evaluation principles

Report the complete protocol, not just nominal payload size:

- payload byte count and raw bit-error rate;
- exact recovered-file hash after checkpoint save/reload;
- clean and modified host accuracy on held-out task data;
- maximum/mean parameter change and QIM step;
- whether decoding is blind, reference-based, keyless, or keyed;
- detector training distribution and source-model-held-out results;
- independent hosts, seeds, confidence intervals, and baselines.

`effective_bits = payload_bits × (1 − BER)` is only an approximate count of
correct raw bits. It is not an error-corrected payload guarantee or a formal
channel capacity. Error-correcting codes must be tested end to end against
the measured error pattern and verified with a file hash.

## Detection and paper readiness

The repository contains Model X-Ray-related materials, GF/weight-image
utilities, SRNet/FSL detector code, and detector-data tooling. The
EvilModel-style X-LSB carrier and the blind QIM carrier can now be compared
head-to-head against a trained SRNet across a perturbation budget and a
**payload-entropy** sweep: see
[kaggle_srnet_evasion_experiment.ipynb](kaggle_srnet_evasion_experiment.ipynb)
and the design/analysis in
[docs/srnet_evasion_and_architecture_analysis.md](docs/srnet_evasion_and_architecture_analysis.md)
(`utils/entropy.py`, `utils/detector_carriers.py`, `evaluation/evasion.py`,
`scripts/build_model_zoo.py`, `scripts/run_evasion_experiment.py`). These are
research components, not yet evidence that the current QIM or learned carrier
is detectable or undetectable. In particular, a detector trained on random
LSB edits is not automatically a valid detector for QIM or learned residuals.
Train and test on explicitly documented carrier families, split by source
model identity, and report ROC-AUC, balanced accuracy, and true-positive rate
at a predeclared low false-positive rate.

The work is a prototype rather than a publication-ready security result.
Priorities for stronger evidence are:

1. Measure CIFAR-10 utility after QIM embedding for multiple independent
   trained host checkpoints and payloads.
2. Sweep supported payload sizes and QIM step values; report exact hash
   recovery, utility change, and perturbation together.
3. Test FP32 serialization and any claimed transformations such as dtype
   conversion, pruning, quantization, or fine-tuning.
4. Build a source-model-held-out detector dataset matched to the actual
   carrier methods and compare against simple statistical baselines and
   published implementations.
5. Repeat across seeds and architectures, publish raw metrics/configs, and
   define the threat model and key assumptions precisely.

The strongest current framing is a **benign model-parameter data-hiding
prototype with a comparison between additive learned embedding and blind
QIM**, including measured limits and utility/detectability trade-offs. Do not
claim malware detection, malware recovery, stealth, or robustness unless those
specific properties are independently measured.

## Repository map

```text
models/       Host, encoder, decoder, QIM, and detector model components
training/     Losses, data, training loop, and experiment orchestration
evaluation/   Accuracy, capacity, detector, and result metrics
utils/        Payloads, weight ordering, representations, configs, and seeds
scripts/      Train, evaluate, blind decode, detector, and file-round-trip CLIs
configs/      Blind and reference experiment settings
tests/        Unit and integration checks
papers/       Research references, including Model X-Ray and EvilModel
docs/         Project scope, research readiness, and blind-decoder analysis
```

The Model X-Ray and EvilModel papers in `papers/` provide context and
baselines. Reproducing a detector or carrier from prior work is not, by
itself, a novel contribution; claims should be tied to controlled
comparisons and held-out evidence.
