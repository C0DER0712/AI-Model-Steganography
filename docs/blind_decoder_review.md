# Blind decoder review (2026-12-16)

## Why the learned blind decoder stalled at ~56%

1. **The host weights drown the signal.** In blind mode the receiver sees
   `w + delta`, not `delta`. Measured on MobileNetV2: normalised weights have
   std ~0.023, flattened neighbours are barely correlated (0.26 along a row,
   ~0 down a column), and a 64 KB payload gives each bit ~4.3 weights. With an
   additive edit the best possible per-bit SNR is `4.3 * delta^2 / 0.023^2`.
   99.9% bit accuracy would need `delta` larger than the weights themselves,
   which wrecks the classifier. 56% (BER 0.44) corresponds to
   `delta ~ 0.002`, which is what the accuracy loss allows. This is a limit of
   additive embedding, not of the network: no reveal architecture fixes it.
   (Receiver re-normalisation is not the culprit: recomputing mean/max-abs
   from the modified model changes the scale by at most a few percent.)
2. **The local-attention head cannot tell its own cell from its neighbours.**
   The 9 tokens of each 3x3 neighbourhood have no position encoding and the
   queries are shared, so attention is permutation-invariant: each bit's
   logit is a symmetric mix of its own evidence and 8 unrelated bits.
3. **The decoder's "gate" is a guess.** It is recomputed from the modified
   weights, trained only by the payload loss, and only biases attention
   between neighbours that all look alike.
4. **bits_per_pixel=4 does not add capacity.** Weights per bit stay ~4.3 at
   64 KB either way; bpp=4 only forces 4 bits to share one cell.
5. **Old adaptive gate barely learns.** It multiplies a zero-initialised
   residual (no gradient at step 0) and reads raw weights with std ~0.02, so
   its conv output is almost constant.

## What changed

`blind_scheme = "qim"` (models/qim.py, default in configs/experiment_blind.toml):

* **Dither-modulation QIM.** The sender snaps each weight onto one of two
  interleaved lattices chosen by its bit (plus a per-weight dither from
  `qim.seed`). The receiver checks which lattice each weight is on, so the
  clean weights are never needed and host interference disappears.
* **Learned adaptive capacity gate** sets the strength `alpha` per weight:
  `w' = w + alpha * (Q_bit(w) - w)`. It gets real gradients from step 0 from
  the classification loss (down), payload loss (up) and capacity term (up).
  Inputs are standardised and include the weight's layer scale and relative
  magnitude, so it can learn which layers and weights are sensitive.
* **Receiver**: averages `-cos(phase)` over each bit's weights. Skipped weights
  read as ~0 (erasures), not wrong votes.
* Max change per weight is `step/2` (0.0005 normalised, ~1% relative weight
  change overall). `bits_per_pixel = 1`.
* evaluate.py now decodes blind runs exactly like `decode_blind.py` (from the
  reloaded FP32 weights only) and reports gate statistics.

## Threat model and the key

The lattice is anchored in **raw weight units** with an absolute step, so the
receiver decodes from the modified float32 weights alone. It needs **no clean
model and no per-model normalisation** — only two public numbers: the raw
`step` and the dither `seed`.

* **Keyless (default, Mohamed's model).** `step` and `seed` are a *public
  convention*: the sender only perturbs the model, and anyone following the
  convention extracts the payload. There is no shared secret. Recovery is
  still exact; the payload is simply not private and the grid is in principle
  detectable.
* **Keyed.** Make `seed` secret and shared sender↔extractor only; recovery is
  identical with the right seed, ~50% with a wrong one, and the pattern looks
  like noise.

An earlier version shipped the clean model's mean/scale to the receiver; that
was not truly keyless. The lattice now also re-anchors to whatever host is
actually loaded (`EmbeddingPipeline.load_state_dict`), which fixes a blind
evaluate run that otherwise read noise when the host was loaded after the
pipeline was built.

## File-level payloads and hash verification

A real file is framed as `[8-byte length header][file bytes][zero padding]`
up to the carrier capacity (`utils/payload.file_to_payload` /
`payload_to_file`); the header lets the receiver drop the padding and
reconstruct the exact bytes. `scripts/blind_file_roundtrip.py` runs the whole
keyless path on a real file and compares SHA-256 of the input and the
recovered file.

Checked on CPU, real MobileNetV2 weights:
* Keyless file round-trip (`blind_file_roundtrip.py`, 64 KB carrier): **SHA-256
  exact match, BER 0**, with the receiver given only the public step + seed —
  both gate-off and gate-on.
* Blind decode at 64 KB and 256 KB after FP32 save/reload: 100.000% bit
  accuracy; wrong seed ~50%.
* `scripts/decode_blind.py` recovers the 64 KB payload byte-exact.
* 203 unit tests pass.

Host-accuracy drop on CIFAR-10 must still be measured on Kaggle with the
trained checkpoint.

Limits: capacity is ~1 bit per weight (~273 KB on MobileNetV2-CIFAR); more
needs multi-level QIM. Robustness to re-quantisation/fine-tuning is untested
and scales with `step`. Use the RS notebooks if any cells are gated off.

`blind_scheme = "learned"` reproduces the old baseline.
