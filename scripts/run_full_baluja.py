#!/usr/bin/env python3
"""Train + evaluate the full Baluja-style weight-stego port, honestly.

Pipeline:

1. **Train** the prep/hide/reveal triple (:class:`models.baluja.BalujaStego`) on
   cover patches tiled from a clean model zoo and random binary secret patches.
   Joint loss = cover fidelity (keep the weights close, bounded residual) +
   secret recovery (BCE on the revealed bits).
2. **Embed + blind-recover** a benign payload in a held-out host checkpoint and
   **measure the lossy recovery**: bit-error rate, per-byte error rate, whether
   SHA-256 matches (it will not), and the Reed-Solomon overhead that would be
   needed to reach byte-exact (design estimate + an optional real ``reedsolo``
   round-trip).
3. **Score SRNet evasion** head-to-head: clean vs X-LSB vs QIM vs the Baluja
   container, so the learned embedding is compared to the fixed carriers on the
   very metric it is meant to win (detector evasion).
4. Optionally **measure host-accuracy drop** on CIFAR-10.

All payloads are benign bytes. Nothing here creates or runs malware.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluation.evasion import detection_metrics
from evaluation.fsl_detector import FSLConfig, FSLDetector
from models.baluja import (
    BalujaConfig,
    BalujaStego,
    cover_patches_to_weights,
    payload_to_secret_patches,
    rs_overhead_for_error_rate,
    secret_patches_to_payload,
    weights_to_cover_patches,
)
from utils.detector_carriers import (
    _attackable_names,
    embed_qim_carrier,
    embed_xlsb_carrier,
    qim_step_for_relative,
)
from utils.detector_data import list_checkpoints, load_state_dict, state_dict_to_gf
from utils.entropy import make_entropy_payload
from utils.payload import SUPPORTED_PAYLOAD_SIZES, bit_error_rate, sha256_hex


# --------------------------------------------------------------------------- #
# Weight <-> normalised vector (the cover-image space)
# --------------------------------------------------------------------------- #


def attackable_flat(state_dict) -> tuple[np.ndarray, list[str], list[int]]:
    names = _attackable_names(state_dict)
    parts = [state_dict[n].detach().cpu().float().contiguous().numpy().reshape(-1)
             for n in names]
    lengths = [p.size for p in parts]
    return np.concatenate(parts).astype(np.float32), names, lengths


def normalise(flat: np.ndarray) -> tuple[np.ndarray, float, float]:
    mean = float(flat.mean())
    scale = float(np.max(np.abs(flat - mean)))
    scale = max(scale, 1e-12)
    return ((flat - mean) / scale).astype(np.float32), mean, scale


def write_back(state_dict, names, lengths, flat_new: np.ndarray):
    result = dict(state_dict)
    off = 0
    for name, length in zip(names, lengths):
        original = state_dict[name]
        chunk = flat_new[off:off + length].reshape(tuple(original.shape))
        result[name] = torch.from_numpy(chunk.copy()).to(dtype=original.dtype)
        off += length
    return result


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #


def train_baluja(
    cover_pool: torch.Tensor, cfg: BalujaConfig, *, epochs: int, batch: int,
    beta: float, lr: float, device: str, seed: int,
) -> tuple[BalujaStego, dict]:
    torch.manual_seed(seed)
    model = BalujaStego(cfg).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    bce = nn.BCEWithLogitsLoss()
    g = torch.Generator().manual_seed(seed)
    n = cover_pool.shape[0]
    history = []
    model.train()
    for ep in range(epochs):
        perm = torch.randperm(n, generator=g)
        tot_c = tot_s = tot_acc = 0.0
        nb = 0
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            cover = cover_pool[idx].to(device)
            secret = torch.randint(
                0, 2, (cover.shape[0], 1, cfg.patch, cfg.patch),
                generator=g, dtype=torch.float32,
            ).to(device)
            container, logits = model(cover, secret)
            cover_loss = ((container - cover) ** 2).mean()
            secret_loss = bce(logits, secret)
            loss = cover_loss + beta * secret_loss
            opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad():
                acc = ((logits > 0).float() == secret).float().mean().item()
            tot_c += cover_loss.item(); tot_s += secret_loss.item(); tot_acc += acc; nb += 1
        history.append({"epoch": ep + 1, "cover_mse": tot_c / nb,
                        "secret_bce": tot_s / nb, "bit_acc": tot_acc / nb})
        print(f"  epoch {ep+1}/{epochs}  cover_mse={tot_c/nb:.5f}  "
              f"secret_bce={tot_s/nb:.4f}  train_bit_acc={tot_acc/nb:.4f}")
    return model, {"history": history}


def build_cover_pool(states, patch: int, max_patches: int) -> torch.Tensor:
    pool = []
    for sd in states:
        flat, _, _ = attackable_flat(sd)
        v, _, _ = normalise(flat)
        patches, _ = weights_to_cover_patches(v, patch=patch)
        pool.append(patches)
    allp = torch.cat(pool, dim=0)
    if allp.shape[0] > max_patches:
        sel = torch.randperm(allp.shape[0])[:max_patches]
        allp = allp[sel]
    return allp


# --------------------------------------------------------------------------- #
# Embed / recover on one host model
# --------------------------------------------------------------------------- #


def embed_and_recover(model: BalujaStego, host, payload: bytes, cfg: BalujaConfig,
                      device: str):
    flat, names, lengths = attackable_flat(host)
    v, mean, scale = normalise(flat)
    cover, num_real = weights_to_cover_patches(v, patch=cfg.patch)
    num_patches = cover.shape[0]
    secret = payload_to_secret_patches(payload, patch=cfg.patch, num_patches=num_patches)

    model.eval()
    with torch.no_grad():
        containers, logits_list = [], []
        bs = 256
        for i in range(0, num_patches, bs):
            c = cover[i:i + bs].to(device)
            s = secret[i:i + bs].to(device)
            cont = model.embed(c, s)
            containers.append(cont.cpu())
            logits_list.append(model.recover_logits(cont).cpu())
        container = torch.cat(containers, dim=0)
        logits = torch.cat(logits_list, dim=0)

    # Write the container back into weights (denormalise).
    v_new = cover_patches_to_weights(container, num_real=num_real)
    flat_new = (v_new * scale + mean).astype(np.float32)
    modified = write_back(host, names, lengths, flat_new)

    # Blind recovery from the container's revealed logits.
    recovered = secret_patches_to_payload(logits, num_payload_bytes=len(payload))

    # Per-pixel bit accuracy (before majority vote) vs the tiled secret.
    bits_hat = (logits > 0).float().reshape(-1)
    bits_true = secret.reshape(-1)
    raw_bit_err = float((bits_hat != bits_true).float().mean().item())

    return modified, recovered, raw_bit_err


def main() -> int:
    p = argparse.ArgumentParser(description="Full Baluja-style weight-stego port.")
    p.add_argument("--train-dir", type=Path, required=True)
    p.add_argument("--heldout-dir", type=Path, required=True)
    p.add_argument("--host-ckpt", type=Path, default=None,
                   help="Checkpoint to embed+recover on (default: first held-out).")
    p.add_argument("--detector-dir", type=Path, default=None,
                   help="Trained SRNet FSL detector dir for the evasion score.")
    p.add_argument("--payload-size", choices=tuple(SUPPORTED_PAYLOAD_SIZES), default="64KB")
    p.add_argument("--imsize", type=int, default=256)
    p.add_argument("--patch", type=int, default=32)
    p.add_argument("--base-channels", type=int, default=32)
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--max-delta", type=float, default=0.05)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--beta", type=float, default=3.0)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--max-train-patches", type=int, default=20000)
    p.add_argument("--qim-relative", type=float, default=1.0)
    p.add_argument("--xlsb-severity", type=int, default=20)
    p.add_argument("--entropy", type=float, default=8.0)
    p.add_argument("--seed", type=int, default=20261216)
    p.add_argument("--device", default="auto")
    p.add_argument("--output-dir", type=Path, default=Path("outputs/full_baluja"))
    args = p.parse_args()

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = BalujaConfig(patch=args.patch, base_channels=args.base_channels,
                       depth=args.depth, max_delta=args.max_delta)

    train_states = [load_state_dict(p_) for p_ in list_checkpoints(args.train_dir)]
    heldout_paths = list_checkpoints(args.heldout_dir)
    heldout_states = [load_state_dict(p_) for p_ in heldout_paths]
    if not train_states or not heldout_states:
        raise SystemExit("Need clean checkpoints in both --train-dir and --heldout-dir.")
    print(f"Train models: {len(train_states)}  held-out: {len(heldout_states)}")

    cover_pool = build_cover_pool(train_states, cfg.patch, args.max_train_patches)
    print(f"Cover patch pool: {tuple(cover_pool.shape)}")
    model, train_info = train_baluja(
        cover_pool, cfg, epochs=args.epochs, batch=args.batch, beta=args.beta,
        lr=args.lr, device=device, seed=args.seed,
    )

    host = load_state_dict(args.host_ckpt) if args.host_ckpt else heldout_states[0]
    payload = make_entropy_payload(SUPPORTED_PAYLOAD_SIZES[args.payload_size],
                                   args.entropy, seed=args.seed)
    modified, recovered, raw_bit_err = embed_and_recover(model, host, payload, cfg, device)

    ber = bit_error_rate(payload, recovered)
    pa = np.frombuffer(payload, np.uint8); ra = np.frombuffer(recovered, np.uint8)
    byte_err = float((pa != ra).mean())
    exact = recovered == payload
    rs = rs_overhead_for_error_rate(byte_err)

    print("\n=== Lossy recovery (the honest catch) ===")
    print(f"  raw per-pixel bit error (pre-vote): {raw_bit_err*100:.3f}%")
    print(f"  payload bit-error rate (post-vote): {ber*100:.3f}%")
    print(f"  per-byte error rate               : {byte_err*100:.3f}%")
    print(f"  byte-exact recovery               : {exact}  (SHA-256 match: {exact})")
    print(f"  SHA-256 in /out                   : {sha256_hex(payload)[:16]} / {sha256_hex(recovered)[:16]}")
    print("\n=== Reed-Solomon overhead to reach byte-exact (design estimate) ===")
    print(f"  per-byte error rate p = {byte_err:.4f}")
    if rs["feasible"]:
        print(f"  RS(255,{int(rs['k'])}): corrects t={int(rs['t_errors_per_block'])} bytes/block, "
              f"{int(rs['parity_bytes'])} parity bytes, code rate {rs['code_rate']:.3f}, "
              f"overhead {rs['overhead_frac']*100:.1f}%")
    else:
        print(f"  {rs['note']}")

    # Optional real RS round-trip (confirms the design estimate on real bytes).
    rs_roundtrip = None
    try:
        from reedsolo import RSCodec
        if rs["feasible"] and int(rs["parity_bytes"]) > 0:
            nsym = int(rs["parity_bytes"])
            codec = RSCodec(nsym)
            # Encode original, corrupt the *encoded* stream at the measured
            # byte-error rate, decode, and check we get the payload back.
            enc = bytearray(codec.encode(payload))
            rng = np.random.default_rng(args.seed)
            flip = rng.random(len(enc)) < byte_err
            for i in np.nonzero(flip)[0]:
                enc[i] ^= int(rng.integers(1, 256))
            dec = bytes(codec.decode(bytes(enc))[0])
            rs_roundtrip = {"nsym": nsym, "recovered_exact": dec == payload,
                            "corrupted_bytes": int(flip.sum())}
            print(f"  real reedsolo round-trip: exact={dec == payload} "
                  f"(nsym={nsym}, corrupted {int(flip.sum())} bytes)")
    except ImportError:
        print("  (install 'reedsolo' to run the real RS round-trip; estimate shown above)")
    except Exception as e:  # decode can raise if a block exceeds t
        rs_roundtrip = {"error": str(e)}
        print(f"  real reedsolo round-trip failed: {e}")

    # SRNet evasion head-to-head.
    evasion = None
    if args.detector_dir is not None:
        det = FSLDetector.load(
            args.detector_dir / "srnet.pt", args.detector_dir / "classifier.pt",
            config=FSLConfig(imsize=args.imsize, device=args.device),
        )

        def score(sd):
            r = det.predict_gf(state_dict_to_gf(sd, imsize=args.imsize))
            return float(r.anomaly_score), bool(r.is_malicious)

        cs, xs, qs, bs_ = [], [], [], []
        cp, xp, qp, bp = [], [], [], []
        for sd in heldout_states:
            a, b = score(sd); cs.append(a); cp.append(b)
            xl = embed_xlsb_carrier(sd, severity=args.xlsb_severity, payload=payload)
            a, b = score(xl); xs.append(a); xp.append(b)
            step = qim_step_for_relative(sd, args.qim_relative)
            qm = embed_qim_carrier(sd, step=step, payload=payload, seed=args.seed)
            a, b = score(qm); qs.append(a); qp.append(b)
            mod_b, _, _ = embed_and_recover(model, sd, payload, cfg, device)
            a, b = score(mod_b); bs_.append(a); bp.append(b)

        def m(sc, pr):
            return detection_metrics(cs, sc, clean_pred=cp, carrier_pred=pr,
                                     fpr_targets=(0.01, 0.05))
        evasion = {"xlsb": m(xs, xp), "qim": m(qs, qp), "baluja": m(bs_, bp)}
        print("\n=== SRNet detection AUC (lower = better evasion) ===")
        for name, key in (("X-LSB", "xlsb"), ("QIM", "qim"), ("Baluja", "baluja")):
            mm = evasion[key]
            print(f"  {name:7s}: AUC={mm['roc_auc']:.3f}  TPR@1%={mm['tpr_at_fpr']['0.01']:.2f}")

    results = {
        "config": vars(args) | {"device": device, "patch": cfg.patch,
                                "max_delta": cfg.max_delta},
        "train": train_info,
        "recovery": {
            "raw_bit_error": raw_bit_err, "bit_error_rate": ber,
            "byte_error_rate": byte_err, "byte_exact": bool(exact),
            "sha256_payload": sha256_hex(payload), "sha256_recovered": sha256_hex(recovered),
        },
        "reed_solomon": rs,
        "reed_solomon_roundtrip": rs_roundtrip,
        "evasion": _jsonable(evasion),
        "host_ckpt": str(args.host_ckpt) if args.host_ckpt else heldout_paths[0].name,
        "payload_size": args.payload_size,
    }
    results["config"] = {k: (str(v) if isinstance(v, Path) else v)
                         for k, v in results["config"].items()}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out = args.output_dir / "full_baluja_results.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    torch.save(model.state_dict(), args.output_dir / "baluja_stego.pt")
    print(f"\nWrote {out}")
    print(f"Wrote {args.output_dir / 'baluja_stego.pt'}")
    return 0


def _jsonable(obj):
    return obj


if __name__ == "__main__":
    raise SystemExit(main())
