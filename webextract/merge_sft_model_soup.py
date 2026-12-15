#!/usr/bin/env python3
"""Fast, lossless shard-level FP32->BF16 Weight-Space Linear Interpolation ("Model Soup")
for two statically merged checkpoints sharing the exact same `Qwen4-35B-A3B` base initialization.

Computes:
    W_soup = (1 - alpha) * W_a + alpha * W_b
Hardlinks any shard whose inode matches between `model_a` and `model_b` (e.g. 41GB N-gram & vision shards),
interpolates touched shards in FP32 on CUDA/CPU, and interpolates `decision_head.json` & `calibration.json`.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-a", type=Path, required=True, help="First merged SFT checkpoint (weight 1 - alpha)")
    ap.add_argument("--model-b", type=Path, required=True, help="Second merged SFT checkpoint (weight alpha)")
    ap.add_argument("--alpha", type=float, default=0.45, help="Interpolation weight on model-b in [0, 1]")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--zero-positional-choice-bias", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    t0 = time.time()
    alpha = float(args.alpha)
    w_a = 1.0 - alpha
    w_b = alpha
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Copy non-safetensor config/tokenizer files from model_b
    for item in sorted(args.model_b.iterdir()):
        if item.name.endswith(".safetensors") or item.name.endswith(".aria2") or item.name == ".cache":
            continue
        dst = args.out_dir / item.name
        if dst.exists():
            if dst.is_dir():
                shutil.rmtree(dst)
            else:
                dst.unlink()
        if item.is_dir():
            shutil.copytree(item, dst)
        else:
            shutil.copy2(item, dst)

    idx = json.loads((args.model_b / "model.safetensors.index.json").read_text(encoding="utf-8"))
    all_shards = sorted(set(idx["weight_map"].values()))
    dev = torch.device(args.device)
    hardlinked = 0
    interpolated = 0

    for shard in all_shards:
        sa = args.model_a / shard
        sb = args.model_b / shard
        dst = args.out_dir / shard
        if dst.exists():
            dst.unlink()
        if sa.stat().st_ino == sb.stat().st_ino:
            try:
                os.link(sb, dst)
            except OSError:
                shutil.copy2(sb, dst)
            hardlinked += 1
            continue
        sda = load_file(str(sa))
        sdb = load_file(str(sb))
        sd_out: dict[str, torch.Tensor] = {}
        for k, ta in sda.items():
            tb = sdb[k]
            if ta.is_floating_point():
                orig_dt = ta.dtype
                mixed = (ta.to(device=dev, dtype=torch.float32) * w_a + tb.to(device=dev, dtype=torch.float32) * w_b).to(dtype=orig_dt).cpu().contiguous()
                sd_out[k] = mixed
            else:
                sd_out[k] = tb
        save_file(sd_out, str(dst), metadata={"format": "pt"})
        interpolated += 1
        print(f"  [SOUP] {shard} interpolated ({w_a:.2f}*A + {w_b:.2f}*B)", flush=True)

    # Interpolate decision_head.json
    dha_p = args.model_a / "decision_head.json"
    dhb_p = args.model_b / "decision_head.json"
    if dha_p.exists() and dhb_p.exists():
        dha = json.loads(dha_p.read_text(encoding="utf-8"))
        dhb = json.loads(dhb_p.read_text(encoding="utf-8"))
        ba = dha["bias"]
        bb = dhb["bias"]
        b_out = [float(w_a * x + w_b * y) for x, y in zip(ba, bb)]
        if args.zero_positional_choice_bias:
            for slot_i in range(9, 24):
                b_out[slot_i] = 0.0
        dh_out = dict(dhb, bias=b_out, note=f"Same-backbone zero-leakage SFT soup ({w_a:.2f}*v5 + {w_b:.2f}*v7.1)")
        (args.out_dir / "decision_head.json").write_text(json.dumps(dh_out, indent=2) + "\n", encoding="utf-8")

    # Interpolate calibration.json
    ca_p = args.model_a / "calibration.json"
    cb_p = args.model_b / "calibration.json"
    if ca_p.exists() and cb_p.exists():
        ca = json.loads(ca_p.read_text(encoding="utf-8"))
        cb = json.loads(cb_p.read_text(encoding="utf-8"))
        pk = {}
        for k in ("noul", "choice", "score"):
            ta_k = float((ca.get("per_kind") or {}).get(k, 1.0))
            tb_k = float((cb.get("per_kind") or {}).get(k, 1.0))
            pk[k] = round(w_a * ta_k + w_b * tb_k, 6)
        (args.out_dir / "calibration.json").write_text(json.dumps({"version": 1, "per_kind": pk}, indent=2) + "\n", encoding="utf-8")

    print(
        f"[SOUP-DONE] Interpolated {interpolated} shards + hardlinked {hardlinked} untouched shards -> {args.out_dir} in {time.time() - t0:.1f}s!",
        flush=True,
    )


if __name__ == "__main__":
    main()
