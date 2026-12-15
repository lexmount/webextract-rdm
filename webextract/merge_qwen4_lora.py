"""Fast, lossless shard-level BF16 LoRA merger for Qwen4-35B-A3B (or any sharded safetensors model).

Instead of loading all 114 GB into RAM and rewriting 33 shards, this script:
  1. Reads `adapter_model.safetensors` + `adapter_config.json` (scaling = lora_alpha / r).
  2. Maps each LoRA pair `(lora_A, lora_B)` to the exact base tensor key in `model.safetensors.index.json`.
  3. Hardlinks all untouched safetensors shards (e.g., 20B N-gram table, vision, MTP, untouched experts) and non-weight files.
  4. Rewrites ONLY the touched shards with `W_new = (W.float() + scaling * (B.float() @ A.float())).to(W.dtype)`.
  5. Copies `decision_head.json` and `calibration.json` into the merged directory for `serve_decide_qwen4.py`.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from collections import defaultdict
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


def map_lora_key_to_base(lora_prefix: str, weight_map: dict[str, str]) -> tuple[str, bool]:
    """Return `(base_tensor_key, is_3d_expert)` in `model.safetensors.index.json`."""
    k = lora_prefix
    if k.startswith("base_model.model."):
        k = k[len("base_model.model.") :]

    # Handle Qwen4MoE 3D routed expert keys exported by Experts3DLoRAWrapper:
    #   ...mlp.experts.base_layer -> ...mlp.experts.gate_up_proj  [E, 2*I, H]
    #   ...mlp.experts            -> ...mlp.experts.down_proj     [E, H, I]
    if k.endswith(".mlp.experts.base_layer"):
        exp_cand = k[: -len(".base_layer")] + ".gate_up_proj"
        for c in (exp_cand, exp_cand.replace("model.layers.", "model.language_model.layers.", 1)):
            if c in weight_map:
                return c, True
    if k.endswith(".mlp.experts"):
        exp_cand = k + ".down_proj"
        for c in (exp_cand, exp_cand.replace("model.layers.", "model.language_model.layers.", 1)):
            if c in weight_map:
                return c, True

    cand = f"{k}.weight"
    if cand in weight_map:
        return cand, False
    if cand.startswith("model.layers."):
        alt = cand.replace("model.layers.", "model.language_model.layers.", 1)
        if alt in weight_map:
            return alt, False
    raise KeyError(f"Cannot map LoRA prefix '{lora_prefix}' -> '{cand}' in model.safetensors.index.json")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", type=Path, required=True)
    ap.add_argument("--adapter-dir", type=Path, required=True, help="adapter_vllm directory")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    t0 = time.time()
    acfg = json.loads((args.adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    default_r = float(acfg["r"])
    default_alpha = float(acfg["lora_alpha"])
    alpha_pattern: dict[str, float] = {k: float(v) for k, v in (acfg.get("alpha_pattern") or {}).items()}
    rank_pattern: dict[str, float] = {k: float(v) for k, v in (acfg.get("rank_pattern") or {}).items()}
    print(
        f"[MERGE] default r={default_r} alpha={default_alpha} (alpha_pattern={alpha_pattern}) device={args.device}",
        flush=True,
    )

    exp_r_cfg = float(acfg.get("qwen4_expert_lora_r") or 0.0)
    exp_alpha_cfg = float(acfg.get("qwen4_expert_lora_alpha") or (exp_r_cfg * 2.0))

    def get_scaling(prefix: str, a_tensor: torch.Tensor, is_3d: bool = False) -> float:
        if is_3d:
            if exp_r_cfg > 0:
                return exp_alpha_cfg / exp_r_cfg
            return 2.0  # Experts3DLoRAWrapper uses exp_alpha = 2 * exp_r
        r_eff = float(a_tensor.shape[0])
        alpha_eff = default_alpha
        for pat, aval in alpha_pattern.items():
            if prefix.endswith(f".{pat}") or prefix == pat:
                alpha_eff = aval
                break
        else:
            for pat, rval in rank_pattern.items():
                if (prefix.endswith(f".{pat}") or prefix == pat) and rval == r_eff:
                    alpha_eff = default_alpha * (r_eff / default_r)
                    break
        return alpha_eff / r_eff

    lora_sd = load_file(str(args.adapter_dir / "adapter_model.safetensors"))
    pairs: dict[str, dict[str, torch.Tensor]] = defaultdict(dict)
    for k, v in lora_sd.items():
        if k.endswith(".lora_A.weight"):
            pairs[k[: -len(".lora_A.weight")]]["A"] = v
        elif k.endswith(".lora_B.weight"):
            pairs[k[: -len(".lora_B.weight")]]["B"] = v
    print(f"[MERGE] Loaded {len(pairs)} LoRA weight pairs from {args.adapter_dir}", flush=True)

    index_path = args.base_model / "model.safetensors.index.json"
    idx = json.loads(index_path.read_text(encoding="utf-8"))
    weight_map: dict[str, str] = idx["weight_map"]

    shard_updates: dict[str, list[tuple[str, torch.Tensor, torch.Tensor, float, bool]]] = defaultdict(list)
    for prefix, ab in pairs.items():
        base_key, is_3d = map_lora_key_to_base(prefix, weight_map)
        shard_name = weight_map[base_key]
        shard_updates[shard_name].append((base_key, ab["A"], ab["B"], get_scaling(prefix, ab["A"], is_3d), is_3d))

    all_shards = sorted(set(weight_map.values()))
    print(
        f"[MERGE] Touched shards: {len(shard_updates)}/{len(all_shards)} "
        f"(untouched {len(all_shards) - len(shard_updates)} shards will be hardlinked!)",
        flush=True,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    # 1. Copy all non-safetensor files & subdirectories (config, tokenizer, encoding_qwen4.py, etc.)
    for item in sorted(args.base_model.iterdir()):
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

    # 2. Hardlink untouched shards, patch touched shards in FP32 -> original BF16
    dev = torch.device(args.device)
    merged_count = 0
    for shard in all_shards:
        src_shard = args.base_model / shard
        dst_shard = args.out_dir / shard
        if dst_shard.exists():
            dst_shard.unlink()
        if shard not in shard_updates:
            try:
                os.link(src_shard, dst_shard)
            except OSError:
                shutil.copy2(src_shard, dst_shard)
            continue
        sd = load_file(str(src_shard))
        for base_key, A, B, sc_val, is_3d in shard_updates[shard]:
            W = sd[base_key]
            orig_dtype = W.dtype
            if is_3d:
                n_exp, out_dim, in_dim = W.shape
                r_3d = A.shape[0] // n_exp
                a_3d = A.to(device=dev, dtype=torch.float32).view(n_exp, r_3d, in_dim)
                b_3d = B.to(device=dev, dtype=torch.float32).view(out_dim, r_3d, n_exp)
                delta = torch.einsum("oke,eki->eoi", b_3d, a_3d) * sc_val
            else:
                delta = (B.to(device=dev, dtype=torch.float32) @ A.to(device=dev, dtype=torch.float32)) * sc_val
            W_new = (W.to(device=dev, dtype=torch.float32) + delta).to(dtype=orig_dtype).cpu().contiguous()
            sd[base_key] = W_new
            merged_count += 1
        save_file(sd, str(dst_shard), metadata={"format": "pt"})
        print(f"  [PATCHED] {shard} ({len(shard_updates[shard])} weights merged)", flush=True)

    # 3. Copy decision_head.json & calibration.json alongside merged checkpoint
    dh = args.adapter_dir / "decision_head.json"
    if dh.exists():
        shutil.copy2(dh, args.out_dir / "decision_head.json")
    calib = args.adapter_dir.parent / "calibration.json"
    if calib.exists():
        shutil.copy2(calib, args.out_dir / "calibration.json")

    print(
        f"[DONE] Merged {merged_count}/{len(pairs)} tensors into {args.out_dir} in {time.time() - t0:.1f}s!",
        flush=True,
    )


if __name__ == "__main__":
    main()
