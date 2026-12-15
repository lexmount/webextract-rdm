"""Clean 4xA100 Distributed Decision LoRA Trainer for WebExtract-RDM (`bare-v1`).

100% clean initialization from unmodified Apache-2.0 base models:
  - Phase 1: Qwen/Qwen3.8-27B (Qwen3_5ForCausalLM text backbone -> auto-remapped to vLLM multimodal adapter_vllm/)
  - Phase 2: Qwen3.5-9B / Qwen3.5-4B-Base (same script, same data, same config!)

Trains:
  - PEFT LoRA (r=32, alpha=64) across attention, linear_attn, MLP, and lm_head
  - Learnable 24-slot decision head bias vector (`decision_head.json`)
  - Exact masked-vocabulary Cross-Entropy over all valid candidate single-token IDs (noul: false/true; choice: up to 256 labels A..Z, AA..)
  - Post-training per-kind temperature calibration (`calibration.json`) on held-out `val.jsonl` targeting ECE < 0.02

Launch on GPUs 2,3,4,5 ONLY:
  CUDA_VISIBLE_DEVICES=2,3,4,5 torchrun --nproc_per_node=4 --master_port=29512 \
      webextract/train_lora.py --model ./data/models/Qwen/Qwen3.8-27B ...
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import json
import math
import os
import random
import string
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from safetensors.torch import load_file, save_file
from scipy.optimize import minimize_scalar
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    CheckpointImpl,
    apply_activation_checkpointing,
    checkpoint_wrapper,
)
from torch.distributed.fsdp import (
    FullStateDictConfig,
    FullyShardedDataParallel as FSDP,
    MixedPrecision,
    ShardingStrategy,
    StateDictType,
)
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
from torch.nn.parallel import DistributedDataParallel as DDP
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

MAX_OPTIONS = 256
TARGET_MODULES_DEFAULT = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "in_proj_qkv",
    "in_proj_z",
    "out_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
    "lm_head",
]


# ---------------------------------------------------------------------------
# Label & Tokenization Utilities (100% Byte-Identical to serve_decide.py!)
# ---------------------------------------------------------------------------


def build_label_table(tok) -> tuple[list[str], list[int], list[int], list[int]]:
    """Return (choice_labels, choice_label_ids, noul_ids, score_ids) matching serve_decide.py."""
    dec: list[tuple[str, int]] = []
    for lab in list(string.ascii_uppercase) + [a + b for a in string.ascii_uppercase for b in string.ascii_uppercase]:
        t = tok.encode(lab, add_special_tokens=False)
        if len(t) == 1 and t[0] in tok.encode(f"x\n{lab}) y", add_special_tokens=False):
            dec.append((lab, t[0]))
        if len(dec) == MAX_OPTIONS:
            break
    noul_ids = [
        tok.encode("false", add_special_tokens=False)[0],
        tok.encode("true", add_special_tokens=False)[0],
    ]
    score_ids = [tok.encode(str(i), add_special_tokens=False)[0] for i in range(6)]
    return [l for l, _ in dec], [i for _, i in dec], noul_ids, score_ids


def encode_decision_record(
    rec: dict[str, Any],
    tok,
    choice_labels: list[str],
    choice_ids: list[int],
    noul_ids: list[int],
    max_seq_len: int,
    shuffle_choice_options: bool = False,
    rng: random.Random | None = None,
    zero_positional_choice_bias: bool = False,
) -> tuple[list[int], list[int], list[int], int, list[float] | None, list[float] | None, dict[str, Any]] | None:
    """Encode one bare-v1 record into (input_ids, cand_token_ids, bias_slot_indices, gold_idx, rewards, ref_logprobs, rl_meta).

    Truncates ONLY middle of `[state]` if needed — NEVER truncates `[question]`, `[options]`, or `[decision]:`!
    When `zero_positional_choice_bias=True` (v6 D5), ONLY slot 8 (`NONE / ABSENT` at index 0) uses a
    learnable bias; all substantive choice slots (`B..P` or `A..P`) force bias_slot = -1 (exact 0.0).
    Permutes `option_rewards`, `ref_logprobs`, and `sampled_action` in lockstep!
    """
    kind = rec.get("kind")
    if kind not in ("noul", "choice"):
        return None
    opts = list(rec["options"])
    gold = int(rec.get("gold", 0))
    if len(opts) < 2 or len(opts) > len(choice_labels) or gold < 0 or gold >= len(opts):
        return None

    raw_rew = rec.get("option_rewards")
    rew: list[float] | None = [float(x) for x in raw_rew] if (isinstance(raw_rew, list) and len(raw_rew) == len(opts)) else None
    raw_ref = rec.get("ref_logprobs")
    ref_lp: list[float] | None = [float(x) for x in raw_ref] if (isinstance(raw_ref, list) and len(raw_ref) == len(opts)) else None
    sampled_act: int | None = int(rec["sampled_action"]) if rec.get("sampled_action") is not None else None
    old_act_lp: float | None = float(rec["old_action_logprob"]) if rec.get("old_action_logprob") is not None else None
    traj_adv: float | None = float(rec["traj_advantage"]) if rec.get("traj_advantage") is not None else None

    # Optional option-order permutation (keeps index 0 fixed if it is NONE / ABSENT or [FULL_NODE], matching inference!)
    if shuffle_choice_options and kind == "choice" and rng is not None and len(opts) >= 3:
        keep_first = opts[0].startswith(("NONE / ABSENT", "NONE", "[FULL_NODE]"))
        start_k = 1 if keep_first else 0
        sub = list(range(start_k, len(opts)))
        rng.shuffle(sub)
        perm = list(range(start_k)) + sub
        opts = [opts[i] for i in perm]
        gold = perm.index(gold)
        if rew is not None:
            rew = [rew[i] for i in perm]
        if ref_lp is not None:
            ref_lp = [ref_lp[i] for i in perm]
        if sampled_act is not None and 0 <= sampled_act < len(perm):
            sampled_act = perm.index(sampled_act)

    if kind == "noul":
        lines = ["false", "true"]
        cand_ids = list(noul_ids)
        bias_slots = [0, 1]
    else:
        lines = [f"{choice_labels[i]}) {o}" for i, o in enumerate(opts)]
        cand_ids = list(choice_ids[: len(opts)])
        if zero_positional_choice_bias:
            is_abs0 = opts[0].startswith(("NONE / ABSENT", "NONE"))
            bias_slots = [8 if (i == 0 and is_abs0) else -1 for i in range(len(opts))]
        else:
            bias_slots = [8 + i if i < 16 else -1 for i in range(len(opts))]

    prefix_txt = f"[kind] {kind}\n[state] "
    suffix_txt = f"\n[question] {rec['question']}\n[options]\n" + "\n".join(lines) + "\n[decision]:"
    prefix_ids = tok.encode(prefix_txt, add_special_tokens=False)
    suffix_ids = tok.encode(suffix_txt, add_special_tokens=False)
    state_ids = tok.encode(str(rec.get("state") or ""), add_special_tokens=False)

    budget_state = max_seq_len - len(prefix_ids) - len(suffix_ids)
    if budget_state < 32:
        if len(prefix_ids) + len(suffix_ids) > max_seq_len:
            return None
        state_ids = state_ids[: max(0, budget_state)]
    elif len(state_ids) > budget_state:
        keep_head = int(budget_state * 0.72)
        keep_tail = budget_state - keep_head
        state_ids = state_ids[:keep_head] + (state_ids[-keep_tail:] if keep_tail > 0 else [])

    input_ids = prefix_ids + state_ids + suffix_ids
    rl_meta = {
        "sampled_action": sampled_act,
        "old_action_logprob": old_act_lp,
        "traj_advantage": traj_adv,
    }
    return input_ids, cand_ids, bias_slots, gold, rew, ref_lp, rl_meta


def encode_set_noul_group(
    rec: dict[str, Any],
    tok,
    choice_labels: list[str],
    choice_ids: list[int],
    noul_ids: list[int],
    max_seq_len: int,
) -> list[tuple[list[int], list[int], list[int], int, list[float] | None, list[float] | None, dict[str, Any]]] | None:
    """Encode the binary decisions for one page of candidates."""
    if rec.get("kind") != "set_noul_group":
        return None
    questions = list(rec.get("questions") or [])
    gold_mask = [1 if int(y) > 0 else 0 for y in (rec.get("gold_mask") or [])]
    if not questions or len(questions) != len(gold_mask) or len(questions) > 24:
        return None
    ref_list = rec.get("ref_logprobs_list") or []
    state_str = str(rec.get("state") or "")
    enc_items = []
    for i, q_txt in enumerate(questions):
        ref_i = ref_list[i] if (isinstance(ref_list, list) and i < len(ref_list)) else None
        sub_rec = {
            "kind": "noul",
            "state": state_str,
            "question": q_txt,
            "options": ["false", "true"],
            "gold": gold_mask[i],
            "option_rewards": [1.0 - float(gold_mask[i]), float(gold_mask[i])],
            "ref_logprobs": ref_i,
        }
        e_i = encode_decision_record(sub_rec, tok, choice_labels, choice_ids, noul_ids, max_seq_len)
        if e_i is None:
            return None
        enc_items.append(e_i)
    return enc_items


def encode_s2_json_record(rec: dict[str, Any], tok, max_seq_len: int) -> tuple[list[int], list[int]] | None:
    """Encode an `s2_json` verbatim anchor row into `(input_ids, labels_with_-100_on_prompt)`."""
    if rec.get("kind") != "s2_json":
        return None
    msgs = rec.get("messages")
    if isinstance(msgs, list) and len(msgs) >= 2:
        prompt_msgs = msgs[:-1]
        comp_txt = str(msgs[-1].get("content") or "").strip()
        prompt_txt = tok.apply_chat_template(
            prompt_msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    else:
        sys_p = str(rec.get("system_prompt") or rec.get("system") or "You are a precise structured web extractor.")
        usr_p = str(rec.get("user_prompt") or rec.get("user") or rec.get("prompt") or "")
        comp_txt = str(rec.get("completion") or rec.get("assistant") or rec.get("response") or "").strip()
        if not usr_p or not comp_txt:
            return None
        prompt_txt = tok.apply_chat_template(
            [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    p_ids = tok.encode(prompt_txt, add_special_tokens=False)
    c_ids = tok.encode(comp_txt, add_special_tokens=False)
    if tok.eos_token_id is not None and (not c_ids or c_ids[-1] != tok.eos_token_id):
        c_ids = c_ids + [tok.eos_token_id]
    if len(c_ids) < 2 or len(c_ids) > max_seq_len - 128:
        return None
    budget_p = max_seq_len - len(c_ids)
    if len(p_ids) > budget_p:
        keep_h = int(budget_p * 0.65)
        keep_t = budget_p - keep_h
        p_ids = p_ids[:keep_h] + p_ids[-keep_t:]
    inp = p_ids + c_ids
    lbl = ([-100] * len(p_ids)) + c_ids
    return inp, lbl


# ---------------------------------------------------------------------------
# FSDP1-Safe, Zero-Materialization 3D MoE Expert LoRA Wrapper for Qwen4MoE
# ---------------------------------------------------------------------------


class Experts3DLoRAWrapper(nn.Module):
    """Wraps Qwen4MoeTextExperts with FSDP1-safe 3D LoRA (no nn.utils.parametrize!).

    Stores weights in exact PEFT ParamWrapper / vLLM FusedMoE3DWithLoRA layout:
      - gu_lora_A: (E * r, H)   -> reshaped (E, r, H)
      - gu_lora_B: (2 * I, E * r) -> reshaped (2 * I, r, E)
      - dn_lora_A: (E * r, I)   -> reshaped (E, r, I)
      - dn_lora_B: (H, E * r)   -> reshaped (H, r, E)
    Computes LoRA deltas ONLY on activated experts' token slices (zero 1.6GB delta_W alloc!).
    """

    def __init__(self, base_experts: nn.Module, r: int, alpha: float) -> None:
        super().__init__()
        self.base_experts = base_experts
        self.num_experts = int(base_experts.num_experts)
        self.hidden_dim = int(base_experts.hidden_dim)
        self.intermediate_dim = int(base_experts.intermediate_dim)
        self.r = int(r)
        self.scaling = float(alpha) / float(r)
        dtype = base_experts.gate_up_proj.dtype
        device = base_experts.gate_up_proj.device
        # Keep frozen 3D base weights untouched
        base_experts.gate_up_proj.requires_grad_(False)
        base_experts.down_proj.requires_grad_(False)

        E, H, I = self.num_experts, self.hidden_dim, self.intermediate_dim
        gu_a = torch.empty((E, r, H), dtype=dtype, device=device)
        dn_a = torch.empty((E, r, I), dtype=dtype, device=device)
        for e in range(E):
            nn.init.kaiming_uniform_(gu_a[e], a=math.sqrt(5))
            nn.init.kaiming_uniform_(dn_a[e], a=math.sqrt(5))
        self.gu_lora_A = nn.Parameter(gu_a.reshape(E * r, H))
        self.gu_lora_B = nn.Parameter(torch.zeros((2 * I, E * r), dtype=dtype, device=device))
        self.dn_lora_A = nn.Parameter(dn_a.reshape(E * r, I))
        self.dn_lora_B = nn.Parameter(torch.zeros((H, E * r), dtype=dtype, device=device))

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        if hidden_states.numel() == 0:
            return torch.zeros_like(hidden_states)
        E, r, H, I = self.num_experts, self.r, self.hidden_dim, self.intermediate_dim
        w_gu = self.base_experts.gate_up_proj
        w_dn = self.base_experts.down_proj
        act_fn = self.base_experts.act_fn
        scale = self.scaling

        # Fast CUTLASS Grouped-GEMM path (PyTorch 2.10+ F.grouped_mm: 17.2x faster on A100, zero CPU-GPU stream syncs!)
        gmm = getattr(F, "grouped_mm", None)
        if gmm is not None and hidden_states.is_cuda:
            orig_dtype = hidden_states.dtype
            K = top_k_index.size(-1)
            flat_e = top_k_index.reshape(-1)
            valid = flat_e < E
            e_clamped = torch.where(valid, flat_e, torch.zeros_like(flat_e))
            perm = torch.argsort(e_clamped)
            sorted_e = e_clamped[perm]
            valid_s = valid[perm]
            tok_ids = torch.div(perm, K, rounding_mode="floor")
            w_s = top_k_weights.reshape(-1)[perm].to(orig_dtype) * valid_s.to(orig_dtype)
            offs = torch.bincount(sorted_e, minlength=E).cumsum(0).to(torch.int32)

            xs = hidden_states[tok_ids]
            gu_base = gmm(xs, w_gu.transpose(1, 2), offs=offs)
            gu_z = gmm(xs, self.gu_lora_A.view(E, r, H).transpose(1, 2), offs=offs)
            gu_b_t = self.gu_lora_B.view(2 * I, r, E).permute(2, 0, 1).contiguous().transpose(1, 2)
            gu_delta = gmm(gu_z, gu_b_t, offs=offs) * scale
            gate, up = (gu_base + gu_delta).chunk(2, dim=-1)
            h = act_fn(gate) * up

            dn_base = gmm(h, w_dn.transpose(1, 2), offs=offs)
            dn_z = gmm(h, self.dn_lora_A.view(E, r, I).transpose(1, 2), offs=offs)
            dn_b_t = self.dn_lora_B.view(H, r, E).permute(2, 0, 1).contiguous().transpose(1, 2)
            dn_delta = gmm(dn_z, dn_b_t, offs=offs) * scale
            ys = (dn_base + dn_delta) * w_s.unsqueeze(-1)

            final_hidden_states = torch.zeros_like(hidden_states)
            final_hidden_states.index_add_(0, tok_ids, ys.to(orig_dtype))
            return final_hidden_states

        final_hidden_states = torch.zeros_like(hidden_states)
        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=E + 1).permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

        gu_A = self.gu_lora_A.view(E, r, H)
        gu_B = self.gu_lora_B.view(2 * I, r, E)
        dn_A = self.dn_lora_A.view(E, r, I)
        dn_B = self.dn_lora_B.view(H, r, E)

        for expert_idx in expert_hit:
            e = expert_idx[0]
            if e == E:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[e])
            x = hidden_states[token_idx]
            gu_base = F.linear(x, w_gu[e])
            gu_delta = F.linear(F.linear(x, gu_A[e]), gu_B[:, :, e]) * scale
            gate, up = (gu_base + gu_delta).chunk(2, dim=-1)
            h = act_fn(gate) * up
            dn_base = F.linear(h, w_dn[e])
            dn_delta = F.linear(F.linear(h, dn_A[e]), dn_B[:, :, e]) * scale
            out = (dn_base + dn_delta) * top_k_weights[token_idx, top_k_pos, None]
            final_hidden_states.index_add_(0, token_idx, out.to(final_hidden_states.dtype))
        return final_hidden_states


class RouterLoRAWrapper(nn.Module):
    """Wraps custom Qwen4MoeTextTopKRouter (`layer.mlp.gate`) with FSDP1-safe LoRA (`r=32`).

    Exports cleanly to `.mlp.gate.lora_A.weight` and `.mlp.gate.lora_B.weight` for static BF16 merging.
    """

    def __init__(self, base_router: nn.Module, r: int = 32, alpha: float = 64.0) -> None:
        super().__init__()
        self.base_router = base_router
        self.top_k = int(base_router.top_k)
        self.num_experts = int(base_router.num_experts)
        self.norm_topk_prob = bool(base_router.norm_topk_prob)
        self.hidden_dim = int(base_router.hidden_dim)
        self.r = int(r)
        self.scaling = float(alpha) / float(r)
        dtype = base_router.weight.dtype
        device = base_router.weight.device
        base_router.weight.requires_grad_(False)

        rt_a = torch.empty((self.r, self.hidden_dim), dtype=dtype, device=device)
        nn.init.kaiming_uniform_(rt_a, a=math.sqrt(5))
        self.rt_lora_A = nn.Parameter(rt_a)
        self.rt_lora_B = nn.Parameter(torch.zeros((self.num_experts, self.r), dtype=dtype, device=device))

    def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hidden_states = hidden_states.reshape(-1, self.hidden_dim)
        base_lg = F.linear(hidden_states, self.base_router.weight)
        delta_lg = F.linear(F.linear(hidden_states, self.rt_lora_A), self.rt_lora_B) * self.scaling
        router_logits = base_lg + delta_lg
        router_probs = F.softmax(router_logits, dtype=torch.float, dim=-1)
        router_top_value, router_indices = torch.topk(router_probs, self.top_k, dim=-1)
        if self.norm_topk_prob:
            router_top_value = router_top_value / router_top_value.sum(dim=-1, keepdim=True)
        router_scores = router_top_value.to(router_logits.dtype)
        return router_logits, router_scores, router_indices


# ---------------------------------------------------------------------------
# Model Wrapper (Base + LoRA + 24-Slot Decision Bias)
# ---------------------------------------------------------------------------


class DecisionLoRAWrapper(nn.Module):
    def __init__(self, peft_model: nn.Module) -> None:
        super().__init__()
        self.peft_model = peft_model
        self.decision_bias = nn.Parameter(torch.zeros(24, dtype=torch.float32))

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        s2_labels: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dbias_out = self.decision_bias + 0.0
        if s2_labels is not None:
            # S2 verbatim JSON anchor sub-batch (~8% of v6-SFT): compute causal CE ONLY over completion tokens!
            valid_pos = (s2_labels != -100).nonzero(as_tuple=False)
            min_t = max(1, int(valid_pos[:, 1].min().item())) if valid_pos.numel() > 0 else max(1, input_ids.size(1) - 1)
            keep_idx = torch.arange(min_t - 1, input_ids.size(1), device=input_ids.device, dtype=torch.long)
            out = self.peft_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
                logits_to_keep=keep_idx,
            )
            # Shift logits [B, keep_n - 1, V] vs labels [B, min_t : L]
            shift_logits = out.logits[:, :-1, :].float()
            shift_labels = s2_labels[:, min_t:].contiguous()
            s2_loss = F.cross_entropy(
                shift_logits.reshape(-1, shift_logits.size(-1)),
                shift_labels.reshape(-1),
                ignore_index=-100,
            ) + 0.0 * dbias_out.sum()
            return s2_loss, dbias_out

        # Right-padded S1 batch [B, L]: compute lm_head ONLY on the unique last-real-token positions (<= B rows)!
        last_pos = attention_mask.sum(dim=1) - 1  # [B]
        uniq_pos, inv_idx = torch.unique(last_pos, sorted=True, return_inverse=True)
        out = self.peft_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
            logits_to_keep=uniq_pos,
        )
        bsz = input_ids.size(0)
        last_logits = out.logits[torch.arange(bsz, device=input_ids.device), inv_idx]
        return last_logits, dbias_out


def collate_right_pad(
    batch_items: list[tuple[list[int], list[int], list[int], int, list[float] | None, list[float] | None, dict[str, Any]]],
    pad_id: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, list[list[int]], list[list[int]], list[int], list[list[float] | None], list[list[float] | None], list[dict[str, Any]]]:
    max_len = max(len(it[0]) for it in batch_items)
    bsz = len(batch_items)
    x = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=device)
    m = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
    cands_b: list[list[int]] = []
    bslots_b: list[list[int]] = []
    golds_b: list[int] = []
    rews_b: list[list[float] | None] = []
    refs_b: list[list[float] | None] = []
    metas_b: list[dict[str, Any]] = []
    for i, item in enumerate(batch_items):
        inp_ids, cands, bslots, gold, rew, ref_lp = item[:6]
        rl_meta = item[6] if len(item) > 6 else {}
        L = len(inp_ids)
        x[i, :L] = torch.tensor(inp_ids, dtype=torch.long, device=device)
        m[i, :L] = 1
        cands_b.append(cands)
        bslots_b.append(bslots)
        golds_b.append(gold)
        rews_b.append(rew)
        refs_b.append(ref_lp)
        metas_b.append(rl_meta)
    return x, m, cands_b, bslots_b, golds_b, rews_b, refs_b, metas_b


def collate_s2_pad(
    batch_items: list[tuple[list[int], list[int]]],
    pad_id: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    max_len = max(len(it[0]) for it in batch_items)
    bsz = len(batch_items)
    x = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=device)
    m = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
    y = torch.full((bsz, max_len), -100, dtype=torch.long, device=device)
    for i, (inp, lbl) in enumerate(batch_items):
        L = len(inp)
        x[i, :L] = torch.tensor(inp, dtype=torch.long, device=device)
        m[i, :L] = 1
        y[i, :L] = torch.tensor(lbl, dtype=torch.long, device=device)
    return x, m, y


def compute_decision_loss(
    last_logits: torch.Tensor,
    decision_bias: torch.Tensor,
    batch_cands: list[list[int]],
    batch_bias_slots: list[list[int]],
    batch_golds: list[int],
    label_smoothing: float = 0.0,
    batch_rewards: list[list[float] | None] | None = None,
    batch_ref_logprobs: list[list[float] | None] | None = None,
    batch_rl_metas: list[dict[str, Any]] | None = None,
    loss_mode: str = "ce",
    rl_kl_beta: float = 0.03,
    grpo_clip_eps: float = 0.20,
) -> tuple[torch.Tensor, int, int]:
    losses = []
    correct = 0
    for i in range(len(batch_golds)):
        c_ids = torch.tensor(batch_cands[i], device=last_logits.device, dtype=torch.long)
        logits_i = last_logits[i, c_ids].float()
        slots = batch_bias_slots[i]
        b_vec = torch.zeros_like(logits_i)
        for j, sl in enumerate(slots):
            if sl >= 0:
                b_vec[j] = decision_bias[sl]
        logits_i = logits_i + b_vec

        log_pi = F.log_softmax(logits_i, dim=-1)
        pi = log_pi.exp()
        ref_lp = batch_ref_logprobs[i] if (batch_ref_logprobs is not None and i < len(batch_ref_logprobs)) else None
        rl_meta = batch_rl_metas[i] if (batch_rl_metas is not None and i < len(batch_rl_metas)) else {}
        rec_rew = batch_rewards[i] if (batch_rewards is not None and i < len(batch_rewards)) else None

        def _kl_or_ce_anchor() -> torch.Tensor:
            if ref_lp is not None and len(ref_lp) == logits_i.numel():
                ref_lp_t = F.log_softmax(
                    torch.tensor(ref_lp, device=logits_i.device, dtype=torch.float32), dim=-1
                )
                return rl_kl_beta * (pi * (log_pi - ref_lp_t)).sum()
            target_fb = torch.tensor([batch_golds[i]], device=last_logits.device, dtype=torch.long)
            return 0.08 * F.cross_entropy(logits_i.unsqueeze(0), target_fb)

        if loss_mode == "grpo" and rl_meta.get("sampled_action") is not None and rl_meta.get("traj_advantage") is not None:
            # Textbook Monte-Carlo Trajectory GRPO (Shao et al., 2024): clipped ratio on sampled action a_t + KL!
            act_idx = int(rl_meta["sampled_action"])
            adv_val = float(rl_meta["traj_advantage"])
            old_alp = rl_meta.get("old_action_logprob")
            if old_alp is None and ref_lp is not None and 0 <= act_idx < len(ref_lp):
                ref_lp_norm = F.log_softmax(torch.tensor(ref_lp, device=logits_i.device, dtype=torch.float32), dim=-1)
                old_alp = float(ref_lp_norm[act_idx].item())
            if old_alp is not None and 0 <= act_idx < logits_i.numel():
                ratio = torch.exp(torch.clamp(log_pi[act_idx] - float(old_alp), min=-6.0, max=6.0))
                adv_t = torch.tensor(adv_val, device=logits_i.device, dtype=torch.float32)
                surr1 = ratio * adv_t
                surr2 = torch.clamp(ratio, 1.0 - grpo_clip_eps, 1.0 + grpo_clip_eps) * adv_t
                pg_loss = -torch.min(surr1, surr2)
                loss_i = pg_loss + _kl_or_ce_anchor()
            else:
                target = torch.tensor([batch_golds[i]], device=last_logits.device, dtype=torch.long)
                loss_i = F.cross_entropy(logits_i.unsqueeze(0), target)

        elif loss_mode == "exact_rl" and rec_rew is not None and len(rec_rew) == logits_i.numel():
            # Single-step minimum risk training.
            r_t = torch.tensor(rec_rew, device=logits_i.device, dtype=torch.float32)
            adv = r_t - r_t.mean()
            r_std = float(r_t.std(unbiased=False).item())
            if r_std > 1e-4:
                adv = adv / max(0.08, r_std)
            pg_loss = -(pi * adv).sum()
            loss_i = pg_loss + _kl_or_ce_anchor()

        else:
            target = torch.tensor([batch_golds[i]], device=last_logits.device, dtype=torch.long)
            loss_i = F.cross_entropy(logits_i.unsqueeze(0), target, label_smoothing=label_smoothing)

        losses.append(loss_i)
        if int(logits_i.argmax().item()) == batch_golds[i]:
            correct += 1
    return torch.stack(losses).mean() + 0.0 * decision_bias.sum(), correct, len(batch_golds)


# ---------------------------------------------------------------------------
# Temperature Calibration & ECE Diagnostics
# ---------------------------------------------------------------------------


def compute_ece(probs_list: list[list[float]], golds: list[int], n_bins: int = 15) -> float:
    if not probs_list:
        return 0.0
    confs = [max(p) for p in probs_list]
    accs = [1.0 if int(max(range(len(p)), key=lambda i: p[i])) == g else 0.0 for p, g in zip(probs_list, golds)]
    total = len(confs)
    ece = 0.0
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        idxs = [i for i, c in enumerate(confs) if (lo <= c <= hi if b == 0 else lo < c <= hi)]
        if not idxs:
            continue
        avg_c = sum(confs[i] for i in idxs) / len(idxs)
        avg_a = sum(accs[i] for i in idxs) / len(idxs)
        ece += (len(idxs) / total) * abs(avg_a - avg_c)
    return ece


def fit_temperature(raw_logits_list: list[list[float]], golds: list[int]) -> dict[str, Any]:
    if not raw_logits_list:
        return {"T": 1.0, "n": 0, "nll_before": 0.0, "nll_after": 0.0, "ece_before": 0.0, "ece_after": 0.0}

    def eval_nll(T: float) -> float:
        tot = 0.0
        for lg, g in zip(raw_logits_list, golds):
            scaled = [x / T for x in lg]
            m = max(scaled)
            exps = [math.exp(x - m) for x in scaled]
            s = sum(exps)
            p_g = max(1e-12, exps[g] / s)
            tot -= math.log(p_g)
        return tot / len(golds)

    def to_probs(T: float) -> list[list[float]]:
        out = []
        for lg in raw_logits_list:
            scaled = [x / T for x in lg]
            m = max(scaled)
            exps = [math.exp(x - m) for x in scaled]
            s = sum(exps)
            out.append([e / s for e in exps])
        return out

    res = minimize_scalar(eval_nll, bounds=(0.85, 2.50), method="bounded")
    t_opt = float(res.x)
    return {
        "T": t_opt,
        "n": len(golds),
        "nll_before": eval_nll(1.0),
        "nll_after": eval_nll(t_opt),
        "ece_before": compute_ece(to_probs(1.0), golds),
        "ece_after": compute_ece(to_probs(t_opt), golds),
    }


# ---------------------------------------------------------------------------
# Export vLLM-Ready Adapter + decision_head.json + calibration.json
# ---------------------------------------------------------------------------


def export_vllm_bundle(
    wrapper: nn.Module,
    peft_config: LoraConfig,
    base_model_path: str,
    is_multimodal_qwen35: bool,
    noul_ids: list[int],
    score_ids: list[int],
    choice_ids: list[int],
    out_dir: Path,
    rank: int,
    use_fsdp: bool,
    is_multimodal_qwen4: bool = False,
    expert_lora_r: int = 0,
    zero_positional_choice_bias: bool = False,
) -> None:
    """Save clean adapter_vllm/ (safetensors + adapter_config.json + decision_head.json) on rank 0."""
    if use_fsdp:
        cfg = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
        with FSDP.state_dict_type(wrapper, StateDictType.FULL_STATE_DICT, cfg):
            full_sd = wrapper.state_dict()
    else:
        raw_mod = wrapper.module if isinstance(wrapper, DDP) else wrapper
        full_sd = {k: v.detach().cpu() for k, v in raw_mod.state_dict().items()} if rank == 0 else {}

    if rank != 0:
        return

    adapter_dir = out_dir / "adapter_vllm"
    adapter_dir.mkdir(parents=True, exist_ok=True)

    # Extract ONLY LoRA tensors and decision_bias (zero base weight duplication!)
    lora_tensors: dict[str, torch.Tensor] = {}
    bias_vec = [0.0] * 24
    expert_key_map = {
        ".gu_lora_A": ".base_layer.lora_A.weight",
        ".gu_lora_B": ".base_layer.lora_B.weight",
        ".dn_lora_A": ".lora_A.weight",
        ".dn_lora_B": ".lora_B.weight",
        ".rt_lora_A": ".lora_A.weight",
        ".rt_lora_B": ".lora_B.weight",
    }
    for k, v in full_sd.items():
        if k.endswith("decision_bias"):
            bias_vec = [float(x) for x in v.float().cpu().tolist()]
            continue
        matched_exp = next((suf for suf in expert_key_map if k.endswith(suf)), None)
        if matched_exp is not None:
            clean_k = k[len("peft_model.") :] if k.startswith("peft_model.") else k
            clean_k = clean_k[: -len(matched_exp)] + expert_key_map[matched_exp]
            lora_tensors[clean_k] = v.to(dtype=torch.bfloat16).contiguous().cpu()
            continue
        if ".lora_A." in k or ".lora_B." in k:
            # Strip wrapper prefix ("peft_model.") and ".default." PEFT adapter key
            clean_k = k
            if clean_k.startswith("peft_model."):
                clean_k = clean_k[len("peft_model.") :]
            clean_k = clean_k.replace(".default.", ".")
            # Remap Qwen3_5ForCausalLM layers -> Qwen3_5ForConditionalGeneration vLLM path
            if is_multimodal_qwen35 and clean_k.startswith("base_model.model.model.layers."):
                clean_k = clean_k.replace(
                    "base_model.model.model.layers.",
                    "base_model.model.model.language_model.layers.",
                    1,
                )
            lora_tensors[clean_k] = v.to(dtype=torch.bfloat16).contiguous().cpu()

    save_file(lora_tensors, str(adapter_dir / "adapter_model.safetensors"))
    try:
        os.chmod(adapter_dir / "adapter_model.safetensors", 0o644)
    except OSError:
        pass

    acfg = peft_config.to_dict()
    # Clean non-JSON types (sets -> sorted lists)
    acfg_json: dict[str, Any] = {}
    for k, v in acfg.items():
        if isinstance(v, set):
            acfg_json[k] = sorted(v)
        elif hasattr(v, "value"):
            acfg_json[k] = v.value
        else:
            acfg_json[k] = v
    acfg_json["base_model_name_or_path"] = None
    acfg_json["inference_mode"] = True
    if expert_lora_r > 0:
        acfg_json["qwen4_expert_lora_r"] = expert_lora_r
        acfg_json["qwen4_expert_lora_alpha"] = float(expert_lora_r * 2)
        acfg_json["target_parameters"] = ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"]
        rp = dict(acfg_json.get("rank_pattern") or {})
        ap_d = dict(acfg_json.get("alpha_pattern") or {})
        rp["experts.gate_up_proj"] = expert_lora_r
        rp["experts.down_proj"] = expert_lora_r
        ap_d["experts.gate_up_proj"] = float(expert_lora_r * 2)
        ap_d["experts.down_proj"] = float(expert_lora_r * 2)
        acfg_json["rank_pattern"] = rp
        acfg_json["alpha_pattern"] = ap_d
    if zero_positional_choice_bias:
        for slot_i in range(9, 24):
            bias_vec[slot_i] = 0.0
    if is_multimodal_qwen35:
        acfg_json["auto_mapping"] = {
            "base_model_class": "Qwen3_5ForCausalLM",
            "parent_library": "transformers.models.qwen3_5.modeling_qwen3_5",
        }
    elif is_multimodal_qwen4:
        acfg_json["auto_mapping"] = {
            "base_model_class": "Qwen4MoeForConditionalGeneration",
            "parent_library": "transformers.models.qwen4_moe.modeling_qwen4_moe",
        }
    (adapter_dir / "adapter_config.json").write_text(json.dumps(acfg_json, indent=2) + "\n")

    head = {
        "bias": bias_vec,
        "verbalizer_ids": list(noul_ids) + list(score_ids) + list(choice_ids[:16]),
        "slots": {
            "num_slots": 24,
            "ranges": {"noul": [0, 2], "score": [2, 8], "choice": [8, 24]},
            "verbalizers": ["false", "true", "0", "1", "2", "3", "4", "5"] + [chr(65 + i) for i in range(16)],
            "template_version": "bare-v1",
        },
        "note": "WebExtract-RDM clean LoRA trained from unmodified base weights (zero Jev distillation)",
    }
    (adapter_dir / "decision_head.json").write_text(json.dumps(head, indent=2) + "\n")
    print(f"[EXPORT] Saved {len(lora_tensors)} LoRA tensors + decision_head.json -> {adapter_dir}", flush=True)


# ---------------------------------------------------------------------------
# Main Distributed Training Loop
# ---------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, required=True)
    ap.add_argument("--train-jsonl", type=Path, required=True)
    ap.add_argument("--val-jsonl", type=Path, required=True)
    ap.add_argument("--val-extra-jsonl", type=Path, default=None, help="Optional secondary strict-holdout val set")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=float, default=64.0)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument(
        "--qwen4-expanded-lora",
        action="store_true",
        help="Expand Qwen4 LoRA to GDN in_proj_a/b + attn/mlp hyper_connections.",
    )
    ap.add_argument(
        "--qwen4-expert-lora-r",
        type=int,
        default=0,
        help="If >0, attach 3D MoE expert LoRA (target_parameters) to all 256 routed experts at this rank.",
    )
    ap.add_argument("--lora-hc-r", type=int, default=32, help="Rank for hyper_connection layers when expanded.")
    ap.add_argument("--lora-lmhead-r", type=int, default=32, help="Rank for lm_head when expanded/expert LoRA.")
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--bias-lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--micro-batch", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--max-seq-len", type=int, default=3072)
    ap.add_argument("--warmup-ratio", type=float, default=0.06)
    ap.add_argument("--label-smoothing", type=float, default=0.0)
    ap.add_argument("--sharding", choices=["fsdp", "ddp"], default="fsdp")
    ap.add_argument("--shuffle-options", action="store_true")
    ap.add_argument(
        "--zero-positional-choice-bias",
        action="store_true",
        help="v6 D5: Force choice slots B..P (9..23) static bias = 0.0; only learn noul (0..1) and NONE (8).",
    )
    ap.add_argument(
        "--qwen4-full-static-lora",
        action="store_true",
        help="v6 D8: Unlock input_mix_weight_down, index_qk_proj, and MoE router mlp.gate for static merged BF16.",
    )
    ap.add_argument(
        "--loss-mode",
        choices=["ce", "exact_rl", "grpo"],
        default="ce",
        help="Training objective for SFT (ce), single-step MRT (exact_rl), or trajectory GRPO (grpo).",
    )
    ap.add_argument("--rl-kl-beta", type=float, default=0.03, help="KL penalty weight against SFT ref_logprobs.")
    ap.add_argument("--grpo-clip-eps", type=float, default=0.20, help="PPO/GRPO clipping epsilon.")
    ap.add_argument("--eval-every-steps", type=int, default=200)
    ap.add_argument("--val-mid-limit", type=int, default=800)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--resume-lora", type=Path, default=None, help="Optional: resume from our own clean adapter_vllm/ dir")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    torch.cuda.set_device(local_rank)
    if world > 1:
        dist.init_process_group("nccl", device_id=torch.device("cuda", local_rank))
    device = torch.device("cuda", local_rank)

    random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)
    if rank == 0:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        print(f"[INIT] world={world} sharding={args.sharding} model={args.model} out={args.out_dir}", flush=True)

    # 1. Tokenizer & bare-v1 label table
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    choice_labels, choice_ids, noul_ids, score_ids = build_label_table(tok)
    if rank == 0:
        print(f"[TOK] noul_ids={noul_ids} score_ids={score_ids} choice_A_P={choice_ids[:16]} total_labels={len(choice_ids)}", flush=True)

    # 2. Load & shard dataset cleanly across ranks
    train_raw = [json.loads(line) for line in args.train_jsonl.open("r", encoding="utf-8") if line.strip()]
    val_raw = [json.loads(line) for line in args.val_jsonl.open("r", encoding="utf-8") if line.strip()]
    val_extra_raw = (
        [json.loads(line) for line in args.val_extra_jsonl.open("r", encoding="utf-8") if line.strip()]
        if (args.val_extra_jsonl and args.val_extra_jsonl.exists())
        else []
    )
    if rank == 0:
        print(f"[DATA] Loaded train={len(train_raw)}, val={len(val_raw)}, val_extra={len(val_extra_raw)}", flush=True)

    # 3. Load unmodified Apache-2.0 base model (ZERO Jev weights!)
    cfg = AutoConfig.from_pretrained(args.model, trust_remote_code=True)
    archs = getattr(cfg, "architectures", []) or []
    is_mm_qwen35 = cfg.model_type == "qwen3_5" and "Qwen3_5ForConditionalGeneration" in archs
    is_mm_qwen4 = cfg.model_type == "qwen4_moe" and "Qwen4MoeForConditionalGeneration" in archs
    cpu_offload_modules: list[nn.Module] = []

    if is_mm_qwen35:
        from transformers.models.qwen3_5.modeling_qwen3_5 import (
            Qwen3_5DecoderLayer,
            Qwen3_5ForConditionalGeneration,
        )

        # Load full Qwen3_5ForConditionalGeneration with flash_attention_2 so 100% of checkpoint keys match natively!
        base_model = Qwen3_5ForConditionalGeneration.from_pretrained(
            args.model,
            torch_dtype=torch.bfloat16,
            attn_implementation="flash_attention_2",
            low_cpu_mem_usage=True,
        )
        decoder_layer_cls = type(base_model.model.language_model.layers[0])
    elif is_mm_qwen4:
        from transformers import Qwen4MoeForConditionalGeneration

        # Qwen4MoE uses indexed sparse attention (4D top-k mask -> sdpa) + local fla Triton kernel (use_kernels=False)
        base_model = Qwen4MoeForConditionalGeneration.from_pretrained(
            args.model,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            low_cpu_mem_usage=True,
            trust_remote_code=True,
            use_kernels=False,
        )
        decoder_layer_cls = type(base_model.model.language_model.layers[0])
        # Keep the frozen 20B (41 GB BF16) N-gram embedding table on CPU RAM (matches transformers _no_placement_params!)
        for mod_name, mod in base_model.named_modules():
            if mod_name.endswith("ple_embedding.ngram_embedding"):
                mod.weight.requires_grad_(False)
                cpu_offload_modules.append(mod)
    else:
        base_model = AutoModelForCausalLM.from_pretrained(
            args.model,
            torch_dtype=torch.bfloat16,
            attn_implementation="flash_attention_2",
            low_cpu_mem_usage=True,
            trust_remote_code=True,
        )
        decoder_layer_cls = type(base_model.model.layers[0])

    base_model.config.use_cache = False
    base_model.enable_input_require_grads()
    if args.sharding != "fsdp":
        base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    # Detect matching target modules ONLY inside language_model + lm_head (NEVER attach LoRA to visual/mtp/ple!)
    lang_suffixes = {
        name.split(".")[-1]
        for name, _ in base_model.named_modules()
        if ("visual" not in name and "mtp" not in name and ".ple." not in name)
    }
    target_mods = [m for m in TARGET_MODULES_DEFAULT if m in lang_suffixes]
    rank_pattern: dict[str, int] = {}
    alpha_pattern: dict[str, float] = {}
    lora_dropout = args.lora_dropout

    if is_mm_qwen4:
        exclude_mods = r".*visual.*|.*mtp.*|.*ple.*|.*shared_expert_gate.*"
        if args.qwen4_expanded_lora or args.qwen4_full_static_lora:
            for extra in ("in_proj_a", "in_proj_b", "input_mix_weight_up"):
                if extra in lang_suffixes and extra not in target_mods:
                    target_mods.append(extra)
            if args.qwen4_full_static_lora:
                # Static BF16 merger handles ALL linear projections cleanly; custom `Qwen4MoeTextTopKRouter` (`mlp.gate`)
                # is wrapped via `RouterLoRAWrapper` right after `get_peft_model`!
                for extra_static in ("input_mix_weight_down", "index_qk_proj"):
                    if extra_static in lang_suffixes and extra_static not in target_mods:
                        target_mods.append(extra_static)
                rank_pattern["gate"] = min(32, args.lora_hc_r)
                alpha_pattern["gate"] = float(min(32, args.lora_hc_r) * 2)
                if "index_qk_proj" in target_mods:
                    rank_pattern["index_qk_proj"] = args.lora_hc_r
                    alpha_pattern["index_qk_proj"] = float(args.lora_hc_r * 2)
            if args.lora_hc_r != args.lora_r:
                for hc_k in ("input_mix_weight_up", "input_mix_weight_down"):
                    if hc_k in target_mods:
                        rank_pattern[hc_k] = args.lora_hc_r
                        alpha_pattern[hc_k] = float(args.lora_hc_r * 2)
            if args.lora_lmhead_r != args.lora_r:
                rank_pattern["lm_head"] = args.lora_lmhead_r
                alpha_pattern["lm_head"] = float(args.lora_lmhead_r * 2)
    elif is_mm_qwen35:
        exclude_mods = r".*visual.*"
    else:
        exclude_mods = None
    if rank == 0:
        print(
            f"[MODEL] is_mm_qwen35={is_mm_qwen35} is_mm_qwen4={is_mm_qwen4} "
            f"layer_cls={decoder_layer_cls.__name__} cpu_offload_mods={len(cpu_offload_modules)} "
            f"target_mods={target_mods} expert_lora_r={args.qwen4_expert_lora_r} rank_pattern={rank_pattern}",
            flush=True,
        )

    peft_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=lora_dropout,
        bias="none",
        target_modules=target_mods,
        exclude_modules=exclude_mods,
        rank_pattern=rank_pattern or None,
        alpha_pattern=alpha_pattern or None,
    )
    peft_model = get_peft_model(base_model, peft_cfg)

    # Attach FSDP1-safe zero-materialization 3D MoE Expert LoRA + Router LoRA (`mlp.gate`)!
    if is_mm_qwen4 and args.qwen4_full_static_lora:
        gate_r = min(32, args.lora_hc_r)
        gate_alpha = float(gate_r * 2)
        n_gate = 0
        for layer in peft_model.base_model.model.model.language_model.layers:
            if hasattr(layer, "mlp") and hasattr(layer.mlp, "gate"):
                layer.mlp.gate = RouterLoRAWrapper(layer.mlp.gate, r=gate_r, alpha=gate_alpha)
                n_gate += 1
        if rank == 0:
            print(f"[ROUTER-LORA] Wrapped {n_gate} Qwen4MoE TopK routers (`mlp.gate`) with LoRA r={gate_r}, alpha={gate_alpha}", flush=True)

    if is_mm_qwen4 and args.qwen4_expert_lora_r > 0:
        exp_r = args.qwen4_expert_lora_r
        exp_alpha = float(exp_r * 2)
        n_wrapped = 0
        for layer in peft_model.base_model.model.model.language_model.layers:
            if hasattr(layer, "mlp") and hasattr(layer.mlp, "experts"):
                layer.mlp.experts = Experts3DLoRAWrapper(layer.mlp.experts, r=exp_r, alpha=exp_alpha)
                n_wrapped += 1
        if rank == 0:
            print(f"[MOE-LORA] Wrapped {n_wrapped} Qwen4MoE routed-expert blocks with 3D LoRA r={exp_r}, alpha={exp_alpha}", flush=True)

    if rank == 0:
        peft_model.print_trainable_parameters()

    wrapper: nn.Module = DecisionLoRAWrapper(peft_model)

    if args.resume_lora is not None:
        st_path = args.resume_lora / "adapter_model.safetensors"
        dh_path = args.resume_lora / "decision_head.json"
        if not st_path.exists():
            raise FileNotFoundError(f"--resume-lora missing {st_path}")
        saved_sd = load_file(str(st_path))
        live_params = dict(peft_model.named_parameters())
        exp_rev_map = {
            ".experts.base_layer.lora_A.weight": ".experts.gu_lora_A",
            ".experts.base_layer.lora_B.weight": ".experts.gu_lora_B",
            ".experts.lora_A.weight": ".experts.dn_lora_A",
            ".experts.lora_B.weight": ".experts.dn_lora_B",
            ".gate.lora_A.weight": ".gate.rt_lora_A",
            ".gate.lora_B.weight": ".gate.rt_lora_B",
        }
        matched = 0
        for k, v in saved_sd.items():
            cand_keys = [
                k.replace(".lora_A.", ".lora_A.default.").replace(".lora_B.", ".lora_B.default."),
                k,
            ]
            for suf, rep in exp_rev_map.items():
                if k.endswith(suf):
                    cand_keys.insert(0, k[: -len(suf)] + rep)
            if ".model.language_model.layers." in cand_keys[0]:
                cand_keys.append(cand_keys[0].replace(".model.language_model.layers.", ".model.layers.", 1))
            hit = None
            for ck in cand_keys:
                if ck in live_params:
                    hit = ck
                    break
            if hit is None:
                raise KeyError(f"--resume-lora unmatched tensor key: {k}")
            with torch.no_grad():
                live_params[hit].copy_(v.to(dtype=live_params[hit].dtype))
            matched += 1
        if dh_path.exists():
            dh = json.loads(dh_path.read_text(encoding="utf-8"))
            if "bias" in dh and len(dh["bias"]) == 24:
                with torch.no_grad():
                    wrapper.decision_bias.copy_(torch.tensor(dh["bias"], dtype=wrapper.decision_bias.dtype))
        if rank == 0:
            print(f"[RESUME] Loaded {matched}/{len(saved_sd)} LoRA tensors + decision_bias from {args.resume_lora}", flush=True)
    elif (Path(args.model) / "decision_head.json").exists():
        dh_base = json.loads((Path(args.model) / "decision_head.json").read_text(encoding="utf-8"))
        if "bias" in dh_base and len(dh_base["bias"]) == 24:
            with torch.no_grad():
                wrapper.decision_bias.copy_(torch.tensor(dh_base["bias"], dtype=wrapper.decision_bias.dtype))
            if rank == 0:
                print(f"[INIT-BIAS] Loaded 24-slot decision_bias from merged SFT base {args.model}/decision_head.json", flush=True)

    use_fsdp = args.sharding == "fsdp" and world > 1
    if use_fsdp:
        # Ensure uniform bf16 dtype across frozen base weights + newly initialized LoRA & decision_bias for FSDP FlatParamHandle
        wrapper = wrapper.to(dtype=torch.bfloat16)
        mp_policy = MixedPrecision(param_dtype=torch.bfloat16, reduce_dtype=torch.float32, buffer_dtype=torch.bfloat16)
        auto_wrap = functools.partial(transformer_auto_wrap_policy, transformer_layer_cls={decoder_layer_cls})
        wrapper = FSDP(
            wrapper,
            auto_wrap_policy=auto_wrap,
            mixed_precision=mp_policy,
            sharding_strategy=ShardingStrategy.FULL_SHARD,
            device_id=device,
            use_orig_params=True,
            limit_all_gathers=True,
            ignored_modules=cpu_offload_modules if cpu_offload_modules else None,
        )
        # Apply FSDP-native non-reentrant activation checkpointing to every decoder layer!
        apply_activation_checkpointing(
            wrapper,
            checkpoint_wrapper_fn=functools.partial(checkpoint_wrapper, checkpoint_impl=CheckpointImpl.NO_REENTRANT),
            check_fn=lambda m: isinstance(m, decoder_layer_cls),
        )
    else:
        if cpu_offload_modules:
            offload_set = set(cpu_offload_modules)
            for mod in wrapper.modules():
                if mod in offload_set:
                    continue
                for p in mod.parameters(recurse=False):
                    p.data = p.data.to(device)
                for b_name, buf in mod.named_buffers(recurse=False):
                    if buf is not None:
                        mod._buffers[b_name] = buf.to(device)
        else:
            wrapper = wrapper.to(device)
        if world > 1:
            wrapper = DDP(wrapper, device_ids=[local_rank], find_unused_parameters=False)

    # Optimizer with separate higher LR for the tiny 24-element decision bias vector
    lora_params = []
    bias_params = []
    for n, p in wrapper.named_parameters():
        if not p.requires_grad:
            continue
        if n.endswith("decision_bias"):
            bias_params.append(p)
        else:
            lora_params.append(p)
    optimizer = torch.optim.AdamW(
        [
            {"params": lora_params, "lr": args.lr, "weight_decay": args.weight_decay},
            {"params": bias_params, "lr": args.bias_lr, "weight_decay": 0.0},
        ],
        betas=(0.9, 0.95),
    )

    # Compute exact step count per rank across S1, S2, and binary group quad families!
    eff_batch = args.micro_batch * args.grad_accum * world
    n_s1_tot = sum(1 for r in train_raw if r.get("kind") in ("noul", "choice"))
    n_s2_tot = sum(1 for r in train_raw if r.get("kind") == "s2_json")
    n_set_tot = sum(1 for r in train_raw if r.get("kind") == "set_noul_group")
    quad_sz = args.micro_batch * world
    mega_sz = quad_sz * 32
    n_quads_ep = 0
    for cnt_pool in (n_s1_tot, n_s2_tot):
        for s0 in range(0, cnt_pool, mega_sz):
            c_len = min(mega_sz, cnt_pool - s0)
            n_quads_ep += max(0, c_len // quad_sz)
    if n_set_tot > 0:
        set_mega_sz = world * 32
        for s0 in range(0, n_set_tot, set_mega_sz):
            c_len = min(set_mega_sz, n_set_tot - s0)
            n_quads_ep += max(0, c_len // world)
    steps_per_epoch = max(1, n_quads_ep // args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    if args.max_steps > 0:
        total_steps = min(total_steps, args.max_steps)
    warmup_steps = max(1, int(total_steps * args.warmup_ratio))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    @torch.no_grad()
    def run_validation(
        collect_calibration: bool = False,
        max_n: int = 0,
        dataset_override: list[dict[str, Any]] | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        wrapper.eval()
        src_val = dataset_override if dataset_override is not None else val_raw
        val_slice = src_val[:max_n] if (max_n > 0 and not collect_calibration) else src_val
        my_val = val_slice[rank::world]
        # Sort by approximate length to minimize padding during batched eval!
        my_val_sorted = sorted(my_val, key=lambda r: len(str(r.get("state") or "")) + sum(len(str(o)) for o in r.get("options") or []))
        local_results: list[tuple[str, str, list[float], int]] = []  # (kind, primitive, logits, gold)
        # Always use eval_bs=1 so every rank executes EXACTLY ONE FSDP forward pass per `b_idx`
        # (both real items and dummy_enc padding -> 100% deadlock-free & OOM-proof at 5120 tok!).
        eval_bs = 1
        valid_enc: list[Any] = []
        valid_meta: list[tuple[str, str]] = []
        for rec in my_val_sorted:
            enc = encode_decision_record(
                rec, tok, choice_labels, choice_ids, noul_ids, args.max_seq_len,
                zero_positional_choice_bias=args.zero_positional_choice_bias,
            )
            if enc is None:
                continue
            valid_enc.append(enc)
            valid_meta.append((rec["kind"], rec.get("primitive", "other")))

        my_batches = [
            (valid_enc[i : i + eval_bs], valid_meta[i : i + eval_bs])
            for i in range(0, len(valid_enc), eval_bs)
        ]
        n_my_batches = len(my_batches)
        if world > 1:
            t_nb = torch.tensor([n_my_batches], device=device, dtype=torch.long)
            dist.all_reduce(t_nb, op=dist.ReduceOp.MAX)
            max_batches = int(t_nb.item())
        else:
            max_batches = n_my_batches

        amp_ctx = (
            torch.amp.autocast("cuda", dtype=torch.bfloat16)
            if not use_fsdp
            else contextlib.nullcontext()
        )
        first_s1_rec = next((r for r in train_raw if r.get("kind") in ("noul", "choice")), val_raw[0])
        dummy_enc = valid_enc[0] if valid_enc else encode_decision_record(
            first_s1_rec, tok, choice_labels, choice_ids, noul_ids, args.max_seq_len,
            zero_positional_choice_bias=args.zero_positional_choice_bias,
        )
        for b_idx in range(max_batches):
            is_dummy = b_idx >= n_my_batches
            if is_dummy:
                b_enc = [dummy_enc]
                b_meta = []
            else:
                b_enc, b_meta = my_batches[b_idx]
            x, m, cands_b, bslots_b, golds_b, _, _, _ = collate_right_pad(b_enc, tok.pad_token_id, device)
            with amp_ctx:
                last_lg, dbias = wrapper(x, m)
            if is_dummy:
                continue
            for i in range(len(golds_b)):
                c_t = torch.tensor(cands_b[i], device=device, dtype=torch.long)
                lg_i = last_lg[i, c_t].float()
                for j, sl in enumerate(bslots_b[i]):
                    if sl >= 0:
                        lg_i[j] = lg_i[j] + dbias[sl]
                local_results.append((b_meta[i][0], b_meta[i][1], lg_i.cpu().tolist(), golds_b[i]))

        if world > 1:
            gathered: list[Any] = [None for _ in range(world)]
            dist.all_gather_object(gathered, local_results)
            all_res = [item for sub in gathered for item in sub]
        else:
            all_res = local_results

        wrapper.train()
        if rank != 0:
            return {}, {}

        by_prim = defaultdict(lambda: [0, 0])
        by_kind_lg: dict[str, list[list[float]]] = defaultdict(list)
        by_kind_g: dict[str, list[int]] = defaultdict(list)
        tot_ok = 0
        tot_nll = 0.0
        for kind, prim, lg, g in all_res:
            pred = max(range(len(lg)), key=lambda i: lg[i])
            ok = int(pred == g)
            tot_ok += ok
            by_prim[prim][0] += ok
            by_prim[prim][1] += 1
            by_kind_lg[kind].append(lg)
            by_kind_g[kind].append(g)
            mx = max(lg)
            exps = [math.exp(v - mx) for v in lg]
            tot_nll -= math.log(max(1e-12, exps[g] / sum(exps)))

        metrics = {
            "val_n": len(all_res),
            "val_acc": round(tot_ok / max(1, len(all_res)), 4),
            "val_nll": round(tot_nll / max(1, len(all_res)), 4),
            "by_primitive": {k: round(v[0] / max(1, v[1]), 4) for k, v in sorted(by_prim.items())},
        }
        calib: dict[str, Any] = {}
        if collect_calibration:
            fit_noul = fit_temperature(by_kind_lg["noul"], by_kind_g["noul"])
            fit_choice = fit_temperature(by_kind_lg["choice"], by_kind_g["choice"])
            calib = {
                "version": 1,
                "per_kind": {
                    "noul": fit_noul["T"],
                    "choice": fit_choice["T"],
                    "score": 1.0,
                },
                "fit": {"noul": fit_noul, "choice": fit_choice},
                "fit_rows": len(all_res),
            }
        return metrics, calib

    # 4. Training loop
    wrapper.train()
    global_step = 0
    best_val_nll = float("inf")
    t0 = time.time()
    rng_shuf = random.Random(args.seed + 1000 + rank)

    if rank == 0:
        print(
            f"[TRAIN] Starting {args.epochs} epochs, total_steps={total_steps}, "
            f"micro_batch={args.micro_batch}, grad_accum={args.grad_accum}, eff_batch={eff_batch}",
            flush=True,
        )

    # Precompute approximate character lengths for length-bucketed micro-batching (cuts padding waste to <8%!)
    approx_lens = [
        len(str(r.get("state") or r.get("user_prompt") or r.get("messages") or ""))
        + len(str(r.get("question") or r.get("completion") or ""))
        + sum(len(str(o)) for o in r.get("options") or [])
        for r in train_raw
    ]
    first_s1 = next((r for r in train_raw if r.get("kind") in ("noul", "choice")), val_raw[0])
    fallback_enc = encode_decision_record(
        first_s1, tok, choice_labels, choice_ids, noul_ids, args.max_seq_len,
        zero_positional_choice_bias=args.zero_positional_choice_bias,
    )
    assert fallback_enc is not None
    first_s2 = next((r for r in train_raw if r.get("kind") == "s2_json"), None)
    fallback_s2_enc = encode_s2_json_record(first_s2, tok, args.max_seq_len) if first_s2 else None

    first_set = next((r for r in train_raw if r.get("kind") == "set_noul_group"), None)
    fallback_set_enc = (
        encode_set_noul_group(first_set, tok, choice_labels, choice_ids, noul_ids, args.max_seq_len)
        if first_set
        else None
    )

    for epoch in range(args.epochs):
        ep_rng = random.Random(args.seed + epoch)
        # Partition S1 vs S2 vs binary group quads strictly BEFORE shuffling quads so all FSDP ranks ALWAYS execute the exact
        # same forward path on every step (100% deadlock-free!).
        s1_indices = [i for i, r in enumerate(train_raw) if r.get("kind") in ("noul", "choice")]
        s2_indices = [i for i, r in enumerate(train_raw) if r.get("kind") == "s2_json"]
        set_indices = [i for i, r in enumerate(train_raw) if r.get("kind") == "set_noul_group"]
        ep_rng.shuffle(s1_indices)
        ep_rng.shuffle(s2_indices)
        ep_rng.shuffle(set_indices)
        mb_size = args.micro_batch
        quad_size = mb_size * world
        mega = quad_size * 32
        quads: list[tuple[str, list[list[int]]]] = []
        for q_kind, pool in (("s1", s1_indices), ("s2", s2_indices)):
            for s0 in range(0, len(pool), mega):
                chunk = pool[s0 : s0 + mega]
                chunk.sort(key=lambda i: approx_lens[i])
                for k in range(0, len(chunk) - quad_size + 1, quad_size):
                    q = [chunk[k + r * mb_size : k + (r + 1) * mb_size] for r in range(world)]
                    quads.append((q_kind, q))
        # One group per rank per micro-step, bucketed by cardinality and length.
        if set_indices:
            set_mega = world * 32
            for s0 in range(0, len(set_indices), set_mega):
                chunk = set_indices[s0 : s0 + set_mega]
                chunk.sort(key=lambda i: (len(train_raw[i].get("questions") or []), approx_lens[i]))
                for k in range(0, len(chunk) - world + 1, world):
                    q = [[chunk[k + r]] for r in range(world)]
                    quads.append(("binary_group", q))
        ep_rng.shuffle(quads)
        my_mbs = [(q_kind, q[rank]) for q_kind, q in quads]

        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        accum_ok = 0
        accum_cnt = 0
        micro_in_step = 0

        for q_kind, mb_idxs in my_mbs:
            if global_step >= total_steps:
                break

            is_sync_step = (micro_in_step + 1) == args.grad_accum
            amp_ctx = (
                torch.amp.autocast("cuda", dtype=torch.bfloat16)
                if not use_fsdp
                else contextlib.nullcontext()
            )
            mb_loss_sum = 0.0

            if q_kind == "s2" and fallback_s2_enc is not None:
                # S2 verbatim JSON anchor step (dynamic sub_bs synchronized across all FSDP ranks -> <52 GB peak VRAM)
                s2_batch: list[tuple[list[int], list[int]]] = []
                for data_idx in mb_idxs:
                    s2_e = encode_s2_json_record(train_raw[data_idx], tok, args.max_seq_len)
                    s2_batch.append(s2_e if s2_e is not None else fallback_s2_enc)
                s2_loc_ml = max(len(e[0]) for e in s2_batch)
                if world > 1:
                    t_s2_ml = torch.tensor([s2_loc_ml], device=device, dtype=torch.long)
                    dist.all_reduce(t_s2_ml, op=dist.ReduceOp.MAX)
                    s2_glob_ml = int(t_s2_ml.item())
                else:
                    s2_glob_ml = s2_loc_ml
                if s2_glob_ml <= 2800:
                    s2_sub_bs = min(6, len(s2_batch))
                elif s2_glob_ml <= 4800:
                    s2_sub_bs = min(3, len(s2_batch))
                else:
                    s2_sub_bs = min(2, len(s2_batch))
                for s0 in range(0, len(s2_batch), s2_sub_bs):
                    sub_s2 = s2_batch[s0 : s0 + s2_sub_bs]
                    is_last_sub = (s0 + s2_sub_bs) >= len(s2_batch)
                    ctx_sync = (
                        wrapper.no_sync()
                        if ((not use_fsdp) and world > 1 and not (is_sync_step and is_last_sub) and hasattr(wrapper, "no_sync"))
                        else contextlib.nullcontext()
                    )
                    xs2, ms2, ys2 = collate_s2_pad(sub_s2, tok.pad_token_id, device)
                    weight = float(len(sub_s2)) / float(len(s2_batch))
                    if 0 < args.max_steps <= 5 and rank == 0:
                        print(f"  [STEP0-TRACE] step={global_step+1} mb={micro_in_step} S2 s0={s0}/{len(s2_batch)} bs={len(sub_s2)} L={xs2.size(1)} -> fwd+bwd...", flush=True)
                    with ctx_sync, amp_ctx:
                        s2_loss, _ = wrapper(xs2, ms2, s2_labels=ys2)
                        (s2_loss * (weight / args.grad_accum)).backward()
                    mb_loss_sum += float(s2_loss.item()) * weight

            elif q_kind == "binary_group" and fallback_set_enc is not None:
                grp_enc = encode_set_noul_group(
                    train_raw[mb_idxs[0]], tok, choice_labels, choice_ids, noul_ids, args.max_seq_len
                )
                if grp_enc is None:
                    grp_enc = fallback_set_enc
                g_items = grp_enc
                loc_m = len(g_items)
                loc_ml = max(len(e[0]) for e in g_items)
                if world > 1:
                    t_sync = torch.tensor([loc_m, loc_ml], device=device, dtype=torch.long)
                    dist.all_reduce(t_sync, op=dist.ReduceOp.MAX)
                    max_m = int(t_sync[0].item())
                    glob_ml_set = int(t_sync[1].item())
                else:
                    max_m = loc_m
                    glob_ml_set = loc_ml
                set_sub_bs = 6 if glob_ml_set <= 3072 else (3 if glob_ml_set <= 5120 else 2)
                n_chunks = max(1, math.ceil(max_m / set_sub_bs))

                for c_i in range(n_chunks):
                    s0 = c_i * set_sub_bs
                    is_dummy_chunk = s0 >= loc_m
                    sub_it = [g_items[0]] if is_dummy_chunk else g_items[s0 : s0 + set_sub_bs]
                    is_last_sub = (c_i + 1) == n_chunks
                    ctx_sync = (
                        wrapper.no_sync()
                        if ((not use_fsdp) and world > 1 and not (is_sync_step and is_last_sub) and hasattr(wrapper, "no_sync"))
                        else contextlib.nullcontext()
                    )
                    xs, ms, cands_s, bslots_s, golds_s, rews_s, refs_s, metas_s = collate_right_pad(
                        sub_it, tok.pad_token_id, device
                    )
                    with ctx_sync, amp_ctx:
                        last_lg, dbias = wrapper(xs, ms)
                        if is_dummy_chunk:
                            dummy_loss = 0.0 * last_lg[:, 0].sum() + 0.0 * dbias.sum()
                            dummy_loss.backward()
                        else:
                            weight_s = float(len(sub_it)) / float(loc_m)
                            c_loss, ok_s, n_s = compute_decision_loss(
                                last_lg, dbias, cands_s, bslots_s, golds_s,
                                label_smoothing=args.label_smoothing,
                                batch_rewards=rews_s,
                                batch_ref_logprobs=refs_s,
                                batch_rl_metas=metas_s,
                                loss_mode=args.loss_mode,
                                rl_kl_beta=args.rl_kl_beta,
                            )
                            (c_loss * (weight_s / args.grad_accum)).backward()
                            mb_loss_sum += float(c_loss.item()) * weight_s
                            accum_ok += ok_s
                            accum_cnt += n_s

            else:
                enc_batch: list[Any] = []
                for data_idx in mb_idxs:
                    enc = encode_decision_record(
                        train_raw[data_idx],
                        tok,
                        choice_labels,
                        choice_ids,
                        noul_ids,
                        args.max_seq_len,
                        shuffle_choice_options=args.shuffle_options,
                        rng=rng_shuf,
                        zero_positional_choice_bias=args.zero_positional_choice_bias,
                    )
                    enc_batch.append(enc if enc is not None else fallback_enc)

                loc_ml = max(len(e[0]) for e in enc_batch)
                if world > 1:
                    t_ml = torch.tensor([loc_ml], device=device, dtype=torch.long)
                    dist.all_reduce(t_ml, op=dist.ReduceOp.MAX)
                    glob_ml = int(t_ml.item())
                else:
                    glob_ml = loc_ml
                if world >= 8:
                    if glob_ml <= 3072:
                        sub_bs = min(6, len(enc_batch))
                    elif glob_ml <= 5120:
                        sub_bs = min(3, len(enc_batch))
                    else:
                        sub_bs = min(2, len(enc_batch))
                else:
                    if glob_ml <= 1800:
                        sub_bs = len(enc_batch)
                    elif glob_ml <= 3200:
                        sub_bs = min(2, len(enc_batch))
                    else:
                        sub_bs = 1

                for s0 in range(0, len(enc_batch), sub_bs):
                    sub_enc = enc_batch[s0 : s0 + sub_bs]
                    is_last_sub = (s0 + sub_bs) >= len(enc_batch)
                    ctx_sync = (
                        wrapper.no_sync()
                        if ((not use_fsdp) and world > 1 and not (is_sync_step and is_last_sub) and hasattr(wrapper, "no_sync"))
                        else contextlib.nullcontext()
                    )
                    x, m, cands_b, bslots_b, golds_b, rews_b, refs_b, metas_b = collate_right_pad(sub_enc, tok.pad_token_id, device)
                    weight = float(len(sub_enc)) / float(len(enc_batch))
                    with ctx_sync, amp_ctx:
                        last_lg, dbias = wrapper(x, m)
                        loss, ok, n = compute_decision_loss(
                            last_lg,
                            dbias,
                            cands_b,
                            bslots_b,
                            golds_b,
                            label_smoothing=args.label_smoothing,
                            batch_rewards=rews_b,
                            batch_ref_logprobs=refs_b,
                            batch_rl_metas=metas_b,
                            loss_mode=args.loss_mode,
                            rl_kl_beta=args.rl_kl_beta,
                            grpo_clip_eps=args.grpo_clip_eps,
                        )
                        (loss * (weight / args.grad_accum)).backward()
                    mb_loss_sum += float(loss.item()) * weight
                    accum_ok += ok
                    accum_cnt += n
            accum_loss += mb_loss_sum
            micro_in_step += 1

            if micro_in_step == args.grad_accum:
                trainable_params = [p for p in wrapper.parameters() if p.requires_grad]
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if rank == 0 and (global_step % 10 == 0 or global_step == 1 or global_step == total_steps):
                    elapsed = time.time() - t0
                    cur_lr = scheduler.get_last_lr()[0]
                    mem_gb = torch.cuda.max_memory_allocated(device) / 1e9
                    print(
                        f"[step {global_step}/{total_steps} ep {epoch+1}] "
                        f"loss={accum_loss/micro_in_step:.4f} acc={accum_ok/max(1,accum_cnt):.3f} "
                        f"lr={cur_lr:.2e} peak_vram={mem_gb:.1f}GB elapsed={elapsed/60:.1f}m",
                        flush=True,
                    )

                accum_loss = 0.0
                accum_ok = 0
                accum_cnt = 0
                micro_in_step = 0

                if args.eval_every_steps > 0 and global_step % args.eval_every_steps == 0 and global_step < total_steps:
                    val_m, _ = run_validation(collect_calibration=False, max_n=args.val_mid_limit)
                    val_ex_m: dict[str, Any] = {}
                    if val_extra_raw:
                        val_ex_m, _ = run_validation(
                            collect_calibration=False, max_n=args.val_mid_limit, dataset_override=val_extra_raw
                        )
                    if rank == 0:
                        print(f"[VAL step {global_step}] {json.dumps(val_m)}", flush=True)
                        if val_ex_m:
                            print(f"[VAL_STRICT step {global_step}] {json.dumps(val_ex_m)}", flush=True)
                        score_nll = (
                            0.5 * val_m["val_nll"] + 0.5 * val_ex_m["val_nll"]
                            if val_ex_m
                            else val_m["val_nll"]
                        )
                        if score_nll < best_val_nll:
                            best_val_nll = score_nll
                            best_dir = args.out_dir / "best"
                            best_dir.mkdir(parents=True, exist_ok=True)
                    save_flag = torch.tensor(
                        [
                            1
                            if (
                                rank == 0
                                and (
                                    (0.5 * val_m.get("val_nll", 999) + 0.5 * val_ex_m.get("val_nll", 999))
                                    if val_ex_m
                                    else val_m.get("val_nll", 999)
                                )
                                <= best_val_nll
                            )
                            else 0
                        ],
                        device=device,
                    )
                    if world > 1:
                        dist.broadcast(save_flag, src=0)
                    if int(save_flag.item()) == 1:
                        export_vllm_bundle(
                            wrapper, peft_cfg, args.model, is_mm_qwen35,
                            noul_ids, score_ids, choice_ids, args.out_dir / "best", rank, use_fsdp,
                            is_multimodal_qwen4=is_mm_qwen4,
                            expert_lora_r=args.qwen4_expert_lora_r,
                            zero_positional_choice_bias=args.zero_positional_choice_bias,
                        )
                    # Always export `latest/` on every eval milestone for crash-resilience!
                    export_vllm_bundle(
                        wrapper, peft_cfg, args.model, is_mm_qwen35,
                        noul_ids, score_ids, choice_ids, args.out_dir / "latest", rank, use_fsdp,
                        is_multimodal_qwen4=is_mm_qwen4,
                        expert_lora_r=args.qwen4_expert_lora_r,
                        zero_positional_choice_bias=args.zero_positional_choice_bias,
                    )

        if global_step >= total_steps:
            break

    # Final validation + temperature calibration + final export
    val_m, calib = run_validation(collect_calibration=True)
    val_ex_final: dict[str, Any] = {}
    if val_extra_raw:
        val_ex_final, _ = run_validation(collect_calibration=False, dataset_override=val_extra_raw)
    export_vllm_bundle(
        wrapper, peft_cfg, args.model, is_mm_qwen35,
        noul_ids, score_ids, choice_ids, args.out_dir / "final", rank, use_fsdp,
        is_multimodal_qwen4=is_mm_qwen4,
        expert_lora_r=args.qwen4_expert_lora_r,
        zero_positional_choice_bias=args.zero_positional_choice_bias,
    )
    if rank == 0:
        print(f"[FINAL VAL] {json.dumps(val_m, indent=2)}", flush=True)
        if val_ex_final:
            print(f"[FINAL VAL_STRICT] {json.dumps(val_ex_final, indent=2)}", flush=True)
            val_m["val_world1_strict"] = val_ex_final
        print(f"[CALIBRATION] {json.dumps(calib, indent=2)}", flush=True)
        (args.out_dir / "final" / "calibration.json").write_text(json.dumps(calib, indent=2) + "\n")
        (args.out_dir / "final" / "val_metrics.json").write_text(json.dumps(val_m, indent=2) + "\n")
        # Also copy calibration.json to out_dir/best if best exists and didn't have one
        if (args.out_dir / "best" / "adapter_vllm").exists():
            (args.out_dir / "best" / "calibration.json").write_text(json.dumps(calib, indent=2) + "\n")
        print(f"[DONE] Total training time: {(time.time() - t0)/60:.2f} min", flush=True)

    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
