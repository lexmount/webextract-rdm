#!/usr/bin/env python3
"""Engine-agnostic System-1 `/v1/decide` HTTP Gateway (for SGLang, TensorRT-LLM, LMDeploy, or any OpenAI `/v1/completions` engine).

When AI Infra colleagues optimize inference outside Python-vLLM (e.g., SGLang RadixAttention,
TensorRT-LLM, C++ server, or quantized custom runtime), their engine natively exposes standard
OpenAI `POST /v1/completions` and `POST /v1/chat/completions`, not `POST /v1/decide`.

This zero-vLLM-dependency FastAPI gateway sits directly in front of any `/v1/completions` server,
implements the exact `jev27-bare-v1` 1-token logprob readout + `decision_head.json` bias +
`calibration.json` temperature scaling + >16-option tournament chunking, and forwards
`/v1/chat/completions` & `/health` transparently.

Usage:
  python3 -m webextract.serve_decide_gateway \
    --upstream http://127.0.0.1:8000 \
    --model-dir ./data/models/WebExtract-Jev-Qwen4-35B-A3B-merged \
    --served-model Qwen/Qwen4-35B-A3B \
    --host 0.0.0.0 --port 18504
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import string
import time
from pathlib import Path
from typing import Any, Literal

import httpx
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel
from transformers import AutoTokenizer

PROTOCOL = "jev27-bare-v1"
MAX_OPTIONS = 256


class DecideRequest(BaseModel):
    kind: Literal["noul", "score", "choice"]
    state: str | dict | list
    question: str
    options: list[str] | None = None
    strategy: Literal["auto", "single", "tournament", "permute"] = "auto"
    thinking: Literal["default", "off", "auto", "on"] = "off"
    threshold: float | None = None


def _softmax(z: list[float]) -> list[float]:
    m = max(z)
    e = [math.exp(x - m) for x in z]
    s = sum(e)
    return [x / s for x in e]


def _state_to_text(state: str | dict | list) -> str:
    if isinstance(state, str):
        return state
    if isinstance(state, dict):
        return json.dumps(state, ensure_ascii=False)
    parts = []
    for p in state:
        if isinstance(p, str):
            parts.append(p)
        elif isinstance(p, dict) and p.get("type") == "text":
            parts.append(str(p.get("text", "")))
        else:
            parts.append(json.dumps(p, ensure_ascii=False))
    return "".join(parts)


def create_gateway_app(
    upstream: str,
    model_dir: Path,
    served_model: str,
    top_logprobs: int = 20,
    max_inflight: int = 256,
) -> FastAPI:
    tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    head_path = model_dir / "decision_head.json"
    if not head_path.exists():
        head_path = model_dir / "adapter_vllm" / "decision_head.json"
    head = json.loads(head_path.read_text(encoding="utf-8"))

    calib_path = model_dir / "calibration.json"
    if not calib_path.exists():
        calib_path = model_dir.parent / "calibration.json"
    temps = (
        json.loads(calib_path.read_text(encoding="utf-8"))["per_kind"]
        if calib_path.exists()
        else {"noul": 1.0, "score": 1.0, "choice": 1.0}
    )
    temps.setdefault("score", 1.0)

    labels: list[str] = []
    label_ids: list[int] = []
    id_to_str: dict[int, str] = {}
    for lab in list(string.ascii_uppercase) + [a + b for a in string.ascii_uppercase for b in string.ascii_uppercase]:
        t = tok.encode(lab, add_special_tokens=False)
        if len(t) == 1 and t[0] in tok.encode(f"x\n{lab}) y", add_special_tokens=False):
            labels.append(lab)
            label_ids.append(t[0])
            id_to_str[t[0]] = tok.decode([t[0]])
        if len(labels) == MAX_OPTIONS:
            break

    for tid in head["verbalizer_ids"]:
        id_to_str.setdefault(int(tid), tok.decode([int(tid)]))

    app = FastAPI(title="WebExtract-Jev Engine-Agnostic /v1/decide Gateway")
    state_holder: dict[str, Any] = {"client": None, "sem": asyncio.Semaphore(max_inflight)}

    @app.on_event("startup")
    async def _startup() -> None:
        state_holder["client"] = httpx.AsyncClient(
            base_url=upstream.rstrip("/"),
            timeout=httpx.Timeout(180.0, connect=15.0),
            limits=httpx.Limits(max_connections=max_inflight * 2, max_keepalive_connections=max_inflight),
        )

    @app.on_event("shutdown")
    async def _shutdown() -> None:
        if state_holder["client"] is not None:
            await state_holder["client"].aclose()

    async def _query_logprobs(prompt: str, target_ids: list[int]) -> tuple[dict[int, float], int, int]:
        client: httpx.AsyncClient = state_holder["client"]
        # Try engine-supported allowed_token_ids / logit_bias / standard top-K logprobs
        payload: dict[str, Any] = {
            "model": served_model,
            "prompt": prompt,
            "max_tokens": 1,
            "temperature": 1.0,
            "top_p": 1.0,
            "logprobs": max(top_logprobs, len(target_ids)),
        }
        async with state_holder["sem"]:
            resp = await client.post("/v1/completions", json=payload)
            if resp.status_code == 400 and payload["logprobs"] > 20:
                payload["logprobs"] = 20
                resp = await client.post("/v1/completions", json=payload)
        resp.raise_for_status()
        data = resp.json()
        raw_top: dict[str, float] = (data["choices"][0].get("logprobs") or {}).get("top_logprobs", [{}])[0] or {}
        usage = data.get("usage") or {}
        ptok = int(usage.get("prompt_tokens") or 0)
        ctok = int(usage.get("completion_tokens") or 0)

        out_lp: dict[int, float] = {}
        for k, v in raw_top.items():
            if k.startswith("token_id:"):
                out_lp[int(k.split(":")[-1])] = float(v)
            else:
                # Match decoded token text back to target verbalizer token IDs
                enc = tok.encode(k, add_special_tokens=False)
                if len(enc) == 1:
                    out_lp[enc[0]] = float(v)
                for tid in target_ids:
                    if k == id_to_str.get(tid) or k.strip() == id_to_str.get(tid, "").strip():
                        out_lp.setdefault(tid, float(v))
        return out_lp, ptok, ctok

    async def _s1_pass(kind: str, state_txt: str, question: str, opts: list[str]) -> tuple[list[float], int, int, int]:
        lo, hi = head["slots"]["ranges"][kind]
        if kind == "choice":
            n = len(opts)
            ids = label_ids[:n]
            bias = [head["bias"][lo + i] if lo + i < hi else 0.0 for i in range(n)]
            lines = [f"{labels[i]}) {o}" for i, o in enumerate(opts)]
        else:
            ids = head["verbalizer_ids"][lo:hi]
            bias = head["bias"][lo:hi]
            lines = opts
        prompt = f"[kind] {kind}\n[state] {state_txt}\n[question] {question}\n[options]\n" + "\n".join(lines) + "\n[decision]:"
        lp, pt, ct = await _query_logprobs(prompt, ids)
        T = float(temps[kind])
        probs = _softmax([(max(lp.get(t, -1e9), -1e9) + b) / T for t, b in zip(ids, bias)])
        return probs, pt, ct, 1

    async def _s1_dist(kind: str, state_txt: str, question: str, opts: list[str], strategy: str) -> tuple[list[float], int, int, int]:
        n = len(opts)
        if kind != "choice" or n <= 16 or strategy == "single":
            return await _s1_pass(kind, state_txt, question, opts)
        groups = [list(range(i, min(i + 16, n))) for i in range(0, n, 16)]
        g_res = await asyncio.gather(*(_s1_pass(kind, state_txt, question, [opts[i] for i in g]) for g in groups))
        pt_sum = sum(x[1] for x in g_res)
        ct_sum = sum(x[2] for x in g_res)
        rq_sum = sum(x[3] for x in g_res)
        in_group = {o: p for g, (ps, _, _, _) in zip(groups, g_res) for o, p in zip(g, ps)}
        chosen = [max(g, key=in_group.__getitem__) for g in groups]
        rest = sorted((o for g in groups for o in g if o not in set(chosen)), key=lambda o: (-in_group[o], o))
        fin = sorted(chosen + rest[: max(0, 16 - len(chosen))])
        f_probs, f_pt, f_ct, f_rq = await _s1_pass(kind, state_txt, question, [opts[i] for i in fin])
        pt_sum += f_pt
        ct_sum += f_ct
        rq_sum += f_rq
        final = dict(zip(fin, f_probs))
        group_of = {o: gi for gi, g in enumerate(groups) for o in g}
        share = [0.0] * len(groups)
        cap = [0.0] * len(groups)
        for f in fin:
            share[group_of[f]] += final[f]
            cap[group_of[f]] += in_group[f]
        among = sum(a * b for a, b in zip(share, cap))
        p = [final[o] * among if o in final else share[group_of[o]] * in_group[o] for o in range(n)]
        s = sum(p)
        return [x / s for x in p], pt_sum, ct_sum, rq_sum

    @app.get("/health")
    async def health() -> Response:
        client: httpx.AsyncClient = state_holder["client"]
        r = await client.get("/health")
        return Response(content=r.content, status_code=r.status_code)

    @app.get("/v1/decide/info")
    async def decide_info() -> dict[str, Any]:
        return {
            "protocol": PROTOCOL,
            "gateway": "engine-agnostic-openai-completions",
            "upstream": upstream,
            "model": served_model,
            "max_options": len(labels),
            "temperatures": temps,
        }

    @app.post("/v1/decide")
    async def decide(req: DecideRequest) -> JSONResponse:
        t0 = time.time()
        if req.kind == "choice":
            opts = req.options or []
            if not 2 <= len(opts) <= len(labels):
                return JSONResponse({"error": f"choice needs 2..{len(labels)} options"}, status_code=400)
        else:
            opts = ["false", "true"] if req.kind == "noul" else [str(i) for i in range(6)]
        strategy = "tournament" if (req.strategy == "auto" and len(opts) > 16) else req.strategy
        state_txt = _state_to_text(req.state)
        probs, pt, ct, nreq = await _s1_dist(req.kind, state_txt, req.question, opts, strategy)
        k = max(range(len(probs)), key=probs.__getitem__)
        return JSONResponse({
            "kind": req.kind,
            "effective_kind": req.kind,
            "options": opts,
            "probabilities": probs,
            "choice_index": k,
            "choice": opts[k],
            "protocol": PROTOCOL,
            "model": served_model,
            "usage": {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct},
            "elapsed_seconds": time.time() - t0,
            "num_model_requests": nreq,
        })

    @app.post("/v1/chat/completions")
    async def proxy_chat(raw_req: Request) -> Response:
        client: httpx.AsyncClient = state_holder["client"]
        body = await raw_req.body()
        r = await client.post("/v1/chat/completions", content=body, headers={"content-type": "application/json"})
        return Response(content=r.content, status_code=r.status_code, media_type="application/json")

    return app


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--upstream", required=True, help="Upstream SGLang / TRT-LLM / vLLM URL, e.g. http://127.0.0.1:8000")
    ap.add_argument("--model-dir", type=Path, required=True, help="Merged model dir containing tokenizer + decision_head.json")
    ap.add_argument("--served-model", default="Qwen/Qwen4-35B-A3B")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=18504)
    ap.add_argument("--top-logprobs", type=int, default=20)
    args = ap.parse_args()
    app = create_gateway_app(args.upstream, args.model_dir, args.served_model, args.top_logprobs)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
