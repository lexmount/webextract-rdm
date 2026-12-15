"""Async dual-system HTTP client for vLLM (System 1 /v1/decide + System 2 /v1/chat/completions).

Features:
  - Multi-replica load balancing with page-key sticky routing (maximizes vLLM prefix cache hit rate!)
  - Concurrency control per replica (respects AutoTrust Qwen3.8 VL LoRA --max-num-seqs 8 invariant)
  - Full latency, token usage, and System 1 / System 2 call telemetry
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from typing import Any

import httpx


@dataclass
class UsageStats:
    s1_calls: int = 0
    s2_calls: int = 0
    s1_prompt_tokens: int = 0
    s1_completion_tokens: int = 0
    s2_prompt_tokens: int = 0
    s2_completion_tokens: int = 0
    s1_seconds: float = 0.0
    s2_seconds: float = 0.0
    errors: int = 0


class DualSystemClient:
    def __init__(
        self,
        endpoints: list[str],
        s2_model: str = "Qwen/Qwen3.8-27B",
        max_inflight_per_endpoint: int = 24,
        timeout: float = 120.0,
        primary_idx: int | None = None,
        s2_endpoints: list[str] | None = None,
    ) -> None:
        self.endpoints = [e.rstrip("/") for e in endpoints]
        env_s2 = [x.strip() for x in os.environ.get("WEBEXTRACT_S2_ENDPOINTS", "").split(",") if x.strip()]
        eff_s2 = [e.rstrip("/") for e in (s2_endpoints or env_s2 or self.endpoints)]
        self.s2_endpoints = eff_s2
        self.s2_model = os.environ.get("WEBEXTRACT_S2_MODEL") or s2_model
        self.primary_idx = primary_idx
        self.sems = [asyncio.Semaphore(max_inflight_per_endpoint) for _ in self.endpoints]
        self.per_endpoint_calls = [0 for _ in self.endpoints]
        self.failovers = 0
        self.clients = [
            httpx.AsyncClient(
                base_url=ep,
                timeout=httpx.Timeout(timeout, connect=10.0),
                limits=httpx.Limits(max_connections=max_inflight_per_endpoint * 2, max_keepalive_connections=max_inflight_per_endpoint * 2),
            )
            for ep in self.endpoints
        ]
        if self.s2_endpoints == self.endpoints:
            self._shared_s2 = True
            self.s2_clients = self.clients
            self.s2_sems = self.sems
        else:
            self._shared_s2 = False
            self.s2_sems = [asyncio.Semaphore(max_inflight_per_endpoint) for _ in self.s2_endpoints]
            self.s2_clients = [
                httpx.AsyncClient(
                    base_url=ep,
                    timeout=httpx.Timeout(timeout, connect=10.0),
                    limits=httpx.Limits(max_connections=max_inflight_per_endpoint * 2, max_keepalive_connections=max_inflight_per_endpoint * 2),
                )
                for ep in self.s2_endpoints
            ]
        self.stats = UsageStats()

    async def close(self) -> None:
        await asyncio.gather(*(c.aclose() for c in self.clients))
        if not self._shared_s2:
            await asyncio.gather(*(c.aclose() for c in self.s2_clients))

    def _replica_index(self, page_key: str) -> int:
        if len(self.endpoints) == 1:
            return 0
        if self.primary_idx is not None:
            return self.primary_idx % len(self.endpoints)
        h = int(hashlib.md5(page_key.encode("utf-8")).hexdigest()[:8], 16)
        return h % len(self.endpoints)

    def _replica_order(self, page_key: str) -> list[int]:
        first = self._replica_index(page_key)
        if len(self.endpoints) == 1:
            return [first]
        return [first] + [i for i in range(len(self.endpoints)) if i != first]

    async def decide(
        self,
        page_key: str,
        *,
        kind: str,
        state: str,
        question: str,
        options: list[str] | None = None,
        strategy: str = "auto",
        thinking: str = "off",
        threshold: float | None = None,
    ) -> dict[str, Any]:
        order = self._replica_order(page_key)
        payload: dict[str, Any] = {
            "kind": kind,
            "state": state,
            "question": question,
            "strategy": strategy,
            "thinking": thinking,
        }
        if options is not None:
            payload["options"] = options
        if threshold is not None:
            payload["threshold"] = threshold

        last_err: Exception | None = None
        for attempt, idx in enumerate(order):
            t0 = time.perf_counter()
            try:
                async with self.sems[idx]:
                    resp = await self.clients[idx].post("/v1/decide", json=payload)
                    dt = time.perf_counter() - t0
                    if resp.status_code in (502, 503, 504) and attempt + 1 < len(order):
                        self.failovers += 1
                        last_err = RuntimeError(f"/v1/decide HTTP {resp.status_code}: {resp.text[:200]}")
                        continue
                    if resp.status_code != 200:
                        self.stats.errors += 1
                        raise RuntimeError(f"/v1/decide HTTP {resp.status_code}: {resp.text[:400]}")
                    data = resp.json()
                self.per_endpoint_calls[idx] += 1
                self.stats.s1_calls += 1
                self.stats.s1_seconds += dt
                u = data.get("usage") or {}
                self.stats.s1_prompt_tokens += int(u.get("prompt_tokens") or 0)
                self.stats.s1_completion_tokens += int(u.get("completion_tokens") or 0)
                return data
            except httpx.TransportError as exc:
                last_err = exc
                if attempt + 1 < len(order):
                    self.failovers += 1
                    continue
                self.stats.errors += 1
                raise RuntimeError(f"/v1/decide transport error: {exc}") from exc
        self.stats.errors += 1
        raise last_err or RuntimeError("/v1/decide failed on all endpoints")

    async def generate_s2(
        self,
        page_key: str,
        *,
        system_prompt: str,
        user_prompt: str,
        json_schema: dict[str, Any] | None = None,
        max_tokens: int = 1024,
        temperature: float = 0.0,
        enable_thinking: bool = False,
    ) -> tuple[str, dict[str, Any]]:
        n_s2 = len(self.s2_clients)
        first_s2 = 0 if n_s2 == 1 else (
            (self.primary_idx % n_s2) if self.primary_idx is not None
            else (int(hashlib.md5(page_key.encode("utf-8")).hexdigest()[:8], 16) % n_s2)
        )
        order = [first_s2] if n_s2 == 1 else [first_s2] + [i for i in range(n_s2) if i != first_s2]
        payload: dict[str, Any] = {
            "model": self.s2_model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "chat_template_kwargs": {"enable_thinking": enable_thinking},
        }
        if json_schema is not None:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "extraction", "schema": json_schema, "strict": True},
            }

        last_err: Exception | None = None
        for attempt, idx in enumerate(order):
            req_payload = dict(payload)
            t0 = time.perf_counter()
            try:
                async with self.s2_sems[idx]:
                    resp = await self.s2_clients[idx].post("/v1/chat/completions", json=req_payload)
                    dt = time.perf_counter() - t0
                    if resp.status_code in (502, 503, 504) and attempt + 1 < len(order):
                        self.failovers += 1
                        last_err = RuntimeError(f"/v1/chat/completions HTTP {resp.status_code}: {resp.text[:200]}")
                        continue
                    if resp.status_code != 200:
                        if resp.status_code == 400 and any(
                            k in resp.text.lower()
                            for k in ("maximum context length", "max_model_len", "too long", "tokens")
                        ):
                            # Context overflow auto-recovery: shrink user prompt & max_tokens and retry once
                            u_msg = req_payload["messages"][-1]["content"]
                            shrink_len = max(4000, int(len(u_msg) * 0.55))
                            req_payload["messages"] = [
                                req_payload["messages"][0],
                                {"role": "user", "content": u_msg[:shrink_len] + "\n...[truncated]\nReturn ONLY valid JSON:"},
                            ]
                            req_payload["max_tokens"] = min(int(req_payload.get("max_tokens", 2048)), 2048)
                            resp = await self.s2_clients[idx].post("/v1/chat/completions", json=req_payload)
                            dt = time.perf_counter() - t0
                        if json_schema is not None and resp.status_code == 400:
                            req_payload["response_format"] = {
                                "type": "json_schema",
                                "json_schema": {"name": "extraction", "schema": json_schema, "strict": False},
                            }
                            resp = await self.s2_clients[idx].post("/v1/chat/completions", json=req_payload)
                            dt = time.perf_counter() - t0
                            if resp.status_code == 400:
                                req_payload.pop("response_format", None)
                                resp = await self.s2_clients[idx].post("/v1/chat/completions", json=req_payload)
                                dt = time.perf_counter() - t0
                        if resp.status_code != 200:
                            self.stats.errors += 1
                            raise RuntimeError(f"/v1/chat/completions HTTP {resp.status_code}: {resp.text[:400]}")
                    data = resp.json()
                if self._shared_s2:
                    self.per_endpoint_calls[idx] += 1
                self.stats.s2_calls += 1
                self.stats.s2_seconds += dt
                u = data.get("usage") or {}
                self.stats.s2_prompt_tokens += int(u.get("prompt_tokens") or 0)
                self.stats.s2_completion_tokens += int(u.get("completion_tokens") or 0)
                content = data["choices"][0]["message"].get("content") or ""
                return content, data
            except httpx.TransportError as exc:
                last_err = exc
                if attempt + 1 < len(order):
                    self.failovers += 1
                    continue
                self.stats.errors += 1
                raise RuntimeError(f"/v1/chat/completions transport error: {exc}") from exc
        self.stats.errors += 1
        raise last_err or RuntimeError("/v1/chat/completions failed on all endpoints")

    def summary(self) -> dict[str, Any]:
        return {
            "s1_calls": self.stats.s1_calls,
            "s2_calls": self.stats.s2_calls,
            "s1_prompt_tokens": self.stats.s1_prompt_tokens,
            "s1_completion_tokens": self.stats.s1_completion_tokens,
            "s2_prompt_tokens": self.stats.s2_prompt_tokens,
            "s2_completion_tokens": self.stats.s2_completion_tokens,
            "s1_seconds": round(self.stats.s1_seconds, 2),
            "s2_seconds": round(self.stats.s2_seconds, 2),
            "errors": self.stats.errors,
            "failovers": self.failovers,
            "per_endpoint_calls": dict(zip(self.endpoints, self.per_endpoint_calls)),
        }
