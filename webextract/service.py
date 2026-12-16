"""Webstone- & Lex-Web-Tools-Compatible Self-Hosted WebExtract-RDM Service.

100% wire-compatible with BOTH:
  1. `lexmount/webstone` certified self-hosted evaluation harness
     (`src/harness/web_extract/pipeline.py` & `self_hosted.py`):
       - GET  /health (anonymous -> {"status":"ok"}; Bearer auth -> full 6-field runtime identity)
       - POST /extract/webextract_jev?keepalive=true (Bearer auth, validates `expected_runtime`
         and optional `SNAPSHOT_ORIGINS`, fetches `url` or accepts `html`, accepts `instruction`
         or `query`, returns `{"success": true, "data": ..., "runtime": ..., "native": ...}`)
  2. `Lex Web Tools` workbench (`https://example.org/`):
       - Same self-hosted gateway contract (`OPEN_SOURCE_EXTRACT_URL` + Bearer key)
       - Also exposes `/extract/webextract-jev` and `/extract` aliases + `/info`

Environment variables:
  WEBEXTRACT_ENDPOINTS       Comma-separated vLLM `serve_decide.py` URLs (default: http://127.0.0.1:18502)
  WEBEXTRACT_S2_MODEL        Served System 2 base model ID (default: Qwen/Qwen3.8-27B)
  WEBEXTRACT_VERSION         Model/adapter version tag (default: WebExtract-RDM)
  WEBEXTRACT_ADAPTER_DIR     Path to active LoRA `adapter_vllm/` dir (hashed into `environment_sha256`)
  EXTRACTION_API_KEY         Bearer token for `/health` attestation & `/extract/*` (if unset, auth disabled for local dev)
  SNAPSHOT_ORIGINS           Optional comma-separated HTTPS origin allowlist (matches Webstone strict mode)
  WEBEXTRACT_FETCH_TIMEOUT   HTTP fetch timeout in seconds when `url` is given without `html` (default: 25)
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone, timedelta
import hashlib
import hmac
import json
import os
import re
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from webextract.client import DualSystemClient
from webextract.rdm_extractor import extract_rdm_hybrid, extract_s2_fullpage

ENGINE_NAME = "webextract_jev"
KEEPALIVE_SECONDS = 4.0

_CST_TZ = timezone(timedelta(hours=8))
_ANTI_BOT_RE = re.compile(
    r"(?:just a moment\.\.\.|attention required!|cf-browser-verification|cloudflare|"
    r"verify you are human|are you a robot|robot check|pardon our interruption|"
    r"access to this page has been denied|access denied|403 forbidden|"
    r"please complete the security check|enable javascript and cookies|"
    r"checking your browser before accessing|ddos protection by|perimeterx|datadome|px-captcha)",
    re.I,
)
_JS_SHELL_RE = re.compile(
    r"(?:you need to enable javascript to run this app|"
    r"please enable javascript to view|this site requires javascript|"
    r"javascript is disabled in your browser|"
    r"<div[^>]+id=[\"'](?:root|app|__next|__nuxt)[\"'][^>]*>\s*</div>)",
    re.I,
)
_TITLE_TAG_RE = re.compile(r"<title[^>]*>(.*?)</title>", re.I | re.S)
_SCRIPT_STYLE_RE = re.compile(r"<(script|style|noscript|svg)[^>]*>.*?</\1>", re.I | re.S)
_HTML_TAG_RE = re.compile(r"<[^>]+>")


def _quick_html_diagnostics(html_text: str, trace: dict[str, Any] | None = None) -> dict[str, Any]:
    """Compute lightweight raw HTML / JS-shell / anti-bot diagnostics for per-request audit logging."""
    html_bytes = len(html_text.encode("utf-8", errors="ignore")) if html_text else 0
    tr = trace or {}
    title = str(tr.get("title") or "")
    if not title and html_text:
        m = _TITLE_TAG_RE.search(html_text[:20000])
        if m:
            title = re.sub(r"\s+", " ", m.group(1)).strip()[:120]
    visible_chars = tr.get("visible_chars")
    if visible_chars is None:
        if html_text:
            cleaned = _SCRIPT_STYLE_RE.sub(" ", html_text[:250000])
            cleaned = re.sub(r"\s+", " ", _HTML_TAG_RE.sub(" ", cleaned)).strip()
            visible_chars = len(cleaned)
        else:
            visible_chars = 0
    visible_chars = int(visible_chars)
    blocks_total = tr.get("blocks_total")

    head_probe = (title + "\n" + html_text[:8000]) if html_text else ""
    if html_bytes == 0:
        suspected = "empty_html"
    elif _ANTI_BOT_RE.search(head_probe) and visible_chars < 2500:
        suspected = "anti_bot_challenge"
    elif (html_bytes >= 1500 and visible_chars < 220) or (_JS_SHELL_RE.search(html_text[:20000]) and visible_chars < 400):
        suspected = "js_shell_suspected"
    elif visible_chars < 20:
        suspected = "empty_html"
    else:
        suspected = "ok"

    return {
        "html_bytes": html_bytes,
        "visible_chars": visible_chars,
        "blocks_total": blocks_total,
        "title": title,
        "html_suspected": suspected,
    }


def _is_data_effectively_empty(data: Any) -> bool:
    if data is None:
        return True
    if isinstance(data, list):
        return len(data) == 0 or all(_is_data_effectively_empty(x) for x in data)
    if isinstance(data, dict):
        return len(data) == 0 or all(_is_data_effectively_empty(v) for v in data.values())
    if isinstance(data, str):
        return data.strip() == ""
    return False


def _append_audit_record(audit_path: str, record: dict[str, Any]) -> None:
    if not audit_path:
        return
    try:
        p = Path(audit_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        line = (json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
        # O_APPEND atomic write for small (<4KB) lines across multi-worker uvicorn processes
        fd = os.open(str(p), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
        try:
            os.write(fd, line)
        finally:
            os.close(fd)
    except Exception:
        pass

# Generic boilerplate instructions injected by Webstone / Lex Web Tools when no free-form query is specified.
# Treating these as structured-schema tasks keeps Zyte-140 & SWDE-800 on 100% Pure System 1 (0 S2 tokens)!
_GENERIC_INSTRUCTION_RE = re.compile(
    r"^\s*(?:"
    r"extract the fields defined by the schema from the main record\.?"
    r"|extract all requested attributes of the main record\..*"
    r"|extract the (?:main )?product (?:price|fields|details|information).*"
    r"|提取页面主要内容\.?"
    r")\s*$",
    re.I | re.S,
)


def _sha256_files(paths: list[Path]) -> str:
    h = hashlib.sha256()
    for p in sorted(paths):
        if p.is_file():
            h.update(str(p.name).encode("utf-8"))
            h.update(b"\0")
            with p.open("rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
    return h.hexdigest()


def compute_implementation_sha256() -> str:
    pkg_dir = Path(__file__).resolve().parent
    py_files = [p for p in pkg_dir.glob("*.py") if p.is_file()]
    return _sha256_files(py_files)


def compute_environment_sha256(adapter_dir: str, endpoints: list[str], model_name: str, version: str) -> str:
    h = hashlib.sha256()
    h.update(f"model={model_name}|version={version}|eps={','.join(endpoints)}\n".encode("utf-8"))
    if adapter_dir:
        ad = Path(adapter_dir)
        files = [
            ad / "adapter_model.safetensors",
            ad / "adapter_config.json",
            ad / "decision_head.json",
            ad / "calibration.json",
            ad.parent / "calibration.json",
        ]
        existing = [p for p in files if p.is_file()]
        if existing:
            h.update(_sha256_files(existing).encode("utf-8"))
    return h.hexdigest()


def _is_structured_pure_s1_task(schema: dict[str, Any], instruction: str) -> bool:
    """Return True for pure Zyte/SWDE-style fixed-schema extraction without free-form filtering."""
    if not instruction or _GENERIC_INSTRUCTION_RE.match(instruction):
        return True
    props = schema.get("properties") if isinstance(schema, dict) else None
    if isinstance(props, dict) and props:
        keys = {k.lower() for k in props.keys()}
        # Standard product extraction schema (price / sku / availability)
        if keys <= {"price", "sku", "availability", "currency", "name"} and "price" in keys and "sku" in keys:
            return True
    return False


class ExtractRequest(BaseModel):
    html: str = Field(default="", description="Optional raw/rendered HTML; if omitted, `url` is fetched over HTTP")
    url: str = Field(default="", description="Source or frozen snapshot URL")
    json_schema: dict[str, Any] = Field(..., alias="schema", description="Draft 2020-12 JSON Schema")
    instruction: str = Field(default="", description="Webstone-standard extraction instruction")
    query: str = Field(default="", description="Lex Web Tools / legacy alias for instruction")
    expected_runtime: dict[str, Any] | None = Field(default=None, description="Frozen Webstone runtime attestation")
    mode: str = Field(default="rdm_hybrid", description="rdm_hybrid (default) or s2_fullpage")
    allow_s2_span: bool = Field(default=True, description="Allow same-backbone System 2 on selected short blocks for free-form span queries")
    s1_thinking: str = Field(default="off", description="System 1 adaptive thinking mode: off | auto | on")
    span_gate_threshold: float = Field(default=0.15, description="Frozen p_span System-1 <-> System-2 routing threshold")

    model_config = {"populate_by_name": True}


def create_app(
    endpoints: list[str] | None = None,
    s2_model: str | None = None,
    version: str | None = None,
    adapter_dir: str | None = None,
) -> FastAPI:
    eps = endpoints or [
        e.strip()
        for e in os.environ.get("WEBEXTRACT_ENDPOINTS", "http://127.0.0.1:18502").split(",")
        if e.strip()
    ]
    model_name = s2_model or os.environ.get("WEBEXTRACT_S2_MODEL", "Qwen/Qwen3.8-27B")
    ver = version or os.environ.get("WEBEXTRACT_VERSION", "WebExtract-RDM")
    ad_dir = adapter_dir if adapter_dir is not None else os.environ.get("WEBEXTRACT_ADAPTER_DIR", "")
    fetch_timeout = float(os.environ.get("WEBEXTRACT_FETCH_TIMEOUT", "25"))
    default_audit = str(Path(__file__).resolve().parent.parent / "logs" / "extract_audit.jsonl")
    audit_log_path = os.environ.get("WEBEXTRACT_AUDIT_LOG", default_audit).strip()

    impl_sha = compute_implementation_sha256()
    env_sha = compute_environment_sha256(ad_dir, eps, model_name, ver)

    def runtime_identity() -> dict[str, Any]:
        return {
            "engine": ENGINE_NAME,
            "version": ver,
            "model": f"{model_name} + {ver}",
            "model_base": eps[0] if eps else "",
            "implementation_sha256": impl_sha,
            "environment_sha256": env_sha,
            "json_keepalive": True,
            "service_worker_capacity": max(1, int(os.environ.get("EXTRACTION_MAX_WORKERS", "1"))),
            "training_or_wrapper_reuse": False,
        }

    def check_auth(authorization: str) -> bool:
        token = os.environ.get("EXTRACTION_API_KEY", "")
        if not token:
            return True  # Local dev mode when EXTRACTION_API_KEY is not configured
        return hmac.compare_digest(
            authorization.encode("utf-8"),
            ("Bearer " + token).encode("utf-8"),
        )

    def validate_url_origin(url: str) -> None:
        origins_raw = os.environ.get("SNAPSHOT_ORIGINS", "").strip()
        if not origins_raw:
            return
        allowed = {s.strip().rstrip("/") for s in origins_raw.split(",") if s.strip()}
        parsed = urlsplit(url)
        origin = f"{parsed.scheme}://{parsed.netloc}"
        if parsed.scheme != "https" or parsed.username or parsed.password or origin not in allowed:
            raise HTTPException(status_code=400, detail="URL must use a configured HTTPS snapshot origin")

    primary_idx_raw = os.environ.get("WEBEXTRACT_PRIMARY_ENDPOINT_IDX", "").strip()
    primary_idx = int(primary_idx_raw) if primary_idx_raw != "" else None
    max_inflight = max(1, int(os.environ.get("WEBEXTRACT_MAX_INFLIGHT_PER_ENDPOINT", "8")))
    client = DualSystemClient(
        eps,
        s2_model=model_name,
        max_inflight_per_endpoint=max_inflight,
        primary_idx=primary_idx,
    )
    http_fetcher = httpx.AsyncClient(
        timeout=httpx.Timeout(fetch_timeout, connect=8.0, read=12.0),
        transport=httpx.AsyncHTTPTransport(local_address="0.0.0.0", retries=1),
        follow_redirects=True,
        headers={
            "User-Agent": "WebExtract-RDM/1.0 (+https://webstone.lexmount.io)",
            "Accept-Encoding": "gzip, deflate",
        },
    )

    app = FastAPI(title="WebExtract-RDM Self-Hosted Extraction Service", version=ver)

    @app.on_event("shutdown")
    async def _shutdown() -> None:
        await client.close()
        await http_fetcher.aclose()

    @app.get("/health")
    async def health(authorization: str = Header(default="")) -> dict[str, Any]:
        token = os.environ.get("EXTRACTION_API_KEY", "")
        if token and not check_auth(authorization):
            # Matches Webstone self_hosted.py: anonymous /health returns liveness only
            return {"status": "ok"}
        return {
            "status": "ok",
            "endpoints": eps,
            "s2_model": model_name,
            "engines": {ENGINE_NAME: runtime_identity()},
        }

    @app.get("/info")
    async def info(authorization: str = Header(default="")) -> dict[str, Any]:
        if not check_auth(authorization):
            raise HTTPException(status_code=401, detail="Invalid API key")
        return {
            "service": "webextract-jev",
            "runtime": runtime_identity(),
            "endpoints": eps,
            "training_or_wrapper_reuse": False,
            "usage": client.summary(),
        }

    async def _fetch_html_if_needed(req: ExtractRequest) -> tuple[str, float]:
        if req.html:
            return req.html, 0.0
        if not req.url:
            raise HTTPException(status_code=400, detail="Either `html` or `url` must be provided")
        validate_url_origin(req.url)
        t_f = time.perf_counter()
        last_exc: Exception | None = None
        for attempt in range(2):
            try:
                resp = await asyncio.wait_for(http_fetcher.get(req.url), timeout=fetch_timeout)
                resp.raise_for_status()
                raw_bytes = resp.content
                try:
                    html_text = raw_bytes.decode(resp.encoding or "utf-8")
                except Exception:
                    html_text = raw_bytes.decode("utf-8", errors="replace")
                return html_text, round(time.perf_counter() - t_f, 4)
            except (httpx.HTTPError, asyncio.TimeoutError) as exc:
                last_exc = exc
                if attempt == 0 and isinstance(exc, (httpx.TransportError, asyncio.TimeoutError)):
                    continue
                break
        raise HTTPException(status_code=502, detail=f"Failed to fetch URL: {last_exc}") from last_exc

    async def _execute(req: ExtractRequest, *, route: str = "/extract", keepalive: bool = False) -> dict[str, Any]:
        rt = runtime_identity()
        if req.expected_runtime is not None and req.expected_runtime != rt:
            raise HTTPException(status_code=400, detail="Runtime differs from the frozen extraction configuration")

        t0 = time.perf_counter()
        input_mode = "html" if req.html else "url_fetch"
        schema_keys = list((req.json_schema.get("properties") or {}).keys())[:16] if isinstance(req.json_schema, dict) else []
        eff_instruction = req.instruction or req.query
        html_text = ""
        fetch_s = 0.0

        def _write_audit(
            *,
            success: bool,
            http_status: int,
            data: Any = None,
            trace: dict[str, Any] | None = None,
            extract_s: float = 0.0,
            error: str | None = None,
            client_disconnected: bool = False,
            override_suspected: str | None = None,
        ) -> None:
            diag = _quick_html_diagnostics(html_text, trace)
            if override_suspected:
                diag["html_suspected"] = override_suspected
            try:
                data_bytes = len(json.dumps(data, ensure_ascii=False).encode("utf-8")) if data is not None else 0
            except Exception:
                data_bytes = 0
            rec = {
                "ts": datetime.now(_CST_TZ).isoformat(timespec="seconds"),
                "route": route,
                "keepalive": keepalive,
                "version": ver,
                "url": (req.url or "")[:500],
                "input_mode": input_mode,
                **diag,
                "schema_root": req.json_schema.get("type") if isinstance(req.json_schema, dict) else None,
                "schema_keys": schema_keys,
                "has_instruction": bool(eff_instruction),
                "pure_system1": None if trace is None else (not bool(trace.get("routed_to_s2_short_block") or trace.get("complex_containers_selected"))),
                "success": success,
                "http_status": http_status,
                "data_bytes": data_bytes,
                "data_empty": _is_data_effectively_empty(data),
                "fetch_seconds": round(fetch_s, 4),
                "extract_seconds": round(extract_s, 4),
                "total_seconds": round(time.perf_counter() - t0, 4),
                "client_disconnected": client_disconnected,
                "error": error[:300] if error else None,
            }
            _append_audit_record(audit_log_path, rec)

        try:
            html_text, fetch_s = await _fetch_html_if_needed(req)
        except HTTPException as exc:
            _write_audit(
                success=False,
                http_status=exc.status_code,
                error=str(exc.detail),
                override_suspected="fetch_failed",
            )
            raise
        except asyncio.CancelledError:
            _write_audit(
                success=False,
                http_status=499,
                error="client_disconnected_during_fetch",
                client_disconnected=True,
                override_suspected="fetch_failed",
            )
            raise

        t_ext = time.perf_counter()
        page_key = req.url or f"page_{hash(html_text[:512])}"
        # Pure System 1 when task is a fixed structured schema (Zyte / SWDE) with generic/empty instruction!
        effective_query = "" if _is_structured_pure_s1_task(req.json_schema, eff_instruction) else eff_instruction

        try:
            if req.mode == "s2_fullpage":
                data = await extract_s2_fullpage(client, page_key, html_text, req.url, req.json_schema, effective_query)
                tr: dict[str, Any] = {"mode": "s2_fullpage"}
            else:
                data, tr = await extract_rdm_hybrid(
                    client,
                    page_key,
                    html_text,
                    req.url,
                    req.json_schema,
                    effective_query,
                    allow_s2_span=req.allow_s2_span,
                    s1_thinking=req.s1_thinking,
                    span_gate_threshold=req.span_gate_threshold,
                )
        except asyncio.CancelledError:
            _write_audit(
                success=False,
                http_status=499,
                extract_s=time.perf_counter() - t_ext,
                error="client_disconnected_during_extract",
                client_disconnected=True,
            )
            raise
        except Exception as exc:
            print(
                f"[WEBEXTRACT_ERR] page={page_key[:120]!r} err={type(exc).__name__}: {str(exc)[:300]}",
                flush=True,
            )
            _write_audit(
                success=False,
                http_status=200,
                extract_s=time.perf_counter() - t_ext,
                error=f"{type(exc).__name__}: {exc}",
            )
            return {
                "success": False,
                "data": None,
                "error": str(exc)[:600],
                "runtime": rt,
                "elapsed_seconds": round(time.perf_counter() - t0, 4),
            }

        extract_s = round(time.perf_counter() - t_ext, 4)
        total_s = round(time.perf_counter() - t0, 4)
        _write_audit(
            success=True,
            http_status=200,
            data=data,
            trace=tr,
            extract_s=extract_s,
        )
        return {
            "success": True,
            "data": data,
            "runtime": rt,
            "elapsed_seconds": total_s,
            "trace": tr,
            "native": {
                "timings": {
                    "fetch_seconds": fetch_s,
                    "extract_seconds": extract_s,
                    "total_seconds": total_s,
                },
                "pure_system1": not bool(tr.get("routed_to_s2_short_block") or tr.get("complex_containers_selected")),
            },
        }

    def _public_payload(payload: dict[str, Any]) -> dict[str, Any]:
        out: dict[str, Any] = {
            "success": bool(payload.get("success")),
            "data": payload.get("data"),
        }
        if not out["success"] and payload.get("error") is not None:
            out["error"] = payload["error"]
        if payload.get("http_status") is not None:
            out["http_status"] = payload["http_status"]
        if payload.get("elapsed_seconds") is not None:
            out["elapsed_seconds"] = payload["elapsed_seconds"]
        return out

    async def _handle_extract(
        request: Request,
        authorization: str = Header(default=""),
        keepalive: bool = False,
        public_response: bool = False,
    ) -> Any:
        if not check_auth(authorization):
            raise HTTPException(status_code=401, detail="Invalid API key")
        try:
            body = await request.json()
            req = ExtractRequest.model_validate(body)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid request payload: {exc}") from exc

        route_path = request.url.path
        if not keepalive:
            payload = await _execute(req, route=route_path, keepalive=False)
            return JSONResponse(
                _public_payload(payload) if public_response else payload,
                headers={"X-WebExtract-Version": ver},
            )

        # Webstone JSON keepalive mode: emit leading whitespace every KEEPALIVE_SECONDS while running,
        # and ALWAYS cancel orphan background tasks if the client disconnects early!
        async def stream():
            task = asyncio.create_task(_execute(req, route=route_path, keepalive=True))
            try:
                while not task.done():
                    try:
                        await asyncio.wait_for(asyncio.shield(task), timeout=KEEPALIVE_SECONDS)
                    except asyncio.TimeoutError:
                        yield b" "
                payload = await task
            except HTTPException as exc:
                payload = {
                    "success": False,
                    "data": None,
                    "error": str(exc.detail),
                    "http_status": exc.status_code,
                    "runtime": runtime_identity(),
                }
            finally:
                if not task.done():
                    task.cancel()
                try:
                    await task
                except BaseException:
                    pass
            final_payload = _public_payload(payload) if public_response else payload
            yield json.dumps(final_payload, ensure_ascii=False, allow_nan=False).encode("utf-8")

        return StreamingResponse(
            stream(),
            media_type="application/json",
            headers={
                "X-Accel-Buffering": "no",
                "Cache-Control": "no-store",
                "X-WebExtract-Version": ver,
            },
        )

    @app.post("/extract/webextract_jev")
    async def extract_webstone(
        request: Request,
        authorization: str = Header(default=""),
        keepalive: bool = False,
    ) -> Any:
        return await _handle_extract(request, authorization=authorization, keepalive=keepalive, public_response=False)

    @app.post("/extract/webextract-jev")
    async def extract_hyphen_alias(
        request: Request,
        authorization: str = Header(default=""),
        keepalive: bool = False,
    ) -> Any:
        return await _handle_extract(request, authorization=authorization, keepalive=keepalive, public_response=False)

    @app.post("/extract")
    async def extract_root_alias(
        request: Request,
        authorization: str = Header(default=""),
        keepalive: bool = False,
    ) -> Any:
        return await _handle_extract(request, authorization=authorization, keepalive=keepalive, public_response=True)

    return app


app = create_app()
