"""FastAPI webhook server for voice-shop-agent.

Endpoints:
- GET  /whatsapp    Meta webhook verification challenge
- POST /whatsapp    Incoming WhatsApp Calling webhook (HMAC-SHA256 verified,
                    enforces MAX_CONCURRENT_CALLS and rejects extra calls via API)
- GET  /health      Health check and runtime call/persona status
- GET  /browser     Optional local browser test page (when ENABLE_BROWSER_MODE=true)
- POST /api/offer   Optional SmallWebRTC signaling for local browser testing
"""

from __future__ import annotations

import os

# Apply CPU threading caps BEFORE importing ML libraries via bot.py.
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import asyncio
import hashlib
import hmac
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import aiohttp
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from pipecat.transports.smallwebrtc.connection import IceServer, SmallWebRTCConnection
from pipecat.transports.smallwebrtc.request_handler import (
    SmallWebRTCRequest,
    SmallWebRTCRequestHandler,
)
from pipecat.transports.whatsapp.api import WhatsAppApi, WhatsAppConnectCall, WhatsAppWebhookRequest
from pipecat.transports.whatsapp.client import WhatsAppClient

from bot import AppResources, run_bot
from utils.llm_provider import LLMConfigError, get_adapter, load_llm_config
from utils.observability import CallContextFilter, log_event, metrics, new_call_id
from utils.storage import check_db_health, mark_webhook_processed

load_dotenv(override=False)

logging.basicConfig(
    level=getattr(logging, os.getenv("LOG_LEVEL", "INFO").upper(), logging.INFO),
    format="%(asctime)s [%(levelname)s] [call_id=%(call_id)s] %(name)s: %(message)s",
)
logging.getLogger().addFilter(CallContextFilter())
logger = logging.getLogger("voice-shop-agent")

PROJECT_ROOT = Path(__file__).resolve().parent
MAX_CONCURRENT_CALLS = max(1, int(os.getenv("MAX_CONCURRENT_CALLS", "1")))
ENABLE_BROWSER_MODE = os.getenv("ENABLE_BROWSER_MODE", "false").strip().lower() in {"1", "true", "yes"}
READINESS_CHECK_REMOTE = os.getenv("READINESS_CHECK_REMOTE", "false").strip().lower() in {"1", "true", "yes"}
_REMOTE_CHECK_CACHE: dict[str, Any] = {"checked_at": 0.0, "ok": None, "detail": "skipped"}


def _build_ice_servers() -> list[IceServer]:
    """Configure STUN/TURN ICE servers from environment variables."""
    servers: list[IceServer] = []
    stun_url = os.getenv("STUN_URL", "stun:stun.l.google.com:19302").strip()
    if stun_url:
        servers.append(IceServer(urls=stun_url))

    turn_url = os.getenv("TURN_URL", "").strip()
    if turn_url:
        servers.append(
            IceServer(
                urls=turn_url,
                username=os.getenv("TURN_USERNAME", "").strip() or None,
                credential=os.getenv("TURN_CREDENTIAL", "").strip() or None,
            )
        )
    return servers


def _verify_meta_signature(raw_body: bytes, signature_header: str | None, app_secret: str) -> bool:
    """Verify Meta's X-Hub-Signature-256 header using constant-time HMAC comparison."""
    if not app_secret:
        logger.error("WHATSAPP_APP_SECRET is not configured; refusing unverified webhook.")
        return False
    if not signature_header or not signature_header.startswith("sha256="):
        return False
    expected_digest = hmac.new(
        app_secret.encode("utf-8"),
        raw_body,
        hashlib.sha256,
    ).hexdigest()
    provided_digest = signature_header.split("=", 1)[1].strip()
    return hmac.compare_digest(expected_digest, provided_digest)


def _extract_connect_calls(payload: dict[str, Any]) -> list[tuple[str, str]]:
    """Extract (call_id, caller_number) pairs for incoming call 'connect' events."""
    found: list[tuple[str, str]] = []
    for entry in payload.get("entry") or []:
        for change in entry.get("changes") or []:
            value = change.get("value") or {}
            for call in value.get("calls") or []:
                if call.get("event") == "connect" and call.get("id"):
                    found.append((str(call["id"]), str(call.get("from", "unknown"))))
    return found


class CallManager:
    """Tracks active and pending call slots with an asyncio lock."""

    def __init__(self, max_calls: int) -> None:
        self.max_calls = max_calls
        self._lock = asyncio.Lock()
        self._pending: int = 0
        self._active_tasks: set[asyncio.Task[None]] = set()

    @property
    def active_count(self) -> int:
        return len(self._active_tasks) + self._pending

    async def try_reserve(self) -> bool:
        async with self._lock:
            if len(self._active_tasks) + self._pending >= self.max_calls:
                return False
            self._pending += 1
            return True

    async def release_reservation(self) -> None:
        async with self._lock:
            if self._pending > 0:
                self._pending -= 1

    async def promote_to_task(self, task: asyncio.Task[None], reserved: bool = True) -> None:
        async with self._lock:
            if reserved and self._pending > 0:
                self._pending -= 1
            self._active_tasks.add(task)

        def _done(t: asyncio.Task[None]) -> None:
            self._active_tasks.discard(t)
            if not t.cancelled() and t.exception() is not None:
                logger.error("Call task failed: %s", type(t.exception()).__name__)

        task.add_done_callback(_done)

    async def cancel_all(self) -> None:
        tasks = list(self._active_tasks)
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)


# Application state populated during FastAPI lifespan startup.
resources: AppResources | None = None
http_session: aiohttp.ClientSession | None = None
whatsapp_client: WhatsAppClient | None = None
whatsapp_api: WhatsAppApi | None = None
call_manager = CallManager(MAX_CONCURRENT_CALLS)
webrtc_handler = SmallWebRTCRequestHandler(ice_servers=_build_ice_servers())


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Preload persona, Whisper, and Piper once at startup; clean up on shutdown."""
    global resources, http_session, whatsapp_client, whatsapp_api

    logger.info("Starting voice-shop-agent (MAX_CONCURRENT_CALLS=%d)...", MAX_CONCURRENT_CALLS)
    resources = await asyncio.to_thread(AppResources.load)

    http_session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=15))

    wa_token = os.getenv("WHATSAPP_TOKEN", "").strip()
    wa_phone_id = os.getenv("WHATSAPP_PHONE_NUMBER_ID", "").strip()
    wa_secret = os.getenv("WHATSAPP_APP_SECRET", "").strip()

    if wa_token and wa_phone_id:
        ice_servers = _build_ice_servers()
        whatsapp_client = WhatsAppClient(
            whatsapp_token=wa_token,
            phone_number_id=wa_phone_id,
            session=http_session,
            ice_servers=ice_servers,
            whatsapp_secret=wa_secret or None,
        )
        whatsapp_api = WhatsAppApi(
            whatsapp_token=wa_token,
            phone_number_id=wa_phone_id,
            session=http_session,
        )
        logger.info("WhatsAppClient initialized (secrets omitted from logs).")
    else:
        logger.warning(
            "WHATSAPP_TOKEN or WHATSAPP_PHONE_NUMBER_ID is missing. "
            "WhatsApp webhook calls will fail until configured."
        )

    yield

    logger.info("Shutting down voice-shop-agent...")
    await call_manager.cancel_all()
    if whatsapp_client is not None:
        try:
            await whatsapp_client.terminate_all_calls()
        except Exception as exc:
            logger.warning("Failed terminating ongoing WhatsApp calls: %s", type(exc).__name__)
    if http_session is not None and not http_session.closed:
        await http_session.close()


app = FastAPI(title="voice-shop-agent", version="1.0.0", lifespan=lifespan)


def _is_browser_authorized(request: Request) -> bool:
    """Protect optional browser test routes with constant-time token verification.

    On loopback hosts with no BROWSER_ACCESS_TOKEN set, access is permitted for local dev.
    On non-loopback hosts, BROWSER_ACCESS_TOKEN is REQUIRED (fails closed otherwise).
    """
    configured_token = os.getenv("BROWSER_ACCESS_TOKEN", "").strip()
    bind_host = os.getenv("HOST", "0.0.0.0").strip().lower()
    is_loopback = bind_host in {"127.0.0.1", "localhost", "::1"}

    if not configured_token:
        return is_loopback

    provided = request.headers.get("X-Browser-Token", "").strip()
    if not provided:
        auth = request.headers.get("Authorization", "").strip()
        if auth.lower().startswith("bearer "):
            provided = auth[7:].strip()
    if not provided:
        provided = request.query_params.get("token", "").strip()
    return bool(provided) and hmac.compare_digest(provided, configured_token)


def evaluate_readiness(
    *,
    resources_loaded: bool,
    db_ok: bool,
    db_detail: str,
    active_calls: int,
    max_calls: int,
    llm_configured: bool,
    llm_provider: str = "groq",
    llm_model: str | None = None,
    llm_error: str | None = None,
    whatsapp_configured: bool,
    remote_llm_status: str = "skipped",
) -> tuple[bool, dict[str, Any]]:
    """Compute readiness payload independently from liveness (testable offline)."""
    issues: list[str] = []
    if not resources_loaded:
        issues.append("models_not_loaded")
    if not db_ok:
        issues.append(f"db_error:{db_detail}")
    if not llm_configured:
        issues.append(f"llm_config_error:{llm_error or 'missing_config'}")
    if remote_llm_status.startswith("error:"):
        issues.append(f"llm_unreachable:{remote_llm_status}")

    ready = len(issues) == 0
    payload = {
        "status": "ready" if ready else "not_ready",
        "ready": ready,
        "issues": issues,
        "dependencies": {
            "models_loaded": resources_loaded,
            "database": db_detail,
            "llm_provider": llm_provider,
            "llm_model": llm_model,
            "llm_configured": llm_configured,
            "llm_remote": remote_llm_status,
            "whatsapp_configured": whatsapp_configured,
        },
        "capacity": {
            "active_calls": active_calls,
            "max_concurrent_calls": max_calls,
            "accepting_calls": active_calls < max_calls,
        },
        "metrics": metrics.snapshot(),
    }
    return ready, payload


async def _check_remote_llm_cached() -> str:
    """Optionally probe active LLM provider's `/models` URL (cached 30s) when enabled."""
    import time

    if not READINESS_CHECK_REMOTE:
        return "skipped"
    now = time.monotonic()
    if _REMOTE_CHECK_CACHE["ok"] is not None and (now - _REMOTE_CHECK_CACHE["checked_at"]) < 30.0:
        return str(_REMOTE_CHECK_CACHE["detail"])

    if http_session is None:
        return "skipped"
    try:
        llm_cfg = (resources.llm_config if resources and resources.llm_config else load_llm_config(validate=True))
        probe_url = get_adapter(llm_cfg.provider).probe_url(llm_cfg)
    except LLMConfigError:
        return "skipped"
    if not probe_url:
        return "skipped"

    try:
        async with http_session.get(
            probe_url,
            headers={"Authorization": f"Bearer {llm_cfg.api_key}"},
            timeout=aiohttp.ClientTimeout(total=3),
        ) as resp:
            ok = 200 <= resp.status < 300
            detail = "ok" if ok else f"error:http_{resp.status}"
    except Exception as exc:
        ok = False
        detail = f"error:{type(exc).__name__}"

    _REMOTE_CHECK_CACHE.update({"checked_at": now, "ok": ok, "detail": detail})
    return detail


async def _on_whatsapp_connection(connection: SmallWebRTCConnection, call: WhatsAppConnectCall) -> None:
    """Spawn a Pipecat voice pipeline for an accepted WhatsApp call."""
    assert resources is not None
    caller = getattr(call, "from_", None) or getattr(call, "from", "unknown")
    wa_call_id = str(getattr(call, "id", "") or "")
    trace_id = f"wa-{wa_call_id[-8:]}" if wa_call_id else new_call_id()
    log_event(logger, "call_accepted", source="whatsapp", trace_id=trace_id)

    task = asyncio.create_task(
        run_bot(
            connection,
            resources,
            caller_number=str(caller),
            http_session=http_session,
            call_id=trace_id,
        )
    )
    await call_manager.promote_to_task(task, reserved=True)


@app.get("/health")
async def health() -> dict[str, Any]:
    """Liveness probe — returns 200 whenever the server process is alive."""
    return {
        "status": "ok",
        "active_calls": call_manager.active_count,
        "max_concurrent_calls": call_manager.max_calls,
    }


@app.get("/ready")
async def readiness():
    """Readiness probe — checks models, SQLite, LLM provider config, optional reachability, and capacity."""
    db_ok, db_detail = await asyncio.to_thread(check_db_health)
    remote_llm = await _check_remote_llm_cached()

    llm_configured = False
    llm_provider = os.getenv("LLM_PROVIDER", "groq").strip().lower() or "groq"
    llm_model: str | None = None
    llm_error: str | None = None
    try:
        cfg = resources.llm_config if resources and resources.llm_config else load_llm_config(validate=True)
        llm_configured = True
        llm_provider = cfg.provider
        llm_model = cfg.model
    except LLMConfigError as exc:
        llm_error = type(exc).__name__

    wa_configured = whatsapp_client is not None and whatsapp_api is not None

    ready, body = evaluate_readiness(
        resources_loaded=bool(resources and resources.models_loaded),
        db_ok=db_ok,
        db_detail=db_detail,
        active_calls=call_manager.active_count,
        max_calls=call_manager.max_calls,
        llm_configured=llm_configured,
        llm_provider=llm_provider,
        llm_model=llm_model,
        llm_error=llm_error,
        whatsapp_configured=wa_configured,
        remote_llm_status=remote_llm,
    )
    return JSONResponse(body, status_code=200 if ready else 503)


@app.get("/whatsapp")
async def verify_whatsapp_webhook(request: Request):
    """Handle Meta webhook verification challenge (hub.mode / hub.verify_token)."""
    expected_token = os.getenv("WHATSAPP_WEBHOOK_VERIFICATION_TOKEN", "").strip()
    if not expected_token:
        raise HTTPException(status_code=500, detail="Webhook verification token is not configured.")

    params = dict(request.query_params)
    if whatsapp_client is not None:
        try:
            result = await whatsapp_client.handle_verify_webhook_request(
                params=params,
                expected_verification_token=expected_token,
            )
            return PlainTextResponse(str(result))
        except ValueError:
            raise HTTPException(status_code=403, detail="Verification failed")

    # Fallback constant-time verification when WhatsApp creds are not set yet.
    mode = params.get("hub.mode", "")
    token = params.get("hub.verify_token", "")
    challenge = params.get("hub.challenge", "")
    if mode == "subscribe" and hmac.compare_digest(token, expected_token):
        return PlainTextResponse(challenge)
    raise HTTPException(status_code=403, detail="Verification failed")


@app.post("/whatsapp")
async def whatsapp_webhook(request: Request):
    """Receive Meta WhatsApp Calling webhooks with signature and concurrency checks."""
    raw_body = await request.body()
    signature = request.headers.get("X-Hub-Signature-256")
    app_secret = os.getenv("WHATSAPP_APP_SECRET", "").strip()

    if not _verify_meta_signature(raw_body, signature, app_secret):
        metrics.inc("calls_rejected")
        log_event(logger, "webhook_rejected", level=logging.WARNING, reason="invalid_signature")
        raise HTTPException(status_code=403, detail="Invalid webhook signature")

    if whatsapp_client is None or whatsapp_api is None:
        raise HTTPException(status_code=503, detail="WhatsApp client is not configured.")

    payload = await request.json()
    connect_calls = _extract_connect_calls(payload)

    # Deduplicate Meta webhook retries and enforce MAX_CONCURRENT_CALLS per connect event.
    reserved_count = 0
    rejected_ids: set[str] = set()
    duplicate_ids: set[str] = set()
    for call_id, _caller in connect_calls:
        is_new = await mark_webhook_processed(f"wa:{call_id}:connect")
        if not is_new:
            duplicate_ids.add(call_id)
            metrics.inc("duplicate_webhooks")
            log_event(logger, "webhook_duplicate", wa_call_id=call_id)
            continue

        if await call_manager.try_reserve():
            reserved_count += 1
        else:
            rejected_ids.add(call_id)
            metrics.inc("calls_rejected")
            log_event(
                logger,
                "call_rejected",
                level=logging.WARNING,
                reason="max_concurrent_calls",
                max_calls=call_manager.max_calls,
            )
            try:
                await whatsapp_api.reject_call_to_whatsapp(call_id)
            except Exception as exc:
                log_event(
                    logger,
                    "call_reject_api_failed",
                    level=logging.ERROR,
                    error_type=type(exc).__name__,
                )

    skip_ids = rejected_ids | duplicate_ids
    if skip_ids:
        remaining_events = False
        for entry in payload.get("entry") or []:
            for change in entry.get("changes") or []:
                value = change.get("value") or {}
                calls = value.get("calls")
                if isinstance(calls, list):
                    value["calls"] = [
                        c for c in calls
                        if not (c.get("event") == "connect" and str(c.get("id")) in skip_ids)
                    ]
                    if value["calls"]:
                        remaining_events = True
                if value.get("messages") or value.get("statuses"):
                    remaining_events = True

        if not remaining_events and reserved_count == 0:
            status_label = "duplicate" if duplicate_ids and not rejected_ids else "busy"
            return JSONResponse(
                {"status": status_label, "rejected": len(rejected_ids), "duplicates": len(duplicate_ids)}
            )

    promoted_count = 0

    async def _callback_wrapper(connection: SmallWebRTCConnection, call: WhatsAppConnectCall) -> None:
        nonlocal promoted_count
        promoted_count += 1
        await _on_whatsapp_connection(connection, call)

    try:
        webhook_data = WhatsAppWebhookRequest.model_validate(payload)
        await whatsapp_client.handle_webhook_request(
            webhook_data,
            connection_callback=_callback_wrapper,
            raw_body=raw_body,
            sha256_signature=signature,
        )
    finally:
        unpromoted = reserved_count - promoted_count
        for _ in range(max(0, unpromoted)):
            await call_manager.release_reservation()

    return JSONResponse({"status": "ok", "rejected": len(rejected_ids), "duplicates": len(duplicate_ids)})


# ---------------------------------------------------------------------------
# Optional local browser call mode (SmallWebRTC, hardened for deployment)
# ---------------------------------------------------------------------------

if ENABLE_BROWSER_MODE:
    @app.get("/browser")
    async def browser_test_page(request: Request):
        if not _is_browser_authorized(request):
            raise HTTPException(
                status_code=403,
                detail="Browser test endpoint requires BROWSER_ACCESS_TOKEN on non-loopback hosts.",
            )
        page = PROJECT_ROOT / "static" / "browser_test.html"
        if not page.exists():
            raise HTTPException(status_code=404, detail="browser_test.html not found")
        return FileResponse(page)

    @app.post("/api/offer")
    async def browser_webrtc_offer(request: SmallWebRTCRequest, http_request: Request):
        if not _is_browser_authorized(http_request):
            metrics.inc("calls_rejected")
            log_event(logger, "browser_call_rejected", level=logging.WARNING, reason="unauthorized")
            raise HTTPException(status_code=403, detail="Unauthorized browser test request.")

        assert resources is not None
        if not await call_manager.try_reserve():
            metrics.inc("calls_rejected")
            log_event(logger, "browser_call_rejected", level=logging.WARNING, reason="max_concurrent_calls")
            raise HTTPException(status_code=429, detail="Max concurrent calls reached")

        promoted = False

        async def _on_browser_connection(connection: SmallWebRTCConnection) -> None:
            nonlocal promoted
            promoted = True
            trace_id = new_call_id()
            task = asyncio.create_task(
                run_bot(
                    connection,
                    resources,
                    caller_number="browser-test",
                    http_session=http_session,
                    call_id=trace_id,
                )
            )
            await call_manager.promote_to_task(task, reserved=True)

        try:
            answer = await webrtc_handler.handle_web_request(
                request=request,
                webrtc_connection_callback=_on_browser_connection,
            )
            return answer
        finally:
            if not promoted:
                await call_manager.release_reservation()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "server:app",
        host=os.getenv("HOST", "0.0.0.0"),
        port=int(os.getenv("PORT", "8000")),
        workers=1,  # Keep 1 worker so models and call counter stay in one process.
    )
