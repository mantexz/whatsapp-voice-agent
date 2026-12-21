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
from utils.storage import mask_phone

load_dotenv(override=False)

logging.basicConfig(
    level=getattr(logging, os.getenv("LOG_LEVEL", "INFO").upper(), logging.INFO),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("voice-shop-agent")

PROJECT_ROOT = Path(__file__).resolve().parent
MAX_CONCURRENT_CALLS = max(1, int(os.getenv("MAX_CONCURRENT_CALLS", "1")))
ENABLE_BROWSER_MODE = os.getenv("ENABLE_BROWSER_MODE", "false").strip().lower() in {"1", "true", "yes"}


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


async def _on_whatsapp_connection(connection: SmallWebRTCConnection, call: WhatsAppConnectCall) -> None:
    """Spawn a Pipecat voice pipeline for an accepted WhatsApp call."""
    assert resources is not None
    caller = getattr(call, "from_", None) or getattr(call, "from", "unknown")
    logger.info("Accepted WhatsApp call %s from %s", getattr(call, "id", "?"), mask_phone(caller))

    task = asyncio.create_task(
        run_bot(
            connection,
            resources,
            caller_number=str(caller),
            http_session=http_session,
        )
    )
    await call_manager.promote_to_task(task, reserved=True)


@app.get("/health")
async def health() -> dict[str, Any]:
    """Return service health, active persona summary, and call capacity."""
    return {
        "status": "ok" if resources is not None else "starting",
        "persona_id": resources.persona["persona_id"] if resources else None,
        "agent_name": resources.persona["name"] if resources else None,
        "business_name": resources.persona["business_name"] if resources else None,
        "voice_model": resources.voice_model_id if resources else None,
        "models_loaded": bool(resources and resources.models_loaded),
        "active_calls": call_manager.active_count,
        "max_concurrent_calls": call_manager.max_calls,
    }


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
        logger.warning("Rejected WhatsApp webhook with invalid or missing signature.")
        raise HTTPException(status_code=403, detail="Invalid webhook signature")

    if whatsapp_client is None or whatsapp_api is None:
        raise HTTPException(status_code=503, detail="WhatsApp client is not configured.")

    payload = await request.json()
    connect_calls = _extract_connect_calls(payload)

    # Enforce MAX_CONCURRENT_CALLS per incoming connect call BEFORE WhatsAppClient accepts any.
    reserved_count = 0
    rejected_ids: set[str] = set()
    for call_id, caller in connect_calls:
        if await call_manager.try_reserve():
            reserved_count += 1
        else:
            rejected_ids.add(call_id)
            logger.warning(
                "MAX_CONCURRENT_CALLS (%d) reached; rejecting call %s from %s via WhatsApp API.",
                call_manager.max_calls,
                call_id,
                mask_phone(caller),
            )
            try:
                await whatsapp_api.reject_call_to_whatsapp(call_id)
            except Exception as exc:
                logger.error("Failed to reject excess call %s: %s", call_id, type(exc).__name__)

    if rejected_ids:
        # Remove rejected connect events so WhatsAppClient never accepts them.
        remaining_events = False
        for entry in payload.get("entry") or []:
            for change in entry.get("changes") or []:
                value = change.get("value") or {}
                calls = value.get("calls")
                if isinstance(calls, list):
                    value["calls"] = [
                        c for c in calls
                        if not (c.get("event") == "connect" and str(c.get("id")) in rejected_ids)
                    ]
                    if value["calls"]:
                        remaining_events = True
                if value.get("messages") or value.get("statuses"):
                    remaining_events = True

        if not remaining_events and reserved_count == 0:
            return JSONResponse({"status": "busy", "rejected": len(rejected_ids)})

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

    return JSONResponse({"status": "ok", "rejected": len(rejected_ids)})


# ---------------------------------------------------------------------------
# Optional local browser call mode (SmallWebRTC, no WhatsApp account needed)
# ---------------------------------------------------------------------------

if ENABLE_BROWSER_MODE:
    @app.get("/browser")
    async def browser_test_page():
        page = PROJECT_ROOT / "static" / "browser_test.html"
        if not page.exists():
            raise HTTPException(status_code=404, detail="browser_test.html not found")
        return FileResponse(page)

    @app.post("/api/offer")
    async def browser_webrtc_offer(request: SmallWebRTCRequest):
        assert resources is not None
        if not await call_manager.try_reserve():
            raise HTTPException(status_code=429, detail="Max concurrent calls reached")

        promoted = False

        async def _on_browser_connection(connection: SmallWebRTCConnection) -> None:
            nonlocal promoted
            promoted = True
            task = asyncio.create_task(
                run_bot(
                    connection,
                    resources,
                    caller_number="browser-test",
                    http_session=http_session,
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
