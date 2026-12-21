"""Persistent JSONL storage for orders and callback requests, plus owner alerts."""

from __future__ import annotations

import asyncio
import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import aiohttp

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
_WRITE_LOCK = asyncio.Lock()

META_GRAPH_API_VERSION = "v22.0"


def get_data_dir() -> Path:
    """Return the configured data directory, creating it if needed."""
    raw = os.getenv("DATA_DIR", "data")
    data_dir = Path(raw)
    if not data_dir.is_absolute():
        data_dir = PROJECT_ROOT / data_dir
    data_dir.mkdir(parents=True, exist_ok=True)
    return data_dir


def mask_phone(phone: str | None) -> str:
    """Mask a phone number for safe logging (never log full personal numbers)."""
    if not phone:
        return "unknown"
    digits = str(phone).strip()
    if len(digits) <= 4:
        return "****"
    return f"***{digits[-4:]}"


async def append_jsonl(filename: str, record: dict[str, Any]) -> Path:
    """Atomically append one JSON record line to `data/{filename}`."""
    path = get_data_dir() / filename
    payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        **record,
    }
    line = json.dumps(payload, ensure_ascii=False) + "\n"
    async with _WRITE_LOCK:
        await asyncio.to_thread(_sync_append, path, line)
    return path


def _sync_append(path: Path, line: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(line)


async def save_order(order: dict[str, Any]) -> Path:
    """Append a confirmed order record to `data/orders.jsonl`."""
    path = await append_jsonl("orders.jsonl", order)
    logger.info(
        "Saved confirmed order to %s (items=%d, total=%s %s, caller=%s)",
        path,
        len(order.get("items", [])),
        order.get("total"),
        order.get("currency", ""),
        mask_phone(order.get("caller_number")),
    )
    return path


async def save_callback_request(
    *,
    caller_number: str,
    reason: str,
    persona_id: str | None = None,
    notes: str | None = None,
) -> Path:
    """Append a human callback request to `data/callbacks.jsonl`."""
    record: dict[str, Any] = {
        "caller_number": caller_number or "unknown",
        "reason": reason,
    }
    if persona_id:
        record["persona_id"] = persona_id
    if notes:
        record["notes"] = notes

    path = await append_jsonl("callbacks.jsonl", record)
    logger.info(
        "Recorded callback request in %s (reason=%s, caller=%s)",
        path,
        reason,
        mask_phone(caller_number),
    )
    return path


async def notify_owner_whatsapp(
    order: dict[str, Any],
    session: aiohttp.ClientSession | None = None,
) -> bool:
    """Send the shop owner a WhatsApp notification if Meta's rules allow it.

    Meta's WhatsApp Business Cloud API only allows free-form text messages inside
    an active 24-hour customer service window opened by the recipient. Outside
    that window, an approved message template (`WHATSAPP_OWNER_TEMPLATE_NAME`)
    must be used. If sending is not configured or rejected by Meta, this logs
    the reason clearly and returns False without failing the confirmed order.
    """
    owner_phone = os.getenv("OWNER_PHONE", "").strip()
    token = os.getenv("WHATSAPP_TOKEN", "").strip()
    phone_number_id = os.getenv("WHATSAPP_PHONE_NUMBER_ID", "").strip()
    template_name = os.getenv("WHATSAPP_OWNER_TEMPLATE_NAME", "").strip()
    template_lang = os.getenv("WHATSAPP_OWNER_TEMPLATE_LANG", "en").strip() or "en"

    if not owner_phone:
        logger.info("OWNER_PHONE not set; order logged locally without WhatsApp alert.")
        return False

    if not token or not phone_number_id:
        logger.warning(
            "WhatsApp credentials missing; cannot notify owner. Order is saved in data/orders.jsonl."
        )
        return False

    items_text = ", ".join(
        f"{item['qty']}x {item['name']}" for item in order.get("items", [])
    )
    summary = (
        f"New order for {order.get('business_name', 'shop')}:\n"
        f"Items: {items_text}\n"
        f"Total: {order.get('total')} {order.get('currency', '')} "
        f"(delivery: {order.get('delivery_area', '')}, fee: {order.get('delivery_fee', 0)})\n"
        f"Customer: {order.get('name', 'unknown')}\n"
        f"Address: {order.get('address', 'unknown')}\n"
        f"Caller: {order.get('caller_number', 'unknown')}"
    )

    url = f"https://graph.facebook.com/{META_GRAPH_API_VERSION}/{phone_number_id}/messages"
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    }

    if template_name:
        body: dict[str, Any] = {
            "messaging_product": "whatsapp",
            "to": owner_phone,
            "type": "template",
            "template": {
                "name": template_name,
                "language": {"code": template_lang},
                "components": [
                    {
                        "type": "body",
                        "parameters": [
                            {"type": "text", "text": order.get("name", "unknown")},
                            {"type": "text", "text": items_text},
                            {
                                "type": "text",
                                "text": f"{order.get('total')} {order.get('currency', '')}",
                            },
                            {"type": "text", "text": order.get("address", "unknown")},
                        ],
                    }
                ],
            },
        }
    else:
        body = {
            "messaging_product": "whatsapp",
            "to": owner_phone,
            "type": "text",
            "text": {"body": summary},
        }

    owns_session = session is None
    client = session or aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10))
    try:
        async with client.post(url, headers=headers, json=body) as resp:
            if 200 <= resp.status < 300:
                logger.info("Sent WhatsApp order alert to owner (%s).", mask_phone(owner_phone))
                return True

            err_text = await resp.text()
            if "131047" in err_text or "re-engagement" in err_text.lower():
                logger.warning(
                    "Meta blocked free-form owner WhatsApp alert (outside 24h window). "
                    "Set WHATSAPP_OWNER_TEMPLATE_NAME with an approved template to alert anytime. "
                    "Order is safely saved in data/orders.jsonl."
                )
            else:
                logger.warning(
                    "Owner WhatsApp alert failed (HTTP %s). Check Meta messaging rules/template. "
                    "Order is safely saved in data/orders.jsonl.",
                    resp.status,
                )
            return False
    except Exception as exc:
        logger.warning(
            "Owner WhatsApp alert could not be sent (%s). Order is saved in data/orders.jsonl.",
            type(exc).__name__,
        )
        return False
    finally:
        if owns_session:
            await client.close()
