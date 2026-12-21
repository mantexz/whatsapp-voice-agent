"""Persistent JSONL storage for orders, complaints, refunds, and callbacks.

All customer-facing files live under `data/` (gitignored):
- orders.jsonl
- complaints.jsonl
- refunds.jsonl
- callbacks.jsonl

Owner WhatsApp alerts are attempted safely if configured; failures are logged
clearly and NEVER crash a live call or prevent saving records locally.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import secrets
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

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


def generate_order_id() -> str:
    """Return a short human-friendly order ID (e.g. 'ORD-4F9A12')."""
    return f"ORD-{secrets.token_hex(3).upper()}"


def mask_phone(phone: str | None) -> str:
    """Mask a phone number for privacy and logs (last 4 digits only)."""
    if not phone:
        return "unknown"
    digits = "".join(ch for ch in str(phone) if ch.isdigit())
    if len(digits) <= 4:
        return "****"
    return f"***{digits[-4:]}"


def _sync_append(path: Path, line: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(line)


def read_jsonl_sync(filename: str) -> list[dict[str, Any]]:
    """Read all valid JSON records from `data/{filename}`."""
    path = get_data_dir() / filename
    if not path.exists():
        return []
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                logger.warning("Skipping malformed JSON line in %s", path)
    return records


def _sync_write_all(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    tmp.replace(path)


def append_jsonl_sync(filename: str, record: dict[str, Any]) -> dict[str, Any]:
    """Synchronously append a timestamped JSON record to `data/{filename}`."""
    path = get_data_dir() / filename
    payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        **record,
    }
    _sync_append(path, json.dumps(payload, ensure_ascii=False) + "\n")
    return payload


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


async def read_jsonl(filename: str) -> list[dict[str, Any]]:
    """Asynchronously read all records from `data/{filename}`."""
    async with _WRITE_LOCK:
        return await asyncio.to_thread(read_jsonl_sync, filename)


async def update_order_record(order_id: str, updater: Any) -> dict[str, Any] | None:
    """Atomically update a matching order in `data/orders.jsonl`.

    `updater(record)` mutates and returns the updated dict. Returns None if not found.
    """
    path = get_data_dir() / "orders.jsonl"
    target_id = order_id.strip().upper()

    async with _WRITE_LOCK:
        def _do_update() -> dict[str, Any] | None:
            records = read_jsonl_sync("orders.jsonl")
            updated_record: dict[str, Any] | None = None
            for idx, rec in enumerate(records):
                if str(rec.get("order_id", "")).strip().upper() == target_id:
                    updated_record = updater(dict(rec))
                    records[idx] = updated_record
                    break
            if updated_record is not None:
                _sync_write_all(path, records)
            return updated_record

        return await asyncio.to_thread(_do_update)


async def save_order(order: dict[str, Any]) -> dict[str, Any]:
    """Append a confirmed order record with order_id and status to `data/orders.jsonl`."""
    record = {
        "order_id": order.get("order_id") or generate_order_id(),
        "status": order.get("status") or "preparing",
        "notes": order.get("notes") or [],
        **order,
    }
    path = await append_jsonl("orders.jsonl", record)
    logger.info(
        "Saved confirmed order %s to %s (items=%d, total=%s %s, caller=%s)",
        record["order_id"],
        path,
        len(record.get("items", [])),
        record.get("total"),
        record.get("currency", ""),
        mask_phone(record.get("caller_number")),
    )
    return record


async def save_complaint(
    *,
    customer_name: str,
    phone: str,
    issue: str,
    order_id: str = "",
    persona_id: str | None = None,
) -> dict[str, Any]:
    """Append a complaint record to `data/complaints.jsonl`."""
    record: dict[str, Any] = {
        "customer_name": customer_name or "unknown",
        "phone": phone or "unknown",
        "issue": issue,
        "order_id": order_id or "",
        "status": "open",
    }
    if persona_id:
        record["persona_id"] = persona_id
    path = await append_jsonl("complaints.jsonl", record)
    logger.info(
        "Recorded complaint in %s (order=%s, caller=%s)",
        path,
        order_id or "n/a",
        mask_phone(phone),
    )
    return record


async def save_refund(
    *,
    order_id: str,
    reason: str,
    caller_number: str = "unknown",
    persona_id: str | None = None,
) -> dict[str, Any]:
    """Append a refund request to `data/refunds.jsonl`."""
    record: dict[str, Any] = {
        "order_id": order_id or "unknown",
        "reason": reason,
        "caller_number": caller_number or "unknown",
        "status": "pending_review",
    }
    if persona_id:
        record["persona_id"] = persona_id
    path = await append_jsonl("refunds.jsonl", record)
    logger.info(
        "Recorded refund request in %s (order=%s, caller=%s)",
        path,
        order_id or "n/a",
        mask_phone(caller_number),
    )
    return record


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


async def _send_whatsapp_owner_payload(
    body: dict[str, Any],
    session: Any = None,
) -> bool:
    """POST a WhatsApp Cloud API message to OWNER_PHONE if credentials allow."""
    owner_phone = os.getenv("OWNER_PHONE", "").strip()
    token = os.getenv("WHATSAPP_TOKEN", "").strip()
    phone_number_id = os.getenv("WHATSAPP_PHONE_NUMBER_ID", "").strip()

    if not owner_phone:
        logger.info("OWNER_PHONE not set; record logged locally without WhatsApp alert.")
        return False

    if not token or not phone_number_id:
        logger.warning("WhatsApp credentials missing; owner alert skipped (saved locally).")
        return False

    try:
        import aiohttp
    except ImportError:
        logger.warning("aiohttp not installed; owner alert skipped (saved locally).")
        return False

    url = f"https://graph.facebook.com/{META_GRAPH_API_VERSION}/{phone_number_id}/messages"
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    }

    owns_session = session is None
    client = session or aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10))
    try:
        async with client.post(url, headers=headers, json=body) as resp:
            if 200 <= resp.status < 300:
                logger.info("Sent WhatsApp alert to owner (%s).", mask_phone(owner_phone))
                return True

            err_text = await resp.text()
            if "131047" in err_text or "re-engagement" in err_text.lower():
                logger.warning(
                    "Meta blocked free-form owner WhatsApp alert (outside 24h window). "
                    "Set WHATSAPP_OWNER_TEMPLATE_NAME with an approved template to alert anytime."
                )
            else:
                logger.warning(
                    "Owner WhatsApp alert failed (HTTP %s). Check Meta messaging rules/template.",
                    resp.status,
                )
            return False
    except Exception as exc:
        logger.warning("Owner WhatsApp alert failed (%s); saved locally.", type(exc).__name__)
        return False
    finally:
        if owns_session:
            await client.close()


async def notify_owner_text(message_text: str, session: Any = None) -> bool:
    """Best-effort WhatsApp text alert to OWNER_PHONE (for complaints/refunds/callbacks)."""
    owner_phone = os.getenv("OWNER_PHONE", "").strip()
    if not owner_phone:
        logger.info("OWNER_PHONE not set; owner alert logged locally only.")
        return False
    body = {
        "messaging_product": "whatsapp",
        "to": owner_phone,
        "type": "text",
        "text": {"body": message_text},
    }
    return await _send_whatsapp_owner_payload(body, session=session)


async def notify_owner_whatsapp(
    order: dict[str, Any],
    session: Any = None,
) -> bool:
    """Send the shop owner a WhatsApp order alert if Meta's rules allow it."""
    owner_phone = os.getenv("OWNER_PHONE", "").strip()
    template_name = os.getenv("WHATSAPP_OWNER_TEMPLATE_NAME", "").strip()
    template_lang = os.getenv("WHATSAPP_OWNER_TEMPLATE_LANG", "en").strip() or "en"

    if not owner_phone:
        logger.info("OWNER_PHONE not set; order logged locally without WhatsApp alert.")
        return False

    items_text = ", ".join(
        f"{item['qty']}x {item['name']}" for item in order.get("items", [])
    )
    notes_text = "; ".join(str(n) for n in (order.get("notes") or []))
    note_line = f"\nNotes: {notes_text}" if notes_text else ""

    summary = (
        f"New order {order.get('order_id', '')} for {order.get('business_name', 'shop')}:\n"
        f"Items: {items_text}\n"
        f"Total: {order.get('total')} {order.get('currency', '')} "
        f"(delivery: {order.get('delivery_area', '')}, fee: {order.get('delivery_fee', 0)})\n"
        f"Customer: {order.get('name', 'unknown')}\n"
        f"Address: {order.get('address', 'unknown')}\n"
        f"Caller: {mask_phone(order.get('caller_number'))}"
        f"{note_line}"
    )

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

    return await _send_whatsapp_owner_payload(body, session=session)
