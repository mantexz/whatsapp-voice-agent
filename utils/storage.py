"""SQLite-backed persistent storage (WAL mode, stdlib only) + owner alerts.

Replaces JSONL rewrite loops with atomic SQLite transactions in `data/shop.db`:
- `orders`              confirmed orders with atomic status/note updates
- `complaints`          logged customer complaints
- `refunds`             logged refund requests
- `callbacks`           human callback requests
- `processed_webhooks`  Meta webhook retry deduplication (idempotency keys)

Includes online backup (`backup_database`) and retention cleanup (`prune_old_records`).
Owner WhatsApp alerts are best-effort and NEVER crash a call or block local writes.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import secrets
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from utils.observability import log_event, metrics

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
META_GRAPH_API_VERSION = "v22.0"

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS orders (
    order_id TEXT PRIMARY KEY,
    timestamp TEXT NOT NULL,
    status TEXT NOT NULL,
    caller_number TEXT,
    caller_number_norm TEXT,
    business_name TEXT,
    persona_id TEXT,
    name TEXT,
    address TEXT,
    delivery_area TEXT,
    delivery_fee REAL DEFAULT 0,
    subtotal REAL DEFAULT 0,
    total REAL DEFAULT 0,
    currency TEXT,
    eta TEXT,
    items_json TEXT NOT NULL,
    notes_json TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_orders_timestamp ON orders(timestamp);
CREATE INDEX IF NOT EXISTS idx_orders_caller ON orders(caller_number);

CREATE TABLE IF NOT EXISTS complaints (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    customer_name TEXT,
    phone TEXT,
    issue TEXT NOT NULL,
    order_id TEXT,
    status TEXT NOT NULL,
    persona_id TEXT
);

CREATE TABLE IF NOT EXISTS refunds (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    order_id TEXT,
    reason TEXT NOT NULL,
    caller_number TEXT,
    status TEXT NOT NULL,
    persona_id TEXT
);

CREATE TABLE IF NOT EXISTS callbacks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    caller_number TEXT,
    reason TEXT NOT NULL,
    persona_id TEXT,
    notes TEXT
);

CREATE TABLE IF NOT EXISTS processed_webhooks (
    idempotency_key TEXT PRIMARY KEY,
    received_at TEXT NOT NULL
);
"""


def get_data_dir() -> Path:
    """Return the configured data directory, creating it if needed."""
    raw = os.getenv("DATA_DIR", "data")
    data_dir = Path(raw)
    if not data_dir.is_absolute():
        data_dir = PROJECT_ROOT / data_dir
    data_dir.mkdir(parents=True, exist_ok=True)
    return data_dir


def get_db_path() -> Path:
    """Return the configured SQLite database file path."""
    raw = os.getenv("DB_PATH", "")
    if raw.strip():
        candidate = Path(raw.strip())
        return candidate if candidate.is_absolute() else PROJECT_ROOT / candidate
    return get_data_dir() / "shop.db"


def _ensure_orders_caller_norm(conn: sqlite3.Connection) -> None:
    """Safely migrate legacy SQLite DBs to include indexed `caller_number_norm`."""
    cols = {row["name"] for row in conn.execute("PRAGMA table_info(orders)").fetchall()}
    if "caller_number_norm" not in cols:
        conn.execute("ALTER TABLE orders ADD COLUMN caller_number_norm TEXT")
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_orders_caller_norm ON orders(caller_number_norm, timestamp DESC)"
    )
    missing_rows = conn.execute(
        "SELECT order_id, caller_number FROM orders WHERE caller_number_norm IS NULL"
    ).fetchall()
    for row in missing_rows:
        norm = normalize_caller_number(row["caller_number"])
        if norm is not None:
            conn.execute(
                "UPDATE orders SET caller_number_norm = ? WHERE order_id = ?",
                (norm, row["order_id"]),
            )


def _connect() -> sqlite3.Connection:
    """Open a WAL-mode SQLite connection with row factory and busy timeout."""
    db_path = get_db_path()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=5.0, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA busy_timeout=5000;")
    conn.execute("PRAGMA foreign_keys=ON;")
    conn.executescript(_SCHEMA_SQL)
    _ensure_orders_caller_norm(conn)
    return conn


def init_db() -> Path:
    """Ensure the SQLite database and schema exist."""
    conn = _connect()
    try:
        conn.execute("SELECT 1")
    finally:
        conn.close()
    return get_db_path()


def check_db_health() -> tuple[bool, str]:
    """Check SQLite readability and schema readiness."""
    try:
        conn = _connect()
        try:
            conn.execute("SELECT COUNT(*) FROM orders").fetchone()
        finally:
            conn.close()
        return True, "ok"
    except Exception as exc:
        metrics.inc("storage_failures")
        return False, type(exc).__name__


def generate_order_id() -> str:
    """Return a short human-friendly order ID (e.g. 'ORD-4F9A12')."""
    return f"ORD-{secrets.token_hex(3).upper()}"


def normalize_caller_number(phone: str | None) -> str | None:
    """Normalize a caller phone number to canonical digits for strict ownership checks.

    Strips formatting punctuation (`+`, spaces, `-`, `(`, `)`, `.`) and a leading
    `00` international prefix. Returns None when missing, synthetic (e.g.
    `unknown`, `browser-test`), containing letters, or shorter than 7 digits.
    Never performs suffix matching.
    """
    if not phone:
        return None
    raw = str(phone).strip()
    if not raw or raw.lower() in {"unknown", "anonymous", "private", "browser-test", "none", "null"}:
        return None
    if any(ch.isalpha() for ch in raw):
        return None
    digits = "".join(ch for ch in raw if ch.isdigit())
    if digits.startswith("00") and len(digits) > 4:
        digits = digits[2:]
    if len(digits) < 7:
        return None
    return digits


def mask_phone(phone: str | None) -> str:
    """Mask a phone number for privacy and logs (last 4 digits only)."""
    if not phone:
        return "unknown"
    digits = "".join(ch for ch in str(phone) if ch.isdigit())
    if len(digits) <= 4:
        return "****"
    return f"***{digits[-4:]}"


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _row_to_order(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "order_id": row["order_id"],
        "timestamp": row["timestamp"],
        "status": row["status"],
        "caller_number": row["caller_number"],
        "business_name": row["business_name"],
        "persona_id": row["persona_id"],
        "name": row["name"],
        "address": row["address"],
        "delivery_area": row["delivery_area"],
        "delivery_fee": row["delivery_fee"],
        "subtotal": row["subtotal"],
        "total": row["total"],
        "currency": row["currency"],
        "eta": row["eta"],
        "items": json.loads(row["items_json"] or "[]"),
        "notes": json.loads(row["notes_json"] or "[]"),
    }


# ---------------------------------------------------------------------------
# Idempotency for Meta webhook retries
# ---------------------------------------------------------------------------

def mark_webhook_processed_sync(idempotency_key: str) -> bool:
    """Return True if this webhook key is NEW and recorded; False if duplicate retry."""
    conn = _connect()
    try:
        cur = conn.execute(
            "INSERT OR IGNORE INTO processed_webhooks (idempotency_key, received_at) VALUES (?, ?)",
            (idempotency_key, _now_iso()),
        )
        return cur.rowcount == 1
    except Exception:
        metrics.inc("storage_failures")
        raise
    finally:
        conn.close()


async def mark_webhook_processed(idempotency_key: str) -> bool:
    return await asyncio.to_thread(mark_webhook_processed_sync, idempotency_key)


# ---------------------------------------------------------------------------
# Synchronous CRUD helpers (used by pure-Python business tools & tests)
# ---------------------------------------------------------------------------

def save_order_sync(order: dict[str, Any]) -> dict[str, Any]:
    """Insert a confirmed order atomically into SQLite."""
    caller_number = order.get("caller_number") or "unknown"
    caller_number_norm = normalize_caller_number(caller_number)
    record = {
        "order_id": order.get("order_id") or generate_order_id(),
        "timestamp": order.get("timestamp") or _now_iso(),
        "status": order.get("status") or "preparing",
        "caller_number": caller_number,
        "caller_number_norm": caller_number_norm,
        "business_name": order.get("business_name") or "",
        "persona_id": order.get("persona_id") or "",
        "name": order.get("name") or "",
        "address": order.get("address") or "",
        "delivery_area": order.get("delivery_area") or "",
        "delivery_fee": float(order.get("delivery_fee", 0) or 0),
        "subtotal": float(order.get("subtotal", 0) or 0),
        "total": float(order.get("total", 0) or 0),
        "currency": order.get("currency") or "",
        "eta": order.get("eta"),
        "items": list(order.get("items") or []),
        "notes": list(order.get("notes") or []),
    }
    conn = _connect()
    try:
        conn.execute(
            """
            INSERT INTO orders (
                order_id, timestamp, status, caller_number, caller_number_norm,
                business_name, persona_id, name, address, delivery_area,
                delivery_fee, subtotal, total, currency, eta, items_json, notes_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record["order_id"],
                record["timestamp"],
                record["status"],
                record["caller_number"],
                record["caller_number_norm"],
                record["business_name"],
                record["persona_id"],
                record["name"],
                record["address"],
                record["delivery_area"],
                record["delivery_fee"],
                record["subtotal"],
                record["total"],
                record["currency"],
                record["eta"],
                json.dumps(record["items"], ensure_ascii=False),
                json.dumps(record["notes"], ensure_ascii=False),
            ),
        )
        log_event(
            logger,
            "order_saved",
            order_id=record["order_id"],
            items_count=len(record["items"]),
            total=record["total"],
            currency=record["currency"],
        )
        return record
    except Exception:
        metrics.inc("storage_failures")
        raise
    finally:
        conn.close()


def find_orders_for_caller_sync(
    caller_number: str | None,
    order_id: str | None = None,
    limit: int = 2,
) -> list[dict[str, Any]]:
    """Query ONLY orders owned by the normalized active caller number in SQL.

    Fails closed (returns []) when `caller_number` is missing or unusable.
    When `order_id` is provided, it only narrows among orders already owned by
    that caller — an order ID alone never grants access.
    """
    norm_caller = normalize_caller_number(caller_number)
    if norm_caller is None:
        return []

    target_order_id = (order_id or "").strip().upper()
    conn = _connect()
    try:
        if target_order_id:
            rows = conn.execute(
                """
                SELECT * FROM orders
                WHERE caller_number_norm = ? AND UPPER(order_id) = ?
                ORDER BY timestamp DESC
                LIMIT 1
                """,
                (norm_caller, target_order_id),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT * FROM orders
                WHERE caller_number_norm = ?
                ORDER BY timestamp DESC
                LIMIT ?
                """,
                (norm_caller, max(1, int(limit))),
            ).fetchall()
        return [_row_to_order(r) for r in rows]
    finally:
        conn.close()


def list_orders_sync(limit: int = 200) -> list[dict[str, Any]]:
    """Return recent orders newest-first."""
    conn = _connect()
    try:
        rows = conn.execute(
            "SELECT * FROM orders ORDER BY timestamp DESC LIMIT ?",
            (int(limit),),
        ).fetchall()
        return [_row_to_order(r) for r in rows]
    finally:
        conn.close()


def update_order_record_sync(
    order_id: str,
    updater: Any,
    *,
    caller_number: str | None,
) -> dict[str, Any] | None:
    """Atomically verify caller ownership and update an order in one transaction.

    Fails closed (returns None without querying) when `caller_number` is missing
    or unusable, or when `order_id` does not belong to that caller.
    """
    norm_caller = normalize_caller_number(caller_number)
    target_id = (order_id or "").strip().upper()
    if norm_caller is None or not target_id:
        return None

    conn = _connect()
    try:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute(
            """
            SELECT * FROM orders
            WHERE caller_number_norm = ? AND UPPER(order_id) = ?
            """,
            (norm_caller, target_id),
        ).fetchone()
        if row is None:
            conn.execute("ROLLBACK")
            return None

        updated = updater(_row_to_order(row))
        cur = conn.execute(
            """
            UPDATE orders
            SET status = ?, notes_json = ?, items_json = ?, delivery_area = ?,
                delivery_fee = ?, subtotal = ?, total = ?, eta = ?
            WHERE caller_number_norm = ? AND UPPER(order_id) = ?
            """,
            (
                updated.get("status", row["status"]),
                json.dumps(updated.get("notes") or [], ensure_ascii=False),
                json.dumps(updated.get("items") or [], ensure_ascii=False),
                updated.get("delivery_area", row["delivery_area"]),
                float(updated.get("delivery_fee", row["delivery_fee"]) or 0),
                float(updated.get("subtotal", row["subtotal"]) or 0),
                float(updated.get("total", row["total"]) or 0),
                updated.get("eta", row["eta"]),
                norm_caller,
                target_id,
            ),
        )
        if cur.rowcount != 1:
            conn.execute("ROLLBACK")
            return None
        conn.execute("COMMIT")
        return updated
    except Exception:
        try:
            conn.execute("ROLLBACK")
        except sqlite3.Error:
            pass
        metrics.inc("storage_failures")
        raise
    finally:
        conn.close()


def save_complaint_sync(
    *,
    customer_name: str,
    phone: str,
    issue: str,
    order_id: str = "",
    persona_id: str | None = None,
) -> dict[str, Any]:
    record = {
        "timestamp": _now_iso(),
        "customer_name": customer_name or "unknown",
        "phone": phone or "unknown",
        "issue": issue,
        "order_id": order_id or "",
        "status": "open",
        "persona_id": persona_id or "",
    }
    conn = _connect()
    try:
        cur = conn.execute(
            """
            INSERT INTO complaints (timestamp, customer_name, phone, issue, order_id, status, persona_id)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record["timestamp"],
                record["customer_name"],
                record["phone"],
                record["issue"],
                record["order_id"],
                record["status"],
                record["persona_id"],
            ),
        )
        record["id"] = cur.lastrowid
        log_event(logger, "complaint_saved", complaint_id=cur.lastrowid, order_id=record["order_id"] or "n/a")
        return record
    except Exception:
        metrics.inc("storage_failures")
        raise
    finally:
        conn.close()


def list_complaints_sync(limit: int = 200) -> list[dict[str, Any]]:
    conn = _connect()
    try:
        rows = conn.execute("SELECT * FROM complaints ORDER BY id DESC LIMIT ?", (int(limit),)).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def save_refund_sync(
    *,
    order_id: str,
    reason: str,
    caller_number: str = "unknown",
    persona_id: str | None = None,
) -> dict[str, Any]:
    record = {
        "timestamp": _now_iso(),
        "order_id": order_id or "unknown",
        "reason": reason,
        "caller_number": caller_number or "unknown",
        "status": "pending_review",
        "persona_id": persona_id or "",
    }
    conn = _connect()
    try:
        cur = conn.execute(
            """
            INSERT INTO refunds (timestamp, order_id, reason, caller_number, status, persona_id)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                record["timestamp"],
                record["order_id"],
                record["reason"],
                record["caller_number"],
                record["status"],
                record["persona_id"],
            ),
        )
        record["id"] = cur.lastrowid
        log_event(logger, "refund_saved", refund_id=cur.lastrowid, order_id=record["order_id"])
        return record
    except Exception:
        metrics.inc("storage_failures")
        raise
    finally:
        conn.close()


def list_refunds_sync(limit: int = 200) -> list[dict[str, Any]]:
    conn = _connect()
    try:
        rows = conn.execute("SELECT * FROM refunds ORDER BY id DESC LIMIT ?", (int(limit),)).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def save_callback_sync(
    *,
    caller_number: str,
    reason: str,
    persona_id: str | None = None,
    notes: str | None = None,
) -> dict[str, Any]:
    record = {
        "timestamp": _now_iso(),
        "caller_number": caller_number or "unknown",
        "reason": reason,
        "persona_id": persona_id or "",
        "notes": notes or "",
    }
    conn = _connect()
    try:
        cur = conn.execute(
            """
            INSERT INTO callbacks (timestamp, caller_number, reason, persona_id, notes)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                record["timestamp"],
                record["caller_number"],
                record["reason"],
                record["persona_id"],
                record["notes"],
            ),
        )
        record["id"] = cur.lastrowid
        log_event(logger, "callback_saved", callback_id=cur.lastrowid, reason=reason)
        return record
    except Exception:
        metrics.inc("storage_failures")
        raise
    finally:
        conn.close()


def list_callbacks_sync(limit: int = 200) -> list[dict[str, Any]]:
    conn = _connect()
    try:
        rows = conn.execute("SELECT * FROM callbacks ORDER BY id DESC LIMIT ?", (int(limit),)).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Backup & retention policy
# ---------------------------------------------------------------------------

def backup_database(dest_path: Path | None = None) -> Path:
    """Create a consistent online backup of the SQLite database."""
    src_path = get_db_path()
    if dest_path is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        backup_dir = get_data_dir() / "backups"
        backup_dir.mkdir(parents=True, exist_ok=True)
        dest_path = backup_dir / f"shop_{stamp}.db"
    else:
        dest_path.parent.mkdir(parents=True, exist_ok=True)

    src = _connect()
    dst = sqlite3.connect(str(dest_path))
    try:
        src.backup(dst)
    finally:
        dst.close()
        src.close()
    log_event(logger, "db_backup_created", backup_file=dest_path.name)
    return dest_path


def prune_old_records(retention_days: int | None = None) -> dict[str, int]:
    """Delete records older than `retention_days` (default: DATA_RETENTION_DAYS or 90)."""
    days = retention_days if retention_days is not None else int(os.getenv("DATA_RETENTION_DAYS", "90"))
    cutoff = (datetime.now(timezone.utc) - timedelta(days=max(1, days))).isoformat()

    conn = _connect()
    try:
        conn.execute("BEGIN IMMEDIATE")
        counts = {
            "orders": conn.execute("DELETE FROM orders WHERE timestamp < ?", (cutoff,)).rowcount,
            "complaints": conn.execute("DELETE FROM complaints WHERE timestamp < ?", (cutoff,)).rowcount,
            "refunds": conn.execute("DELETE FROM refunds WHERE timestamp < ?", (cutoff,)).rowcount,
            "callbacks": conn.execute("DELETE FROM callbacks WHERE timestamp < ?", (cutoff,)).rowcount,
            "processed_webhooks": conn.execute(
                "DELETE FROM processed_webhooks WHERE received_at < ?",
                (cutoff,),
            ).rowcount,
        }
        conn.execute("COMMIT")
        log_event(logger, "db_retention_pruned", retention_days=days, deleted=counts)
        return counts
    except Exception:
        try:
            conn.execute("ROLLBACK")
        except sqlite3.Error:
            pass
        metrics.inc("storage_failures")
        raise
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Async wrappers used by the Pipecat pipeline
# ---------------------------------------------------------------------------

async def save_order(order: dict[str, Any]) -> dict[str, Any]:
    return await asyncio.to_thread(save_order_sync, order)


async def update_order_record(
    order_id: str,
    updater: Any,
    *,
    caller_number: str | None,
) -> dict[str, Any] | None:
    return await asyncio.to_thread(
        update_order_record_sync,
        order_id,
        updater,
        caller_number=caller_number,
    )


async def save_complaint(
    *,
    customer_name: str,
    phone: str,
    issue: str,
    order_id: str = "",
    persona_id: str | None = None,
) -> dict[str, Any]:
    return await asyncio.to_thread(
        save_complaint_sync,
        customer_name=customer_name,
        phone=phone,
        issue=issue,
        order_id=order_id,
        persona_id=persona_id,
    )


async def save_refund(
    *,
    order_id: str,
    reason: str,
    caller_number: str = "unknown",
    persona_id: str | None = None,
) -> dict[str, Any]:
    return await asyncio.to_thread(
        save_refund_sync,
        order_id=order_id,
        reason=reason,
        caller_number=caller_number,
        persona_id=persona_id,
    )


async def save_callback_request(
    *,
    caller_number: str,
    reason: str,
    persona_id: str | None = None,
    notes: str | None = None,
) -> dict[str, Any]:
    return await asyncio.to_thread(
        save_callback_sync,
        caller_number=caller_number,
        reason=reason,
        persona_id=persona_id,
        notes=notes,
    )


# ---------------------------------------------------------------------------
# Best-effort owner WhatsApp notifications
# ---------------------------------------------------------------------------

async def _send_whatsapp_owner_payload(body: dict[str, Any], session: Any = None) -> bool:
    owner_phone = os.getenv("OWNER_PHONE", "").strip()
    token = os.getenv("WHATSAPP_TOKEN", "").strip()
    phone_number_id = os.getenv("WHATSAPP_PHONE_NUMBER_ID", "").strip()

    if not owner_phone:
        logger.info("OWNER_PHONE not set; record saved locally without WhatsApp alert.")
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
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}

    owns_session = session is None
    client = session or aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10))
    try:
        async with client.post(url, headers=headers, json=body) as resp:
            if 200 <= resp.status < 300:
                log_event(logger, "owner_alert_sent")
                return True
            err_text = await resp.text()
            if "131047" in err_text or "re-engagement" in err_text.lower():
                log_event(logger, "owner_alert_blocked_24h_window", level=logging.WARNING)
            else:
                log_event(logger, "owner_alert_failed", level=logging.WARNING, http_status=resp.status)
            return False
    except Exception as exc:
        log_event(logger, "owner_alert_error", level=logging.WARNING, error_type=type(exc).__name__)
        return False
    finally:
        if owns_session:
            await client.close()


async def notify_owner_text(message_text: str, session: Any = None) -> bool:
    owner_phone = os.getenv("OWNER_PHONE", "").strip()
    if not owner_phone:
        return False
    body = {
        "messaging_product": "whatsapp",
        "to": owner_phone,
        "type": "text",
        "text": {"body": message_text},
    }
    return await _send_whatsapp_owner_payload(body, session=session)


async def notify_owner_whatsapp(order: dict[str, Any], session: Any = None) -> bool:
    owner_phone = os.getenv("OWNER_PHONE", "").strip()
    template_name = os.getenv("WHATSAPP_OWNER_TEMPLATE_NAME", "").strip()
    template_lang = os.getenv("WHATSAPP_OWNER_TEMPLATE_LANG", "en").strip() or "en"
    if not owner_phone:
        return False

    items_text = ", ".join(f"{item['qty']}x {item['name']}" for item in order.get("items", []))
    notes_text = "; ".join(str(n) for n in (order.get("notes") or []))
    note_line = f"\nNotes: {notes_text}" if notes_text else ""
    summary = (
        f"New order {order.get('order_id', '')} for {order.get('business_name', 'shop')}:\n"
        f"Items: {items_text}\n"
        f"Total: {order.get('total')} {order.get('currency', '')} "
        f"(delivery: {order.get('delivery_area', '')}, fee: {order.get('delivery_fee', 0)})\n"
        f"Customer: {order.get('name', 'unknown')}\n"
        f"Address: {order.get('address', 'unknown')}\n"
        f"Caller: {mask_phone(order.get('caller_number'))}{note_line}"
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
                            {"type": "text", "text": f"{order.get('total')} {order.get('currency', '')}"},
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
