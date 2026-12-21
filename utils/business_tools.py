"""Deterministic business-knowledge and order-management tool logic.

All tools work locally on CPU using `knowledge/business.yaml` and SQLite
(`data/shop.db`). Zero external APIs, zero hard-coded shop details, privacy-safe
(strictly authorizes existing-order reads and mutations by normalized active
caller number; never exposes full phone numbers or another customer's order).
"""

from __future__ import annotations

import asyncio
import re
from datetime import datetime, timezone
from typing import Any
from zoneinfo import ZoneInfo

from utils.order_parser import match_menu_item
from utils.storage import (
    find_orders_for_caller_sync,
    mask_phone,
    normalize_caller_number,
    notify_owner_text,
    save_callback_request,
    save_complaint,
    save_complaint_sync,
    save_refund,
    save_refund_sync,
    update_order_record_sync,
)


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", (text or "").lower())).strip()


def _parse_iso_dt(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except ValueError:
        return None


def _parse_minutes_since_midnight(time_str: str) -> int | None:
    """Parse '10:00 AM' or '21:30' into minutes since midnight."""
    cleaned = time_str.strip().upper()
    for fmt in ("%I:%M %p", "%I %p", "%H:%M"):
        try:
            dt = datetime.strptime(cleaned, fmt)
            return dt.hour * 60 + dt.minute
        except ValueError:
            continue
    return None


def _parse_time_range(range_str: str) -> tuple[int, int] | None:
    """Parse '10:00 AM - 10:00 PM' into (start_min, end_min)."""
    match = re.search(
        r"(\d{1,2}(?::\d{2})?\s*(?:AM|PM)?)\s*[-–to]+\s*(\d{1,2}(?::\d{2})?\s*(?:AM|PM)?)",
        range_str,
        flags=re.IGNORECASE,
    )
    if not match:
        return None
    start = _parse_minutes_since_midnight(match.group(1))
    end = _parse_minutes_since_midnight(match.group(2))
    if start is None or end is None:
        return None
    return start, end


def _get_shop_now(business: dict[str, Any], now: datetime | None = None) -> datetime:
    tz_name = str((business.get("shop") or {}).get("timezone", "")).strip()
    if tz_name:
        try:
            tz = ZoneInfo(tz_name)
            return now.astimezone(tz) if now else datetime.now(tz)
        except Exception:
            pass
    return now or datetime.now()


def _find_catalog_item(item_name: str, business: dict[str, Any]) -> dict[str, Any] | None:
    catalog = business.get("catalog_detailed") or []
    return match_menu_item(item_name, catalog)


def get_product_detail(product_name: str, business: dict[str, Any]) -> dict[str, Any]:
    """Return authoritative product/service details strictly from catalog_detailed."""
    item = _find_catalog_item(product_name, business)
    if item is None:
        return {
            "found": False,
            "product_name": product_name,
            "say": "Sorry, eka shop eken ahala kiyannam, owner will call you.",
            "needs_callback": True,
        }
    return {
        "found": True,
        "name": item.get("name"),
        "price": item.get("price"),
        "details": item.get("details"),
        "spicy_level": item.get("spicy_level"),
        "allergens": item.get("allergens"),
        "prep_time": item.get("prep_time"),
        "portion": item.get("portion"),
        "available": item.get("available", True),
        "out_of_stock": item.get("out_of_stock", False),
        "customizable": item.get("customizable", []),
        "needs_callback": False,
    }


def check_stock(item_name: str, business: dict[str, Any]) -> dict[str, Any]:
    """Check item availability / out_of_stock flag and suggest alternatives if unavailable."""
    catalog = business.get("catalog_detailed") or []
    item = _find_catalog_item(item_name, business)
    if item is None:
        return {
            "found": False,
            "item_name": item_name,
            "in_stock": False,
            "say": "Sorry, we don't have that. Let me check with the shop if you like.",
            "needs_callback": True,
        }

    available = bool(item.get("available", True)) and not bool(item.get("out_of_stock", False))
    alternatives = [
        str(entry["name"])
        for entry in catalog
        if entry.get("name") != item.get("name")
        and bool(entry.get("available", True))
        and not bool(entry.get("out_of_stock", False))
    ][:3]

    if not available:
        return {
            "found": True,
            "name": item.get("name"),
            "in_stock": False,
            "alternatives": alternatives,
            "say": f"Sorry, today {item.get('name')} eka iwarai. We have {', '.join(alternatives)}.",
        }
    return {
        "found": True,
        "name": item.get("name"),
        "in_stock": True,
        "price": item.get("price"),
        "prep_time": item.get("prep_time"),
    }


def check_open_status(business: dict[str, Any], now: datetime | None = None) -> dict[str, Any]:
    """Compare current shop time against opening_hours in business.yaml."""
    shop = business.get("shop") or {}
    hours = shop.get("opening_hours") or {}
    current = _get_shop_now(business, now)
    now_mins = current.hour * 60 + current.minute

    daily_range = str(hours.get("monday_sunday", "")).strip()
    parsed_daily = _parse_time_range(daily_range)
    is_open = True
    reason = "Open now"

    if parsed_daily:
        start_m, end_m = parsed_daily
        if not (start_m <= now_mins < end_m):
            is_open = False
            reason = f"Shop closed. Open {daily_range}."

    friday_break = str(hours.get("friday_prayer_break", "")).strip()
    if is_open and current.weekday() == 4 and friday_break:
        parsed_break = _parse_time_range(friday_break)
        if parsed_break and parsed_break[0] <= now_mins < parsed_break[1]:
            is_open = False
            reason = f"Closed for break ({friday_break})."

    return {
        "open": is_open,
        "current_time": current.strftime("%I:%M %p"),
        "opening_hours": daily_range,
        "friday_prayer_break": friday_break,
        "holidays": str(hours.get("holidays", "")),
        "address": str(shop.get("address", "")),
        "message": reason,
    }


def get_delivery_info(area: str, business: dict[str, Any]) -> dict[str, Any]:
    """Return delivery availability, fee, and ETA strictly from delivery_or_service."""
    dos = business.get("delivery_or_service") or {}
    norm_area = _normalize(area)
    if not norm_area:
        return {
            "delivers": None,
            "free_area": dos.get("free_area"),
            "extra_area": dos.get("extra_area"),
            "min_order_for_delivery": dos.get("min_order_for_delivery", 0),
        }

    dont_deliver = [str(a) for a in (dos.get("areas_we_dont_deliver") or [])]
    for blocked in dont_deliver:
        if _normalize(blocked) and (_normalize(blocked) in norm_area or norm_area in _normalize(blocked)):
            return {
                "delivers": False,
                "area": area,
                "message": f"Sorry, we don't deliver to {area}.",
                "areas_we_deliver": dos.get("areas_we_deliver", []),
            }

    free_area_desc = str(dos.get("free_area", ""))
    free_area_head = _normalize(free_area_desc.split("-")[0].replace("town", ""))
    deliver_list = [str(a) for a in (dos.get("areas_we_deliver") or [])]
    times = dos.get("delivery_time_minutes") or {}

    if free_area_head and free_area_head in norm_area:
        return {
            "delivers": True,
            "area": area,
            "fee": 0,
            "eta_minutes": times.get("free_area", 30),
            "min_order_for_delivery": dos.get("min_order_for_delivery", 0),
            "description": free_area_desc,
        }

    for allowed in deliver_list:
        if _normalize(allowed) and (_normalize(allowed) in norm_area or norm_area in _normalize(allowed)):
            return {
                "delivers": True,
                "area": area,
                "fee": dos.get("extra_fee", 0),
                "eta_minutes": times.get("extra_area", "45-60"),
                "min_order_for_delivery": dos.get("min_order_for_delivery", 0),
                "description": str(dos.get("extra_area", "")),
            }

    return {
        "delivers": False,
        "area": area,
        "message": f"Sorry, we don't have {area} in our delivery list. Let me check with the shop.",
        "areas_we_deliver": deliver_list,
        "needs_callback": True,
    }


def get_offer_info(business: dict[str, Any]) -> dict[str, Any]:
    """Return current offers, promo codes, and loyalty details from business.yaml."""
    offers = business.get("offers") or {}
    return {
        "current_offer": offers.get("current_offer", "No current offers."),
        "promo_codes": offers.get("promo_codes", []),
        "loyalty": offers.get("loyalty", "No loyalty program."),
    }


_GENERIC_ORDER_NOT_FOUND: dict[str, Any] = {
    "found": False,
    "status": "not found",
    "message": "Order not found.",
}


def get_order_status(
    caller_number: str | None,
    order_id: str | None = None,
    business: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return status and ETA ONLY for orders owned by the active caller number.

    Authorization rules:
    - Fails closed if `caller_number` is missing or cannot be normalized.
    - Ownership is enforced in SQL using the normalized active caller number.
    - Optional `order_id` selects only among orders owned by that caller; never
      grants access to another customer's order.
    - Never accepts names or phone suffixes as authorization.
    - Returns a generic "Order not found." response when no owned order matches
      so callers cannot probe whether another customer's order exists.
    - When a caller has multiple orders and supplies no `order_id`, returns only
      the most recent owned order and notes that an order ID can select earlier ones.
    """
    if normalize_caller_number(caller_number) is None:
        return dict(_GENERIC_ORDER_NOT_FOUND)

    clean_order_id = (order_id or "").strip() or None
    owned_orders = find_orders_for_caller_sync(caller_number, order_id=clean_order_id, limit=2)
    if not owned_orders:
        return dict(_GENERIC_ORDER_NOT_FOUND)

    rec = owned_orders[0]
    has_more = clean_order_id is None and len(owned_orders) > 1

    dos = (business or {}).get("delivery_or_service") or {}
    times = dos.get("delivery_time_minutes") or {}
    default_eta = f"{times.get('free_area', 30)} mins"
    if float(rec.get("delivery_fee", 0) or 0) > 0:
        default_eta = f"{times.get('extra_area', '45-60')} mins"

    items_summary = ", ".join(
        f"{i.get('qty', 1)}x {i.get('name', '')}" for i in (rec.get("items") or [])
    )
    response: dict[str, Any] = {
        "found": True,
        "order_id": rec.get("order_id"),
        "status": rec.get("status", "preparing"),
        "eta": rec.get("eta") or default_eta,
        "items_summary": items_summary,
        "total": rec.get("total"),
        "currency": rec.get("currency", ""),
        "notes": rec.get("notes", []),
    }
    if has_more:
        response["multiple_orders"] = True
        response["message"] = (
            "Showing your most recent order. Share an order ID to check an earlier order."
        )
    return response


def can_modify_order(record: dict[str, Any], window_minutes: int, now: datetime | None = None) -> bool:
    """Return True if the order timestamp is within the allowed modify/cancel window."""
    created = _parse_iso_dt(record.get("timestamp"))
    if created is None:
        return False
    current = now or datetime.now(timezone.utc)
    if current.tzinfo is None:
        current = current.replace(tzinfo=timezone.utc)
    age_seconds = (current - created).total_seconds()
    return age_seconds <= window_minutes * 60


def evaluate_cancel_order(
    order_id: str,
    business: dict[str, Any],
    *,
    caller_number: str | None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Check ownership and cancellation policy window for the active caller's order."""
    policies = business.get("policies") or {}
    window_min = int(policies.get("cancel_window_minutes", 5))
    owned = find_orders_for_caller_sync(caller_number, order_id=order_id, limit=1)
    if not owned:
        return {"found": False, "cancelled": False, "message": "Order not found."}
    rec = owned[0]
    if rec.get("status") == "cancelled":
        return {"found": True, "cancelled": True, "order_id": rec.get("order_id"), "message": "Order is already cancelled."}
    if not can_modify_order(rec, window_min, now=now):
        return {
            "found": True,
            "cancelled": False,
            "order_id": rec.get("order_id"),
            "policy": policies.get("cancel", ""),
            "message": f"Cannot cancel after {window_min} minutes. I can arrange a callback from the shop.",
            "needs_callback": True,
        }
    return {
        "found": True,
        "cancelled": True,
        "order_id": rec.get("order_id"),
        "message": f"Order {rec.get('order_id')} cancelled free of charge.",
    }


def cancel_order_for_caller_sync(
    caller_number: str | None,
    order_id: str,
    business: dict[str, Any],
    now: datetime | None = None,
) -> dict[str, Any]:
    """Atomically verify ownership, check policy window, and cancel in one SQLite txn."""
    policies = business.get("policies") or {}
    window_min = int(policies.get("cancel_window_minutes", 5))
    outcome: dict[str, Any] = {"found": False, "cancelled": False, "message": "Order not found."}

    def _cancel_txn(rec: dict[str, Any]) -> dict[str, Any]:
        nonlocal outcome
        if rec.get("status") == "cancelled":
            outcome = {
                "found": True,
                "cancelled": True,
                "order_id": rec.get("order_id"),
                "message": "Order is already cancelled.",
            }
            return rec
        if not can_modify_order(rec, window_min, now=now):
            outcome = {
                "found": True,
                "cancelled": False,
                "order_id": rec.get("order_id"),
                "policy": policies.get("cancel", ""),
                "message": f"Cannot cancel after {window_min} minutes. I can arrange a callback from the shop.",
                "needs_callback": True,
            }
            return rec
        updated = {**rec, "status": "cancelled"}
        outcome = {
            "found": True,
            "cancelled": True,
            "order_id": rec.get("order_id"),
            "message": f"Order {rec.get('order_id')} cancelled free of charge.",
        }
        return updated

    updated_row = update_order_record_sync(order_id, _cancel_txn, caller_number=caller_number)
    if updated_row is None:
        return {"found": False, "cancelled": False, "message": "Order not found."}
    return outcome


def update_saved_order_for_caller_sync(
    caller_number: str | None,
    order_id: str,
    changes: str,
    business: dict[str, Any],
    now: datetime | None = None,
) -> dict[str, Any]:
    """Atomically verify ownership, enforce change window, and record change in one txn."""
    policies = business.get("policies") or {}
    window_min = int(policies.get("order_change_window_minutes", 5))
    outcome: dict[str, Any] = {"updated": False, "found": False, "message": "Order not found."}

    def _change_txn(rec: dict[str, Any]) -> dict[str, Any]:
        nonlocal outcome
        if not can_modify_order(rec, window_min, now=now):
            outcome = {
                "updated": False,
                "found": True,
                "order_id": rec.get("order_id"),
                "policy": policies.get("order_change", ""),
                "message": f"Cannot change order after {window_min} minutes. Call shop or request callback.",
            }
            return rec
        notes = list(rec.get("notes") or [])
        if changes:
            notes.append(f"CHANGE: {changes}")
        updated = {**rec, "notes": notes}
        outcome = {
            "updated": True,
            "found": True,
            "order_id": rec.get("order_id"),
            "notes": notes,
        }
        return updated

    updated_row = update_order_record_sync(order_id, _change_txn, caller_number=caller_number)
    if updated_row is None:
        return {"updated": False, "found": False, "message": "Order not found."}
    return outcome


def append_order_note_for_caller_sync(
    caller_number: str | None,
    order_id: str,
    note: str,
) -> dict[str, Any]:
    """Atomically verify ownership and append a customization/allergy note."""
    clean_note = (note or "").strip()
    if not clean_note:
        return {"saved": False, "message": "Note cannot be empty."}

    def _append(rec: dict[str, Any]) -> dict[str, Any]:
        notes = list(rec.get("notes") or [])
        notes.append(clean_note)
        return {**rec, "notes": notes}

    updated = update_order_record_sync(order_id, _append, caller_number=caller_number)
    if updated is None:
        return {"saved": False, "found": False, "message": "Order not found."}
    return {"saved": True, "found": True, "order_id": updated["order_id"], "notes": updated.get("notes", [])}


def verify_order_ownership_sync(caller_number: str | None, order_id: str) -> dict[str, Any] | None:
    """Return the caller's owned order matching `order_id`, else None (fail closed)."""
    owned = find_orders_for_caller_sync(caller_number, order_id=order_id, limit=1)
    return owned[0] if owned else None


def record_complaint_sync(
    *,
    customer_name: str,
    phone: str,
    issue: str,
    order_id: str = "",
    business: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Persist complaint to SQLite and return policy guidance.

    General complaints (empty `order_id`) are always accepted. When `order_id`
    is supplied, ownership is verified against `phone` (the active caller number)
    before associating the order; foreign and nonexistent IDs return the same
    generic "Order not found." response.
    """
    clean_order_id = (order_id or "").strip()
    if clean_order_id:
        owned = verify_order_ownership_sync(phone, clean_order_id)
        if owned is None:
            return {"logged": False, "found": False, "message": "Order not found."}
        clean_order_id = str(owned["order_id"])

    entry = save_complaint_sync(
        customer_name=customer_name,
        phone=phone,
        issue=issue,
        order_id=clean_order_id,
    )
    policies = (business or {}).get("policies") or {}
    return {
        "logged": True,
        "id": entry.get("id"),
        "timestamp": entry["timestamp"],
        "policy": policies.get("complaint", ""),
        "late_delivery_policy": policies.get("late_delivery", ""),
        "phone_last4": mask_phone(phone),
    }


def record_refund_sync(
    *,
    order_id: str,
    reason: str,
    caller_number: str = "unknown",
    business: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Persist refund request to SQLite and return exact refund policy.

    General refund requests (empty `order_id`) are allowed. When `order_id` is
    provided, ownership is verified against `caller_number` before associating
    it; foreign and nonexistent IDs return the same generic "Order not found."
    """
    clean_order_id = (order_id or "").strip()
    if clean_order_id:
        owned = verify_order_ownership_sync(caller_number, clean_order_id)
        if owned is None:
            return {"logged": False, "found": False, "message": "Order not found."}
        clean_order_id = str(owned["order_id"])

    entry = save_refund_sync(
        order_id=clean_order_id,
        reason=reason,
        caller_number=caller_number,
    )
    policies = (business or {}).get("policies") or {}
    return {
        "logged": True,
        "id": entry.get("id"),
        "timestamp": entry["timestamp"],
        "order_id": clean_order_id,
        "refund_policy": policies.get("refund", ""),
        "message": "Refund request logged. The owner will call you back within 1 hour.",
    }


async def submit_complaint_async(
    *,
    caller_number: str | None,
    customer_name: str,
    issue: str,
    order_id: str = "",
    business: dict[str, Any] | None = None,
    persona_id: str | None = None,
    business_name: str = "shop",
    http_session: Any = None,
    notify_fn: Any = None,
) -> dict[str, Any]:
    """Validate ownership (if order_id given), save complaint + callback, and notify owner.

    When `order_id` is supplied and missing/foreign/unusable, fails closed BEFORE
    writing any complaint or callback or sending any owner alert.
    """
    clean_order_id = (order_id or "").strip()
    verified_order_id = ""
    if clean_order_id:
        owned = await asyncio.to_thread(verify_order_ownership_sync, caller_number, clean_order_id)
        if owned is None:
            return {"logged": False, "found": False, "message": "Order not found."}
        verified_order_id = str(owned["order_id"])

    active_caller = caller_number or "unknown"
    await save_complaint(
        customer_name=customer_name,
        phone=active_caller,
        issue=issue,
        order_id=verified_order_id,
        persona_id=persona_id,
    )
    await save_callback_request(
        caller_number=active_caller,
        reason=f"complaint:{issue[:120]}",
        persona_id=persona_id,
        notes=f"order_id={verified_order_id}" if verified_order_id else None,
    )
    alert = notify_fn or notify_owner_text
    await alert(
        f"COMPLAINT ({business_name}): order={verified_order_id or 'n/a'}, "
        f"caller={mask_phone(active_caller)}, issue={issue[:200]}",
        session=http_session,
    )
    policies = (business or {}).get("policies") or {}
    return {
        "logged": True,
        "callback_scheduled": True,
        "complaint_policy": policies.get("complaint", ""),
        "late_delivery_policy": policies.get("late_delivery", ""),
        "message": "Complaint logged. Owner will call you back in 10 minutes.",
    }


async def submit_refund_async(
    *,
    caller_number: str | None,
    reason: str,
    order_id: str = "",
    business: dict[str, Any] | None = None,
    persona_id: str | None = None,
    business_name: str = "shop",
    http_session: Any = None,
    notify_fn: Any = None,
) -> dict[str, Any]:
    """Validate ownership (if order_id given), save refund request, and notify owner.

    When `order_id` is supplied and missing/foreign/unusable, fails closed BEFORE
    writing any refund record or sending any owner alert.
    """
    clean_order_id = (order_id or "").strip()
    verified_order_id = ""
    if clean_order_id:
        owned = await asyncio.to_thread(verify_order_ownership_sync, caller_number, clean_order_id)
        if owned is None:
            return {"logged": False, "found": False, "message": "Order not found."}
        verified_order_id = str(owned["order_id"])

    active_caller = caller_number or "unknown"
    await save_refund(
        order_id=verified_order_id,
        reason=reason,
        caller_number=active_caller,
        persona_id=persona_id,
    )
    alert = notify_fn or notify_owner_text
    await alert(
        f"REFUND REQUEST ({business_name}): order={verified_order_id or 'n/a'}, "
        f"caller={mask_phone(active_caller)}, reason={reason[:200]}",
        session=http_session,
    )
    policies = (business or {}).get("policies") or {}
    return {
        "logged": True,
        "order_id": verified_order_id,
        "refund_policy": policies.get("refund", ""),
        "message": "Refund request logged. Owner will call you within 1 hour.",
    }
