"""Deterministic business-knowledge and order-management tool logic.

All 12 tools work locally on CPU using `knowledge/business.yaml` and JSONL files
under `data/`. Zero external APIs, zero hard-coded shop details, privacy-safe
(never exposes full phone numbers or another customer's address).
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any
from zoneinfo import ZoneInfo

from utils.order_parser import match_menu_item
from utils.storage import append_jsonl_sync, mask_phone, read_jsonl_sync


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


def _find_matching_order(phone_or_name: str) -> dict[str, Any] | None:
    """Find the most recent matching order without exposing full phone/address."""
    query = (phone_or_name or "").strip()
    if not query:
        return None
    norm_q = _normalize(query)
    digits_q = "".join(ch for ch in query if ch.isdigit())

    records = read_jsonl_sync("orders.jsonl")
    for rec in reversed(records):
        oid = str(rec.get("order_id", "")).strip().upper()
        if oid and oid == query.upper():
            return rec
        name_norm = _normalize(str(rec.get("name", "")))
        if norm_q and name_norm and (norm_q == name_norm or (len(norm_q) >= 3 and norm_q in name_norm)):
            return rec
        phone_digits = "".join(ch for ch in str(rec.get("caller_number", "")) if ch.isdigit())
        if len(digits_q) >= 4 and phone_digits.endswith(digits_q):
            return rec
    return None


def get_order_status(phone_or_name: str, business: dict[str, Any] | None = None) -> dict[str, Any]:
    """Look up order status and ETA in data/orders.jsonl (privacy-safe: last 4 digits only)."""
    rec = _find_matching_order(phone_or_name)
    if rec is None:
        return {"found": False, "status": "not found", "message": "No matching order found."}

    dos = (business or {}).get("delivery_or_service") or {}
    times = dos.get("delivery_time_minutes") or {}
    default_eta = f"{times.get('free_area', 30)} mins"
    if float(rec.get("delivery_fee", 0) or 0) > 0:
        default_eta = f"{times.get('extra_area', '45-60')} mins"

    items_summary = ", ".join(
        f"{i.get('qty', 1)}x {i.get('name', '')}" for i in (rec.get("items") or [])
    )
    return {
        "found": True,
        "order_id": rec.get("order_id"),
        "status": rec.get("status", "preparing"),
        "eta": rec.get("eta", default_eta),
        "items_summary": items_summary,
        "total": rec.get("total"),
        "currency": rec.get("currency", ""),
        "phone_last4": mask_phone(rec.get("caller_number")),
        "notes": rec.get("notes", []),
    }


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
    now: datetime | None = None,
) -> dict[str, Any]:
    """Check whether an order can be cancelled under the policy window."""
    policies = business.get("policies") or {}
    window_min = int(policies.get("cancel_window_minutes", 5))
    rec = _find_matching_order(order_id)
    if rec is None:
        return {"found": False, "cancelled": False, "message": "Order not found."}
    if rec.get("status") == "cancelled":
        return {"found": True, "cancelled": True, "message": "Order is already cancelled."}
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


def record_complaint_sync(
    *,
    customer_name: str,
    phone: str,
    issue: str,
    order_id: str = "",
    business: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Persist complaint to data/complaints.jsonl and return policy guidance."""
    entry = append_jsonl_sync(
        "complaints.jsonl",
        {
            "customer_name": customer_name or "unknown",
            "phone": phone or "unknown",
            "issue": issue,
            "order_id": order_id or "",
            "status": "open",
        },
    )
    policies = (business or {}).get("policies") or {}
    return {
        "logged": True,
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
    """Persist refund request to data/refunds.jsonl and return exact refund policy."""
    entry = append_jsonl_sync(
        "refunds.jsonl",
        {
            "order_id": order_id or "unknown",
            "reason": reason,
            "caller_number": caller_number or "unknown",
            "status": "pending_review",
        },
    )
    policies = (business or {}).get("policies") or {}
    return {
        "logged": True,
        "timestamp": entry["timestamp"],
        "order_id": order_id,
        "refund_policy": policies.get("refund", ""),
        "message": "Refund request logged. The owner will call you back within 1 hour.",
    }
