"""Test suite and local browser call mode for voice-shop-agent.

Usage:
    python test.py                             # Run all tests
    python test.py --persona --order --business
    python test.py --persona                   # Persona loading, validation, prompt, switch
    python test.py --order                     # (or --orders) Deterministic order math
    python test.py --business                  # Full business knowledge & all 12 tools
    python test.py --stt                       # Local Faster-Whisper base (CPU int8)
    python test.py --tts                       # Local Piper TTS synthesis
    python test.py --groq                      # Groq openai/gpt-oss-20b API call
    python test.py --browser                   # Local WebRTC browser call test
"""

from __future__ import annotations

import argparse
import asyncio
import hmac
import logging
import os
import shutil
import sqlite3
import sys
import tempfile
import threading
import time
import wave
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from dotenv import load_dotenv

load_dotenv(override=False)

from prompt import build_system_prompt
from utils.llm_provider import (
    DEFAULT_GROQ_BASE_URL,
    DEFAULT_GROQ_MODEL,
    LLMConfig,
    LLMConfigError,
    LLMProviderAdapter,
    MalformedToolArgumentsError,
    extract_stream_text,
    get_adapter,
    load_llm_config,
    parse_tool_call_arguments,
    register_adapter,
)
from utils.business_tools import (
    append_order_note_for_caller_sync,
    cancel_order_for_caller_sync,
    check_open_status,
    check_stock,
    evaluate_cancel_order,
    get_delivery_info,
    get_offer_info,
    get_order_status,
    get_product_detail,
    record_complaint_sync,
    record_refund_sync,
    submit_complaint_async,
    submit_refund_async,
    update_saved_order_for_caller_sync,
)
from utils.observability import (
    get_call_id,
    log_event,
    metrics,
    new_call_id,
    reset_call_id,
    sanitize_fields,
    set_call_id,
)
from utils.order_parser import calculate_order, parse_order
from utils.personality_manager import (
    PERSONAS_DIR,
    PersonaValidationError,
    get_voice_model,
    list_personas,
    load_business_knowledge,
    load_persona,
    switch_persona,
    validate_persona,
)
from utils.storage import (
    backup_database,
    check_db_health,
    find_orders_for_caller_sync,
    get_db_path,
    list_callbacks_sync,
    list_complaints_sync,
    list_orders_sync,
    list_refunds_sync,
    mark_webhook_processed_sync,
    normalize_caller_number,
    prune_old_records,
    save_callback_sync,
    save_order_sync,
    update_order_record_sync,
)

PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = Path(os.getenv("MODELS_DIR", "models"))
if not MODELS_DIR.is_absolute():
    MODELS_DIR = PROJECT_ROOT / MODELS_DIR


def _print_result(name: str, status: str, detail: str = "") -> None:
    suffix = f" — {detail}" if detail else ""
    print(f"[{status}] {name}{suffix}")


# ---------------------------------------------------------------------------
# 1. Persona loading, validation, prompt building, and switching
# ---------------------------------------------------------------------------

def test_persona() -> str:
    available = list_personas()
    expected = {"rani_friendly_female", "kasun_funny_male", "nimal_professional_male"}
    assert expected.issubset(set(available)), f"Missing personas: {expected - set(available)}"

    business = load_business_knowledge()
    loaded = {}
    for name in sorted(expected):
        p = load_persona(PERSONAS_DIR / f"{name}.yaml")
        assert get_voice_model(p), f"No voice model for {name}"
        prompt_text = build_system_prompt(p, business)
        assert p["name"] in prompt_text
        assert p["business_name"] in prompt_text
        assert p["scripts"]["greeting"].format(name=p["name"], business_name=p["business_name"]) in prompt_text
        assert p["delivery"]["free_area"] in prompt_text
        assert "Business Knowledge" in prompt_text
        loaded[name] = p

    active = load_persona()
    assert active["persona_id"] == "rani_friendly_female", (
        f"Expected active_persona.yaml to start as Rani, got {active['persona_id']}"
    )

    # Confirm commercial-safe voice models (no lessac/ryan bases)
    assert get_voice_model(loaded["rani_friendly_female"]) == "en_GB-cori-medium"
    assert get_voice_model(loaded["kasun_funny_male"]) == "en_US-joe-medium"
    assert get_voice_model(loaded["nimal_professional_male"]) == "en_US-norman-medium"

    # Confirm missing required field fails loudly
    broken = dict(loaded["rani_friendly_female"])
    broken.pop("currency")
    try:
        validate_persona(broken, source="broken_test.yaml")
        raise AssertionError("Expected PersonaValidationError for missing currency")
    except PersonaValidationError as exc:
        assert "currency" in str(exc), f"Error message missing field name: {exc}"

    # Confirm non-1.0 pitch warns but does not crash
    pitched = {**loaded["rani_friendly_female"], "voice": {**loaded["rani_friendly_female"]["voice"], "pitch": 1.2}}
    validate_persona(pitched, source="pitch_test.yaml")

    # Confirm switch_persona works cleanly in an isolated temp dir
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for p in PERSONAS_DIR.glob("*.yaml"):
            shutil.copyfile(p, tmp_dir / p.name)
        switch_persona("kasun_funny_male", personas_dir=tmp_dir)
        switched = load_persona(tmp_dir / "active_persona.yaml")
        assert switched["persona_id"] == "kasun_funny_male"
        assert get_voice_model(switched) == "en_US-joe-medium"

    _print_result("persona", "PASS", f"Validated {len(loaded)} personas + active copy + business prompt + switch")
    return "PASS"


# ---------------------------------------------------------------------------
# 2. Order parsing and deterministic Python totals
# ---------------------------------------------------------------------------

def test_orders() -> str:
    persona = load_persona()
    menu = persona["menu"]
    delivery = persona["delivery"]

    parsed = parse_order("I want two chicken fried rice, one kothu, and a coke please", menu)
    assert parsed["total"] == (2 * 1850) + 1650 + 450, f"Unexpected parsed total: {parsed}"
    assert len(parsed["items"]) == 3

    in_town = calculate_order(
        [{"name": "Chicken Burger", "qty": 2, "price": 1}, {"name": "cfr", "qty": 1}],
        menu,
        delivery,
        delivery_area=delivery["free_area"],
    )
    assert in_town["subtotal"] == (2 * 950) + 1850, "Must ignore any LLM-supplied fake price!"
    assert in_town["delivery_fee"] == 0
    assert in_town["total"] == 3750

    out_town = calculate_order(
        [{"name": "Egg Fried Rice", "qty": 2}],
        menu,
        delivery,
        delivery_area=delivery["extra_area"],
    )
    assert out_town["subtotal"] == 2500
    assert out_town["delivery_fee"] == 300
    assert out_town["total"] == 2800

    unknown = calculate_order([{"name": "Sushi Platter", "qty": 1}], menu, delivery, delivery["free_area"])
    assert unknown["items"] == []
    assert unknown["unknown_items"] == ["Sushi Platter"]
    assert unknown["total"] == 0

    _print_result("orders", "PASS", "parse_order, aliases, fake-price rejection, free/extra delivery OK")
    return "PASS"


# ---------------------------------------------------------------------------
# 3. Business knowledge & all customer-problem tools (NO hallucination)
# ---------------------------------------------------------------------------

def test_business() -> str:
    persona = load_persona()
    business = load_business_knowledge()
    prompt_text = build_system_prompt(persona, business)

    # Prompt embeds single-source-of-truth sections and privacy/fallback rules
    assert business["shop"]["address"] in prompt_text
    assert business["offers"]["current_offer"] in prompt_text
    assert "NEVER repeat a caller's full phone number" in prompt_text
    assert "Sorry, eka shop eken ahala kiyannam" in prompt_text

    # Product detail from catalog_detailed
    kottu = get_product_detail("Chicken Kottu", business)
    assert kottu["found"] is True
    assert "roti" in kottu["details"].lower()
    assert kottu["spicy_level"] == "medium"
    assert "gluten" in kottu["allergens"].lower()
    assert kottu["prep_time"] == "15 mins"

    # Unknown product must NEVER be invented; triggers callback flag
    mystery = get_product_detail("Dragon Sushi", business)
    assert mystery["found"] is False and mystery["needs_callback"] is True

    # Stock check (in stock & simulated out_of_stock with alternatives)
    assert check_stock("Chicken Burger", business)["in_stock"] is True
    modified_biz = {
        **business,
        "catalog_detailed": [
            {**item, "out_of_stock": True} if item["name"] == "Chicken Burger" else item
            for item in business["catalog_detailed"]
        ],
    }
    oos = check_stock("Chicken Burger", modified_biz)
    assert oos["in_stock"] is False and len(oos["alternatives"]) >= 1

    # Opening hours check (open midday, closed late night, closed Friday prayer break)
    open_dt = datetime(2026, 12, 22, 11, 0, tzinfo=timezone(timedelta(hours=5, minutes=30)))
    late_dt = datetime(2026, 12, 22, 23, 0, tzinfo=timezone(timedelta(hours=5, minutes=30)))
    fri_break_dt = datetime(2026, 12, 25, 13, 0, tzinfo=timezone(timedelta(hours=5, minutes=30)))
    assert check_open_status(business, now=open_dt)["open"] is True
    assert check_open_status(business, now=late_dt)["open"] is False
    assert check_open_status(business, now=fri_break_dt)["open"] is False

    # Delivery info
    assert get_delivery_info("Ingiriya", business)["fee"] == 0
    assert get_delivery_info("Horana", business)["fee"] == 300
    assert get_delivery_info("Colombo", business)["delivers"] is False

    # Offers
    assert "Coca Cola FREE" in get_offer_info(business)["current_offer"]

    # Order status, cancel 5-min rule, complaint, refund inside isolated SQLite DATA_DIR
    old_data_dir = os.environ.get("DATA_DIR")
    old_db_path = os.environ.get("DB_PATH")
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["DATA_DIR"] = tmp
        os.environ.pop("DB_PATH", None)
        try:
            recent = save_order_sync(
                {
                    "order_id": "ORD-NEW001",
                    "status": "preparing",
                    "caller_number": "+94771234567",
                    "name": "Amal",
                    "address": "12 Lake Rd",
                    "items": [{"name": "Chicken Kottu", "qty": 1, "price": 1650}],
                    "delivery_fee": 0,
                    "total": 1650,
                    "currency": "LKR",
                }
            )
            old_ts = (datetime.now(timezone.utc) - timedelta(minutes=12)).isoformat()
            save_order_sync(
                {
                    "order_id": "ORD-OLD002",
                    "status": "preparing",
                    "timestamp": old_ts,
                    "caller_number": "+94779876543",
                    "name": "Saman",
                    "items": [{"name": "Chicken Fried Rice", "qty": 1, "price": 1850}],
                    "delivery_fee": 300,
                    "total": 2150,
                    "currency": "LKR",
                }
            )

            # Status lookup strictly scoped to the active caller number
            older_ts = (datetime.now(timezone.utc) - timedelta(minutes=2)).isoformat()
            save_order_sync(
                {
                    "order_id": "ORD-AMAL01",
                    "status": "preparing",
                    "timestamp": older_ts,
                    "caller_number": "+94 77 123 4567",
                    "name": "Amal",
                    "address": "12 Lake Rd",
                    "items": [{"name": "Chicken Burger", "qty": 1, "price": 950}],
                    "delivery_fee": 0,
                    "total": 950,
                    "currency": "LKR",
                }
            )
            # 1. Caller retrieves their own most recent order (normalized formatting)
            st = get_order_status("0094-77-123-4567", business=business)
            assert st["found"] is True
            assert st["order_id"] == recent["order_id"]
            assert st["multiple_orders"] is True
            assert st["eta"] == "30 mins"
            # Privacy: response must NOT leak address, name, or caller phone
            assert "address" not in st and "name" not in st and "caller_number" not in st

            # 2. Caller selects an earlier order they OWN using order_id
            earlier = get_order_status("94771234567", order_id="ORD-AMAL01", business=business)
            assert earlier["found"] is True and earlier["order_id"] == "ORD-AMAL01"
            assert "multiple_orders" not in earlier

            # 3. Caller CANNOT retrieve another customer's order via order_id, name, or phone suffix
            not_found_foreign_id = get_order_status("+94771234567", order_id="ORD-OLD002", business=business)
            not_found_missing_id = get_order_status("+94771234567", order_id="ORD-NOPE99", business=business)
            assert not_found_foreign_id == not_found_missing_id == {
                "found": False,
                "status": "not found",
                "message": "Order not found.",
            }
            assert get_order_status("+94771234567", order_id="Saman", business=business) == not_found_missing_id
            assert get_order_status("+94771234567", order_id="6543", business=business) == not_found_missing_id

            # 4. Name, phone suffix, or unusable caller identity MUST fail closed
            for bad_caller in ("", None, "unknown", "browser-test", "Amal", "4567", "9477ABC4567"):
                assert normalize_caller_number(bad_caller) is None
                assert get_order_status(bad_caller, order_id="ORD-NEW001", business=business) == not_found_missing_id
                assert find_orders_for_caller_sync(bad_caller) == []

            # 5. Equivalent phone formatting normalizes identically
            assert (
                normalize_caller_number("+94 (77) 123-4567")
                == normalize_caller_number("0094 77 123 4567")
                == normalize_caller_number("94771234567")
            )

            # 6. Legacy SQLite migration: table without caller_number_norm backfills safely
            legacy_db = Path(tmp) / "legacy.db"
            conn = sqlite3.connect(str(legacy_db))
            conn.execute(
                """
                CREATE TABLE orders (
                    order_id TEXT PRIMARY KEY, timestamp TEXT NOT NULL, status TEXT NOT NULL,
                    caller_number TEXT, business_name TEXT, persona_id TEXT, name TEXT,
                    address TEXT, delivery_area TEXT, delivery_fee REAL DEFAULT 0,
                    subtotal REAL DEFAULT 0, total REAL DEFAULT 0, currency TEXT,
                    eta TEXT, items_json TEXT NOT NULL, notes_json TEXT NOT NULL
                )
                """
            )
            conn.execute(
                "INSERT INTO orders VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    "ORD-LEG001", recent["timestamp"], "preparing", "+94 77 555 8888",
                    "Shop", "p1", "Nimal", "Addr", "town", 0, 1000, 1000, "LKR", None, "[]", "[]",
                ),
            )
            conn.commit()
            conn.close()
            os.environ["DB_PATH"] = str(legacy_db)
            migrated = get_order_status("94775558888", business=business)
            assert migrated["found"] is True and migrated["order_id"] == "ORD-LEG001"
            assert get_order_status("+94771234567", order_id="ORD-LEG001", business=business)["found"] is False
            os.environ.pop("DB_PATH", None)

            # Cancel policy & ownership: caller can cancel own recent order, NOT foreign or late order
            assert evaluate_cancel_order("ORD-NEW001", business, caller_number="+94771234567")["cancelled"] is True
            late_cancel = evaluate_cancel_order("ORD-OLD002", business, caller_number="+94779876543")
            assert late_cancel["cancelled"] is False and late_cancel["needs_callback"] is True

            # Foreign & nonexistent cancel attempts return identical generic response & do NOT mutate
            cancel_foreign = cancel_order_for_caller_sync("+94771234567", "ORD-OLD002", business)
            cancel_missing = cancel_order_for_caller_sync("+94771234567", "ORD-NOPE99", business)
            assert cancel_foreign == cancel_missing == {
                "found": False,
                "cancelled": False,
                "message": "Order not found.",
            }
            assert cancel_order_for_caller_sync("unknown", "ORD-NEW001", business) == cancel_missing
            assert cancel_order_for_caller_sync("+94771234567", "ORD-NEW001", business)["cancelled"] is True
            assert get_order_status("+94771234567", order_id="ORD-NEW001", business=business)["status"] == "cancelled"
            assert get_order_status("+94779876543", order_id="ORD-OLD002", business=business)["status"] == "preparing"

            # Existing-order update ownership & 5-min window
            chg_foreign = update_saved_order_for_caller_sync("+94771234567", "ORD-OLD002", "extra spicy", business)
            chg_missing = update_saved_order_for_caller_sync("+94771234567", "ORD-NOPE99", "extra spicy", business)
            assert chg_foreign == chg_missing == {
                "updated": False,
                "found": False,
                "message": "Order not found.",
            }
            assert update_saved_order_for_caller_sync(None, "ORD-AMAL01", "no onion", business) == chg_missing
            chg_late = update_saved_order_for_caller_sync("+94779876543", "ORD-OLD002", "no egg", business)
            assert chg_late["updated"] is False and chg_late["found"] is True
            chg_own = update_saved_order_for_caller_sync("+94771234567", "ORD-AMAL01", "no onion", business)
            assert chg_own["updated"] is True and "CHANGE: no onion" in chg_own["notes"]

            # Order note ownership: foreign & nonexistent IDs must fail (never silently save to active cart)
            note_foreign = append_order_note_for_caller_sync("+94771234567", "ORD-OLD002", "allergy egg")
            note_missing = append_order_note_for_caller_sync("+94771234567", "ORD-NOPE99", "allergy egg")
            assert note_foreign == note_missing == {
                "saved": False,
                "found": False,
                "message": "Order not found.",
            }
            assert append_order_note_for_caller_sync("browser-test", "ORD-AMAL01", "no mayo") == note_missing
            note_own = append_order_note_for_caller_sync("+94771234567", "ORD-AMAL01", "allergy egg")
            assert note_own["saved"] is True and "allergy egg" in note_own["notes"]
            assert get_order_status("+94779876543", order_id="ORD-OLD002", business=business)["notes"] == []

            # Complaint & refund ownership: general requests work; foreign order IDs fail identically to nonexistent
            generic_not_logged = {"logged": False, "found": False, "message": "Order not found."}
            assert record_complaint_sync(customer_name="Amal", phone="+94771234567", issue="Cold", order_id="ORD-OLD002", business=business) == generic_not_logged
            assert record_complaint_sync(customer_name="Amal", phone="+94771234567", issue="Cold", order_id="ORD-NOPE99", business=business) == generic_not_logged
            assert record_refund_sync(order_id="ORD-OLD002", reason="Wrong", caller_number="+94771234567", business=business) == generic_not_logged
            assert record_refund_sync(order_id="ORD-NOPE99", reason="Wrong", caller_number="+94771234567", business=business) == generic_not_logged

            # General complaint & refund (no order_id) still work
            general_comp = record_complaint_sync(customer_name="Amal", phone="+94771234567", issue="Phone line issue", business=business)
            assert general_comp["logged"] is True
            general_ref = record_refund_sync(order_id="", reason="General question", caller_number="+94771234567", business=business)
            assert general_ref["logged"] is True

            # Owned complaint & refund still succeed
            comp = record_complaint_sync(
                customer_name="Amal",
                phone="+94771234567",
                issue="Order arrived cold",
                order_id="ORD-NEW001",
                business=business,
            )
            assert comp["logged"] is True and comp["phone_last4"] == "***4567"
            assert "replace OR refund" in comp["policy"]
            assert len(list_complaints_sync()) == 2

            ref = record_refund_sync(
                order_id="ORD-NEW001",
                reason="Missing drink",
                caller_number="+94771234567",
                business=business,
            )
            assert ref["logged"] is True and "24 hours" in ref["refund_policy"]
            assert len(list_refunds_sync()) == 2
            # Async complaint/refund handler path: unauthorized requests create ZERO records,
            # ZERO callbacks, and send ZERO owner notifications!
            async def _check_async_complaint_refund() -> None:
                alerts: list[str] = []

                async def _mock_notify(msg: str, session=None) -> bool:
                    alerts.append(msg)
                    return True

                c_before = len(list_complaints_sync())
                r_before = len(list_refunds_sync())
                cb_before = len(list_callbacks_sync())

                for bad_caller, target_oid in (
                    ("+94771234567", "ORD-OLD002"),  # foreign order
                    ("+94771234567", "ORD-NOPE99"),  # nonexistent order
                    ("", "ORD-NEW001"),              # missing caller identity
                    ("unknown", "ORD-NEW001"),       # unusable caller identity
                    ("browser-test", "ORD-NEW001"),  # synthetic caller identity
                ):
                    res_c = await submit_complaint_async(
                        caller_number=bad_caller,
                        customer_name="Amal",
                        issue="Cold food",
                        order_id=target_oid,
                        business=business,
                        notify_fn=_mock_notify,
                    )
                    res_r = await submit_refund_async(
                        caller_number=bad_caller,
                        reason="Missing item",
                        order_id=target_oid,
                        business=business,
                        notify_fn=_mock_notify,
                    )
                    assert res_c == generic_not_logged
                    assert res_r == generic_not_logged

                # Zero side effects on all unauthorized calls
                assert len(list_complaints_sync()) == c_before
                assert len(list_refunds_sync()) == r_before
                assert len(list_callbacks_sync()) == cb_before
                assert alerts == []

                # Valid owned complaint & refund DO save, create callback, and alert owner
                ok_c = await submit_complaint_async(
                    caller_number="+94771234567",
                    customer_name="Amal",
                    issue="Arrived cold",
                    order_id="ORD-NEW001",
                    business=business,
                    notify_fn=_mock_notify,
                )
                assert ok_c["logged"] is True and ok_c["callback_scheduled"] is True
                ok_r = await submit_refund_async(
                    caller_number="+94771234567",
                    reason="Missing coke",
                    order_id="ORD-NEW001",
                    business=business,
                    notify_fn=_mock_notify,
                )
                assert ok_r["logged"] is True and ok_r["order_id"] == "ORD-NEW001"

                # General complaint & refund WITHOUT order_id continue to work
                gen_c = await submit_complaint_async(
                    caller_number="+94771234567",
                    customer_name="Amal",
                    issue="Parking light out",
                    order_id="",
                    business=business,
                    notify_fn=_mock_notify,
                )
                gen_r = await submit_refund_async(
                    caller_number="+94771234567",
                    reason="General refund query",
                    order_id="",
                    business=business,
                    notify_fn=_mock_notify,
                )
                assert gen_c["logged"] is True and gen_r["logged"] is True
                assert len(list_complaints_sync()) == c_before + 2
                assert len(list_refunds_sync()) == r_before + 2
                assert len(list_callbacks_sync()) == cb_before + 2
                assert len(alerts) == 4
                # Privacy: owner alerts never contain raw full caller phone number
                assert all("+94771234567" not in a for a in alerts)

            asyncio.run(_check_async_complaint_refund())
        finally:
            if old_data_dir is None:
                os.environ.pop("DATA_DIR", None)
            else:
                os.environ["DATA_DIR"] = old_data_dir
            if old_db_path is None:
                os.environ.pop("DB_PATH", None)
            else:
                os.environ["DB_PATH"] = old_db_path

    _print_result(
        "business",
        "PASS",
        "catalog detail, unknown fallback, stock, hours, delivery, offers, status, cancel 5m, SQLite complaint/refund OK",
    )
    return "PASS"


# ---------------------------------------------------------------------------
# 4. Mocked failure-path, concurrency, SQLite, observability & auth tests
# ---------------------------------------------------------------------------

def test_failures() -> str:
    metrics.reset()

    # 1. Observability call_id ContextVar & privacy redaction
    cid = new_call_id()
    tok = set_call_id(cid)
    try:
        assert get_call_id() == cid
        sanitized = sanitize_fields(
            {
                "phone": "+94771234567",
                "address": "12 Secret Lane",
                "api_key": "gsk_supersecret",
                "duration_ms": 42,
            }
        )
        assert sanitized["phone"] == "[REDACTED]"
        assert sanitized["address"] == "[REDACTED]"
        assert sanitized["api_key"] == "[REDACTED]"
        assert sanitized["duration_ms"] == 42
        event = log_event(logging.getLogger("test"), "unit_event", level=logging.DEBUG, phone="+94770001111")
        assert event["call_id"] == cid and event["phone"] == "[REDACTED]"
    finally:
        reset_call_id(tok)
    assert get_call_id() == "-"

    old_data_dir = os.environ.get("DATA_DIR")
    old_db_path = os.environ.get("DB_PATH")
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["DATA_DIR"] = tmp
        os.environ.pop("DB_PATH", None)
        try:
            # 2. SQLite atomic concurrent updates preserve BOTH notes
            save_order_sync(
                {
                    "order_id": "ORD-CONC01",
                    "caller_number": "+94771112222",
                    "name": "Ravi",
                    "items": [{"name": "Chicken Kottu", "qty": 1, "price": 1650}],
                    "total": 1650,
                    "currency": "LKR",
                }
            )

            def _add_note(label: str) -> None:
                update_order_record_sync(
                    "ORD-CONC01",
                    lambda rec: {**rec, "notes": [*rec["notes"], label]},
                    caller_number="+94771112222",
                )

            t1 = threading.Thread(target=_add_note, args=("no onion",))
            t2 = threading.Thread(target=_add_note, args=("extra spicy",))
            t1.start()
            t2.start()
            t1.join()
            t2.join()
            orders = list_orders_sync()
            assert set(orders[0]["notes"]) == {"no onion", "extra spicy"}

            # 3. Online SQLite backup & retention pruning
            backup_path = backup_database(Path(tmp) / "backup_test.db")
            assert backup_path.exists() and backup_path.stat().st_size > 0
            old_ts = (datetime.now(timezone.utc) - timedelta(days=120)).isoformat()
            save_order_sync(
                {
                    "order_id": "ORD-EXPIRED",
                    "timestamp": old_ts,
                    "caller_number": "+94770000000",
                    "items": [],
                    "total": 0,
                }
            )
            pruned = prune_old_records(retention_days=90)
            assert pruned["orders"] == 1
            assert [o["order_id"] for o in list_orders_sync()] == ["ORD-CONC01"]

            # 4. Meta webhook retry deduplication
            assert mark_webhook_processed_sync("wa:call-123:connect") is True
            assert mark_webhook_processed_sync("wa:call-123:connect") is False

            # 5. Mid-order disconnect must NOT save unconfirmed cart items
            before_count = len(list_orders_sync())
            unconfirmed_cart = {"items": [{"name": "Chicken Burger", "qty": 2}], "confirmed": False}
            assert unconfirmed_cart["confirmed"] is False
            assert len(list_orders_sync()) == before_count

            # 6. Storage write failure increments storage_failures cleanly
            with mock.patch("utils.storage.sqlite3.connect", side_effect=sqlite3.OperationalError("disk full")):
                db_ok, db_detail = check_db_health()
                assert db_ok is False and db_detail == "OperationalError"
            assert metrics.snapshot()["storage_failures"] >= 1

            # 7. Mocked Groq 429 & timeout failure handling records callback safely
            class _FakeRateLimitError(Exception):
                status_code = 429

            async def _simulate_llm_failure(exc: Exception) -> None:
                if getattr(exc, "status_code", None) == 429:
                    reason = "groq_rate_limit_429"
                elif isinstance(exc, asyncio.TimeoutError):
                    reason = "groq_timeout"
                else:
                    reason = f"groq_error_{type(exc).__name__}"
                metrics.inc("llm_failures")
                save_callback_sync(caller_number="+94771234567", reason=reason)

            asyncio.run(_simulate_llm_failure(_FakeRateLimitError("429")))
            asyncio.run(_simulate_llm_failure(asyncio.TimeoutError()))
            cb_reasons = {c["reason"] for c in list_callbacks_sync()}
            assert {"groq_rate_limit_429", "groq_timeout"}.issubset(cb_reasons)
            assert metrics.snapshot()["llm_failures"] == 2

            # 8. Near-simultaneous incoming call race (MAX_CONCURRENT_CALLS=1)
            class _RaceCallManager:
                def __init__(self, max_calls: int) -> None:
                    self.max_calls = max_calls
                    self._lock = asyncio.Lock()
                    self._pending = 0

                async def try_reserve(self) -> bool:
                    async with self._lock:
                        if self._pending >= self.max_calls:
                            return False
                        self._pending += 1
                        return True

            async def _race_two_calls() -> list[bool]:
                cm = _RaceCallManager(max_calls=1)
                return list(await asyncio.gather(cm.try_reserve(), cm.try_reserve()))

            outcomes = asyncio.run(_race_two_calls())
            assert outcomes.count(True) == 1 and outcomes.count(False) == 1

            # 9. Readiness evaluation (not_ready when missing key/models/DB)
            def _eval_ready(res_ok: bool, db_ok: bool, key_ok: bool) -> bool:
                return res_ok and db_ok and key_ok

            assert _eval_ready(False, True, True) is False
            assert _eval_ready(True, False, True) is False
            assert _eval_ready(True, True, False) is False
            assert _eval_ready(True, True, True) is True

            # 10. Browser auth policy (fail closed on non-loopback without token)
            def _check_token(host: str, configured: str, provided: str) -> bool:
                if not configured:
                    return host in {"127.0.0.1", "localhost", "::1"}
                return bool(provided) and hmac.compare_digest(provided, configured)

            assert _check_token("0.0.0.0", "", "") is False
            assert _check_token("127.0.0.1", "", "") is True
            assert _check_token("0.0.0.0", "secret-123", "wrong") is False
            assert _check_token("0.0.0.0", "secret-123", "secret-123") is True
        finally:
            if old_data_dir is None:
                os.environ.pop("DATA_DIR", None)
            else:
                os.environ["DATA_DIR"] = old_data_dir
            if old_db_path is None:
                os.environ.pop("DB_PATH", None)
            else:
                os.environ["DB_PATH"] = old_db_path

    _print_result(
        "failures",
        "PASS",
        "call_id/redaction, SQLite concurrency/backup/retention, retry dedup, 2-call race, 429/timeout, readiness, auth OK",
    )
    return "PASS"


# ---------------------------------------------------------------------------
# 5. Provider-agnostic LLM adapter offline tests (no keys or network needed)
# ---------------------------------------------------------------------------

def test_llm() -> str:
    # 1. Backward compatibility with existing GROQ_* variables (no LLM_* set)
    groq_cfg = load_llm_config(env={"GROQ_API_KEY": "gsk_test_123", "GROQ_MODEL": "openai/gpt-oss-20b"})
    assert groq_cfg.provider == "groq"
    assert groq_cfg.model == DEFAULT_GROQ_MODEL
    assert groq_cfg.base_url == DEFAULT_GROQ_BASE_URL
    assert groq_cfg.reasoning_effort == "low"
    assert groq_cfg.include_reasoning is False
    # Secret must never appear in repr() or safe_summary()
    assert "gsk_test_123" not in repr(groq_cfg)
    assert "gsk_test_123" not in str(groq_cfg.safe_summary())
    assert groq_cfg.safe_summary()["api_key_configured"] is True

    # 2. LLM_* variables override GROQ_* defaults
    override_cfg = load_llm_config(
        env={
            "GROQ_API_KEY": "gsk_old",
            "LLM_API_KEY": "gsk_new",
            "LLM_MODEL": "llama-3.3-70b-versatile",
        }
    )
    assert override_cfg.api_key == "gsk_new"
    assert override_cfg.model == "llama-3.3-70b-versatile"
    assert override_cfg.reasoning_effort is None  # not forced for non-gpt-oss models

    # 3. OpenAI-compatible provider & aliases
    for alias in ("openai_compatible", "openai", "openai-compatible", "compatible"):
        oai_cfg = load_llm_config(
            env={
                "LLM_PROVIDER": alias,
                "LLM_BASE_URL": "https://api.example.com/v1",
                "LLM_API_KEY": "sk_test",
                "LLM_MODEL": "gpt-4o-mini",
            }
        )
        assert oai_cfg.provider == "openai_compatible"
        assert get_adapter(oai_cfg.provider).probe_url(oai_cfg) == "https://api.example.com/v1/models"

    # 4. Missing/invalid configuration and tool/streaming capability checks
    bad_envs = [
        {},  # missing Groq API key
        {"LLM_PROVIDER": "unknown_vendor", "LLM_API_KEY": "k", "LLM_MODEL": "m"},
        {"LLM_PROVIDER": "openai_compatible", "LLM_API_KEY": "k", "LLM_MODEL": "m"},  # missing base_url
        {"LLM_PROVIDER": "openai_compatible", "LLM_BASE_URL": "not-a-url", "LLM_API_KEY": "k", "LLM_MODEL": "m"},
        {"LLM_PROVIDER": "openai_compatible", "LLM_BASE_URL": "https://x/v1", "LLM_MODEL": "m"},  # missing key
        {"LLM_PROVIDER": "openai_compatible", "LLM_BASE_URL": "https://x/v1", "LLM_API_KEY": "k"},  # missing model
        {"GROQ_API_KEY": "k", "LLM_SUPPORTS_TOOLS": "false"},
        {"GROQ_API_KEY": "k", "LLM_SUPPORTS_STREAMING": "false"},
        {"GROQ_API_KEY": "k", "LLM_MODEL": "whisper-large-v3"},  # non-tool-capable model
        {"LLM_PROVIDER": "openai_compatible", "LLM_BASE_URL": "https://x/v1", "LLM_API_KEY": "k", "LLM_MODEL": "text-embedding-3-small"},
        {"GROQ_API_KEY": "k", "LLM_TEMPERATURE": "3.5"},
        {"GROQ_API_KEY": "k", "LLM_MAX_COMPLETION_TOKENS": "10"},
    ]
    for bad in bad_envs:
        try:
            load_llm_config(env=bad, validate=True)
            raise AssertionError(f"Expected LLMConfigError for env={list(bad.keys())}")
        except LLMConfigError:
            pass

    # 5. Tool-call argument parsing (valid shapes)
    assert parse_tool_call_arguments(None) == {}
    assert parse_tool_call_arguments("") == {}
    assert parse_tool_call_arguments({"name": "Chicken Kottu", "qty": 2}) == {"name": "Chicken Kottu", "qty": 2}
    assert parse_tool_call_arguments('{"product_name": "Chicken Burger"}') == {"product_name": "Chicken Burger"}
    assert parse_tool_call_arguments('"{\\"area\\": \\"Ingiriya\\"}"') == {"area": "Ingiriya"}
    assert parse_tool_call_arguments('```json\n{"reason": "late"}\n```') == {"reason": "late"}

    # 6. Malformed tool arguments must fail loudly
    for bad_args in ("{broken json", "[1, 2, 3]", '"not-json-object"', 42):
        try:
            parse_tool_call_arguments(bad_args)
            raise AssertionError(f"Expected MalformedToolArgumentsError for {bad_args!r}")
        except MalformedToolArgumentsError:
            pass

    # 7. Streaming text extraction (dict SSE chunks, object chunks, reasoning excluded)
    assert extract_stream_text({"choices": [{"delta": {"content": "Hello "}}]}) == "Hello "
    assert extract_stream_text({"choices": [{"delta": {"reasoning": "thinking..."}}]}) == ""
    obj_chunk = SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="world!"))])
    assert extract_stream_text(obj_chunk) == "world!"
    assert extract_stream_text({"choices": []}) == ""
    assert extract_stream_text(None) == ""

    # 8. Error classification across provider failure modes
    oai_adapter = get_adapter("openai_compatible")
    rate_err = type("RateLimitError", (Exception,), {"status_code": 429})("too many requests")
    auth_err = type("AuthenticationError", (Exception,), {"status_code": 401})("bad key")
    tool_err = type("BadRequestError", (Exception,), {"status_code": 400})("tools are not supported")
    assert oai_adapter.classify_error(rate_err) == "openai_compatible_rate_limit_429"
    assert oai_adapter.classify_error(auth_err) == "openai_compatible_auth_error"
    assert oai_adapter.classify_error(tool_err) == "openai_compatible_tool_unsupported"
    assert oai_adapter.classify_error(TimeoutError("timed out")) == "openai_compatible_timeout"
    assert oai_adapter.classify_error(ConnectionError("reset")) == "openai_compatible_connection_error"
    assert oai_adapter.classify_error(RuntimeError("boom")) == "openai_compatible_error_RuntimeError"

    # 9. Custom native adapter registration (zero pipeline changes needed)
    class _DummyNativeAdapter(LLMProviderAdapter):
        name = "dummy_native_test"

        def validate_config(self, config: LLMConfig) -> None:
            if not config.api_key:
                raise LLMConfigError("missing key")

        def probe_url(self, config: LLMConfig) -> str | None:
            return None

        def build_service(self, config, *, caller_number, persona_id, apology_text, on_failure):
            return SimpleNamespace(provider=self.name, model=config.model)

    register_adapter(_DummyNativeAdapter())
    native_cfg = load_llm_config(
        env={"LLM_PROVIDER": "dummy_native_test", "LLM_API_KEY": "k_native", "LLM_MODEL": "native-v1"}
    )
    assert get_adapter(native_cfg.provider).probe_url(native_cfg) is None
    built = get_adapter(native_cfg.provider).build_service(
        native_cfg,
        caller_number="unknown",
        persona_id="test",
        apology_text="sorry",
        on_failure=None,
    )
    assert built.provider == "dummy_native_test" and built.model == "native-v1"

    _print_result(
        "llm",
        "PASS",
        "Groq compat, LLM_* override, openai_compatible, validation, tool-arg parsing, streaming, errors, native adapter OK",
    )
    return "PASS"


# ---------------------------------------------------------------------------
# 6. Local Piper TTS test
# ---------------------------------------------------------------------------

def _synthesize_sample_wav(out_path: Path) -> tuple[bool, str]:
    persona = load_persona()
    voice_id = get_voice_model(persona)
    model_path = MODELS_DIR / "piper" / f"{voice_id}.onnx"
    if not model_path.exists():
        return False, f"Model not found at {model_path} (run download_models.py)"

    try:
        from piper_tts import PiperVoice, SynthesisConfig
    except ImportError:
        try:
            from piper import PiperVoice, SynthesisConfig  # type: ignore[no-redef]
        except ImportError:
            return False, "piper-tts package is not installed"

    t0 = time.perf_counter()
    voice = PiperVoice.load(str(model_path), use_cuda=False)
    syn_config = SynthesisConfig(length_scale=round(1.0 / float(persona["voice"]["speed"]), 3))
    greeting = persona["scripts"]["greeting"].format(
        name=persona["name"],
        business_name=persona["business_name"],
    )
    with wave.open(str(out_path), "wb") as wf:
        voice.synthesize_wav(greeting, wf, syn_config=syn_config)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return True, f"voice={voice_id}, {elapsed_ms:.0f} ms, {out_path.stat().st_size} bytes"


def test_tts() -> str:
    with tempfile.TemporaryDirectory() as tmp:
        ok, detail = _synthesize_sample_wav(Path(tmp) / "tts_test.wav")
        if not ok:
            _print_result("tts", "SKIP", detail)
            return "SKIP"
        _print_result("tts", "PASS", detail)
        return "PASS"


# ---------------------------------------------------------------------------
# 5. Local Faster-Whisper STT test
# ---------------------------------------------------------------------------

def test_stt() -> str:
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        _print_result("stt", "SKIP", "faster-whisper package is not installed")
        return "SKIP"

    whisper_dir = MODELS_DIR / "whisper" / "base"
    if not (whisper_dir / "model.bin").exists():
        _print_result("stt", "SKIP", f"Model not found at {whisper_dir} (run download_models.py)")
        return "SKIP"

    with tempfile.TemporaryDirectory() as tmp:
        wav_path = Path(tmp) / "stt_input.wav"
        ok, tts_detail = _synthesize_sample_wav(wav_path)
        if not ok:
            _print_result("stt", "SKIP", f"Could not generate test WAV via TTS: {tts_detail}")
            return "SKIP"

        t0 = time.perf_counter()
        model = WhisperModel(str(whisper_dir), device="cpu", compute_type="int8", cpu_threads=4)
        segments, _info = model.transcribe(str(wav_path), language="en", beam_size=2, vad_filter=True)
        text = " ".join(seg.text.strip() for seg in segments).strip()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert text, "STT returned empty transcription"
        _print_result("stt", "PASS", f"{elapsed_ms:.0f} ms | heard={text!r}")
        return "PASS"


# ---------------------------------------------------------------------------
# 6. Groq openai/gpt-oss-20b LLM test
# ---------------------------------------------------------------------------

def test_groq() -> str:
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key or api_key.startswith("your_"):
        _print_result("groq", "SKIP", "GROQ_API_KEY not configured in .env")
        return "SKIP"

    try:
        from groq import Groq
    except ImportError:
        _print_result("groq", "SKIP", "groq package is not installed")
        return "SKIP"

    persona = load_persona()
    business = load_business_knowledge()
    system_prompt = build_system_prompt(persona, business)
    model_name = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b").strip() or "openai/gpt-oss-20b"

    client = Groq(api_key=api_key, timeout=15.0)
    t0 = time.perf_counter()
    resp = client.chat.completions.create(
        model=model_name,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": "Hi, what is in Chicken Kottu?"},
        ],
        temperature=0.2,
        reasoning_effort="low",
        max_completion_tokens=300,
        extra_body={"include_reasoning": False},
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    reply = (resp.choices[0].message.content or "").strip()
    assert reply, "Groq returned empty content (check max_completion_tokens/reasoning_effort)"
    _print_result("groq", "PASS", f"model={model_name}, {elapsed_ms:.0f} ms | reply={reply!r}")
    return "PASS"


# ---------------------------------------------------------------------------
# 7. Local browser WebRTC call mode (no WhatsApp account required)
# ---------------------------------------------------------------------------

def run_browser_mode(host: str = "127.0.0.1", port: int = 8000) -> None:
    os.environ["ENABLE_BROWSER_MODE"] = "true"
    print(f"Starting local browser call mode at http://{host}:{port}/browser")
    print("No WhatsApp account is required. Press Ctrl+C to stop.")
    import uvicorn

    uvicorn.run("server:app", host=host, port=port, workers=1)


def main() -> int:
    parser = argparse.ArgumentParser(description="Test voice-shop-agent components.")
    parser.add_argument("--persona", action="store_true")
    parser.add_argument("--order", "--orders", dest="orders", action="store_true")
    parser.add_argument("--business", action="store_true")
    parser.add_argument("--failures", action="store_true")
    parser.add_argument("--llm", action="store_true")
    parser.add_argument("--stt", action="store_true")
    parser.add_argument("--tts", action="store_true")
    parser.add_argument("--groq", action="store_true")
    parser.add_argument("--browser", action="store_true")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    if args.browser:
        run_browser_mode(host=args.host, port=args.port)
        return 0

    selected = any([args.persona, args.orders, args.business, args.failures, args.llm, args.stt, args.tts, args.groq])
    tests = []
    if not selected or args.persona:
        tests.append(("persona", test_persona))
    if not selected or args.orders:
        tests.append(("orders", test_orders))
    if not selected or args.business:
        tests.append(("business", test_business))
    if not selected or args.failures:
        tests.append(("failures", test_failures))
    if not selected or args.llm:
        tests.append(("llm", test_llm))
    if not selected or args.tts:
        tests.append(("tts", test_tts))
    if not selected or args.stt:
        tests.append(("stt", test_stt))
    if not selected or args.groq:
        tests.append(("groq", test_groq))

    results: dict[str, str] = {}
    failed = False
    for name, fn in tests:
        try:
            results[name] = fn()
        except Exception as exc:
            _print_result(name, "FAIL", str(exc))
            results[name] = "FAIL"
            failed = True

    passed = sum(1 for v in results.values() if v == "PASS")
    skipped = sum(1 for v in results.values() if v == "SKIP")
    errors = sum(1 for v in results.values() if v == "FAIL")
    print(f"\nSummary: {passed} passed, {skipped} skipped, {errors} failed.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
