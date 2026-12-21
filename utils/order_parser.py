"""Deterministic menu matching and order total calculation in Python.

The LLM never performs arithmetic; all prices, subtotals, delivery fees,
and totals are computed strictly from the active persona YAML menu and delivery rules.
"""

from __future__ import annotations

import re
from typing import Any

# Common spoken number words for order parsing.
NUMBER_WORDS: dict[str, int] = {
    "a": 1,
    "an": 1,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "couple": 2,
    "pair": 2,
    "dozen": 12,
}


def _normalize(text: str) -> str:
    """Lowercase and collapse punctuation/whitespace for forgiving matching."""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _item_candidates(item: dict[str, Any]) -> list[str]:
    """Return normalized canonical name and optional aliases for a menu entry."""
    candidates = [_normalize(str(item["name"]))]
    for alias in item.get("aliases") or []:
        norm_alias = _normalize(str(alias))
        if norm_alias and norm_alias not in candidates:
            candidates.append(norm_alias)
    return candidates


def _round_money(value: float) -> int | float:
    """Return int for whole numbers (e.g. 1850) or float rounded to 2 decimals."""
    rounded = round(float(value), 2)
    return int(rounded) if rounded.is_integer() else rounded


def match_menu_item(query: str, menu: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Match a spoken or tool-supplied item name against the menu.

    Tries exact match on name/alias first, then singular/plural match,
    then longest whole-word containment. Returns None if not on the menu.
    """
    norm_query = _normalize(query)
    if not norm_query:
        return None

    # 1. Exact match on name or alias (including simple trailing 's' singularization)
    query_variants = {norm_query}
    if norm_query.endswith("s") and len(norm_query) > 2:
        query_variants.add(norm_query[:-1])

    for item in menu:
        for cand in _item_candidates(item):
            if cand in query_variants:
                return item
            if cand.endswith("s") and cand[:-1] in query_variants:
                return item

    # 2. Whole-word phrase containment (prefer the longest matching candidate)
    best_item: dict[str, Any] | None = None
    best_len = 0
    for item in menu:
        for cand in _item_candidates(item):
            if len(cand) > best_len and re.search(rf"\b{re.escape(cand)}s?\b", norm_query):
                best_item = item
                best_len = len(cand)

    return best_item


def _extract_qty_before(prefix: str) -> int:
    """Find a numeric quantity immediately preceding a matched menu phrase."""
    tokens = _normalize(prefix).split()
    if not tokens:
        return 1

    last = tokens[-1]
    # Handle "2x", "3", "two", "couple of"
    match_num = re.fullmatch(r"(\d+)x?", last)
    if match_num:
        return max(1, int(match_num.group(1)))
    if last in NUMBER_WORDS:
        return NUMBER_WORDS[last]
    if last == "of" and len(tokens) >= 2:
        prev = tokens[-2]
        if prev in NUMBER_WORDS:
            return NUMBER_WORDS[prev]
        match_prev = re.fullmatch(r"(\d+)x?", prev)
        if match_prev:
            return max(1, int(match_prev.group(1)))
    return 1


def parse_order(text: str, menu: list[dict[str, Any]]) -> dict[str, Any]:
    """Parse free-text order descriptions against a menu.

    Returns:
        {"items": [{"name": str, "qty": int, "price": int|float}], "total": int|float}
    """
    norm_text = _normalize(text)
    if not norm_text or not menu:
        return {"items": [], "total": 0}

    # Build (normalized_phrase, menu_item) pairs, longest phrase first so
    # "chicken fried rice" matches before "fried rice" or "chicken".
    phrases: list[tuple[str, dict[str, Any]]] = []
    for item in menu:
        for cand in _item_candidates(item):
            phrases.append((cand, item))
    phrases.sort(key=lambda pair: len(pair[0]), reverse=True)

    # Track matched character spans to avoid double-counting overlapping phrases.
    matches: list[tuple[int, int, dict[str, Any]]] = []
    for phrase, item in phrases:
        pattern = re.compile(rf"\b{re.escape(phrase)}s?\b")
        for m in pattern.finditer(norm_text):
            start, end = m.span()
            if any(not (end <= s or start >= e) for s, e, _ in matches):
                continue
            matches.append((start, end, item))

    # Process left-to-right so quantity extraction sees the exact preceding text.
    matches.sort(key=lambda tup: tup[0])

    aggregated: dict[str, dict[str, Any]] = {}
    prev_end = 0
    for start, end, item in matches:
        prefix = norm_text[prev_end:start]
        qty = _extract_qty_before(prefix)
        prev_end = end

        canonical_name = str(item["name"])
        price = _round_money(float(item["price"]))
        if canonical_name in aggregated:
            aggregated[canonical_name]["qty"] += qty
        else:
            aggregated[canonical_name] = {
                "name": canonical_name,
                "qty": qty,
                "price": price,
            }

    items = list(aggregated.values())
    total = _round_money(sum(i["qty"] * float(i["price"]) for i in items))
    return {"items": items, "total": total}


def is_extra_delivery_area(delivery_area: str | None, delivery: dict[str, Any]) -> bool:
    """Return True when the requested delivery area incurs the extra delivery fee."""
    if not delivery_area:
        return False
    area = _normalize(delivery_area)
    if not area:
        return False

    free_area = _normalize(str(delivery.get("free_area", "")))
    extra_area = _normalize(str(delivery.get("extra_area", "")))

    if extra_area and extra_area in area:
        return True
    if any(word in area for word in ("outside", "extra", "far", "out of town")):
        return True
    if free_area and free_area in area:
        return False
    if any(word in area for word in ("within", "inside", "in town", "local", "free")):
        return False
    return False


def calculate_order(
    raw_items: list[dict[str, Any]],
    menu: list[dict[str, Any]],
    delivery: dict[str, Any],
    delivery_area: str | None = None,
) -> dict[str, Any]:
    """Validate structured tool items against the menu and compute authoritative totals.

    Never trusts prices sent by the LLM; always reads prices from `menu`.
    """
    aggregated: dict[str, dict[str, Any]] = {}
    unknown_items: list[str] = []

    for entry in raw_items or []:
        if isinstance(entry, str):
            parsed = parse_order(entry, menu)
            if not parsed["items"]:
                unknown_items.append(entry)
                continue
            for p_item in parsed["items"]:
                name = p_item["name"]
                if name in aggregated:
                    aggregated[name]["qty"] += p_item["qty"]
                else:
                    aggregated[name] = dict(p_item)
            continue

        item_name = str(entry.get("name", "")).strip()
        try:
            qty = int(entry.get("qty", 1))
        except (TypeError, ValueError):
            qty = 1
        if qty <= 0:
            continue

        matched = match_menu_item(item_name, menu)
        if matched is None:
            if item_name:
                unknown_items.append(item_name)
            continue

        canonical_name = str(matched["name"])
        price = _round_money(float(matched["price"]))
        if canonical_name in aggregated:
            aggregated[canonical_name]["qty"] += qty
        else:
            aggregated[canonical_name] = {
                "name": canonical_name,
                "qty": qty,
                "price": price,
            }

    items = list(aggregated.values())
    subtotal = _round_money(sum(i["qty"] * float(i["price"]) for i in items))

    extra_area = is_extra_delivery_area(delivery_area, delivery)
    delivery_fee = _round_money(float(delivery.get("extra_fee", 0))) if extra_area else 0
    resolved_area = str(delivery["extra_area"] if extra_area else delivery["free_area"])
    total = _round_money(float(subtotal) + float(delivery_fee))

    return {
        "items": items,
        "subtotal": subtotal,
        "delivery_area": resolved_area,
        "delivery_fee": delivery_fee,
        "total": total,
        "unknown_items": unknown_items,
    }
