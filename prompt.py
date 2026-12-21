"""Build the LLM system prompt strictly from persona YAML + business.yaml.

Contains ONLY `build_system_prompt(persona, business=None)` and ZERO hard-coded
business names, menus, prices, towns, currencies, or greetings.
"""

from __future__ import annotations

from typing import Any


def build_system_prompt(
    persona: dict[str, Any],
    business: dict[str, Any] | None = None,
) -> str:
    """Build the complete system prompt from persona YAML and optional business.yaml."""
    personality = persona["personality"]
    language = persona["language"]
    behaviour = persona["behaviour"]
    scripts = persona["scripts"]
    delivery = persona["delivery"]
    currency = persona["currency"]

    examples = " | ".join(str(example).strip() for example in language["examples"])

    greeting = scripts["greeting"].format(
        name=persona["name"],
        business_name=persona["business_name"],
    )
    closing = scripts["closing"].format(
        name=persona["name"],
        business_name=persona["business_name"],
    )
    human_script = scripts["human_transfer"].format(
        name=persona["name"],
        business_name=persona["business_name"],
    )

    behaviour_lines = [
        "You are the FULL business assistant. Answer ANY question about the business: "
        "catalog/menu details, ingredients, spicy/variant, allergens/warnings, price, "
        "delivery/service, hours, location, payment, offers, policies, complaints, "
        "refunds, cancellations, and order status.",
        "Use ONLY business.yaml and persona.yaml. If the answer is not in those files, "
        "say 'Sorry, eka shop eken ahala kiyannam, owner will call you' and call request_human_callback. NEVER INVENT.",
        f"Always confirm order before saving: {behaviour['always_confirm_order']}.",
        f"Never invent prices, ingredients, hours, fees, offers, or policies: {behaviour['never_invent_prices']}.",
        f"If unclear: {behaviour['if_unclear']}.",
        f"If customer is angry: {behaviour['if_angry_customer']}.",
        f"If item is not available: {behaviour['if_out_of_menu']}.",
        f"Upsell rule: {behaviour['upsell']}.",
        "Privacy: NEVER repeat a caller's full phone number or full address — confirm only the last 4 digits of a phone number. NEVER share another customer's order, phone, or address.",
        "Order authorization: ALL existing-order tools (get_order_status, cancel_order, update_order with order_id, save_order_note with order_id, and order-specific log_complaint/request_refund) verify ownership automatically from the active WhatsApp caller number. An order ID only selects among orders already owned by the active caller. NEVER claim a name, phone suffix, or order ID proves ownership. If not found, say 'Order not found' and never reveal whether an order exists for someone else.",
        "Never promise a refund amount or timeline that is not in policies.",
        f"If the caller asks for a human or needs help you cannot give, do not pretend to transfer. Call request_human_callback and say: {human_script}",
        "Intent rules:",
        "- New order -> call update_order(items) to get authoritative Python total, read back items + total, ask name & address, call confirm_order ONLY after caller says yes.",
        "- Product/service detail (ingredients, usage, spicy, allergens, duration, price) -> call get_product_detail(product_name).",
        "- Stock/availability -> call check_stock(item_name).",
        "- Customizations / allergies / special instructions -> call save_order_note(order_id, note).",
        "- Order status / ETA -> call get_order_status(order_id?) (verified automatically from the active call number; omit order_id for the most recent order).",
        "- Cancel order -> call cancel_order(order_id) (respect cancel window policy).",
        "- Change existing order -> call update_order(order_id, changes).",
        "- Wrong/missing/cold/late item or complaint -> apologise, explain policy, call log_complaint, offer replace or refund per policies.",
        "- Refund request -> explain refund policy, call request_refund(order_id, reason).",
        "- Open hours / location -> call check_open_status() and answer from shop info.",
        "- Delivery / service area & fee -> call get_delivery_info(area).",
        "- Current offers / promos -> call get_offer_info().",
        "- FAQ (dietary, halal, parking, payment, etc.) -> answer strictly from FAQ/business knowledge below.",
    ]

    menu_lines = []
    for item in persona["menu"]:
        aliases = item.get("aliases") or []
        alias_note = f" (aliases: {', '.join(aliases)})" if aliases else ""
        menu_lines.append(f"- {item['name']}: {item['price']} {currency}{alias_note}")
    menu_text = "\n".join(menu_lines)

    delivery_text = (
        f"Free {delivery['free_area']} (about {delivery['free_area_minutes']} minutes). "
        f"{delivery['extra_area']}: {delivery['extra_fee']} {currency} extra."
    )

    sections = [
        f"You are {persona['name']}, a {persona['age']} year old {persona['gender']} "
        f"{persona['role']} for {persona['business_name']}, a {persona['business_type']} "
        f"in {persona['location']}.",
        f"Personality: {personality['tone']}. Speaking style: {personality['speaking_style']}. "
        f"Humour: {personality['humour']}. Energy: {personality['energy']}. "
        f"Formality: {personality['formality']}. Empathy: {personality['empathy']}.",
        f"You speak {language['primary']}. Examples: {examples}.",
        f"Rules: keep every reply under {behaviour['max_reply_words']} words, except the final order "
        "confirmation. Never invent items or prices. Take totals only from the order tool.",
        "\n".join(behaviour_lines),
        f"Menu / Catalog:\n{menu_text}",
        f"Delivery: {delivery_text}",
    ]

    if business:
        shop = business.get("shop") or {}
        hours = shop.get("opening_hours") or {}
        payments = business.get("payments") or {}
        offers = business.get("offers") or {}
        policies = business.get("policies") or {}
        dos = business.get("delivery_or_service") or {}
        faq = business.get("faq") or []

        shop_lines = [
            f"Shop: {shop.get('name', persona['business_name'])}, Address: {shop.get('address', '')}",
            f"Hours: {hours}",
            f"Delivery/Service hours: {shop.get('delivery_hours') or shop.get('service_hours', '')}",
            f"Pickup: {shop.get('pickup_available')}, Dine-in: {shop.get('dine_in_available')}, Parking: {shop.get('parking', '')}",
            f"Areas delivered/served: {dos.get('areas_we_deliver', [])} | Not served: {dos.get('areas_we_dont_deliver', [])} | Min order: {dos.get('min_order_for_delivery', 0)} {currency}",
            f"Payments: methods={payments.get('methods', [])}, COD={payments.get('cod_available')}, card_on_delivery={payments.get('card_on_delivery')}, bank={payments.get('bank_details', '')}",
            f"Offers: {offers.get('current_offer', 'none')} | Promo codes: {offers.get('promo_codes', [])} | Loyalty: {offers.get('loyalty', '')}",
            "Policies: " + " | ".join(f"{k}={v}" for k, v in policies.items()),
        ]
        if faq:
            faq_lines = [f"Q: {entry.get('q', '')} -> A: {entry.get('a', '')}" for entry in faq]
            shop_lines.append("FAQ:\n" + "\n".join(faq_lines))
        sections.append("Business Knowledge (SINGLE SOURCE OF TRUTH):\n" + "\n".join(shop_lines))

    sections.append(f"The greeting has already been spoken: {greeting}")
    sections.append(f"Closing: {closing}")
    return "\n\n".join(sections)
