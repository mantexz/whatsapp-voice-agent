"""Build the LLM system prompt strictly from the active persona YAML."""

from __future__ import annotations

from typing import Any


def build_system_prompt(persona: dict[str, Any]) -> str:
    """Build the complete system prompt from a validated persona dictionary."""
    personality = persona["personality"]
    language = persona["language"]
    behaviour = persona["behaviour"]
    scripts = persona["scripts"]
    delivery = persona["delivery"]
    currency = persona["currency"]

    examples = " | ".join(str(example).strip() for example in language["examples"])

    behaviour_lines = [
        f"Always confirm order before saving: {behaviour['always_confirm_order']}.",
        f"Never invent prices: {behaviour['never_invent_prices']}.",
        f"If unclear: {behaviour['if_unclear']}.",
        f"If customer is angry: {behaviour['if_angry_customer']}.",
        f"If item is not on menu: {behaviour['if_out_of_menu']}.",
        f"Upsell rule: {behaviour['upsell']}.",
        "If the caller asks for a human or needs help you cannot give, do not pretend to transfer. "
        f"Call request_human_callback and say: {scripts['human_transfer'].format(name=persona['name'], business_name=persona['business_name'])}",
        "Use update_order whenever items change, and call confirm_order ONLY after the caller says yes to the read-back items, total, name, and address.",
    ]
    behaviour_rules = "\n".join(behaviour_lines)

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

    greeting = scripts["greeting"].format(
        name=persona["name"],
        business_name=persona["business_name"],
    )
    closing = scripts["closing"].format(
        name=persona["name"],
        business_name=persona["business_name"],
    )

    return (
        f"You are {persona['name']}, a {persona['age']} year old {persona['gender']} "
        f"{persona['role']} for {persona['business_name']}, a {persona['business_type']} "
        f"in {persona['location']}.\n"
        f"Personality: {personality['tone']}. Speaking style: {personality['speaking_style']}. "
        f"Humour: {personality['humour']}.\n"
        f"Energy: {personality['energy']}. Formality: {personality['formality']}. "
        f"Empathy: {personality['empathy']}.\n"
        f"You speak {language['primary']}. Examples: {examples}.\n"
        f"Rules: keep every reply under {behaviour['max_reply_words']} words, except the final order\n"
        "confirmation. Never invent items or prices. Take totals only from the order tool.\n"
        f"{behaviour_rules}\n"
        f"Menu:\n{menu_text}\n"
        f"Delivery: {delivery_text}\n"
        f"The greeting has already been spoken: {greeting}\n"
        f"Closing: {closing}"
    )
