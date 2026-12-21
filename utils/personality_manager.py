"""Load, validate, list, and switch YAML business personas.

No business name, agent name, gender, menu, price, or greeting is hard-coded here.
Everything comes strictly from the active YAML persona file.
"""

from __future__ import annotations

import logging
import os
import shutil
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)

# Project root works identically on local machines and inside Docker (/app).
PROJECT_ROOT = Path(__file__).resolve().parent.parent
PERSONAS_DIR = PROJECT_ROOT / "personas"
DEFAULT_ACTIVE_PERSONA = PERSONAS_DIR / "active_persona.yaml"

# Required top-level fields and required nested sub-fields.
REQUIRED_TOP_LEVEL: tuple[str, ...] = (
    "persona_id",
    "name",
    "gender",
    "age",
    "role",
    "business_name",
    "business_type",
    "location",
    "currency",
    "personality",
    "voice",
    "language",
    "behaviour",
    "scripts",
    "menu",
    "delivery",
)

REQUIRED_SECTIONS: dict[str, tuple[str, ...]] = {
    "personality": ("tone", "speaking_style", "humour", "energy", "formality", "empathy"),
    "voice": ("engine", "model", "speed", "pitch"),
    "language": ("primary", "stt_code", "greeting_language", "examples"),
    "behaviour": (
        "max_reply_words",
        "always_confirm_order",
        "never_invent_prices",
        "if_unclear",
        "if_angry_customer",
        "if_out_of_menu",
        "upsell",
    ),
    "scripts": (
        "greeting",
        "order_confirm_template",
        "ask_name_address",
        "closing",
        "human_transfer",
    ),
    "delivery": ("free_area", "extra_area", "extra_fee", "free_area_minutes"),
}


class PersonaValidationError(ValueError):
    """Raised when a persona YAML file is missing required fields or invalid."""


def _is_missing(value: Any) -> bool:
    """Return True if a config value is None or an empty string."""
    if value is None:
        return True
    if isinstance(value, str) and not value.strip():
        return True
    return False


def _resolve_persona_path(path: str | Path | None) -> Path:
    """Resolve a persona path relative to project root when not absolute."""
    raw = path if path is not None else os.getenv("ACTIVE_PERSONA", "")
    candidate = Path(raw) if str(raw).strip() else DEFAULT_ACTIVE_PERSONA
    if not candidate.is_absolute():
        candidate = PROJECT_ROOT / candidate
    return candidate


def validate_persona(data: Any, source: Path | str = "<persona>") -> dict[str, Any]:
    """Validate that a parsed persona dict contains every required field.

    Raises PersonaValidationError with a clear message if anything is missing.
    """
    if not isinstance(data, dict):
        raise PersonaValidationError(
            f"Persona file '{source}' must contain a YAML mapping (dictionary) at the top level."
        )

    errors: list[str] = []

    for field_name in REQUIRED_TOP_LEVEL:
        if field_name not in data or _is_missing(data.get(field_name)):
            errors.append(f"Missing required field: '{field_name}'")

    for section, subfields in REQUIRED_SECTIONS.items():
        section_data = data.get(section)
        if not isinstance(section_data, dict):
            if section in data:
                errors.append(f"Section '{section}' must be a YAML mapping")
            continue
        for subfield in subfields:
            if subfield not in section_data or _is_missing(section_data.get(subfield)):
                errors.append(f"Missing required field: '{section}.{subfield}'")

    # Voice checks
    voice = data.get("voice")
    if isinstance(voice, dict):
        engine = str(voice.get("engine", "")).strip().lower()
        if engine and engine != "piper":
            errors.append(f"Unsupported voice.engine '{engine}'. Only 'piper' is supported.")

        speed = voice.get("speed")
        if speed is not None:
            try:
                speed_val = float(speed)
                if speed_val <= 0:
                    errors.append("Field 'voice.speed' must be greater than 0.")
            except (TypeError, ValueError):
                errors.append(f"Field 'voice.speed' must be a number, got {speed!r}.")

        pitch = voice.get("pitch")
        if pitch is not None:
            try:
                pitch_val = float(pitch)
                if pitch_val != 1.0:
                    logger.warning(
                        "Persona '%s' sets voice.pitch=%s, but Piper has no pitch control. "
                        "Only 1.0 is supported; pitch will be ignored.",
                        source,
                        pitch_val,
                    )
            except (TypeError, ValueError):
                errors.append(f"Field 'voice.pitch' must be a number (1.0), got {pitch!r}.")

    # Language examples must be a list of 3 non-empty sentences.
    language = data.get("language")
    if isinstance(language, dict) and "examples" in language:
        examples = language.get("examples")
        if (
            not isinstance(examples, list)
            or len(examples) != 3
            or any(_is_missing(item) for item in examples)
        ):
            errors.append("Field 'language.examples' must be a list of exactly 3 sentences.")

    # Menu checks
    menu = data.get("menu")
    if menu is not None:
        if not isinstance(menu, list) or len(menu) == 0:
            errors.append("Field 'menu' must be a non-empty list of items.")
        else:
            for idx, item in enumerate(menu):
                if not isinstance(item, dict):
                    errors.append(f"menu[{idx}] must be a mapping with 'name' and 'price'.")
                    continue
                if _is_missing(item.get("name")):
                    errors.append(f"Missing required field: 'menu[{idx}].name'")
                price = item.get("price")
                if price is None or isinstance(price, bool):
                    errors.append(f"Missing required field: 'menu[{idx}].price'")
                else:
                    try:
                        if float(price) < 0:
                            errors.append(f"Field 'menu[{idx}].price' cannot be negative.")
                    except (TypeError, ValueError):
                        errors.append(f"Field 'menu[{idx}].price' must be a number, got {price!r}.")

    # Delivery numeric checks
    delivery = data.get("delivery")
    if isinstance(delivery, dict):
        for num_field in ("extra_fee", "free_area_minutes"):
            val = delivery.get(num_field)
            if val is not None and not isinstance(val, bool):
                try:
                    if float(val) < 0:
                        errors.append(f"Field 'delivery.{num_field}' cannot be negative.")
                except (TypeError, ValueError):
                    errors.append(
                        f"Field 'delivery.{num_field}' must be a number, got {val!r}."
                    )

    if errors:
        joined = "\n  - ".join(errors)
        raise PersonaValidationError(f"Invalid persona configuration in '{source}':\n  - {joined}")

    return data


def load_persona(path: str | Path | None = None) -> dict[str, Any]:
    """Load and validate a persona YAML file.

    Uses `path` if given, otherwise the `ACTIVE_PERSONA` env var,
    defaulting to `personas/active_persona.yaml`.
    """
    persona_path = _resolve_persona_path(path)
    if not persona_path.exists():
        raise FileNotFoundError(
            f"Persona file not found: '{persona_path}'. "
            "Check ACTIVE_PERSONA or ensure personas/active_persona.yaml exists."
        )

    with persona_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    return validate_persona(data, source=persona_path)


def get_voice_model(persona: dict[str, Any]) -> str:
    """Return the configured Piper voice model identifier from a persona dict."""
    voice = persona.get("voice")
    if not isinstance(voice, dict) or _is_missing(voice.get("model")):
        raise PersonaValidationError("Persona is missing 'voice.model'.")
    return str(voice["model"]).strip()


def format_script(script_template: str, persona: dict[str, Any], **extra: Any) -> str:
    """Render a script template using `{name}`, `{business_name}`, and any extra values."""
    values = {
        "name": persona["name"],
        "business_name": persona["business_name"],
        "location": persona["location"],
        "currency": persona["currency"],
        **extra,
    }
    return script_template.format(**values)


def list_personas(personas_dir: Path = PERSONAS_DIR) -> list[str]:
    """List available persona YAML names (stem) excluding `active_persona`."""
    if not personas_dir.exists():
        return []
    return sorted(
        p.stem
        for p in personas_dir.glob("*.yaml")
        if p.stem != "active_persona"
    )


def switch_persona(name: str, personas_dir: Path = PERSONAS_DIR) -> Path:
    """Copy `personas/{name}.yaml` over `personas/active_persona.yaml`.

    Accepts either a filename stem (e.g. 'kasun_funny_male') or a matching
    short name/filename (with or without '.yaml'). Validates before overwriting.
    """
    cleaned = name.strip()
    if cleaned.endswith(".yaml"):
        cleaned = cleaned[:-5]

    source = personas_dir / f"{cleaned}.yaml"
    if not source.exists():
        available = ", ".join(list_personas(personas_dir)) or "none"
        raise FileNotFoundError(
            f"Persona '{name}' not found at '{source}'. Available personas: {available}"
        )

    # Validate before touching active_persona.yaml so a broken file never replaces it.
    load_persona(source)

    target = personas_dir / "active_persona.yaml"
    shutil.copyfile(source, target)
    logger.info("Switched active persona to '%s' (%s -> %s). Restart to apply.", cleaned, source, target)
    return target
