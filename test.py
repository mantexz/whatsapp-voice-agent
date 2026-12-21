"""Test suite and local browser call mode for voice-shop-agent.

Usage:
    python test.py                 # Run all tests (skips missing models/API keys clearly)
    python test.py --persona       # Test persona loading, validation, prompt, switching
    python test.py --orders        # Test order parsing and Python total/delivery math
    python test.py --stt           # Test local Faster-Whisper base (CPU int8)
    python test.py --tts           # Test local Piper TTS synthesis
    python test.py --groq          # Test Groq openai/gpt-oss-20b API call
    python test.py --browser       # Launch local WebRTC browser call test (no WhatsApp)
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
import time
import wave
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(override=False)

from prompt import build_system_prompt
from utils.order_parser import calculate_order, parse_order
from utils.personality_manager import (
    PERSONAS_DIR,
    PersonaValidationError,
    get_voice_model,
    list_personas,
    load_persona,
    switch_persona,
    validate_persona,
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

    # Load and validate every persona + active_persona.yaml
    loaded = {}
    for name in sorted(expected):
        p = load_persona(PERSONAS_DIR / f"{name}.yaml")
        assert get_voice_model(p), f"No voice model for {name}"
        prompt_text = build_system_prompt(p)
        assert p["name"] in prompt_text
        assert p["business_name"] in prompt_text
        assert p["scripts"]["greeting"].format(name=p["name"], business_name=p["business_name"]) in prompt_text
        assert p["delivery"]["free_area"] in prompt_text
        loaded[name] = p

    active = load_persona()
    assert active["persona_id"] == "rani_friendly_female", (
        f"Expected active_persona.yaml to start as Rani, got {active['persona_id']}"
    )

    # Confirm voice models match spec
    assert get_voice_model(loaded["rani_friendly_female"]) == "en_GB-cori-medium"
    assert get_voice_model(loaded["kasun_funny_male"]) == "en_US-joe-medium"
    assert get_voice_model(loaded["nimal_professional_male"]) == "en_US-norman-medium"

    # Confirm missing required field fails loudly with clear message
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

    _print_result("persona", "PASS", f"Validated {len(loaded)} personas + active copy + prompt + switch")
    return "PASS"


# ---------------------------------------------------------------------------
# 2. Order parsing and deterministic Python totals
# ---------------------------------------------------------------------------

def test_orders() -> str:
    persona = load_persona()
    menu = persona["menu"]
    delivery = persona["delivery"]

    # Free-text parse with number words and aliases
    parsed = parse_order("I want two chicken fried rice, one kothu, and a coke please", menu)
    assert parsed["total"] == (2 * 1850) + 1650 + 450, f"Unexpected parsed total: {parsed}"
    assert len(parsed["items"]) == 3

    # Structured order tool math (within town = free delivery)
    in_town = calculate_order(
        [{"name": "Chicken Burger", "qty": 2, "price": 1}, {"name": "cfr", "qty": 1}],
        menu,
        delivery,
        delivery_area="within town",
    )
    assert in_town["subtotal"] == (2 * 950) + 1850, "Must ignore any LLM-supplied fake price!"
    assert in_town["delivery_fee"] == 0
    assert in_town["total"] == 3750

    # Outside town = +300 LKR delivery
    out_town = calculate_order(
        [{"name": "Egg Fried Rice", "qty": 2}],
        menu,
        delivery,
        delivery_area="outside town",
    )
    assert out_town["subtotal"] == 2500
    assert out_town["delivery_fee"] == 300
    assert out_town["total"] == 2800

    # Unknown item must be rejected and never invented
    unknown = calculate_order([{"name": "Sushi Platter", "qty": 1}], menu, delivery, "within town")
    assert unknown["items"] == []
    assert unknown["unknown_items"] == ["Sushi Platter"]
    assert unknown["total"] == 0

    _print_result("orders", "PASS", "parse_order, aliases, fake-price rejection, free/extra delivery OK")
    return "PASS"


# ---------------------------------------------------------------------------
# 3. Local Piper TTS test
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
    size_bytes = out_path.stat().st_size
    return True, f"voice={voice_id}, {elapsed_ms:.0f} ms, {size_bytes} bytes"


def test_tts() -> str:
    with tempfile.TemporaryDirectory() as tmp:
        wav_path = Path(tmp) / "tts_test.wav"
        ok, detail = _synthesize_sample_wav(wav_path)
        if not ok:
            _print_result("tts", "SKIP", detail)
            return "SKIP"
        _print_result("tts", "PASS", detail)
        return "PASS"


# ---------------------------------------------------------------------------
# 4. Local Faster-Whisper STT test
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
# 5. Groq openai/gpt-oss-20b LLM test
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
    system_prompt = build_system_prompt(persona)
    model_name = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b").strip() or "openai/gpt-oss-20b"

    client = Groq(api_key=api_key, timeout=15.0)
    t0 = time.perf_counter()
    resp = client.chat.completions.create(
        model=model_name,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": "Hi, do you have Chicken Fried Rice?"},
        ],
        temperature=0.2,
        reasoning_effort="low",
        include_reasoning=False,
        max_completion_tokens=300,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    reply = (resp.choices[0].message.content or "").strip()
    assert reply, "Groq returned empty content (check max_completion_tokens/reasoning_effort)"
    _print_result("groq", "PASS", f"model={model_name}, {elapsed_ms:.0f} ms | reply={reply!r}")
    return "PASS"


# ---------------------------------------------------------------------------
# 6. Local browser WebRTC call mode (no WhatsApp account required)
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
    parser.add_argument("--orders", action="store_true")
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

    selected = any([args.persona, args.orders, args.stt, args.tts, args.groq])
    tests = []
    if not selected or args.persona:
        tests.append(("persona", test_persona))
    if not selected or args.orders:
        tests.append(("orders", test_orders))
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
