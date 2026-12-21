"""Pipecat asyncio voice pipeline for voice-shop-agent.

Stack (CPU-only, tuned for 4 vCPU):
- Transport: SmallWebRTCTransport (fed by WhatsAppClient or local browser test)
- VAD:       Silero inside Pipecat (min_volume=0.6, stop_secs=0.4)
- STT:       Faster-Whisper base (int8, cpu, cpu_threads=4, beam_size=2, vad_filter=True)
- LLM:       Groq API openai/gpt-oss-20b (temp=0.2, reasoning_effort=low, 300 tokens)
- TTS:       Piper local (ONNX CPU, loaded once at startup)

Pipeline order:
    transport.input() -> stt -> user_aggregator -> llm -> tts
    -> transport.output() -> assistant_aggregator
"""

from __future__ import annotations

import os

# Apply CPU threading caps BEFORE importing numpy/ctranslate2/onnxruntime.
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import asyncio
import io
import logging
import time
import wave
from collections.abc import AsyncGenerator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import aiohttp
import numpy as np
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.frames.frames import (
    ErrorFrame,
    Frame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSSpeakFrame,
    TTSStoppedFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.observers.base_observer import BaseObserver, FramePushed
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineParams, PipelineTask
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.services.llm_service import FunctionCallParams
from pipecat.services.tts_service import TTSService
from pipecat.services.whisper.stt import WhisperSTTService
from pipecat.transports.base_transport import TransportParams
from pipecat.transports.smallwebrtc.connection import SmallWebRTCConnection
from pipecat.transports.smallwebrtc.transport import SmallWebRTCTransport
from pipecat.turns.user_start import VADUserTurnStartStrategy
from pipecat.turns.user_turn_strategies import UserTurnStrategies

from prompt import build_system_prompt
from utils.business_tools import (
    append_order_note_for_caller_sync,
    cancel_order_for_caller_sync,
    check_open_status,
    check_stock,
    get_delivery_info,
    get_offer_info,
    get_order_status,
    get_product_detail,
    update_saved_order_for_caller_sync,
    verify_order_ownership_sync,
)
from utils.llm_provider import (
    DEFAULT_GROQ_MODEL,
    LLMConfig,
    MalformedToolArgumentsError,
    get_adapter,
    load_llm_config,
    parse_tool_call_arguments,
)
from utils.observability import (
    log_event,
    metrics,
    new_call_id,
    reset_call_id,
    set_call_id,
)
from utils.order_parser import calculate_order
from utils.personality_manager import (
    format_script,
    get_voice_model,
    load_business_knowledge,
    load_persona,
)
from utils.storage import (
    init_db,
    mask_phone,
    notify_owner_text,
    notify_owner_whatsapp,
    save_callback_request,
    save_complaint,
    save_order,
    save_refund,
)

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent


def _resolve_dir(env_name: str, default: str) -> Path:
    raw = os.getenv(env_name, default)
    path = Path(raw)
    return path if path.is_absolute() else PROJECT_ROOT / path


MODELS_DIR = _resolve_dir("MODELS_DIR", "models")
CPU_THREADS = int(os.getenv("OMP_NUM_THREADS", "4"))


# ---------------------------------------------------------------------------
# Preloaded shared resources (persona, Whisper weights, Piper ONNX voice)
# ---------------------------------------------------------------------------

@dataclass
class AppResources:
    """Heavy assets loaded ONCE at process startup, never per turn or per call."""

    persona: dict[str, Any]
    business: dict[str, Any]
    system_prompt: str
    voice_model_id: str
    whisper_model: Any  # faster_whisper.WhisperModel
    piper_voice: Any    # piper_tts.PiperVoice
    stt_language: str
    voice_speed: float
    llm_config: LLMConfig | None = None
    models_loaded: bool = True

    @classmethod
    def load(
        cls,
        persona_path: str | Path | None = None,
        business_path: str | Path | None = None,
    ) -> "AppResources":
        """Load persona, business knowledge, validate LLM config, Whisper, and Piper once."""
        t0 = time.perf_counter()

        # 1. Persona + single-source-of-truth business knowledge + SQLite DB
        persona = load_persona(persona_path)
        business = load_business_knowledge(business_path)
        init_db()
        system_prompt = build_system_prompt(persona, business)
        voice_model_id = get_voice_model(persona)
        stt_language = str(persona["language"]["stt_code"]).strip() or "en"
        voice_speed = float(persona["voice"]["speed"])

        # Validate LLM provider configuration at startup (never logs API keys).
        llm_config = load_llm_config(validate=True)
        logger.info("LLM provider validated: %s", llm_config.safe_summary())

        # 2. Faster-Whisper (CPU int8, cpu_threads=4)
        from faster_whisper import WhisperModel

        whisper_local_dir = MODELS_DIR / "whisper" / "base"
        whisper_source = str(whisper_local_dir) if (whisper_local_dir / "model.bin").exists() else "base"
        logger.info(
            "Loading Faster-Whisper model=%s (device=cpu, compute_type=int8, cpu_threads=%d)",
            whisper_source,
            CPU_THREADS,
        )
        t_stt = time.perf_counter()
        whisper_model = WhisperModel(
            whisper_source,
            device="cpu",
            compute_type="int8",
            cpu_threads=CPU_THREADS,
        )
        logger.info("Faster-Whisper loaded in %.2fs", time.perf_counter() - t_stt)

        # 3. Piper voice (CPU ONNX; piper-tts >= 1.9 uses namespace `piper_tts`)
        t_tts = time.perf_counter()
        piper_dir = MODELS_DIR / "piper"
        piper_model_path = piper_dir / f"{voice_model_id}.onnx"
        if not piper_model_path.exists():
            raise FileNotFoundError(
                f"Piper voice model not found at '{piper_model_path}'. "
                "Run 'python download_models.py' first."
            )

        try:
            from piper_tts import PiperVoice
        except ImportError:  # pragma: no cover - fallback for older piper-tts < 1.9
            from piper import PiperVoice  # type: ignore[no-redef]

        logger.info("Loading Piper voice '%s' from %s (CPU-only)", voice_model_id, piper_model_path)
        piper_voice = PiperVoice.load(str(piper_model_path), use_cuda=False)
        logger.info("Piper voice loaded in %.2fs", time.perf_counter() - t_tts)

        logger.info(
            "Startup preload complete in %.2fs (persona=%s, voice=%s, lang=%s)",
            time.perf_counter() - t0,
            persona["persona_id"],
            voice_model_id,
            stt_language,
        )
        return cls(
            persona=persona,
            business=business,
            system_prompt=system_prompt,
            voice_model_id=voice_model_id,
            whisper_model=whisper_model,
            piper_voice=piper_voice,
            stt_language=stt_language,
            voice_speed=voice_speed,
            llm_config=llm_config,
        )


# ---------------------------------------------------------------------------
# Subclassed Pipecat services tuned for 4 vCPU latency and timing logs
# ---------------------------------------------------------------------------

def _audio_bytes_to_float32(audio: bytes) -> np.ndarray:
    """Convert WAV-wrapped or raw int16 PCM audio bytes into mono float32 [-1, 1].

    Pipecat's SegmentedSTTService wraps utterances in a WAV container (RIFF header),
    whereas direct PCM callers pass raw int16 samples. Handle both safely.
    """
    if audio.startswith(b"RIFF"):
        with wave.open(io.BytesIO(audio), "rb") as wf:
            pcm_bytes = wf.readframes(wf.getnframes())
            channels = wf.getnchannels()
            sample_width = wf.getsampwidth()
        if sample_width == 2:
            samples = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        elif sample_width == 4:
            samples = np.frombuffer(pcm_bytes, dtype=np.int32).astype(np.float32) / 2147483648.0
        elif sample_width == 1:
            samples = (np.frombuffer(pcm_bytes, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        else:
            raise ValueError(f"Unsupported WAV sample width: {sample_width} bytes")
        if channels > 1:
            samples = samples.reshape(-1, channels).mean(axis=1)
        return samples

    return np.frombuffer(audio, dtype=np.int16).astype(np.float32) / 32768.0


class CPUWhisperSTTService(WhisperSTTService):
    """WhisperSTTService subclass exposing cpu_threads, beam_size, and vad_filter.

    Reuses a preloaded `faster_whisper.WhisperModel` so weights are never reloaded
    per call or per turn.
    """

    def __init__(
        self,
        *,
        preloaded_model: Any,
        language: str = "en",
        cpu_threads: int = 4,
        beam_size: int = 2,
        vad_filter: bool = True,
        **kwargs: Any,
    ) -> None:
        self._cpu_threads = cpu_threads
        self._beam_size = beam_size
        self._vad_filter = vad_filter
        self._stt_language = language
        self._preloaded_model = preloaded_model
        super().__init__(
            device="cpu",
            compute_type="int8",
            settings=WhisperSTTService.Settings(model="base"),
            **kwargs,
        )
        # Ensure the preloaded model is attached even if super().__init__ deferred _load().
        self._model = preloaded_model

    def _load(self) -> None:
        # Check _preloaded_model FIRST so super().__init__() never loads Whisper twice.
        if getattr(self, "_preloaded_model", None) is not None:
            self._model = self._preloaded_model
            return
        if self._model is not None:
            return
        from faster_whisper import WhisperModel

        self._model = WhisperModel(
            "base",
            device="cpu",
            compute_type="int8",
            cpu_threads=self._cpu_threads,
        )

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame | None, None]:
        """Transcribe one speech segment in a worker thread and log latency."""
        if not self._model:
            yield ErrorFrame("Whisper model is not loaded.")
            return

        t0 = time.perf_counter()
        try:
            audio_float = _audio_bytes_to_float32(audio)
        except Exception as exc:
            logger.exception("Failed to decode STT audio buffer: %s", exc)
            yield ErrorFrame("Sorry, I had trouble hearing that.")
            return

        def _transcribe() -> str:
            segments, _info = self._model.transcribe(
                audio_float,
                language=self._stt_language,
                beam_size=self._beam_size,
                vad_filter=self._vad_filter,
            )
            return " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()

        try:
            text = await asyncio.to_thread(_transcribe)
        except Exception as exc:
            logger.exception("Whisper STT transcription failed: %s", exc)
            yield ErrorFrame("Sorry, I had trouble hearing that.")
            return

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        logger.info("STT timing: %.0f ms | chars=%d", elapsed_ms, len(text))
        if text:
            yield TranscriptionFrame(text=text, user_id=self._user_id, timestamp="")


class LocalPiperTTSService(TTSService):
    """Local CPU Piper TTS service reusing a single preloaded PiperVoice instance.

    Inherits from Pipecat's TTSService directly so `PiperVoice.load()` is NEVER
    repeated per call or per turn. Supports `piper-tts` 1.9+ (`SynthesisConfig`).
    """

    def __init__(
        self,
        *,
        preloaded_voice: Any,
        voice_id: str,
        speed: float = 1.0,
        download_dir: Path | None = None,
        **kwargs: Any,
    ) -> None:
        # In Piper, length_scale > 1.0 is slower and < 1.0 is faster.
        self._length_scale = round(1.0 / max(speed, 0.1), 3)
        self._voice = preloaded_voice
        self._voice_id = voice_id
        self._download_dir = download_dir or (MODELS_DIR / "piper")
        sample_rate = int(getattr(getattr(preloaded_voice, "config", None), "sample_rate", 22050))
        super().__init__(sample_rate=sample_rate, **kwargs)
        self.set_model_name(voice_id)

    def can_generate_metrics(self) -> bool:
        return True

    async def run_tts(self, text: str, context_id: str = "") -> AsyncGenerator[Frame | None, None]:
        t0 = time.perf_counter()
        cleaned = text.strip()
        if not cleaned:
            return

        yield TTSStartedFrame()

        def _synthesize_pcm() -> bytes:
            try:
                from piper_tts import SynthesisConfig
            except ImportError:  # pragma: no cover - fallback for piper-tts < 1.9
                from piper import SynthesisConfig  # type: ignore[no-redef]

            syn_config = SynthesisConfig(length_scale=self._length_scale)
            chunks: list[bytes] = []
            for audio_chunk in self._voice.synthesize(cleaned, syn_config=syn_config):
                raw = getattr(audio_chunk, "audio_int16_bytes", None)
                if raw is not None:
                    chunks.append(raw)
                elif isinstance(audio_chunk, (bytes, bytearray)):
                    chunks.append(bytes(audio_chunk))
            return b"".join(chunks)

        try:
            pcm_bytes = await asyncio.to_thread(_synthesize_pcm)
        except Exception as exc:
            logger.exception("Piper TTS synthesis failed (%s)", type(exc).__name__)
            yield ErrorFrame("TTS synthesis error.")
            yield TTSStoppedFrame()
            return

        first_ms = (time.perf_counter() - t0) * 1000.0
        logger.info("TTS timing: %.0f ms | chars=%d | bytes=%d", first_ms, len(cleaned), len(pcm_bytes))

        if pcm_bytes:
            # Emit 20 ms chunks so interruptions stop playback immediately.
            chunk_size = max(2, int(self.sample_rate * 0.02) * 2)
            for offset in range(0, len(pcm_bytes), chunk_size):
                yield TTSAudioRawFrame(
                    audio=pcm_bytes[offset : offset + chunk_size],
                    sample_rate=self.sample_rate,
                    num_channels=1,
                )

        yield TTSStoppedFrame()


def create_llm_service(
    config: LLMConfig,
    *,
    caller_number: str = "unknown",
    persona_id: str = "unknown",
    apology_text: str = "Sorry, I am having a quick technical problem. Someone will call you back shortly.",
) -> Any:
    """Build the configured LLM service through the provider adapter registry."""
    adapter = get_adapter(config.provider)

    async def _handle_llm_failure(service: Any, reason: str, spoken_apology: str, exc: Exception) -> None:
        metrics.inc("llm_failures")
        log_event(
            logger,
            "llm_failure",
            level=logging.WARNING,
            provider=config.provider,
            model=config.model,
            reason=reason,
            error_type=type(exc).__name__,
        )
        try:
            await save_callback_request(
                caller_number=caller_number,
                reason=reason,
                persona_id=persona_id,
            )
        except Exception as storage_exc:
            log_event(
                logger,
                "storage_failure",
                level=logging.ERROR,
                operation="save_callback_request",
                error_type=type(storage_exc).__name__,
            )
        await service.push_frame(TTSSpeakFrame(spoken_apology))

    return adapter.build_service(
        config,
        caller_number=caller_number,
        persona_id=persona_id,
        apology_text=apology_text,
        on_failure=_handle_llm_failure,
    )


def ShopGroqLLMService(
    *,
    api_key: str,
    model: str = DEFAULT_GROQ_MODEL,
    caller_number: str = "unknown",
    persona_id: str = "unknown",
    apology_text: str = "Sorry, I am having a quick technical problem. Someone will call you back shortly.",
) -> Any:
    """Backward-compatible factory retaining the original Groq helper signature."""
    cfg = load_llm_config(
        env={
            "LLM_PROVIDER": "groq",
            "GROQ_API_KEY": api_key,
            "GROQ_MODEL": model,
        },
        validate=True,
    )
    return create_llm_service(
        cfg,
        caller_number=caller_number,
        persona_id=persona_id,
        apology_text=apology_text,
    )


# ---------------------------------------------------------------------------
# Latency observer: end of speech -> first audio (target 1.2 - 1.9 s)
# ---------------------------------------------------------------------------

class TurnLatencyObserver(BaseObserver):
    """Log per-turn end-of-speech -> STT -> LLM -> TTS -> first audio timings."""

    def __init__(self) -> None:
        super().__init__()
        self._speech_stopped_at: float | None = None
        self._stt_done_at: float | None = None
        self._llm_started_at: float | None = None
        self._tts_started_at: float | None = None
        self._first_audio_logged: bool = False

    async def on_push_frame(self, data: FramePushed) -> None:
        frame = data.frame
        now = time.perf_counter()

        if isinstance(frame, UserStoppedSpeakingFrame):
            self._speech_stopped_at = now
            self._stt_done_at = None
            self._llm_started_at = None
            self._tts_started_at = None
            self._first_audio_logged = False
        elif isinstance(frame, TranscriptionFrame) and self._speech_stopped_at and self._stt_done_at is None:
            self._stt_done_at = now
            log_event(logger, "turn_stt", ms=round((now - self._speech_stopped_at) * 1000.0))
        elif isinstance(frame, (LLMFullResponseStartFrame, LLMTextFrame)) and self._speech_stopped_at and self._llm_started_at is None:
            self._llm_started_at = now
            log_event(logger, "turn_llm_ttft", ms=round((now - self._speech_stopped_at) * 1000.0))
        elif isinstance(frame, TTSStartedFrame) and self._speech_stopped_at and self._tts_started_at is None:
            self._tts_started_at = now
        elif isinstance(frame, TTSAudioRawFrame) and self._speech_stopped_at and not self._first_audio_logged:
            self._first_audio_logged = True
            total_ms = round((now - self._speech_stopped_at) * 1000.0)
            log_event(logger, "turn_e2e", ms=total_ms, target_ms="1200-1900")


# ---------------------------------------------------------------------------
# Per-call order state and LLM tool handlers
# ---------------------------------------------------------------------------

@dataclass
class OrderState:
    """Mutable order cart scoped to a single call."""

    items: list[dict[str, Any]] = field(default_factory=list)
    subtotal: int | float = 0
    delivery_area: str = ""
    delivery_fee: int | float = 0
    total: int | float = 0
    notes: list[str] = field(default_factory=list)
    last_order_id: str = ""
    confirmed: bool = False


def _build_tool_definitions() -> list[dict[str, Any]]:
    """OpenAI-compatible JSON schemas for all 12+ local CPU business & order tools."""
    return [
        {
            "type": "function",
            "function": {
                "name": "update_order",
                "description": (
                    "Update the active call order cart using `items` (Python calculates authoritative "
                    "prices, delivery fee, and total), OR update an existing saved order owned by "
                    "the active caller using `order_id` and `changes` (enforces the policy modify "
                    "window). An order ID alone never authorizes access to another caller's order."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "items": {
                            "type": "array",
                            "description": "Full current list of items for the active cart.",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "name": {"type": "string", "description": "Catalog item name"},
                                    "qty": {"type": "integer", "minimum": 1, "description": "Quantity"},
                                },
                                "required": ["name", "qty"],
                            },
                        },
                        "delivery_area": {"type": "string", "description": "Optional delivery/service area."},
                        "order_id": {"type": "string", "description": "Optional order ID selecting among the active caller's own orders."},
                        "changes": {"type": "string", "description": "Requested change/customization note."},
                    },
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "confirm_order",
                "description": (
                    "Save the confirmed order. Call ONLY after reading back items, delivery fee, "
                    "total, name, and address AND the caller clearly said yes."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "address": {"type": "string"},
                        "delivery_area": {"type": "string"},
                        "customer_confirmed": {"type": "boolean"},
                    },
                    "required": ["name", "address", "delivery_area", "customer_confirmed"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_order_status",
                "description": (
                    "Look up status and ETA ONLY for orders belonging to the active WhatsApp "
                    "caller. Ownership is verified automatically from the active call number; "
                    "do NOT ask for or accept a name, phone suffix, or arbitrary phone number "
                    "as authorization. Omit `order_id` to get the caller's most recent order."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "order_id": {
                            "type": "string",
                            "description": "Optional order ID to select among the active caller's own orders.",
                        },
                    },
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "cancel_order",
                "description": (
                    "Cancel an order owned by the active caller if within the policy cancellation "
                    "window, else offer a callback. An order ID only selects among the active "
                    "caller's own orders."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "order_id": {"type": "string", "description": "Order ID belonging to the active caller."},
                    },
                    "required": ["order_id"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "check_stock",
                "description": "Check if a catalog item is in stock / available in business.yaml.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "item_name": {"type": "string"},
                    },
                    "required": ["item_name"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "check_open_status",
                "description": "Check whether the business is currently open based on opening_hours.",
                "parameters": {"type": "object", "properties": {}},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_delivery_info",
                "description": "Return delivery/service availability, fee, and ETA for an area.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "area": {"type": "string"},
                    },
                    "required": ["area"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_offer_info",
                "description": "Return current offers, promo codes, and loyalty details from business.yaml.",
                "parameters": {"type": "object", "properties": {}},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "log_complaint",
                "description": (
                    "Log a customer complaint (wrong/missing/cold/late/bad service) and trigger a "
                    "human callback. General complaints omit `order_id`. If `order_id` is supplied, "
                    "it is verified against the active caller's orders. Ownership always comes from "
                    "the active call number, never from spoken phone numbers."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "customer_name": {"type": "string"},
                        "issue": {"type": "string"},
                        "order_id": {"type": "string", "description": "Optional order ID owned by the active caller."},
                    },
                    "required": ["customer_name", "issue"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "request_refund",
                "description": (
                    "Log a refund request in SQLite (data/shop.db) and return the exact refund "
                    "policy. Omit `order_id` for general refund requests. If `order_id` is supplied, "
                    "it is verified against the active caller's orders."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "order_id": {"type": "string", "description": "Optional order ID owned by the active caller."},
                        "reason": {"type": "string"},
                    },
                    "required": ["reason"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "request_human_callback",
                "description": "Record a human callback request. Do NOT pretend to transfer the call.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "reason": {"type": "string"},
                    },
                    "required": ["reason"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "save_order_note",
                "description": (
                    "Save an allergy, customization, or special instruction note. Use 'current' "
                    "(or omit `order_id`) for the active cart; specify `order_id` only for an "
                    "existing order owned by the active caller."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "order_id": {"type": "string", "description": "Order ID owned by the active caller, or 'current' for the active cart."},
                        "note": {"type": "string"},
                    },
                    "required": ["note"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_product_detail",
                "description": "Return product/service details, price, allergens, prep/service time, and availability strictly from business.yaml.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "product_name": {"type": "string"},
                    },
                    "required": ["product_name"],
                },
            },
        },
    ]


def _register_order_tools(
    llm: Any,
    *,
    persona: dict[str, Any],
    business: dict[str, Any],
    order_state: OrderState,
    caller_number: str,
    http_session: aiohttp.ClientSession | None,
) -> None:
    """Register all 12+ local business, catalog, policy, and order tools."""
    menu = persona["menu"]
    delivery = persona["delivery"]
    currency = persona["currency"]
    policies = business.get("policies") or {}

    async def handle_update_order(params: FunctionCallParams) -> None:
        order_id = str(params.arguments.get("order_id", "")).strip()
        changes = str(params.arguments.get("changes", "")).strip()
        raw_items = params.arguments.get("items") or []

        # Path A: modify an existing saved order owned by the active caller within policy window.
        if order_id and not raw_items:
            result = await asyncio.to_thread(
                update_saved_order_for_caller_sync,
                caller_number,
                order_id,
                changes,
                business,
            )
            log_event(logger, "order_update_existing", updated=bool(result.get("updated")))
            if not result.get("found"):
                await params.result_callback({"updated": False, "error": "Order not found."})
                return
            await params.result_callback(result)
            return

        # Path B: update active call cart with deterministic Python arithmetic.
        delivery_area = params.arguments.get("delivery_area") or order_state.delivery_area
        calc = calculate_order(raw_items, menu, delivery, delivery_area)

        order_state.items = calc["items"]
        order_state.subtotal = calc["subtotal"]
        order_state.delivery_area = calc["delivery_area"]
        order_state.delivery_fee = calc["delivery_fee"]
        order_state.total = calc["total"]
        if changes:
            order_state.notes.append(changes)

        items_summary = ", ".join(f"{i['qty']}x {i['name']}" for i in calc["items"]) or "none"
        delivery_note = (
            f"free delivery ({calc['delivery_area']})"
            if calc["delivery_fee"] == 0
            else f"{calc['delivery_fee']} {currency} delivery ({calc['delivery_area']})"
        )
        await params.result_callback(
            {
                "items": calc["items"],
                "subtotal": calc["subtotal"],
                "delivery_area": calc["delivery_area"],
                "delivery_fee": calc["delivery_fee"],
                "total": calc["total"],
                "currency": currency,
                "notes": order_state.notes,
                "unknown_items": calc["unknown_items"],
                "readback_summary": f"{items_summary}. Total {calc['total']} {currency} with {delivery_note}.",
            }
        )

    async def handle_confirm_order(params: FunctionCallParams) -> None:
        customer_confirmed = bool(params.arguments.get("customer_confirmed", False))
        name = str(params.arguments.get("name", "")).strip()
        address = str(params.arguments.get("address", "")).strip()
        delivery_area = str(params.arguments.get("delivery_area", "")).strip()

        if not order_state.items:
            await params.result_callback(
                {"saved": False, "error": "Order has no valid catalog items yet."}
            )
            return
        if not customer_confirmed:
            await params.result_callback(
                {"saved": False, "error": "Do not save until the caller explicitly confirms yes."}
            )
            return

        calc = calculate_order(order_state.items, menu, delivery, delivery_area)
        record = {
            "caller_number": caller_number,
            "business_name": persona["business_name"],
            "persona_id": persona["persona_id"],
            "items": calc["items"],
            "subtotal": calc["subtotal"],
            "delivery_area": calc["delivery_area"],
            "delivery_fee": calc["delivery_fee"],
            "total": calc["total"],
            "currency": currency,
            "name": name,
            "address": address,
            "notes": list(order_state.notes),
        }
        saved = await save_order(record)
        order_state.last_order_id = saved["order_id"]
        order_state.confirmed = True

        notified = await notify_owner_whatsapp(saved, session=http_session)
        await params.result_callback(
            {
                "saved": True,
                "order_id": saved["order_id"],
                "total": calc["total"],
                "currency": currency,
                "phone_last4": mask_phone(caller_number),
                "owner_notified": notified,
                "closing_script": format_script(persona["scripts"]["closing"], persona),
            }
        )

    async def handle_get_order_status(params: FunctionCallParams) -> None:
        # Authorize STRICTLY from the active call's `caller_number`, never from LLM arguments.
        order_id = str(params.arguments.get("order_id", "")).strip() or None
        result = get_order_status(caller_number, order_id=order_id, business=business)
        log_event(logger, "order_status_lookup", found=bool(result.get("found")))
        await params.result_callback(result)

    async def handle_cancel_order(params: FunctionCallParams) -> None:
        # Authorize AND mutate strictly inside one SQLite transaction scoped to `caller_number`.
        order_id = str(params.arguments.get("order_id", "")).strip() or order_state.last_order_id
        verdict = await asyncio.to_thread(
            cancel_order_for_caller_sync,
            caller_number,
            order_id,
            business,
        )
        log_event(
            logger,
            "order_cancel_attempt",
            found=bool(verdict.get("found")),
            cancelled=bool(verdict.get("cancelled")),
        )
        if verdict.get("needs_callback"):
            await save_callback_request(
                caller_number=caller_number,
                reason=f"cancel_request_late:{verdict.get('order_id', '')}",
                persona_id=persona["persona_id"],
            )
            await notify_owner_text(
                f"Cancel callback needed for order {verdict.get('order_id', '')} ({mask_phone(caller_number)}).",
                session=http_session,
            )
        await params.result_callback(verdict)

    async def handle_check_stock(params: FunctionCallParams) -> None:
        item_name = str(params.arguments.get("item_name", "")).strip()
        await params.result_callback(check_stock(item_name, business))

    async def handle_check_open_status(_params: FunctionCallParams) -> None:
        await params.result_callback(check_open_status(business))

    async def handle_get_delivery_info(params: FunctionCallParams) -> None:
        area = str(params.arguments.get("area", "")).strip()
        await params.result_callback(get_delivery_info(area, business))

    async def handle_get_offer_info(_params: FunctionCallParams) -> None:
        await params.result_callback(get_offer_info(business))

    async def handle_log_complaint(params: FunctionCallParams) -> None:
        cust_name = str(params.arguments.get("customer_name", "")).strip()
        issue = str(params.arguments.get("issue", "")).strip()
        raw_order_id = str(params.arguments.get("order_id", "")).strip()

        verified_order_id = ""
        if raw_order_id:
            owned = await asyncio.to_thread(verify_order_ownership_sync, caller_number, raw_order_id)
            if owned is None:
                log_event(logger, "complaint_order_unverified")
                await params.result_callback({"logged": False, "found": False, "message": "Order not found."})
                return
            verified_order_id = str(owned["order_id"])

        await save_complaint(
            customer_name=cust_name,
            phone=caller_number,
            issue=issue,
            order_id=verified_order_id,
            persona_id=persona["persona_id"],
        )
        await save_callback_request(
            caller_number=caller_number,
            reason=f"complaint:{issue[:120]}",
            persona_id=persona["persona_id"],
            notes=f"order_id={verified_order_id}" if verified_order_id else None,
        )
        await notify_owner_text(
            f"COMPLAINT ({persona['business_name']}): order={verified_order_id or 'n/a'}, "
            f"caller={mask_phone(caller_number)}, issue={issue[:200]}",
            session=http_session,
        )
        await params.result_callback(
            {
                "logged": True,
                "callback_scheduled": True,
                "complaint_policy": policies.get("complaint", ""),
                "late_delivery_policy": policies.get("late_delivery", ""),
                "message": "Complaint logged. Owner will call you back in 10 minutes.",
            }
        )

    async def handle_request_refund(params: FunctionCallParams) -> None:
        raw_order_id = str(params.arguments.get("order_id", "")).strip()
        reason = str(params.arguments.get("reason", "")).strip()

        verified_order_id = ""
        if raw_order_id:
            owned = await asyncio.to_thread(verify_order_ownership_sync, caller_number, raw_order_id)
            if owned is None:
                log_event(logger, "refund_order_unverified")
                await params.result_callback({"logged": False, "found": False, "message": "Order not found."})
                return
            verified_order_id = str(owned["order_id"])

        await save_refund(
            order_id=verified_order_id,
            reason=reason,
            caller_number=caller_number,
            persona_id=persona["persona_id"],
        )
        await notify_owner_text(
            f"REFUND REQUEST ({persona['business_name']}): order={verified_order_id or 'n/a'}, "
            f"caller={mask_phone(caller_number)}, reason={reason[:200]}",
            session=http_session,
        )
        await params.result_callback(
            {
                "logged": True,
                "order_id": verified_order_id,
                "refund_policy": policies.get("refund", ""),
                "message": "Refund request logged. Owner will call you within 1 hour.",
            }
        )

    async def handle_human_callback(params: FunctionCallParams) -> None:
        reason = str(params.arguments.get("reason", "caller_requested_human")).strip()
        await save_callback_request(
            caller_number=caller_number,
            reason=reason,
            persona_id=persona["persona_id"],
        )
        await notify_owner_text(
            f"CALLBACK REQUEST ({persona['business_name']}): "
            f"caller={mask_phone(caller_number)}, reason={reason[:200]}",
            session=http_session,
        )
        script = format_script(persona["scripts"]["human_transfer"], persona)
        await params.result_callback({"callback_recorded": True, "say": script})

    async def handle_save_order_note(params: FunctionCallParams) -> None:
        order_id = str(params.arguments.get("order_id", "")).strip()
        note = str(params.arguments.get("note", "")).strip()
        if not note:
            await params.result_callback({"saved": False, "message": "Note cannot be empty."})
            return

        # Only target the active cart when explicitly omitted or 'current'.
        if not order_id or order_id.lower() == "current":
            order_state.notes.append(note)
            await params.result_callback({"saved": True, "target": "current", "notes": order_state.notes})
            return

        # Existing order ID: verify ownership atomically; NEVER fall back to active cart.
        result = await asyncio.to_thread(
            append_order_note_for_caller_sync,
            caller_number,
            order_id,
            note,
        )
        log_event(logger, "order_note_existing", saved=bool(result.get("saved")))
        await params.result_callback(result)

    async def handle_get_product_detail(params: FunctionCallParams) -> None:
        product_name = str(params.arguments.get("product_name", "")).strip()
        detail = get_product_detail(product_name, business)
        if detail.get("needs_callback"):
            await save_callback_request(
                caller_number=caller_number,
                reason=f"unknown_product_question:{product_name}",
                persona_id=persona["persona_id"],
            )
        await params.result_callback(detail)

    def _instrument(tool_name: str, handler: Any) -> Any:
        async def _wrapped(params: FunctionCallParams) -> None:
            t0 = time.perf_counter()
            metrics.inc("tool_calls")
            try:
                normalized_args = parse_tool_call_arguments(params.arguments)
                params.arguments = normalized_args
                await handler(params)
                log_event(
                    logger,
                    "tool_called",
                    tool=tool_name,
                    duration_ms=round((time.perf_counter() - t0) * 1000.0),
                )
            except MalformedToolArgumentsError as exc:
                metrics.inc("tool_failures")
                log_event(
                    logger,
                    "tool_malformed_args",
                    level=logging.WARNING,
                    tool=tool_name,
                    error_type=type(exc).__name__,
                )
                await params.result_callback(
                    {"error": "Invalid tool arguments. Please try again with valid JSON fields."}
                )
            except Exception as exc:
                metrics.inc("tool_failures")
                log_event(
                    logger,
                    "tool_failed",
                    level=logging.ERROR,
                    tool=tool_name,
                    duration_ms=round((time.perf_counter() - t0) * 1000.0),
                    error_type=type(exc).__name__,
                )
                await params.result_callback(
                    {"error": "A temporary system error occurred. Please apologise and offer a callback."}
                )

        return _wrapped

    llm.register_function("update_order", _instrument("update_order", handle_update_order))
    llm.register_function("confirm_order", _instrument("confirm_order", handle_confirm_order))
    llm.register_function("get_order_status", _instrument("get_order_status", handle_get_order_status))
    llm.register_function("cancel_order", _instrument("cancel_order", handle_cancel_order))
    llm.register_function("check_stock", _instrument("check_stock", handle_check_stock))
    llm.register_function("check_open_status", _instrument("check_open_status", handle_check_open_status))
    llm.register_function("get_delivery_info", _instrument("get_delivery_info", handle_get_delivery_info))
    llm.register_function("get_offer_info", _instrument("get_offer_info", handle_get_offer_info))
    llm.register_function("log_complaint", _instrument("log_complaint", handle_log_complaint))
    llm.register_function("request_refund", _instrument("request_refund", handle_request_refund))
    llm.register_function("request_human_callback", _instrument("request_human_callback", handle_human_callback))
    llm.register_function("save_order_note", _instrument("save_order_note", handle_save_order_note))
    llm.register_function("get_product_detail", _instrument("get_product_detail", handle_get_product_detail))


# ---------------------------------------------------------------------------
# Main call pipeline runner
# ---------------------------------------------------------------------------

async def run_bot(
    webrtc_connection: SmallWebRTCConnection,
    resources: AppResources,
    *,
    caller_number: str = "unknown",
    http_session: aiohttp.ClientSession | None = None,
    call_id: str | None = None,
) -> None:
    """Run one voice call pipeline over a SmallWebRTCConnection with full call observability."""
    llm_config = resources.llm_config or load_llm_config(validate=True)

    active_call_id = call_id or new_call_id()
    call_token = set_call_id(active_call_id)
    started_at = time.perf_counter()
    disconnect_reason = "completed"
    metrics.inc("calls_started")

    persona = resources.persona
    log_event(
        logger,
        "call_started",
        persona_id=persona["persona_id"],
        voice=resources.voice_model_id,
        llm_provider=llm_config.provider,
        llm_model=llm_config.model,
    )

    order_state = OrderState(delivery_area=str(persona["delivery"]["free_area"]))

    try:
        transport = SmallWebRTCTransport(
            webrtc_connection=webrtc_connection,
            params=TransportParams(
                audio_in_enabled=True,
                audio_out_enabled=True,
            ),
        )

        stt = CPUWhisperSTTService(
            preloaded_model=resources.whisper_model,
            language=resources.stt_language,
            cpu_threads=CPU_THREADS,
            beam_size=2,
            vad_filter=True,
        )

        tts = LocalPiperTTSService(
            preloaded_voice=resources.piper_voice,
            voice_id=resources.voice_model_id,
            speed=resources.voice_speed,
            download_dir=MODELS_DIR / "piper",
        )

        apology_script = format_script(persona["scripts"]["human_transfer"], persona)
        llm = create_llm_service(
            llm_config,
            caller_number=caller_number,
            persona_id=persona["persona_id"],
            apology_text=apology_script,
        )

        _register_order_tools(
            llm,
            persona=persona,
            business=resources.business,
            order_state=order_state,
            caller_number=caller_number,
            http_session=http_session,
        )

        messages = [{"role": "system", "content": resources.system_prompt}]
        context = LLMContext(messages=messages, tools=_build_tool_definitions())

        vad_analyzer = SileroVADAnalyzer(
            params=VADParams(
                min_volume=0.6,
                stop_secs=0.4,  # 400 ms of silence
            )
        )
        user_aggregator, assistant_aggregator = LLMContextAggregatorPair(
            context,
            user_params=LLMUserAggregatorParams(
                vad_analyzer=vad_analyzer,
                # Pipecat 1.x configures interruptions on user turn start strategies
                # (PipelineParams.allow_interruptions was removed in 1.0+).
                user_turn_strategies=UserTurnStrategies(
                    start=[VADUserTurnStartStrategy(enable_interruptions=True)]
                ),
            ),
        )

        # Required pipeline order:
        # transport.input() -> STT -> user context aggregator -> LLM -> TTS
        # -> transport.output() -> assistant context aggregator
        pipeline = Pipeline(
            [
                transport.input(),
                stt,
                user_aggregator,
                llm,
                tts,
                transport.output(),
                assistant_aggregator,
            ]
        )

        task = PipelineTask(
            pipeline,
            params=PipelineParams(
                enable_metrics=True,
                enable_usage_metrics=True,
            ),
            observers=[TurnLatencyObserver()],
        )

        greeting = format_script(persona["scripts"]["greeting"], persona)

        @transport.event_handler("on_client_connected")
        async def on_client_connected(_transport: Any, _client: Any) -> None:
            log_event(logger, "call_connected", persona_id=persona["persona_id"])
            # Speak greeting straight through TTS without making an LLM request.
            await task.queue_frames([TTSSpeakFrame(greeting)])

        @transport.event_handler("on_client_disconnected")
        async def on_client_disconnected(_transport: Any, _client: Any) -> None:
            nonlocal disconnect_reason
            disconnect_reason = "caller_disconnected"
            await task.cancel()

        runner = PipelineRunner(handle_sigint=False)
        await runner.run(task)
    except asyncio.CancelledError:
        disconnect_reason = "cancelled"
        raise
    except Exception as exc:
        disconnect_reason = f"error:{type(exc).__name__}"
        raise
    finally:
        metrics.inc("calls_completed")
        log_event(
            logger,
            "call_ended",
            duration_ms=round((time.perf_counter() - started_at) * 1000.0),
            disconnect_reason=disconnect_reason,
            order_confirmed=order_state.confirmed,
            unconfirmed_items=len(order_state.items) if not order_state.confirmed else 0,
        )
        reset_call_id(call_token)
