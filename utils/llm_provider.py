"""Provider-agnostic LLM adapter layer for voice-shop-agent.

Supports:
- `groq` (default): retains exact existing Groq behavior (`openai/gpt-oss-20b`,
  `temperature=0.2`, `reasoning_effort="low"`, `include_reasoning=False`,
  `max_completion_tokens=300`).
- `openai_compatible` (aliases: `openai`, `openai-compatible`, `compatible`):
  any OpenAI-compatible chat-completions API configured with `LLM_BASE_URL`,
  `LLM_API_KEY`, and `LLM_MODEL`.
- Custom native adapters via `LLMProviderAdapter` + `register_adapter(...)`
  without changing the call pipeline or business tools.

Security & safety:
- API keys are NEVER included in `__repr__`, `safe_summary()`, or log output.
- Validates streaming and tool-calling requirements at startup and fails with
  a clear `LLMConfigError` instead of silently proceeding.
"""

from __future__ import annotations

import json
import os
import re
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlparse

DEFAULT_PROVIDER = "groq"
DEFAULT_GROQ_MODEL = "openai/gpt-oss-20b"
DEFAULT_GROQ_BASE_URL = "https://api.groq.com/openai/v1"

# Model ID patterns known NOT to support chat function/tool calling.
_NON_TOOL_MODEL_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(^|/|-)whisper", re.IGNORECASE),
    re.compile(r"(^|/|-)embed(ding)?", re.IGNORECASE),
    re.compile(r"(^|/|-)(bge|e5|nomic-embed)", re.IGNORECASE),
    re.compile(r"(^|/|-)tts($|-)", re.IGNORECASE),
    re.compile(r"(^|/|-)orpheus", re.IGNORECASE),
    re.compile(r"(^|/|-)llama-guard", re.IGNORECASE),
    re.compile(r"(^|/|-)moderation", re.IGNORECASE),
    re.compile(r"(^|/|-)rerank", re.IGNORECASE),
    re.compile(r"instruct-?completion|davinci|babbage", re.IGNORECASE),
)

_PROVIDER_ALIASES: dict[str, str] = {
    "groq": "groq",
    "openai": "openai_compatible",
    "openai_compatible": "openai_compatible",
    "openai-compatible": "openai_compatible",
    "compatible": "openai_compatible",
}


class LLMConfigError(ValueError):
    """Raised when LLM provider configuration is missing, invalid, or incapable."""


class MalformedToolArgumentsError(ValueError):
    """Raised when a provider emits unparseable tool-call arguments."""


def _parse_bool(raw: str | None, default: bool) -> bool:
    if raw is None or not raw.strip():
        return default
    val = raw.strip().lower()
    if val in {"1", "true", "yes", "on"}:
        return True
    if val in {"0", "false", "no", "off"}:
        return False
    raise LLMConfigError(f"Invalid boolean setting value: {raw!r}. Use true or false.")


def _parse_float(raw: str | None, default: float, name: str) -> float:
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw.strip())
    except ValueError as exc:
        raise LLMConfigError(f"{name} must be a number, got {raw!r}.") from exc


def _parse_int(raw: str | None, default: int, name: str) -> int:
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw.strip())
    except ValueError as exc:
        raise LLMConfigError(f"{name} must be an integer, got {raw!r}.") from exc


@dataclass(frozen=True)
class LLMConfig:
    """Resolved, validated configuration for the active LLM provider."""

    provider: str
    model: str
    api_key: str = field(repr=False)
    base_url: str = ""
    temperature: float = 0.2
    max_completion_tokens: int = 300
    timeout_seconds: float = 15.0
    reasoning_effort: str | None = None
    include_reasoning: bool | None = None
    supports_tools: bool = True
    supports_streaming: bool = True
    extra_body: dict[str, Any] = field(default_factory=dict)

    def safe_summary(self) -> dict[str, Any]:
        """Return non-secret metadata safe for logging and readiness responses."""
        return {
            "provider": self.provider,
            "model": self.model,
            "base_url": self.base_url or None,
            "api_key_configured": bool(self.api_key),
            "temperature": self.temperature,
            "max_completion_tokens": self.max_completion_tokens,
            "timeout_seconds": self.timeout_seconds,
            "reasoning_effort": self.reasoning_effort,
            "supports_tools": self.supports_tools,
            "supports_streaming": self.supports_streaming,
        }


def _check_model_tool_capability(model: str, supports_tools: bool) -> None:
    if not supports_tools:
        raise LLMConfigError(
            "LLM_SUPPORTS_TOOLS is false, but voice-shop-agent requires function/tool calling "
            "for its 13 business and order tools. Choose a tool-capable chat model."
        )
    for pattern in _NON_TOOL_MODEL_PATTERNS:
        if pattern.search(model):
            raise LLMConfigError(
                f"Model {model!r} does not appear to support function/tool calling. "
                "voice-shop-agent requires a streaming, tool-capable chat model."
            )


def _validate_base_url(base_url: str, *, required: bool) -> None:
    if not base_url:
        if required:
            raise LLMConfigError(
                "LLM_BASE_URL is required for provider 'openai_compatible' "
                "(example: https://api.openai.com/v1 or http://127.0.0.1:11434/v1)."
            )
        return
    parsed = urlparse(base_url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise LLMConfigError(
            f"Invalid LLM_BASE_URL {base_url!r}. Expected a full http:// or https:// URL."
        )


def parse_tool_call_arguments(raw_args: Any) -> dict[str, Any]:
    """Normalize provider tool-call arguments into a dict.

    Handles dicts, JSON strings, double-encoded JSON strings, and markdown-fenced
    JSON blocks emitted by some OpenAI-compatible models. Raises
    `MalformedToolArgumentsError` instead of silently passing corrupted args.
    """
    if raw_args is None:
        return {}
    if isinstance(raw_args, Mapping):
        return dict(raw_args)
    if not isinstance(raw_args, str):
        raise MalformedToolArgumentsError(
            f"Tool arguments must be a mapping or JSON string, got {type(raw_args).__name__}."
        )

    text = raw_args.strip()
    if not text:
        return {}

    # Strip ```json ... ``` fences sometimes produced by smaller open-weight models.
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.IGNORECASE | re.DOTALL)
    if fenced:
        text = fenced.group(1).strip()

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise MalformedToolArgumentsError(f"Malformed JSON in tool arguments: {exc.msg}") from exc

    # Some providers double-encode tool arguments as a JSON string inside a JSON string.
    if isinstance(parsed, str):
        try:
            parsed = json.loads(parsed)
        except json.JSONDecodeError as exc:
            raise MalformedToolArgumentsError(
                f"Malformed double-encoded JSON in tool arguments: {exc.msg}"
            ) from exc

    if not isinstance(parsed, dict):
        raise MalformedToolArgumentsError(
            f"Decoded tool arguments must be a JSON object, got {type(parsed).__name__}."
        )
    return parsed


def extract_stream_text(chunk: Any) -> str:
    """Extract assistant delta text from a streamed provider chunk (excluding reasoning)."""
    if chunk is None:
        return ""

    # Dict-shaped SSE payload (used by mocks & generic REST adapters).
    if isinstance(chunk, Mapping):
        choices = chunk.get("choices") or []
        if not choices:
            return ""
        first = choices[0] or {}
        delta = first.get("delta") if isinstance(first, Mapping) else None
        if isinstance(delta, Mapping):
            content = delta.get("content")
            return content if isinstance(content, str) else ""
        return ""

    # Object-shaped payload (OpenAI / Groq SDK ChatCompletionChunk).
    choices = getattr(chunk, "choices", None) or []
    if not choices:
        return ""
    delta = getattr(choices[0], "delta", None)
    if delta is None:
        return ""
    content = getattr(delta, "content", None)
    return content if isinstance(content, str) else ""


class LLMProviderAdapter(ABC):
    """Clean adapter contract for plugging in native or compatible LLM providers."""

    name: str

    @abstractmethod
    def validate_config(self, config: LLMConfig) -> None:
        """Validate provider-specific requirements; raise `LLMConfigError` on failure."""

    @abstractmethod
    def probe_url(self, config: LLMConfig) -> str | None:
        """Return a lightweight reachability check URL (e.g. `/models`), or None."""

    @abstractmethod
    def build_service(
        self,
        config: LLMConfig,
        *,
        caller_number: str,
        persona_id: str,
        apology_text: str,
        on_failure: Any,
    ) -> Any:
        """Construct the Pipecat LLM processor instance for a single call."""

    def parse_tool_arguments(self, raw_args: Any) -> dict[str, Any]:
        return parse_tool_call_arguments(raw_args)

    def extract_stream_text(self, chunk: Any) -> str:
        return extract_stream_text(chunk)

    def classify_error(self, exc: Exception) -> str:
        """Normalize provider errors into stable metric/callback reason codes."""
        status_code = getattr(exc, "status_code", None)
        exc_name = type(exc).__name__
        if status_code == 429 or "RateLimit" in exc_name:
            return f"{self.name}_rate_limit_429"
        if status_code in {401, 403} or "Authentication" in exc_name or "Permission" in exc_name:
            return f"{self.name}_auth_error"
        if status_code == 400 and "tool" in str(exc).lower():
            return f"{self.name}_tool_unsupported"
        if isinstance(exc, TimeoutError) or "Timeout" in exc_name:
            return f"{self.name}_timeout"
        if "Connection" in exc_name or isinstance(exc, ConnectionError):
            return f"{self.name}_connection_error"
        return f"{self.name}_error_{exc_name}"


class GroqAdapter(LLMProviderAdapter):
    """Native Groq adapter preserving existing `openai/gpt-oss-20b` defaults."""

    name = "groq"

    def validate_config(self, config: LLMConfig) -> None:
        if not config.api_key:
            raise LLMConfigError(
                "Missing API key for provider 'groq'. Set LLM_API_KEY or GROQ_API_KEY in .env."
            )
        if not config.model:
            raise LLMConfigError("Missing model for provider 'groq'. Set LLM_MODEL or GROQ_MODEL.")
        if not config.supports_streaming:
            raise LLMConfigError("LLM_SUPPORTS_STREAMING is false; streaming is required for voice calls.")
        _check_model_tool_capability(config.model, config.supports_tools)
        _validate_base_url(config.base_url, required=False)

    def probe_url(self, config: LLMConfig) -> str:
        base = (config.base_url or DEFAULT_GROQ_BASE_URL).rstrip("/")
        return f"{base}/models"

    def build_service(
        self,
        config: LLMConfig,
        *,
        caller_number: str,
        persona_id: str,
        apology_text: str,
        on_failure: Any,
    ) -> Any:
        import asyncio
        import time

        from pipecat.services.groq.llm import GroqLLMService

        extra_body = dict(config.extra_body)
        if config.include_reasoning is not None:
            extra_body["include_reasoning"] = config.include_reasoning
        extra_kwargs: dict[str, Any] = {}
        if extra_body:
            # groq==1.7.0 accepts non-typed API params safely inside extra_body.
            extra_kwargs["extra_body"] = extra_body

        settings_kwargs: dict[str, Any] = {
            "model": config.model,
            "temperature": config.temperature,
            "max_completion_tokens": config.max_completion_tokens,
        }
        if config.reasoning_effort is not None:
            settings_kwargs["reasoning_effort"] = config.reasoning_effort
        if extra_kwargs:
            settings_kwargs["extra"] = extra_kwargs

        adapter = self

        class _GroqService(GroqLLMService):
            def __init__(self) -> None:
                super().__init__(
                    api_key=config.api_key,
                    settings=GroqLLMService.Settings(**settings_kwargs),
                )

            async def _process_context(self, context: Any) -> None:
                t0 = time.perf_counter()
                try:
                    await asyncio.wait_for(
                        super()._process_context(context),
                        timeout=config.timeout_seconds,
                    )
                    _elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    _ = _elapsed_ms
                except Exception as exc:
                    reason = adapter.classify_error(exc)
                    await on_failure(self, reason, apology_text, exc)

        return _GroqService()


class OpenAICompatibleAdapter(LLMProviderAdapter):
    """Adapter for any OpenAI-compatible `/chat/completions` provider."""

    name = "openai_compatible"

    def validate_config(self, config: LLMConfig) -> None:
        _validate_base_url(config.base_url, required=True)
        if not config.api_key:
            raise LLMConfigError(
                "Missing LLM_API_KEY for provider 'openai_compatible'. "
                "For local servers without auth (e.g. Ollama), set a placeholder like LLM_API_KEY=ollama."
            )
        if not config.model:
            raise LLMConfigError(
                "Missing LLM_MODEL for provider 'openai_compatible'. "
                "Specify a streaming, tool-capable chat model ID."
            )
        if not config.supports_streaming:
            raise LLMConfigError("LLM_SUPPORTS_STREAMING is false; streaming is required for voice calls.")
        _check_model_tool_capability(config.model, config.supports_tools)

    def probe_url(self, config: LLMConfig) -> str:
        return f"{config.base_url.rstrip('/')}/models"

    def build_service(
        self,
        config: LLMConfig,
        *,
        caller_number: str,
        persona_id: str,
        apology_text: str,
        on_failure: Any,
    ) -> Any:
        import asyncio

        from pipecat.services.openai.llm import OpenAILLMService

        settings_kwargs: dict[str, Any] = {
            "model": config.model,
            "temperature": config.temperature,
            "max_completion_tokens": config.max_completion_tokens,
        }
        extra_kwargs: dict[str, Any] = {}
        extra_body = dict(config.extra_body)
        if config.reasoning_effort is not None:
            extra_body["reasoning_effort"] = config.reasoning_effort
        if config.include_reasoning is not None:
            extra_body["include_reasoning"] = config.include_reasoning
        if extra_body:
            extra_kwargs["extra_body"] = extra_body
        if extra_kwargs:
            settings_kwargs["extra"] = extra_kwargs

        adapter = self

        class _OpenAICompatibleService(OpenAILLMService):
            def __init__(self) -> None:
                super().__init__(
                    api_key=config.api_key,
                    base_url=config.base_url,
                    settings=OpenAILLMService.Settings(**settings_kwargs),
                )

            async def _process_context(self, context: Any) -> None:
                try:
                    await asyncio.wait_for(
                        super()._process_context(context),
                        timeout=config.timeout_seconds,
                    )
                except Exception as exc:
                    reason = adapter.classify_error(exc)
                    await on_failure(self, reason, apology_text, exc)

        return _OpenAICompatibleService()


_ADAPTER_REGISTRY: dict[str, LLMProviderAdapter] = {}


def register_adapter(adapter: LLMProviderAdapter, aliases: tuple[str, ...] = ()) -> None:
    """Register a provider adapter (used by built-ins and future native providers)."""
    canonical = adapter.name.strip().lower()
    _ADAPTER_REGISTRY[canonical] = adapter
    _PROVIDER_ALIASES[canonical] = canonical
    for alias in aliases:
        _PROVIDER_ALIASES[alias.strip().lower()] = canonical


def list_providers() -> list[str]:
    """Return canonical registered provider names."""
    return sorted(_ADAPTER_REGISTRY.keys())


def get_adapter(provider: str) -> LLMProviderAdapter:
    """Resolve an adapter by name or alias; raise `LLMConfigError` if unsupported."""
    key = (provider or "").strip().lower()
    canonical = _PROVIDER_ALIASES.get(key, key)
    adapter = _ADAPTER_REGISTRY.get(canonical)
    if adapter is None:
        supported = ", ".join(list_providers())
        raise LLMConfigError(
            f"Unsupported LLM_PROVIDER {provider!r}. Supported providers: {supported}."
        )
    return adapter


register_adapter(GroqAdapter())
register_adapter(OpenAICompatibleAdapter(), aliases=("openai", "openai-compatible", "compatible"))


def load_llm_config(env: Mapping[str, str] | None = None, *, validate: bool = True) -> LLMConfig:
    """Load provider configuration from env with full Groq backward compatibility.

    Precedence:
    - Provider: `LLM_PROVIDER` (default: `groq`)
    - Model:    `LLM_MODEL` -> `GROQ_MODEL` (for groq) -> `openai/gpt-oss-20b` (for groq)
    - API key:  `LLM_API_KEY` -> `GROQ_API_KEY` (for groq)
    - Base URL: `LLM_BASE_URL` -> `https://api.groq.com/openai/v1` (for groq)
    """
    source = os.environ if env is None else env
    raw_provider = (source.get("LLM_PROVIDER") or DEFAULT_PROVIDER).strip().lower()
    adapter = get_adapter(raw_provider)
    provider = adapter.name

    is_groq = provider == "groq"
    model = (source.get("LLM_MODEL") or (source.get("GROQ_MODEL") if is_groq else "") or "").strip()
    if is_groq and not model:
        model = DEFAULT_GROQ_MODEL

    api_key = (source.get("LLM_API_KEY") or (source.get("GROQ_API_KEY") if is_groq else "") or "").strip()
    base_url = (source.get("LLM_BASE_URL") or (DEFAULT_GROQ_BASE_URL if is_groq else "") or "").strip()

    temperature = _parse_float(source.get("LLM_TEMPERATURE"), 0.2, "LLM_TEMPERATURE")
    max_tokens = _parse_int(source.get("LLM_MAX_COMPLETION_TOKENS"), 300, "LLM_MAX_COMPLETION_TOKENS")
    timeout_s = _parse_float(source.get("LLM_TIMEOUT_SECONDS"), 15.0, "LLM_TIMEOUT_SECONDS")

    if not (0.0 <= temperature <= 2.0):
        raise LLMConfigError(f"LLM_TEMPERATURE must be between 0.0 and 2.0, got {temperature}.")
    if max_tokens < 50:
        raise LLMConfigError(f"LLM_MAX_COMPLETION_TOKENS must be at least 50, got {max_tokens}.")
    if timeout_s <= 0:
        raise LLMConfigError(f"LLM_TIMEOUT_SECONDS must be > 0, got {timeout_s}.")

    raw_reasoning = (source.get("LLM_REASONING_EFFORT") or "").strip()
    reasoning_effort = raw_reasoning or ("low" if is_groq and "gpt-oss" in model.lower() else None)

    raw_include_reasoning = source.get("LLM_INCLUDE_REASONING")
    if raw_include_reasoning is not None and raw_include_reasoning.strip():
        include_reasoning: bool | None = _parse_bool(raw_include_reasoning, False)
    else:
        include_reasoning = False if is_groq and "gpt-oss" in model.lower() else None

    supports_tools = _parse_bool(source.get("LLM_SUPPORTS_TOOLS"), True)
    supports_streaming = _parse_bool(source.get("LLM_SUPPORTS_STREAMING"), True)

    config = LLMConfig(
        provider=provider,
        model=model,
        api_key=api_key,
        base_url=base_url,
        temperature=temperature,
        max_completion_tokens=max_tokens,
        timeout_seconds=timeout_s,
        reasoning_effort=reasoning_effort,
        include_reasoning=include_reasoning,
        supports_tools=supports_tools,
        supports_streaming=supports_streaming,
    )
    if validate:
        adapter.validate_config(config)
    return config
