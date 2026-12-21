# System architecture

This diagram reflects the implementation in `server.py`, `bot.py`, `utils/`, the deployment files, and the configuration under `personas/` and `knowledge/`.

```mermaid
flowchart LR
    Caller[WhatsApp caller] <-->|Live audio / WebRTC| Meta[Meta WhatsApp Business Calling API]
    Meta -->|HTTPS webhook: GET verify, POST call events| Caddy[Caddy reverse proxy\nTLS / HTTPS]
    Caddy -->|HTTP :8000| API[FastAPI server\nserver.py]
    API -->|HMAC-SHA256 verification\nretry dedup + call slot limit| Gate{Valid event and\ncall slot available?}
    Gate -->|No: reject / dedup| Meta
    Gate -->|Yes: accept and connect| WAClient[Pipecat WhatsAppClient\n+ SmallWebRTC connection]

    Browser[Optional browser test UI\nstatic/browser_test.html\ntoken-gated] <-->|WebRTC audio| WebRTC[SmallWebRTC signaling\n/api/offer]
    WebRTC --> API

    WAClient --> Transport[SmallWebRTCTransport\naudio input / output]
    Transport --> VAD[Silero VAD\nturn detection + interruption]
    VAD --> STT[Faster-Whisper base\nlocal CPU int8]
    STT --> UserCtx[Pipecat user context aggregator]
    UserCtx --> LLM[Provider-agnostic LLM adapter\nGroq default / OpenAI-compatible]
    LLM <-->|13 function tools| Tools[Business and order tool handlers\nbot.py]
    Tools --> Logic[Python business logic\nutils/business_tools.py\nutils/order_parser.py]
    Logic <-->|Read config / catalog / policies| YAML[(YAML configuration\npersonas/active_persona.yaml\nknowledge/business.yaml)]
    Logic <-->|Atomic caller-scoped txns| Store[(SQLite WAL database\ndata/shop.db\norders, complaints, refunds,\ncallbacks, processed_webhooks)]
    Logic -->|Optional owner alerts| MetaMsg[Meta WhatsApp Cloud API\nMessaging endpoint]

    LLM --> TTS[Piper TTS\nlocal CPU ONNX]
    TTS --> Out[Pipecat transport output]
    Out --> Transport
    Out --> AssistantCtx[Assistant context aggregator]
    AssistantCtx -.->|conversation context| UserCtx

    Startup[FastAPI lifespan startup] --> Preload[Load persona + business YAML\nvalidate LLM config + init SQLite\npreload Whisper + Piper voice]
    Preload --> YAML
    Preload --> Runtime[(Shared in-process resources)]
    Runtime --> API
    Runtime --> STT
    Runtime --> TTS
    API --> Health[/GET health + GET ready/]

    subgraph Deployment[Deployment and supporting workflows]
      Docker[Docker image\nPython 3.11, ffmpeg, espeak-ng]
      Compose[docker-compose\nvoice-agent + Caddy\n4 CPU / 4 GB, host network]
      Models[download_models.py\nWhisper + Piper model files]
      CI[GitHub Actions\ncompile + offline persona/order/business/llm/failures checks]
      Compose --> Docker
      Docker --> Models
    end
```

## Runtime flow

1. On process startup, `server.py` loads validated persona and business YAML, validates LLM provider configuration (`utils/llm_provider.py`), initializes SQLite (`data/shop.db`, WAL mode), builds the system prompt, and loads the local Whisper and configured Piper models once. WhatsApp API clients and a shared HTTP session are initialized when credentials are present.
2. Meta webhook requests reach FastAPI through Caddy. `POST /whatsapp` verifies Meta's HMAC signature, deduplicates webhook retries in SQLite (`processed_webhooks`), reserves call slots (`MAX_CONCURRENT_CALLS`, default 1), and delegates accepted calls to `WhatsAppClient`. Calls over capacity are rejected through the WhatsApp API.
3. Each accepted call runs one Pipecat pipeline with a correlation `call_id`. Caller audio passes through WebRTC, Silero VAD, Faster-Whisper, user context, the configured LLM adapter (Groq default or OpenAI-compatible), Piper, and back to the caller. A configured greeting is spoken directly through TTS at connection time.
4. The LLM can invoke 13 registered tools. Deterministic Python code computes totals and applies business/policy lookups against YAML. All existing-order operations (`get_order_status`, `cancel_order`, `update_order`, `save_order_note`, and order-linked `log_complaint` / `request_refund`) verify ownership strictly in SQLite using the active caller's normalized number. Owner notifications are best effort via the Meta messaging endpoint and never sent for unauthorized requests.
5. `GET /health` is the liveness probe; `GET /ready` checks loaded models, SQLite health, active LLM config, optional remote reachability (`READINESS_CHECK_REMOTE=true`), call capacity, and observability metrics. When browser mode is enabled, `/browser` and `/api/offer` are protected by `BROWSER_ACCESS_TOKEN` on non-loopback hosts.

## Boundaries and operational notes

- The runtime is a single Python process (`uvicorn --workers 1`) so model instances and call capacity are process-local. SQLite runs locally in WAL mode with atomic transactions, online backup (`backup_database()`), and retention pruning (`prune_old_records()`).
- Caddy terminates HTTPS and forwards to the FastAPI service. WebRTC media uses ICE with configured STUN and optional TURN; host networking is the documented Linux VPS deployment.
- Whisper and Piper run locally on CPU. The configured LLM provider API and Meta calling/messaging are external services.
- `download_models.py` supplies model artifacts used by the runtime. Docker downloads them at build time; Compose also bind-mounts host `models/`, `personas/`, `knowledge/`, and `data/` directories.
- The GitHub Actions workflow performs syntax compilation and offline `persona`, `order`, `business`, `llm`, and `failures` checks; it does not exercise live WhatsApp, LLM APIs, or call audio.
