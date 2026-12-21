# System architecture

This diagram reflects the implementation in `server.py`, `bot.py`, `utils/`, the deployment files, and the configuration under `personas/` and `knowledge/`.

```mermaid
flowchart LR
    Caller[WhatsApp caller] <-->|Live audio / WebRTC| Meta[Meta WhatsApp Business Calling API]
    Meta -->|HTTPS webhook: GET verify, POST call events| Caddy[Caddy reverse proxy\nTLS / HTTPS]
    Caddy -->|HTTP :8000| API[FastAPI server\nserver.py]
    API -->|HMAC-SHA256 verification\ncall capacity reservation| Gate{Valid event and\ncall slot available?}
    Gate -->|No: reject / error| Meta
    Gate -->|Yes: accept and connect| WAClient[Pipecat WhatsAppClient\n+ SmallWebRTC connection]

    Browser[Optional browser test UI\nstatic/browser_test.html] <-->|WebRTC audio| WebRTC[SmallWebRTC signaling\n/api/offer]
    WebRTC --> API

    WAClient --> Transport[SmallWebRTCTransport\naudio input / output]
    Transport --> VAD[Silero VAD\nturn detection + interruption]
    VAD --> STT[Faster-Whisper base\nlocal CPU int8]
    STT --> UserCtx[Pipecat user context aggregator]
    UserCtx --> LLM[Groq API\nopenai/gpt-oss-20b]
    LLM <-->|13 function tools| Tools[Business and order tool handlers\nbot.py]
    Tools --> Logic[Python business logic\nutils/business_tools.py\nutils/order_parser.py]
    Logic <-->|Read config / catalog / policies| YAML[(YAML configuration\npersonas/active_persona.yaml\nknowledge/business.yaml)]
    Logic <-->|Read / write records| Store[(Local JSONL files\ndata/orders, complaints,\nrefunds, callbacks)]
    Logic -->|Optional owner alerts| MetaMsg[Meta WhatsApp Cloud API\nMessaging endpoint]

    LLM --> TTS[Piper TTS\nlocal CPU ONNX]
    TTS --> Out[Pipecat transport output]
    Out --> Transport
    Out --> AssistantCtx[Assistant context aggregator]
    AssistantCtx -.->|conversation context| UserCtx

    Startup[FastAPI lifespan startup] --> Preload[Load persona + business YAML\nbuild system prompt\npreload Whisper + Piper voice]
    Preload --> YAML
    Preload --> Runtime[(Shared in-process resources)]
    Runtime --> API
    Runtime --> STT
    Runtime --> TTS
    API --> Health[/GET health/]

    subgraph Deployment[Deployment and supporting workflows]
      Docker[Docker image\nPython 3.11, ffmpeg, espeak-ng]
      Compose[docker-compose\nvoice-agent + Caddy\n4 CPU / 4 GB, host network]
      Models[download_models.py\nWhisper + Piper model files]
      CI[GitHub Actions\ncompile + offline persona/order/business checks]
      Compose --> Docker
      Docker --> Models
    end
```

## Runtime flow

1. On process startup, `server.py` loads validated persona and business YAML, builds the system prompt, and loads the local Whisper and configured Piper models once. WhatsApp API clients and a shared HTTP session are initialized when credentials are present.
2. Meta webhook requests reach FastAPI through Caddy. `POST /whatsapp` verifies Meta's HMAC signature, reserves a call slot (`MAX_CONCURRENT_CALLS`, default 1), and delegates accepted calls to `WhatsAppClient`. Calls over capacity are rejected through the WhatsApp API.
3. Each accepted call runs one Pipecat pipeline. Caller audio passes through WebRTC, Silero VAD, Faster-Whisper, user context, Groq, Piper, and back to the caller. A configured greeting is spoken directly through TTS at connection time.
4. The LLM can invoke 13 registered tools. Deterministic Python code computes orders and applies business/policy lookups against the YAML configuration. Confirmed orders, complaints, refunds, and callback requests are persisted to local JSONL files. Owner notifications are best effort via the Meta messaging endpoint.
5. `GET /health` reports process/model/persona and call-capacity state. When browser mode is enabled, `/browser` and `/api/offer` provide an alternate local WebRTC entry point into the same voice pipeline.

## Boundaries and operational notes

- The runtime is a single Python process (`uvicorn --workers 1`) so model instances and call capacity are process-local. The JSONL files are local storage, not a shared database.
- Caddy terminates HTTPS and forwards to the FastAPI service. WebRTC media uses ICE with configured STUN and optional TURN; host networking is the documented Linux VPS deployment.
- Whisper and Piper run locally on CPU. Groq inference and Meta calling/messaging are external services.
- `download_models.py` supplies model artifacts used by the runtime. Docker downloads them at build time; Compose also bind-mounts host `models/`, `personas/`, `knowledge/`, and `data/` directories.
- The GitHub Actions workflow performs syntax compilation and offline persona/order/business checks; it does not exercise live WhatsApp, Groq, or call audio.
