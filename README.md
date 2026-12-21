# voice-shop-agent

Open-source, CPU-only real-time AI voice agent that answers **WhatsApp voice calls**, takes orders with deterministic Python math, answers any business question from a single YAML knowledge base, handles complaints/refunds/cancellations/order status, and saves records safely in SQLite (`data/shop.db`, WAL mode).

Nothing about any specific business, town, country, or currency is hard-coded in Python. Each shop runs its own copy with its own `.env` keys and edits **`personas/active_persona.yaml`** (agent identity, voice, tone, scripts, menu, delivery) and **`knowledge/business.yaml`** (shop info, detailed catalog, payments, offers, policies, FAQ) with no code changes.

> **Licence:** `GPL-3.0-or-later` (required because it depends on Piper / `piper1-gpl`, which is GPL-3.0). See the verbatim [LICENSE](LICENSE) (GNU GPLv3), [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) (third-party licences and **CC BY 4.0** attribution for `en_GB-cori-medium`), and [CONTRIBUTING.md](CONTRIBUTING.md).

---

## How It Works

![voice-shop-agent system architecture](SYSTEM_ARCHITECTURE.png)

---

## Stack & Architecture

- **Transport:** Pipecat `WhatsAppClient` + `SmallWebRTCTransport` (direct to Meta WhatsApp Business Cloud API Calling — no LiveKit)
- **VAD:** Silero VAD inside Pipecat (`min_volume=0.6`, `stop_secs=0.4`)
- **STT:** Faster-Whisper `base` local, CPU `int8`, `cpu_threads=4`, `beam_size=2`, `vad_filter=True`
- **LLM:** Provider-agnostic adapter layer ([utils/llm_provider.py](utils/llm_provider.py)) — defaults to **Groq** `openai/gpt-oss-20b` (`temperature=0.2`, `reasoning_effort="low"`, `include_reasoning=False`, `max_completion_tokens=300`), and supports any **OpenAI-compatible** streaming + tool-calling API or custom native adapter.
- **TTS:** Piper local (`piper-tts` / `OHF-Voice/piper1-gpl`), CPU ONNX
- **Pipeline:** `transport.input() -> STT -> user context aggregator -> LLM -> TTS -> transport.output() -> assistant context aggregator` (interruptions enabled)
- **Target latency (end of speech to first audio):** `1.2 – 1.9 s` (every turn logs STT, LLM, TTS, and end-to-end timings)
- **Startup preloading:** Persona, business knowledge (`knowledge/business.yaml`), Whisper weights, and Piper voice load **once at startup**, never per call or per turn.
- **Concurrency:** `MAX_CONCURRENT_CALLS=1` by default; extra calls are rejected via the WhatsApp Calling API before answering.
- **Why not `pipecat-ai[all]` or `en_GB-alan-medium`:** `pipecat-ai[all]` pulls in LiveKit and heavy unused extras, so [requirements.txt](requirements.txt) pins `pipecat-ai[webrtc,silero,whisper,groq,piper]==1.17.0`. `en_GB-alan-medium` is excluded because its `MODEL_CARD` names `lessac` as its base and its dataset reserves all rights (Mycroft AI); Nimal uses commercial-safe Public Domain `en_US-norman-medium` instead.

---

## What Agent Can Handle

Every question is answered strictly from **`knowledge/business.yaml`** + **`personas/active_persona.yaml`**. Anything missing triggers a callback request — the agent never invents prices, ingredients, hours, fees, offers, or policies.

| Customer Says | Agent Action / Tool |
| --- | --- |
| Order request ("Order ekak danna") | `update_order(items)` (deterministic Python math), read back items + total, ask name & address, save via `confirm_order` only after caller says yes |
| Product/service details ("Kottu eke monada?" / dosage / haircut details) | `get_product_detail(product_name)` — reads `catalog_detailed` strictly |
| Spicy / allergens / availability / stock | `get_product_detail` + `check_stock(item_name)` (suggests alternatives if out of stock) |
| Customization / allergy note ("No onion, extra spicy") | `save_order_note(order_id, note)` |
| Order status / ETA ("Mage order eka koheda?") | `get_order_status(order_id?)` — authorized strictly from the active WhatsApp caller number (optional `order_id` selects only among that caller's own orders) |
| Cancel / Change order | `cancel_order(order_id)` / `update_order(order_id, changes)` — enforces 5-minute policy window |
| Wrong / missing / cold / late delivery / complaint | Apologise, explain policy, `log_complaint` (SQLite `complaints`), log callback, notify owner if configured (verifies order ownership when `order_id` is given) |
| Refund request | Explain `policies.refund`, `request_refund` (SQLite `refunds`), notify owner (verifies order ownership when `order_id` is given) |
| Open hours / location | `check_open_status()` + `shop.address` / `opening_hours` |
| Delivery / service area & fee | `get_delivery_info(area)` |
| Payment methods | Answers from `payments` section |
| Offers / promos / loyalty | `get_offer_info()` |
| FAQ (halal, vegetarian, parking, etc.) | Answers strictly from `faq` section |
| Ask for a human | `request_human_callback(reason)` (SQLite `callbacks`) — owner calls back in 10 minutes |
| Anything not in YAML | Says *"Sorry, eka shop eken ahala kiyannam, owner will call you"* and logs callback |
| Privacy | Never repeats full phone number or full address (last 4 digits only); never shares another customer's data |

### Switch to a Completely New Shop (No Code Changes)

To reuse `voice-shop-agent` for a **Pharmacy, Salon, Grocery, Hardware, Bakery, or Clothing Shop**:
1. Edit [personas/active_persona.yaml](personas/active_persona.yaml) (business name, type, location, currency, menu/services, delivery fee, agent name/tone/voice).
2. Edit [knowledge/business.yaml](knowledge/business.yaml) (`shop`, `catalog_detailed`, `delivery_or_service`, `payments`, `offers`, `policies`, `faq`).
3. Restart the server (`python server.py` or `docker compose restart voice-agent`).

---

## Owner Duties & Legal Checklist

Every business owner running their own copy is responsible for:
1. **Your own accounts & keys:** Use your own Meta WhatsApp Business account, Groq API key, domain, and server. Never share keys or commit `.env`.
2. **AI disclosure:** Clearly inform callers (in your greeting script or business profile) that they are speaking to an AI assistant if required in your region.
3. **Data protection:** `data/shop.db` (`orders`, `complaints`, `refunds`, `callbacks`, `processed_webhooks`) stores caller phone numbers, names, and delivery addresses. Secure your server, restrict access, run online backups (`utils.storage.backup_database()`), prune old rows (`DATA_RETENTION_DAYS=90`, `utils.storage.prune_old_records()`), and never expose `data/` publicly.
4. **Voice attribution:** If you use the default Rani voice (`en_GB-cori-medium`), retain the CC BY 4.0 attribution for Hi-Fi TTS reader 92 (Cori Samuel) listed in [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).

---

## 1. Run Locally (Python 3.11, CPU-only)

1. **System prerequisites:**
   - Python **3.11** (tested dependencies also support 3.11–3.14; 3.11 is the Docker target)
   - `ffmpeg` and `espeak-ng` installed on your PATH
2. **Install dependencies:**
   ```bash
   python3.11 -m venv .venv
   # Linux/macOS:
   source .venv/bin/activate
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1

   pip install --upgrade pip
   pip install -r requirements.txt
   ```
3. **Download local models (Whisper base + all 3 Piper voices + MODEL_CARD checks):**
   ```bash
   python download_models.py
   ```
   This downloads to `models/whisper/base` and `models/piper/` and automatically verifies no voice is based on `lessac` or `ryan`.
4. **Configure environment:**
   ```bash
   cp .env.example .env
   ```
   Fill in your LLM provider key (default: `GROQ_API_KEY`, or `LLM_PROVIDER`/`LLM_BASE_URL`/`LLM_API_KEY`/`LLM_MODEL` for any OpenAI-compatible API) and Meta credentials when ready for WhatsApp.
5. **Run tests:**
   ```bash
   # Fast offline checks (no models or API key required):
   python -m py_compile bot.py server.py
   python test.py --persona --order --business --llm --failures

   # Full suite (includes local TTS, STT, and Groq API):
   python test.py
   ```
6. **Optional — talk to your agent in a browser (no WhatsApp account needed):**
   ```bash
   python test.py --browser
   ```
   Open `http://127.0.0.1:8000/browser`, click **Start Call**, and speak into your microphone.
7. **Run the webhook server:**
   ```bash
   python server.py
   ```
   Check health at `http://127.0.0.1:8000/health`.

---

## 2. Run with Docker (4 vCPU VPS)

1. Copy `.env.example` to `.env` and fill in your keys plus `DOMAIN=voice.yourdomain.com`.
2. Download models onto the host once so the `./models:/app/models` bind mount is populated:
   ```bash
   python download_models.py
   ```
   *(Alternatively, remove the `./models:/app/models` bind mount in `docker-compose.yml` to use the models baked directly into the image.)*
3. Build and start both `voice-agent` and the Caddy HTTPS reverse proxy:
   ```bash
   docker compose up -d --build
   ```
4. Check status and logs:
   ```bash
   docker compose ps
   docker compose logs -f voice-agent
   ```
5. Verify health:
   ```bash
   curl https://voice.yourdomain.com/health
   ```

### WebRTC Networking & STUN/TURN Guidance

- **Firewall:** Allow `80/tcp` and `443/tcp` (HTTPS webhook + Caddy ACME certs). `network_mode: host` on Linux gives `aiortc` direct access to the VPS public IP and ephemeral UDP ports for WebRTC media.
- **STUN (default):** `STUN_URL=stun:stun.l.google.com:19302` works for most public-IP VPS hosts.
- **TURN (strict NAT / no audio):** If calls connect but you hear silence, run `coturn` or a managed TURN relay and set `TURN_URL`, `TURN_USERNAME`, and `TURN_CREDENTIAL` in `.env`.

---

## 3. Switch Persona (Rani → Kasun in 2 Steps)

No Python edits required!

1. **Copy the Kasun YAML over `active_persona.yaml`:**
   ```bash
   # Linux/macOS:
   cp personas/kasun_funny_male.yaml personas/active_persona.yaml
   # Windows PowerShell:
   Copy-Item personas/kasun_funny_male.yaml personas/active_persona.yaml
   ```
2. **Restart the server:**
   ```bash
   # Local: stop and run `python server.py`
   # Docker:
   docker compose restart voice-agent
   ```

Kasun's voice (`en_US-joe-medium`), greeting, humour, and speaking style take effect immediately on the next call.

---

## 4. Test With a Real WhatsApp Call (Meta Test Number First)

1. **Create a Meta App:** Go to [Meta for Developers](https://developers.facebook.com/), create a **Business** app, and add the **WhatsApp** product.
2. **Copy credentials into `.env`:**
   - `WHATSAPP_TOKEN` (use a System User permanent token for production; temporary token works for quick tests)
   - `WHATSAPP_PHONE_NUMBER_ID` (from WhatsApp → API Setup, start with Meta's **test number**)
   - `WHATSAPP_APP_SECRET` (from App Settings → Basic)
   - `WHATSAPP_WEBHOOK_VERIFICATION_TOKEN` (any random secret string you choose)
3. **Expose HTTPS webhook:**
   - On a VPS: use the included Caddy proxy (`https://voice.yourdomain.com/whatsapp`).
   - Locally: run a tunnel such as `ngrok http 8000` and copy the `https://...` URL.
4. **Configure Webhook in Meta Dashboard:**
   - Callback URL: `https://<your-domain-or-ngrok>/whatsapp`
   - Verify token: exact value of `WHATSAPP_WEBHOOK_VERIFICATION_TOKEN`
   - Subscribe to the **`calls`** webhook field (and enable **Calling** on your WhatsApp Business phone number settings).
5. **Place a test call:** Call the Meta test number from an authorized test phone number on WhatsApp.
6. **Verify end-to-end:**
   - Confirm the greeting plays immediately without waiting for the LLM.
   - Order an item (e.g., *"two Chicken Fried Rice within town"*), verify the agent reads back the Python-computed total (`3700 LKR`), give your name and address, and say **yes**.
   - Check SQLite (`data/shop.db`, `orders` table) for the saved record and inspect logs for per-turn `STT`, `LLM`, `TTS`, and end-to-end latency.
   - Call a second time while one call is active to confirm `MAX_CONCURRENT_CALLS=1` rejects the extra call.

---

## Configuration Reference

### Environment Variables (`.env`)

| Variable | Default | Purpose |
| --- | --- | --- |
| `LLM_PROVIDER` | `groq` | Active LLM adapter (`groq` or `openai_compatible`) |
| `LLM_MODEL` | `openai/gpt-oss-20b` | Streaming, tool-capable chat model ID |
| `LLM_API_KEY` | *(falls back to `GROQ_API_KEY`)* | API key for the active LLM provider |
| `LLM_BASE_URL` | *(Groq default)* | Required for `openai_compatible` (e.g. `https://api.openai.com/v1`) |
| `GROQ_API_KEY` | *(backward-compatible default)* | Used when `LLM_PROVIDER=groq` and `LLM_API_KEY` is unset |
| `GROQ_MODEL` | `openai/gpt-oss-20b` | Used when `LLM_PROVIDER=groq` and `LLM_MODEL` is unset |
| `WHATSAPP_TOKEN` | *(required for WA)* | Meta WhatsApp Cloud API access token |
| `WHATSAPP_PHONE_NUMBER_ID` | *(required for WA)* | Meta business phone number ID |
| `WHATSAPP_APP_SECRET` | *(required for WA)* | Used to verify `X-Hub-Signature-256` webhooks |
| `WHATSAPP_WEBHOOK_VERIFICATION_TOKEN` | *(required for WA)* | Token matched on `GET /whatsapp` |
| `OWNER_PHONE` | *(blank)* | Optional owner WhatsApp number for order/complaint/refund/callback alerts |
| `WHATSAPP_OWNER_TEMPLATE_NAME` | *(blank)* | Approved Meta template name for alerts outside the 24h window |
| `WHATSAPP_OWNER_TEMPLATE_LANG` | `en` | Language code for the owner WhatsApp template |
| `ACTIVE_PERSONA` | `personas/active_persona.yaml` | Path to active YAML persona |
| `BUSINESS_KNOWLEDGE` | `knowledge/business.yaml` | Path to single-source-of-truth business YAML |
| `MAX_CONCURRENT_CALLS` | `1` | Max simultaneous calls (extras rejected via WA API) |
| `OMP_NUM_THREADS` / `MKL_NUM_THREADS` | `4` | CPU thread cap for CTranslate2 / ONNX Runtime |
| `MODELS_DIR` / `DATA_DIR` | `models` / `data` | Directories for downloaded models and SQLite database (`data/shop.db`) |
| `HOST` / `PORT` / `LOG_LEVEL` | `0.0.0.0` / `8000` / `INFO` | Server bind address, port, and logging verbosity |
| `DOMAIN` | `localhost` | Public domain for automatic Caddy HTTPS in Docker |
| `STUN_URL` / `TURN_*` | Google STUN | ICE servers for WebRTC media |
| `ENABLE_BROWSER_MODE` | `false` | Expose `/browser` and `/api/offer` for local testing (keep `false` in production) |
| `BROWSER_ACCESS_TOKEN` | *(blank)* | Required token for `/browser` and `/api/offer` on non-loopback hosts |
| `READINESS_CHECK_REMOTE` | `false` | When `true`, `/ready` probes the active LLM provider's `/models` URL (cached 30s) |
| `DATA_RETENTION_DAYS` | `90` | Default retention window for `prune_old_records()` |

### Business Knowledge Schema (`knowledge/business.yaml`)

All 7 sections are validated at startup (generic field names work for any shop type):
- `shop`: `name`, `owner_name`, `phone`, `whatsapp`, `address`, `google_map_link`, `timezone`, `opening_hours` (`monday_sunday`, `friday_prayer_break`, `holidays`), `delivery_hours`/`service_hours`, `pickup_available`, `dine_in_available`, `parking`
- `catalog_detailed`: list of `{name, price, aliases?, details, spicy_level, allergens, prep_time, portion, available, out_of_stock, customizable[]}`
- `delivery_or_service`: `free_area`, `extra_area`, `extra_fee`, `areas_we_deliver[]`, `areas_we_dont_deliver[]`, `min_order_for_delivery`, `delivery_time_minutes`
- `payments`: `methods[]`, `cod_available`, `card_on_delivery`, `bank_details`, `advance_payment_needed`
- `offers`: `current_offer`, `promo_codes[]`, `loyalty`
- `policies`: `complaint`, `refund`, `cancel`, `cancel_window_minutes`, `order_change`, `order_change_window_minutes`, `late_delivery`, `hygiene`, `allergens_policy`
- `faq`: list of `{q, a}` entries

> Keep item names, prices, and delivery fees synchronized between `personas/active_persona.yaml` and `knowledge/business.yaml`.

### LLM Provider Configuration (Provider-Agnostic)

The call pipeline and 13 business tools do not depend on a single LLM vendor. Configure providers in `.env` (existing `GROQ_API_KEY` / `GROQ_MODEL` remain fully supported as defaults):

| Provider Mode | `.env` Settings | Notes |
| --- | --- | --- |
| **Groq (default)** | `LLM_PROVIDER=groq` (or omit), `GROQ_API_KEY=...`, `GROQ_MODEL=openai/gpt-oss-20b` | Preserves `reasoning_effort="low"` and `include_reasoning=False` |
| **OpenAI** | `LLM_PROVIDER=openai_compatible`, `LLM_BASE_URL=https://api.openai.com/v1`, `LLM_API_KEY=sk-...`, `LLM_MODEL=gpt-4o-mini` | Uses Pipecat's built-in `OpenAILLMService` |
| **OpenRouter** | `LLM_PROVIDER=openai_compatible`, `LLM_BASE_URL=https://openrouter.ai/api/v1`, `LLM_API_KEY=sk-or-...`, `LLM_MODEL=openai/gpt-4.1-mini` | Choose a model supporting streaming tool calls |
| **Local Ollama / vLLM** | `LLM_PROVIDER=openai_compatible`, `LLM_BASE_URL=http://127.0.0.1:11434/v1`, `LLM_API_KEY=ollama`, `LLM_MODEL=qwen2.5:7b-instruct` | Requires a tool-capable chat model |
| **Custom native adapter** | Subclass `LLMProviderAdapter` and call `register_adapter(...)` in [utils/llm_provider.py](utils/llm_provider.py) | Zero changes to `bot.py` pipeline or business tools |

**Tool-calling & streaming requirements:**
- Startup validation refuses `LLM_SUPPORTS_TOOLS=false`, `LLM_SUPPORTS_STREAMING=false`, missing `LLM_BASE_URL`/key/model, or known non-tool models (e.g., `whisper-*`, `embed*`, `tts-*`, `llama-guard*`).
- Smaller open-weight models and some gateways occasionally return double-encoded JSON, markdown-fenced JSON, or unparseable tool arguments. `parse_tool_call_arguments()` normalizes valid encodings and rejects malformed JSON safely without executing corrupted calls.
- Reasoning models (like `openai/gpt-oss-20b`) need sufficient `LLM_MAX_COMPLETION_TOKENS` (default `300`) so reasoning tokens do not exhaust the reply budget.

### Health Endpoints
- **`GET /health` (liveness):** Returns HTTP `200 {"status": "ok"}` while the server process is alive (used by Docker `HEALTHCHECK` so a transient API blip doesn't drop an active call).
- **`GET /ready` (readiness):** Checks loaded models/YAML, SQLite health, active LLM provider config (`llm_provider`, `llm_model`, `llm_configured`), optional remote reachability (`llm_remote` when `READINESS_CHECK_REMOTE=true`), call capacity, and observability counters (`calls_started`, `calls_rejected`, `duplicate_webhooks`, `tool_failures`, `llm_failures`, `storage_failures`). Returns HTTP **`503`** (`status: "not_ready"`) if anything required is missing.

### Project Structure

```text
bot.py                      # Pipecat pipeline, preloaded CPU STT/TTS, Groq LLM, 13 tools
server.py                   # FastAPI webhook (/whatsapp, /health, optional /browser)
prompt.py                   # build_system_prompt(persona, business)
download_models.py          # Downloads Whisper base + Piper voices + MODEL_CARD checks
test.py                     # --persona, --order, --business, --tts, --stt, --groq, --browser
personas/                   # Rani, Kasun, Nimal, and active_persona.yaml
knowledge/business.yaml     # Single source of truth for shop details & policies
utils/personality_manager.py# Persona & knowledge loader/validator/switcher
utils/order_parser.py       # Deterministic menu matching & order math
utils/business_tools.py     # Pure-Python business knowledge & order-policy helpers
utils/storage.py            # SQLite WAL persistence (orders/complaints/refunds/callbacks) + alerts
static/browser_test.html    # Local SmallWebRTC browser test UI
scripts/auto-commit.sh      # Helper script to stage, commit, and push updates
.github/workflows/          # GitHub Actions CI running offline checks on push
Dockerfile, docker-compose.yml, Caddyfile
LICENSE, THIRD_PARTY_LICENSES.md, CONTRIBUTING.md
```

---

## Known Notes & Current Limitations

- **Default fallback phrasing:** Some default fallback messages in `prompt.py` and `utils/business_tools.py` use Sri Lankan Singlish (matching the demo shop); adjust them if deploying in another language/region.
- **Public holidays:** `check_open_status()` automatically checks daily hours and the Friday prayer break, while holiday dates (e.g., Poya Day) are returned as text for the agent to mention.
- **Order ownership authorization:** ALL existing-order tools (`get_order_status`, `cancel_order`, `update_order` with `order_id`, `save_order_note` with `order_id`, and order-specific `log_complaint` / `request_refund`) verify ownership strictly in SQL using the normalized active WhatsApp caller number (`caller_number_norm`). An `order_id` only selects among that caller's own orders — names, phone suffixes, and foreign order IDs never grant access, unusable caller identities fail closed, mutations verify ownership in the same transaction, and missing/unauthorized lookups return the same generic `"Order not found."` response. When a caller has multiple orders and omits `order_id`, `get_order_status()` returns only their most recent order.
- **LLM input budget:** Full business context + 13 tool schemas add ~2,400–2,800 input tokens per turn; monitor active LLM provider rate limits (`429`) and TTFT latency.
- **CI:** [.github/workflows/auto-commit.yml](.github/workflows/auto-commit.yml) runs `python -m py_compile bot.py server.py` and `python test.py --persona --order --business` on every push to `main`.

---

## Licence Notice

```text
voice-shop-agent
Copyright (C) 2026  Chehan Mendiya and voice-shop-agent contributors

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.
```

The verbatim GNU GPLv3 text is stored unmodified in [LICENSE](LICENSE). See [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) for dependencies and voice model attributions.

### Persona YAML Schema (`personas/*.yaml`)

Every file **must** define all fields (validated strictly at startup):
- Identity: `persona_id`, `name`, `gender`, `age`, `role`
- Business: `business_name`, `business_type`, `location`, `currency`
- `personality`: `tone`, `speaking_style`, `humour`, `energy`, `formality`, `empathy`
- `voice`: `engine` (`piper`), `model`, `speed`, `pitch` (must be `1.0`; Piper has no pitch control and logs a warning otherwise)
- `language`: `primary`, `stt_code`, `greeting_language`, `examples` (exactly 3 sentences)
- `behaviour`: `max_reply_words`, `always_confirm_order`, `never_invent_prices`, `if_unclear`, `if_angry_customer`, `if_out_of_menu`, `upsell`
- `scripts`: `greeting`, `order_confirm_template`, `ask_name_address`, `closing`, `human_transfer` (supports `{name}` and `{business_name}`)
- `menu`: list of `{name, price, aliases?}`
- `delivery`: `free_area`, `extra_area`, `extra_fee`, `free_area_minutes`

---

## Costs, Limits & 4-vCPU Checklist

### Estimated Running Costs (~1 hour of calls/day, 1 concurrent call)
- **STT (Faster-Whisper base) & TTS (Piper):** **$0** (runs locally on CPU)
- **LLM (default: Groq `openai/gpt-oss-20b`):** Very low / free-tier eligible for light usage (pricing & rate limits vary by chosen LLM provider)
- **VPS (4 vCPU, 4 GB RAM, CPU-only):** Typical budget cloud VPS
- **Meta WhatsApp Calling:** Check current Meta Cloud API Calling & template pricing for your country; free-form owner alerts only succeed inside Meta's 24-hour customer service window (otherwise an approved template is logged/required).

### 4-vCPU Checklist
- [x] `OMP_NUM_THREADS=4` and `MKL_NUM_THREADS=4` set before ML imports
- [x] Faster-Whisper `base`, `compute_type="int8"`, `device="cpu"`, `cpu_threads=4`, `beam_size=2`, `vad_filter=True`
- [x] Piper `use_cuda=False`, ONNX voice loaded once at startup
- [x] Silero VAD inside Pipecat: `min_volume=0.6`, `stop_secs=0.4`
- [x] `uvicorn --workers 1` so models and `MAX_CONCURRENT_CALLS` live in one process
- [x] No GPU/CUDA/torch dependencies installed
- [x] Groq `429` and timeout handling apologises by voice and logs a callback in SQLite (`data/shop.db`)
- [x] Secrets and full phone numbers are never logged
