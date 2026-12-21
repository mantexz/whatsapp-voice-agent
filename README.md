# voice-shop-agent

Open-source, CPU-only real-time AI voice agent that answers **WhatsApp voice calls**, takes orders, confirms items and totals using deterministic Python math, asks for the caller's name and address, and saves confirmed orders to `data/orders.jsonl`.

Nothing about any specific business, town, country, or currency is hard-coded in Python. Each shop runs its own copy with its own `.env` keys and edits **one YAML file** to change business name, agent name, gender, personality, voice, scripts, menu, and delivery rules.

> **Licence:** `GPL-3.0-or-later` (required because it depends on Piper / `piper1-gpl`, which is GPL-3.0). See [LICENSE](LICENSE) and [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) for third-party licences and voice dataset attributions (including the **CC BY 4.0** attribution for `en_GB-cori-medium`).

---

## Stack & Architecture

- **Transport:** Pipecat `WhatsAppClient` + `SmallWebRTCTransport` (direct to Meta WhatsApp Business Cloud API Calling — no LiveKit)
- **VAD:** Silero VAD inside Pipecat (`min_volume=0.6`, `stop_secs=0.4`)
- **STT:** Faster-Whisper `base` local, CPU `int8`, `cpu_threads=4`, `beam_size=2`, `vad_filter=True`
- **LLM:** Groq API `openai/gpt-oss-20b` (`temperature=0.2`, `reasoning_effort="low"`, `include_reasoning=False`, `max_completion_tokens=300`)
- **TTS:** Piper local (`piper-tts` / `OHF-Voice/piper1-gpl`), CPU ONNX
- **Pipeline:** `transport.input() -> STT -> user context aggregator -> LLM -> TTS -> transport.output() -> assistant context aggregator` (interruptions enabled)
- **Target latency (end of speech to first audio):** `1.2 – 1.9 s` (every turn logs STT, LLM, TTS, and end-to-end timings)
- **Startup preloading:** Persona, Whisper weights, and Piper voice load **once at startup**, never per call or per turn.
- **Concurrency:** `MAX_CONCURRENT_CALLS=1` by default; extra calls are rejected via the WhatsApp Calling API before answering.

---

## Owner Duties & Legal Checklist

Every business owner running their own copy is responsible for:
1. **Your own accounts & keys:** Use your own Meta WhatsApp Business account, Groq API key, domain, and server. Never share keys or commit `.env`.
2. **AI disclosure:** Clearly inform callers (in your greeting script or business profile) that they are speaking to an AI assistant if required in your region.
3. **Data protection:** `data/orders.jsonl` and `data/callbacks.jsonl` store caller phone numbers, names, and delivery addresses. Secure your server, restrict access, back up/delete records according to local privacy law, and never expose `data/` publicly.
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
   Fill in `GROQ_API_KEY` (and Meta credentials when ready for WhatsApp).
5. **Run component tests:**
   ```bash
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
   - Check `data/orders.jsonl` for the saved record and inspect logs for per-turn `STT`, `LLM`, `TTS`, and end-to-end latency.
   - Call a second time while one call is active to confirm `MAX_CONCURRENT_CALLS=1` rejects the extra call.

---

## Configuration Reference

### Environment Variables (`.env`)

| Variable | Default | Purpose |
| --- | --- | --- |
| `GROQ_API_KEY` | *(required)* | Groq API key for `openai/gpt-oss-20b` |
| `GROQ_MODEL` | `openai/gpt-oss-20b` | Groq chat model ID |
| `WHATSAPP_TOKEN` | *(required for WA)* | Meta WhatsApp Cloud API access token |
| `WHATSAPP_PHONE_NUMBER_ID` | *(required for WA)* | Meta business phone number ID |
| `WHATSAPP_APP_SECRET` | *(required for WA)* | Used to verify `X-Hub-Signature-256` webhooks |
| `WHATSAPP_WEBHOOK_VERIFICATION_TOKEN` | *(required for WA)* | Token matched on `GET /whatsapp` |
| `OWNER_PHONE` | *(blank)* | Optional owner WhatsApp number for order alerts |
| `WHATSAPP_OWNER_TEMPLATE_NAME` | *(blank)* | Approved Meta template name for alerts outside the 24h window |
| `ACTIVE_PERSONA` | `personas/active_persona.yaml` | Path to active YAML persona |
| `MAX_CONCURRENT_CALLS` | `1` | Max simultaneous calls (extras rejected via WA API) |
| `OMP_NUM_THREADS` / `MKL_NUM_THREADS` | `4` | CPU thread cap for CTranslate2 / ONNX Runtime |
| `STUN_URL` / `TURN_*` | Google STUN | ICE servers for WebRTC media |
| `ENABLE_BROWSER_MODE` | `false` | Expose `/browser` and `/api/offer` for local testing |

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
- **LLM (Groq `openai/gpt-oss-20b`):** Very low / free-tier eligible for light usage (check current Groq pricing & rate limits)
- **VPS (4 vCPU, 4 GB RAM, CPU-only):** Typical budget cloud VPS
- **Meta WhatsApp Calling:** Check current Meta Cloud API Calling & template pricing for your country; free-form owner alerts only succeed inside Meta's 24-hour customer service window (otherwise an approved template is logged/required).

### 4-vCPU Checklist
- [x] `OMP_NUM_THREADS=4` and `MKL_NUM_THREADS=4` set before ML imports
- [x] Faster-Whisper `base`, `compute_type="int8"`, `device="cpu"`, `cpu_threads=4`, `beam_size=2`, `vad_filter=True`
- [x] Piper `use_cuda=False`, ONNX voice loaded once at startup
- [x] Silero VAD inside Pipecat: `min_volume=0.6`, `stop_secs=0.4`
- [x] `uvicorn --workers 1` so models and `MAX_CONCURRENT_CALLS` live in one process
- [x] No GPU/CUDA/torch dependencies installed
- [x] Groq `429` and timeout handling apologises by voice and logs `data/callbacks.jsonl`
- [x] Secrets and full phone numbers are never logged
