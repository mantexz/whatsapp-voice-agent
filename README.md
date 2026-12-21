# voice-shop-agent

An open-source AI voice agent that answers WhatsApp voice calls and takes orders for any business. It runs on a CPU-only server.

> **Status:** this README describes the planned project. Check every command against the code once it is built, then remove this note.

## Read this first

- **WhatsApp eligibility:** Meta requires a daily messaging limit of at least 2,000 unique recipients for calling on a real number. Test numbers bypass this.
- **Number:** it must be on the WhatsApp Cloud API, not in use on the WhatsApp or WhatsApp Business app.
- **Calls only:** typed chat orders are not handled.
- **Tell callers** they are speaking to an AI.

## What it does

1. Answers a WhatsApp voice call and greets the caller.
2. Takes the order from your menu.
3. Reads back the items and total.
4. Asks for name and address.
5. Saves the confirmed order to `data/orders.jsonl`.

## How it works

`WhatsApp call → Silero VAD → Faster-Whisper → Groq LLM → Piper → caller`

| Part | Tool | Runs |
| --- | --- | --- |
| Pipeline and WhatsApp connection | Pipecat | Your server |
| Speech to text | Faster-Whisper `base`, int8 | Your server |
| Language model | Groq `openai/gpt-oss-20b` | Groq API |
| Text to speech | Piper | Your server |

Python calculates all totals. The language model never does the arithmetic.

## Requirements

- 4 vCPU, 8 GB RAM, 20 GB SSD, Ubuntu 22.04
- Python 3.11, or Docker with Docker Compose
- A domain with HTTPS
- Your own Meta developer and Groq accounts

## Setup

### 1. Get the code

```bash
git clone <your-repository-url>
cd voice-shop-agent
cp .env.example .env
```

### 2. Fill in `.env`

| Variable | What it is |
| --- | --- |
| `GROQ_API_KEY` | Key from the Groq console |
| `WHATSAPP_TOKEN` | Meta access token |
| `WHATSAPP_PHONE_NUMBER_ID` | ID of your WhatsApp number |
| `WHATSAPP_APP_SECRET` | Meta app secret, used to check webhooks |
| `WHATSAPP_WEBHOOK_VERIFICATION_TOKEN` | A random string you choose |
| `OWNER_PHONE` | Where order notices go |
| `ACTIVE_PERSONA` | Default `personas/active_persona.yaml` |
| `MAX_CONCURRENT_CALLS` | Default `1` |
| `OMP_NUM_THREADS`, `MKL_NUM_THREADS` | `4` |

Never commit `.env`.

### 3a. Run locally

```bash
sudo apt install ffmpeg espeak-ng
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python download_models.py
python test.py
uvicorn server:app --host 0.0.0.0 --port 8000
```

### 3b. Or run with Docker

```bash
docker compose up -d --build
docker compose logs -f voice-agent
```

## Test without WhatsApp

```bash
python test.py --browser
```

Open the address it prints and talk to the agent through your microphone.

## Connect WhatsApp

1. Create an app at developers.facebook.com and add the WhatsApp product.
2. Copy the access token, phone number ID and app secret into `.env`.
3. Set the webhook URL to `https://your-domain/whatsapp`, with your verification token.
4. Subscribe to the `calls` webhook field.
5. Enable calling on the phone number.
6. Call the test number from an allowed phone.

## Configure your business

Edit `personas/active_persona.yaml`, then restart. No code changes are needed.

| Section | Fields |
| --- | --- |
| Identity | `persona_id`, `name`, `gender`, `age`, `role` |
| Business | `business_name`, `business_type`, `location`, `currency` |
| `personality` | `tone`, `speaking_style`, `humour`, `energy`, `formality`, `empathy` |
| `voice` | `engine`, `model`, `speed`, `pitch` |
| `language` | `primary`, `stt_code`, `greeting_language`, `examples` |
| `behaviour` | Reply length, confirmation, unclear speech, angry callers, upselling |
| `scripts` | `greeting`, `order_confirm_template`, `ask_name_address`, `closing`, `human_transfer` |
| `menu` | `name`, `price`, optional `aliases` |
| `delivery` | `free_area`, `extra_area`, `extra_fee`, `free_area_minutes` |

`pitch` must stay at `1.0`, because Piper has no pitch control.

### Switch persona

```bash
cp personas/kasun_funny_male.yaml personas/active_persona.yaml
docker compose restart voice-agent
```

The examples are Rani (friendly), Kasun (funny) and Nimal (professional). Their business, menu and prices are fictional.

## Performance

The target is 1.2 to 1.9 seconds from the end of speech to the first reply audio. This is not yet measured. Check the per-turn timings in the logs.

- [ ] Whisper `base`, `int8`, 4 threads, beam size 2
- [ ] Models loaded once at startup
- [ ] One concurrent call
- [ ] No GPU libraries installed

## Limits and costs

- Groq's free plan for this model has been listed as 30 requests and 8K tokens per minute, with 1K requests and 200K tokens per day. Check your account's current limits.
- Speech to text and text to speech have no per-use fee.
- You pay for your server, domain and any paid Groq or Meta usage.

## Troubleshooting

| Problem | Check |
| --- | --- |
| Webhook verification fails | HTTPS works and the verification token matches |
| Calls don't arrive | `calls` is subscribed and calling is enabled |
| Call connects but is silent | Server firewall and STUN/TURN settings |
| `429` errors | You have reached a Groq limit |
| Words are misheard | Test with real callers. Accents and mixed languages may transcribe poorly |

## Privacy

Orders contain names, phone numbers and addresses. Restrict access to `data/`, delete records you no longer need, and follow your local data protection law.

## Voices and licences

The project is released under GPL-3.0-or-later, because Piper's engine uses that licence.

Voice models have their own licences. The defaults are `en_GB-cori-medium`, `en_US-joe-medium` and `en_US-norman-medium`. Check each `MODEL_CARD` and Piper's [commercial use list](https://github.com/OHF-Voice/piper1-gpl/blob/main/docs/COMMERCIAL_USE.md), and give credit where required. Do not assume any other voice is allowed for business use.

## Contributing

Open an issue before large changes. Run `python test.py` before sending a pull request. Never include secrets or customer data. See `CONTRIBUTING.md`.