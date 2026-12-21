# Contributing to voice-shop-agent

Thank you for helping improve `voice-shop-agent`!

## Ground Rules

1. **No hard-coded businesses:** Never hard-code a real business name, town, currency, phone number, menu item, agent name, or greeting inside Python files. All business-specific behavior belongs in YAML files under `personas/`.
2. **No secrets or models in git:** Never commit `.env`, API keys, customer orders (`data/`), or downloaded voice/STT models (`models/`).
3. **GPL-3.0-or-later compatibility:** Because `voice-shop-agent` depends on Piper (`piper1-gpl`), all contributions are licensed under **GPL-3.0-or-later**.
4. **Commercial-safe voices only:** Any default voice added to `personas/` or `download_models.py` must be listed as commercial-use safe in `OHF-Voice/piper1-gpl/docs/COMMERCIAL_USE.md` and must **not** be fine-tuned from `lessac` or `ryan`. Include any required dataset attribution in `THIRD_PARTY_LICENSES.md`.
5. **CPU-only:** Do not introduce GPU/CUDA-only dependencies or heavy models that blow past a 4 vCPU VPS latency budget.

## Development Workflow

1. Fork the repository and create a branch for your change.
2. Run Python 3.11+ with the pinned packages in `requirements.txt`.
3. Run tests before opening a pull request:
   ```bash
   python test.py --persona --orders
   ```
   (Run `--stt`, `--tts`, and `--groq` as well when models and a test key are available.)
4. Keep changes small, well-commented, and clear for non-specialist shop owners to follow.
