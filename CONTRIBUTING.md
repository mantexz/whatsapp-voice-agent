# Contributing to voice-shop-agent

Thank you for helping improve `voice-shop-agent`!

## Ground Rules

1. **No hard-coded businesses:** Never hard-code a real business name, town, currency, phone number, menu item, agent name, or greeting inside Python files. All shop-specific data belongs in `personas/*.yaml` and `knowledge/business.yaml`.
2. **No secrets, customer data, or models in git:** Never commit `.env`, API keys, runtime JSONL logs (`data/*.jsonl`), audio recordings (`*.wav`), or downloaded voice/STT models (`models/`).
3. **GPL-3.0-or-later compatibility:** Because `voice-shop-agent` depends on Piper (`piper1-gpl`), all contributions are licensed under **GPL-3.0-or-later**. **Do not modify the verbatim GPLv3 text in [LICENSE](LICENSE).**
4. **Commercial-safe voices only:** Any default voice added to `personas/` or `download_models.py` must be listed as commercial-use safe in `OHF-Voice/piper1-gpl/docs/COMMERCIAL_USE.md` and must **not** descend from `lessac`, `ryan`, or Mycroft Mimic 3 `apope` (`en_GB-alan-medium`). Record any required dataset attribution in [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).
5. **CPU-only:** Do not introduce LiveKit, GPU/CUDA-only dependencies, `pipecat-ai[all]`, or heavy models that exceed a 4 vCPU VPS latency budget.
6. **Tool & config consistency:**
   - Every tool JSON schema in `_build_tool_definitions()` in [bot.py](bot.py) must have a matching `llm.register_function(...)` handler.
   - Keep item names, prices, and delivery fees synchronized between `personas/active_persona.yaml` and `knowledge/business.yaml`.

## Development Workflow

1. Fork the repository and create a branch for your change (or work directly on your shop fork).
2. Use Python **3.11+** with the pinned CPU-only packages in [requirements.txt](requirements.txt).
3. Run the offline verification checks before committing (also enforced by CI in [.github/workflows/auto-commit.yml](.github/workflows/auto-commit.yml) and the local pre-commit hook):
   ```bash
   python -m py_compile bot.py server.py
   python test.py --persona --order --business
   ```
   When models and a test `GROQ_API_KEY` are available, also run:
   ```bash
   python test.py --tts --stt --groq
   ```
4. Keep changes small, well-commented, and easy for non-specialist business owners to read and customize.
