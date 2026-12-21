# Contributing to voice-shop-agent

Thanks for helping improve `voice-shop-agent`. Contributions are welcome through GitHub pull requests.

## Ways to contribute

- Report a bug or suggest an improvement in a GitHub issue.
- Fork the repository, create a branch, make a focused change, and open a pull request against `main`.
- If the repository owner has invited you as a collaborator, create a topic branch in the shared repository and open a pull request against `main`.

Please describe the problem, the behavior you changed, and how you checked the change. For larger changes, open an issue first to agree on the approach.

## Development setup

Use Python 3.11 or later. The application targets CPU-only deployment and uses pinned dependencies from `requirements.txt`.

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell
.venv\Scripts\Activate.ps1

pip install --upgrade pip
pip install -r requirements.txt
```

For local configuration, copy `.env.example` to `.env` and use your own credentials. Don’t use production customer data or credentials in development.

## Checks

Run the offline checks relevant to your change before opening a pull request:

```bash
python -m py_compile bot.py server.py
python test.py --persona --order --business
python test.py --failures --llm
```

The `--failures` and `--llm` checks use local or mocked data and do not need live provider credentials. Model and live-service checks are optional and require downloaded model files and your own API credentials:

```bash
python download_models.py
python test.py --tts --stt
python test.py --groq
```

For the browser call test, enable `ENABLE_BROWSER_MODE` in your local `.env` and follow the README instructions. Keep it disabled in production unless you have configured access protection.

## Project guidelines

1. **Keep business-specific data in configuration.** Don’t hard-code a shop name, owner, location, phone number, currency, menu item, price, greeting, or policy in Python. Put persona details in `personas/*.yaml` and business facts in `knowledge/business.yaml`.
2. **Keep order math deterministic.** Never trust prices or totals supplied by the LLM. Calculate them from validated configuration in Python.
3. **Preserve customer privacy.** Don’t log full phone numbers, addresses, API keys, or call audio. Every operation on an existing order must verify ownership from the active call’s normalized caller number; an order ID alone is not authorization. Add tests for both allowed and denied access.
4. **Keep storage and migrations safe.** Runtime records use SQLite under `data/`. Make schema changes backward-compatible where practical, and add tests for migrations, authorization, and failure behavior.
5. **Keep tool definitions in sync.** Every function schema in `bot.py` must have a registered handler. Update `prompt.py` and tests when tool behavior or arguments change.
6. **Keep persona and business data aligned.** Item names, prices, and delivery fees in `personas/active_persona.yaml` should agree with `knowledge/business.yaml`.
7. **Keep the runtime CPU-focused.** Don’t add GPU/CUDA-only dependencies, `pipecat-ai[all]`, or unrelated heavy services without discussing the deployment impact.
8. **Choose voices with compatible rights.** Check commercial use requirements for any Piper model added to the project and record required attribution in `THIRD_PARTY_LICENSES.md`.
9. **Protect credentials and generated files.** Never commit `.env`, secrets, real customer records, database files, audio recordings, or downloaded models. The repository’s `.gitignore` excludes these files; check `git status` before committing.
10. **Respect the license.** Contributions are provided under GPL-3.0-or-later. Don’t alter the verbatim license text in `LICENSE`.

## Pull request checklist

- [ ] The change solves a focused problem and includes an explanation in the pull request.
- [ ] Relevant offline checks pass.
- [ ] Tests cover important success, failure, and privacy cases.
- [ ] Documentation and `.env.example` are updated if configuration or behavior changed.
- [ ] No secrets, customer data, model files, database files, or generated audio are included.
- [ ] Third-party code, model, and voice licensing or attribution requirements are documented.

GitHub Actions runs the project’s configured offline checks for pull requests to `main`. A maintainer reviews and merges contributions.
