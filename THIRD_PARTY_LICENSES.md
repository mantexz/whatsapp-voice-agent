# Third-Party Licences & Voice Attributions

`voice-shop-agent` is released under **GPL-3.0-or-later** (see [LICENSE](LICENSE)) because it depends on Piper (`piper1-gpl` / `piper-tts`), which is licensed under **GPL-3.0**.

## Software Dependencies

| Package / Component | Licence | Source |
| --- | --- | --- |
| `piper-tts` (`OHF-Voice/piper1-gpl`) | GPL-3.0 | https://github.com/OHF-Voice/piper1-gpl |
| `pipecat-ai` | BSD-2-Clause | https://github.com/pipecat-ai/pipecat |
| `faster-whisper` | MIT | https://github.com/SYSTRAN/faster-whisper |
| `silero-vad` (bundled via Pipecat) | MIT | https://github.com/snakers4/silero-vad |
| `groq` Python SDK | Apache-2.0 | https://github.com/groq/groq-python |
| `onnxruntime` | MIT | https://github.com/microsoft/onnxruntime |
| `fastapi` | MIT | https://github.com/fastapi/fastapi |
| `uvicorn` | BSD-3-Clause | https://github.com/encode/uvicorn |
| `aiohttp` | Apache-2.0 | https://github.com/aio-libs/aiohttp |
| `requests` | Apache-2.0 | https://github.com/psf/requests |
| `python-dotenv` | BSD-3-Clause | https://github.com/theskumar/python-dotenv |
| `PyYAML` | MIT | https://github.com/yaml/pyyaml |
| `espeak-ng` (system package in Docker) | GPL-3.0-or-later | https://github.com/espeak-ng/espeak-ng |
| `ffmpeg` (system package in Docker) | LGPL-2.1+ / GPL-2+ | https://ffmpeg.org |

## Default Voice Models (Commercial Use Verified)

Models are **not** committed to this repository; `download_models.py` downloads them from [`rhasspy/piper-voices`](https://huggingface.co/rhasspy/piper-voices) along with each `MODEL_CARD` and checks that none descend from `lessac` or `ryan`.

Per [`OHF-Voice/piper1-gpl/docs/COMMERCIAL_USE.md`](https://github.com/OHF-Voice/piper1-gpl/blob/main/docs/COMMERCIAL_USE.md):

| Voice Model | Base Model | Dataset Licence | Commercial Use & Attribution |
| --- | --- | --- | --- |
| `en_GB-cori-medium` (Rani) | `hifi_tts_92` (Cori Samuel) | **CC BY 4.0** (Hi-Fi Multi-Speaker English TTS Dataset, sourced from LibriVox) | Commercial use **permitted with attribution**: credit *Hi-Fi Multi-Speaker English TTS Dataset (reader 92, Cori Samuel)* and link to the dataset/MODEL_CARD. |
| `en_US-joe-medium` (Kasun) | `rdh` (Flemish male, CC0) | **CC0** | Commercial use **permitted**, no attribution required. |
| `en_US-norman-medium` (Nimal) | Trained from scratch | **Public Domain** (LibriVox) | Commercial use **permitted**, no attribution required. |

> **Why `lessac`, `ryan`, and `en_GB-alan-medium` are excluded:** `lessac` and `ryan` restrict commercial use. `en_GB-alan-medium` is fine-tuned from `lessac` and uses Mycroft Mimic 3 `apope` recordings (*"Copyright 2022 Mycroft AI, All Rights Reserved"*), so `en_US-norman-medium` is retained for Nimal instead. Always inspect `models/piper/*.MODEL_CARD` before deploying a different voice.

### Required Attribution Notice (for `en_GB-cori-medium`)

> Voice `en_GB-cori-medium` is trained using audio from **reader 92 (Cori Samuel)** of the **Hi-Fi Multi-Speaker English TTS Dataset** (licensed under **Creative Commons Attribution 4.0 International — CC BY 4.0**), derived from public-domain recordings on LibriVox.org.
