"""Download local CPU models: Faster-Whisper base and all 3 Piper voice models.

Downloads each Piper voice's .onnx model, .onnx.json config, AND MODEL_CARD file
from Hugging Face (`rhasspy/piper-voices`), and checks that NO voice lists
`lessac` or `ryan` as its base model (whose licences restrict commercial use).

Usage:
    python download_models.py
    python download_models.py --skip-whisper
    python download_models.py --skip-piper
"""

from __future__ import annotations

import argparse
import logging
import os
import re
import sys
from pathlib import Path

import requests

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_MODELS_DIR = Path(os.getenv("MODELS_DIR", "models"))
if not DEFAULT_MODELS_DIR.is_absolute():
    DEFAULT_MODELS_DIR = PROJECT_ROOT / DEFAULT_MODELS_DIR

# Commercial-use friendly voices listed in OHF-Voice/piper1-gpl docs/COMMERCIAL_USE.md.
# None of these are derived from lessac or ryan.
PIPER_VOICES: tuple[str, ...] = (
    "en_GB-cori-medium",    # hifi_tts_92 base, CC BY 4.0 (requires attribution)
    "en_US-joe-medium",     # rdh base (CC0), dataset CC0
    "en_US-norman-medium",  # trained from scratch, LibriVox Public Domain
)

# Forbidden base models (non-commercial licences).
FORBIDDEN_BASES: tuple[str, ...] = ("lessac", "ryan")

HF_BASE_URL = "https://huggingface.co/rhasspy/piper-voices/resolve/main"


def _voice_hf_subpath(voice_id: str) -> str:
    """Convert a Piper voice id like 'en_GB-cori-medium' to its HF repo subpath."""
    match = re.fullmatch(r"([a-z]{2})_([A-Z]{2})-([^-]+)-([a-z]+)", voice_id)
    if not match:
        raise ValueError(f"Unexpected Piper voice id format: {voice_id!r}")
    lang, region, speaker, quality = match.groups()
    return f"{lang}/{lang}_{region}/{speaker}/{quality}"


def _download_file(url: str, dest: Path, timeout: int = 120) -> None:
    """Stream a file from URL to dest safely."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    logger.info("Downloading %s -> %s", url, dest)
    with requests.get(url, stream=True, timeout=timeout) as resp:
        resp.raise_for_status()
        with tmp.open("wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 256):
                if chunk:
                    f.write(chunk)
    tmp.replace(dest)


def verify_model_card(model_card_path: Path, voice_id: str) -> None:
    """Fail if the voice MODEL_CARD names lessac or ryan as a base model."""
    text = model_card_path.read_text(encoding="utf-8", errors="replace").lower()
    for line in text.splitlines():
        if any(marker in line for marker in ("fine-tuned", "finetuned", "base model", "based on", "from:")):
            for forbidden in FORBIDDEN_BASES:
                if forbidden in line:
                    raise RuntimeError(
                        f"LICENCE CHECK FAILED: {voice_id} MODEL_CARD mentions forbidden base "
                        f"'{forbidden}' on line: {line.strip()}"
                    )
    logger.info("Licence check passed for %s (no lessac/ryan base detected).", voice_id)


def download_piper_voices(piper_dir: Path, force: bool = False) -> None:
    """Download all configured Piper voices with .onnx, .onnx.json, and MODEL_CARD."""
    piper_dir.mkdir(parents=True, exist_ok=True)
    for voice_id in PIPER_VOICES:
        subpath = _voice_hf_subpath(voice_id)
        files = {
            f"{voice_id}.onnx": f"{HF_BASE_URL}/{subpath}/{voice_id}.onnx",
            f"{voice_id}.onnx.json": f"{HF_BASE_URL}/{subpath}/{voice_id}.onnx.json",
            f"{voice_id}.MODEL_CARD": f"{HF_BASE_URL}/{subpath}/MODEL_CARD",
        }
        for local_name, url in files.items():
            dest = piper_dir / local_name
            if dest.exists() and not force:
                logger.info("Already present: %s", dest)
                continue
            _download_file(url, dest)

        verify_model_card(piper_dir / f"{voice_id}.MODEL_CARD", voice_id)


def download_whisper_base(whisper_dir: Path) -> None:
    """Download the Faster-Whisper 'base' CTranslate2 model to models/whisper/base."""
    target = whisper_dir / "base"
    target.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading Faster-Whisper 'base' model into %s ...", target)

    from faster_whisper import download_model

    model_path = download_model("base", output_dir=str(target))
    logger.info("Faster-Whisper 'base' ready at: %s", model_path)


def main() -> int:
    parser = argparse.ArgumentParser(description="Download CPU models for voice-shop-agent.")
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument("--skip-whisper", action="store_true")
    parser.add_argument("--skip-piper", action="store_true")
    parser.add_argument("--force", action="store_true", help="Re-download existing Piper files.")
    args = parser.parse_args()

    try:
        if not args.skip_whisper:
            download_whisper_base(args.models_dir / "whisper")
        if not args.skip_piper:
            download_piper_voices(args.models_dir / "piper", force=args.force)
    except Exception as exc:
        logger.error("Model download failed: %s", exc)
        return 1

    logger.info("All requested models downloaded and verified.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
