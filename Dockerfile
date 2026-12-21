# voice-shop-agent — CPU-only image tuned for a 4 vCPU VPS
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=4 \
    MKL_NUM_THREADS=4 \
    MODELS_DIR=/app/models \
    DATA_DIR=/app/data \
    ACTIVE_PERSONA=personas/active_persona.yaml

# System dependencies: ffmpeg (audio transcoding), espeak-ng (Piper phonemizer),
# libgomp1 (OpenMP for CTranslate2/ONNX Runtime CPU threads).
RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg \
        espeak-ng \
        libgomp1 \
        curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install pinned CPU-only Python dependencies first for better layer caching.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application source and persona configs (never copy .env, data/, or secrets).
COPY bot.py server.py prompt.py download_models.py test.py ./
COPY utils ./utils
COPY personas ./personas
COPY knowledge ./knowledge
COPY static ./static

# Pre-download Faster-Whisper base and all 3 Piper voices with MODEL_CARD licence checks.
RUN python download_models.py

# Ensure runtime directories exist.
RUN mkdir -p /app/data /app/models

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/health || exit 1

# Keep 1 worker so preloaded Whisper/Piper weights and MAX_CONCURRENT_CALLS stay in one process.
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
