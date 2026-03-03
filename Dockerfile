FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MATCHA_HOME=/opt/matcha-cache \
    MATCHA_API_HOST=0.0.0.0 \
    MATCHA_API_PORT=8001 \
    MATCHA_API_MODEL=matcha_ljspeech \
    MATCHA_API_STEPS=6 \
    MATCHA_API_WARMUP=true

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    espeak-ng \
    libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml requirements.txt setup.py MANIFEST.in README.md ./
COPY matcha ./matcha
COPY configs ./configs

RUN pip install --upgrade pip setuptools wheel && pip install -e .

EXPOSE 8001

CMD ["python", "-m", "matcha.api.server"]

