# FastAPI sentiment service (FinBERT)
FROM python:3.12-slim

# MODEL_SOURCE=huggingface is the default for deployments without an MLflow
# server (e.g. ECS); docker compose overrides it with the value from .env.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/app/.cache/huggingface \
    HF_MODEL_ID=baptle/FinBERT_market_based \
    MODEL_SOURCE=huggingface

WORKDIR /app

# Install dependencies first so this layer is cached between code changes.
# The CPU-only PyTorch index keeps the image several GB smaller than the CUDA build.
# fasttext has no prebuilt wheel for Python 3.12, so a C++ compiler is needed to
# build it; the compiler is removed again in the same layer to keep the image small.
COPY requirements.txt .
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential \
    && pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt \
    && apt-get purge -y --auto-remove build-essential \
    && rm -rf /var/lib/apt/lists/*

# Download the HuggingFace model and patch its broken id2label config at build
# time, so the container starts without needing to fetch or fix the model.
COPY scripts/smoke_test.py ./scripts/
RUN python scripts/smoke_test.py

# Application code (secrets such as .env are excluded via .dockerignore and
# passed at runtime instead).
COPY app/ ./app/
COPY params.yaml .

# Run as an unprivileged user.
RUN useradd --create-home --uid 1000 appuser \
    && mkdir -p "$HF_HOME" \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

# The model takes a while to load, hence the generous start period.
HEALTHCHECK --interval=30s --timeout=10s --start-period=120s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/health', timeout=5).status == 200 else 1)"

CMD ["python", "app/main.py"]
