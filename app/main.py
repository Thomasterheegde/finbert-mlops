"""
Sentiment Prediction API.

Endpoints:
    GET  /health          — service health status
    POST /predict         — single headline sentiment
    POST /predict/batch   — batch headline sentiment
    GET  /metrics         — Prometheus metrics
"""

import json
import logging
import os
import time
from contextlib import asynccontextmanager
from datetime import UTC, datetime

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel
from utils import load_classifier

# Plain "%(message)s" format: each message is already a complete JSON object.
logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("sentiment-api")


def log(level: str, message: str, **kwargs) -> None:
    """Emit one structured log entry as a single-line JSON object."""
    entry = {
        "timestamp": datetime.now(UTC).isoformat(),
        "level": level.upper(),
        "message": message,
        **kwargs,
    }
    level_no = logging.getLevelNamesMapping().get(level.upper(), logging.INFO)
    logger.log(level_no, json.dumps(entry, default=str))


PREDICTION_REQUESTS = Counter(
    "prediction_requests",
    "Total number of predictions served, by predicted sentiment.",
    ["sentiment"],
)
PREDICTION_LATENCY = Histogram(
    "prediction_latency_ms",
    "Model inference latency per prediction in milliseconds.",
    buckets=(10, 25, 50, 100, 250, 500, 1000, 2500, 5000, 10000),
)
PREDICTION_ERRORS = Counter(
    "prediction_errors",
    "Total number of failed prediction requests.",
)

load_dotenv()

classifiers = {}

# Inputs longer than this get a warning, since the model truncates them.
MAX_TEXT_CHARS = 2000


class PredictRequest(BaseModel):
    text: str


class PredictBatchRequest(BaseModel):
    texts: list[str]


class PredictionResult(BaseModel):
    text: str
    sentiment: str
    confidence: float
    latency_ms: float


@asynccontextmanager
async def lifespan(app: FastAPI):
    log("INFO", "Loading model...")
    classifiers["sentiment"] = load_classifier()
    log("INFO", "Model loaded successfully")
    yield
    classifiers.clear()
    log("INFO", "Model unloaded")


app = FastAPI(title="Sentiment Analysis API", lifespan=lifespan)


def run_predictions(texts: list[str]) -> list[PredictionResult]:
    try:
        # Long inputs are silently truncated by the model; make that visible.
        for i, text in enumerate(texts):
            if len(text) > MAX_TEXT_CHARS:
                log(
                    "WARNING",
                    "Input text exceeds max length and will be truncated",
                    index=i,
                    length=len(text),
                    max_chars=MAX_TEXT_CHARS,
                )

        start = time.perf_counter()
        outputs = classifiers["sentiment"](texts, truncation=True, max_length=512)
        latency_ms = (time.perf_counter() - start) * 1000

        results = [
            PredictionResult(
                text=text,
                sentiment=out["label"],
                confidence=round(float(out["score"]), 4),
                latency_ms=round(latency_ms, 2),
            )
            for text, out in zip(texts, outputs)
        ]

        for result in results:
            PREDICTION_LATENCY.observe(latency_ms)
            PREDICTION_REQUESTS.labels(sentiment=result.sentiment).inc()
            log(
                "INFO",
                "Prediction served",
                sentiment=result.sentiment,
                confidence=result.confidence,
                latency_ms=result.latency_ms,
                text_length=len(result.text),
            )
        return results
    except Exception as e:
        PREDICTION_ERRORS.inc()
        log("ERROR", "Prediction failed", error=str(e), batch_size=len(texts))
        raise


@app.get("/metrics")
def metrics():
    """Expose Prometheus metrics in the text exposition format."""
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


def ensure_model_loaded() -> None:
    if "sentiment" not in classifiers:
        raise HTTPException(status_code=503, detail="Model not loaded")


@app.get("/health")
def health():
    """Return {"status": "ok"} when the model is loaded, HTTP 503 otherwise."""
    ensure_model_loaded()
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResult)
def predict(request: PredictRequest):
    """Predict the sentiment of a single headline."""
    ensure_model_loaded()
    if not request.text.strip():
        raise HTTPException(status_code=422, detail="text must not be empty")
    return run_predictions([request.text])[0]


@app.post("/predict/batch", response_model=list[PredictionResult])
def predict_batch(request: PredictBatchRequest):
    """Predict the sentiment of a list of headlines."""
    ensure_model_loaded()
    if not request.texts:
        raise HTTPException(status_code=422, detail="texts must not be empty")
    if any(not t.strip() for t in request.texts):
        raise HTTPException(status_code=422, detail="texts must not contain empty strings")
    return run_predictions(request.texts)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host=os.getenv("API_HOST", "0.0.0.0"),
        port=int(os.getenv("API_PORT", "8000")),
    )
