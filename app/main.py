"""
Sentiment Prediction API.

Endpoints:
    GET  /health          — service health status
    POST /predict         — single headline sentiment
    POST /predict/batch   — batch headline sentiment
    GET  /metrics         — Prometheus metrics
"""

import os
import time
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from utils import load_classifier

# TODO (Task 6)
# Configure the Python logger using basicConfig.


# TODO (Task 6)
# Implement a structured logging helper that emits each log entry as a JSON
# object containing at least a timestamp, level, and message field.
def log(level: str, message: str, **kwargs) -> None:
    pass


# TODO (Task 6)
# Define the following Prometheus metrics:
# 1. A Counter for the total number of prediction requests, labelled by sentiment.
# 2. A Histogram for prediction latency in milliseconds.
# 3. A Counter for the total number of prediction errors.
# Then instrument run_predictions() to update each metric accordingly.
# Documentation: https://prometheus.io/docs/concepts/metric_types/
PREDICTION_REQUESTS = None
PREDICTION_LATENCY = None
PREDICTION_ERRORS = None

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

        # TODO (Task 6): Observe latency_ms on PREDICTION_LATENCY and increment
        # PREDICTION_REQUESTS (labelled by sentiment) for each prediction.

        # TODO (Task 6): Log each prediction using log() with sentiment, confidence,
        # and latency_ms fields.
        return results
    except Exception as e:
        # TODO (Task 6): Increment PREDICTION_ERRORS, log the error using log(),
        # then re-raise.
        log("ERROR", "Prediction failed", error=str(e))
        raise


# TODO (Task 6): Implement the /metrics endpoint.
# Return the Prometheus metrics in the correct format using generate_latest()
# and CONTENT_TYPE_LATEST.
# Documentation: https://prometheus.io/docs/instrumenting/exposition_formats/
@app.get("/metrics")
def metrics():
    raise NotImplementedError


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
