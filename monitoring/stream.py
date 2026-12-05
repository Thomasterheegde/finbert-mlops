"""
Production monitoring stream for FinBERT sentiment API.

Reads headlines from data/stream.csv, sends them to the /predict endpoint,
and logs aggregated metrics to MLflow every WINDOW_SIZE predictions.

Each observation window logs:
    - Sentiment distribution (% positive, % negative, % neutral)
    - Average confidence score
    - Average latency (ms)

Run from the project root:
    python monitoring/stream.py
"""

import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import mlflow
import pandas as pd
import requests
from dotenv import load_dotenv

load_dotenv()

# API_HOST is the address the server listens on; "0.0.0.0" is not a valid
# address to connect to, so use 127.0.0.1 instead. (Not "localhost": on Windows
# that tries IPv6 first and adds ~2 s per request before falling back to IPv4.)
# Set API_URL to stream to another deployment,
# e.g. API_URL=http://<ecs-public-ip>:8000
_api_host = os.getenv("API_HOST", "127.0.0.1")
if _api_host in ("", "0.0.0.0", "localhost"):
    _api_host = "127.0.0.1"
API_URL = os.getenv("API_URL") or f"http://{_api_host}:{os.getenv('API_PORT', '8000')}"
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
# Separate experiment, so monitoring runs don't mix with the evaluation runs
# that promote.py reads.
MLFLOW_EXPERIMENT_NAME = os.getenv(
    "MLFLOW_MONITORING_EXPERIMENT_NAME", "finbert-monitoring"
)
SENTIMENTS = ("positive", "negative", "neutral")
WINDOW_SIZE = 50  # number of predictions per observation window
SLEEP_MS = 100    # delay between requests to simulate real traffic (ms)


def predict(text: str) -> dict:
    response = requests.post(
        f"{API_URL}/predict",
        json={"text": text},
        timeout=10,
    )
    response.raise_for_status()
    return response.json()

def log_window(window: list[dict], window_idx: int) -> None:
    """Log aggregated metrics for one observation window to MLflow."""
    n = len(window)
    metrics = {
        f"pct_{s}": 100 * sum(r["sentiment"] == s for r in window) / n
        for s in SENTIMENTS
    }
    metrics["avg_confidence"] = sum(r["confidence"] for r in window) / n
    metrics["avg_latency_ms"] = sum(r["latency_ms"] for r in window) / n
    metrics["window_size"] = n
    mlflow.log_metrics(metrics, step=window_idx)

    print(
        f"[window {window_idx}] n={n} "
        f"pos={metrics['pct_positive']:.0f}% "
        f"neg={metrics['pct_negative']:.0f}% "
        f"neu={metrics['pct_neutral']:.0f}% "
        f"conf={metrics['avg_confidence']:.3f} "
        f"latency={metrics['avg_latency_ms']:.1f}ms"
    )


def main():
    headlines = pd.read_csv("data/stream.csv")["text"].dropna().astype(str).tolist()
    print(f"Streaming {len(headlines)} headlines to {API_URL}")

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

    with mlflow.start_run(run_name="production-stream"):
        mlflow.log_params(
            {
                "api_url": API_URL,
                "window_size": WINDOW_SIZE,
                "sleep_ms": SLEEP_MS,
                "n_headlines": len(headlines),
            }
        )

        window: list[dict] = []
        window_idx = 0
        errors = 0
        for text in headlines:
            try:
                window.append(predict(text))
            except requests.RequestException as e:
                errors += 1
                print(f"Request failed: {e}")

            if len(window) == WINDOW_SIZE:
                log_window(window, window_idx)
                window, window_idx = [], window_idx + 1

            time.sleep(SLEEP_MS / 1000)

        # Log the last, partially filled window too.
        if window:
            log_window(window, window_idx)
            window_idx += 1

        mlflow.log_metrics({"total_errors": errors, "total_windows": window_idx})
        print(f"Done: {window_idx} windows logged, {errors} failed requests.")


if __name__ == "__main__":
    main()
