"""
Integration tests for the Sentiment Analysis API.
"""

import pytest
from fastapi.testclient import TestClient

VALID_SENTIMENTS = {"positive", "negative", "neutral"}
RESULT_FIELDS = {"text", "sentiment", "confidence", "latency_ms"}

HEADLINES = [
    "The company reported record profits and raised its dividend.",
    "The firm filed for bankruptcy after massive losses.",
    "Stocks closed flat on Friday amid low trading volume.",
]


def assert_valid_result(result: dict, text: str) -> None:
    assert set(result) == RESULT_FIELDS
    assert result["text"] == text
    assert result["sentiment"] in VALID_SENTIMENTS
    assert 0.0 <= result["confidence"] <= 1.0
    assert result["latency_ms"] >= 0.0


def test_health_returns_ok(client: TestClient):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


@pytest.mark.parametrize("text", HEADLINES)
def test_predict_returns_valid_response(client: TestClient, text):
    response = client.post("/predict", json={"text": text})
    assert response.status_code == 200
    assert_valid_result(response.json(), text)


def test_predict_empty_text_returns_422(client: TestClient):
    response = client.post("/predict", json={"text": "   "})
    assert response.status_code == 422


def test_predict_batch(client: TestClient):
    response = client.post("/predict/batch", json={"texts": HEADLINES})
    assert response.status_code == 200

    results = response.json()
    assert isinstance(results, list)
    assert len(results) == len(HEADLINES)
    for result, text in zip(results, HEADLINES):
        assert_valid_result(result, text)


def test_predict_batch_empty_list_returns_422(client: TestClient):
    response = client.post("/predict/batch", json={"texts": []})
    assert response.status_code == 422


def test_predict_long_text_is_truncated_not_rejected(client: TestClient):
    long_text = "Shares rallied after strong quarterly earnings. " * 200
    response = client.post("/predict", json={"text": long_text})
    assert response.status_code == 200
    assert response.json()["sentiment"] in VALID_SENTIMENTS


def test_metrics_exposes_prometheus_counters(client: TestClient):
    client.post("/predict", json={"text": HEADLINES[0]})
    response = client.get("/metrics")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    body = response.text
    assert "prediction_requests_total" in body
    assert "prediction_latency_ms_bucket" in body
    assert "prediction_errors_total" in body
