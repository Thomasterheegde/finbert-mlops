"""
Model quality check (drift) using deepchecks

Run:
    python scripts/run_deepchecks.py
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

# On Windows, torch's DLLs fail to load (WinError 1114) if pandas/sklearn are
# imported first, so import torch before them.
import torch  # noqa: F401

# isort: split
import pandas as pd
import yaml
from deepchecks.nlp import TextData
from deepchecks.nlp.checks import PredictionDrift, PropertyDrift
from dotenv import load_dotenv

from app.utils import load_classifier

load_dotenv()

# Lightweight properties only: the default set also includes Toxicity, Fluency
# and Formality, which each download an extra transformer model.
PROPERTIES = [
    "Sentiment",
    "Subjectivity",
    "Text Length",
    "Average Word Length",
    "% Special Characters",
    "% Punctuation",
]


# FinBERT's output labels (sorted, as deepchecks expects).
MODEL_CLASSES = ["negative", "neutral", "positive"]


def load_params() -> dict:
    with open("params.yaml") as f:
        return yaml.safe_load(f)["deepchecks"]


def run_predictions(classifier, texts: list[str]) -> list[str]:
    results = classifier(texts, batch_size=32, truncation=True, max_length=512)
    return [r["label"] for r in results]


def fail(message: str) -> None:
    print(f"[FAIL] {message}")
    sys.exit(1)


def main():
    params = load_params()
    property_drift_threshold = params["property_drift_threshold"]
    prediction_drift_threshold = params["prediction_drift_threshold"]

    print("Loading production model...")

    classifier = load_classifier()

    stream_df = pd.read_csv("data/stream.csv")
    test_df = pd.read_csv("data/test.csv")

    stream_texts = stream_df["text"].tolist()
    test_texts = test_df["text"].tolist()

    # Reference = labelled test set, current = cleaned Bluesky stream.
    test_dataset = TextData(
        test_texts, task_type="text_classification", name="test"
    )
    stream_dataset = TextData(
        stream_texts, task_type="text_classification", name="stream"
    )
    print("Calculating text properties...")
    for dataset in (test_dataset, stream_dataset):
        dataset.calculate_builtin_properties(include_properties=PROPERTIES)

    # 1. Property drift on the "Sentiment" property
    property_result = PropertyDrift().run(
        train_dataset=test_dataset, test_dataset=stream_dataset
    )
    for name, info in property_result.value.items():
        print(f"  {name:<22} drift score: {info['Drift score']:.4f}")
    sentiment_drift = property_result.value["Sentiment"]["Drift score"]
    print(
        f"Sentiment property drift: {sentiment_drift:.4f} "
        f"(threshold: {property_drift_threshold})"
    )
    if sentiment_drift > property_drift_threshold:
        fail(
            f"Sentiment property drift {sentiment_drift:.4f} exceeds "
            f"threshold {property_drift_threshold}."
        )

    # 2. Prediction drift between model outputs on both datasets
    print("Running predictions...")
    test_preds = run_predictions(classifier, test_texts)
    stream_preds = run_predictions(classifier, stream_texts)

    prediction_check = PredictionDrift().add_condition_drift_score_less_than(
        max_allowed_drift_score=prediction_drift_threshold
    )
    prediction_result = prediction_check.run(
        train_dataset=test_dataset,
        test_dataset=stream_dataset,
        train_predictions=test_preds,
        test_predictions=stream_preds,
        model_classes=MODEL_CLASSES,
    )
    prediction_drift = prediction_result.value["Drift score"]
    print(
        f"Prediction drift: {prediction_drift:.4f} "
        f"(threshold: {prediction_drift_threshold})"
    )
    if not prediction_result.passed_conditions():
        fail(
            f"Prediction drift {prediction_drift:.4f} exceeds "
            f"threshold {prediction_drift_threshold}."
        )

    print("All drift checks passed.")


if __name__ == "__main__":
    main()
