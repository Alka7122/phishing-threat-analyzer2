from pathlib import Path
import math

import numpy as np

from app.ml.email_pipeline import (
    create_email_text_v2,
    TEXT_FORMAT_VERSION,
    POSITIVE_CLASS_MEANING,
)
from app.ml.model_cache import load_model_bundle


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = PROJECT_ROOT / "models" / "email_logistic_regression.pkl"
EXPECTED_TEXT_FORMAT_VERSION = TEXT_FORMAT_VERSION


def _validate_bundle(bundle):
    required = {
        "pipeline",
        "label_mapping",
        "threshold",
        "text_format_version",
        "training_sources",
        "training_rows",
    }
    if not isinstance(bundle, dict) or not required.issubset(bundle):
        raise ValueError("The saved email model is missing required fields. Retrain it.")
    if bundle["text_format_version"] != EXPECTED_TEXT_FORMAT_VERSION:
        raise ValueError("The saved email model uses an incompatible text format. Retrain it.")
    threshold = float(bundle["threshold"])
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("The saved email model contains an invalid threshold.")
    pipeline = bundle["pipeline"]
    if not hasattr(pipeline, "predict_proba") or set(pipeline.classes_) != {0, 1}:
        raise ValueError("The saved email pipeline must support scores for classes 0 and 1.")


def load_email_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Email ML model was not found. Run 'python -m app.ml.train_email_final_model' "
            "first. See README.md for dataset preparation."
        )
    return load_model_bundle(MODEL_PATH, _validate_bundle)


def predict_emails(emails):
    """Score subject/body pairs in one call using the same normalization as training."""
    if not emails:
        return []
    texts = [create_email_text_v2(subject, body) for subject, body in emails]
    if any(not text for text in texts):
        raise ValueError("Email subject and body cannot both be empty.")
    bundle = load_email_model()
    pipeline = bundle["pipeline"]
    try:
        scores = np.asarray(pipeline.predict_proba(texts))[:, list(pipeline.classes_).index(1)]
    except (AttributeError, IndexError, KeyError, TypeError) as error:
        raise ValueError("The saved email model could not produce scores. Retrain it.") from error
    if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError("The saved email model returned an invalid score.")
    threshold = float(bundle["threshold"])
    return [
        {
            "classification": "Suspicious" if score >= threshold else "Legitimate",
            "prediction": int(score >= threshold),
            "ml_score": float(score),
            "threshold": threshold,
            "text_format_version": bundle["text_format_version"],
            "positive_class_meaning": POSITIVE_CLASS_MEANING,
            "training_sources": bundle["training_sources"],
            "training_rows": bundle["training_rows"],
        }
        for score in scores
    ]


def predict_email(subject, body):
    return predict_emails([(subject, body)])[0]


def main():
    print("Email ML Prediction")
    print("===================")

    subject = input("Subject: ").strip()
    print("Body:")
    body = input("> ").strip()

    try:
        result = predict_email(subject, body)
    except (FileNotFoundError, ValueError) as error:
        print("\nError:", error)
        return

    print("\nML Result")
    print("---------")
    print("Classification:", result["classification"])
    print("ML positive-class score:", f"{result['ml_score'] * 100:.2f}%")
    print("Decision threshold:", f"{result['threshold'] * 100:.0f}%")
    print("Training rows:", result["training_rows"])
    print("Training sources:", ", ".join(result["training_sources"]))


if __name__ == "__main__":
    main()
