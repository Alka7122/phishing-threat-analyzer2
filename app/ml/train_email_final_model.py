"""Train a calibrated email model on group-separated data and benign security advice."""

from pathlib import Path
import json

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from threadpoolctl import threadpool_limits

from app.ml.email_pipeline import build_email_pipeline_v2, TEXT_FORMAT_VERSION, POSITIVE_CLASS_MEANING
from app.ml.training_data import email_training_data
from app.ml.training_metrics import binary_metrics, choose_threshold


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = PROJECT_ROOT / "models" / "email_logistic_regression.pkl"


def main():
    fit, calibration, validation, base_counts = email_training_data(PROJECT_ROOT)
    print("Email rows:", len(fit), "fit,", len(calibration),
          "calibration,", len(validation), "validation")
    with threadpool_limits(limits=2):
        pipeline = build_email_pipeline_v2("word_char")
        weights = np.where(fit["source"].str.contains("OWASP security advice", regex=False), 8.0, 1.0)
        pipeline.fit(fit["text"], fit["label"], model__sample_weight=weights)
        calibrated = CalibratedClassifierCV(FrozenEstimator(pipeline), method="sigmoid")
        calibrated.fit(calibration["text"], calibration["label"])
        scores = calibrated.predict_proba(validation["text"])[:, list(calibrated.classes_).index(1)]
    threshold = choose_threshold(validation["label"], scores, max_false_positive_rate=.02)
    metrics = binary_metrics(validation["label"], scores, threshold)
    bundle = {
        "pipeline": calibrated, "threshold": threshold,
        "label_mapping": {0: "Legitimate", 1: "Suspicious"},
        "text_format_version": TEXT_FORMAT_VERSION, "positive_class_meaning": POSITIVE_CLASS_MEANING,
        "model_type": "email_word_char_v2",
        "training_sources": ["CEAS_08", "SpamAssassin", "Enron", "OWASP security advice"],
        "training_rows": len(fit), "calibration_rows": len(calibration),
        "validation_rows": len(validation), "base_split_rows": base_counts,
        "validation_metrics": metrics,
        "decision_policy": "validation_f1_with_false_positive_rate_at_most_0.02",
    }
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, MODEL_PATH)
    (MODEL_PATH.parent / "email-validation.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8",
    )
    print("Saved:", MODEL_PATH)
    print(json.dumps(metrics, indent=2))
    print("External test data was not used to select this threshold.")


if __name__ == "__main__":
    main()
