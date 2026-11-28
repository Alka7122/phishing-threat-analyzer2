"""Train the validated structural + lexical URL ensemble."""

from pathlib import Path
import json

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from threadpoolctl import threadpool_limits

from app.ml.feature_extractor import MODEL_FEATURES, extract_model_features
from app.ml.training_data import url_training_data
from app.ml.training_metrics import binary_metrics, choose_threshold
from app.ml.url_pipeline import build_url_pipeline, EnsembleURLClassifier, URL_TEXT_FORMAT_VERSION


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = PROJECT_ROOT / "models" / "url_classifier.pkl"


def main():
    fit, calibration, validation = url_training_data(PROJECT_ROOT)
    print("URL rows:", len(fit), "fit,", len(calibration), "calibration,", len(validation), "validation")
    with threadpool_limits(limits=2):
        lexical = build_url_pipeline()
        lexical.fit(fit["url"].tolist(), fit["label"])
        structural = RandomForestClassifier(
            n_estimators=160, max_depth=24, min_samples_leaf=5, random_state=42, n_jobs=2,
        )
        features = pd.DataFrame(
            [extract_model_features(url) for url in fit["url"]], columns=MODEL_FEATURES,
        )
        structural.fit(features, fit["label"])
        ensemble = EnsembleURLClassifier(lexical, structural)
        ensemble.fit_calibration(calibration["url"].tolist(), calibration["label"])
        scores = ensemble.predict_proba(validation["url"].tolist())[:, list(ensemble.classes_).index(1)]
    threshold = choose_threshold(validation["label"], scores, max_false_positive_rate=.02)
    metrics = binary_metrics(validation["label"], scores, threshold)
    bundle = {
        "pipeline": ensemble, "threshold": threshold,
        "model_type": "url_ensemble_v2", "text_format_version": URL_TEXT_FORMAT_VERSION,
        "label_mapping": {0: "Legitimate", 1: "Phishing"},
        "training_sources": ["PhreshPhish", "PhiUSIIL"],
        "training_rows": len(fit), "calibration_rows": len(calibration),
        "validation_rows": len(validation), "validation_metrics": metrics,
        "decision_policy": "validation_f1_with_false_positive_rate_at_most_0.02",
    }
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, MODEL_PATH)
    (MODEL_PATH.parent / "url-validation.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8",
    )
    print("Saved:", MODEL_PATH)
    print(json.dumps(metrics, indent=2))
    print("External test data was not used to select this threshold.")


if __name__ == "__main__":
    main()
