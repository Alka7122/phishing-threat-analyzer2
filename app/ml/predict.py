from pathlib import Path
import math

import numpy as np
import pandas as pd

from app.ml.feature_extractor import MODEL_FEATURES, extract_model_features
from app.ml.model_cache import load_model_bundle
from app.ml.url_pipeline import URL_TEXT_FORMAT_VERSION
from app.url_validation import parse_http_url


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = PROJECT_ROOT / "models" / "url_classifier.pkl"


def _validate_bundle(bundle):
    if not isinstance(bundle, dict) or "threshold" not in bundle:
        raise ValueError("The saved URL model is missing required fields. Retrain it.")
    threshold = float(bundle["threshold"])
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("The saved URL model contains an invalid threshold.")
    if "pipeline" in bundle:
        if (bundle.get("model_type") not in {"url_lexical_v2", "url_ensemble_v2"}
                or bundle.get("text_format_version") != URL_TEXT_FORMAT_VERSION):
            raise ValueError("The saved URL model uses an incompatible text format. Retrain it.")
        model = bundle["pipeline"]
    else:
        # Explicit legacy bundles remain supported for migration and fixtures.
        # The default artifact path is new, so old biased models are not reused silently.
        if list(bundle.get("feature_names", [])) != list(MODEL_FEATURES):
            raise ValueError("The saved URL model is incompatible with the feature extractor. Retrain it.")
        model = bundle["model"]
    if not hasattr(model, "predict_proba") or set(model.classes_) != {0, 1}:
        raise ValueError("The saved URL model must support scores for classes 0 and 1.")


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "URL model was not found. Run 'python -m app.ml.train_final_model' first. "
            "See README.md for the v2 dataset preparation."
        )
    return load_model_bundle(MODEL_PATH, _validate_bundle)


def _predict_valid_urls(urls):
    if not urls:
        return []
    bundle = load_model()
    if "pipeline" in bundle:
        model = bundle["pipeline"]
        inputs = urls
        features = [{} for _ in urls]
    else:
        model = bundle["model"]
        features = [extract_model_features(url) for url in urls]
        inputs = pd.DataFrame(features, columns=bundle["feature_names"])
    try:
        scores = np.asarray(model.predict_proba(inputs))[:, list(model.classes_).index(1)]
    except (AttributeError, IndexError, KeyError, TypeError) as error:
        raise ValueError("The saved URL model could not produce scores. Retrain it.") from error
    if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError("The saved URL model returned an invalid score.")
    threshold = float(bundle["threshold"])
    return [{
        "classification": "Phishing" if score >= threshold else "Legitimate",
        "prediction": int(score >= threshold),
        "phishing_probability": float(score),
        "threshold": threshold,
        "features": row_features,
    } for score, row_features in zip(scores, features)]


def predict_url(url):
    url, _ = parse_http_url(url)
    return _predict_valid_urls([url])[0]


def predict_urls(urls):
    """Batch valid inputs while preserving individual validation failures."""
    results = [None] * len(urls)
    valid_urls, indices = [], []
    for index, url in enumerate(urls):
        try:
            normalized, _ = parse_http_url(url)
        except ValueError as error:
            results[index] = {"valid": False, "url": str(url), "error": str(error)}
        else:
            valid_urls.append(normalized)
            indices.append(index)
    predictions = _predict_valid_urls(valid_urls)
    for index, url, prediction in zip(indices, valid_urls, predictions):
        results[index] = {"valid": True, "url": url, **prediction}
    return results


def main():
    url = input(
        "Enter URL: "
    ).strip()

    if not url:
        print(
            "Error: URL is required."
        )
        return

    try:
        result = predict_url(
            url
        )

    except (
        FileNotFoundError,
        ValueError,
    ) as error:
        print(
            "Error:",
            error
        )
        return

    print("\nML Prediction")
    print("-------------")

    print(
        "Classification:",
        result["classification"]
    )

    print(
        "ML phishing score:",
        f"{result['phishing_probability'] * 100:.2f}%"
    )

    print(
        "Decision threshold:",
        f"{result['threshold'] * 100:.0f}%"
    )


if __name__ == "__main__":
    main()