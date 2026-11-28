"""Lexical URL model configuration; normalization never fetches a destination."""

from urllib.parse import urlsplit, unquote

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


URL_TEXT_FORMAT_VERSION = "url_lexical_v2"


def normalize_url_text(url):
    url = str(url or "").strip()
    if "://" not in url:
        url = "https://" + url.lstrip("/")
    try:
        parsed = urlsplit(url)
        hostname = (parsed.hostname or "").lower()
        if hostname.startswith("www."):
            hostname = hostname[4:]
        text = hostname + unquote(parsed.path)
        if parsed.query:
            text += "?" + unquote(parsed.query)
        if parsed.fragment:
            text += "#" + unquote(parsed.fragment)
        if "@" in parsed.netloc:
            text = "userinfo@" + text
        return text.lower()
    except ValueError:
        return url.lower()


def build_url_pipeline():
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            preprocessor=normalize_url_text, analyzer="char",
            ngram_range=(3, 5), min_df=2, max_features=100000,
            sublinear_tf=True, dtype=np.float32,
        )),
        ("model", LogisticRegression(C=2.0, max_iter=500, random_state=42)),
    ])


class EnsembleURLClassifier:
    """Calibrate two independently trained URL representations on held-out data."""

    def __init__(self, lexical_model, structural_model):
        self.lexical_model = lexical_model
        self.structural_model = structural_model

    def _inputs(self, urls):
        import pandas as pd
        from scipy.special import logit
        from app.ml.feature_extractor import MODEL_FEATURES, extract_model_features

        structural = pd.DataFrame(
            [extract_model_features(url) for url in urls], columns=MODEL_FEATURES,
        )
        lexical_scores = self.lexical_model.predict_proba(urls)[
            :, list(self.lexical_model.classes_).index(1)
        ]
        structural_scores = self.structural_model.predict_proba(structural)[
            :, list(self.structural_model.classes_).index(1)
        ]
        return logit(np.clip(np.column_stack([lexical_scores, structural_scores]), 1e-5, 1 - 1e-5))

    def fit_calibration(self, urls, labels):
        self.calibration_model = LogisticRegression(C=1.0, max_iter=500, random_state=42)
        self.calibration_model.fit(self._inputs(urls), labels)
        self.classes_ = self.calibration_model.classes_
        return self

    def predict_proba(self, urls):
        return self.calibration_model.predict_proba(self._inputs(urls))
