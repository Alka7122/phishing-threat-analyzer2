"""Behavior checks for v2 preprocessing, model formats, and grouped validation."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from app.analyzers.batch_analyzer import analyze_emails
from app.analyzers.email_analyzer import analyze_email
from app.analyzers.email_hybrid_analyzer import analyze_hybrid_email
from app.ml import predict, predict_email
from app.ml.email_pipeline import create_email_text_v2, TEXT_FORMAT_VERSION
from app.ml.feature_extractor import MODEL_FEATURES, extract_model_features
from app.ml.model_cache import clear_model_cache
from app.ml.training_data import grouped_splits
from app.ml.training_metrics import binary_metrics, choose_threshold
from app.ml.url_pipeline import (
    build_url_pipeline, normalize_url_text, EnsembleURLClassifier, URL_TEXT_FORMAT_VERSION,
)


class TestAccuracyBehavior(unittest.TestCase):
    def test_password_notification_is_not_a_credential_request(self):
        result = analyze_email(
            "notifications@example.com", "Password changed",
            "Your password was changed. If this was you, no action is needed.",
        )
        self.assertEqual(result["classification"], "Safe")
        self.assertNotIn("Credential request language detected", result["reasons"])

    def test_actual_password_request_is_still_scored(self):
        result = analyze_email(
            "sender@example.com", "Message",
            "Please reply with your password and security code.",
        )
        self.assertIn("Credential request language detected", result["reasons"])

    def test_display_name_sender_is_parsed(self):
        result = analyze_email("Alice Smith <alice@example.com>", "Meeting", "See you tomorrow.")
        self.assertNotIn("Sender address has an unusual format", result["reasons"])

    def test_missing_sender_is_explained_without_adding_threat_points(self):
        result = analyze_email("", "Meeting", "See you tomorrow.")
        self.assertEqual(result["score"], 0)
        self.assertFalse(result["sender_checked"])
        self.assertTrue(any("skipped" in reason for reason in result["reasons"]))

    def test_html_and_plain_text_normalize_consistently(self):
        self.assertEqual(create_email_text_v2("Meeting", "<p>Hello <b>Alice</b>.</p>"),
                         create_email_text_v2("Meeting", "Hello Alice ."))

    def test_url_text_keeps_real_destination_and_userinfo_indicator(self):
        self.assertEqual(normalize_url_text("https://WWW.Example.com/a%20b?q=ABC"),
                         "example.com/a b?q=abc")
        self.assertTrue(normalize_url_text("https://trusted.example@other.example/path")
                        .startswith("userinfo@other.example/"))

    def test_threshold_respects_false_positive_ceiling(self):
        labels = [0, 0, 0, 0, 1, 1, 1, 1]
        scores = [.05, .1, .2, .8, .6, .7, .85, .9]
        threshold = choose_threshold(labels, scores, max_false_positive_rate=0)
        metrics = binary_metrics(labels, scores, threshold)
        self.assertEqual(metrics["fp"], 0)
        self.assertEqual(metrics["tp"], 2)

    def test_invalid_threshold_selection_data_is_rejected(self):
        for labels, scores in [([0, 0], [.1, .2]), ([0, 1], [np.nan, .8])]:
            with self.subTest(labels=labels), self.assertRaises(ValueError):
                choose_threshold(labels, scores)

    def test_dataset_groups_never_cross_splits(self):
        rows = [{"group": f"g{i}", "label": label, "value": f"{i}-{label}"}
                for i in range(100) for label in (0, 1)]
        parts = grouped_splits(pd.DataFrame(rows))
        for left, right in ((0, 1), (0, 2), (1, 2)):
            self.assertFalse(set(parts[left]["group"]) & set(parts[right]["group"]))

    def test_old_email_text_format_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            artifact = Path(directory) / "old.pkl"
            joblib.dump({"pipeline": None, "threshold": .5, "label_mapping": {},
                         "training_sources": [], "training_rows": 0,
                         "text_format_version": "subject_body_v1"}, artifact)
            with patch.object(predict_email, "MODEL_PATH", artifact), self.assertRaises(ValueError):
                predict_email.load_email_model()
        clear_model_cache()


class TestURLModelV2(unittest.TestCase):
    def test_real_ensemble_serialization_and_batch_prediction(self):
        urls = [
            "https://example.com/docs", "https://example.org/help", "https://example.net/about",
            "http://192.0.2.1/login/verify", "http://192.0.2.2/account/password",
            "http://192.0.2.3/login/update",
        ]
        labels = [0, 0, 0, 1, 1, 1]
        lexical = build_url_pipeline()
        lexical.fit(urls, labels)
        structural = RandomForestClassifier(n_estimators=5, random_state=42, n_jobs=1)
        frame = pd.DataFrame([extract_model_features(url) for url in urls], columns=MODEL_FEATURES)
        structural.fit(frame, labels)
        calibration_urls = [url + "?id=2" for url in urls]
        ensemble = EnsembleURLClassifier(lexical, structural).fit_calibration(calibration_urls, labels)
        bundle = {"pipeline": ensemble, "threshold": .5, "model_type": "url_ensemble_v2",
                  "text_format_version": URL_TEXT_FORMAT_VERSION}
        with tempfile.TemporaryDirectory() as directory:
            artifact = Path(directory) / "v2.pkl"
            joblib.dump(bundle, artifact)
            with patch.object(predict, "MODEL_PATH", artifact):
                batch = predict.predict_urls([urls[0], "not a url", urls[-1]])
                self.assertTrue(batch[0]["valid"])
                self.assertFalse(batch[1]["valid"])
                self.assertAlmostEqual(batch[0]["phishing_probability"],
                                       predict.predict_url(urls[0])["phishing_probability"])
                self.assertEqual(len(batch), 3)
        clear_model_cache()

    def test_batch_analyzer_preserves_invalid_email(self):
        results = analyze_emails([{"sender": "", "subject": "", "body": ""}])
        self.assertFalse(results[0]["valid"])


if __name__ == "__main__":
    unittest.main()
