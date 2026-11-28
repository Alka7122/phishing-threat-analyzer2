"""Smoke tests with real trained, serialized artifacts; no production datasets needed."""

from pathlib import Path
import os
import tempfile
import unittest
from unittest.mock import patch

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from app.analyzers.batch_analyzer import analyze_emails
from app.analyzers.email_hybrid_analyzer import analyze_hybrid_email
from app.ml import predict, predict_email
from app.ml.email_pipeline import (
    build_email_pipeline, build_training_data, create_email_text, TEXT_FORMAT_VERSION,
)
from app.ml.evaluate_hybrid import evaluate_rows
from app.ml.feature_extractor import extract_model_features, MODEL_FEATURES
from app.ml.model_cache import clear_model_cache
from app.web import app


CLEAN_BODY = "meeting project tomorrow agenda"
POSITIVE_BODY = "unexpected prize offer claim reward"
BAD_URL = "http://192.0.2.1/login/verify-account?password=x"


class TestSavedModelIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.root = Path(cls.directory.name)
        cls.url_path = cls.root / "url.pkl"
        cls.email_path = cls.root / "email.pkl"
        urls = [
            "https://example.com", "https://example.org", "https://example.net",
            BAD_URL, "http://192.0.2.2/login/verify-account?password=x",
            "http://192.0.2.3/login/verify-account?password=x",
        ]
        x = pd.DataFrame([extract_model_features(url) for url in urls], columns=MODEL_FEATURES)
        forest = RandomForestClassifier(n_estimators=10, random_state=42, n_jobs=1)
        forest.fit(x, [0, 0, 0, 1, 1, 1])
        cls.url_bundle = {
            "model": forest, "feature_names": list(MODEL_FEATURES),
            "threshold": 0.35, "label_mapping": {0: "Legitimate", 1: "Phishing"},
        }
        pipeline = Pipeline([
            ("tfidf", TfidfVectorizer()),
            ("model", LogisticRegression(random_state=42)),
        ])
        pipeline.fit([create_email_text("", CLEAN_BODY)] * 4 + [POSITIVE_BODY] * 4, [0] * 4 + [1] * 4)
        cls.email_bundle = {
            "pipeline": pipeline, "label_mapping": {0: "Legitimate", 1: "Suspicious"},
            "threshold": 0.5, "text_format_version": TEXT_FORMAT_VERSION,
            "training_sources": ["synthetic_smoke_fixture"], "training_rows": 8,
        }
        joblib.dump(cls.url_bundle, cls.url_path)
        joblib.dump(cls.email_bundle, cls.email_path)

    @classmethod
    def tearDownClass(cls):
        clear_model_cache()
        cls.directory.cleanup()

    def setUp(self):
        clear_model_cache()
        self.url_patch = patch.object(predict, "MODEL_PATH", self.url_path)
        self.email_patch = patch.object(predict_email, "MODEL_PATH", self.email_path)
        self.url_patch.start()
        self.email_patch.start()
        self.addCleanup(self.url_patch.stop)
        self.addCleanup(self.email_patch.stop)
        self.addCleanup(clear_model_cache)

    def test_serialized_url_and_email_models_produce_complete_results(self):
        result = analyze_hybrid_email("alice@example.com", "", CLEAN_BODY)
        self.assertEqual(result["classification"], "Safe")
        self.assertTrue(result["analysis_complete"])
        self.assertIsInstance(result["email_ml_score"], float)

    def test_batch_and_single_results_agree_with_real_saved_models(self):
        records = [
            {"sender": "", "subject": "", "body": CLEAN_BODY},
            {"sender": "Alice <alice@example.com>", "subject": "", "body": POSITIVE_BODY},
            {"sender": "alice@example.com", "subject": "", "body": BAD_URL + " https://[broken"},
            {"sender": "", "subject": "", "body": ""},
        ]
        batched = analyze_emails(records)
        single = [analyze_hybrid_email(row["sender"], row["subject"], row["body"])
                  for row in records]
        self.assertEqual(batched, single)

    def test_hybrid_preserves_optional_sender_explanation(self):
        result = analyze_hybrid_email("", "", CLEAN_BODY)
        self.assertFalse(result["sender_checked"])
        self.assertTrue(result["analysis_complete"])
        self.assertEqual(result["classification"], "Safe")
        self.assertTrue(any("skipped" in reason for reason in result["explanations"]))

    def test_broad_email_positive_does_not_confirm_phishing(self):
        result = analyze_hybrid_email("alice@example.com", "", POSITIVE_BODY)
        self.assertEqual(result["email_classification"], "Safe")
        self.assertGreaterEqual(result["email_ml_score"], result["email_ml_threshold"])
        self.assertEqual(result["email_ml_classification"], "Suspicious")
        self.assertEqual(result["classification"], "Suspicious")

    def test_encoded_html_link_reaches_real_url_model(self):
        result = analyze_hybrid_email(
            "alice@example.com", "", f'<a href="{BAD_URL.replace(":", "&#58;")}">Open document</a>',
        )
        self.assertEqual(result["urls"], [BAD_URL])
        self.assertEqual(result["classification"], "Phishing")
        self.assertTrue(result["analysis_complete"])

    def test_bad_link_preserves_real_model_finding(self):
        result = analyze_hybrid_email(
            "alice@example.com", "", f"{BAD_URL} https://[broken",
        )
        self.assertEqual(result["classification"], "Phishing")
        self.assertFalse(result["analysis_complete"])
        self.assertEqual(len(result["url_results"]), 2)

    def test_models_are_deserialized_once_across_requests(self):
        with patch("app.ml.model_cache.joblib.load", wraps=joblib.load) as loader:
            for _ in range(3):
                result = analyze_hybrid_email(
                    "alice@example.com", "", " ".join(["https://example.com"] * 100),
                )
                self.assertTrue(result["analysis_complete"])
            self.assertEqual(loader.call_count, 2)  # One URL and one email artifact.

    def test_replaced_artifact_refreshes_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            artifact = Path(directory) / "replace.pkl"
            joblib.dump(self.url_bundle, artifact)
            with patch.object(predict, "MODEL_PATH", artifact):
                first = predict.load_model()
                stamp = artifact.stat().st_mtime_ns
                updated = {**self.url_bundle, "threshold": 0.75}
                joblib.dump(updated, artifact)
                os.utime(artifact, ns=(stamp + 1_000_000_000, stamp + 1_000_000_000))
                second = predict.load_model()
            self.assertEqual(first["threshold"], 0.35)
            self.assertEqual(second["threshold"], 0.75)

    def test_invalid_bundle_does_not_become_a_safe_prediction(self):
        for change in [
            {"feature_names": list(reversed(MODEL_FEATURES))},
            {"threshold": float("nan")},
            {"threshold": -1},
        ]:
            with self.subTest(change=change), tempfile.TemporaryDirectory() as directory:
                artifact = Path(directory) / "invalid.pkl"
                joblib.dump({**self.url_bundle, **change}, artifact)
                with patch.object(predict, "MODEL_PATH", artifact):
                    with self.assertRaises(ValueError):
                        predict.predict_url("https://example.com")

    def test_legacy_positive_label_is_reported_as_suspicious(self):
        with tempfile.TemporaryDirectory() as directory:
            artifact = Path(directory) / "legacy.pkl"
            joblib.dump({**self.email_bundle, "label_mapping": {0: "Legitimate", 1: "Phishing"}}, artifact)
            with patch.object(predict_email, "MODEL_PATH", artifact):
                self.assertEqual(predict_email.predict_email("", POSITIVE_BODY)["classification"], "Suspicious")

    def test_corrupt_artifact_marks_analysis_incomplete(self):
        with tempfile.TemporaryDirectory() as directory:
            artifact = Path(directory) / "corrupt.pkl"
            artifact.write_bytes(b"not a pickle")
            with patch.object(predict_email, "MODEL_PATH", artifact):
                result = analyze_hybrid_email("alice@example.com", "", CLEAN_BODY)
            self.assertFalse(result["analysis_complete"])
            self.assertEqual(result["classification"], "Suspicious")

    def test_flask_route_runs_real_saved_models(self):
        app.config["TESTING"] = True
        response = app.test_client().post("/", data={
            "analysis_type": "email", "sender": "alice@example.com",
            "body": f'<a href="{BAD_URL.replace(":", "&#58;")}">Open</a>',
        })
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Phishing", response.data)
        self.assertIn(b"http://192.0.2.1/login/verify-account?password=x", response.data)
        self.assertNotIn(b"Analysis incomplete", response.data)

    def test_complete_hybrid_evaluation_uses_saved_models(self):
        rows = [
            {"sender": "alice@example.com", "subject": "", "body": CLEAN_BODY, "label": "0"},
            {"sender": "alice@example.com", "subject": "", "body": BAD_URL, "label": "1"},
            {"sender": "alice@example.com", "subject": "", "body": "https://[broken", "label": "1"},
        ]
        report = evaluate_rows(rows)
        self.assertEqual(report["rows"], 3)
        self.assertEqual(report["evaluated_complete"], 2)
        self.assertEqual(report["abstained"], 1)
        self.assertEqual(report["complete_confusion_matrix"], {"tn": 1, "fp": 0, "fn": 0, "tp": 1})


class TestSharedEmailPreparation(unittest.TestCase):
    def test_training_filters_duplicates_and_development_overlap(self):
        columns = ["subject", "body", "label"]
        ceas = pd.DataFrame([["A", "one", 0], [" A ", " one ", 0]], columns=columns)
        spam = pd.DataFrame([["A", "one", 0], ["B", "two", 1], ["C", "three", 1]], columns=columns)
        dev = pd.DataFrame([["B", "two", 1]], columns=columns)
        training = build_training_data(ceas, spam, dev)
        self.assertEqual(training[["subject", "body"]].values.tolist(), [["A", "one"], ["C", "three"]])

    def test_conflicting_labels_fail_instead_of_choosing_the_first(self):
        columns = ["subject", "body", "label"]
        conflict = pd.DataFrame([["A", "one", 0], ["A", "one", 1]], columns=columns)
        empty = pd.DataFrame(columns=columns)
        with self.assertRaisesRegex(ValueError, "conflicting labels"):
            build_training_data(conflict, empty, empty)

    def test_shared_pipeline_is_trainable_and_serializable(self):
        pipeline = build_email_pipeline()
        pipeline.fit([CLEAN_BODY] * 3 + [POSITIVE_BODY] * 3, [0] * 3 + [1] * 3)
        with tempfile.TemporaryDirectory() as directory:
            artifact = Path(directory) / "pipeline.pkl"
            joblib.dump(pipeline, artifact)
            restored = joblib.load(artifact)
        self.assertEqual(restored.predict([CLEAN_BODY]).tolist(), [0])


if __name__ == "__main__":
    unittest.main()
