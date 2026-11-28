import unittest
from unittest.mock import patch

from app.analyzers.email_hybrid_analyzer import (
    analyze_hybrid_email,
    combine_email_ml_result,
)


class TestEmailHybridAnalyzer(
    unittest.TestCase
):

    def create_combined_result(
        self,
        classification="Safe",
    ):
        return {
            "valid": True,
            "sender":
                "alice@example.com",

            "subject":
                "Test email",

            "classification":
                classification,

            "email_classification":
                classification,

            "email_score":
                0,

            "urls":
                [],

            "url_results":
                [],

            "phishing_urls":
                [],

            "suspicious_urls":
                [],

            "explanations":
                [],
        }

    def create_ml_result(
        self,
        classification="Legitimate",
        score=0.05,
    ):
        return {
            "classification":
                classification,

            "prediction":
                (
                    1
                    if classification
                    == "Phishing"
                    else 0
                ),

            "ml_score":
                score,

            "threshold":
                0.11,

            "text_format_version":
                "subject_body_v1",

            "training_sources": [
                "CEAS_08",
                "SpamAssassin",
            ],

            "training_rows":
                44671,
        }

    def test_safe_base_and_legitimate_ml_is_safe(
        self
    ):
        result = combine_email_ml_result(
            self.create_combined_result(
                "Safe"
            ),
            self.create_ml_result(
                "Legitimate",
                0.05,
            ),
        )

        self.assertEqual(
            result[
                "classification"
            ],
            "Safe",
        )

    def test_ml_alone_escalates_to_suspicious(
        self
    ):
        result = combine_email_ml_result(
            self.create_combined_result(
                "Safe"
            ),
            self.create_ml_result(
                "Phishing",
                0.36,
            ),
        )

        self.assertEqual(
            result[
                "classification"
            ],
            "Suspicious",
        )

    def test_suspicious_base_and_broad_ml_remains_suspicious(
        self
    ):
        result = combine_email_ml_result(
            self.create_combined_result(
                "Suspicious"
            ),
            self.create_ml_result(
                "Phishing",
                0.60,
            ),
        )

        self.assertEqual(
            result[
                "classification"
            ],
            "Suspicious",
        )

    def test_phishing_base_remains_phishing(
        self
    ):
        result = combine_email_ml_result(
            self.create_combined_result(
                "Phishing"
            ),
            self.create_ml_result(
                "Legitimate",
                0.05,
            ),
        )

        self.assertEqual(
            result[
                "classification"
            ],
            "Phishing",
        )

    def test_suspicious_base_remains_suspicious(
        self
    ):
        result = combine_email_ml_result(
            self.create_combined_result(
                "Suspicious"
            ),
            self.create_ml_result(
                "Legitimate",
                0.05,
            ),
        )

        self.assertEqual(
            result[
                "classification"
            ],
            "Suspicious",
        )

    @patch(
        "app.analyzers."
        "email_hybrid_analyzer."
        "predict_email"
    )
    @patch(
        "app.analyzers."
        "email_hybrid_analyzer."
        "analyze_combined_email"
    )
    def test_complete_hybrid_analysis(
        self,
        mock_combined,
        mock_ml,
    ):
        mock_combined.return_value = (
            self.create_combined_result(
                "Safe"
            )
        )

        mock_ml.return_value = (
            self.create_ml_result(
                "Phishing",
                0.35,
            )
        )

        result = analyze_hybrid_email(
            sender="alice@example.com",
            subject="Meeting tomorrow",
            body="See you tomorrow.",
        )

        mock_combined.assert_called_once_with(
            "alice@example.com",
            "Meeting tomorrow",
            "See you tomorrow.",
        )

        mock_ml.assert_called_once_with(
            "Meeting tomorrow",
            "See you tomorrow.",
        )

        self.assertEqual(
            result[
                "classification"
            ],
            "Suspicious",
        )

        self.assertEqual(
            result[
                "email_ml_classification"
            ],
            "Suspicious",
        )

    @patch(
        "app.analyzers."
        "email_hybrid_analyzer."
        "predict_email"
    )
    @patch(
        "app.analyzers."
        "email_hybrid_analyzer."
        "analyze_combined_email"
    )
    def test_invalid_email_does_not_call_ml(
        self,
        mock_combined,
        mock_ml,
    ):
        mock_combined.return_value = {
            "valid": False,
            "error":
                "Email input is empty",
        }

        result = analyze_hybrid_email(
            sender="",
            subject="",
            body="",
        )

        self.assertFalse(
            result["valid"]
        )

        mock_ml.assert_not_called()


if __name__ == "__main__":
    unittest.main()