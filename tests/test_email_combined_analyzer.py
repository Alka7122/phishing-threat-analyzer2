import unittest
from unittest.mock import patch

from app.analyzers.email_combined_analyzer import (
    analyze_combined_email,
    combine_email_and_url_results,
)


class TestEmailCombinedAnalyzer(
    unittest.TestCase
):

    def create_email_result(
        self,
        classification="Safe",
        score=0,
        urls=None,
        reasons=None,
    ):
        return {
            "valid": True,
            "sender":
                "alice@example.com",

            "subject":
                "Test email",

            "classification":
                classification,

            "score":
                score,

            "urls":
                urls or [],

            "reasons":
                reasons or [],
        }

    def create_url_result(
        self,
        classification,
        url="https://example.com",
    ):
        ml_classification = (
            "Phishing"
            if classification == "Phishing"
            else "Legitimate"
        )

        return {
            "valid": True,
            "url": url,

            "classification":
                classification,

            "rule_classification":
                classification,

            "rule_score":
                0,

            "ml_classification":
                ml_classification,

            "ml_phishing_score":
                0.10,

            "ml_threshold":
                0.35,

            "explanations":
                [],
        }

    def test_safe_email_and_safe_url(
        self
    ):
        email_result = (
            self.create_email_result(
                classification="Safe",
                urls=[
                    "https://example.com"
                ],
            )
        )

        url_results = [
            self.create_url_result(
                classification="Safe"
            )
        ]

        result = (
            combine_email_and_url_results(
                email_result,
                url_results,
            )
        )

        self.assertEqual(
            result["classification"],
            "Safe"
        )

    def test_phishing_url_escalates_safe_email(
        self
    ):
        email_result = (
            self.create_email_result(
                classification="Safe",
                urls=[
                    "https://example.com"
                ],
            )
        )

        url_results = [
            self.create_url_result(
                classification="Phishing"
            )
        ]

        result = (
            combine_email_and_url_results(
                email_result,
                url_results,
            )
        )

        self.assertEqual(
            result["classification"],
            "Phishing"
        )

        self.assertEqual(
            result["phishing_urls"],
            [
                "https://example.com"
            ]
        )

    def test_suspicious_url_escalates_safe_email(
        self
    ):
        email_result = (
            self.create_email_result(
                classification="Safe",
                urls=[
                    "https://example.com"
                ],
            )
        )

        url_results = [
            self.create_url_result(
                classification="Suspicious"
            )
        ]

        result = (
            combine_email_and_url_results(
                email_result,
                url_results,
            )
        )

        self.assertEqual(
            result["classification"],
            "Suspicious"
        )

        self.assertEqual(
            result["suspicious_urls"],
            [
                "https://example.com"
            ]
        )

    def test_phishing_email_stays_phishing(
        self
    ):
        email_result = (
            self.create_email_result(
                classification="Phishing",
                score=60,
            )
        )

        result = (
            combine_email_and_url_results(
                email_result,
                [],
            )
        )

        self.assertEqual(
            result["classification"],
            "Phishing"
        )

    def test_suspicious_email_with_safe_url(
        self
    ):
        email_result = (
            self.create_email_result(
                classification="Suspicious",
                score=25,
                urls=[
                    "https://example.com"
                ],
            )
        )

        url_results = [
            self.create_url_result(
                classification="Safe"
            )
        ]

        result = (
            combine_email_and_url_results(
                email_result,
                url_results,
            )
        )

        self.assertEqual(
            result["classification"],
            "Suspicious"
        )

    def test_safe_email_without_urls(
        self
    ):
        email_result = (
            self.create_email_result(
                classification="Safe",
                urls=[],
            )
        )

        result = (
            combine_email_and_url_results(
                email_result,
                [],
            )
        )

        self.assertEqual(
            result["classification"],
            "Safe"
        )

        self.assertEqual(
            result["url_results"],
            []
        )

    @patch(
        "app.analyzers."
        "email_combined_analyzer."
        "analyze_combined_url"
    )
    def test_extracted_url_is_analyzed(
        self,
        mock_analyze_url,
    ):
        mock_analyze_url.return_value = (
            self.create_url_result(
                classification="Safe",
                url=(
                    "https://example.com/help"
                ),
            )
        )

        result = analyze_combined_email(
            sender="alice@example.com",
            subject="Documentation",
            body=(
                "Read more at "
                "https://example.com/help"
            ),
        )

        mock_analyze_url.assert_called_once_with(
            "https://example.com/help"
        )

        self.assertTrue(
            result["valid"]
        )

        self.assertEqual(
            len(
                result["url_results"]
            ),
            1,
        )

        self.assertEqual(
            result["classification"],
            "Safe"
        )

    @patch(
        "app.analyzers."
        "email_combined_analyzer."
        "analyze_combined_url"
    )
    def test_phishing_extracted_url_changes_final_result(
        self,
        mock_analyze_url,
    ):
        mock_analyze_url.return_value = (
            self.create_url_result(
                classification="Phishing",
                url=(
                    "http://192.0.2.1/"
                    "login/verify-account"
                ),
            )
        )

        result = analyze_combined_email(
            sender="alice@example.com",
            subject="Website",
            body=(
                "Visit "
                "http://192.0.2.1/"
                "login/verify-account"
            ),
        )

        self.assertEqual(
            result["classification"],
            "Phishing"
        )

        self.assertEqual(
            result["phishing_urls"],
            [
                "http://192.0.2.1/"
                "login/verify-account"
            ]
        )

    def test_invalid_empty_email(
        self
    ):
        result = analyze_combined_email(
            sender="",
            subject="",
            body="",
        )

        self.assertFalse(
            result["valid"]
        )

        self.assertEqual(
            result["error"],
            "Email input is empty"
        )


if __name__ == "__main__":
    unittest.main()