import unittest
from unittest.mock import patch

from app.web import app


class TestWebApplication(
    unittest.TestCase
):

    def setUp(self):
        app.config[
            "TESTING"
        ] = True

        self.client = (
            app.test_client()
        )

    def test_home_page_loads(
        self
    ):
        response = self.client.get(
            "/"
        )

        self.assertEqual(
            response.status_code,
            200,
        )

        self.assertIn(
            b"Phishing Threat Analyzer",
            response.data,
        )

        self.assertIn(
            b"URL Analysis",
            response.data,
        )

        self.assertIn(
            b"Email Analysis",
            response.data,
        )

    @patch(
        "app.web."
        "analyze_combined_url"
    )
    def test_url_analysis_result(
        self,
        mock_analyze_url,
    ):
        mock_analyze_url.return_value = {
            "valid": True,
            "url":
                "https://example.com",

            "classification":
                "Safe",

            "rule_classification":
                "Safe",

            "rule_score":
                0,

            "ml_classification":
                "Legitimate",

            "ml_phishing_score":
                0.1775,

            "ml_threshold":
                0.35,

            "explanations": [
                "Test explanation",
            ],
        }

        response = self.client.post(
            "/",
            data={
                "analysis_type":
                    "url",

                "url":
                    "https://example.com",
            },
        )

        self.assertEqual(
            response.status_code,
            200,
        )

        mock_analyze_url.assert_called_once_with(
            "https://example.com"
        )

        self.assertIn(
            b"URL Analysis Result",
            response.data,
        )

        self.assertIn(
            b"17.75%",
            response.data,
        )

        self.assertIn(
            b"Test explanation",
            response.data,
        )

    def test_empty_url_shows_error(
        self
    ):
        response = self.client.post(
            "/",
            data={
                "analysis_type":
                    "url",

                "url":
                    "",
            },
        )

        self.assertEqual(
            response.status_code,
            200,
        )

        self.assertIn(
            b"Please enter a URL.",
            response.data,
        )

    @patch(
        "app.web."
        "analyze_hybrid_email"
    )
    def test_email_analysis_result(
        self,
        mock_analyze_email,
    ):
        mock_analyze_email.return_value = {
            "valid": True,

            "sender":
                "alice@example.com",

            "subject":
                "Documentation",

            "classification":
                "Suspicious",

            "email_classification":
                "Safe",

            "email_score":
                0,

            "email_ml_classification":
                "Phishing",

            "email_ml_score":
                0.3597,

            "email_ml_threshold":
                0.11,

            "base_classification":
                "Safe",

            "urls": [
                "https://example.com/help",
            ],

            "url_results": [
                {
                    "valid":
                        True,

                    "url":
                        "https://example.com/help",

                    "classification":
                        "Safe",

                    "rule_score":
                        0,

                    "ml_phishing_score":
                        0.10,
                }
            ],

            "explanations": [
                "Email ML raised the risk level",
            ],
        }

        response = self.client.post(
            "/",
            data={
                "analysis_type":
                    "email",

                "sender":
                    "alice@example.com",

                "subject":
                    "Documentation",

                "body":
                    (
                        "Please read "
                        "https://example.com/help"
                    ),
            },
        )

        self.assertEqual(
            response.status_code,
            200,
        )

        mock_analyze_email.assert_called_once_with(
            "alice@example.com",
            "Documentation",
            (
                "Please read "
                "https://example.com/help"
            ),
        )

        self.assertIn(
            b"Email Analysis Result",
            response.data,
        )

        self.assertIn(
            b"35.97%",
            response.data,
        )

        self.assertIn(
            b"https://example.com/help",
            response.data,
        )

        self.assertIn(
            b"Email ML raised the risk level",
            response.data,
        )


if __name__ == "__main__":
    unittest.main()