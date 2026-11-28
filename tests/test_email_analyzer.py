import unittest

from app.analyzers.email_analyzer import (
    analyze_email,
    extract_urls,
)


class TestEmailAnalyzer(unittest.TestCase):

    def test_normal_email_is_safe(
        self
    ):
        result = analyze_email(
            sender="alice@example.com",
            subject="Meeting tomorrow",
            body=(
                "Hi Bob, see you at "
                "the meeting tomorrow."
            ),
        )

        self.assertTrue(
            result["valid"]
        )

        self.assertEqual(
            result["classification"],
            "Safe"
        )

        self.assertEqual(
            result["score"],
            0
        )

        self.assertEqual(
            result["reasons"],
            []
        )

    def test_urgent_account_verification(
        self
    ):
        result = analyze_email(
            sender="security@example.com",
            subject=(
                "Urgent: verify your account"
            ),
            body=(
                "Please click here to "
                "verify your account."
            ),
        )

        self.assertTrue(
            result["valid"]
        )

        self.assertEqual(
            result["classification"],
            "Suspicious"
        )

        self.assertIn(
            "Urgency language detected",
            result["reasons"]
        )

        self.assertIn(
            "Credential request language detected",
            result["reasons"]
        )

    def test_password_request_detected(
        self
    ):
        result = analyze_email(
            sender="support@example.com",
            subject="Password request",
            body=(
                "Please send your password "
                "so we can login."
            ),
        )

        self.assertTrue(
            result["valid"]
        )

        self.assertIn(
            "Credential request language detected",
            result["reasons"]
        )

        self.assertGreaterEqual(
            result["score"],
            20
        )

    def test_extracts_url(
        self
    ):
        text = (
            "Please visit "
            "https://example.com/help."
        )

        urls = extract_urls(
            text
        )

        self.assertEqual(
            urls,
            [
                "https://example.com/help"
            ]
        )

    def test_email_result_contains_urls(
        self
    ):
        result = analyze_email(
            sender="alice@example.com",
            subject="Website",
            body=(
                "Visit "
                "https://example.com/help "
                "for more information."
            ),
        )

        self.assertEqual(
            result["urls"],
            [
                "https://example.com/help"
            ]
        )

    def test_url_preserves_original_case(
        self
    ):
        result = analyze_email(
            sender="alice@example.com",
            subject="Website",
            body=(
                "Visit "
                "https://example.com/"
                "Account/Reset?Token=ABC123"
            ),
        )

        self.assertEqual(
            result["urls"],
            [
                "https://example.com/"
                "Account/Reset?Token=ABC123"
            ]
        )

    def test_multiple_social_engineering_indicators(
        self
    ):
        result = analyze_email(
            sender="security@example.com",
            subject="Urgent security alert",
            body=(
                "Your account is suspended. "
                "Verify your account immediately "
                "and make payment."
            ),
        )

        self.assertTrue(
            result["valid"]
        )

        self.assertEqual(
            result["classification"],
            "Phishing"
        )

        self.assertIn(
            "Urgency language detected",
            result["reasons"]
        )

        self.assertIn(
            "Credential request language detected",
            result["reasons"]
        )

        self.assertIn(
            "Account threat language detected",
            result["reasons"]
        )

        self.assertIn(
            "Financial request language detected",
            result["reasons"]
        )

    def test_empty_email_is_invalid(
        self
    ):
        result = analyze_email(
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

    def test_missing_optional_sender_is_not_threat_evidence(
        self
    ):
        result = analyze_email(
            sender="",
            subject="Hello",
            body=(
                "This is a normal message."
            ),
        )

        self.assertTrue(
            result["valid"]
        )

        self.assertEqual(
            result["classification"],
            "Safe"
        )

        self.assertEqual(
            result["score"],
            0
        )

        self.assertIn(
            "Sender was not provided; sender-format checks were skipped",
            result["reasons"]
        )

    def test_suspicious_sender_term_detected(
        self
    ):
        result = analyze_email(
            sender=(
                "security-alert@example.com"
            ),
            subject="Hello",
            body="Please review this message.",
        )

        self.assertIn(
            "Suspicious sender term "
            "detected: security-alert",
            result["reasons"]
        )

    def test_url_alone_does_not_increase_score(
        self
    ):
        result = analyze_email(
            sender="alice@example.com",
            subject="Documentation",
            body=(
                "Read the documentation at "
                "https://example.com/docs"
            ),
        )

        self.assertEqual(
            result["score"],
            0
        )

        self.assertEqual(
            result["classification"],
            "Safe"
        )

        self.assertEqual(
            result["urls"],
            [
                "https://example.com/docs"
            ]
        )


if __name__ == "__main__":
    unittest.main()