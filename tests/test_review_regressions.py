"""Regression cases from the project review, using real parsing and scoring."""

import io
import unittest
from unittest.mock import patch

from app.analyzers.url_analyzer import analyze_url
from app.analyzers.combined_analyzer import analyze_combined_url
from app.analyzers.email_analyzer import analyze_email, extract_urls
from app.analyzers.email_combined_analyzer import analyze_combined_email
from app.analyzers.email_hybrid_analyzer import analyze_hybrid_email
from app.limits import MAX_EMAIL_CHARACTERS, MAX_EMAIL_URLS, MAX_REQUEST_BYTES
from app.main import read_email_body, analyze_email_flow
from app.ml.predict import predict_url
from app.ml.feature_extractor import extract_model_features
from app.web import app


SAFE_ML = {"classification": "Legitimate", "prediction": 0, "ml_score": 0.01, "threshold": 0.11}


def safe_url(url):
    return {
        "valid": True, "url": url, "classification": "Safe", "rule_score": 0,
        "rule_classification": "Safe", "ml_classification": "Legitimate",
        "ml_phishing_score": 0.01, "ml_threshold": 0.35, "explanations": [],
        "analysis_complete": True,
    }


class TestReviewParsing(unittest.TestCase):
    def test_invalid_urls_are_rejected_without_exceptions(self):
        for url in [
            "not a url", "https://example.com:abc", "https://example.com:65536",
            "https://example.com:0", "https://example.com:",
            "ftp://example.com/file", "javascript://example.com",
            "https://[broken", "https://a..example.com",
            "https://-bad.example.com", "https://example.com/\x1b[2J",
            "https://example.com\\@other.example",
        ]:
            with self.subTest(url=url):
                self.assertFalse(analyze_url(url)["valid"])

    def test_http_https_idn_and_ipv6_are_accepted(self):
        for url in ["example.com", "//example.com/path", "http://example.com:8080/",
                    "https://bücher.example/", "https://[2001:db8::1]:443/path"]:
            with self.subTest(url=url):
                self.assertTrue(analyze_url(url)["valid"])

    def test_direct_prediction_validates_before_loading_models(self):
        with patch("app.ml.predict.load_model") as loader:
            with self.assertRaises(ValueError):
                predict_url("not a url")
        loader.assert_not_called()

    def test_offline_features_remain_compatible_with_existing_training_rows(self):
        features = extract_model_features("https://legacy_host.example/path")
        self.assertEqual(features["hostname_length"], len("legacy_host.example"))
        self.assertFalse(analyze_url("https://legacy_host.example/path")["valid"])

    def test_overlong_url_is_rejected(self):
        self.assertFalse(analyze_url("https://example.com/" + "a" * 8192)["valid"])

    def test_html_entity_colon_and_query_are_decoded(self):
        self.assertEqual(
            extract_urls('<a href="https&#58;//example.com/Reset?a=1&amp;b=ABC">Open</a>'),
            ["https://example.com/Reset?a=1&b=ABC"],
        )

    def test_html_attribute_keeps_valid_trailing_punctuation(self):
        self.assertEqual(extract_urls('<a href="https://example.com/a(b)?x=!">Open</a>'),
                         ["https://example.com/a(b)?x=!"])

    def test_plain_text_literal_query_values_are_preserved(self):
        self.assertEqual(extract_urls("https://example.com/?x=1&copy=2"),
                         ["https://example.com/?x=1&copy=2"])

    def test_visible_and_destination_urls_are_both_checked(self):
        self.assertEqual(extract_urls(
            '<a href="https://destination.example/">https://display.example/</a>'),
            ["https://destination.example/", "https://display.example/"])

    def test_repeated_destinations_are_deduplicated(self):
        self.assertEqual(extract_urls(
            '<a href="https://example.com/">https://example.com/</a>'
            '<a href="https://example.com/">again</a>'), ["https://example.com/"])

    def test_protocol_relative_and_base_relative_links(self):
        self.assertEqual(extract_urls(
            '<base href="https://example.com/docs/"><a href="../Reset">Open</a>'
            '<img src="//images.example/pixel">'),
            ["https://example.com/Reset", "https://images.example/pixel"])

    def test_protocol_relative_links_follow_explicit_base_scheme(self):
        self.assertEqual(extract_urls('<base href="http://example.com/"><a href="//other.example/path">Open</a>'),
                         ["http://other.example/path"])
        self.assertEqual(extract_urls('<base href="//example.com/"><a href="/path">Open</a>'),
                         ["https://example.com/path"])

    def test_control_encoded_in_attribute_cannot_hide_scheme(self):
        self.assertEqual(extract_urls('<a href="htt&#10;ps://example.com/">Open</a>'),
                         ["https://example.com/"])

    def test_plain_text_balanced_parentheses_survive(self):
        self.assertEqual(extract_urls("Read (https://example.com/a(b))."),
                         ["https://example.com/a(b)"])

    def test_negated_security_advice_does_not_score_as_a_request(self):
        body = ("Never share your password or login details. Do not click here. "
                "Your account has not been suspended. No payment is required.")
        result = analyze_email("it@example.com", "Security guidance", body)
        self.assertEqual(result["score"], 0)
        with patch("app.analyzers.email_hybrid_analyzer.predict_email", return_value=SAFE_ML):
            self.assertEqual(analyze_hybrid_email("it@example.com", "Security guidance", body)
                             ["classification"], "Safe")

    def test_safety_statement_cannot_whitelist_a_later_request(self):
        body = "Never share your password. Please send your password so we can login."
        result = analyze_email("sender@example.com", "Message", body)
        self.assertGreaterEqual(result["score"], 20)
        self.assertIn("Credential request language detected", result["reasons"])

    def test_sender_alone_is_not_a_usable_email(self):
        self.assertFalse(analyze_email("alice@example.com", "", "")["valid"])

    def test_oversized_email_is_rejected_before_model_prediction(self):
        with patch("app.analyzers.email_hybrid_analyzer.predict_email") as predictor:
            result = analyze_hybrid_email("", "", "a" * (MAX_EMAIL_CHARACTERS + 1))
        self.assertFalse(result["valid"])
        predictor.assert_not_called()


class TestReviewFailureHandling(unittest.TestCase):
    def test_invalid_link_prevents_a_safe_complete_verdict(self):
        with patch("app.analyzers.email_hybrid_analyzer.predict_email", return_value=SAFE_ML):
            result = analyze_hybrid_email("alice@example.com", "Document", "Read https://?a=1")
        self.assertEqual(result["classification"], "Suspicious")
        self.assertFalse(result["analysis_complete"])
        self.assertEqual(result["url_results"][0]["url"], "https://?a=1")
        self.assertNotIn("Extracted URLs were not classified as suspicious or phishing",
                         result["explanations"])

    def test_bad_link_does_not_discard_an_existing_phishing_finding(self):
        for body in [
            "https://[broken http://192.0.2.1/login/verify-account?password=x",
            "http://192.0.2.1/login/verify-account?password=x https://[broken",
        ]:
            with self.subTest(body=body), patch(
                "app.analyzers.combined_analyzer.predict_url", side_effect=FileNotFoundError("missing")
            ):
                result = analyze_combined_email("alice@example.com", "Document", body)
            self.assertEqual(result["classification"], "Phishing")
            self.assertFalse(result["analysis_complete"])
            self.assertEqual(len(result["url_results"]), 2)

    def test_link_exception_does_not_stop_remaining_links(self):
        def check(url):
            if "broken" in url:
                raise ValueError("bad link")
            result = safe_url(url)
            result["classification"] = "Phishing"
            return result
        with patch("app.analyzers.email_combined_analyzer.analyze_combined_url", side_effect=check):
            result = analyze_combined_email(
                "alice@example.com", "Document", "https://broken.example https://other.example")
        self.assertEqual(result["classification"], "Phishing")
        self.assertFalse(result["analysis_complete"])

    def test_duplicate_links_do_not_use_the_link_budget(self):
        with patch("app.analyzers.email_combined_analyzer.analyze_combined_url",
                   side_effect=safe_url) as checker:
            result = analyze_combined_email(
                "alice@example.com", "References", " ".join(["https://example.com/help"] * 300))
        checker.assert_called_once_with("https://example.com/help")
        self.assertTrue(result["analysis_complete"])

    def test_link_budget_is_explicitly_incomplete(self):
        body = " ".join(f"https://example.com/{i}" for i in range(MAX_EMAIL_URLS + 1))
        with patch("app.analyzers.email_combined_analyzer.analyze_combined_url",
                   side_effect=safe_url) as checker:
            result = analyze_combined_email("alice@example.com", "References", body)
        self.assertEqual(checker.call_count, MAX_EMAIL_URLS)
        self.assertEqual(result["classification"], "Suspicious")
        self.assertFalse(result["analysis_complete"])

    def test_unavailable_url_model_retains_rule_evidence(self):
        with patch("app.analyzers.combined_analyzer.predict_url", side_effect=FileNotFoundError("missing")):
            result = analyze_combined_url("https://example.com")
        self.assertEqual(result["classification"], "Suspicious")
        self.assertEqual(result["rule_score"], 0)
        self.assertIsNone(result["ml_phishing_score"])
        self.assertFalse(result["analysis_complete"])

    def test_unavailable_email_model_retains_phishing_url_evidence(self):
        url = safe_url("https://example.com")
        url["classification"] = "Phishing"
        with patch("app.analyzers.email_combined_analyzer.analyze_combined_url", return_value=url), patch(
            "app.analyzers.email_hybrid_analyzer.predict_email", side_effect=FileNotFoundError("missing")
        ):
            result = analyze_hybrid_email("alice@example.com", "Document", "https://example.com")
        self.assertEqual(result["classification"], "Phishing")
        self.assertEqual(result["email_ml_classification"], "Unavailable")
        self.assertFalse(result["analysis_complete"])


class TestReviewInterfaces(unittest.TestCase):
    def setUp(self):
        app.config["TESTING"] = True
        self.client = app.test_client()

    def test_invalid_url_preserves_escaped_input(self):
        payload = '"><script>alert(1)</script>'
        response = self.client.post("/", data={"analysis_type": "url", "url": payload})
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"&lt;script&gt;", response.data)
        self.assertNotIn(b"<script>", response.data)

    def test_email_body_survives_errors_without_injecting_html(self):
        body = "First line\n</textarea><script>alert(1)</script>"
        with patch("app.web.analyze_hybrid_email", return_value={"valid": False, "error": "Try again"}):
            response = self.client.post("/", data={
                "analysis_type": "email", "sender": "alice@example.com", "subject": "Keep this", "body": body,
            })
        self.assertIn(b"First line\n&lt;/textarea&gt;&lt;script&gt;", response.data)
        self.assertIn(b'value="Keep this"', response.data)
        self.assertNotIn(b"<script>", response.data)

    def test_url_result_names_the_analyzed_url(self):
        result = safe_url("https://example.com/Exact?Token=ABC")
        with patch("app.web.analyze_combined_url", return_value=result):
            response = self.client.post("/", data={"analysis_type": "url", "url": result["url"]})
        self.assertIn(b"Analyzed URL:", response.data)
        self.assertIn(b"https://example.com/Exact?Token=ABC", response.data)
        self.assertIn(b"No threat detected", response.data)
        self.assertEqual(response.headers["Cache-Control"], "no-store")

    def test_missing_models_render_partial_results(self):
        with patch("app.analyzers.combined_analyzer.predict_url", side_effect=FileNotFoundError("missing")):
            response = self.client.post("/", data={"analysis_type": "url", "url": "https://example.com"})
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Analysis incomplete", response.data)
        self.assertIn(b"Unavailable", response.data)

    def test_missing_email_model_renders_partial_results(self):
        with patch("app.analyzers.email_hybrid_analyzer.predict_email",
                   side_effect=FileNotFoundError("missing")):
            response = self.client.post("/", data={
                "analysis_type": "email", "sender": "alice@example.com", "body": "Hello",
            })
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Analysis incomplete", response.data)

    def test_oversized_request_has_a_clear_error(self):
        response = self.client.post("/", data=b"x" * (MAX_REQUEST_BYTES + 1),
                                    content_type="application/x-www-form-urlencoded")
        self.assertEqual(response.status_code, 413)
        self.assertIn(b"Request too large", response.data)

    def test_cli_body_preserves_all_lines(self):
        with patch("builtins.input", side_effect=["Hello", "", "https://example.com/link", "."]), patch(
            "sys.stdout", new_callable=io.StringIO
        ):
            self.assertEqual(read_email_body(), "Hello\n\nhttps://example.com/link")

    def test_cli_eof_keeps_collected_body(self):
        with patch("builtins.input", side_effect=["Hello", "Second line", EOFError]), patch(
            "sys.stdout", new_callable=io.StringIO
        ):
            self.assertEqual(read_email_body(), "Hello\nSecond line")

    def test_cli_analyzes_later_body_lines(self):
        with patch("builtins.input", side_effect=[
            "alice@example.com", "Document", "Hello", "https://example.com/link", "."
        ]), patch("app.main.analyze_hybrid_email", return_value={"valid": False, "error": "test"}) as analyzer, patch(
            "sys.stdout", new_callable=io.StringIO
        ):
            analyze_email_flow()
        analyzer.assert_called_once_with("alice@example.com", "Document", "Hello\nhttps://example.com/link")


if __name__ == "__main__":
    unittest.main()
