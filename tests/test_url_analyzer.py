import unittest

from app.analyzers.url_analyzer import analyze_url


class TestUrlAnalyzer(unittest.TestCase):

    def test_safe_https_url(self):
        result = analyze_url("https://example.com")

        self.assertTrue(result["valid"])
        self.assertEqual(result["score"], 0)
        self.assertEqual(result["classification"], "Safe")
        self.assertEqual(result["reasons"], [])

    def test_url_without_scheme(self):
        result = analyze_url("example.com")

        self.assertTrue(result["valid"])
        self.assertEqual(result["url"], "https://example.com")

    def test_invalid_url(self):
        result = analyze_url("")

        self.assertFalse(result["valid"])
        self.assertEqual(result["error"], "Invalid URL")

    def test_ip_address_detection(self):
        result = analyze_url("http://192.0.2.1/login")

        self.assertIn(
            "URL uses an IP address instead of a domain name",
            result["reasons"]
        )

    def test_http_detection(self):
        result = analyze_url("http://example.com")

        self.assertIn(
            "URL does not use HTTPS",
            result["reasons"]
        )

    def test_long_url_detection(self):
        long_url = "https://example.com/" + "a" * 100

        result = analyze_url(long_url)

        self.assertIn(
            "URL is unusually long",
            result["reasons"]
        )

    def test_suspicious_keyword_detection(self):
        result = analyze_url("https://example.com/verify-account")

        self.assertIn(
            "Suspicious keyword detected: verify",
            result["reasons"]
        )

    def test_many_subdomains_detection(self):
        result = analyze_url(
            "https://login.secure.account.example.com"
        )

        self.assertIn(
            "URL contains many subdomains (3)",
            result["reasons"]
        )

    def test_at_symbol_detection(self):
        result = analyze_url(
            "https://google.com@malicious-example.com/login"
        )

        self.assertIn(
            "URL contains an @ symbol that may hide the real destination",
            result["reasons"]
        )


if __name__ == "__main__":
    unittest.main()