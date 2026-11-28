import unittest

from app.ml.feature_extractor import (
    MODEL_FEATURES,
    extract_features,
    extract_model_features,
)


class TestFeatureExtractor(unittest.TestCase):

    def test_normal_url(self):
        features = extract_features(
            "https://example.com"
        )

        self.assertEqual(
            features["uses_https"],
            1
        )

        self.assertEqual(
            features["has_ip_address"],
            0
        )

        self.assertEqual(
            features["suspicious_keyword_count"],
            0
        )

    def test_ip_address(self):
        features = extract_features(
            "http://192.0.2.1/login"
        )

        self.assertEqual(
            features["has_ip_address"],
            1
        )

        self.assertEqual(
            features["uses_https"],
            0
        )

    def test_suspicious_keywords(self):
        features = extract_features(
            "https://example.com/"
            "login/verify-account"
        )

        self.assertEqual(
            features["suspicious_keyword_count"],
            3
        )

    def test_at_symbol(self):
        features = extract_features(
            "https://example.com"
            "@test.example/login"
        )

        self.assertEqual(
            features["has_at_symbol"],
            1
        )

    def test_url_without_scheme(self):
        features = extract_features(
            "example.com"
        )

        self.assertEqual(
            features["uses_https"],
            0
        )

        self.assertEqual(
            features["url_length"],
            len("example.com")
        )

        self.assertEqual(
            features["slash_count"],
            0
        )

    def test_model_features(self):
        features = extract_model_features(
            "https://example.com/login"
        )

        self.assertEqual(
            list(features.keys()),
            MODEL_FEATURES
        )

        self.assertNotIn(
            "uses_https",
            features
        )

        self.assertNotIn(
            "slash_count",
            features
        )

        self.assertEqual(
            len(features),
            len(MODEL_FEATURES)
        )

    def test_without_scheme_and_https_have_same_model_features(
        self
    ):
        without_scheme = extract_model_features(
            "example.com"
        )

        with_https = extract_model_features(
            "https://example.com"
        )

        self.assertEqual(
            without_scheme,
            with_https
        )

    def test_www_does_not_change_model_features(
        self
    ):
        normal = extract_model_features(
            "https://example.com"
        )

        with_www = extract_model_features(
            "https://www.example.com"
        )

        self.assertEqual(
            normal,
            with_www
        )

    def test_equivalent_url_formats_have_same_model_features(
        self
    ):
        without_scheme = extract_model_features(
            "example.com"
        )

        with_https = extract_model_features(
            "https://example.com"
        )

        with_www = extract_model_features(
            "https://www.example.com"
        )

        self.assertEqual(
            without_scheme,
            with_https
        )

        self.assertEqual(
            with_https,
            with_www
        )


if __name__ == "__main__":
    unittest.main()