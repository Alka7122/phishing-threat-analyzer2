import unittest

from app.analyzers.combined_analyzer import (
    combine_results,
)


class TestCombinedAnalyzer(unittest.TestCase):

    def create_rule_result(
        self,
        score,
        classification,
        reasons=None,
    ):
        return {
            "valid": True,
            "url": "https://example.com",
            "classification": classification,
            "score": score,
            "reasons": reasons or [],
        }

    def create_ml_result(
        self,
        classification,
        phishing_score,
    ):
        prediction = (
            1
            if classification == "Phishing"
            else 0
        )

        return {
            "classification":
                classification,

            "prediction":
                prediction,

            "phishing_probability":
                phishing_score,

            "threshold":
                0.35,

            "features":
                {},
        }

    def test_safe_when_both_systems_are_safe(
        self
    ):
        rule_result = (
            self.create_rule_result(
                score=0,
                classification="Safe",
            )
        )

        ml_result = (
            self.create_ml_result(
                classification="Legitimate",
                phishing_score=0.10,
            )
        )

        result = combine_results(
            rule_result,
            ml_result,
        )

        self.assertEqual(
            result["classification"],
            "Safe"
        )

    def test_suspicious_when_rules_are_suspicious(
        self
    ):
        rule_result = (
            self.create_rule_result(
                score=25,
                classification="Suspicious",
                reasons=[
                    "Suspicious rule detected"
                ],
            )
        )

        ml_result = (
            self.create_ml_result(
                classification="Legitimate",
                phishing_score=0.20,
            )
        )

        result = combine_results(
            rule_result,
            ml_result,
        )

        self.assertEqual(
            result["classification"],
            "Suspicious"
        )

    def test_phishing_when_rules_reach_phishing_score(
        self
    ):
        rule_result = (
            self.create_rule_result(
                score=50,
                classification="Phishing",
                reasons=[
                    "Multiple suspicious indicators"
                ],
            )
        )

        ml_result = (
            self.create_ml_result(
                classification="Legitimate",
                phishing_score=0.20,
            )
        )

        result = combine_results(
            rule_result,
            ml_result,
        )

        self.assertEqual(
            result["classification"],
            "Phishing"
        )

    def test_phishing_when_ml_detects_phishing(
        self
    ):
        rule_result = (
            self.create_rule_result(
                score=0,
                classification="Safe",
            )
        )

        ml_result = (
            self.create_ml_result(
                classification="Phishing",
                phishing_score=0.80,
            )
        )

        result = combine_results(
            rule_result,
            ml_result,
        )

        self.assertEqual(
            result["classification"],
            "Phishing"
        )

    def test_ml_phishing_overrides_suspicious_rules(
        self
    ):
        rule_result = (
            self.create_rule_result(
                score=25,
                classification="Suspicious",
                reasons=[
                    "Suspicious rule detected"
                ],
            )
        )

        ml_result = (
            self.create_ml_result(
                classification="Phishing",
                phishing_score=0.75,
            )
        )

        result = combine_results(
            rule_result,
            ml_result,
        )

        self.assertEqual(
            result["classification"],
            "Phishing"
        )


if __name__ == "__main__":
    unittest.main()