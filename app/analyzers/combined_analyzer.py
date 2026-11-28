from app.analyzers.url_analyzer import analyze_url
from app.ml.predict import predict_url, predict_urls


def combine_results(rule_result, ml_result):
    """
    Combine the rule-based cybersecurity result
    with the machine-learning prediction.

    Decision logic:

    - ML predicts phishing -> Phishing
    - Rule score >= 50 -> Phishing
    - Rule score >= 20 -> Suspicious
    - Otherwise -> Safe

    The ML result can therefore detect phishing even
    when the simple rules do not.

    The rule-based analyzer can also escalate a URL
    that the ML model classified as legitimate.
    """

    rule_score = rule_result["score"]
    ml_classification = ml_result["classification"]
    ml_phishing_score = ml_result["phishing_probability"]
    ml_threshold = ml_result["threshold"]
    explanations = []

    # --------------------------------
    # Machine-learning explanation
    # --------------------------------

    if ml_classification == "Phishing":
        explanations.append(
            "Machine-learning model classified "
            "the URL as phishing"
        )
    else:
        explanations.append(
            "Machine-learning model classified "
            "the URL as legitimate"
        )

    # --------------------------------
    # Rule-based explanation
    # --------------------------------

    if rule_score >= 50:
        explanations.append(
            "Rule-based threat score reached "
            "the phishing range"
        )

    elif rule_score >= 20:
        explanations.append(
            "Rule-based threat score reached "
            "the suspicious range"
        )

    elif rule_result["reasons"]:
        explanations.append(
            "Rule-based analyzer found some "
            "low-weight suspicious indicators"
        )

    else:
        explanations.append(
            "Rule-based analyzer found no "
            "suspicious indicators"
        )

    # Include the individual rule reasons.
    for reason in rule_result["reasons"]:
        explanations.append(reason)

    # --------------------------------
    # Final classification
    # --------------------------------

    if ml_classification == "Phishing" or rule_score >= 50:
        final_classification = "Phishing"

    elif rule_score >= 20:
        final_classification = "Suspicious"

    else:
        final_classification = "Safe"

    return {
        "classification": final_classification,
        "rule_classification": rule_result["classification"],
        "rule_score": rule_score,
        "ml_classification": ml_classification,
        "ml_phishing_score": ml_phishing_score,
        "ml_threshold": ml_threshold,
        "explanations": explanations,
    }


def analyze_combined_url(url):
    """
    Run both URL analysis systems and return one
    combined result.
    """

    rule_result = analyze_url(url)

    # Do not run ML prediction if the URL failed
    # the rule analyzer's validation.
    if not rule_result["valid"]:
        return {
            "valid": False,
            "error": rule_result["error"],
        }

    try:
        ml_result = predict_url(rule_result["url"])
    except (OSError, ValueError) as error:
        return {
            "valid": True,
            "url": rule_result["url"],
            "classification": "Phishing" if rule_result["score"] >= 50 else "Suspicious",
            "rule_classification": rule_result["classification"],
            "rule_score": rule_result["score"],
            "ml_classification": "Unavailable",
            "ml_phishing_score": None,
            "ml_threshold": None,
            "analysis_complete": False,
            "explanations": [
                *rule_result["reasons"],
                "URL ML is unavailable: " + str(error),
                "Analysis is incomplete; a low rule score does not establish safety.",
            ],
        }

    combined_result = combine_results(rule_result, ml_result)

    return {
        "valid": True,
        "url": rule_result["url"],
        "analysis_complete": True,
        **combined_result,
    }


def analyze_combined_urls(urls):
    """Batch the same rule/model decisions used by single-URL analysis."""
    rules = [analyze_url(url) for url in urls]
    try:
        predictions = predict_urls(urls)
    except (OSError, ValueError) as error:
        predictions = [None] * len(urls)
        failure = str(error)
    results = []
    for url, rule, prediction in zip(urls, rules, predictions):
        if not rule["valid"]:
            results.append({"url": url, **rule})
        elif prediction is None:
            results.append(
                {
                    "valid": True,
                    "url": rule["url"],
                    "classification": "Phishing" if rule["score"] >= 50 else "Suspicious",
                    "rule_classification": rule["classification"],
                    "rule_score": rule["score"],
                    "ml_classification": "Unavailable",
                    "ml_phishing_score": None,
                    "ml_threshold": None,
                    "analysis_complete": False,
                    "explanations": [*rule["reasons"], "URL ML is unavailable: " + failure],
                }
            )
        else:
            results.append(
                {
                    "valid": True,
                    "url": rule["url"],
                    "analysis_complete": True,
                    **combine_results(rule, prediction),
                }
            )
    return results
