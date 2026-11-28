from app.analyzers.email_combined_analyzer import analyze_combined_email
from app.ml.predict_email import predict_email


def combine_email_ml_result(combined_result, ml_result):
    """Use the broad email-positive signal to raise suspicion, not confirm phishing."""
    base = combined_result["classification"]
    available = ml_result.get("available", True)
    positive = bool(
        ml_result.get(
            "prediction",
            ml_result.get("classification") in {"Phishing", "Suspicious"},
        )
    )
    complete = combined_result.get("analysis_complete", True) and available
    explanations = list(combined_result["explanations"])

    if base == "Phishing":
        classification = "Phishing"
    elif base == "Suspicious" or positive or not complete:
        classification = "Suspicious"
    else:
        classification = "Safe"

    if available:
        score, threshold = ml_result["ml_score"], ml_result["threshold"]
        if positive:
            explanations.append(
                f"Email ML suspicious-class score: {score * 100:.2f}% "
                f"(threshold {threshold * 100:.0f}%). This signal does not establish phishing."
            )
        else:
            explanations.append(
                f"Email ML did not exceed its suspicious-class threshold "
                f"({score * 100:.2f}% < {threshold * 100:.0f}%)."
            )
    else:
        score = threshold = None
        explanations.append("Email ML is unavailable: " + ml_result["error"])
        explanations.append(
            "Analysis is incomplete; a low rule score does not establish safety."
        )

    return {
        **combined_result,
        "classification": classification,
        "base_classification": base,
        "analysis_complete": complete,
        "email_ml_classification": (
            ("Suspicious" if positive else "Legitimate") if available else "Unavailable"
        ),
        "email_ml_score": score,
        "email_ml_threshold": threshold,
        "explanations": explanations,
    }


def analyze_hybrid_email(sender, subject, body):
    combined = analyze_combined_email(sender, subject, body)
    if not combined["valid"]:
        return combined
    try:
        ml_result = predict_email(subject, body)
    except (OSError, ValueError) as error:
        ml_result = {"available": False, "error": str(error)}
    return combine_email_ml_result(combined, ml_result)
