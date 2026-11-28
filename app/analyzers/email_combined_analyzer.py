from app.analyzers.email_analyzer import analyze_email
from app.analyzers.combined_analyzer import analyze_combined_url


def combine_email_and_url_results(email_result, url_results):
    """Preserve risk findings and explicitly report unsuccessful link checks."""
    explanations = list(email_result["reasons"])
    phishing_urls = []
    suspicious_urls = []
    complete = email_result.get("analysis_complete", True)
    for result in url_results:
        if not result.get("valid", False):
            complete = False
            explanations.append(
                f"Could not analyze URL {result.get('url', 'Unknown')}: "
                f"{result.get('error', 'Invalid URL')}"
            )
            continue
        if not result.get("analysis_complete", True):
            complete = False
            explanations.append(f"Some checks were unavailable for URL: {result['url']}")
        if result["classification"] == "Phishing":
            phishing_urls.append(result["url"])
        elif result["classification"] == "Suspicious":
            suspicious_urls.append(result["url"])

    if email_result["classification"] == "Phishing" or phishing_urls:
        classification = "Phishing"
    elif email_result["classification"] == "Suspicious" or suspicious_urls or not complete:
        classification = "Suspicious"
    else:
        classification = "Safe"

    explanations.extend(f"Extracted URL classified as phishing: {url}" for url in phishing_urls)
    explanations.extend(f"Extracted URL classified as suspicious: {url}" for url in suspicious_urls)
    if complete and url_results and not phishing_urls and not suspicious_urls:
        explanations.append("Extracted URLs were not classified as suspicious or phishing")
    if not complete:
        explanations.append("Analysis is incomplete; unchecked links cannot be considered safe.")
    return {
        "classification": classification,
        "email_classification": email_result["classification"],
        "email_score": email_result["score"],
        "sender_checked": email_result.get("sender_checked", bool(email_result.get("sender"))),
        "urls": email_result["urls"],
        "url_results": url_results,
        "phishing_urls": phishing_urls,
        "suspicious_urls": suspicious_urls,
        "analysis_complete": complete,
        "explanations": explanations,
    }


def analyze_combined_email(sender, subject, body):
    email_result = analyze_email(sender, subject, body)
    if not email_result["valid"]:
        return email_result
    url_results = []
    for url in dict.fromkeys(email_result["urls"]):
        try:
            result = analyze_combined_url(url)
        except (OSError, ValueError) as error:
            result = {"valid": False, "error": str(error)}
        url_results.append({"url": url, **result})
    return {
        "valid": True,
        "sender": email_result["sender"],
        "subject": email_result["subject"],
        **combine_email_and_url_results(email_result, url_results),
    }
