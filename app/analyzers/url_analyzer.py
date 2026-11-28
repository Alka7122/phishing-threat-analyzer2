from app.url_validation import parse_http_url
import ipaddress


SUSPICIOUS_KEYWORDS = [
    "login",
    "verify",
    "account",
    "secure",
    "update",
    "password",
    "signin",
    "banking"
]


def has_ip_address(hostname):
    try:
        ipaddress.ip_address(hostname)
        return True
    except ValueError:
        return False


def count_subdomains(hostname):
    if has_ip_address(hostname):
        return 0

    parts = hostname.split(".")

    return max(len(parts) - 2, 0)


def analyze_url(url):
    try:
        url, parsed_url = parse_http_url(url)
    except ValueError as error:
        return {"valid": False, "url": str(url or ""), "error": str(error)}

    score = 0
    reasons = []

    if has_ip_address(parsed_url.hostname):
        score += 25
        reasons.append(
            "URL uses an IP address instead of a domain name"
        )

    if parsed_url.scheme != "https":
        score += 10
        reasons.append(
            "URL does not use HTTPS"
        )

    if len(url) > 75:
        score += 10
        reasons.append(
            "URL is unusually long"
        )

    subdomain_count = count_subdomains(parsed_url.hostname)

    if subdomain_count > 2:
        score += 10
        reasons.append(
            f"URL contains many subdomains ({subdomain_count})"
        )

    if "@" in parsed_url.netloc:
        score += 20
        reasons.append(
            "URL contains an @ symbol that may hide the real destination"
        )

    url_lower = url.lower()

    for keyword in SUSPICIOUS_KEYWORDS:
        if keyword in url_lower:
            score += 5
            reasons.append(
                f"Suspicious keyword detected: {keyword}"
            )

    score = min(score, 100)

    if score < 20:
        classification = "Safe"
    elif score < 50:
        classification = "Suspicious"
    else:
        classification = "Phishing"

    return {
        "valid": True,
        "url": url,
        "classification": classification,
        "score": score,
        "reasons": reasons
    }