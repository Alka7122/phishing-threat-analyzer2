import re
from email.utils import parseaddr

from app.email_content import read_email_content
from app.limits import MAX_EMAIL_CHARACTERS, MAX_EMAIL_URLS


SUSPICIOUS_PHRASES = [
    "urgent",
    "verify your account",
    "password",
    "login",
    "click here",
    "immediate action",
    "suspended",
    "payment",
    "security alert",
]


URGENCY_PHRASES = [
    "urgent",
    "immediate action",
    "act now",
    "immediately",
]


CREDENTIAL_PHRASES = [
    "verify your account",
    "password",
    "login",
    "sign in",
    "credentials",
]


ACCOUNT_THREAT_PHRASES = [
    "suspended",
    "account locked",
    "account disabled",
    "unauthorized access",
]


FINANCIAL_PHRASES = [
    "payment",
    "invoice",
    "bank transfer",
    "wire transfer",
    "refund",
]


SUSPICIOUS_SENDER_TERMS = [
    "verify-account",
    "security-alert",
    "account-update",
    "billing-update",
    "password-reset",
]


EMAIL_PATTERN = re.compile(
    r"^[^@\s]+@[^@\s]+\.[^@\s]+$"
)


def contains_any(
    text,
    phrases,
):
    """
    Return True if any phrase occurs in the text.
    """

    text_lower = text.lower()

    return any(
        phrase in text_lower
        for phrase in phrases
    )


def extract_urls(text):
    """Extract unique HTTP(S) destinations, decoding HTML attributes."""
    return read_email_content(text)[1]


# Ignore only explicit local negations, never an entire message. A request
# following a safety statement must still contribute its own evidence.
NEGATED_EVIDENCE = re.compile(
    r"\b(?:never|do not|don't)\s+(?:share|send|reveal|disclose|enter|provide)\s+"
    r"(?:your\s+|any\s+)?(?:passwords?|credentials?|login(?:\s+details)?)"
    r"(?:\s+(?:or|and)\s+(?:your\s+)?(?:passwords?|credentials?|login(?:\s+details)?))*"
    r"|\b(?:do not|don't|never)\s+(?:click here|verify your account|sign in|login)\b"
    r"|\b(?:account\s+)?(?:has|have|is|was|will)\s+not\s+(?:been\s+|be\s+)?"
    r"(?:suspended|locked|disabled)\b"
    r"|\bno\s+(?:payment|invoice|bank transfer|wire transfer|refund)\s+"
    r"(?:is|will be)\s+(?:required|needed|requested)\b"
    r"|\bnot\s+urgent\b",
    re.IGNORECASE,
)


def _active_text(text):
    return NEGATED_EVIDENCE.sub(lambda match: " " * len(match.group()), text)



CREDENTIAL_REQUEST = re.compile(
    r"\b(?:send|share|reply\s+with|provide|disclose|tell\s+us|confirm|enter)\b"
    r"[^.!?;\n]{0,80}\b(?:passwords?|credentials?|security\s+codes?|"
    r"one[- ]time\s+codes?|otp|card\s+numbers?)\b",
    re.IGNORECASE,
)


def has_credential_request(text):
    if CREDENTIAL_REQUEST.search(text):
        return True
    # Ordinary sign-in/verification notices are not credential theft evidence
    # on their own. Urgency or an account threat supplies supporting context.
    return contains_any(text, ["verify your account", "sign in", "login"]) and (
        contains_any(text, URGENCY_PHRASES) or contains_any(text, ACCOUNT_THREAT_PHRASES)
    )


def analyze_email(
    sender,
    subject,
    body,
):
    """
    Analyze an email using explainable
    rule-based phishing indicators.
    """

    sender = str(
        sender or ""
    ).strip()

    subject = str(
        subject or ""
    ).strip()

    body = str(
        body or ""
    ).strip()

    # --------------------------------
    # Validate input
    # --------------------------------

    if (
        not sender
        and not subject
        and not body
    ):
        return {
            "valid": False,
            "error": "Email input is empty",
        }

    if not subject and not body:
        return {"valid": False, "error": "Email subject and body cannot both be empty"}
    if len(sender) + len(subject) + len(body) > MAX_EMAIL_CHARACTERS:
        return {
            "valid": False,
            "error": f"Email exceeds the {MAX_EMAIL_CHARACTERS}-character limit.",
        }

    score = 0
    reasons = []

    # Keep the original text for URL extraction.
    #
    # URL paths and query values can be
    # case-sensitive, so extracted URLs should
    # not be converted to lowercase.
    raw_email_text = (
        subject
        + "\n"
        + body
    )

    # Lowercase copy used only for
    # phrase detection.
    email_text = (
        _active_text(read_email_content(raw_email_text)[0].lower())
    )

    # --------------------------------
    # Sender analysis
    # --------------------------------

    if not sender:
        reasons.append(
            "Sender was not provided; sender-format checks were skipped"
        )

    else:
        mailbox = parseaddr(sender)[1]
        if not EMAIL_PATTERN.match(mailbox):
            score += 10

            reasons.append(
                "Sender address has an unusual format"
            )

        sender_lower = (
            sender.lower()
        )

        for term in (
            SUSPICIOUS_SENDER_TERMS
        ):
            if term in sender_lower:
                score += 5

                reasons.append(
                    "Suspicious sender term "
                    f"detected: {term}"
                )

    # --------------------------------
    # URL extraction
    # --------------------------------

    urls = extract_urls(raw_email_text)
    url_limit_exceeded = len(urls) > MAX_EMAIL_URLS
    urls = urls[:MAX_EMAIL_URLS]
    if url_limit_exceeded:
        reasons.append(
            f"Only the first {MAX_EMAIL_URLS} unique URLs were checked; analysis is incomplete."
        )

    # A URL by itself does not increase
    # the email threat score.
    #
    # Normal emails often contain URLs.
    #
    # Extracted URLs can later be analyzed
    # using the existing URL analyzer.

    # --------------------------------
    # Suspicious phrase detection
    # --------------------------------

    for phrase in SUSPICIOUS_PHRASES:
        if phrase in email_text:
            score += 5

            reasons.append(
                "Suspicious phrase detected: "
                f"{phrase}"
            )

    # --------------------------------
    # Social-engineering indicators
    # --------------------------------

    if contains_any(
        email_text,
        URGENCY_PHRASES,
    ):
        score += 10

        reasons.append(
            "Urgency language detected"
        )

    if has_credential_request(email_text):
        score += 15

        reasons.append(
            "Credential request language detected"
        )

    if contains_any(
        email_text,
        ACCOUNT_THREAT_PHRASES,
    ):
        score += 15

        reasons.append(
            "Account threat language detected"
        )

    if contains_any(
        email_text,
        FINANCIAL_PHRASES,
    ):
        score += 10

        reasons.append(
            "Financial request language detected"
        )

    # --------------------------------
    # Final score
    # --------------------------------

    score = min(
        score,
        100
    )

    if score < 20:
        classification = "Safe"

    elif score < 50:
        classification = "Suspicious"

    else:
        classification = "Phishing"

    return {
        "valid": True,
        "sender": sender,
        "subject": subject,
        "classification": classification,
        "score": score,
        "urls": urls,
        "analysis_complete": not url_limit_exceeded,
        "url_limit_exceeded": url_limit_exceeded,
        "sender_checked": bool(sender),
        "reasons": reasons,
    }