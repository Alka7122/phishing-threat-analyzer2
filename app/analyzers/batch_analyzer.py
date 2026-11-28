"""Batch evaluation using the same rules, predictors, and decision functions as the app."""

from app.analyzers.email_analyzer import analyze_email
from app.analyzers.combined_analyzer import analyze_combined_urls
from app.analyzers.email_combined_analyzer import combine_email_and_url_results
from app.analyzers.email_hybrid_analyzer import combine_email_ml_result
from app.ml.predict_email import predict_emails


def analyze_emails(records):
    rules = [analyze_email(row.get("sender", ""), row.get("subject", ""), row.get("body", ""))
             for row in records]
    unique_urls = list(dict.fromkeys(url for rule in rules if rule["valid"] for url in rule["urls"]))
    url_results = dict(zip(unique_urls, analyze_combined_urls(unique_urls)))
    valid = [(row.get("subject", ""), row.get("body", ""))
             for row, rule in zip(records, rules) if rule["valid"]]
    try:
        ml_results = iter(predict_emails(valid))
    except (OSError, ValueError) as error:
        ml_results = iter([{"available": False, "error": str(error)} for _ in valid])
    results = []
    for rule in rules:
        if not rule["valid"]:
            results.append(rule)
            continue
        base = {
            "valid": True, "sender": rule["sender"], "subject": rule["subject"],
            **combine_email_and_url_results(rule, [url_results[url] for url in rule["urls"]]),
        }
        results.append(combine_email_ml_result(base, next(ml_results)))
    return results
