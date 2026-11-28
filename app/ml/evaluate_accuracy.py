"""Evaluate current artifacts on prepared external URL and email corpora."""

import argparse
import csv
import json
from pathlib import Path

import pandas as pd

from app.analyzers.batch_analyzer import analyze_emails
from app.analyzers.combined_analyzer import analyze_combined_urls
from app.ml.evaluate_hybrid import evaluate_rows
from app.ml.training_data import email_training_data, prepare_email_frame
from app.ml.training_metrics import binary_metrics
from app.ml.url_pipeline import normalize_url_text
from app.url_validation import parse_http_url


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _supported(url):
    try:
        parse_http_url(url)
        return True
    except ValueError:
        return False


def evaluate_url_corpus(root):
    raw = pd.read_csv(root / "data" / "url_v2_test.csv")
    frame = raw.copy()
    frame["label"] = frame["label"].map({"benign": 0, "phish": 1})
    if frame["label"].isna().any():
        raise ValueError("Unexpected URL test label.")
    supported = frame["url"].map(_supported)
    frame = frame[supported].copy()
    frame["key"] = frame["url"].map(normalize_url_text)
    conflicts = frame.groupby("key")["label"].nunique()
    frame = frame[~frame["key"].isin(conflicts[conflicts > 1].index)].drop_duplicates("key")
    risk, phishing = [], []
    for offset in range(0, len(frame), 3000):
        results = analyze_combined_urls(frame.iloc[offset:offset + 3000]["url"].tolist())
        if any(not row.get("analysis_complete", False) for row in results):
            raise ValueError("URL evaluation requires valid current models.")
        risk.extend(row["classification"] in {"Suspicious", "Phishing"} for row in results)
        phishing.extend(row["classification"] == "Phishing" for row in results)
    return {
        "source": "PhreshPhish official test split", "raw_rows": len(raw),
        "supported_raw_rows": int(supported.sum()), "evaluated_unique_rows": len(frame),
        "risk_flagged": binary_metrics(frame["label"], risk, .5),
        "phishing_verdict": binary_metrics(frame["label"], phishing, .5),
    }


def email_test_frame(root):
    csv.field_size_limit(100_000_000)
    frame = prepare_email_frame(pd.read_csv(
        root / "data" / "email" / "TREC_06.csv", engine="python",
    ), "TREC_06")
    conflicts = frame.groupby("group")["label"].nunique()
    frame = frame[~frame["group"].isin(conflicts[conflicts > 1].index)].drop_duplicates("text")
    fit, cal, val, _ = email_training_data(root)
    blocked = set(pd.concat([fit, cal, val], ignore_index=True)["group"])
    nazario = prepare_email_frame(pd.read_csv(
        root / "data" / "email" / "Nazario_5.csv",
    ), "Nazario")
    blocked.update(nazario["group"])
    return frame[~frame["group"].isin(blocked)].copy()


def evaluate_email_corpus(root):
    frame = email_test_frame(root)
    records = frame[["sender", "subject", "body", "label"]].to_dict("records")
    results = []
    for offset in range(0, len(records), 256):
        results.extend(analyze_emails(records[offset:offset + 256]))
    iterator = iter(results)
    complete = evaluate_rows(records, analyzer=lambda *_: next(iterator))
    risks = [row.get("classification") in {"Suspicious", "Phishing"} for row in results]
    return {
        "source": "TREC_06; broad unwanted-mail labels, not verified strict phishing",
        "complete_only": complete,
        "all_displayed_risk": binary_metrics(frame["label"], risks, .5),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", action="store_true")
    parser.add_argument("--email", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("accuracy-evaluation.json"))
    args = parser.parse_args()
    if not args.url and not args.email:
        parser.error("Choose --url and/or --email.")
    report = {"note": "External benchmarks were reused during development. Scores do not establish deployment accuracy."}
    try:
        if args.url:
            report["url"] = evaluate_url_corpus(PROJECT_ROOT)
        if args.email:
            report["email"] = evaluate_email_corpus(PROJECT_ROOT)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
