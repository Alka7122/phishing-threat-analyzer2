"""Evaluate complete decisions on an independent labeled CSV, without retraining."""

import argparse
import csv
import json
from pathlib import Path

from app.analyzers.email_hybrid_analyzer import analyze_hybrid_email


def evaluate_rows(rows, analyzer=analyze_hybrid_email, positive_verdict="suspicious"):
    positives = {"Suspicious", "Phishing"} if positive_verdict == "suspicious" else {"Phishing"}
    counts = {"tn": 0, "fp": 0, "fn": 0, "tp": 0}
    verdicts = {"Safe": 0, "Suspicious": 0, "Phishing": 0}
    total = abstained = 0
    for number, row in enumerate(rows, start=2):
        if str(row.get("label", "")).strip() not in {"0", "1"}:
            raise ValueError(f"Row {number} must have label 0 or 1.")
        total += 1
        try:
            result = analyzer(row.get("sender", ""), row.get("subject", ""), row.get("body", ""))
        except (OSError, ValueError):
            abstained += 1
            continue
        if not result.get("valid") or not result.get("analysis_complete", False):
            abstained += 1
            continue
        verdict = result["classification"]
        verdicts[verdict] += 1
        predicted = verdict in positives
        expected = int(str(row["label"]).strip())
        key = ("tp" if predicted else "fn") if expected else ("fp" if predicted else "tn")
        counts[key] += 1
    if not total:
        raise ValueError("The evaluation dataset is empty.")
    tn, fp, fn, tp = (counts[key] for key in ("tn", "fp", "fn", "tp"))
    evaluated = total - abstained
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "rows": total, "evaluated_complete": evaluated, "abstained": abstained,
        "coverage": evaluated / total,
        "positive_verdict": positive_verdict,
        "complete_verdict_counts": verdicts,
        "complete_confusion_matrix": counts,
        "complete_accuracy": (tp + tn) / evaluated if evaluated else None,
        "complete_precision": precision if evaluated else None,
        "complete_recall": recall if evaluated else None,
        "complete_f1": (2 * precision * recall / (precision + recall)
                        if precision + recall else 0.0) if evaluated else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--label-meaning", choices=["phishing", "suspicious_email"], required=True,
                        help="The independently verified meaning of label 1 in this corpus.")
    parser.add_argument("--positive-verdict", choices=["suspicious", "phishing"], default="suspicious",
                        help="Count Suspicious+Phishing, or only Phishing, as detections.")
    parser.add_argument("--output", type=Path, help="Optional aggregate JSON report; no raw emails.")
    args = parser.parse_args()
    try:
        with args.dataset.open(encoding="utf-8-sig", newline="") as source:
            reader = csv.DictReader(source)
            if not {"subject", "body", "label"}.issubset(reader.fieldnames or []):
                raise ValueError("CSV requires subject, body, and label columns; sender is optional.")
            report = evaluate_rows(reader, positive_verdict=args.positive_verdict)
        report["label_meaning"] = args.label_meaning
        report["note"] = "Metrics cover complete analyses only; report abstentions and coverage alongside them."
        encoded = json.dumps(report, indent=2)
        if args.output:
            args.output.write_text(encoded + "\n", encoding="utf-8")
        print(encoded)
        if not report["evaluated_complete"]:
            parser.exit(2, "No complete analyses; install trusted models before evaluating.\n")
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
