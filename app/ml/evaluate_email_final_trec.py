"""Historical text-model evaluation using the same preparation as deployment.

This evaluates the email ML component, not the complete application.
Use evaluate_hybrid for the final rule + URL + email-ML decisions.
"""

import csv
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

from app.ml.email_pipeline import (
    build_email_pipeline, build_training_data, create_email_text,
    prepare_dataset, unique_emails, remove_overlap, SELECTED_THRESHOLD,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
EMAIL_DATA = PROJECT_ROOT / "data" / "email"
FINAL_THRESHOLD = SELECTED_THRESHOLD


def read_trec_dataset():
    csv.field_size_limit(100_000_000)
    return pd.read_csv(EMAIL_DATA / "TREC_06.csv", engine="python")


def main():
    ceas = prepare_dataset(pd.read_csv(EMAIL_DATA / "CEAS_08_clean.csv"))
    spam = prepare_dataset(pd.read_csv(EMAIL_DATA / "SpamAssasin.csv"))
    nazario = prepare_dataset(pd.read_csv(EMAIL_DATA / "Nazario_5.csv"))
    training = build_training_data(ceas, spam, nazario)
    trec = prepare_dataset(read_trec_dataset())
    trec = unique_emails(trec[trec["label"].isin([0, 1])])
    development = pd.concat([ceas, spam, nazario], ignore_index=True)
    test = remove_overlap(trec, development)
    if test.empty:
        raise ValueError("No TREC examples remain after overlap filtering.")
    pipeline = build_email_pipeline()
    train_text = training.apply(lambda row: create_email_text(row["subject"], row["body"]), axis=1)
    test_text = test.apply(lambda row: create_email_text(row["subject"], row["body"]), axis=1)
    pipeline.fit(train_text, training["label"])
    index = list(pipeline.named_steps["model"].classes_).index(1)
    predictions = (pipeline.predict_proba(test_text)[:, index] >= FINAL_THRESHOLD).astype(int)
    expected = test["label"].astype(int)
    print("Email ML component evaluation (positive class is not necessarily phishing)")
    print("Training rows:", len(training), "Test rows:", len(test))
    print("Threshold:", FINAL_THRESHOLD)
    for name, metric in [
        ("Accuracy", accuracy_score), ("Precision", precision_score),
        ("Recall", recall_score), ("F1", f1_score),
    ]:
        kwargs = {} if name == "Accuracy" else {"zero_division": 0}
        print(f"{name}: {metric(expected, predictions, **kwargs):.4f}")
    print("Confusion matrix [0, 1]:")
    print(confusion_matrix(expected, predictions, labels=[0, 1]))
    print("These metrics do not measure the complete hybrid application.")


if __name__ == "__main__":
    main()
