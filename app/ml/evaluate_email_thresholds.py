from pathlib import Path

import pandas as pd

from sklearn.feature_extraction.text import (
    TfidfVectorizer,
)

from sklearn.linear_model import (
    LogisticRegression,
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

from sklearn.pipeline import (
    Pipeline,
)


PROJECT_ROOT = Path(
    __file__
).resolve().parents[2]

CEAS_PATH = (
    PROJECT_ROOT
    / "data"
    / "email"
    / "CEAS_08_clean.csv"
)

SPAMASSASSIN_PATH = (
    PROJECT_ROOT
    / "data"
    / "email"
    / "SpamAssasin.csv"
)

NAZARIO_PATH = (
    PROJECT_ROOT
    / "data"
    / "email"
    / "Nazario_5.csv"
)


THRESHOLDS = [
    0.15,
    0.14,
    0.13,
    0.12,
    0.11,
    0.10,
    0.09,
]


def prepare_dataset(df):
    """
    Normalize subject and body.
    """

    df = df.copy()

    df["subject"] = (
        df["subject"]
        .fillna("")
        .astype(str)
        .str.strip()
    )

    df["body"] = (
        df["body"]
        .fillna("")
        .astype(str)
        .str.strip()
    )

    return df


def create_email_text(
    subject,
    body,
):
    """
    Combine subject and body for TF-IDF.
    """

    return (
        str(subject)
        + " "
        + str(body)
    ).strip()


def remove_blocked_rows(
    df,
    blocked_keys,
):
    """
    Remove rows whose subject/body already
    occur in blocked data.
    """

    result = df.merge(
        blocked_keys,
        on=[
            "subject",
            "body",
        ],
        how="left",
        indicator=True,
    )

    result = (
        result[
            result["_merge"]
            == "left_only"
        ]
        .drop(
            columns=[
                "_merge",
            ]
        )
        .copy()
    )

    return result


def evaluate_threshold(
    y_true,
    phishing_scores,
    threshold,
):
    """
    Evaluate one decision threshold.
    """

    predictions = (
        phishing_scores
        >= threshold
    ).astype(int)

    accuracy = accuracy_score(
        y_true,
        predictions,
    )

    precision = precision_score(
        y_true,
        predictions,
        zero_division=0,
    )

    recall = recall_score(
        y_true,
        predictions,
        zero_division=0,
    )

    f1 = f1_score(
        y_true,
        predictions,
        zero_division=0,
    )

    matrix = confusion_matrix(
        y_true,
        predictions,
        labels=[
            0,
            1,
        ],
    )

    tn, fp, fn, tp = (
        matrix.ravel()
    )

    return {
        "threshold":
            threshold,

        "accuracy":
            accuracy,

        "precision":
            precision,

        "recall":
            recall,

        "f1":
            f1,

        "tn":
            tn,

        "fp":
            fp,

        "fn":
            fn,

        "tp":
            tp,
    }


def main():
    # --------------------------------
    # Load datasets
    # --------------------------------

    ceas = prepare_dataset(
        pd.read_csv(
            CEAS_PATH
        )
    )

    spamassassin = prepare_dataset(
        pd.read_csv(
            SPAMASSASSIN_PATH
        )
    )

    nazario = prepare_dataset(
        pd.read_csv(
            NAZARIO_PATH
        )
    )

    # --------------------------------
    # Remove internal duplicates
    # --------------------------------

    ceas = (
        ceas
        .drop_duplicates(
            subset=[
                "subject",
                "body",
            ]
        )
        .copy()
    )

    spamassassin = (
        spamassassin
        .drop_duplicates(
            subset=[
                "subject",
                "body",
            ]
        )
        .copy()
    )

    nazario = (
        nazario
        .drop_duplicates(
            subset=[
                "subject",
                "body",
            ]
        )
        .copy()
    )

    # --------------------------------
    # Build Nazario development set
    #
    # Remove emails already present
    # in CEAS.
    # --------------------------------

    ceas_keys = ceas[
        [
            "subject",
            "body",
        ]
    ].drop_duplicates()

    nazario_dev = nazario.merge(
        ceas_keys,
        on=[
            "subject",
            "body",
        ],
        how="left",
        indicator=True,
    )

    nazario_dev = (
        nazario_dev[
            nazario_dev[
                "_merge"
            ]
            == "left_only"
        ]
        .drop(
            columns=[
                "_merge",
            ]
        )
        .copy()
    )

    # --------------------------------
    # Filter SpamAssassin
    #
    # Remove anything that overlaps
    # with CEAS or Nazario development.
    # --------------------------------

    blocked_keys = pd.concat(
        [
            ceas[
                [
                    "subject",
                    "body",
                ]
            ],
            nazario_dev[
                [
                    "subject",
                    "body",
                ]
            ],
        ],
        ignore_index=True,
    ).drop_duplicates()

    spam_filtered = (
        remove_blocked_rows(
            spamassassin,
            blocked_keys,
        )
    )

    # --------------------------------
    # Build combined training data
    # --------------------------------

    ceas_training = ceas[
        [
            "subject",
            "body",
            "label",
        ]
    ].copy()

    spam_training = (
        spam_filtered[
            [
                "subject",
                "body",
                "label",
            ]
        ].copy()
    )

    training = pd.concat(
        [
            ceas_training,
            spam_training,
        ],
        ignore_index=True,
    )

    # --------------------------------
    # Final overlap verification
    # --------------------------------

    training_keys = training[
        [
            "subject",
            "body",
        ]
    ].drop_duplicates()

    final_overlap = (
        nazario_dev[
            [
                "subject",
                "body",
            ]
        ]
        .merge(
            training_keys,
            on=[
                "subject",
                "body",
            ],
            how="inner",
        )
    )

    if not final_overlap.empty:
        raise ValueError(
            "Training data overlaps with "
            "Nazario development data."
        )

    # --------------------------------
    # Print dataset information
    # --------------------------------

    print(
        "Email threshold evaluation"
    )

    print(
        "=========================="
    )

    print(
        "CEAS training rows:",
        len(ceas_training)
    )

    print(
        "SpamAssassin training rows:",
        len(spam_training)
    )

    print(
        "Combined training rows:",
        len(training)
    )

    print(
        "Nazario development rows:",
        len(nazario_dev)
    )

    print(
        "Training/development overlap:",
        len(final_overlap)
    )

    # --------------------------------
    # Create text
    # --------------------------------

    training[
        "text"
    ] = training.apply(
        lambda row: create_email_text(
            row["subject"],
            row["body"],
        ),
        axis=1,
    )

    nazario_dev[
        "text"
    ] = nazario_dev.apply(
        lambda row: create_email_text(
            row["subject"],
            row["body"],
        ),
        axis=1,
    )

    X_train = training[
        "text"
    ]

    y_train = training[
        "label"
    ]

    X_dev = nazario_dev[
        "text"
    ]

    y_dev = nazario_dev[
        "label"
    ]

    # --------------------------------
    # Same two-source model
    # --------------------------------

    pipeline = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    max_features=30000,
                    ngram_range=(
                        1,
                        2,
                    ),
                    min_df=2,
                ),
            ),
            (
                "model",
                LogisticRegression(
                    max_iter=1000,
                    random_state=42,
                ),
            ),
        ]
    )

    # --------------------------------
    # Train
    # --------------------------------

    print(
        "\nTraining CEAS + SpamAssassin model..."
    )

    pipeline.fit(
        X_train,
        y_train,
    )

    print(
        "Training complete!"
    )

    # --------------------------------
    # Get phishing scores
    # --------------------------------

    probabilities = pipeline.predict_proba(
        X_dev
    )

    model = pipeline.named_steps[
        "model"
    ]

    phishing_index = list(
        model.classes_
    ).index(
        1
    )

    phishing_scores = probabilities[
        :,
        phishing_index,
    ]

    # --------------------------------
    # Evaluate thresholds
    # --------------------------------

    results = []

    print(
        "\nThreshold Results"
    )

    print(
        "================="
    )

    print(
        (
            f"{'Threshold':<10}"
            f"{'Accuracy':<12}"
            f"{'Precision':<12}"
            f"{'Recall':<12}"
            f"{'F1':<12}"
            f"{'FP':<8}"
            f"{'FN':<8}"
        )
    )

    print(
        "-" * 74
    )

    for threshold in THRESHOLDS:
        result = evaluate_threshold(
            y_true=y_dev,
            phishing_scores=phishing_scores,
            threshold=threshold,
        )

        results.append(
            result
        )

        print(
            f"{threshold:<10.2f}"
            f"{result['accuracy'] * 100:<12.2f}"
            f"{result['precision'] * 100:<12.2f}"
            f"{result['recall'] * 100:<12.2f}"
            f"{result['f1'] * 100:<12.2f}"
            f"{result['fp']:<8}"
            f"{result['fn']:<8}"
        )

    # --------------------------------
    # Select best F1 threshold
    # --------------------------------

    best_result = max(
        results,
        key=lambda item: item["f1"],
    )

    print(
        "\nBest Development Threshold"
    )

    print(
        "=========================="
    )

    print(
        "Threshold:",
        f"{best_result['threshold']:.2f}"
    )

    print(
        "Accuracy:",
        f"{best_result['accuracy'] * 100:.2f}%"
    )

    print(
        "Precision:",
        f"{best_result['precision'] * 100:.2f}%"
    )

    print(
        "Recall:",
        f"{best_result['recall'] * 100:.2f}%"
    )

    print(
        "F1-score:",
        f"{best_result['f1'] * 100:.2f}%"
    )

    print(
        "\nConfusion Matrix"
    )

    print(
        "----------------"
    )

    print(
        "True negatives:",
        best_result["tn"]
    )

    print(
        "False positives:",
        best_result["fp"]
    )

    print(
        "False negatives:",
        best_result["fn"]
    )

    print(
        "True positives:",
        best_result["tp"]
    )


if __name__ == "__main__":
    main()