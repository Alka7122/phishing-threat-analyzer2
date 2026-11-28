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


# Previous CEAS-only external result.
BASELINE_ACCURACY = 0.5690
BASELINE_PRECISION = 0.8563
BASELINE_RECALL = 0.2781
BASELINE_F1 = 0.4199


def prepare_dataset(
    df,
):
    """
    Normalize subject and body text.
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


def check_duplicate_conflicts(
    df,
    dataset_name,
):
    """
    Verify that identical subject/body emails
    do not have different labels.
    """

    duplicate_rows = df[
        df.duplicated(
            subset=[
                "subject",
                "body",
            ],
            keep=False,
        )
    ]

    conflicting_groups = (
        duplicate_rows
        .groupby(
            [
                "subject",
                "body",
            ]
        )["label"]
        .nunique()
    )

    conflict_count = (
        conflicting_groups > 1
    ).sum()

    print(
        f"{dataset_name} duplicate "
        f"label conflicts:",
        conflict_count,
    )

    if conflict_count > 0:
        raise ValueError(
            f"{dataset_name} contains "
            "duplicate emails with "
            "conflicting labels."
        )


def main():
    # --------------------------------
    # Load datasets
    # --------------------------------

    ceas = pd.read_csv(
        CEAS_PATH
    )

    spamassassin = pd.read_csv(
        SPAMASSASSIN_PATH
    )

    nazario = pd.read_csv(
        NAZARIO_PATH
    )

    ceas = prepare_dataset(
        ceas
    )

    spamassassin = prepare_dataset(
        spamassassin
    )

    nazario = prepare_dataset(
        nazario
    )

    print(
        "Original dataset sizes"
    )

    print(
        "----------------------"
    )

    print(
        "CEAS:",
        len(ceas)
    )

    print(
        "SpamAssassin:",
        len(spamassassin)
    )

    print(
        "Nazario:",
        len(nazario)
    )

    # --------------------------------
    # Verify duplicate labels
    # --------------------------------

    check_duplicate_conflicts(
        ceas,
        "CEAS",
    )

    check_duplicate_conflicts(
        spamassassin,
        "SpamAssassin",
    )

    check_duplicate_conflicts(
        nazario,
        "Nazario",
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
    # Build clean Nazario
    # external evaluation set
    #
    # First remove anything already
    # present in CEAS.
    # --------------------------------

    ceas_keys = ceas[
        [
            "subject",
            "body",
        ]
    ].drop_duplicates()

    nazario_external = (
        nazario.merge(
            ceas_keys,
            on=[
                "subject",
                "body",
            ],
            how="left",
            indicator=True,
        )
    )

    ceas_nazario_overlap = (
        nazario_external[
            "_merge"
        ]
        == "both"
    ).sum()

    nazario_external = (
        nazario_external[
            nazario_external[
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
    # Remove SpamAssassin emails
    # that occur in either CEAS or
    # the Nazario evaluation set.
    # --------------------------------

    blocked_keys = pd.concat(
        [
            ceas[
                [
                    "subject",
                    "body",
                ]
            ],
            nazario_external[
                [
                    "subject",
                    "body",
                ]
            ],
        ],
        ignore_index=True,
    ).drop_duplicates()

    spam_filtered = (
        spamassassin.merge(
            blocked_keys,
            on=[
                "subject",
                "body",
            ],
            how="left",
            indicator=True,
        )
    )

    blocked_spam_count = (
        spam_filtered[
            "_merge"
        ]
        == "both"
    ).sum()

    spam_filtered = (
        spam_filtered[
            spam_filtered[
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
    # Combine training sources
    # --------------------------------

    ceas_training = ceas[
        [
            "subject",
            "body",
            "label",
        ]
    ].copy()

    ceas_training[
        "source"
    ] = "CEAS"

    spam_training = (
        spam_filtered[
            [
                "subject",
                "body",
                "label",
            ]
        ].copy()
    )

    spam_training[
        "source"
    ] = "SpamAssassin"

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
        nazario_external[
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

    if len(
        final_overlap
    ) != 0:
        raise ValueError(
            "Training data overlaps with "
            "Nazario external evaluation data."
        )

    # --------------------------------
    # Print prepared data information
    # --------------------------------

    print(
        "\nPrepared datasets"
    )

    print(
        "-----------------"
    )

    print(
        "CEAS/Nazario overlap removed:",
        ceas_nazario_overlap
    )

    print(
        "SpamAssassin rows blocked "
        "by CEAS or Nazario:",
        blocked_spam_count
    )

    print(
        "CEAS training rows:",
        len(ceas_training)
    )

    print(
        "Usable SpamAssassin rows:",
        len(spam_training)
    )

    print(
        "Combined training rows:",
        len(training)
    )

    print(
        "Nazario external rows:",
        len(nazario_external)
    )

    print(
        "Final training/external overlap:",
        len(final_overlap)
    )

    print(
        "\nCombined training label counts:"
    )

    print(
        training[
            "label"
        ]
        .value_counts()
        .sort_index()
    )

    print(
        "\nTraining rows by source:"
    )

    print(
        training[
            "source"
        ]
        .value_counts()
    )

    # --------------------------------
    # Create ML text
    # --------------------------------

    training["text"] = training.apply(
        lambda row: create_email_text(
            row["subject"],
            row["body"],
        ),
        axis=1,
    )

    nazario_external[
        "text"
    ] = nazario_external.apply(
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

    X_external = nazario_external[
        "text"
    ]

    y_external = nazario_external[
        "label"
    ]

    # --------------------------------
    # Create same model as baseline
    #
    # Keeping the algorithm unchanged
    # means we are testing whether
    # training-data diversity itself
    # improves generalization.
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
    # Train combined model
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
    # Predict Nazario
    # --------------------------------

    predictions = pipeline.predict(
        X_external
    )

    # --------------------------------
    # Metrics
    # --------------------------------

    accuracy = accuracy_score(
        y_external,
        predictions,
    )

    precision = precision_score(
        y_external,
        predictions,
    )

    recall = recall_score(
        y_external,
        predictions,
    )

    f1 = f1_score(
        y_external,
        predictions,
    )

    matrix = confusion_matrix(
        y_external,
        predictions,
        labels=[
            0,
            1,
        ],
    )

    tn, fp, fn, tp = (
        matrix.ravel()
    )

    # --------------------------------
    # Results
    # --------------------------------

    print(
        "\nMulti-Source External Evaluation"
    )

    print(
        "================================"
    )

    print(
        f"Accuracy:  {accuracy * 100:.2f}%"
    )

    print(
        f"Precision: {precision * 100:.2f}%"
    )

    print(
        f"Recall:    {recall * 100:.2f}%"
    )

    print(
        f"F1-score:  {f1 * 100:.2f}%"
    )

    print(
        "\nConfusion Matrix"
    )

    print(
        "----------------"
    )

    print(
        "True negatives:",
        tn
    )

    print(
        "False positives:",
        fp
    )

    print(
        "False negatives:",
        fn
    )

    print(
        "True positives:",
        tp
    )

    # --------------------------------
    # Compare against CEAS-only model
    # --------------------------------

    print(
        "\nComparison with CEAS-only model"
    )

    print(
        "==============================="
    )

    print(
        "CEAS-only:"
    )

    print(
        f"  Accuracy:  "
        f"{BASELINE_ACCURACY * 100:.2f}%"
    )

    print(
        f"  Precision: "
        f"{BASELINE_PRECISION * 100:.2f}%"
    )

    print(
        f"  Recall:    "
        f"{BASELINE_RECALL * 100:.2f}%"
    )

    print(
        f"  F1-score:  "
        f"{BASELINE_F1 * 100:.2f}%"
    )

    print(
        "\nCEAS + SpamAssassin:"
    )

    print(
        f"  Accuracy:  "
        f"{accuracy * 100:.2f}%"
    )

    print(
        f"  Precision: "
        f"{precision * 100:.2f}%"
    )

    print(
        f"  Recall:    "
        f"{recall * 100:.2f}%"
    )

    print(
        f"  F1-score:  "
        f"{f1 * 100:.2f}%"
    )

    print(
        "\nChange:"
    )

    print(
        f"  Accuracy:  "
        f"{(accuracy - BASELINE_ACCURACY) * 100:+.2f} "
        "percentage points"
    )

    print(
        f"  Precision: "
        f"{(precision - BASELINE_PRECISION) * 100:+.2f} "
        "percentage points"
    )

    print(
        f"  Recall:    "
        f"{(recall - BASELINE_RECALL) * 100:+.2f} "
        "percentage points"
    )

    print(
        f"  F1-score:  "
        f"{(f1 - BASELINE_F1) * 100:+.2f} "
        "percentage points"
    )


if __name__ == "__main__":
    main()