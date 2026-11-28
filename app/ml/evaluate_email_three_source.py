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

LING_PATH = (
    PROJECT_ROOT
    / "data"
    / "email"
    / "Ling.csv"
)

NAZARIO_PATH = (
    PROJECT_ROOT
    / "data"
    / "email"
    / "Nazario_5.csv"
)


# Previous development results.
CEAS_ONLY = {
    "accuracy": 0.5690,
    "precision": 0.8563,
    "recall": 0.2781,
    "f1": 0.4199,
}

CEAS_SPAM = {
    "accuracy": 0.6483,
    "precision": 0.8881,
    "recall": 0.4265,
    "f1": 0.5762,
}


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


def check_duplicate_conflicts(
    df,
    dataset_name,
):
    """
    Check whether identical emails have
    conflicting labels.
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
            "conflicting duplicate labels."
        )


def remove_blocked_rows(
    df,
    blocked_keys,
):
    """
    Remove emails whose subject/body already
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

    blocked_count = (
        result["_merge"]
        == "both"
    ).sum()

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

    return (
        result,
        blocked_count,
    )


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

    ling = prepare_dataset(
        pd.read_csv(
            LING_PATH
        )
    )

    nazario = prepare_dataset(
        pd.read_csv(
            NAZARIO_PATH
        )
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
        "Ling:",
        len(ling)
    )

    print(
        "Nazario:",
        len(nazario)
    )

    # --------------------------------
    # Check duplicate-label conflicts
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
        ling,
        "Ling",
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

    ling = (
        ling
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
    # Remove CEAS overlap.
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

    ceas_nazario_overlap = (
        nazario_dev[
            "_merge"
        ]
        == "both"
    ).sum()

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
    # It must not overlap with CEAS
    # or Nazario development data.
    # --------------------------------

    blocked_for_spam = pd.concat(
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

    (
        spam_filtered,
        blocked_spam_count,
    ) = remove_blocked_rows(
        spamassassin,
        blocked_for_spam,
    )

    # --------------------------------
    # Filter Ling
    #
    # Ling must not overlap with:
    # CEAS
    # usable SpamAssassin
    # Nazario development data
    # --------------------------------

    blocked_for_ling = pd.concat(
        [
            ceas[
                [
                    "subject",
                    "body",
                ]
            ],
            spam_filtered[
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

    (
        ling_filtered,
        blocked_ling_count,
    ) = remove_blocked_rows(
        ling,
        blocked_for_ling,
    )

    # --------------------------------
    # Create training datasets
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

    ling_training = (
        ling_filtered[
            [
                "subject",
                "body",
                "label",
            ]
        ].copy()
    )

    ling_training[
        "source"
    ] = "Ling"

    training = pd.concat(
        [
            ceas_training,
            spam_training,
            ling_training,
        ],
        ignore_index=True,
    )

    # --------------------------------
    # Final overlap safety check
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

    if len(
        final_overlap
    ) != 0:
        raise ValueError(
            "Training data overlaps with "
            "Nazario development data."
        )

    # --------------------------------
    # Print prepared dataset info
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
        "SpamAssassin rows blocked:",
        blocked_spam_count
    )

    print(
        "Ling rows blocked:",
        blocked_ling_count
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
        "Ling training rows:",
        len(ling_training)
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
        "Final training/development overlap:",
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
    # Build text representation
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
    # Same ML configuration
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
        "\nTraining three-source model..."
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
        X_dev
    )

    # --------------------------------
    # Metrics
    # --------------------------------

    accuracy = accuracy_score(
        y_dev,
        predictions,
    )

    precision = precision_score(
        y_dev,
        predictions,
    )

    recall = recall_score(
        y_dev,
        predictions,
    )

    f1 = f1_score(
        y_dev,
        predictions,
    )

    matrix = confusion_matrix(
        y_dev,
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
        "\nThree-Source Development Evaluation"
    )

    print(
        "==================================="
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
    # Compare all experiments
    # --------------------------------

    print(
        "\nModel Comparison"
    )

    print(
        "================"
    )

    print(
        "CEAS only:"
    )

    print(
        f"  Accuracy:  "
        f"{CEAS_ONLY['accuracy'] * 100:.2f}%"
    )

    print(
        f"  Precision: "
        f"{CEAS_ONLY['precision'] * 100:.2f}%"
    )

    print(
        f"  Recall:    "
        f"{CEAS_ONLY['recall'] * 100:.2f}%"
    )

    print(
        f"  F1-score:  "
        f"{CEAS_ONLY['f1'] * 100:.2f}%"
    )

    print(
        "\nCEAS + SpamAssassin:"
    )

    print(
        f"  Accuracy:  "
        f"{CEAS_SPAM['accuracy'] * 100:.2f}%"
    )

    print(
        f"  Precision: "
        f"{CEAS_SPAM['precision'] * 100:.2f}%"
    )

    print(
        f"  Recall:    "
        f"{CEAS_SPAM['recall'] * 100:.2f}%"
    )

    print(
        f"  F1-score:  "
        f"{CEAS_SPAM['f1'] * 100:.2f}%"
    )

    print(
        "\nCEAS + SpamAssassin + Ling:"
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
        "\nChange from two-source model:"
    )

    print(
        f"  Accuracy:  "
        f"{(accuracy - CEAS_SPAM['accuracy']) * 100:+.2f} "
        "percentage points"
    )

    print(
        f"  Precision: "
        f"{(precision - CEAS_SPAM['precision']) * 100:+.2f} "
        "percentage points"
    )

    print(
        f"  Recall:    "
        f"{(recall - CEAS_SPAM['recall']) * 100:+.2f} "
        "percentage points"
    )

    print(
        f"  F1-score:  "
        f"{(f1 - CEAS_SPAM['f1']) * 100:+.2f} "
        "percentage points"
    )


if __name__ == "__main__":
    main()