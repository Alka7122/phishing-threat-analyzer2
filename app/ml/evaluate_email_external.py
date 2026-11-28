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

NAZARIO_PATH = (
    PROJECT_ROOT
    / "data"
    / "email"
    / "Nazario_5.csv"
)


def prepare_dataset(df):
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


def create_body_preview(
    body,
    max_length=200,
):
    """
    Create a short readable preview of an
    email body for manual error analysis.
    """

    body = str(
        body
    )

    body = body.replace(
        "\n",
        " "
    )

    body = body.replace(
        "\r",
        " "
    )

    body = " ".join(
        body.split()
    )

    if len(body) > max_length:
        return (
            body[:max_length]
            + "..."
        )

    return body


def print_error_examples(
    title,
    examples,
):
    """
    Print selected external evaluation errors.
    """

    print(
        f"\n{title}"
    )

    print(
        "-" * len(title)
    )

    if examples.empty:
        print(
            "No examples found."
        )
        return

    for number, (
        _,
        row,
    ) in enumerate(
        examples.iterrows(),
        start=1,
    ):
        actual_label = (
            "Phishing"
            if row["actual"] == 1
            else "Legitimate"
        )

        predicted_label = (
            "Phishing"
            if row["predicted"] == 1
            else "Legitimate"
        )

        subject = row[
            "subject"
        ]

        if not subject:
            subject = (
                "[No subject]"
            )

        body_preview = (
            create_body_preview(
                row["body"]
            )
        )

        print(
            f"\nExample {number}"
        )

        print(
            "Subject:",
            subject
        )

        print(
            "Actual:",
            actual_label
        )

        print(
            "Predicted:",
            predicted_label
        )

        print(
            "ML phishing score:",
            f"{row['phishing_score'] * 100:.2f}%"
        )

        print(
            "Body preview:",
            body_preview
        )


def main():
    # --------------------------------
    # Load datasets
    # --------------------------------

    ceas = pd.read_csv(
        CEAS_PATH
    )

    nazario = pd.read_csv(
        NAZARIO_PATH
    )

    ceas = prepare_dataset(
        ceas
    )

    nazario = prepare_dataset(
        nazario
    )

    print(
        "CEAS training rows:",
        len(ceas)
    )

    print(
        "Original Nazario rows:",
        len(nazario)
    )

    # --------------------------------
    # Remove duplicate Nazario emails
    # --------------------------------

    nazario = nazario.drop_duplicates(
        subset=[
            "subject",
            "body",
        ]
    ).copy()

    print(
        "Nazario rows after duplicates:",
        len(nazario)
    )

    # --------------------------------
    # Remove CEAS / Nazario overlap
    # --------------------------------

    ceas_keys = ceas[
        [
            "subject",
            "body",
        ]
    ].drop_duplicates()

    nazario = nazario.merge(
        ceas_keys,
        on=[
            "subject",
            "body",
        ],
        how="left",
        indicator=True,
    )

    overlap_count = (
        nazario["_merge"]
        == "both"
    ).sum()

    print(
        "CEAS/Nazario overlap removed:",
        overlap_count
    )

    nazario = nazario[
        nazario["_merge"]
        == "left_only"
    ].copy()

    nazario = nazario.drop(
        columns=[
            "_merge",
        ]
    )

    print(
        "External evaluation rows:",
        len(nazario)
    )

    # --------------------------------
    # Create text representations
    # --------------------------------

    ceas["text"] = ceas.apply(
        lambda row: create_email_text(
            row["subject"],
            row["body"],
        ),
        axis=1,
    )

    nazario["text"] = nazario.apply(
        lambda row: create_email_text(
            row["subject"],
            row["body"],
        ),
        axis=1,
    )

    X_train = ceas[
        "text"
    ]

    y_train = ceas[
        "label"
    ]

    X_external = nazario[
        "text"
    ]

    y_external = nazario[
        "label"
    ]

    # --------------------------------
    # Create model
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
    # Train only on CEAS
    # --------------------------------

    print(
        "\nTraining model on CEAS..."
    )

    pipeline.fit(
        X_train,
        y_train,
    )

    print(
        "Training complete!"
    )

    # --------------------------------
    # External predictions
    # --------------------------------

    predictions = pipeline.predict(
        X_external
    )

    probabilities = pipeline.predict_proba(
        X_external
    )

    model = pipeline.named_steps[
        "model"
    ]

    class_labels = (
        model.classes_
    )

    phishing_index = list(
        class_labels
    ).index(
        1
    )

    phishing_scores = probabilities[
        :,
        phishing_index,
    ]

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
    # Print evaluation results
    # --------------------------------

    print(
        "\nExternal Nazario Evaluation"
    )

    print(
        "==========================="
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

    print(
        "\nExternal label counts:"
    )

    print(
        y_external
        .value_counts()
        .sort_index()
    )

    # --------------------------------
    # Build error-analysis table
    # --------------------------------

    external_results = pd.DataFrame(
        {
            "subject":
                nazario[
                    "subject"
                ].values,

            "body":
                nazario[
                    "body"
                ].values,

            "actual":
                y_external.values,

            "predicted":
                predictions,

            "phishing_score":
                phishing_scores,
        }
    )

    # --------------------------------
    # False positives
    #
    # Legitimate Nazario emails
    # predicted as phishing.
    # --------------------------------

    false_positives = (
        external_results[
            (
                external_results[
                    "actual"
                ]
                == 0
            )
            & (
                external_results[
                    "predicted"
                ]
                == 1
            )
        ]
        .sort_values(
            "phishing_score",
            ascending=False,
        )
        .head(5)
    )

    # --------------------------------
    # False negatives
    #
    # Phishing Nazario emails
    # predicted as legitimate.
    #
    # We sort ascending to show the
    # phishing emails the model was
    # most confidently wrong about.
    # --------------------------------

    false_negatives = (
        external_results[
            (
                external_results[
                    "actual"
                ]
                == 1
            )
            & (
                external_results[
                    "predicted"
                ]
                == 0
            )
        ]
        .sort_values(
            "phishing_score",
            ascending=True,
        )
        .head(5)
    )

    # --------------------------------
    # Print external errors
    # --------------------------------

    print(
        "\nExternal Error Analysis"
    )

    print(
        "======================="
    )

    print_error_examples(
        title=(
            "Most confident external "
            "false positives"
        ),
        examples=false_positives,
    )

    print_error_examples(
        title=(
            "Most confident external "
            "false negatives"
        ),
        examples=false_negatives,
    )


if __name__ == "__main__":
    main()