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

from sklearn.model_selection import (
    train_test_split,
)

from sklearn.pipeline import (
    Pipeline,
)


PROJECT_ROOT = Path(
    __file__
).resolve().parents[2]

DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "email"
    / "CEAS_08_clean.csv"
)


def create_email_text(
    subject,
    body,
):
    """
    Combine subject and body into one text
    representation for the ML model.
    """

    return (
        str(subject)
        + " "
        + str(body)
    ).strip()


def print_sanity_prediction(
    pipeline,
    name,
    subject,
    body,
    expected,
):
    """
    Run one manual sanity-test email through
    the trained model and print the result.
    """

    text = create_email_text(
        subject,
        body,
    )

    prediction = pipeline.predict(
        [text]
    )[0]

    probabilities = pipeline.predict_proba(
        [text]
    )[0]

    class_labels = (
        pipeline.named_steps[
            "model"
        ].classes_
    )

    phishing_index = list(
        class_labels
    ).index(
        1
    )

    phishing_score = probabilities[
        phishing_index
    ]

    predicted_label = (
        "Phishing"
        if prediction == 1
        else "Legitimate"
    )

    print(
        f"\n{name}"
    )

    print(
        "-" * len(name)
    )

    print(
        "Expected:",
        expected
    )

    print(
        "Predicted:",
        predicted_label
    )

    print(
        "ML phishing score:",
        f"{phishing_score * 100:.2f}%"
    )

    print(
        "Subject:",
        subject
    )


def print_error_examples(
    title,
    examples,
):
    """
    Print selected model errors for inspection.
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


def main():
    # --------------------------------
    # Load cleaned dataset
    # --------------------------------

    df = pd.read_csv(
        DATASET_PATH
    )

    print(
        "Email dataset loaded!"
    )

    print(
        "Rows:",
        len(df)
    )

    # --------------------------------
    # Prepare text
    # --------------------------------

    df["subject"] = (
        df["subject"]
        .fillna("")
    )

    df["body"] = (
        df["body"]
        .fillna("")
    )

    df["text"] = df.apply(
        lambda row: create_email_text(
            row["subject"],
            row["body"],
        ),
        axis=1,
    )

    X = df["text"]
    y = df["label"]

    # --------------------------------
    # Train/test split
    # --------------------------------

    (
        X_train,
        X_test,
        y_train,
        y_test,
    ) = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    print(
        "\nTraining rows:",
        len(X_train)
    )

    print(
        "Test rows:",
        len(X_test)
    )

    # --------------------------------
    # Create ML pipeline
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
    # Train model
    # --------------------------------

    print(
        "\nTraining Logistic Regression..."
    )

    pipeline.fit(
        X_train,
        y_train,
    )

    print(
        "Training complete!"
    )

    # --------------------------------
    # Inspect learned text features
    # --------------------------------

    vectorizer = pipeline.named_steps[
        "tfidf"
    ]

    model = pipeline.named_steps[
        "model"
    ]

    feature_names = (
        vectorizer
        .get_feature_names_out()
    )

    coefficients = (
        model.coef_[0]
    )

    feature_weights = list(
        zip(
            feature_names,
            coefficients,
        )
    )

    phishing_features = sorted(
        feature_weights,
        key=lambda item: item[1],
        reverse=True,
    )[:20]

    legitimate_features = sorted(
        feature_weights,
        key=lambda item: item[1],
    )[:20]

    print(
        "\nTop phishing-associated features"
    )

    print(
        "--------------------------------"
    )

    for feature, weight in phishing_features:
        print(
            f"{feature:<30} {weight:.4f}"
        )

    print(
        "\nTop legitimate-associated features"
    )

    print(
        "----------------------------------"
    )

    for feature, weight in legitimate_features:
        print(
            f"{feature:<30} {weight:.4f}"
        )

    # --------------------------------
    # Test-set predictions
    # --------------------------------

    predictions = pipeline.predict(
        X_test
    )

    probabilities = pipeline.predict_proba(
        X_test
    )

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
        y_test,
        predictions,
    )

    precision = precision_score(
        y_test,
        predictions,
    )

    recall = recall_score(
        y_test,
        predictions,
    )

    f1 = f1_score(
        y_test,
        predictions,
    )

    matrix = confusion_matrix(
        y_test,
        predictions,
    )

    tn, fp, fn, tp = (
        matrix.ravel()
    )

    print(
        "\nEmail ML Baseline Results"
    )

    print(
        "-------------------------"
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
    # Create error-analysis table
    # --------------------------------

    test_results = pd.DataFrame(
        {
            "subject":
                df.loc[
                    X_test.index,
                    "subject",
                ].values,

            "actual":
                y_test.values,

            "predicted":
                predictions,

            "phishing_score":
                phishing_scores,
        }
    )

    # --------------------------------
    # False positives
    #
    # Legitimate email predicted
    # as phishing.
    # --------------------------------

    false_positives = (
        test_results[
            (
                test_results[
                    "actual"
                ]
                == 0
            )
            & (
                test_results[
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
    # Phishing email predicted
    # as legitimate.
    # --------------------------------

    false_negatives = (
        test_results[
            (
                test_results[
                    "actual"
                ]
                == 1
            )
            & (
                test_results[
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

    print(
        "\nModel Error Analysis"
    )

    print(
        "===================="
    )

    print_error_examples(
        title=(
            "Most confident false positives"
        ),
        examples=false_positives,
    )

    print_error_examples(
        title=(
            "Most confident false negatives"
        ),
        examples=false_negatives,
    )

    # --------------------------------
    # Manual external sanity tests
    # --------------------------------

    print(
        "\nManual Sanity Tests"
    )

    print(
        "==================="
    )

    print_sanity_prediction(
        pipeline=pipeline,
        name="Normal work email",
        subject=(
            "Project meeting tomorrow"
        ),
        body=(
            "Hi Sarah, the project meeting "
            "is tomorrow at 10 AM. "
            "Please bring the latest notes."
        ),
        expected="Legitimate",
    )

    print_sanity_prediction(
        pipeline=pipeline,
        name="Normal technical email",
        subject=(
            "Python application update"
        ),
        body=(
            "Hi team, the Python service has "
            "been updated in the development "
            "environment. Please review the "
            "changes when you have time."
        ),
        expected="Legitimate",
    )

    print_sanity_prediction(
        pipeline=pipeline,
        name="Urgent credential request",
        subject=(
            "Urgent account verification"
        ),
        body=(
            "Your account requires immediate "
            "verification. Please login now "
            "and confirm your password."
        ),
        expected="Phishing",
    )

    print_sanity_prediction(
        pipeline=pipeline,
        name="Account suspension threat",
        subject=(
            "Your account has been suspended"
        ),
        body=(
            "Your account has been suspended. "
            "You must verify your account "
            "immediately to restore access."
        ),
        expected="Phishing",
    )

    print_sanity_prediction(
        pipeline=pipeline,
        name=(
            "Legitimate password reset notice"
        ),
        subject=(
            "Password reset confirmation"
        ),
        body=(
            "Your password was successfully "
            "changed. If you requested this "
            "change, no further action is needed."
        ),
        expected="Legitimate",
    )

    print_sanity_prediction(
        pipeline=pipeline,
        name="Normal invoice email",
        subject=(
            "Invoice for October"
        ),
        body=(
            "Hi, attached is the invoice for "
            "October. Please let me know if "
            "you have any questions."
        ),
        expected="Legitimate",
    )


if __name__ == "__main__":
    main()