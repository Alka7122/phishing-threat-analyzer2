import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

from app.ml.feature_extractor import (
    MODEL_FEATURES,
)


DATASET_PATH = "data/url_features.csv"

THRESHOLDS = [
    0.50,
    0.45,
    0.40,
    0.35,
    0.30,
    0.25,
    0.20,
    0.15,
    0.10,
]


def evaluate_threshold(
    y_true,
    phishing_scores,
    threshold,
):
    predictions = (
        phishing_scores >= threshold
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

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1],
    ).ravel()

    return {
        "threshold": threshold,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "true_negatives": tn,
        "false_positives": fp,
        "false_negatives": fn,
        "true_positives": tp,
    }


def get_phishing_scores(
    model,
    X,
):
    probabilities = model.predict_proba(
        X
    )

    phishing_class_index = list(
        model.classes_
    ).index(1)

    return probabilities[
        :,
        phishing_class_index,
    ]


def print_result(
    title,
    result,
):
    print(
        f"\n{title}"
    )
    print(
        "-" * len(title)
    )

    print(
        "Threshold:",
        f"{result['threshold']:.2f}"
    )

    print(
        "Accuracy:",
        f"{result['accuracy'] * 100:.2f}%"
    )

    print(
        "Precision:",
        f"{result['precision'] * 100:.2f}%"
    )

    print(
        "Recall:",
        f"{result['recall'] * 100:.2f}%"
    )

    print(
        "F1-score:",
        f"{result['f1'] * 100:.2f}%"
    )

    print("\nConfusion Matrix")
    print("----------------")

    print(
        "True Negatives:",
        result["true_negatives"]
    )

    print(
        "False Positives:",
        result["false_positives"]
    )

    print(
        "False Negatives:",
        result["false_negatives"]
    )

    print(
        "True Positives:",
        result["true_positives"]
    )


def main():
    # --------------------------------
    # Load feature dataset
    # --------------------------------

    df = pd.read_csv(
        DATASET_PATH
    )

    print(
        "Dataset loaded successfully!"
    )

    print(
        "Rows:",
        len(df)
    )

    print(
        "Columns:",
        len(df.columns)
    )

    # --------------------------------
    # Bias-reduced features
    # --------------------------------

    X = df[
        MODEL_FEATURES
    ]

    # Original dataset:
    # 0 = phishing
    # 1 = legitimate
    #
    # Internal target:
    # 1 = phishing
    # 0 = legitimate
    y = (
        df["label"] == 0
    ).astype(int)

    print(
        "\nML features:",
        len(MODEL_FEATURES)
    )

    print("\nTarget meaning:")
    print("0 = legitimate")
    print("1 = phishing")

    # --------------------------------
    # 60 / 20 / 20 split
    # --------------------------------

    (
        X_development,
        X_test,
        y_development,
        y_test,
    ) = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    (
        X_train,
        X_validation,
        y_train,
        y_validation,
    ) = train_test_split(
        X_development,
        y_development,
        test_size=0.25,
        random_state=42,
        stratify=y_development,
    )

    print("\nDataset Split")
    print("-------------")

    print(
        "Training samples:",
        len(X_train)
    )

    print(
        "Validation samples:",
        len(X_validation)
    )

    print(
        "Test samples:",
        len(X_test)
    )

    # --------------------------------
    # Train candidate model
    # --------------------------------

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1,
    )

    print(
        "\nTraining bias-reduced "
        "Random Forest..."
    )

    model.fit(
        X_train,
        y_train,
    )

    print(
        "Training complete!"
    )

    # --------------------------------
    # Validation threshold selection
    # --------------------------------

    validation_scores = (
        get_phishing_scores(
            model,
            X_validation,
        )
    )

    print(
        "\nValidation Threshold Comparison"
    )

    print(
        "-------------------------------"
    )

    results = []

    for threshold in THRESHOLDS:
        result = evaluate_threshold(
            y_validation,
            validation_scores,
            threshold,
        )

        results.append(
            result
        )

    results_df = pd.DataFrame(
        results
    )

    display_df = results_df.copy()

    for column in [
        "accuracy",
        "precision",
        "recall",
        "f1",
    ]:
        display_df[column] = (
            display_df[column]
            * 100
        ).round(2)

    print(
        display_df[
            [
                "threshold",
                "accuracy",
                "precision",
                "recall",
                "f1",
                "false_positives",
                "false_negatives",
            ]
        ].to_string(
            index=False
        )
    )

    # --------------------------------
    # Select threshold using validation
    # --------------------------------

    best_index = (
        results_df["f1"].idxmax()
    )

    best_validation_result = (
        results_df.loc[
            best_index
        ]
    )

    selected_threshold = float(
        best_validation_result[
            "threshold"
        ]
    )

    print_result(
        "Selected Validation Threshold",
        best_validation_result,
    )

    # --------------------------------
    # Final test evaluation
    # --------------------------------
    #
    # IMPORTANT:
    # The threshold was selected without
    # looking at these test predictions.
    #
    # However, this project's test split
    # was used in earlier experiments, so
    # it is not a completely untouched
    # external test set.
    # --------------------------------

    test_scores = get_phishing_scores(
        model,
        X_test,
    )

    test_result = evaluate_threshold(
        y_test,
        test_scores,
        selected_threshold,
    )

    print_result(
        "Test Result Using Selected Threshold",
        test_result,
    )

    # --------------------------------
    # Methodology note
    # --------------------------------

    print("\nMethodology Note")
    print("----------------")

    print(
        "The decision threshold was selected "
        "using validation F1 only."
    )

    print(
        "Only the selected threshold was then "
        "evaluated on the test split."
    )

    print(
        "The test split was used during earlier "
        "project experiments, so it should not "
        "be described as a completely untouched "
        "final test set."
    )


if __name__ == "__main__":
    main()