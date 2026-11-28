import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from app.ml.feature_extractor import (
    MODEL_FEATURES,
)


DATASET_PATH = "data/url_features.csv"


def evaluate_model(
    name,
    model,
    X_test,
    y_test,
):
    y_pred = model.predict(
        X_test
    )

    accuracy = accuracy_score(
        y_test,
        y_pred,
    )

    precision = precision_score(
        y_test,
        y_pred,
        zero_division=0,
    )

    recall = recall_score(
        y_test,
        y_pred,
        zero_division=0,
    )

    f1 = f1_score(
        y_test,
        y_pred,
        zero_division=0,
    )

    tn, fp, fn, tp = confusion_matrix(
        y_test,
        y_pred,
        labels=[0, 1],
    ).ravel()

    print(f"\n{name}")
    print("-" * len(name))

    print(
        f"Accuracy:  "
        f"{accuracy * 100:.2f}%"
    )

    print(
        f"Precision: "
        f"{precision * 100:.2f}%"
    )

    print(
        f"Recall:    "
        f"{recall * 100:.2f}%"
    )

    print(
        f"F1-score:  "
        f"{f1 * 100:.2f}%"
    )

    print("\nConfusion Matrix")
    print("----------------")
    print("True Negatives: ", tn)
    print("False Positives:", fp)
    print("False Negatives:", fn)
    print("True Positives: ", tp)

    return {
        "model": name,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "false_positives": fp,
        "false_negatives": fn,
    }


def main():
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

    if "label" not in df.columns:
        raise ValueError(
            "Dataset must contain a 'label' column."
        )

    X = df.drop(
        columns=["label"]
    )

    # Original dataset:
    # 0 = phishing
    # 1 = legitimate
    #
    # Model target:
    # 1 = phishing
    # 0 = legitimate
    y = (
        df["label"] == 0
    ).astype(int)

    print("\nHTTPS vs target")
    print("----------------")

    https_comparison = pd.crosstab(
        X["uses_https"],
        y,
        normalize="index",
    ) * 100

    print(
        https_comparison
    )

    print("\nTarget meaning:")
    print("0 = legitimate")
    print("1 = phishing")

    X_train, X_test, y_train, y_test = (
        train_test_split(
            X,
            y,
            test_size=0.20,
            random_state=42,
            stratify=y,
        )
    )

    print(
        "\nTraining samples:",
        len(X_train)
    )

    print(
        "Test samples:",
        len(X_test)
    )

    # --------------------------------
    # Experimental feature sets
    # --------------------------------

    X_train_no_https = X_train.drop(
        columns=["uses_https"]
    )

    X_test_no_https = X_test.drop(
        columns=["uses_https"]
    )

    # Use the central MODEL_FEATURES definition
    # instead of duplicating the feature list here.
    X_train_candidate = X_train[
        MODEL_FEATURES
    ]

    X_test_candidate = X_test[
        MODEL_FEATURES
    ]

    # --------------------------------
    # Logistic Regression
    # All features - diagnostic baseline
    # --------------------------------

    logistic_model = Pipeline([
        (
            "scaler",
            StandardScaler(),
        ),
        (
            "classifier",
            LogisticRegression(
                max_iter=1000,
                random_state=42,
            ),
        ),
    ])

    print(
        "\nTraining Logistic Regression..."
    )

    logistic_model.fit(
        X_train,
        y_train,
    )

    print(
        "Logistic Regression complete!"
    )

    # --------------------------------
    # Random Forest
    # All features - diagnostic baseline
    # --------------------------------

    random_forest_model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1,
    )

    print(
        "\nTraining Random Forest..."
    )

    random_forest_model.fit(
        X_train,
        y_train,
    )

    print(
        "Random Forest complete!"
    )

    # --------------------------------
    # Random Forest without HTTPS
    # --------------------------------

    random_forest_no_https = (
        RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            n_jobs=-1,
        )
    )

    print(
        "\nTraining Random Forest "
        "without HTTPS..."
    )

    random_forest_no_https.fit(
        X_train_no_https,
        y_train,
    )

    print(
        "Random Forest without HTTPS complete!"
    )

    # --------------------------------
    # Bias-reduced Random Forest
    # --------------------------------

    candidate_model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1,
    )

    print(
        "\nTraining bias-reduced "
        "Random Forest..."
    )

    candidate_model.fit(
        X_train_candidate,
        y_train,
    )

    print(
        "Bias-reduced Random Forest complete!"
    )

    # --------------------------------
    # Evaluation
    # --------------------------------

    logistic_results = evaluate_model(
        "Logistic Regression",
        logistic_model,
        X_test,
        y_test,
    )

    forest_results = evaluate_model(
        "Random Forest",
        random_forest_model,
        X_test,
        y_test,
    )

    no_https_results = evaluate_model(
        "Random Forest without HTTPS",
        random_forest_no_https,
        X_test_no_https,
        y_test,
    )

    candidate_results = evaluate_model(
        "Bias-Reduced Random Forest",
        candidate_model,
        X_test_candidate,
        y_test,
    )

    comparison = pd.DataFrame([
        logistic_results,
        forest_results,
        no_https_results,
        candidate_results,
    ])

    comparison = comparison.sort_values(
        by="f1",
        ascending=False,
    )

    display_comparison = comparison.copy()

    for column in [
        "accuracy",
        "precision",
        "recall",
        "f1",
    ]:
        display_comparison[column] = (
            display_comparison[column]
            * 100
        ).round(2)

    print("\nModel Comparison")
    print("----------------")

    print(
        display_comparison.to_string(
            index=False
        )
    )

    highest_f1_model = (
        comparison.iloc[0]
    )

    print(
        "\nHighest Test-Set F1"
    )
    print(
        "-------------------"
    )

    print(
        f"{highest_f1_model['model']} "
        f"with F1-score: "
        f"{highest_f1_model['f1'] * 100:.2f}%"
    )

    print(
        "\nImportant:"
    )
    print(
        "The highest-scoring all-feature models "
        "still use known dataset-biased features."
    )

    print(
        "\nBias-Reduced Candidate"
    )
    print(
        "----------------------"
    )
    print(
        "Random Forest using MODEL_FEATURES"
    )

    # --------------------------------
    # All-feature Random Forest
    # importance
    # --------------------------------

    importances = pd.Series(
        random_forest_model.feature_importances_,
        index=X.columns,
    ).sort_values(
        ascending=False
    )

    print(
        "\nRandom Forest Feature Importance"
    )
    print(
        "--------------------------------"
    )

    for feature, importance in importances.items():
        print(
            f"{feature:<30}"
            f"{importance * 100:.2f}%"
        )

    # --------------------------------
    # Candidate feature importance
    # --------------------------------

    candidate_importances = pd.Series(
        candidate_model.feature_importances_,
        index=MODEL_FEATURES,
    ).sort_values(
        ascending=False
    )

    print(
        "\nBias-Reduced Random Forest "
        "Feature Importance"
    )
    print(
        "--------------------------------"
    )

    for (
        feature,
        importance,
    ) in candidate_importances.items():
        print(
            f"{feature:<30}"
            f"{importance * 100:.2f}%"
        )


if __name__ == "__main__":
    main()