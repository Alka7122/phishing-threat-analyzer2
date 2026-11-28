import pandas as pd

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


DATASET_PATH = "data/url_features.csv"


def main():
    # Load dataset
    df = pd.read_csv(DATASET_PATH)

    print("Dataset loaded successfully!")
    print("Rows:", len(df))
    print("Columns:", len(df.columns))

    # Features
    X = df.drop(columns=["label"])

    # Original dataset:
    # 0 = phishing
    # 1 = legitimate
    #
    # Model target:
    # 1 = phishing
    # 0 = legitimate
    y = (df["label"] == 0).astype(int)

    # Split into training and test data
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    print("\nTraining samples:", len(X_train))
    print("Test samples:", len(X_test))

    print("\nTraining distribution:")
    print(y_train.value_counts(normalize=True))

    print("\nTest distribution:")
    print(y_test.value_counts(normalize=True))

    # Build pipeline:
    # 1. Scale features
    # 2. Train Logistic Regression
    model = Pipeline([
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

    # Train model
    print("\nTraining model...")

    model.fit(
        X_train,
        y_train,
    )

    print("Training complete!")

    # Make predictions
    print("\nMaking predictions...")

    y_pred = model.predict(
        X_test
    )

    print("Predictions complete!")

    # Calculate evaluation metrics
    accuracy = accuracy_score(
        y_test,
        y_pred,
    )

    precision = precision_score(
        y_test,
        y_pred,
    )

    recall = recall_score(
        y_test,
        y_pred,
    )

    f1 = f1_score(
        y_test,
        y_pred,
    )

    # Display model performance
    print("\nModel Evaluation")
    print("----------------")
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1:.4f}")

    print("\nModel Evaluation (%)")
    print("--------------------")
    print(f"Accuracy:  {accuracy * 100:.2f}%")
    print(f"Precision: {precision * 100:.2f}%")
    print(f"Recall:    {recall * 100:.2f}%")
    print(f"F1-score:  {f1 * 100:.2f}%")

    # Confusion matrix
    cm = confusion_matrix(
        y_test,
        y_pred,
    )

    tn, fp, fn, tp = cm.ravel()

    print("\nConfusion Matrix")
    print("----------------")
    print("True Negatives: ", tn)
    print("False Positives:", fp)
    print("False Negatives:", fn)
    print("True Positives: ", tp)

    print("\nMeaning")
    print("-------")
    print("TN = legitimate URL correctly classified")
    print("FP = legitimate URL incorrectly classified as phishing")
    print("FN = phishing URL incorrectly classified as legitimate")
    print("TP = phishing URL correctly detected")


if __name__ == "__main__":
    main()