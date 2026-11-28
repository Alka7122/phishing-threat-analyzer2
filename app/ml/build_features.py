import pandas as pd

from app.ml.feature_extractor import (
    extract_features,
)


INPUT_PATH = "data/cleaned_urls.csv"
OUTPUT_PATH = "data/url_features.csv"


def main():
    df = pd.read_csv(INPUT_PATH)

    print(
        "Extracting features from",
        len(df),
        "URLs..."
    )

    features = df["URL"].apply(
        extract_features
    )

    feature_df = pd.DataFrame(
        features.tolist()
    )

    # Add the correct answer
    feature_df["label"] = df[
        "label"
    ].values

    print("\nFeature dataset:")
    print(feature_df.head())

    print(
        "\nRows:",
        len(feature_df)
    )

    print(
        "Columns:",
        len(feature_df.columns)
    )

    feature_df.to_csv(
        OUTPUT_PATH,
        index=False
    )

    print(
        f"\nSaved features to {OUTPUT_PATH}"
    )


if __name__ == "__main__":
    main()
    