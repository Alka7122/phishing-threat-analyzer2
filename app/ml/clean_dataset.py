import pandas as pd


DATASET_PATH = "data/PhiUSIIL_Phishing_URL_Dataset.csv"
OUTPUT_PATH = "data/cleaned_urls.csv"


def main():
    df = pd.read_csv(
        DATASET_PATH,
        usecols=["URL", "label"]
    )

    print("Original rows:", len(df))

    # Remove missing values
    df = df.dropna(subset=["URL", "label"])

    # Clean URL text
    df["URL"] = df["URL"].astype(str).str.strip()

    # Remove empty URLs
    df = df[df["URL"] != ""]

    # Keep only expected labels
    df = df[df["label"].isin([0, 1])]

    # Find URLs that have conflicting labels
    label_counts = df.groupby("URL")["label"].nunique()

    conflicting_urls = label_counts[
        label_counts > 1
    ].index

    print(
        "URLs with conflicting labels:",
        len(conflicting_urls)
    )

    # Remove conflicting examples
    df = df[
        ~df["URL"].isin(conflicting_urls)
    ]

    # Remove duplicate URLs
    df = df.drop_duplicates(
        subset=["URL"],
        keep="first"
    )

    # Make label an integer
    df["label"] = df["label"].astype(int)

    print("Cleaned rows:", len(df))

    print("\nLabel distribution:")
    print(df["label"].value_counts())

    df.to_csv(
        OUTPUT_PATH,
        index=False
    )

    print(
        f"\nCleaned dataset saved to {OUTPUT_PATH}"
    )


if __name__ == "__main__":
    main()