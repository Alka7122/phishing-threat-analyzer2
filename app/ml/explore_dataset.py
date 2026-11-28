import pandas as pd


DATASET_PATH = "data/PhiUSIIL_Phishing_URL_Dataset.csv"


def main():
    df = pd.read_csv(DATASET_PATH)

    print("Dataset loaded successfully!")
    print("Rows:", len(df))
    print("Columns:", len(df.columns))

    print("\nColumns:")
    print(df.columns.tolist())

    print("\nURL and label examples:")
    print(df[["URL", "label"]].head(10))

    print("\nLabel distribution:")
    print(df["label"].value_counts())

    print("\nLabel percentages:")
    print(df["label"].value_counts(normalize=True) * 100)

    print("\nMissing values:")
    print(df[["URL", "label"]].isnull().sum())

    print("\nDuplicate URLs:")
    print(df["URL"].duplicated().sum())


if __name__ == "__main__":
    main()