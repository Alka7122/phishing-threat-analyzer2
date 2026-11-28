from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(
    __file__
).resolve().parents[2]

INPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "email"
    / "CEAS_08.csv"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "email"
    / "CEAS_08_clean.csv"
)


def main():
    df = pd.read_csv(
        INPUT_PATH
    )

    print(
        "Original rows:",
        len(df)
    )

    # --------------------------------
    # Keep only the columns needed
    # for the first text-based model
    # --------------------------------

    df = df[
        [
            "subject",
            "body",
            "label",
        ]
    ].copy()

    # --------------------------------
    # Handle missing text values
    # --------------------------------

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

    # --------------------------------
    # Remove rows with no usable text
    # --------------------------------

    empty_text_mask = (
        (df["subject"] == "")
        & (df["body"] == "")
    )

    empty_count = (
        empty_text_mask.sum()
    )

    print(
        "Rows with empty subject and body:",
        empty_count
    )

    df = df[
        ~empty_text_mask
    ].copy()

    # --------------------------------
    # Check duplicate emails
    # --------------------------------

    duplicate_count = (
        df.duplicated(
            subset=[
                "subject",
                "body",
            ]
        ).sum()
    )

    print(
        "Duplicate subject/body rows:",
        duplicate_count
    )

    # --------------------------------
    # Check whether duplicate emails
    # have conflicting labels
    # --------------------------------

    duplicate_rows = df[
        df.duplicated(
            subset=[
                "subject",
                "body",
            ],
            keep=False,
        )
    ].copy()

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

    conflicting_count = (
        conflicting_groups > 1
    ).sum()

    print(
        "Duplicate groups with conflicting labels:",
        conflicting_count
    )

    # --------------------------------
    # Remove duplicate email text
    # --------------------------------

    df = df.drop_duplicates(
        subset=[
            "subject",
            "body",
        ]
    )

    # --------------------------------
    # Verify labels
    # --------------------------------

    valid_labels = {
        0,
        1,
    }

    found_labels = set(
        df["label"].unique()
    )

    if not found_labels.issubset(
        valid_labels
    ):
        raise ValueError(
            "Unexpected labels found: "
            f"{found_labels}"
        )

    # --------------------------------
    # Save cleaned dataset
    # --------------------------------

    df.to_csv(
        OUTPUT_PATH,
        index=False,
    )

    print(
        "\nCleaned dataset saved!"
    )

    print(
        "Cleaned rows:",
        len(df)
    )

    print(
        "\nLabel counts:"
    )

    print(
        df["label"]
        .value_counts()
        .sort_index()
    )

    print(
        "\nLabel percentages:"
    )

    print(
        (
            df["label"]
            .value_counts(
                normalize=True
            )
            .sort_index()
            * 100
        ).round(2)
    )


if __name__ == "__main__":
    main()