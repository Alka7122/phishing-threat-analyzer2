from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(
    __file__
).resolve().parents[2]

DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "email"
    / "SpamAssasin.csv"
)


def main():
    df = pd.read_csv(
        DATASET_PATH
    )

    print(
        "SpamAssassin dataset loaded successfully!"
    )

    print(
        "\nRows:",
        len(df)
    )

    print(
        "Columns:",
        len(df.columns)
    )

    print(
        "\nColumn names:"
    )

    for column in df.columns:
        print(
            "-",
            column
        )

    print(
        "\nFirst 5 rows:"
    )

    print(
        df.head()
    )

    print(
        "\nMissing values:"
    )

    print(
        df.isnull().sum()
    )

    print(
        "\nData types:"
    )

    print(
        df.dtypes
    )

    if "label" in df.columns:
        print(
            "\nLabel counts:"
        )

        print(
            df["label"].value_counts(
                dropna=False
            )
        )

        print(
            "\nLabel percentages:"
        )

        print(
            (
                df["label"]
                .value_counts(
                    normalize=True,
                    dropna=False,
                )
                * 100
            ).round(2)
        )

    # --------------------------------
    # Basic duplicate check
    # --------------------------------

    if (
        "subject" in df.columns
        and "body" in df.columns
    ):
        subject = (
            df["subject"]
            .fillna("")
            .astype(str)
            .str.strip()
        )

        body = (
            df["body"]
            .fillna("")
            .astype(str)
            .str.strip()
        )

        temp_df = pd.DataFrame(
            {
                "subject": subject,
                "body": body,
            }
        )

        duplicate_count = (
            temp_df.duplicated(
                subset=[
                    "subject",
                    "body",
                ]
            ).sum()
        )

        empty_count = (
            (
                temp_df["subject"] == ""
            )
            & (
                temp_df["body"] == ""
            )
        ).sum()

        print(
            "\nDuplicate subject/body rows:",
            duplicate_count
        )

        print(
            "Rows with empty subject and body:",
            empty_count
        )


if __name__ == "__main__":
    main()