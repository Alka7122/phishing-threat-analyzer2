from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(
    __file__
).resolve().parents[2]

DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "email"
    / "Nazario_5.csv"
)


def main():
    df = pd.read_csv(
        DATASET_PATH
    )

    print(
        "Nazario dataset loaded successfully!"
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


if __name__ == "__main__":
    main()