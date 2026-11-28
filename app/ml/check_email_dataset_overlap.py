from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(
    __file__
).resolve().parents[2]

CEAS_PATH = (
    PROJECT_ROOT
    / "data"
    / "email"
    / "CEAS_08_clean.csv"
)

NAZARIO_PATH = (
    PROJECT_ROOT
    / "data"
    / "email"
    / "Nazario_5.csv"
)


def prepare_text_columns(df):
    """
    Normalize subject and body in the same
    simple way used by the email ML pipeline.
    """

    df = df.copy()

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

    return df


def main():
    # --------------------------------
    # Load datasets
    # --------------------------------

    ceas = pd.read_csv(
        CEAS_PATH
    )

    nazario = pd.read_csv(
        NAZARIO_PATH
    )

    ceas = prepare_text_columns(
        ceas
    )

    nazario = prepare_text_columns(
        nazario
    )

    print(
        "CEAS rows:",
        len(ceas)
    )

    print(
        "Nazario rows:",
        len(nazario)
    )

    # --------------------------------
    # Check empty Nazario emails
    # --------------------------------

    empty_mask = (
        (nazario["subject"] == "")
        & (nazario["body"] == "")
    )

    print(
        "\nNazario rows with empty "
        "subject and body:",
        empty_mask.sum()
    )

    # --------------------------------
    # Check duplicates inside Nazario
    # --------------------------------

    nazario_duplicate_count = (
        nazario.duplicated(
            subset=[
                "subject",
                "body",
            ]
        ).sum()
    )

    print(
        "Duplicate subject/body rows "
        "inside Nazario:",
        nazario_duplicate_count
    )

    # --------------------------------
    # Check duplicate label conflicts
    # inside Nazario
    # --------------------------------

    duplicate_rows = nazario[
        nazario.duplicated(
            subset=[
                "subject",
                "body",
            ],
            keep=False,
        )
    ]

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
        "Nazario duplicate groups with "
        "conflicting labels:",
        conflicting_count
    )

    # --------------------------------
    # Check overlap between datasets
    # --------------------------------

    ceas_unique = ceas[
        [
            "subject",
            "body",
            "label",
        ]
    ].drop_duplicates(
        subset=[
            "subject",
            "body",
        ]
    )

    nazario_unique = nazario[
        [
            "subject",
            "body",
            "label",
        ]
    ].drop_duplicates(
        subset=[
            "subject",
            "body",
        ]
    )

    overlap = nazario_unique.merge(
        ceas_unique,
        on=[
            "subject",
            "body",
        ],
        how="inner",
        suffixes=(
            "_nazario",
            "_ceas",
        ),
    )

    print(
        "\nExact subject/body overlaps "
        "between CEAS and Nazario:",
        len(overlap)
    )

    # --------------------------------
    # Check whether overlapping emails
    # have different labels
    # --------------------------------

    if not overlap.empty:
        conflicting_overlap = overlap[
            overlap["label_nazario"]
            != overlap["label_ceas"]
        ]

        print(
            "Overlapping emails with "
            "conflicting labels:",
            len(conflicting_overlap)
        )

        print(
            "\nOverlap label combinations:"
        )

        print(
            overlap[
                [
                    "label_ceas",
                    "label_nazario",
                ]
            ]
            .value_counts()
            .sort_index()
        )

    else:
        print(
            "Overlapping emails with "
            "conflicting labels: 0"
        )

    # --------------------------------
    # Estimate clean external-test size
    # --------------------------------

    nazario_without_overlap = (
        nazario_unique.merge(
            ceas_unique[
                [
                    "subject",
                    "body",
                ]
            ],
            on=[
                "subject",
                "body",
            ],
            how="left",
            indicator=True,
        )
    )

    nazario_without_overlap = (
        nazario_without_overlap[
            nazario_without_overlap[
                "_merge"
            ]
            == "left_only"
        ]
    )

    print(
        "\nNazario unique emails remaining "
        "after removing CEAS overlap:",
        len(
            nazario_without_overlap
        )
    )


if __name__ == "__main__":
    main()