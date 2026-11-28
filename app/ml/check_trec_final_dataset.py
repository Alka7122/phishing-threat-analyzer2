import csv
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

SPAMASSASSIN_PATH = (
    PROJECT_ROOT
    / "data"
    / "email"
    / "SpamAssasin.csv"
)

NAZARIO_PATH = (
    PROJECT_ROOT
    / "data"
    / "email"
    / "Nazario_5.csv"
)

TREC_PATH = (
    PROJECT_ROOT
    / "data"
    / "email"
    / "TREC_06.csv"
)


def read_trec_dataset():
    """
    Read the TREC CSV using the Python CSV parser.

    TREC contains some very large email fields,
    which can cause a buffer-overflow error in
    pandas' default C parser.
    """

    csv.field_size_limit(
        100_000_000
    )

    print(
        "Loading TREC with Python CSV parser..."
    )

    return pd.read_csv(
        TREC_PATH,
        engine="python",
    )


def prepare_dataset(df):
    """
    Normalize subject and body for duplicate
    and overlap comparisons.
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


def check_duplicate_conflicts(
    df,
):
    """
    Count duplicate email groups whose labels
    disagree.
    """

    duplicate_rows = df[
        df.duplicated(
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

    return (
        conflicting_groups > 1
    ).sum()


def check_overlap(
    trec,
    other,
    other_name,
):
    """
    Check exact subject/body overlap between
    TREC and another dataset.
    """

    overlap = trec[
        [
            "subject",
            "body",
            "label",
        ]
    ].merge(
        other[
            [
                "subject",
                "body",
                "label",
            ]
        ],
        on=[
            "subject",
            "body",
        ],
        how="inner",
        suffixes=(
            "_trec",
            f"_{other_name}",
        ),
    )

    print(
        f"\nTREC / {other_name} overlaps:",
        len(overlap)
    )

    if overlap.empty:
        print(
            f"TREC / {other_name} "
            "conflicting labels: 0"
        )

        return

    trec_label = (
        "label_trec"
    )

    other_label = (
        f"label_{other_name}"
    )

    conflicting = overlap[
        overlap[trec_label]
        != overlap[other_label]
    ]

    print(
        f"TREC / {other_name} "
        "conflicting labels:",
        len(conflicting)
    )

    print(
        "Label combinations:"
    )

    print(
        overlap[
            [
                trec_label,
                other_label,
            ]
        ]
        .value_counts()
        .sort_index()
    )


def main():
    # --------------------------------
    # Load development datasets
    # --------------------------------

    ceas = pd.read_csv(
        CEAS_PATH
    )

    spamassassin = pd.read_csv(
        SPAMASSASSIN_PATH
    )

    nazario = pd.read_csv(
        NAZARIO_PATH
    )

    # --------------------------------
    # Load TREC using safer parser
    # --------------------------------

    trec = read_trec_dataset()

    # --------------------------------
    # Normalize text
    # --------------------------------

    ceas = prepare_dataset(
        ceas
    )

    spamassassin = prepare_dataset(
        spamassassin
    )

    nazario = prepare_dataset(
        nazario
    )

    trec = prepare_dataset(
        trec
    )

    # --------------------------------
    # Basic TREC information
    # --------------------------------

    print(
        "\nTREC final dataset inspection"
    )

    print(
        "============================="
    )

    print(
        "TREC rows:",
        len(trec)
    )

    print(
        "TREC columns:",
        len(trec.columns)
    )

    print(
        "\nColumn names:"
    )

    for column in trec.columns:
        print(
            "-",
            column
        )

    print(
        "\nMissing values:"
    )

    print(
        trec.isnull().sum()
    )

    # --------------------------------
    # Label distribution
    # --------------------------------

    print(
        "\nTREC label counts:"
    )

    print(
        trec[
            "label"
        ]
        .value_counts(
            dropna=False
        )
        .sort_index()
    )

    print(
        "\nTREC label percentages:"
    )

    print(
        (
            trec[
                "label"
            ]
            .value_counts(
                normalize=True,
                dropna=False,
            )
            .sort_index()
            * 100
        ).round(2)
    )

    # --------------------------------
    # Empty email check
    # --------------------------------

    empty_mask = (
        (
            trec[
                "subject"
            ]
            == ""
        )
        & (
            trec[
                "body"
            ]
            == ""
        )
    )

    print(
        "\nRows with empty subject and body:",
        empty_mask.sum()
    )

    # --------------------------------
    # Internal duplicate check
    # --------------------------------

    duplicate_count = (
        trec.duplicated(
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

    conflicting_count = (
        check_duplicate_conflicts(
            trec
        )
    )

    print(
        "Duplicate groups with "
        "conflicting labels:",
        conflicting_count
    )

    # --------------------------------
    # Remove internal duplicates only
    # for final-test preparation
    # --------------------------------

    trec_unique = (
        trec
        .drop_duplicates(
            subset=[
                "subject",
                "body",
            ]
        )
        .copy()
    )

    print(
        "Unique TREC rows:",
        len(trec_unique)
    )

    # --------------------------------
    # Check overlap with datasets
    # already used during development
    # --------------------------------

    check_overlap(
        trec_unique,
        ceas,
        "ceas",
    )

    check_overlap(
        trec_unique,
        spamassassin,
        "spam",
    )

    check_overlap(
        trec_unique,
        nazario,
        "nazario",
    )

    # --------------------------------
    # Combine all development keys
    # --------------------------------

    blocked_keys = pd.concat(
        [
            ceas[
                [
                    "subject",
                    "body",
                ]
            ],
            spamassassin[
                [
                    "subject",
                    "body",
                ]
            ],
            nazario[
                [
                    "subject",
                    "body",
                ]
            ],
        ],
        ignore_index=True,
    ).drop_duplicates()

    # --------------------------------
    # Remove development overlap
    # from final TREC set
    # --------------------------------

    trec_clean = trec_unique.merge(
        blocked_keys,
        on=[
            "subject",
            "body",
        ],
        how="left",
        indicator=True,
    )

    overlap_total = (
        trec_clean[
            "_merge"
        ]
        == "both"
    ).sum()

    trec_clean = (
        trec_clean[
            trec_clean[
                "_merge"
            ]
            == "left_only"
        ]
        .drop(
            columns=[
                "_merge",
            ]
        )
        .copy()
    )

    # --------------------------------
    # Final information
    # --------------------------------

    print(
        "\nFinal TREC preparation"
    )

    print(
        "======================"
    )

    print(
        "Total TREC rows blocked by "
        "development datasets:",
        overlap_total
    )

    print(
        "Usable untouched TREC rows:",
        len(trec_clean)
    )

    print(
        "\nUsable TREC label counts:"
    )

    print(
        trec_clean[
            "label"
        ]
        .value_counts()
        .sort_index()
    )

    print(
        "\nUsable TREC label percentages:"
    )

    print(
        (
            trec_clean[
                "label"
            ]
            .value_counts(
                normalize=True
            )
            .sort_index()
            * 100
        ).round(2)
    )


if __name__ == "__main__":
    main()