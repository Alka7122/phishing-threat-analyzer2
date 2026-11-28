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

LING_PATH = (
    PROJECT_ROOT
    / "data"
    / "email"
    / "Ling.csv"
)


def prepare_dataset(df):
    """
    Normalize subject and body for
    overlap comparison.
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


def check_overlap(
    left,
    right,
    left_name,
    right_name,
):
    """
    Check exact subject/body overlap
    and label conflicts.
    """

    overlap = (
        left[
            [
                "subject",
                "body",
                "label",
            ]
        ]
        .merge(
            right[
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
                f"_{left_name}",
                f"_{right_name}",
            ),
        )
    )

    print(
        f"\n{left_name} / {right_name} overlaps:",
        len(overlap)
    )

    if overlap.empty:
        print(
            f"{left_name} / {right_name} "
            "conflicting labels: 0"
        )

        return overlap

    left_label = (
        f"label_{left_name}"
    )

    right_label = (
        f"label_{right_name}"
    )

    conflicts = overlap[
        overlap[left_label]
        != overlap[right_label]
    ]

    print(
        f"{left_name} / {right_name} "
        "conflicting labels:",
        len(conflicts)
    )

    print(
        "Label combinations:"
    )

    print(
        overlap[
            [
                left_label,
                right_label,
            ]
        ]
        .value_counts()
        .sort_index()
    )

    return overlap


def main():
    # --------------------------------
    # Load datasets
    # --------------------------------

    ceas = prepare_dataset(
        pd.read_csv(
            CEAS_PATH
        )
    )

    spamassassin = prepare_dataset(
        pd.read_csv(
            SPAMASSASSIN_PATH
        )
    )

    nazario = prepare_dataset(
        pd.read_csv(
            NAZARIO_PATH
        )
    )

    ling = prepare_dataset(
        pd.read_csv(
            LING_PATH
        )
    )

    # --------------------------------
    # Remove internal duplicates
    # --------------------------------

    ceas = (
        ceas
        .drop_duplicates(
            subset=[
                "subject",
                "body",
            ]
        )
        .copy()
    )

    spamassassin = (
        spamassassin
        .drop_duplicates(
            subset=[
                "subject",
                "body",
            ]
        )
        .copy()
    )

    nazario = (
        nazario
        .drop_duplicates(
            subset=[
                "subject",
                "body",
            ]
        )
        .copy()
    )

    ling = (
        ling
        .drop_duplicates(
            subset=[
                "subject",
                "body",
            ]
        )
        .copy()
    )

    print(
        "Unique dataset sizes"
    )

    print(
        "--------------------"
    )

    print(
        "CEAS:",
        len(ceas)
    )

    print(
        "SpamAssassin:",
        len(spamassassin)
    )

    print(
        "Nazario:",
        len(nazario)
    )

    print(
        "Ling:",
        len(ling)
    )

    # --------------------------------
    # Re-create current Nazario
    # development set.
    #
    # Remove CEAS overlap only.
    # SpamAssassin was filtered around
    # this set in the previous experiment.
    # --------------------------------

    ceas_keys = ceas[
        [
            "subject",
            "body",
        ]
    ].drop_duplicates()

    nazario_external = (
        nazario.merge(
            ceas_keys,
            on=[
                "subject",
                "body",
            ],
            how="left",
            indicator=True,
        )
    )

    nazario_external = (
        nazario_external[
            nazario_external[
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

    print(
        "\nCurrent Nazario development rows:",
        len(nazario_external)
    )

    # --------------------------------
    # Re-create usable SpamAssassin
    # rows from previous experiment.
    # --------------------------------

    blocked_for_spam = pd.concat(
        [
            ceas[
                [
                    "subject",
                    "body",
                ]
            ],
            nazario_external[
                [
                    "subject",
                    "body",
                ]
            ],
        ],
        ignore_index=True,
    ).drop_duplicates()

    spam_filtered = (
        spamassassin.merge(
            blocked_for_spam,
            on=[
                "subject",
                "body",
            ],
            how="left",
            indicator=True,
        )
    )

    spam_filtered = (
        spam_filtered[
            spam_filtered[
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

    print(
        "Current usable SpamAssassin rows:",
        len(spam_filtered)
    )

    # --------------------------------
    # Direct Ling overlap checks
    # --------------------------------

    check_overlap(
        ling,
        ceas,
        "ling",
        "ceas",
    )

    check_overlap(
        ling,
        spam_filtered,
        "ling",
        "spam",
    )

    check_overlap(
        ling,
        nazario_external,
        "ling",
        "nazario",
    )

    # --------------------------------
    # Build blocked key set
    #
    # Ling must not duplicate:
    # - CEAS training data
    # - usable SpamAssassin data
    # - Nazario development data
    # --------------------------------

    blocked_keys = pd.concat(
        [
            ceas[
                [
                    "subject",
                    "body",
                ]
            ],
            spam_filtered[
                [
                    "subject",
                    "body",
                ]
            ],
            nazario_external[
                [
                    "subject",
                    "body",
                ]
            ],
        ],
        ignore_index=True,
    ).drop_duplicates()

    ling_filtered = (
        ling.merge(
            blocked_keys,
            on=[
                "subject",
                "body",
            ],
            how="left",
            indicator=True,
        )
    )

    blocked_ling_count = (
        ling_filtered[
            "_merge"
        ]
        == "both"
    ).sum()

    ling_filtered = (
        ling_filtered[
            ling_filtered[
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
    # Results
    # --------------------------------

    print(
        "\nLing filtering results"
    )

    print(
        "----------------------"
    )

    print(
        "Original unique Ling rows:",
        len(ling)
    )

    print(
        "Ling rows blocked by existing "
        "training/development data:",
        blocked_ling_count
    )

    print(
        "Usable new Ling training rows:",
        len(ling_filtered)
    )

    print(
        "\nUsable Ling label counts:"
    )

    print(
        ling_filtered[
            "label"
        ]
        .value_counts()
        .sort_index()
    )

    print(
        "\nUsable Ling label percentages:"
    )

    print(
        (
            ling_filtered[
                "label"
            ]
            .value_counts(
                normalize=True
            )
            .sort_index()
            * 100
        ).round(2)
    )

    print(
        "\nEstimated three-source "
        "training rows:",
        (
            len(ceas)
            + len(spam_filtered)
            + len(ling_filtered)
        )
    )


if __name__ == "__main__":
    main()