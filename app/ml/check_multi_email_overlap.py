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


def prepare_dataset(df):
    """
    Normalize the text columns used for
    duplicate and overlap checking.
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

    spamassassin = pd.read_csv(
        SPAMASSASSIN_PATH
    )

    nazario = pd.read_csv(
        NAZARIO_PATH
    )

    ceas = prepare_dataset(
        ceas
    )

    spamassassin = prepare_dataset(
        spamassassin
    )

    nazario = prepare_dataset(
        nazario
    )

    print(
        "CEAS rows:",
        len(ceas)
    )

    print(
        "SpamAssassin rows:",
        len(spamassassin)
    )

    print(
        "Nazario rows:",
        len(nazario)
    )

    # --------------------------------
    # Remove duplicates inside
    # SpamAssassin and Nazario
    # --------------------------------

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

    print(
        "\nSpamAssassin unique rows:",
        len(spamassassin)
    )

    print(
        "Nazario unique rows:",
        len(nazario)
    )

    # --------------------------------
    # CEAS vs SpamAssassin overlap
    # --------------------------------

    ceas_small = ceas[
        [
            "subject",
            "body",
            "label",
        ]
    ].copy()

    spam_small = spamassassin[
        [
            "subject",
            "body",
            "label",
        ]
    ].copy()

    ceas_spam_overlap = (
        ceas_small.merge(
            spam_small,
            on=[
                "subject",
                "body",
            ],
            how="inner",
            suffixes=(
                "_ceas",
                "_spam",
            ),
        )
    )

    print(
        "\nExact CEAS/SpamAssassin overlaps:",
        len(
            ceas_spam_overlap
        )
    )

    if not ceas_spam_overlap.empty:
        conflicts = (
            ceas_spam_overlap[
                ceas_spam_overlap[
                    "label_ceas"
                ]
                != ceas_spam_overlap[
                    "label_spam"
                ]
            ]
        )

        print(
            "CEAS/SpamAssassin "
            "conflicting labels:",
            len(conflicts)
        )

        print(
            "\nCEAS/SpamAssassin "
            "label combinations:"
        )

        print(
            ceas_spam_overlap[
                [
                    "label_ceas",
                    "label_spam",
                ]
            ]
            .value_counts()
            .sort_index()
        )

    else:
        print(
            "CEAS/SpamAssassin "
            "conflicting labels: 0"
        )

    # --------------------------------
    # Re-create the current clean
    # Nazario external evaluation set
    #
    # This removes the 273 emails that
    # already overlap with CEAS.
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
        "\nCurrent Nazario external rows:",
        len(
            nazario_external
        )
    )

    # --------------------------------
    # SpamAssassin vs clean Nazario
    # external-set overlap
    # --------------------------------

    spam_nazario_overlap = (
        spamassassin[
            [
                "subject",
                "body",
                "label",
            ]
        ]
        .merge(
            nazario_external[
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
                "_spam",
                "_nazario",
            ),
        )
    )

    print(
        "SpamAssassin / external Nazario "
        "overlaps:",
        len(
            spam_nazario_overlap
        )
    )

    if not spam_nazario_overlap.empty:
        conflicts = (
            spam_nazario_overlap[
                spam_nazario_overlap[
                    "label_spam"
                ]
                != spam_nazario_overlap[
                    "label_nazario"
                ]
            ]
        )

        print(
            "SpamAssassin/Nazario "
            "conflicting labels:",
            len(conflicts)
        )

        print(
            "\nSpamAssassin/Nazario "
            "label combinations:"
        )

        print(
            spam_nazario_overlap[
                [
                    "label_spam",
                    "label_nazario",
                ]
            ]
            .value_counts()
            .sort_index()
        )

    else:
        print(
            "SpamAssassin/Nazario "
            "conflicting labels: 0"
        )

    # --------------------------------
    # Estimate usable SpamAssassin
    # training rows.
    #
    # Remove:
    # 1. emails already found in CEAS
    # 2. emails found in the clean
    #    Nazario external test set
    # --------------------------------

    blocked_keys = pd.concat(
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
            blocked_keys,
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
        "\nUsable new SpamAssassin "
        "training rows:",
        len(
            spam_filtered
        )
    )

    print(
        "\nUsable SpamAssassin "
        "label counts:"
    )

    print(
        spam_filtered[
            "label"
        ]
        .value_counts()
        .sort_index()
    )

    print(
        "\nEstimated combined "
        "training rows:",
        (
            len(ceas)
            + len(spam_filtered)
        )
    )


if __name__ == "__main__":
    main()