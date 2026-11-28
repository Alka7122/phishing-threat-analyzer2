"""Shared text preparation, data selection, and frozen model configuration."""

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


SELECTED_THRESHOLD = 0.11  # Historical v1 experiments only; v2 selects a validation threshold.
LEGACY_TEXT_FORMAT_VERSION = "subject_body_v1"
TEXT_FORMAT_VERSION = "subject_body_visible_v2"
POSITIVE_CLASS_MEANING = "suspicious_email"


def create_email_text(subject, body):
    return (str(subject or "").strip() + " " + str(body or "").strip()).strip()


def prepare_dataset(df):
    df = df.copy()
    for column in ("subject", "body"):
        df[column] = df[column].fillna("").astype(str).str.strip()
    return df


def unique_emails(df):
    df = prepare_dataset(df)
    if not df["label"].isin([0, 1]).all():
        raise ValueError("Email data contains invalid labels.")
    conflicts = df.groupby(["subject", "body"])["label"].nunique()
    if (conflicts > 1).any():
        raise ValueError("Email data contains conflicting labels for identical text.")
    df = df[(df["subject"] != "") | (df["body"] != "")]
    return df.drop_duplicates(subset=["subject", "body"]).copy()


def remove_overlap(df, blocked):
    merged = df.merge(
        blocked[["subject", "body"]].drop_duplicates(),
        on=["subject", "body"], how="left", indicator=True,
    )
    return merged[merged["_merge"] == "left_only"].drop(columns="_merge").copy()


def build_training_data(ceas, spamassassin, nazario):
    ceas, spamassassin, nazario = map(unique_emails, (ceas, spamassassin, nazario))
    nazario_dev = remove_overlap(nazario, ceas)
    blocked = pd.concat([ceas, nazario_dev], ignore_index=True)
    spam_filtered = remove_overlap(spamassassin, blocked)
    columns = ["subject", "body", "label"]
    training = pd.concat([ceas[columns], spam_filtered[columns]], ignore_index=True)
    training["label"] = training["label"].astype(int)
    return training


def build_email_pipeline():
    return Pipeline([
        ("tfidf", TfidfVectorizer(lowercase=True, max_features=30000,
                                 ngram_range=(1, 2), min_df=2)),
        ("model", LogisticRegression(max_iter=1000, random_state=42)),
    ])


def create_email_text_v2(subject, body):
    """Normalize visible text consistently for training and prediction."""
    import re
    from app.email_content import read_email_content

    subject_text = read_email_content(str(subject or ""))[0]
    body_text = read_email_content(str(body or ""))[0]
    return re.sub(r"\s+", " ", subject_text + " " + body_text).strip()


def build_email_pipeline_v2(kind="word_char"):
    import numpy as np
    from sklearn.pipeline import FeatureUnion

    word = TfidfVectorizer(
        lowercase=True, strip_accents="unicode", sublinear_tf=True,
        max_features=60000, ngram_range=(1, 2), min_df=2, dtype=np.float32,
    )
    if kind == "word":
        features = word
    elif kind == "word_char":
        character = TfidfVectorizer(
            lowercase=True, strip_accents="unicode", analyzer="char_wb",
            ngram_range=(3, 5), min_df=3, max_features=50000,
            sublinear_tf=True, dtype=np.float32,
        )
        features = FeatureUnion(
            [("word", word), ("character", character)],
            transformer_weights={"word": 1.0, "character": 0.5},
        )
    else:
        raise ValueError("Unknown email candidate.")
    return Pipeline([
        ("tfidf", features),
        ("model", LogisticRegression(C=1.0, max_iter=500, random_state=42)),
    ])
