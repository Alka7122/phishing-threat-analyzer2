"""Deterministic, group-separated datasets for the v2 training commands."""

from pathlib import Path
import hashlib

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from app.ml.email_pipeline import prepare_dataset, create_email_text_v2
from app.ml.url_pipeline import normalize_url_text
from app.url_validation import parse_http_url


def grouped_splits(frame, fit_cap=None):
    fit_ids, rest_ids = next(GroupShuffleSplit(
        n_splits=1, test_size=.30, random_state=42,
    ).split(frame, groups=frame["group"]))
    fit, rest = frame.iloc[fit_ids].copy(), frame.iloc[rest_ids].copy()
    cal_ids, val_ids = next(GroupShuffleSplit(
        n_splits=1, test_size=.5, random_state=43,
    ).split(rest, groups=rest["group"]))
    cal, val = rest.iloc[cal_ids].copy(), rest.iloc[val_ids].copy()
    if fit_cap and len(fit) > fit_cap:
        fit = fit.groupby("label", group_keys=False).sample(
            frac=fit_cap / len(fit), random_state=42,
        )
    for first, second in ((fit, cal), (fit, val), (cal, val)):
        if set(first["group"]) & set(second["group"]):
            raise ValueError("Training groups overlap.")
    if any(set(part["label"]) != {0, 1} for part in (fit, cal, val)):
        raise ValueError("Each training/calibration/validation split needs both labels.")
    return fit, cal, val


def _unique_consistent(frame, key):
    conflicts = frame.groupby(key)["label"].nunique()
    return frame[~frame[key].isin(conflicts[conflicts > 1].index)].drop_duplicates(key).copy()


def url_training_data(root):
    try:
        import tldextract
    except ImportError as error:
        raise RuntimeError("Install requirements-training.txt before training.") from error
    extract = tldextract.TLDExtract(
        suffix_list_urls=(), cache_dir=None, include_psl_private_domains=True,
    )

    def group(url):
        try:
            host = parse_http_url(url)[1].hostname
            parsed = extract(host)
            return parsed.top_domain_under_public_suffix or host
        except ValueError:
            return None

    def prepare(frame):
        frame = frame.copy()
        frame["label"] = frame["label"].map({"benign": 0, "phish": 1})
        if frame["label"].isna().any():
            raise ValueError("Unexpected URL source label.")
        frame["group"] = frame["url"].map(group)
        frame = frame[frame["group"].notna()].copy()
        frame["key"] = frame["url"].map(normalize_url_text)
        return _unique_consistent(frame, "key")

    root = Path(root)
    modern = prepare(pd.read_csv(root / "data" / "url_v2_train.csv"))
    modern["source"] = "PhreshPhish"
    legacy = pd.read_csv(root / "data" / "cleaned_urls.csv").rename(columns={"URL": "url"})
    legacy["label"] = legacy["label"].map({0: "phish", 1: "benign"})
    legacy = prepare(legacy)
    legacy["source"] = "PhiUSIIL"
    frame = _unique_consistent(pd.concat([modern, legacy], ignore_index=True), "key")
    # The official test inputs are excluded without using their labels.
    test_keys = set(pd.read_csv(
        root / "data" / "url_v2_test.csv", usecols=["url"],
    )["url"].map(normalize_url_text))
    frame = frame[~frame["key"].isin(test_keys)].reset_index(drop=True)
    return grouped_splits(frame, fit_cap=160000)


def email_body_key(subject, body):
    text = create_email_text_v2("", body) or create_email_text_v2(subject, "")
    return hashlib.sha256(text.casefold().encode("utf-8")).hexdigest()


def prepare_email_frame(frame, source):
    frame = prepare_dataset(frame)
    frame = frame[frame["label"].isin([0, 1])].copy()
    frame = frame[(frame["subject"].str.len() + frame["body"].str.len()) <= 200000].copy()
    frame["source"] = source
    frame["text"] = frame.apply(
        lambda row: create_email_text_v2(row["subject"], row["body"]), axis=1,
    )
    frame = frame[frame["text"].str.len() > 0].copy()
    frame["group"] = frame.apply(
        lambda row: email_body_key(row["subject"], row["body"]), axis=1,
    )
    frame["label"] = frame["label"].astype(int)
    if "sender" not in frame:
        frame["sender"] = ""
    frame["sender"] = frame["sender"].fillna("").astype(str)
    return frame


def email_training_data(root):
    root = Path(root)
    sources = ["CEAS_08_clean.csv", "SpamAssasin.csv", "Enron.csv"]
    frames = [prepare_email_frame(
        pd.read_csv(root / "data" / "email" / name), name,
    ) for name in sources]
    data = pd.concat(frames, ignore_index=True)
    conflicts = data.groupby("group")["label"].nunique()
    data = data[~data["group"].isin(conflicts[conflicts > 1].index)].drop_duplicates("text")
    fit, cal, val = grouped_splits(data.reset_index(drop=True))
    advice = pd.read_csv(root / "data" / "email" / "security_advice.csv")
    documents = sorted(advice["document"].unique())
    if len(documents) < 3:
        raise ValueError("Security advice needs separate training, calibration, and validation documents.")
    additions = [
        prepare_email_frame(advice[advice["document"].isin(names)], "OWASP security advice")
        for names in (documents[:-2], documents[-2:-1], documents[-1:])
    ]
    fit, cal, val = [pd.concat([part, extra], ignore_index=True)
                     for part, extra in zip((fit, cal, val), additions)]
    base_counts = {"fit": len(fit), "calibration": len(cal), "validation": len(val)}
    for first, second in ((fit, cal), (fit, val), (cal, val)):
        if set(first["group"]) & set(second["group"]):
            raise ValueError("Email body groups overlap.")
    return fit, cal, val, base_counts
