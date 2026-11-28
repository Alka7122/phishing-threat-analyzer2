"""Prepare pinned public datasets; download only URL metadata, never destination pages."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import re
import shutil
import urllib.request
import zipfile

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PHRESH_REVISION = "eca603e0ecd4f698f8d4d226c088659e72681239"
ADVICE_REVISION = "1abd8667e9311f7ae54eb9be8fc1e28cc6a15de9"
PHRESH_SHARD_ORDER = {"train":["data/train-000.parquet","data/train-001.parquet","data/train-002.parquet","data/train-003.parquet","data/train-004.parquet","data/train-005.parquet","data/train-006.parquet","data/train-007.parquet","data/train-008.parquet","data/train-009.parquet","data/train-011.parquet","data/train-010.parquet","data/train-012.parquet","data/train-013.parquet","data/train-014.parquet","data/train-015.parquet","data/train-016.parquet","data/train-017.parquet","data/train-018.parquet","data/train-019.parquet","data/train-020.parquet","data/train-021.parquet","data/train-022.parquet","data/train-023.parquet","data/train-024.parquet","data/train-025.parquet","data/train-026.parquet","data/train-027.parquet","data/train-028.parquet","data/train-029.parquet","data/train-031.parquet","data/train-030.parquet","data/train-032.parquet","data/train-033.parquet","data/train-035.parquet","data/train-034.parquet","data/train-036.parquet","data/train-037.parquet","data/train-038.parquet","data/train-040.parquet","data/train-041.parquet","data/train-042.parquet","data/train-039.parquet","data/train-043.parquet","data/train-044.parquet","data/train-045.parquet","data/train-046.parquet","data/train-047.parquet","data/train-048.parquet","data/train-049.parquet","data/train-050.parquet","data/train-052.parquet","data/train-051.parquet","data/train-053.parquet","data/train-055.parquet","data/train-054.parquet"],"test":["data/test-000.parquet","data/test-001.parquet","data/test-003.parquet","data/test-002.parquet","data/test-004.parquet","data/test-005.parquet","data/test-007.parquet","data/test-008.parquet","data/test-006.parquet","data/test-009.parquet","data/test-010.parquet","data/test-013.parquet","data/test-012.parquet","data/test-014.parquet","data/test-011.parquet","data/test-017.parquet","data/test-016.parquet","data/test-015.parquet","data/test-018.parquet","data/test-019.parquet","data/test-020.parquet"]}
ADVICE_FILES = [
    "Authentication_Cheat_Sheet.md", "Authentication_Patterns_Cheat_Sheet.md",
    "Credential_Stuffing_Prevention_Cheat_Sheet.md", "Forgot_Password_Cheat_Sheet.md",
    "Multifactor_Authentication_Cheat_Sheet.md", "Password_Storage_Cheat_Sheet.md",
    "Session_Management_Cheat_Sheet.md", "User_Privacy_Protection_Cheat_Sheet.md",
]
EMAIL_CHECKSUMS = {
    "CEAS_08.csv": "1f0d59191eec892a709995d48cd8decb",
    "SpamAssasin.csv": "d921e0b2333bfaa058bd38193e6b3fbd",
    "Enron.csv": "10489e0fdcc8af6fe62135c689367d40",
    "Nazario_5.csv": "45db8330ea4aabbf72f5199949ae03e5",
    "TREC_06.csv": "b840dc9477f86c098a71a0dfd25c928e",
}


def read_url(url):
    request = urllib.request.Request(url, headers={"User-Agent": "PhishingAnalyzerDatasetPreparation/2"})
    return urllib.request.urlopen(request, timeout=120)


def download(url, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".part")
    with read_url(url) as source, partial.open("wb") as target:
        shutil.copyfileobj(source, target, length=1024 * 1024)
    partial.replace(destination)


def prepare_urls(root):
    try:
        import fsspec
        import pyarrow.parquet as parquet
    except ImportError as error:
        raise RuntimeError("Install requirements-training.txt before preparing URL data.") from error
    cache = root / "data" / ".cache"
    cache.mkdir(parents=True, exist_ok=True)
    raw = root / "data" / "PhiUSIIL_Phishing_URL_Dataset.csv"
    if not raw.exists():
        archive = cache / "phiusiil.zip"
        download("https://archive.ics.uci.edu/static/public/967/phiusiil+phishing+url+dataset.zip", archive)
        with zipfile.ZipFile(archive) as source:
            members = [name for name in source.namelist() if Path(name).name == raw.name]
            if len(members) != 1:
                raise ValueError("Unexpected UCI archive contents.")
            with source.open(members[0]) as data, raw.open("wb") as target:
                shutil.copyfileobj(data, target)
    api = ("https://huggingface.co/api/datasets/phreshphish/phreshphish/tree/"
           + PHRESH_REVISION + "/data?recursive=false&expand=false")
    with read_url(api) as source:
        files = json.load(source)
    shards = [row["path"] for row in files if re.fullmatch(r"data/(train|test)-\d+\.parquet", row["path"])]
    if not shards:
        raise ValueError("No URL dataset shards were found.")

    def read_shard(name):
        destination = cache / (Path(name).stem + ".csv")
        if not destination.exists():
            url = ("https://huggingface.co/datasets/phreshphish/phreshphish/resolve/"
                   + PHRESH_REVISION + "/" + name + "?download=true")
            with fsspec.open(url, "rb", block_size=262144, cache_type="bytes").open() as source:
                table = parquet.ParquetFile(source).read(columns=["url", "label", "date", "sha256"])
            table.to_pandas().to_csv(destination, index=False)
        return pd.read_csv(destination), name

    parts = {}
    with ThreadPoolExecutor(max_workers=5) as pool:
        tasks = [pool.submit(read_shard, name) for name in shards]
        for number, task in enumerate(as_completed(tasks), 1):
            frame, shard_name = task.result()
            parts[shard_name] = frame
            print(f"Read URL metadata shard {number}/{len(shards)}", flush=True)
    for split, ordered_shards in PHRESH_SHARD_ORDER.items():
        # Freeze shard order as part of this training-data snapshot.
        frame = pd.concat([parts[name] for name in ordered_shards], ignore_index=True)
        frame.to_csv(root / "data" / f"url_v2_{split}.csv", index=False)
    return {"repository": "phreshphish/phreshphish", "revision": PHRESH_REVISION, "shards": shards}


def prepare_emails(root, include_test):
    folder = root / "data" / "email"
    folder.mkdir(parents=True, exist_ok=True)
    for name, expected in EMAIL_CHECKSUMS.items():
        if name == "TREC_06.csv" and not include_test:
            continue
        destination = folder / name
        if not destination.exists():
            download("https://zenodo.org/records/8339691/files/" + name + "?download=1", destination)
        with destination.open("rb") as source:
            actual = hashlib.file_digest(source, "md5").hexdigest()
        if actual != expected:
            raise ValueError("Publisher checksum mismatch: " + name)
        print("Verified:", name, flush=True)
    paragraphs = []
    for name in ADVICE_FILES:
        url = ("https://raw.githubusercontent.com/OWASP/CheatSheetSeries/" + ADVICE_REVISION
               + "/cheatsheets/" + name)
        with read_url(url) as source:
            text = source.read().decode("utf-8")
        text = re.sub(r"(?s)\x60\x60\x60.*?\x60\x60\x60", "", text)
        text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
        for paragraph in re.split(r"\n\s*\n", text):
            paragraph = re.sub(r"(?m)^\s*[-*#>|]+\s*", "", paragraph).strip()
            paragraph = re.sub(r"\s+", " ", paragraph)
            if 12 <= len(paragraph.split()) <= 180 and not re.search(
                r"https?://|<script|javascript:", paragraph, re.IGNORECASE,
            ):
                paragraphs.append({
                    "sender": "", "subject": Path(name).stem.replace("_", " "),
                    "body": paragraph, "label": 0, "document": "cheatsheets/" + name,
                    "source_revision": ADVICE_REVISION,
                })
    pd.DataFrame(paragraphs).drop_duplicates("body").to_csv(
        folder / "security_advice.csv", index=False,
    )
    return {"email_record": "https://zenodo.org/records/8339691",
            "publisher_md5": EMAIL_CHECKSUMS,
            "advice_repository": "OWASP/CheatSheetSeries", "advice_revision": ADVICE_REVISION}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", action="store_true")
    parser.add_argument("--email", action="store_true")
    parser.add_argument("--include-test", action="store_true", help="Also download TREC_06.")
    args = parser.parse_args()
    if not args.url and not args.email:
        parser.error("Choose --url and/or --email.")
    manifest_path = PROJECT_ROOT / "data" / "accuracy-source-manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    if args.url:
        manifest["url"] = prepare_urls(PROJECT_ROOT)
    if args.email:
        manifest["email"] = prepare_emails(PROJECT_ROOT, args.include_test)
    (PROJECT_ROOT / "data" / "accuracy-source-manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8",
    )


if __name__ == "__main__":
    main()
