"""Download the Hindi part of Amazon's MASSIVE dataset and print a summary.

Run from the project folder:  python scripts/download_massive.py
"""

import tarfile
import urllib.request
from pathlib import Path

import pandas as pd

URL = "https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.1.tar.gz"
LOCALE_FILE = "hi-IN.jsonl"
RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"


def extract_locale(archive: Path, out_file: Path) -> None:
    """Copy only the Hindi file out of the archive, which holds 50+ languages."""
    with tarfile.open(archive) as tar:
        for member in tar:
            if member.isfile() and Path(member.name).name == LOCALE_FILE:
                out_file.write_bytes(tar.extractfile(member).read())
                return
    raise FileNotFoundError(f"{LOCALE_FILE} not found in {archive}")


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    out_file = RAW_DIR / LOCALE_FILE

    if not out_file.exists():
        archive = RAW_DIR / "massive.tar.gz"
        print("Downloading MASSIVE (about 40 MB)...")
        urllib.request.urlretrieve(URL, archive)
        extract_locale(archive, out_file)
        archive.unlink()  # the other languages aren't needed

    # Each line is one message. "partition" says if it is for train, dev or test.
    df = pd.read_json(out_file, lines=True, encoding="utf-8")
    print(f"\n{len(df)} messages, {df['intent'].nunique()} intents")
    print(df["partition"].value_counts().to_string())
    print("\nExamples:")
    for row in df.head(5).itertuples():
        print(f"  {row.intent:20} {row.utt}")
        print(f"  {'':20} {row.annot_utt}")


if __name__ == "__main__":
    main()
