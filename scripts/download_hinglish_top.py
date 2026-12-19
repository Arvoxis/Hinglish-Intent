"""Download the human-written part of Google's Hinglish-TOP dataset and print a summary.

Run from the project folder:  python scripts/download_hinglish_top.py
"""

import csv
import urllib.request
from pathlib import Path

import pandas as pd

BASE_URL = (
    "https://raw.githubusercontent.com/google-research-datasets/"
    "Hinglish-TOP-Dataset/main/Dataset/Human%20Annotated%20Data"
)
SPLITS = ["train", "validation", "test"]
RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw" / "hinglish_top"


def load_split(split: str) -> pd.DataFrame:
    """Return one split, downloading it the first time."""
    path = RAW_DIR / f"{split}.tsv"
    if not path.exists():
        print(f"Downloading {split}...")
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".part")  # a failed download never looks finished
        urllib.request.urlretrieve(f"{BASE_URL}/{split}.tsv", part)
        part.replace(path)

    # QUOTE_NONE: a " in a message is just text, not the start of a quoted field.
    df = pd.read_csv(path, sep="\t", quoting=csv.QUOTE_NONE, keep_default_na=False)
    # "[IN:PAUSE_TIMER mere [SL:..." -> "PAUSE_TIMER" (the outermost intent)
    df["intent"] = df["cs_parse"].str.extract(r"^\[IN:(\w+)", expand=False)
    return df


def main() -> None:
    data = {split: load_split(split) for split in SPLITS}

    print()
    for split, df in data.items():
        print(
            f"{split:10} {len(df):5} messages, {df['intent'].nunique():3} intents, "
            f"{df['intent'].isna().sum()} without an intent"
        )

    # A message the model has already seen makes its test score look too good.
    print("\nTest messages that also appear in:")
    test_text = data["test"]["cs_query"].str.lower().str.strip()
    for split in ["train", "validation"]:
        seen = set(data[split]["cs_query"].str.lower().str.strip())
        print(f"  {split:10} {test_text.isin(seen).sum()}")

    print("\nExamples:")
    for row in data["train"].head(5).itertuples():
        print(f"  {row.intent:16} {row.cs_query}")
        print(f"  {'':16} {row.cs_parse}")


if __name__ == "__main__":
    main()
