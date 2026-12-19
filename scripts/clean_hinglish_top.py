"""Remove Hinglish-TOP messages that appear in more than one split.

Run from the project folder:  python scripts/clean_hinglish_top.py
"""

import pandas as pd
from download_hinglish_top import SPLITS, load_split


def message_key(text: pd.Series) -> pd.Series:
    """Ignore capitals, punctuation and spacing, so "Timer roko!" equals "timer roko"."""
    return text.str.lower().str.replace(r"[\W_]+", " ", regex=True).str.strip()


def remove_repeats(data: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Leave test untouched, then drop its messages from validation, and both from train."""
    test_keys = set(message_key(data["test"]["cs_query"]))

    validation_key = message_key(data["validation"]["cs_query"])
    validation = data["validation"][~validation_key.isin(test_keys)]

    train_key = message_key(data["train"]["cs_query"])
    seen = test_keys | set(validation_key)
    train = data["train"][~train_key.isin(seen) & ~train_key.duplicated()]

    return {"train": train, "validation": validation, "test": data["test"]}


def load_clean() -> dict[str, pd.DataFrame]:
    return remove_repeats({split: load_split(split) for split in SPLITS})


def main() -> None:
    raw = {split: load_split(split) for split in SPLITS}
    clean = remove_repeats(raw)
    for split in SPLITS:
        print(f"{split:10} {len(raw[split]):5} -> {len(clean[split]):5} messages")


if __name__ == "__main__":
    main()
