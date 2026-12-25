"""Score the served model (models/merged, the same code the API uses) on validation or test.

Run from the project folder:
  python scripts/evaluate.py --on validation
  python scripts/evaluate.py --on test
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import torch
from check_test_set import TEST_FILE
from support_data import load_split, score_answers

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from api.predictor import Predictor  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--on", choices=["validation", "test"], required=True)
    args = parser.parse_args()

    rows = (
        load_split()[1]
        if args.on == "validation"
        else pd.read_json(TEST_FILE, lines=True)
    )
    predictor = Predictor()
    predictor.predict(rows["text"].iloc[0])  # warm up, so it isn't timed
    results = [
        predictor.predict(text) for text in rows["text"]
    ]  # one at a time, like real customers
    # score_answers reads replies as text, so turn each result back into its JSON answer
    replies = [json.dumps(r) if r["valid"] else "" for r in results]
    save_file = ROOT / "data" / "raw" / "llm_replies" / f"ours_{args.on}.json"
    save_file.parent.mkdir(parents=True, exist_ok=True)
    save_file.write_text(json.dumps(dict(zip(rows["text"], replies, strict=True)), ensure_ascii=False), encoding="utf-8")
    times = pd.Series([r["latency_ms"] for r in results]) / 1000

    groups = {"all": rows["text"].notna()}
    if "source" in rows:
        groups |= {
            "earlier messages": rows["source"].isna(),
            "with amounts/shops/ids": rows["source"].notna(),
        }
    if "writer" in rows:
        groups |= {
            "your messages": rows["writer"] == "w1",
            "friends' messages": rows["writer"] != "w1",
        }

    print(f"\nServed model on {len(rows)} {args.on} messages")
    for name, mask in groups.items():
        part = [reply for reply, keep in zip(replies, mask, strict=True) if keep]
        s = score_answers(rows[mask], part)
        print(
            f"  {name:24} intent {s['intent']:.1%}  details F1 {s['details_f1']:.1%}  valid {s['valid']:.0%}  ({mask.sum()})"
        )
    print(
        f"  seconds/message {times.median():.2f} typical, {times.quantile(0.95):.2f} slow (p95)"
    )
    print(f"  peak GPU memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")


if __name__ == "__main__":
    main()
