"""Check data/support/test.jsonl for mistakes and count messages per intent.

Run from the project folder:  python scripts/check_test_set.py
"""

import json
import sys
from collections import Counter
from pathlib import Path

TEST_FILE = Path(__file__).resolve().parent.parent / "data" / "support" / "test.jsonl"

# Meanings are in data/support/LABELS.md
INTENTS = [
    "order_status", "cancel_order", "change_address", "wrong_item", "damaged_item",
    "missing_item", "return_item", "exchange_item", "refund_request", "refund_status", "payment_failed",
    "coupon_issue", "app_issue", "talk_to_human",
]  # fmt: skip
ENTITIES = ["item", "received", "shop", "time", "amount", "order_id"]


def check(lines: list[str]) -> tuple[list[dict], list[str]]:
    """Return the readable messages and a list of problems."""
    rows, problems = [], []
    seen_ids, seen_texts = set(), set()

    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            problems.append(f"line {number}: not valid JSON ({error.msg})")
            continue
        if not isinstance(row, dict) or not str(row.get("text", "")).strip():
            problems.append(f"line {number}: no text")
            continue
        rows.append(row)

        if row.get("id") is None or row["id"] in seen_ids:
            problems.append(f"line {number}: id is missing or already used")
        seen_ids.add(row.get("id"))

        text = row["text"].lower().strip()
        if text in seen_texts:
            problems.append(f"line {number}: this message is already in the file")
        seen_texts.add(text)

        if not row.get("writer"):
            problems.append(f"line {number}: no writer")
        if "intent" in row and row["intent"] not in INTENTS:
            problems.append(f"line {number}: unknown intent {row['intent']!r}")
        for name, value in row.get("entities", {}).items():
            if name not in ENTITIES:
                problems.append(f"line {number}: unknown entity {name!r}")
            if value not in row["text"]:
                problems.append(f"line {number}: {value!r} is not in the message")

    return rows, problems


def main() -> None:
    rows, problems = check(TEST_FILE.read_text(encoding="utf-8").splitlines())

    counts = Counter(row.get("intent") for row in rows)
    print(
        f"{len(rows)} messages from {len({row.get('writer') for row in rows})} writer(s)\n"
    )
    for intent in INTENTS:
        print(f"  {intent:16} {counts[intent]}")
    print(f"  {'(no label yet)':16} {counts[None]}")

    if problems:
        print("\nFix these:")
        for problem in problems:
            print(f"  {problem}")
        sys.exit(1)
    print("\nNo mistakes found.")


if __name__ == "__main__":
    main()
