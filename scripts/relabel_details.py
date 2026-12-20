"""Redo the details (item, time, ...) in the training data with stricter rules.

The rules are in prompts/label_details.md. Intents aren't changed. Finished messages are saved
in details.jsonl as it goes, so running it again continues where it stopped.

Run from the project folder:  python scripts/relabel_details.py
"""

import json

from dotenv import load_dotenv
from generate_support_data import (
    LABEL_MODEL,
    ROOT,
    ask,
    clean_entities,
    fill,
    read_jsonl,
)
from support_data import TRAIN_FILE

DONE_FILE = TRAIN_FILE.parent / "details.jsonl"
PER_CALL = 35


def main() -> None:
    load_dotenv(ROOT / ".env")
    rows = read_jsonl(TRAIN_FILE)
    done = {row["text"] for row in read_jsonl(DONE_FILE)}
    todo = [row for row in rows if row["text"] not in done]

    for start in range(0, len(todo), PER_CALL):
        batch = todo[start : start + PER_CALL]
        messages = "\n".join(
            f"{n}. [{row['intent']}] {row['text']}" for n, row in enumerate(batch, 1)
        )
        reply = ask(
            LABEL_MODEL,
            fill("label_details.md", {"messages": messages}),
            temperature=0,
            max_tokens=4000,
        )
        found = {
            x.get("number"): x.get("entities") for x in reply if isinstance(x, dict)
        }
        with DONE_FILE.open("a", encoding="utf-8", newline="\n") as file:
            for number, row in enumerate(batch, 1):
                if number in found:  # a skipped message is tried again on the next run
                    entities = clean_entities(row["text"], found[number])
                    file.write(
                        json.dumps(
                            {"text": row["text"], "entities": entities},
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
        print(
            f"{start + len(batch)}/{len(todo)} sent, {len(found)} of {len(batch)} answered",
            flush=True,
        )
    print("Finished")


if __name__ == "__main__":
    main()
