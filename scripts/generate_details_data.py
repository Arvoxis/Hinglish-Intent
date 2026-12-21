"""Generate training messages that mention amounts, shops and order numbers.

The first training set had almost none of these. Each message is given the exact value it must
use, so those labels are known to be right. The intent is still checked by the second model,
which also labels the other details (item, time, received).

Run from the project folder:  python scripts/generate_details_data.py
Running it again continues where it stopped.
"""

import json
import random

from dotenv import load_dotenv
from generate_support_data import (
    LABEL_MODEL,
    PROMPTS,
    ROOT,
    TEST_FILE,
    WRITER_MODEL,
    ask,
    clean_entities,
    fill,
    label_prompt,
    read_definitions,
    read_jsonl,
    too_close,
    words,
    writer_prompt,
)

WRITTEN_FILE = ROOT / "data" / "raw" / "details_written.jsonl"
OUT_FILE = ROOT / "data" / "support" / "details_generated.jsonl"
PER_CALL = 11
LABELS_PER_CALL = 30

# Which values make sense for each intent
PLAN = {
    "order_status": ["order_id", "shop"],
    "cancel_order": ["order_id", "shop"],
    "change_address": ["order_id"],
    "wrong_item": ["shop", "order_id"],
    "damaged_item": ["shop", "amount"],
    "missing_item": ["shop", "amount"],
    "return_item": ["order_id", "shop", "amount"],
    "exchange_item": ["shop", "order_id"],
    "refund_request": ["amount", "order_id", "shop"],
    "refund_status": ["amount", "order_id"],
    "payment_failed": ["amount", "shop"],
    "talk_to_human": ["order_id"],
}
SHOPS = [
    "swiggy", "zomato", "blinkit", "zepto", "flipkart", "amazon", "myntra", "meesho", "bigbasket",
    "nykaa", "ajio", "dominos", "mcdonalds", "burger king", "pizza hut", "subway", "haldiram",
    "gupta kirana", "royal bakery", "spice garden", "new punjabi dhaba", "style point",
    "fresh mart", "city electronics", "biryani house", "annapurna sweets",
]  # fmt: skip


def random_value(kind: str) -> str:
    if kind == "shop":
        shop = random.choice(SHOPS)
        return random.choice([shop, shop.title()])
    if kind == "amount":
        rupees = random.choice(
            [random.randint(40, 999), random.randint(10, 60) * 50 - 1]
        )
        return random.choice(
            ["{}", "{} rs", "rs {}", "{} rupees", "{} rupaye", "₹{}"]
        ).format(rupees)
    digits = "".join(random.choices("0123456789", k=random.choice([5, 6, 8])))
    return random.choice(["{}", "{}", "#{}", "OD{}", "ORD-{}"]).format(digits)


def write_messages(definitions: dict, examples: list[dict]) -> None:
    """Step 1: Qwen writes messages, each using the values it was given."""
    off_limits = [words(row["text"]) for row in read_jsonl(TEST_FILE) + examples]
    started = {(row["intent"], row["round"]) for row in read_jsonl(WRITTEN_FILE)}
    for round_number in (1, 2):
        for intent, kinds in PLAN.items():
            if (intent, round_number) in started:
                continue
            needed = []
            for _ in range(PER_CALL):
                chosen = random.sample(
                    kinds, 2 if len(kinds) > 1 and random.random() < 0.3 else 1
                )
                needed.append({kind: random_value(kind) for kind in chosen})
            lines = [
                f"{n}. "
                + " and ".join(
                    f'{kind.replace("_", " ")} "{value}"'
                    for kind, value in values.items()
                )
                for n, values in enumerate(needed, start=1)
            ]
            prompt = writer_prompt(intent, definitions, examples, PER_CALL) + (
                "\n\n## Values to use\nMessage 1 must contain the value on line 1, message 2 the value on line 2, "
                "and so on. Copy each value exactly, and work it in naturally, in different places in the message. "
                "An amount is money the customer paid or should get back, not a discount.\n"
                + "\n".join(lines)
                + "\n"
            )
            texts = ask(WRITER_MODEL, prompt, temperature=0.9, max_tokens=900)
            rows = []
            for text, values in zip(texts, needed, strict=False):
                text = " ".join(text.split()) if isinstance(text, str) else ""
                foreign = any(c.isalpha() and ord(c) > 0x24F for c in text)
                if (
                    foreign
                    or not all(value in text for value in values.values())
                    or too_close(text, off_limits)
                ):
                    continue
                rows.append(
                    {
                        "text": text,
                        "intent": intent,
                        "round": round_number,
                        "values": values,
                    }
                )
            with WRITTEN_FILE.open("a", encoding="utf-8", newline="\n") as file:
                file.writelines(
                    json.dumps(row, ensure_ascii=False) + "\n" for row in rows
                )
            print(
                f"{intent:16} {len(rows)} of {PER_CALL} used their values", flush=True
            )


def label_messages(definitions: dict) -> None:
    """Step 2: gpt-oss checks the intent without being told it, and labels the other details."""
    done = {row["text"] for row in read_jsonl(OUT_FILE)}
    todo = [row for row in read_jsonl(WRITTEN_FILE) if row["text"] not in done]
    random.shuffle(todo)  # so neighbouring messages don't give the intent away
    for start in range(0, len(todo), LABELS_PER_CALL):
        batch = todo[start : start + LABELS_PER_CALL]
        reply = ask(
            LABEL_MODEL,
            label_prompt([row["text"] for row in batch], definitions),
            0,
            4000,
        )
        intents = {
            x.get("number"): x.get("intent") for x in reply if isinstance(x, dict)
        }
        messages = "\n".join(
            f"{n}. [{row['intent']}] {row['text']}" for n, row in enumerate(batch, 1)
        )
        reply = ask(
            LABEL_MODEL, fill("label_details.md", {"messages": messages}), 0, 4000
        )
        details = {
            x.get("number"): x.get("entities") for x in reply if isinstance(x, dict)
        }
        with OUT_FILE.open("a", encoding="utf-8", newline="\n") as file:
            for n, row in enumerate(batch, 1):
                if n not in intents or n not in details:
                    continue  # tried again on the next run
                found = clean_entities(row["text"], details[n])
                entities = {
                    k: v for k, v in found.items() if k in ("item", "received", "time")
                }
                entities |= row["values"]  # these are known, so they win
                result = {
                    "text": row["text"],
                    "intent": row["intent"],
                    "checked_intent": intents[n],
                    "entities": entities,
                }
                file.write(json.dumps(result, ensure_ascii=False) + "\n")
        print(f"labelled {start + len(batch)} of {len(todo)}", flush=True)


def main() -> None:
    load_dotenv(ROOT / ".env")
    definitions = read_definitions()
    write_messages(definitions, read_jsonl(PROMPTS / "style_examples.jsonl"))
    label_messages(definitions)
    rows = read_jsonl(OUT_FILE)
    agreed = sum(row["intent"] == row["checked_intent"] for row in rows)
    print(f"\n{agreed} of {len(rows)} messages have an intent both models agree on")


if __name__ == "__main__":
    main()
