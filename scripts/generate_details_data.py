"""Generate training messages where every detail is chosen in advance.

Qwen is told exactly which product, shop, time, amount or order number to use in each message, so
those labels are right by design. gpt-oss then reads each message without knowing any of this. A
message is kept only if it agrees on the intent and finds no other kind of detail.

Writing style comes from real messages: prompts/style_examples.jsonl and the "style" half of
test.jsonl. The "dev" half is never shown to the writer.

Run from the project folder:  python scripts/generate_details_data.py --rounds 6
Running it again continues where it stopped.
"""

import argparse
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

WRITTEN_FILE = ROOT / "data" / "raw" / "written_v4.jsonl"
OUT_FILE = ROOT / "data" / "raw" / "labelled_v4.jsonl"
PER_CALL = 11
LABELS_PER_CALL = 30

# Kinds of detail that make sense for each intent
PLAN = {
    "order_status": ["item", "time", "order_id", "shop"],
    "cancel_order": ["item", "order_id", "shop", "time"],
    "change_address": ["order_id", "item"],
    "wrong_item": ["swap", "shop", "order_id"],
    "damaged_item": ["item", "shop", "amount"],
    "missing_item": ["item", "shop", "order_id", "amount"],
    "return_item": ["item", "order_id", "shop", "swap", "time"],
    "exchange_item": ["item", "swap", "shop", "order_id"],
    "refund_request": ["item", "amount", "order_id", "shop"],
    "refund_status": ["time", "amount", "order_id", "item"],
    "payment_failed": ["amount", "item", "shop", "time"],
    "coupon_issue": ["shop"],
    "app_issue": ["shop", "time"],
    "talk_to_human": ["order_id", "time"],
}
# Situations the first version handled badly. Every third batch uses one of these.
SITUATIONS = {
    "order_status": ["sees the order marked as delivered, but nothing has arrived"],
    "cancel_order": [
        "wants to cancel and also get the money back, and asks to cancel first"
    ],
    "damaged_item": [
        "got food that is cold or stale, and only complains without asking for anything",
        "complains that the product's quality is bad, without asking for anything",
    ],
    "missing_item": [
        "got the product, but something that should come with it is not in the box"
    ],
    "return_item": [
        "already asked for a return, but the pickup hasn't happened or the seller won't accept it",
        "asks to return it and also wants a refund, and mentions the return first",
    ],
    "exchange_item": [
        "asks for a replacement or else a refund, and mentions the replacement first"
    ],
    "refund_request": [
        "asks for a refund or else a replacement, and mentions the refund first"
    ],
    "coupon_issue": ["added a coupon, but the discount or balance isn't showing"],
    "talk_to_human": ["can't get through to customer care and wants someone to answer"],
}
ITEMS = [
    "khana", "khana", "khaana", "breakfast", "lunch", "dinner", "food", "biryani", "pizza", "momos",
    "dosa", "thali", "roll", "cake", "chai", "doodh", "dudh", "sabzi", "atta", "ande", "bread",
    "chips", "tamatar", "fruits", "shampoo", "facewash", "lipstick", "sunscreen", "jeans", "kurti",
    "tshirt", "shirt", "joote", "shoes", "chappal", "saree", "jacket", "phone", "charger", "earphones",
    "headphone", "laptop bag", "mouse", "keyboard", "usb cable", "power bank", "phone cover", "mixer",
    "bedsheet", "bottle", "tiffin", "lamp", "watch", "books", "toy car", "cricket bat",
]  # fmt: skip
COLOURS = ["red", "blue", "black", "white", "green", "pink", "kaala", "laal", "safed"]
SHOPS = [
    "swiggy", "zomato", "blinkit", "zepto", "flipkart", "amazon", "myntra", "meesho", "bigbasket",
    "nykaa", "ajio", "dominos", "mcdonalds", "burger king", "haldiram", "gupta kirana", "royal bakery",
    "spice garden", "punjabi dhaba", "style point", "fresh mart", "city electronics", "biryani house",
    "annapurna sweets", "sharma store", "krishna general store", "a one shop", "balaji medical",
    "kapoor shoes", "mobile world store", "daily needs shop",
]  # fmt: skip
WAITS = [
    "{} min", "{} mins", "{} minute", "{} ghante", "{} hours", "ek ghanta", "aadha ghanta", "dedh ghanta",
    "do ghante", "{} din", "{} days", "ek hafta", "kal", "kal raat", "subah", "aaj subah", "parso",
]  # fmt: skip
PAST = [
    "{} din pehle", "{} din", "ek hafta pehle", "ek hafta", "do hafte", "kal", "parso", "{} days",
    "pichle hafte", "monday", "10 tareekh",
]  # fmt: skip


def choose(kind: str, intent: str) -> tuple[dict[str, str], str]:
    """Return the label for one kind of detail, and how to ask the writer for it."""
    if kind == "item":
        item = random.choice(ITEMS)
        return {"item": item}, f'the product "{item}"'
    if kind == "swap":  # ordered one thing, got another
        if random.random() < 0.35:
            item, (first, second) = random.choice(ITEMS[28:]), random.sample(COLOURS, 2)
            return {"item": f"{first} {item}", "received": second}, (
                f'they ordered "{first} {item}" but it came in "{second}"'
            )
        item, received = random.sample(ITEMS, 2)
        return {
            "item": item,
            "received": received,
        }, f'they ordered "{item}" but got "{received}"'
    if kind == "shop":
        shop = random.choice(SHOPS)
        shop = random.choice([shop, shop, shop.title()])
        return {"shop": shop}, f'the shop "{shop}"'
    if kind == "time":
        late = intent in (
            "order_status",
            "app_issue",
            "talk_to_human",
            "payment_failed",
        )
        time = random.choice(WAITS if late else PAST).format(
            random.choice([2, 3, 4, 5, 6, 10, 15, 20, 30, 45])
        )
        return {"time": time}, f'the time "{time}"'
    if kind == "amount":
        rupees = random.choice(
            [random.randint(40, 999), random.randint(10, 60) * 50 - 1]
        )
        amount = random.choice(
            ["{}", "{} rs", "rs {}", "{} rupees", "{} rupaye", "₹{}"]
        ).format(rupees)
        return {"amount": amount}, f'the amount "{amount}"'
    digits = "".join(random.choices("123456789", k=random.choice([3, 3, 4, 5, 6, 8])))
    number = random.choice(["{}", "{}", "{}", "#{}", "OD{}", "ORD-{}"]).format(digits)
    said = random.choice(
        ["order no {}", "order number {}", "order id {}", "order {}", "{}"]
    ).format(number)
    return {"order_id": number}, f'the order number, written as "{said}"'


def write_messages(rounds: int, definitions: dict, examples: list[dict]) -> None:
    """Step 1: Qwen writes messages, each using the details it was given."""
    off_limits = [words(row["text"]) for row in read_jsonl(TEST_FILE) + examples]
    started = {(row["intent"], row["round"]) for row in read_jsonl(WRITTEN_FILE)}
    for round_number in range(1, rounds + 1):
        for intent, kinds in PLAN.items():
            if (intent, round_number) in started:
                continue
            situations = SITUATIONS.get(intent) if round_number % 3 == 0 else None
            meaning = random.choice(situations) if situations else definitions[intent]
            needed = []
            for _ in range(PER_CALL):
                amount = random.choices([0, 1, 2, 3], weights=[2, 5, 4, 1])[0]
                picked = random.sample(kinds, min(amount, len(kinds)))
                if "swap" in picked and "item" in picked:
                    picked.remove("item")
                labels, asks = {}, []
                for kind in picked:
                    label, request = choose(kind, intent)
                    labels |= label
                    asks.append(request)
                needed.append(
                    (
                        labels,
                        " and ".join(asks)
                        or "no product, shop, time, amount or number",
                    )
                )
            prompt = writer_prompt(
                intent, {**definitions, intent: meaning}, examples, PER_CALL
            ) + (
                "\n\n## What each message must mention\nMessage 1 follows line 1, message 2 follows line 2, and so on. "
                "Copy the quoted words exactly, but don't put them in quotation marks. Work them in naturally, in "
                "different places. Don't mention any other product, shop, time, amount or order number.\n"
                + "\n".join(
                    f"{n}. {asked}" for n, (_, asked) in enumerate(needed, start=1)
                )
                + "\n"
            )
            texts = ask(WRITER_MODEL, prompt, temperature=0.9, max_tokens=900)
            rows = []
            for text, (labels, _) in zip(texts, needed, strict=False):
                text = (
                    " ".join(text.replace('"', "").split())
                    if isinstance(text, str)
                    else ""
                )
                foreign = any(c.isalpha() and ord(c) > 0x24F for c in text)
                if (
                    not text
                    or foreign
                    or not all(v in text for v in labels.values())
                    or too_close(text, off_limits)
                ):
                    continue
                rows.append(
                    {
                        "text": text,
                        "intent": intent,
                        "round": round_number,
                        "values": labels,
                    }
                )
            with WRITTEN_FILE.open("a", encoding="utf-8", newline="\n") as file:
                file.writelines(
                    json.dumps(row, ensure_ascii=False) + "\n" for row in rows
                )
            print(
                f"round {round_number} {intent:16} {len(rows)} of {PER_CALL} usable",
                flush=True,
            )


def label_messages(definitions: dict) -> None:
    """Step 2: gpt-oss labels each message without being told what was asked for."""
    done = {row["text"] for row in read_jsonl(OUT_FILE)}
    todo = [row for row in read_jsonl(WRITTEN_FILE) if row["text"] not in done]
    random.Random(0).shuffle(
        todo
    )  # so neighbouring messages don't give the intent away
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
                keep = intents[n] == row["intent"] and set(found) <= set(row["values"])
                file.write(
                    json.dumps(
                        {
                            **row,
                            "checked_intent": intents[n],
                            "found": found,
                            "keep": keep,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        print(f"labelled {start + len(batch)} of {len(todo)}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=6, help="batches per intent")
    args = parser.parse_args()
    load_dotenv(ROOT / ".env")
    definitions = read_definitions()
    examples = read_jsonl(PROMPTS / "style_examples.jsonl")
    examples += [row for row in read_jsonl(TEST_FILE) if row.get("role") == "style"]
    write_messages(args.rounds, definitions, examples)
    label_messages(definitions)
    rows = read_jsonl(OUT_FILE)
    print(
        f"\n{sum(row['keep'] for row in rows)} of {len(rows)} messages passed both checks"
    )


if __name__ == "__main__":
    main()
