"""Generate Hinglish support messages for TRAINING, using two open models on Groq.

One model writes messages for an intent. A second model labels each message without being
told which intent was asked for. Only messages where the two agree are kept.

Needs GROQ_API_KEY in .env. New messages are added to the end of the output file.

Run from the project folder, for example:
  python scripts/generate_support_data.py --out data/support/generated.jsonl --per-intent 110
"""

import argparse
import json
import os
import random
import re
import time
from collections import Counter
from pathlib import Path

import httpx
from check_test_set import ENTITIES, INTENTS, TEST_FILE
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
PROMPTS = ROOT / "prompts"
LABELS_FILE = ROOT / "data" / "support" / "LABELS.md"
URL = "https://api.groq.com/openai/v1/chat/completions"

WRITER_MODEL = "qwen/qwen3.8-27b"  # sounds the most natural
LABEL_MODEL = "openai/gpt-oss-120b"  # follows the rules the best

WRITERS = [
    "an angry college student who types fast, with short forms and no punctuation",
    "a polite middle-aged parent who is new to these apps",
    "an office worker who mixes in a lot of English",
    "someone who writes mostly Hindi words and very little English",
    "an impatient person who sends very short messages",
    "a worried first-time customer who explains a lot",
    "a regular customer who is annoyed but calm",
    "someone typing carelessly on a phone, with many spelling mistakes",
]
CATEGORIES = [
    "restaurant food",
    "groceries",
    "clothes or shoes",
    "electronics",
    "home items",
    "beauty products",
]


# Too vague to be a useful entity value
GENERIC = {"item", "order", "product", "saman", "time", "shop"}


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def read_definitions() -> dict[str, str]:
    """Read only the intent table. Examples elsewhere in LABELS.md come from the test set."""
    rows = re.findall(
        r"^\| `(\w+)` \| (.+?) \|$", LABELS_FILE.read_text(encoding="utf-8"), re.M
    )
    definitions = {name: text for name, text in rows if name in INTENTS}
    missing = set(INTENTS) - set(definitions)
    if missing:
        raise ValueError(f"LABELS.md has no definition for {sorted(missing)}")
    return definitions


def fill(prompt_file: str, values: dict[str, str]) -> str:
    """Fill in the {name} parts. Not str.format, because the prompts contain JSON braces."""
    prompt = (PROMPTS / prompt_file).read_text(encoding="utf-8")
    for name, value in values.items():
        prompt = prompt.replace("{" + name + "}", value)
    return prompt


def writer_prompt(
    intent: str, definitions: dict[str, str], examples: list[dict], n: int
) -> str:
    same = [e["text"] for e in examples if e["intent"] == intent]
    same = random.sample(same, min(3, len(same)))
    other = [e["text"] for e in examples if e["intent"] != intent]
    chosen = same + random.sample(other, 5)
    random.shuffle(chosen)
    return fill(
        "generate_support_data.md",
        {
            "examples": "\n".join(f"- {text}" for text in chosen),
            "n": str(n),
            "definition": definitions[intent],
            "writer": random.choice(WRITERS),
            "category": random.choice(CATEGORIES),
            "other_intents": "\n".join(
                f"- the customer {definitions[i]}" for i in INTENTS if i != intent
            ),
        },
    )


def label_prompt(texts: list[str], definitions: dict[str, str]) -> str:
    return fill(
        "label_support_data.md",
        {
            "intents": "\n".join(
                f"- {i}: the customer {definitions[i]}" for i in INTENTS
            ),
            "messages": "\n".join(
                f"{n}. {text}" for n, text in enumerate(texts, start=1)
            ),
        },
    )


def ask(model: str, prompt: str, temperature: float, max_tokens: int) -> list:
    """Send one prompt and return the JSON list in the reply ([] if there isn't one)."""
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_completion_tokens": max_tokens,
        "reasoning_effort": "none" if model.startswith("qwen") else "low",
    }
    headers = {"Authorization": f"Bearer {os.environ['GROQ_API_KEY'].strip()}"}
    for _ in range(8):
        try:
            response = httpx.post(URL, json=body, headers=headers, timeout=120)
        except httpx.TransportError:  # the internet dropped for a moment
            time.sleep(10)
            continue
        if response.status_code != 429:
            break
        wait = float(response.headers.get("retry-after", 20))
        if wait > 120:
            raise SystemExit("Groq's limit is used up. Run the same command again tomorrow.")
        time.sleep(wait + 1)
    else:
        raise SystemExit("Groq isn't answering. Run the same command again later.")
    if response.is_error:
        raise SystemExit(f"Groq error {response.status_code}: {response.text[:300]}")
    reply = response.json()["choices"][0]["message"]["content"] or ""
    try:
        return json.loads(reply[reply.index("[") : reply.rindex("]") + 1])
    except ValueError:
        return []


def words(text: str) -> frozenset[str]:
    return frozenset(re.findall(r"\w+", text.lower()))


def too_close(text: str, others: list[frozenset[str]]) -> bool:
    """True if 60% or more of the words are shared with one of the other messages."""
    mine = words(text)
    return any(len(mine & other) >= 0.6 * len(mine | other) for other in others)


def clean_entities(text: str, entities) -> dict[str, str]:
    """Keep only allowed entities that are copied exactly from the message."""
    if not isinstance(entities, dict):
        return {}
    return {
        k: v
        for k, v in entities.items()
        if k in ENTITIES and isinstance(v, str) and v and v in text and v.lower() not in GENERIC
    }


def make_batch(
    intent: str,
    n: int,
    definitions: dict[str, str],
    examples: list[dict],
    off_limits: list[frozenset[str]],
    seen: set[frozenset[str]],
) -> list[dict]:
    """Write n messages for one intent and return the ones that pass every check."""
    texts = []
    prompt = writer_prompt(intent, definitions, examples, n)
    for text in ask(WRITER_MODEL, prompt, temperature=0.9, max_tokens=900):
        text = " ".join(text.split()) if isinstance(text, str) else ""
        if not words(text) or re.search(r"[\u0900-\u097F]", text):
            continue  # empty, or in Devanagari
        if words(text) in seen or too_close(text, off_limits):
            print(f"  repeat or too close: {text}")
            continue
        seen.add(words(text))
        texts.append(text)
    if not texts:
        return []

    labels = ask(LABEL_MODEL, label_prompt(texts, definitions), temperature=0, max_tokens=3000)
    by_number = {x.get("number"): x for x in labels if isinstance(x, dict)}
    rows = []
    for number, text in enumerate(texts, start=1):
        label = by_number.get(number, {})
        if label.get("intent") != intent:
            print(f"  dropped, looks like {label.get('intent')}: {text}")
            continue
        entities = clean_entities(text, label.get("entities"))
        rows.append({"text": text, "intent": intent, "entities": entities})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--per-intent", type=int, default=110, help="messages wanted per intent")
    parser.add_argument("--per-call", type=int, default=15, help="messages to ask for at once")
    args = parser.parse_args()

    load_dotenv(ROOT / ".env")
    definitions = read_definitions()
    examples = read_jsonl(PROMPTS / "style_examples.jsonl")
    # Never train on something close to the test set, or on copies of the style examples.
    off_limits = [words(row["text"]) for row in read_jsonl(TEST_FILE) + examples]
    done = read_jsonl(args.out)
    seen = {words(row["text"]) for row in done}
    counts = Counter(row["intent"] for row in done)

    empty = 0
    while True:
        # Always work on the intent with the fewest messages, so stopping early stays balanced.
        intent = min(INTENTS, key=lambda i: counts[i])
        if counts[intent] >= args.per_intent:
            break
        rows = make_batch(intent, args.per_call, definitions, examples, off_limits, seen)
        with args.out.open("a", encoding="utf-8", newline="\n") as file:
            for row in rows:
                file.write(json.dumps(row, ensure_ascii=False) + "\n")
        counts[intent] += len(rows)
        print(f"{intent:16} +{len(rows):2}  now {counts[intent]}/{args.per_intent}", flush=True)
        empty = 0 if rows else empty + 1
        if empty == 5:
            raise SystemExit(f"5 empty batches in a row, last for {intent}. Check the prompt.")
    print(f"\nDone: {sum(counts.values())} messages in {args.out}")


if __name__ == "__main__":
    main()
