"""Generate Hinglish support messages for TRAINING, using an open model on Groq.

Needs GROQ_API_KEY in .env. New messages are added to the end of the output file.

Run from the project folder, for example:
  python scripts/generate_support_data.py --model openai/gpt-oss-120b --per-call 20 --out data/support/generated.jsonl
"""

import argparse
import json
import os
import random
import re
import time
from pathlib import Path

import httpx
from check_test_set import ENTITIES, INTENTS
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
PROMPT_FILE = ROOT / "prompts" / "generate_support_data.md"
LABELS_FILE = ROOT / "data" / "support" / "LABELS.md"
URL = "https://api.groq.com/openai/v1/chat/completions"

WRITERS = [
    "an angry college student who types fast, with short forms and no punctuation",
    "a polite middle-aged parent who is new to these apps",
    "an office worker who mixes in a lot of English",
    "someone who writes mostly Hindi words and very little English",
    "an impatient person who sends very short messages",
    "a worried first-time customer who explains too much",
    "a sarcastic regular customer who has had this problem before",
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


def build_prompt(intent: str, definitions: dict[str, str], n: int) -> str:
    others = "\n".join(
        f"- the customer {definitions[i]}" for i in INTENTS if i != intent
    )
    prompt = PROMPT_FILE.read_text(encoding="utf-8")
    # str.replace, not str.format: the prompt contains JSON braces
    for name, value in {
        "{n}": str(n),
        "{definition}": definitions[intent],
        "{writer}": random.choice(WRITERS),
        "{category}": random.choice(CATEGORIES),
        "{other_intents}": others,
    }.items():
        prompt = prompt.replace(name, value)
    return prompt


def ask(model: str, prompt: str) -> str:
    """Send one prompt, waiting and retrying when Groq's rate limit is hit."""
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 1.0,
        "max_completion_tokens": 900,  # the free tier allows Qwen about 1000 a minute
        "reasoning_effort": "none" if model.startswith("qwen") else "low",
    }
    headers = {"Authorization": f"Bearer {os.environ['GROQ_API_KEY'].strip()}"}
    for _ in range(5):
        response = httpx.post(URL, json=body, headers=headers, timeout=120)
        if response.status_code != 429:
            break
        wait = float(response.headers.get("retry-after", 20))
        if wait > 120:
            break  # the daily limit is used up, so waiting won't help
        print(f"  rate limit, waiting {wait:.0f}s")
        time.sleep(wait + 1)
    if response.is_error:
        raise SystemExit(f"Groq error {response.status_code}: {response.text[:300]}")
    return response.json()["choices"][0]["message"]["content"] or ""


def parse(reply: str) -> list[dict]:
    """Return the usable messages in a reply, dropping any that break the rules."""
    try:
        items = json.loads(reply[reply.index("[") : reply.rindex("]") + 1])
    except ValueError:
        return []
    good = []
    for item in items:
        if not isinstance(item, dict) or not isinstance(item.get("text"), str):
            continue
        text, entities = item["text"].strip(), item.get("entities") or {}
        if not text or re.search(r"[\u0900-\u097F]", text):  # empty, or Devanagari
            continue
        if not isinstance(entities, dict):
            continue
        if all(
            k in ENTITIES and isinstance(v, str) and v and v in text
            for k, v in entities.items()
        ):
            good.append({"text": text, "entities": entities})
    return good


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--per-call", type=int, default=20, help="messages to ask for in one call"
    )
    parser.add_argument("--rounds", type=int, default=1, help="calls per intent")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    load_dotenv(ROOT / ".env")
    definitions = read_definitions()
    total = 0
    for _ in range(args.rounds):
        for intent in INTENTS:
            messages = parse(
                ask(args.model, build_prompt(intent, definitions, args.per_call))
            )
            print(f"{intent:16} {len(messages)}/{args.per_call} usable")
            total += len(messages)
            with args.out.open("a", encoding="utf-8", newline="\n") as file:
                for message in messages:
                    row = {
                        "text": message["text"],
                        "intent": intent,
                        "entities": message["entities"],
                        "model": args.model,
                    }
                    file.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"\nAdded {total} messages to {args.out}")


if __name__ == "__main__":
    main()
