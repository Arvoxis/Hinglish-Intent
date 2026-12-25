"""Score large hosted models on the same messages as ours, one message per request.

Neither model had any part in writing or labelling our data. Replies are saved in
data/raw/llm_replies, so running it again continues where it stopped and never pays for the
same message twice.

Needs GEMINI_API_KEY or SARVAM_API_KEY in .env. Run from the project folder:
  python scripts/compare_llm.py gemini --on validation --limit 10   (a quick try)
  python scripts/compare_llm.py sarvam --on test
  python scripts/compare_llm.py gemini --on test --group 20   (for a small daily limit)
"""

import argparse
import json
import os
import random
import re
import time

import httpx
import pandas as pd
from check_test_set import TEST_FILE
from dotenv import load_dotenv
from generate_support_data import ROOT, fill, read_definitions, read_jsonl
from support_data import load_split, score_answers

SAVE_DIR = ROOT / "data" / "raw" / "llm_replies"

# Prices are per million tokens, checked on 2026-12-23
PROVIDERS = {
    "gemini": {
        "model": "gemini-helium",
        "url": "https://generativelanguage.googleapis.com/v1beta/openai",
        "key": "GEMINI_API_KEY",
        "price": ("$", 1.50, 7.50),
    },
    "sarvam": {
        "model": "sarvam-105b",
        "url": "https://api.sarvam.ai/v2",
        "key": "SARVAM_API_KEY",
        "price": ("₹", 10, 25),
    },
    "groq": {  # only for trying the script: these models helped make our data
        "model": "openai/gpt-oss-20b",
        "url": "https://api.groq.com/openai/v1",
        "key": "GROQ_API_KEY",
        "price": ("$", 0, 0),
    },
}


def ask(url: str, key: str, model: str, prompt: str, effort: str, max_tokens: int = 8000) -> dict:
    """Return the reply, how long it took and how many tokens it used."""
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "reasoning_effort": effort,
        "max_tokens": max_tokens,  # hidden thinking counts too; 2000 cut some answers off
    }
    for attempt in range(15):
        start = time.perf_counter()
        try:
            response = httpx.post(
                f"{url}/chat/completions",
                json=body,
                headers={"Authorization": f"Bearer {key}"},
                timeout=120,
            )
        except httpx.TransportError:  # the internet dropped for a moment
            time.sleep(5)
            continue
        if response.status_code not in (429, 500, 502, 503):
            break
        # wait 5s, 10s, 20s, 40s, then a minute each time, unless the service says how long
        wait = float(response.headers.get("retry-after", min(5 * 2**attempt, 60)))
        if wait > 120 or "per day" in response.text:
            raise SystemExit("The limit is used up. Run the same command again later.")
        reason = "rate limit" if response.status_code == 429 else "service is busy"
        print(f"  {reason}, waiting {wait:.0f}s", flush=True)
        time.sleep(wait)
    else:
        raise SystemExit(
            "The service keeps refusing. Run the same command again later."
        )
    if response.is_error:
        raise SystemExit(f"Error {response.status_code}: {response.text[:400]}")
    data = response.json()
    usage = data.get("usage") or {}
    tokens_in = usage.get("prompt_tokens", 0)
    return {
        "reply": data["choices"][0]["message"].get("content") or "",
        "seconds": time.perf_counter() - start,
        "input_tokens": tokens_in,
        # total minus input also counts hidden thinking, which is billed as output
        "output_tokens": usage.get("total_tokens", 0) - tokens_in,
    }


def json_part(reply: str) -> str:
    """Drop ```json fences or extra words around the JSON."""
    found = re.search(r"\{.*\}", reply, re.S)
    return found.group() if found else ""


def ask_group(texts: list[str], intents: str, *provider) -> dict[str, str]:
    """Send several messages in one request. Returns {message: reply} for those answered."""
    rules = fill("compare_llm.md", {"intents": intents}).split("## Message")[0]
    numbered = "\n".join(f"{n}. {text}" for n, text in enumerate(texts, start=1))
    prompt = (
        f"{rules}## Messages\nJudge each message on its own. They are from different customers.\n{numbered}\n\n"
        "Return only a JSON array with one element per message, with no other text:\n"
        '[{"number": 1, "intent": "...", "entities": {"item": "..."}}]\n'
        "Use {} for entities when there are none."
    )
    reply = ask(*provider[:3], prompt, provider[3], max_tokens=30000)["reply"]
    try:
        answers = json.loads(reply[reply.index("[") : reply.rindex("]") + 1])
    except ValueError:
        return {}
    by_number = {a.get("number"): a for a in answers if isinstance(a, dict)}
    return {text: json.dumps(by_number[n], ensure_ascii=False) for n, text in enumerate(texts, start=1) if n in by_number}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("provider", choices=PROVIDERS)
    parser.add_argument("--on", choices=["validation", "test"], required=True)
    parser.add_argument(
        "--effort", default="low", help="how much the model thinks first"
    )
    parser.add_argument("--limit", type=int, help="only use the first few messages")
    parser.add_argument("--group", type=int, default=1, help="messages per request")
    args = parser.parse_args()
    provider = PROVIDERS[args.provider]
    model, url, key_name = provider["model"], provider["url"], provider["key"]
    currency, price_in, price_out = provider["price"]

    load_dotenv(ROOT / ".env")
    key = os.environ.get(key_name, "").strip()
    if not key:
        raise SystemExit(f"Add {key_name} to .env first.")

    rows = (
        load_split()[1]
        if args.on == "validation"
        else pd.read_json(TEST_FILE, lines=True)
    )
    if args.limit:
        rows = rows.head(args.limit)
    intents = "\n".join(
        f"- {name}: the customer {text}" for name, text in read_definitions().items()
    )

    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    group = f"_group{args.group}" if args.group > 1 else ""
    save_file = (
        SAVE_DIR / f"{re.sub(r'[^A-Za-z0-9.-]+', '_', model)}_{args.effort}{group}.jsonl"
    )
    saved = {row["text"]: row for row in read_jsonl(save_file)}
    if args.group > 1:
        todo = [text for text in rows["text"] if text not in saved]
        random.Random(0).shuffle(todo)  # so neighbouring messages don't hint at each other
        for start in range(0, len(todo), args.group):
            batch = todo[start : start + args.group]
            replies = ask_group(batch, intents, url, key, model, args.effort)
            with save_file.open("a", encoding="utf-8", newline="\n") as file:
                for text, reply in replies.items():
                    saved[text] = {"text": text, "reply": reply}
                    file.write(json.dumps(saved[text], ensure_ascii=False) + "\n")
            print(f"{len(replies)} of {len(batch)} answered", flush=True)
        if missing := sum(text not in saved for text in rows["text"]):
            raise SystemExit(f"{missing} messages got no answer. Run the same command again.")

    for number, text in enumerate(rows["text"], start=1):
        if text in saved:
            continue
        prompt = fill("compare_llm.md", {"intents": intents, "message": text})
        saved[text] = {
            "text": text,
            **ask(url, key, model, prompt, args.effort),
        }
        with save_file.open("a", encoding="utf-8", newline="\n") as file:
            file.write(json.dumps(saved[text], ensure_ascii=False) + "\n")
        if number % 20 == 0:
            print(f"{number}/{len(rows)}", flush=True)

    results = pd.DataFrame([saved[text] for text in rows["text"]])
    scores = score_answers(rows, [json_part(reply) for reply in results["reply"]])
    print(f"\n{model} (effort {args.effort}) on {len(rows)} {args.on} messages")
    print(
        f"  intent {scores['intent']:.1%}  details F1 {scores['details_f1']:.1%}  valid {scores['valid']:.0%}"
    )
    if args.group > 1:
        return  # speed and cost only mean something with one message per request
    cost = (
        results["input_tokens"].mean() * price_in
        + results["output_tokens"].mean() * price_out
    )
    print(
        f"  seconds/message {results['seconds'].median():.2f} typical, {results['seconds'].quantile(0.95):.2f} slow (p95)"
    )
    print(
        f"  tokens/message {results['input_tokens'].mean():.0f} in, {results['output_tokens'].mean():.0f} out"
    )
    print(f"  cost per 1,000 messages {currency}{cost / 1000:.2f} at paid prices")


if __name__ == "__main__":
    main()
