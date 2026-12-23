"""Score a large hosted model on the same messages as ours, one message per request.

Works with any provider that offers an OpenAI-style API. The default is Gemini, which had no part
in writing or labelling our data. Replies are saved in data/raw/llm_replies, so running it again
continues where it stopped and never pays for the same message twice.

Needs GEMINI_API_KEY in .env. Run from the project folder:
  python scripts/compare_llm.py --on validation --limit 10   (a quick try)
  python scripts/compare_llm.py --on test
"""

import argparse
import json
import os
import re
import time

import httpx
import pandas as pd
from check_test_set import TEST_FILE
from dotenv import load_dotenv
from generate_support_data import ROOT, fill, read_definitions, read_jsonl
from support_data import load_split, score_answers

SAVE_DIR = ROOT / "data" / "raw" / "llm_replies"


def ask(url: str, key: str, model: str, prompt: str, effort: str) -> dict:
    """Return the reply, how long it took and how many tokens it used."""
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "reasoning_effort": effort,
        "max_completion_tokens": 2000,
    }
    for _ in range(6):
        start = time.perf_counter()
        try:
            response = httpx.post(
                f"{url.rstrip('/')}/chat/completions",
                json=body,
                headers={"Authorization": f"Bearer {key}"},
                timeout=120,
            )
        except httpx.TransportError:  # the internet dropped for a moment
            time.sleep(5)
            continue
        if response.status_code not in (429, 500, 502, 503):
            break
        wait = float(response.headers.get("retry-after", 15))
        if wait > 120:
            raise SystemExit("The limit is used up. Run the same command again later.")
        time.sleep(wait + 1)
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--on", choices=["validation", "test"], required=True)
    parser.add_argument("--model", default="gemini-helium")
    parser.add_argument(
        "--url", default="https://generativelanguage.googleapis.com/v1beta/openai/"
    )
    parser.add_argument(
        "--key-name", default="GEMINI_API_KEY", help="which key in .env to use"
    )
    parser.add_argument(
        "--effort", default="low", help="how much the model thinks first"
    )
    parser.add_argument(
        "--price-in", type=float, default=1.50, help="dollars per million input tokens"
    )
    parser.add_argument(
        "--price-out",
        type=float,
        default=7.50,
        help="dollars per million output tokens",
    )
    parser.add_argument("--limit", type=int, help="only use the first few messages")
    args = parser.parse_args()

    load_dotenv(ROOT / ".env")
    key = os.environ.get(args.key_name, "").strip()
    if not key:
        raise SystemExit(f"Add {args.key_name} to .env first.")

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
    save_file = (
        SAVE_DIR / f"{re.sub(r'[^A-Za-z0-9.-]+', '_', args.model)}_{args.effort}.jsonl"
    )
    saved = {row["text"]: row for row in read_jsonl(save_file)}
    for number, text in enumerate(rows["text"], start=1):
        if text in saved:
            continue
        prompt = fill("compare_llm.md", {"intents": intents, "message": text})
        saved[text] = {
            "text": text,
            **ask(args.url, key, args.model, prompt, args.effort),
        }
        with save_file.open("a", encoding="utf-8", newline="\n") as file:
            file.write(json.dumps(saved[text], ensure_ascii=False) + "\n")
        if number % 20 == 0:
            print(f"{number}/{len(rows)}", flush=True)

    results = pd.DataFrame([saved[text] for text in rows["text"]])
    scores = score_answers(rows, [json_part(reply) for reply in results["reply"]])
    cost = (
        results["input_tokens"].mean() * args.price_in
        + results["output_tokens"].mean() * args.price_out
    )
    print(f"\n{args.model} (effort {args.effort}) on {len(rows)} {args.on} messages")
    print(
        f"  intent {scores['intent']:.1%}  details F1 {scores['details_f1']:.1%}  valid {scores['valid']:.0%}"
    )
    print(
        f"  seconds/message {results['seconds'].median():.2f} typical, {results['seconds'].quantile(0.95):.2f} slow (p95)"
    )
    print(
        f"  tokens/message {results['input_tokens'].mean():.0f} in, {results['output_tokens'].mean():.0f} out"
    )
    print(f"  cost per 1,000 messages ${cost / 1000:.2f} at paid prices")


if __name__ == "__main__":
    main()
