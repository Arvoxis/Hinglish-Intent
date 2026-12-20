"""Score the fine-tuned model on the validation messages or on the real test messages.

Run from the project folder:
  python scripts/evaluate.py --on validation
  python scripts/evaluate.py --on test
"""

import argparse
import time
from pathlib import Path

import pandas as pd
import torch
import yaml
from check_test_set import TEST_FILE
from compare_models import answer_all, load_model
from peft import PeftModel
from support_data import load_split, score_answers, to_prompt

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--on", choices=["validation", "test"], required=True)
    args = parser.parse_args()

    cfg = yaml.safe_load(
        (ROOT / "configs" / "finetune.yaml").read_text(encoding="utf-8")
    )
    rows = (
        load_split()[1]
        if args.on == "validation"
        else pd.read_json(TEST_FILE, lines=True)
    )
    prompts = [to_prompt(text) for text in rows["text"]]

    tokenizer, model = load_model(cfg["model"])
    model = PeftModel.from_pretrained(model, ROOT / cfg["output"] / "best").eval()

    answer_all(
        tokenizer, model, prompts[:1], batch_size=1
    )  # warm up, so it isn't timed
    replies, times = [], []
    for prompt in prompts:  # one at a time, like real customers
        start = time.perf_counter()
        replies += answer_all(tokenizer, model, [prompt], batch_size=1)
        times.append(time.perf_counter() - start)

    scores = score_answers(rows, replies)
    print(f"\nFine-tuned {cfg['model']} on {len(rows)} {args.on} messages")
    print(f"  valid answers     {scores['valid']:.1%}")
    print(
        f"  intent accuracy   {scores['intent']:.1%} ({round(scores['intent'] * len(rows))} of {len(rows)})"
    )
    print(f"  details F1        {scores['details_f1']:.1%}")
    print(
        f"  seconds/message   {pd.Series(times).median():.2f} typical, {pd.Series(times).quantile(0.95):.2f} slow (p95)"
    )
    print(f"  peak GPU memory   {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
    if "writer" in rows:
        for name, mine in [
            ("your messages", rows["writer"] == "w1"),
            ("friends' messages", rows["writer"] != "w1"),
        ]:
            part = [reply for reply, keep in zip(replies, mine, strict=True) if keep]
            result = score_answers(rows[mine], part)
            print(
                f"  {name:17} intent {result['intent']:.1%}, details F1 {result['details_f1']:.1%}"
            )


if __name__ == "__main__":
    main()
