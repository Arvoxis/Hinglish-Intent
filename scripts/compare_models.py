"""Test small models BEFORE fine-tuning, by showing them a few solved examples (few-shot).

Uses the validation messages, never the test set.

Run from the project folder:  python scripts/compare_models.py Qwen/Qwen3.5-0.8B
"""

import argparse
import time

import torch
from generate_support_data import read_definitions
from support_data import load_split, score_answers, to_answer
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


def load_model(name: str):
    """Load a model squeezed to 4 bits per number, so it fits in 6 GB."""
    tokenizer = AutoTokenizer.from_pretrained(name, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        name,
        device_map={"": 0},
        dtype=torch.bfloat16,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        ),
    )
    return tokenizer, model.eval()


def few_shot_prompt(train) -> str:
    """Rules plus one solved example per intent, all from the training part."""
    lines = [
        "Read a customer message and give its intent and entities as JSON.",
        "",
        "Intents:",
    ]
    lines += [
        f"- {name}: the customer {text}" for name, text in read_definitions().items()
    ]
    lines += [
        "",
        "Entities: item, received, shop, time, amount, order_id.",
        "Copy them from the message.",
        "",
    ]
    for row in (
        train.groupby("intent")
        .sample(1, random_state=0)
        .sample(frac=1, random_state=0)
        .itertuples()
    ):
        lines += [
            f"Message: {row.text}",
            f"Answer: {to_answer(row.intent, row.entities)}",
            "",
        ]
    return "\n".join(lines) + "\n"


@torch.inference_mode()
def answer_all(tokenizer, model, prompts: list[str], batch_size: int) -> list[str]:
    replies = []
    for start in range(0, len(prompts), batch_size):
        batch = tokenizer(
            prompts[start : start + batch_size], return_tensors="pt", padding=True
        ).to(0)
        output = model.generate(
            **batch,
            max_new_tokens=80,
            do_sample=False,  # always take the most likely token, so results repeat
            stop_strings="\n",
            tokenizer=tokenizer,
            pad_token_id=tokenizer.pad_token_id,
        )
        replies += tokenizer.batch_decode(
            output[:, batch["input_ids"].shape[1] :], skip_special_tokens=True
        )
    return replies


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--limit", type=int, help="only use the first few messages, for a quick try"
    )
    args = parser.parse_args()

    train, validation = load_split()
    if args.limit:
        validation = validation.head(args.limit)
    tokenizer, model = load_model(args.model)
    start_text = few_shot_prompt(train)
    prompts = [f"{start_text}Message: {text}\nAnswer:" for text in validation["text"]]

    start = time.perf_counter()
    replies = answer_all(tokenizer, model, prompts, args.batch_size)
    seconds = time.perf_counter() - start
    tokens = [
        len(tokenizer(text, add_special_tokens=False)["input_ids"])
        for text in validation["text"]
    ]
    words = validation["text"].str.split().str.len().sum()

    scores = score_answers(validation, replies)
    print(
        f"\n{args.model} on {len(validation)} validation messages, before fine-tuning"
    )
    print(f"  valid answers     {scores['valid']:.1%}")
    print(f"  intent accuracy   {scores['intent']:.1%}")
    print(f"  details F1        {scores['details_f1']:.1%}")
    print(f"  tokens per word   {sum(tokens) / words:.2f}")
    print(f"  seconds/message   {seconds / len(validation):.2f}")
    print(f"  peak GPU memory   {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
    print("\nFirst 3 replies:")
    for text, reply in zip(validation["text"].head(3), replies, strict=False):
        print(f"  {text}\n    -> {reply.strip()}")


if __name__ == "__main__":
    main()
