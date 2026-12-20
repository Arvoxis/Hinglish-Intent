"""Fine-tune a small model on our shopping data with QLoRA. Settings: configs/finetune.yaml

Run from the project folder:
  python scripts/finetune.py --trial   (quick check: can it memorise 16 messages?)
  python scripts/finetune.py           (the real run)
  python scripts/finetune.py --resume  (continue after the last finished epoch)
"""

import argparse
import json
import random
import time
from pathlib import Path

import torch
import yaml
from compare_models import answer_all, load_model
from peft import LoraConfig, get_peft_model
from support_data import load_split, score_answers, to_answer, to_prompt
from torch.nn.utils.rnn import pad_sequence
from tqdm import tqdm
from transformers import get_cosine_schedule_with_warmup

ROOT = Path(__file__).resolve().parent.parent


def encode(tokenizer, rows) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Turn each message and its correct answer into (tokens, targets)."""
    examples = []
    for row in rows.itertuples():
        prompt = tokenizer(to_prompt(row.text), add_special_tokens=False)["input_ids"]
        answer = tokenizer(
            " " + to_answer(row.intent, row.entities), add_special_tokens=False
        )["input_ids"]
        answer.append(tokenizer.eos_token_id)  # teaches it to stop after the answer
        # -100 means "don't count this token", so only mistakes in the answer matter
        examples.append(
            (torch.tensor(prompt + answer), torch.tensor([-100] * len(prompt) + answer))
        )
    return examples


def batch_loss(model, batch, pad_id: int) -> torch.Tensor:
    tokens = pad_sequence(
        [t for t, _ in batch], batch_first=True, padding_value=pad_id
    ).to(0)
    targets = pad_sequence(
        [t for _, t in batch], batch_first=True, padding_value=-100
    ).to(0)
    lengths = torch.tensor([len(t) for t, _ in batch]).unsqueeze(1)
    mask = (torch.arange(tokens.shape[1]) < lengths).long().to(0)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return model(input_ids=tokens, attention_mask=mask, labels=targets).loss


@torch.no_grad()
def validate(tokenizer, model, rows, examples) -> dict[str, float]:
    """Loss and real answers on messages the model doesn't train on."""
    model.eval()
    losses = [
        batch_loss(model, [example], tokenizer.pad_token_id).item()
        for example in examples
    ]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        replies = answer_all(
            tokenizer, model, [to_prompt(text) for text in rows["text"]], batch_size=8
        )
    return {"loss": sum(losses) / len(losses), **score_answers(rows, replies)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs" / "finetune.yaml"
    )
    parser.add_argument(
        "--trial", action="store_true", help="try to memorise the 16 longest messages"
    )
    parser.add_argument(
        "--resume", action="store_true", help="continue after the last finished epoch"
    )
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    # Windows lets a program overflow into slow shared memory, which crashed the GPU driver.
    # With a cap, PyTorch reuses its spare memory or stops with a clear error instead.
    torch.cuda.set_per_process_memory_fraction(cfg["gpu_memory_cap"])

    train, validation = load_split()
    if args.trial:
        longest = train["text"].str.len().sort_values(ascending=False).index[:16]
        train = validation = train.loc[longest]
        cfg["epochs"] = 30

    tokenizer, model = load_model(cfg["model"])  # squeezed to 4 bits: the Q in QLoRA
    model.requires_grad_(False)
    if cfg["gradient_checkpointing"]:
        model.gradient_checkpointing_enable({"use_reentrant": False})
        model.enable_input_require_grads()
    model = get_peft_model(
        model,
        LoraConfig(
            task_type="CAUSAL_LM",
            target_modules="all-linear",
            r=cfg["lora_rank"],
            lora_alpha=cfg["lora_alpha"],
            lora_dropout=cfg["lora_dropout"],
        ),
    )
    model.print_trainable_parameters()

    train_examples, validation_examples = (
        encode(tokenizer, train),
        encode(tokenizer, validation),
    )
    print(
        f"{len(train)} training messages, longest {max(len(t) for t, _ in train_examples)} tokens"
    )

    size, accumulate = cfg["batch_size"], cfg["accumulate"]
    batches_per_epoch = -(-len(train) // size)
    steps = -(-batches_per_epoch // accumulate) * cfg["epochs"]
    weights = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        weights, lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"]
    )
    schedule = get_cosine_schedule_with_warmup(
        optimizer, int(steps * cfg["warmup"]), steps
    )

    out = ROOT / cfg["output"]
    history, best, done = [], -1.0, 0
    if args.resume:
        saved = torch.load(out / "last.pt", map_location="cpu", weights_only=True)
        if saved["config"] != cfg:
            raise SystemExit("The config changed since that run started, so it can't be resumed.")
        for weight, value in zip(weights, saved["weights"], strict=True):
            weight.data.copy_(value)
        optimizer.load_state_dict(saved["optimizer"])
        schedule.load_state_dict(saved["schedule"])
        history, best, done = saved["history"], saved["best"], saved["epoch"]
        print(f"Resuming after epoch {done}")
    torch.cuda.reset_peak_memory_stats()
    for epoch in range(done + 1, cfg["epochs"] + 1):
        start, total = time.perf_counter(), 0.0
        model.train()
        # A fixed order for each epoch, so a resumed run sees the same batches.
        order = train_examples.copy()
        random.Random(cfg["seed"] + epoch).shuffle(order)
        bar = tqdm(
            range(1, batches_per_epoch + 1),
            desc=f"epoch {epoch}/{cfg['epochs']}",
            disable=args.trial,
        )
        for number in bar:
            batch = order[(number - 1) * size : number * size]
            loss = batch_loss(model, batch, tokenizer.pad_token_id)
            (loss / accumulate).backward()  # work out how each number should change
            total += loss.item()
            if number % accumulate == 0 or number == batches_per_epoch:
                torch.nn.utils.clip_grad_norm_(weights, 1.0)
                optimizer.step()  # change them slightly
                schedule.step()
                optimizer.zero_grad(set_to_none=True)
            bar.set_postfix(
                loss=f"{total / number:.3f}",
                lr=f"{schedule.get_last_lr()[0]:.1e}",
                gpu=f"{torch.cuda.memory_reserved() / 1e9:.1f}GB",
            )
        seconds = time.perf_counter() - start
        if args.trial and epoch % 10:
            continue

        print("  testing on the validation messages...", flush=True)
        result = {"epoch": epoch, "train_loss": total / batches_per_epoch}
        result |= {
            f"val_{k}": v
            for k, v in validate(
                tokenizer, model, validation, validation_examples
            ).items()
        }
        result |= {
            "train_seconds": seconds,
            "peak_gb": torch.cuda.max_memory_reserved() / 1e9,
        }
        print(
            "  ".join(
                f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}"
                for k, v in result.items()
            ),
            flush=True,
        )
        if args.trial:
            continue

        history.append(result)
        out.mkdir(parents=True, exist_ok=True)
        (out / "history.json").write_text(
            json.dumps({"config": cfg, "epochs": history}, indent=2)
        )
        # Keep the epoch that does best on validation, counting intent and details equally.
        quality = (result["val_intent"] + result["val_details_f1"]) / 2
        if quality > best:
            best = quality
            model.save_pretrained(out / "best")
            tokenizer.save_pretrained(out / "best")
            print(f"  saved as the best so far: {out / 'best'}", flush=True)

        torch.save(
            {
                "config": cfg,
                "epoch": epoch,
                "history": history,
                "best": best,
                "weights": [weight.detach().cpu() for weight in weights],
                "optimizer": optimizer.state_dict(),
                "schedule": schedule.state_dict(),
            },
            out / "last.pt",
        )


if __name__ == "__main__":
    main()
