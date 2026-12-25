"""Load the merged model once and turn messages into intent + entities."""

import sys
import threading
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessor

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from check_test_set import INTENTS  # noqa: E402
from support_data import read_answer, to_answer, to_prompt  # noqa: E402

MODEL_DIR = ROOT / "models" / "merged"


def intent_starts(tokenizer) -> list[list[int]]:
    """The tokens each answer must begin with, one list per intent: {"intent": "order_status", ..."""
    starts = []
    for intent in INTENTS:
        # Tokens can join across the end of the intent, so keep only what every answer shares.
        empty, filled = (
            tokenizer(" " + to_answer(intent, entities), add_special_tokens=False)["input_ids"]
            for entities in ({}, {"item": "x"})
        )
        shared = next(i for i, (a, b) in enumerate(zip(empty, filled)) if a != b)
        starts.append(empty[:shared])
    return starts


class OnlyOurIntents(LogitsProcessor):
    """Blocks every token that doesn't lead to one of our intents, then lets the model write freely."""

    def __init__(self, starts: list[list[int]], prompt_length: int):
        self.starts, self.prompt_length = starts, prompt_length

    def __call__(self, input_ids, scores):
        written = input_ids[0, self.prompt_length :].tolist()
        n = len(written)
        allowed = list({s[n] for s in self.starts if len(s) > n and s[:n] == written})
        if not allowed:
            return scores
        blocked = torch.full_like(scores, float("-inf"))
        blocked[:, allowed] = scores[:, allowed]
        return blocked


class Predictor:
    def __init__(self, model_dir: Path = MODEL_DIR):
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_dir, dtype=torch.bfloat16, device_map={"": 0}
        ).eval()
        # The model was trained to end its answer with <|im_end|>, so stop there (or at a new line).
        newline = self.tokenizer("\n", add_special_tokens=False)["input_ids"]
        self.stop_ids = [self.tokenizer.eos_token_id, *newline]
        self.starts = intent_starts(self.tokenizer)
        self.lock = threading.Lock()  # one GPU: answer one message at a time

    @torch.no_grad()
    def predict(self, text: str) -> dict:
        start = time.perf_counter()
        inputs = self.tokenizer(to_prompt(text), return_tensors="pt").to(0)
        prompt_length = inputs["input_ids"].shape[1]
        with self.lock:
            output = self.model.generate(
                **inputs,
                max_new_tokens=80,
                do_sample=False,
                logits_processor=[OnlyOurIntents(self.starts, prompt_length)],
                eos_token_id=self.stop_ids,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        reply = self.tokenizer.decode(
            output[0, prompt_length:], skip_special_tokens=True
        )
        answer = read_answer(reply)
        # A detail must be copied from the message, so drop anything the model made up
        entities = {k: v for k, v in answer[1].items() if v in text} if answer else {}
        return {
            "intent": answer[0] if answer else None,
            "entities": entities,
            "valid": answer is not None,
            "latency_ms": round((time.perf_counter() - start) * 1000),
        }
