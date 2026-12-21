"""Load the merged model once and turn messages into intent + entities."""

import sys
import threading
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from support_data import read_answer, to_prompt  # noqa: E402

MODEL_DIR = ROOT / "models" / "merged"


class Predictor:
    def __init__(self, model_dir: Path = MODEL_DIR):
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_dir, dtype=torch.bfloat16, device_map={"": 0}
        ).eval()
        # The model was trained to end its answer with <|im_end|>, so stop there (or at a new line).
        newline = self.tokenizer("\n", add_special_tokens=False)["input_ids"]
        self.stop_ids = [self.tokenizer.eos_token_id, *newline]
        self.lock = threading.Lock()  # one GPU: answer one message at a time

    @torch.no_grad()
    def predict(self, text: str) -> dict:
        start = time.perf_counter()
        inputs = self.tokenizer(to_prompt(text), return_tensors="pt").to(0)
        with self.lock:
            output = self.model.generate(
                **inputs,
                max_new_tokens=80,
                do_sample=False,
                eos_token_id=self.stop_ids,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        reply = self.tokenizer.decode(
            output[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True
        )
        answer = read_answer(reply)
        return {
            "intent": answer[0] if answer else None,
            "entities": answer[1] if answer else {},
            "valid": answer is not None,
            "latency_ms": round((time.perf_counter() - start) * 1000),
        }
