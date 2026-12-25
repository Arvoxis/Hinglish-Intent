"""Merge the trained LoRA add-on into the model and save it in 16-bit, for serving.

16-bit runs about 3x faster per token than the 4-bit model used in training, and still fits
in 6 GB. Run from the project folder:  python scripts/merge_model.py
"""

import argparse
from pathlib import Path

import torch
import yaml
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
MERGED = ROOT / "models" / "merged"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=MERGED, help="where to save the merged model")
    out = parser.parse_args().out
    cfg = yaml.safe_load(
        (ROOT / "configs" / "finetune.yaml").read_text(encoding="utf-8")
    )
    adapter = ROOT / cfg["output"] / "best"
    model = AutoModelForCausalLM.from_pretrained(cfg["model"], dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    model.save_pretrained(out)
    AutoTokenizer.from_pretrained(adapter).save_pretrained(out)
    (out / "SOURCE.txt").write_text(
        f"{cfg['model']} + {adapter.relative_to(ROOT)}\n", encoding="utf-8"
    )
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
