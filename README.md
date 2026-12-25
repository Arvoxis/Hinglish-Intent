<div align="center">

# Hinglish Intent

**A 2B language model, fine-tuned on a 6 GB laptop GPU, that turns messy Hinglish customer messages into structured JSON.**

[![Tests](https://github.com/Arvoxis/Hinglish-Intent/actions/workflows/tests.yml/badge.svg)](https://github.com/Arvoxis/Hinglish-Intent/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.5.1-EE4C2C?logo=pytorch&logoColor=white)
![Transformers](https://img.shields.io/badge/Transformers-5.16-FFD21E?logo=huggingface&logoColor=black)
![QLoRA](https://img.shields.io/badge/Fine--tuning-QLoRA-7C3AED)
![FastAPI](https://img.shields.io/badge/FastAPI-0.168-009688?logo=fastapi&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-GPU-2496ED?logo=docker&logoColor=white)

<img src="docs/demo.png" alt="Demo page showing the intent and details found in three Hinglish messages" width="640">

</div>

## What it does

```text
"mera 599 ka refund 3 din se pending hai, order #88213"

{"intent": "refund_status", "entities": {"amount": "599", "time": "3 din", "order_id": "#88213"}}
```

It handles Hindi typed in English letters, with the spelling and grammar people really use. It picks one
of 14 support intents (order status, refund, wrong item, talk to a human, and so on) and pulls out six
kinds of detail: item, item received instead, shop, time, amount and order number.

## Results

**60 real messages from 7 people**, kept out of training and never used to choose or tune a model.

| | Intent | Details F1 | Time per message | Cost per 1,000 |
|---|---|---|---|---|
| TF-IDF + logistic regression | 54 / 60 | not supported | – | – |
| **This model (2B, fine-tuned)** | **56 / 60** | **62.3%** | **about 1 s, on a laptop GPU** | **no API fee** |
| Sarvam 105B (API) | 60 / 60 | 87.2% | 2.4 s | ₹38 |
| Gemini Helium (API) | 60 / 60 | 97.2% | not measured | not measured |

**The large models are better, mainly at details.** That gap is well outside chance (95% range: 8 to 43 points
behind Sarvam, 20 to 52 behind Gemini). The intent differences, including this model's lead over TF-IDF, are too
small to call with 60 messages.

What the small model offers instead: it runs offline on a 6 GB laptop, has no per-message fee, and keeps customer
messages on your own machine.

<details>
<summary>How the comparison was run</summary>

- The hosted models got the full labelling rules in their prompt, with low reasoning effort.
- Gemini received 20 messages per request because of its free-tier limit, so its speed and cost aren't reported.
- This model's speed was measured separately with the laptop plugged in: 1.09 s median on 30 validation messages.
- The test labels were drafted by an LLM that isn't in this table and then reviewed by me. That may favour
  large models, which could share its judgement on borderline cases.
- 27 of the 60 messages are my own, and the training data imitates my style. On the other 33, this model got 29
  intents right and TF-IDF 28.
- The first 30 messages were also scored during development, for three versions of this model. The final version was
  chosen on validation, and even scored lower on those 30 than the one before it (28 against 30).
- One general complaint fitted none of the 14 intents and was [left out](data/support/out_of_scope.jsonl).
- On 183 AI-written validation messages, which favour this model, it scored 92.3% on intent and 83.8% on details,
  against 91.3% and 85.6% for Sarvam and 88.0% on intent for TF-IDF.

</details>

## What I learned

- **Validation on synthetic data was too optimistic.** On AI-written messages this model looked level with
  Sarvam 105B. On real messages it fell clearly behind on details. Only the human-written test showed that.
- **Clean labels beat more training.** Many of the first model's "mistakes" were errors in the answer key.
  Correcting the validation labels alone moved details F1 from 67.7% to 76.7%, with no change to the model.
- **Targeted data fixes specific gaps.** The first training set had almost no amounts, shops or order
  numbers. Adding 208 messages with values chosen in advance, so their labels were known to be right,
  raised details F1 on such messages from 38.8% to 86.6%.
- **Look for data leakage in public datasets.** In Google's Hinglish-TOP, 639 of the 6,513 test messages also
  appear in the training split. Removing them dropped a baseline from 84.8% to 81.9%.
- **Tokenizers built for Indic scripts may not help with Hinglish.** On these messages, Sarvam-1 needed 2.06
  tokens per word against 1.55 for Qwen3.5.
- **Measure before optimising.** Generation was stopping on the wrong end-of-text token and running to the
  length limit. Fixing that and serving merged 16-bit weights cut latency from 3.1 s to 0.84 s.

## How it was built

1. **Data.** Qwen3.8-27B wrote messages in the style of 13 real examples. gpt-oss labelled each one without
   being told the intended intent, and disagreements were dropped. I reviewed a random sample of 196 and
   removed about 10%.
2. **Test set.** Real messages from 7 people, kept out of training. Generated messages that were too similar
   to a test message were removed. Labels were AI-drafted from [written rules](data/support/LABELS.md) and
   reviewed by me.
3. **Model choice.** Three small models compared with the same few-shot prompt before any training.
4. **Fine-tuning.** 4-bit QLoRA, training 0.89% of the weights for 3 epochs on 1,464 messages. The final
   version was chosen on validation, never on the test set.
5. **Serving.** LoRA weights merged into a 16-bit model behind FastAPI, with a demo page and a Docker image.

## Run it

You need Python 3.11, an NVIDIA GPU with 6 GB of memory and about 15 GB of free disk space. The trained
weights aren't in the repo, so train them first (about 30 minutes on an RTX 3050).

```bash
pip install torch==2.5.1+cu121 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt

python scripts/finetune.py       # downloads Qwen3.5-2B (4.5 GB) and trains; settings in configs/finetune.yaml
python scripts/merge_model.py    # writes the serving model to models/merged
uvicorn api.main:app --port 8000
```

Open <http://localhost:8000> for the demo, or `/docs` for the API.

```bash
curl -X POST localhost:8000/predict -H "Content-Type: application/json" \
  -d '{"text": "450 rs kat gaye par order nahi dikh raha"}'
```

**With Docker** (after training and merging):

```bash
docker build -t hinglish-intent .
docker run --gpus all -p 8000:8000 -v ${PWD}/models/merged:/app/models/merged hinglish-intent
```

On Windows, Docker's GPU layer made this slower: about 3 s per message.

**Reproduce the scores and tests:**

```bash
python scripts/support_baseline.py
python scripts/evaluate.py --on validation
python scripts/evaluate.py --on test
python -m pytest tests            # uses a fake model, so no GPU needed
```

## Limitations

- The training messages are AI-written, and most weren't checked by hand. Expect some wrong labels.
- It misses details in formats the training data lacked. "order no 102" never appeared there, only forms like
  "ORD-27479", so it doesn't pick that number up.
- It gave no usable answer for 2 of the 60 test messages, both about returns that were already in progress.
- One intent per message. If a customer asks for two things, it returns the first.
- It covers online shopping and food delivery only. There is no "none of these" intent, so other text gets a
  wrong label or no answer.
- Some validation labels were corrected after seeing the first model's mistakes, which may flatter the
  validation scores a little. The test set was never used this way.

## Credits

[Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) (Apache-2.0) ·
[Hinglish-TOP](https://github.com/google-research-datasets/Hinglish-TOP-Dataset) (Apache-2.0)
