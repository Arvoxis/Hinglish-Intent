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

| | TF-IDF + logistic regression | **Fine-tuned Qwen3.5-2B** |
|---|---|---|
| Intent accuracy, validation (183 AI-written messages) | 88.0% | **92.3%** |
| Intent accuracy, test (30 messages from 5 real people) | 27 / 30 | **28 / 30** |
| Details F1, validation | not supported | **83.8%** |
| Details F1, test (20 details) | not supported | **64.7%** |
| Valid JSON | – | **100%** |
| Time per message, RTX 3050 6 GB laptop, plugged in | – | about 1 s (0.84 s median on test, 1.01 s on validation) |

**The test set is still small.** One message out of 30 is not evidence that the model beats the baseline on
real messages; its clear advantage so far is extracting details. More real messages are being collected.

## What I learned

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
2. **Test set.** Real messages from 5 people, kept out of training. Generated messages that were too similar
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
- One intent per message. If a customer asks for two things, it returns the first.
- It covers online shopping and food delivery only. There is no "none of these" intent, so other text gets a
  wrong label or no answer.
- Some validation labels were corrected after seeing the first model's mistakes, which may flatter the
  validation scores a little. The test set was never used this way.

## Credits

[Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) (Apache-2.0) ·
[Hinglish-TOP](https://github.com/google-research-datasets/Hinglish-TOP-Dataset) (Apache-2.0)
