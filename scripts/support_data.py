"""Shared helpers for the shopping data: the train/validation split, answer format and scoring."""

import json

import pandas as pd
from check_test_set import ENTITIES, INTENTS, TEST_FILE
from sklearn.model_selection import train_test_split

TRAIN_FILE = TEST_FILE.parent / "train.jsonl"


def load_split() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split the training data 90/10. The same messages land in each part every time."""
    data = pd.read_json(TRAIN_FILE, lines=True)
    return train_test_split(
        data, test_size=0.1, random_state=0, stratify=data["intent"]
    )


def to_answer(intent: str, entities: dict[str, str]) -> str:
    """The exact text the model should produce."""
    return json.dumps({"intent": intent, "entities": entities}, ensure_ascii=False)


def read_answer(text: str) -> tuple[str, dict[str, str]] | None:
    """Turn the model's text back into (intent, entities), or None if it isn't valid."""
    try:
        answer, _ = json.JSONDecoder().raw_decode(text.strip())
    except ValueError:
        return None
    if not isinstance(answer, dict) or answer.get("intent") not in INTENTS:
        return None
    entities = answer.get("entities")
    if not isinstance(entities, dict):
        return None
    return answer["intent"], {
        k: v for k, v in entities.items() if k in ENTITIES and isinstance(v, str)
    }


def score_answers(rows: pd.DataFrame, replies: list[str]) -> dict[str, float]:
    """Compare replies with the correct labels. An invalid reply counts as wrong."""
    valid = intent_right = found = predicted = expected = 0
    for row, reply in zip(rows.itertuples(), replies, strict=True):
        truth = {(k, v.lower()) for k, v in row.entities.items()}
        expected += len(truth)
        answer = read_answer(reply)
        if answer is None:
            continue
        valid += 1
        intent, entities = answer
        intent_right += intent == row.intent
        guess = {(k, v.lower()) for k, v in entities.items()}
        predicted += len(guess)
        found += len(guess & truth)
    return {
        "valid": valid / len(rows),
        "intent": intent_right / len(rows),
        # F1 balances finding every detail with not inventing any
        "details_f1": 2 * found / (predicted + expected)
        if predicted + expected
        else 1.0,
    }
