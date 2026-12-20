"""Train the simple baseline on our shopping data and test it on real messages.

Run from the project folder:  python scripts/support_baseline.py
"""

import pandas as pd
from baseline import build_model, score
from check_test_set import TEST_FILE
from sklearn.model_selection import cross_val_score

TRAIN_FILE = TEST_FILE.parent / "train.jsonl"


def main() -> None:
    train = pd.read_json(TRAIN_FILE, lines=True)
    test = pd.read_json(TEST_FILE, lines=True)

    # Pick C inside the training data: learn from 4/5 of it, check on the other 1/5, and
    # repeat 5 times. The test set is never used to choose anything.
    accuracy = {
        C: cross_val_score(build_model(C), train["text"], train["intent"], cv=5).mean()
        for C in [1, 10, 100]
    }
    for C, value in accuracy.items():
        print(f"C={C:<4} accuracy on held-out AI-written messages {value:.1%}")
    best_C = max(accuracy, key=accuracy.get)

    model = build_model(best_C).fit(train["text"], train["intent"])
    predicted = model.predict(test["text"])
    correct = (predicted == test["intent"]).sum()
    print(f"\nTrained on {len(train)} messages, tested on {len(test)} real ones")
    score("TF-IDF baseline", test["intent"], predicted)
    print(f"{correct} of {len(test)} correct (guessing at random gets about 2)")


if __name__ == "__main__":
    main()
