"""Simple intent baseline on Hinglish-TOP: TF-IDF features + logistic regression.

Run from the project folder:  python scripts/baseline.py
"""

from clean_hinglish_top import load_clean
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline, make_union


def build_model(C: float):
    features = make_union(
        # whole words and word pairs: "alarm", "set karo"
        TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
        # pieces of words, so "nahi", "nhi" and "nahin" still look alike
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True),
    )
    return make_pipeline(features, LogisticRegression(C=C, max_iter=2000))


def score(name: str, truth, predicted) -> None:
    accuracy = accuracy_score(truth, predicted)
    macro_f1 = f1_score(truth, predicted, average="macro", zero_division=0)
    print(f"{name:24} accuracy {accuracy:.1%}   macro-F1 {macro_f1:.1%}")


def main() -> None:
    data = load_clean()
    train, validation, test = data["train"], data["validation"], data["test"]

    # C is how closely the model may fit the training data. Pick it on validation,
    # never on test.
    best_model, best_accuracy = None, -1.0
    for C in [1, 10, 100]:
        model = build_model(C).fit(train["cs_query"], train["intent"])
        accuracy = model.score(validation["cs_query"], validation["intent"])
        print(f"C={C:<4} validation accuracy {accuracy:.1%}")
        if accuracy > best_accuracy:
            best_model, best_accuracy = model, accuracy

    most_common = train["intent"].mode()[0]
    print(f"\nTest results ({len(test)} messages)")
    score(f"always {most_common}", test["intent"], [most_common] * len(test))
    score("TF-IDF baseline", test["intent"], best_model.predict(test["cs_query"]))


if __name__ == "__main__":
    main()
