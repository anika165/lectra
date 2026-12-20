import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline

from text_features import mark_formulas

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"


def classifier(c):
    return LogisticRegression(C=c, max_iter=3000, class_weight="balanced")


def tfidf_model(c):
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=30000,
                                  sublinear_tf=True, preprocessor=mark_formulas,
                                  token_pattern=r"(?u)\b\w+\b|[?:=]")),
        ("classifier", classifier(c)),
    ])


def score(y, predicted):
    return {"accuracy": round(accuracy_score(y, predicted), 3),
            "macro_f1": round(f1_score(y, predicted, average="macro", zero_division=0), 3)}


def cross_validate(c, texts, y, books):
    warnings.filterwarnings("ignore")
    predicted = np.empty(len(y), dtype=object)
    for fit, check in GroupKFold(5).split(texts, y, books):
        predicted[check] = tfidf_model(c).fit(texts[fit], y[fit]).predict(texts[check])
    return {"C": c, **score(y, predicted)}


def evaluate(model, test):
    predicted = model.predict(test["text"])
    report = classification_report(test["label"], predicted, output_dict=True, zero_division=0)
    labels = [l for l in model.classes_ if (test["label"] == l).any()]
    print(classification_report(test["label"], predicted, zero_division=0))
    print(pd.DataFrame(confusion_matrix(test["label"], predicted, labels=model.classes_),
                       index=model.classes_, columns=model.classes_).to_string())
    return {
        "chunks": len(test), **score(test["label"], predicted),
        "most_common_label": round(test["label"].value_counts(normalize=True).max(), 3),
        "by_book": {b: score(g["label"], predicted[g.index]) for b, g in test.groupby("book")},
        "by_label": {l: {k: round(v, 3) for k, v in report[l].items()} for l in labels},
    }


def main():
    warnings.filterwarnings("ignore")
    train = pd.concat([pd.read_csv(DATA_DIR / f"{n}.csv") for n in ("train", "train_more", "train_pdf")], ignore_index=True)
    texts, y, books = (train[c].to_numpy(dtype=object) for c in ("text", "label", "book"))

    results = joblib.Parallel(n_jobs=4)(
        joblib.delayed(cross_validate)(c, texts, y, books) for c in (1, 3, 10))
    best = max(results, key=lambda r: r["macro_f1"])
    print("Training books only, tested on books left out:", results)

    model = tfidf_model(best["C"]).fit(texts, y)
    metrics = {"train_chunks": len(train), "train_books": len(set(books)),
               "chosen": best, "cross_validation": results}
    for name in ("test", "test_more", "test_pdf", "test_pdf_new"):
        print(f"\n{name}.csv")
        metrics[name] = evaluate(model, pd.read_csv(DATA_DIR / f"{name}.csv"))

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_DIR / "study_type.joblib", compress=3)
    (MODEL_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
