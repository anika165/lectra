from pathlib import Path

import joblib

SECOND_LABEL_CHANCE = 0.3
SKIP_CHANCE = 0.6

model = joblib.load(Path(__file__).resolve().parent / "models" / "study_type.joblib")


def classify(text):
    chances = dict(zip(model.classes_, model.predict_proba([text])[0]))
    ranked = sorted(chances, key=chances.get, reverse=True)
    labels = [ranked[0]] + [l for l in ranked[1:] if chances[l] >= SECOND_LABEL_CHANCE]
    return {
        "study_types": ", ".join(labels),
        "confidence": round(float(chances[ranked[0]]), 2),
        "skip": bool(chances["not_useful"] >= SKIP_CHANCE),
    }


if __name__ == "__main__":
    print(classify(input("Enter a passage: ")))
