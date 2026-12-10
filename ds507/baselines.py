from time import perf_counter

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.svm import LinearSVC

from .common import RESULTS, SEED, read_split, write_json, write_predictions


def choose_model(estimator, x_train, train_labels, x_val, val_labels):
    candidates = []
    for c in (0.25, 1.0, 4.0, 16.0):
        for weight in (None, "balanced"):
            model = estimator(C=c, class_weight=weight, random_state=SEED, max_iter=4000)
            model.fit(x_train, train_labels)
            f1 = f1_score(val_labels, model.predict(x_val), zero_division=0)
            candidates.append((float(f1), c, weight, model))
    best = max(candidates, key=lambda entry: entry[0])
    return best[3], {
        "validation_toxic_f1": best[0],
        "C": best[1],
        "class_weight": best[2],
        "grid": [{"f1": f, "C": c, "class_weight": w} for f, c, w, _ in candidates],
    }


def main():
    train, val = (read_split(name) for name in ("train", "validation"))
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2), token_pattern=r"(?u)\w+|[^\w\s]", min_df=2, sublinear_tf=True
    )
    x_train = vectorizer.fit_transform(train.text)
    x_val = vectorizer.transform(val.text)
    estimators = {"logreg": LogisticRegression, "svm": LinearSVC}
    settings = {"vocabulary_size": len(vectorizer.vocabulary_)}
    models = {}
    for name, estimator in estimators.items():
        models[name], settings[name] = choose_model(
            estimator, x_train, train.label, x_val, val.label
        )
    test = read_split("test")
    dummy = DummyClassifier(strategy="most_frequent").fit(np.zeros((len(train), 1)), train.label)
    guess = dummy.predict(np.zeros((len(test), 1)))
    write_predictions("majority", test.row_id, guess, guess)
    for name, model in models.items():
        decisions, margins = [], []
        started = perf_counter()
        for start in range(0, len(test), 32):
            text = test.text.iloc[start : start + 32]
            margin = model.decision_function(vectorizer.transform(text))
            margins.extend(margin.tolist())
            decisions.extend((margin > 0).astype(int).tolist())
        settings[name]["inference_ms_per_message"] = 1000 * (perf_counter() - started) / len(test)
        settings[name]["batch_size"] = 32
        write_predictions(name, test.row_id, decisions, margins)
    write_json(RESULTS / "baseline_runs.json", settings)
    print({name: settings[name]["validation_toxic_f1"] for name in estimators}, flush=True)


if __name__ == "__main__":
    main()
