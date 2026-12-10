import json
from pathlib import Path

import pandas as pd

SEED = 507
SPLITS = ("train", "validation", "test")
INTENTS = ("E", "I", "A", "O")
DATA = Path("data")
RESULTS = Path("results")
PREDICTIONS = RESULTS / "predictions"


def read_split(split):
    if split not in SPLITS:
        raise ValueError(f"Unknown split: {split}")
    return pd.read_csv(DATA / "processed" / f"{split}.csv", keep_default_na=False)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_predictions(model, ids, predicted, scores):
    PREDICTIONS.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame({"row_id": ids, "predicted": predicted, "score": scores})
    if frame.row_id.duplicated().any() or not frame.predicted.isin([0, 1]).all():
        raise ValueError("Predictions must contain unique IDs and binary decisions")
    temporary = PREDICTIONS / f"{model}.tmp"
    frame.to_csv(temporary, index=False, lineterminator="\n")
    temporary.replace(PREDICTIONS / f"{model}.csv")
