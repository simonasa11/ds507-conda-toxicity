import hashlib
import re
import unicodedata
from itertools import combinations
from urllib.request import urlopen

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from .common import DATA, INTENTS, RESULTS, SEED, SPLITS, write_json

REVISION = "3fb90675f881079c85c1de1f25df1bf8d521194f"
SOURCE = f"https://raw.githubusercontent.com/usydnlp/CONDA/{REVISION}/data"
HASHES = {
    "train": "fe7b18d19deae8c5a465163247dc929baea643f381e7f28596fec0b1559bddcd",
    "valid": "4ed5b3eee87131014cdd373fe0303bc57c246cf10c5b864f08bd1ef8306d4949",
    "test": "487eb6bc8336c5d5bea1ebad593f59b9f157209d987537572d99930ab01518af",
}
FIELDS = {
    "Id": "row_id",
    "matchId": "match_id",
    "conversationId": "conversation_id",
    "utterance": "text",
    "intentClass": "intent",
}


def download(split):
    name = f"CONDA_{split}.csv"
    target = DATA / "raw" / name
    if target.is_file() and hashlib.sha256(target.read_bytes()).hexdigest() == HASHES[split]:
        return target
    with urlopen(f"{SOURCE}/{name}", timeout=60) as response:
        content = response.read()
    if hashlib.sha256(content).hexdigest() != HASHES[split]:
        raise ValueError(f"Source checksum mismatch for {name}")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".tmp")
    temporary.write_bytes(content)
    temporary.replace(target)
    return target


def normalize(text):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text).casefold()).strip()


def clean(frame):
    frame = frame.sort_values("row_id").copy()
    if frame[["row_id", "match_id", "conversation_id"]].isna().any().any():
        raise ValueError("Missing source identifier")
    if frame.row_id.duplicated().any():
        raise ValueError("Duplicate source identifier")
    if not frame.intent.isin(INTENTS).all():
        raise ValueError("Unknown intent annotation")
    frame["text"] = frame.text.fillna("").str.strip()
    frame["normalized"] = frame.text.map(normalize)
    blanks = int(frame.normalized.eq("").sum())
    frame = frame.loc[frame.normalized.ne("")].copy()
    distinct_intents = frame.groupby("normalized").intent.transform("nunique")
    conflicts = int(distinct_intents.gt(1).sum())
    conflict_groups = int(frame.loc[distinct_intents.gt(1), "normalized"].nunique())
    frame = frame.loc[distinct_intents.eq(1)]
    unique = frame.drop_duplicates("normalized").copy()
    unique["label"] = unique.intent.isin(["E", "I"]).astype(int)
    return unique, {
        "blank": blanks,
        "conflicting_duplicate_rows": conflicts,
        "conflicting_duplicate_groups": conflict_groups,
        "consistent_duplicate_rows_removed": len(frame) - len(unique),
    }


def group_split(frame):
    splitter = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=SEED)
    folds = [held for _, held in splitter.split(frame, frame.intent, frame.match_id)]
    indices = (sorted(index for fold in folds[2:] for index in fold), folds[1], folds[0])
    parts = {name: frame.iloc[idx].sort_values("row_id") for name, idx in zip(SPLITS, indices)}
    verify_split(parts)
    return parts


def verify_split(parts):
    for name, part in parts.items():
        if not set(part.intent) == set(INTENTS):
            raise ValueError(f"Missing intent class in {name}")
    for (name_a, a), (name_b, b) in combinations(parts.items(), 2):
        for field in ("row_id", "match_id", "conversation_id", "normalized"):
            if set(a[field]) & set(b[field]):
                raise ValueError(f"{field} overlaps between {name_a} and {name_b}")


def describe(frame):
    lengths = frame.text.str.split().str.len()
    return {
        "rows": len(frame),
        "matches": frame.match_id.nunique(),
        "conversations": frame.conversation_id.nunique(),
        "intent": {name: int(frame.intent.eq(name).sum()) for name in INTENTS},
        "toxic_rate": float(frame.label.mean()),
        "whitespace_words": {
            "mean": float(lengths.mean()),
            "median": float(lengths.median()),
            "p95": float(lengths.quantile(0.95)),
            "max": int(lengths.max()),
        },
    }


def main():
    paths = {name: download(name) for name in HASHES}
    frames = {
        name: pd.read_csv(paths[name], usecols=FIELDS, keep_default_na=False).rename(columns=FIELDS)
        for name in ("train", "valid")
    }
    blind = pd.read_csv(paths["test"], keep_default_na=False)
    raw = pd.concat(frames.values(), ignore_index=True)
    cleaned, audit = clean(raw)
    parts = group_split(cleaned)
    destination = DATA / "processed"
    destination.mkdir(parents=True, exist_ok=True)
    manifest = []
    for name, part in parts.items():
        part.drop(columns="normalized").to_csv(
            destination / f"{name}.csv", index=False, lineterminator="\n"
        )
        manifest.append(part[["row_id"]].assign(split=name))
    RESULTS.mkdir(exist_ok=True)
    pd.concat(manifest).sort_values("row_id").to_csv(
        RESULTS / "split_manifest.csv", index=False, lineterminator="\n"
    )
    overlap = {}
    for (a, left), (b, right) in combinations(
        (frames | {"test": blind.rename(columns=FIELDS)}).items(), 2
    ):
        overlap[f"{a}_{b}"] = {
            field: len(set(left[field]) & set(right[field]))
            for field in ("match_id", "conversation_id")
        }
    eda = {
        "source_revision": REVISION,
        "source_sha256": HASHES,
        "source_rows": {name: len(frame) for name, frame in frames.items()} | {"test": len(blind)},
        "source_official_test_labeled": "intentClass" in blind,
        "source_split_group_overlap": overlap,
        "raw_intent": {name: int(raw.intent.eq(name).sum()) for name in INTENTS},
        "cleaning": audit,
        "cleaned": describe(cleaned),
        "splits": {name: describe(part) for name, part in parts.items()},
        "seed": SEED,
        "shared_match_conversation_row_or_normalized_text": 0,
    }
    write_json(RESULTS / "data_audit.json", eda)
    print({name: value["rows"] for name, value in eda["splits"].items()}, flush=True)


if __name__ == "__main__":
    main()
