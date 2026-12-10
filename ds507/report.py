"""Generate the numeric LaTeX inputs from the held-out evaluation artifacts."""

import json
from pathlib import Path

from .common import RESULTS

NAMES = {
    "majority": "Majority",
    "logreg": "TF--IDF + LR",
    "svm": "TF--IDF + SVM",
    "qwen06b_bf16_zero": "0.6B zero-shot",
    "qwen06b_bf16_adapted": "0.6B LoRA",
    "qwen4b_nf4_zero": "4B NF4 zero-shot",
    "qwen4b_nf4_adapted": "4B QLoRA",
}


def read(name):
    return json.loads((RESULTS / f"{name}.json").read_text(encoding="utf-8"))


def f1(model):
    return f"{model['toxic_f1']:.3f}"


def interval(bounds):
    return "[" + ", ".join(f"{value:.3f}" for value in bounds) + "]"


def main():
    data, metrics = read("data_audit"), read("metrics")
    baseline = read("baseline_runs")
    paired = read("paired_analysis")["pairs"]
    train, val, test = (data["splits"][key] for key in ("train", "validation", "test"))
    clean = data["cleaning"]
    lr, svm = metrics["logreg"], metrics["svm"]
    base_key, lora_key = "qwen06b_bf16_zero", "qwen06b_bf16_adapted"
    base, lora = metrics[base_key], metrics[lora_key]
    run = read("qwen06b_bf16_training")
    delta = paired[f"{lora_key}_minus_svm"]
    four_key = "qwen4b_nf4_adapted"
    four_zero_key = "qwen4b_nf4_zero"
    four, four_zero = metrics.get(four_key), metrics.get(four_zero_key)
    raw = data["raw_intent"]
    explicit, implicit = lora["intent"]["E"], lora["intent"]["I"]
    numbers = {
        "VocabularySize": f"{baseline['vocabulary_size']:,}",
        "LrC": f"{baseline['logreg']['C']:g}",
        "SvmC": f"{baseline['svm']['C']:g}",
        "LrWeight": "inverse-frequency" if baseline["logreg"]["class_weight"] else "uniform",
        "SvmWeight": "inverse-frequency" if baseline["svm"]["class_weight"] else "uniform",
        "RawN": f"{sum(raw.values()):,}",
        "CleanN": f"{data['cleaned']['rows']:,}",
        "BlankN": f"{clean['blank']:,}",
        "ConflictN": f"{clean['conflicting_duplicate_rows']:,}",
        "ConflictGroups": f"{clean['conflicting_duplicate_groups']:,}",
        "DuplicateN": f"{clean['consistent_duplicate_rows_removed']:,}",
        "TrainN": f"{train['rows']:,}",
        "ValN": f"{val['rows']:,}",
        "TestN": f"{test['rows']:,}",
        "TestMatches": f"{test['matches']:,}",
        "ExplicitN": f"{test['intent']['E']:,}",
        "ImplicitN": f"{test['intent']['I']:,}",
        "TestToxicN": f"{test['intent']['E'] + test['intent']['I']:,}",
        "TestRate": f"{100 * test['toxic_rate']:.1f}",
        "CleanMedian": f"{data['cleaned']['whitespace_words']['median']:.0f}",
        "CleanUpper": f"{data['cleaned']['whitespace_words']['p95']:.0f}",
        "RawRate": f"{100 * (raw['E'] + raw['I']) / sum(raw.values()):.1f}",
        "RawOverlap": f"{data['source_split_group_overlap']['train_valid']['match_id']:,}",
        "LrF": f1(lr),
        "SvmF": f1(svm),
        "BaseF": f1(base),
        "LoraF": f1(lora),
        "LoraMacro": f"{lora['macro_f1']:.3f}",
        "LoraExp": f"{100 * explicit['positive_rate']:.1f}",
        "LoraImp": f"{100 * implicit['positive_rate']:.1f}",
        "LrImp": f"{100 * lr['intent']['I']['positive_rate']:.1f}",
        "LoraExpHits": f"{explicit['predicted_toxic']:,}",
        "LoraImpHits": f"{implicit['predicted_toxic']:,}",
        "LoraFp": f"{lora['confusion'][0][1]:,}",
        "LoraFn": f"{lora['confusion'][1][0]:,}",
        "LoraTp": f"{lora['confusion'][1][1]:,}",
        "LrFp": f"{lr['confusion'][0][1]:,}",
        "LrTp": f"{lr['confusion'][1][1]:,}",
        "BasePositives": f"{base['confusion'][0][1] + base['confusion'][1][1]:,}",
        "LoraDelta": f"{lora['toxic_f1'] - svm['toxic_f1']:.3f}",
        "LoraDeltaCi": interval(delta["toxic_f1_delta_ci95"]),
        "LoraVal": f"{run['epochs'][0]['validation_toxic_f1']:.3f}",
        "LoraLoss": f"{run['epochs'][0]['loss']:.3f}",
        "LoraSteps": f"{run['epochs'][0]['step']:,}",
        "LoraTrainSeconds": f"{run['training_seconds_including_validation']:.0f}",
        "LoraPeak": f"{run['peak_cuda_allocated_mib'] / 1024:.2f}",
        "LoraTrainable": f"{run['trainable_parameters']:,}",
        "RecoverExp": str(delta["intent"]["E"]["new_toxic"]),
        "LoseExp": str(delta["intent"]["E"]["new_non_toxic"]),
        "RecoverImp": str(delta["intent"]["I"]["new_toxic"]),
        "LoseImp": str(delta["intent"]["I"]["new_non_toxic"]),
    }
    if four_zero:
        numbers["FourBaseF"] = f1(four_zero)
    if four:
        run4 = read("qwen4b_nf4_training")
        diff = paired[f"{four_key}_minus_{four_zero_key}"]["toxic_f1_delta_ci95"]
        numbers.update(
            {
                "FourTrain": f"{run4['train_rows']:,}",
                "FourTrainable": f"{run4['trainable_parameters']:,}",
                "FourSteps": f"{run4['epochs'][0]['step']:,}",
                "FourTrainSecs": f"{run4['training_seconds_including_validation']:.0f}",
                "FourPeak": f"{run4['peak_cuda_allocated_mib'] / 1024:.2f}",
                "FourVal": f"{run4['epochs'][0]['validation_toxic_f1']:.3f}",
                "FourTuneF": f1(four),
                "FourDelta": f"{four['toxic_f1'] - four_zero['toxic_f1']:+.3f}",
                "FourDeltaCi": interval(diff),
                "FourExp": f"{100 * four['intent']['E']['positive_rate']:.1f}",
                "FourImp": f"{100 * four['intent']['I']['positive_rate']:.1f}",
            }
        )
    out = [rf"\newcommand{{\{name}}}{{{value}}}" for name, value in numbers.items()]
    out.extend(
        [
            r"\newif\iflarger",
            r"\largertrue" if four else r"\largerfalse",
            r"\newif\iflargerzero",
            r"\largerzerotrue" if four_zero else r"\largerzerofalse",
        ]
    )
    table_rows, subgroup_rows = [], []
    for name, display in NAMES.items():
        if name not in metrics:
            continue
        entry = metrics[name]
        fields = ["toxic_precision", "toxic_recall", "toxic_f1", "macro_f1", "accuracy"]
        row = [display] + [f"{entry[field]:.3f}" for field in fields]
        time = entry["inference_ms_per_message"]
        row.append("--" if time is None else f"{time:.3f}")
        table_rows.append(" & ".join(row) + r" \\")
        sub = [display]
        for key in ("E", "I"):
            values = entry["intent"][key]
            sub.extend(
                [
                    f"{values['predicted_toxic']}/{values['n']}",
                    f"{100 * values['positive_rate']:.1f}",
                ]
            )
        subgroup_rows.append(" & ".join(sub) + r" \\")
    out.extend([r"\newcommand{\resultrows}{%", *table_rows, "}"])
    out.extend([r"\newcommand{\subgrouprows}{%", *subgroup_rows, "}"])
    target = Path("report/results_generated.tex")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(out) + "\n", encoding="ascii")


if __name__ == "__main__":
    main()
