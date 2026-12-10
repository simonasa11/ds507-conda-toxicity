import argparse
import json
from collections import OrderedDict

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from .common import INTENTS, PREDICTIONS, RESULTS, SEED, read_split, write_json

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402

DISPLAY = {
    "majority": "Majority",
    "logreg": "TF-IDF + LR",
    "svm": "TF-IDF + SVM",
    "qwen06b_bf16_zero": "0.6B zero-shot",
    "qwen06b_bf16_adapted": "0.6B LoRA",
    "qwen4b_nf4_zero": "4B NF4 zero-shot",
    "qwen4b_nf4_adapted": "4B QLoRA",
}
COLORS = ["#7d8794", "#305f8f", "#487cab", "#bd7745", "#187b72", "#9f5c72", "#6751a2"]
FIGURES = RESULTS / "figures"


def aligned_prediction(path, test):
    pred = pd.read_csv(path)
    if pred.row_id.duplicated().any() or set(pred.row_id) != set(test.row_id):
        raise ValueError(f"{path} must have one prediction per test ID")
    if not pred.predicted.isin([0, 1]).all() or not np.isfinite(pred.score).all():
        raise ValueError(f"{path} contains invalid predictions")
    return pred.set_index("row_id").loc[test.row_id, "predicted"].to_numpy()


def summarize(test, pred):
    true = test.label.to_numpy()
    return {
        "n": len(true),
        "accuracy": float(accuracy_score(true, pred)),
        "macro_f1": float(f1_score(true, pred, average="macro")),
        "toxic_precision": float(precision_score(true, pred, zero_division=0)),
        "toxic_recall": float(recall_score(true, pred, zero_division=0)),
        "toxic_f1": float(f1_score(true, pred, zero_division=0)),
        "confusion": confusion_matrix(true, pred, labels=[0, 1]).tolist(),
        "intent": {
            intent: {
                "n": int(test.intent.eq(intent).sum()),
                "predicted_toxic": int(pred[test.intent.eq(intent)].sum()),
                "positive_rate": float(pred[test.intent.eq(intent)].mean()),
            }
            for intent in INTENTS
        },
    }


def match_bootstrap(test, predictions, draws=3000):
    groups, inverse = np.unique(test.match_id.to_numpy(), return_inverse=True)
    rng = np.random.default_rng(SEED)
    resamples = rng.integers(0, len(groups), size=(draws, len(groups)))
    true = test.label.to_numpy()
    replicates = {}
    intervals = {}
    for model, pred in predictions.items():
        counts = np.column_stack(
            [np.bincount(inverse, weights=2 * true + pred == cell) for cell in range(4)]
        )
        tn, fp, fn, tp = counts[resamples].sum(axis=1).T
        toxic_f1 = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
        replicates[model] = toxic_f1
        intervals[model] = np.quantile(toxic_f1, [0.025, 0.975]).tolist()
    pairs = {}
    for key, adapted in predictions.items():
        if not key.endswith("_adapted"):
            continue
        others = [key.removesuffix("_adapted") + "_zero", "svm"]
        for ref in others:
            if ref not in predictions:
                continue
            pair = f"{key}_minus_{ref}"
            pairs[pair] = {
                "toxic_f1_delta_ci95": np.quantile(
                    replicates[key] - replicates[ref], [0.025, 0.975]
                ).tolist(),
                "intent": {},
            }
            original = predictions[ref]
            for intent in INTENTS:
                mask = test.intent.eq(intent).to_numpy()
                pairs[pair]["intent"][intent] = {
                    "new_toxic": int(np.sum(mask & (adapted == 1) & (original == 0))),
                    "new_non_toxic": int(np.sum(mask & (adapted == 0) & (original == 1))),
                }
    return {"draws": draws, "groups": len(groups), "toxic_f1_ci95": intervals, "pairs": pairs}


def save_plot(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight", pad_inches=0.05)
    fig.savefig(FIGURES / f"{name}.png", dpi=175, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def comparison(metrics, intervals):
    labels = [DISPLAY[name] for name in metrics]
    y = np.arange(len(labels))
    fig, axes = plt.subplots(
        1, 2, figsize=(7.35, max(2.1, 0.33 * len(labels) + 0.6)), sharey=True, layout="constrained"
    )
    for ax, key, title in zip(axes, ["toxic_f1", "macro_f1"], ["Toxic-class F1", "Macro F1"]):
        values = [entry[key] for entry in metrics.values()]
        ax.barh(y, values, color=COLORS[: len(labels)], height=0.61)
        if key == "toxic_f1":
            bounds = np.array([intervals[name] for name in metrics])
            errors = np.maximum(0, np.vstack((values - bounds[:, 0], bounds[:, 1] - values)))
            ax.errorbar(values, y, xerr=errors, fmt="none", color="#1e2b3a", capsize=2, lw=0.85)
        ax.set(xlim=(0, 1), title=title, yticks=y, yticklabels=labels)
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis="x", alpha=0.24)
        ax.set_axisbelow(True)
    axes[0].invert_yaxis()
    save_plot(fig, "model_comparison")


def matrices(metrics):
    columns = min(3, len(metrics))
    rows = int(np.ceil(len(metrics) / columns))
    fig, axes = plt.subplots(
        rows, columns, figsize=(3.05 * columns, 2.65 * rows), squeeze=False, layout="constrained"
    )
    maximum = max(np.asarray(item["confusion"]).max() for item in metrics.values())
    for ax, (name, entry) in zip(axes.flat, metrics.items()):
        counts = np.asarray(entry["confusion"])
        ax.imshow(counts, cmap="Blues", vmin=0, vmax=maximum)
        for row, col in np.ndindex(2, 2):
            ax.text(
                col,
                row,
                f"{counts[row, col]:,}",
                ha="center",
                va="center",
                color="white" if counts[row, col] > 0.56 * maximum else "#162437",
            )
        ax.set(
            title=DISPLAY[name],
            xticks=[0, 1],
            yticks=[0, 1],
            xticklabels=["Non-toxic", "Toxic"],
            yticklabels=["Non-toxic", "Toxic"],
            xlabel="Predicted",
            ylabel="Actual",
        )
    for ax in list(axes.flat)[len(metrics) :]:
        ax.set_visible(False)
    save_plot(fig, "confusion_matrices")


def subgroups(metrics):
    x = np.arange(len(metrics))
    explicit = [entry["intent"]["E"]["positive_rate"] for entry in metrics.values()]
    implicit = [entry["intent"]["I"]["positive_rate"] for entry in metrics.values()]
    fig, ax = plt.subplots(figsize=(7.4, 3.2), layout="constrained")
    ax.bar(x - 0.19, explicit, 0.37, label="Explicit", color="#315f91")
    ax.bar(x + 0.19, implicit, 0.37, label="Implicit", color="#b56237")
    ax.set(
        ylim=(0, 1.08), xticks=x, xticklabels=[DISPLAY[name] for name in metrics], ylabel="Recall"
    )
    ax.tick_params(axis="x", rotation=22)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(frameon=False, ncol=2, loc="upper left")
    ax.grid(axis="y", alpha=0.24)
    ax.set_axisbelow(True)
    save_plot(fig, "toxicity_subgroups")


def eda_figure(audit):
    labels = ("Explicit", "Implicit", "Action", "Other")
    before = np.array([audit["raw_intent"][key] for key in INTENTS])
    after = np.array([audit["cleaned"]["intent"][key] for key in INTENTS])
    x = np.arange(len(INTENTS))
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.55), layout="constrained")
    ax = axes[0]
    ax.bar(x - 0.19, before / before.sum(), 0.36, color="#a2aebb", label="Labeled release")
    ax.bar(x + 0.19, after / after.sum(), 0.36, color="#305f8f", label="Cleaned")
    ax.set(xticks=x, xticklabels=labels, ylabel="Share", ylim=(0, 0.86))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(frameon=False, fontsize=8)
    ax = axes[1]
    for split, shade in zip(("train", "validation", "test"), ("#193854", "#187b72", "#b56237")):
        lengths = read_split(split).text.str.split().str.len().clip(upper=30)
        fraction = lengths.value_counts(normalize=True).reindex(range(1, 31), fill_value=0)
        ax.step(fraction.index, fraction, where="mid", label=split.capitalize(), color=shade)
    ax.set(xlabel="Words per message (30 includes longer)", ylabel="Share")
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(frameon=False, fontsize=8)
    save_plot(fig, "dataset_eda")


def training_figures(predictions):
    summary, summary_ax = plt.subplots(figsize=(3.48, 1.86), layout="constrained")
    for path in sorted(RESULTS.glob("qwen*_training.json")):
        adapted = path.stem.removesuffix("_training") + "_adapted"
        if adapted not in predictions:
            continue
        run = json.loads(path.read_text(encoding="utf-8"))
        history, epochs = pd.DataFrame(run["per_step"]), pd.DataFrame(run["epochs"])
        fig, (ax, val_ax) = plt.subplots(1, 2, figsize=(7.1, 2.35), layout="constrained")
        ax.plot(history.step, history.loss, color="#a1b6c8", lw=0.7, label="Step")
        ax.plot(
            history.step,
            history.loss.rolling(20, min_periods=1).mean(),
            color="#1e5b89",
            lw=1.6,
            label="20-step mean",
        )
        ax.set(xlabel="Optimizer step", ylabel="Assistant-token loss")
        ax.legend(frameon=False, fontsize=8)
        val_ax.plot(epochs.epoch, epochs.validation_toxic_f1, "o-", color="#187b72")
        val_ax.set(
            xlabel="Completed epoch",
            ylabel="Validation toxic F1",
            ylim=(0, 1),
            xticks=epochs.epoch.tolist(),
        )
        val_ax.yaxis.set_major_formatter(PercentFormatter(1))
        save_plot(fig, path.stem)
        count = len(history)
        summary_ax.plot(
            history.step / count,
            history.loss.rolling(20, min_periods=1).mean(),
            lw=1.2,
            label=DISPLAY[adapted],
        )
    if summary_ax.lines:
        summary_ax.set(xlabel="Fraction of epoch", ylabel="Training loss", yscale="log")
        summary_ax.xaxis.set_major_formatter(PercentFormatter(1))
        summary_ax.legend(frameon=False, fontsize=7)
        summary_ax.grid(axis="y", alpha=0.24)
        save_plot(summary, "training_summary")
    else:
        plt.close(summary)


def main():
    parser = argparse.ArgumentParser(description="Evaluate the held-out CONDA split")
    parser.add_argument("--require-qwen", action="store_true", help="Require both 0.6B models")
    parser.add_argument("--core-only", action="store_true", help="Exclude optional 4B results")
    parser.add_argument(
        "--local-examples", action="store_true", help="Write an ignored chat review file"
    )
    args = parser.parse_args()
    test = read_split("test")
    predictions = OrderedDict(
        (name, aligned_prediction(PREDICTIONS / f"{name}.csv", test))
        for name in DISPLAY
        if (PREDICTIONS / f"{name}.csv").is_file()
        and not (args.core_only and name.startswith("qwen4b"))
    )
    required = {"majority", "logreg", "svm"}
    if args.require_qwen:
        required |= {"qwen06b_bf16_zero", "qwen06b_bf16_adapted"}
    if required - predictions.keys():
        raise FileNotFoundError(f"Missing prediction sets: {sorted(required - predictions.keys())}")
    audit = json.loads((RESULTS / "data_audit.json").read_text(encoding="utf-8"))
    settings = json.loads((RESULTS / "baseline_runs.json").read_text(encoding="utf-8"))
    metrics = {}
    for name, pred in predictions.items():
        entry = summarize(test, pred)
        if name.startswith("qwen"):
            run = json.loads((RESULTS / f"{name}.json").read_text(encoding="utf-8"))
        else:
            run = settings.get(name, {})
        entry["inference_ms_per_message"] = run.get("inference_ms_per_message")
        entry["batch_size"] = run.get("batch_size")
        metrics[name] = entry
    uncertainty = match_bootstrap(test, predictions)
    comparison(metrics, uncertainty["toxic_f1_ci95"])
    subgroups(metrics)
    matrices(metrics)
    eda_figure(audit)
    training_figures(predictions)
    write_json(RESULTS / "metrics.json", metrics)
    write_json(RESULTS / "paired_analysis.json", uncertainty)
    columns = (
        "accuracy",
        "toxic_precision",
        "toxic_recall",
        "toxic_f1",
        "macro_f1",
        "inference_ms_per_message",
        "batch_size",
    )
    table = pd.DataFrame(
        {
            name: {key: entry[key] for key in columns}
            | {
                "explicit_recall": entry["intent"]["E"]["positive_rate"],
                "implicit_recall": entry["intent"]["I"]["positive_rate"],
            }
            for name, entry in metrics.items()
        }
    ).T
    table.to_csv(RESULTS / "metrics.csv", index_label="model", lineterminator="\n")
    print(table.round(4).to_string(), flush=True)
    if args.local_examples:
        errors = []
        for name, pred in predictions.items():
            if name == "majority":
                continue
            view = test.assign(predicted=pred)
            wrong = view.loc[
                view.label.ne(view.predicted), ["row_id", "intent", "text", "predicted"]
            ]
            for _, group in wrong.groupby("intent", sort=False):
                errors.append(
                    group.sample(n=min(len(group), 20), random_state=SEED).assign(model=name)
                )
        pd.concat(errors).to_csv(RESULTS / "local_errors.csv", index=False, encoding="utf-8")


if __name__ == "__main__":
    main()
