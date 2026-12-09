"""Train and evaluate CrashNet models on one stratified STATS19 split."""
import argparse
import copy
import os
import shutil
import tempfile
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import torch
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.utils.class_weight import compute_class_weight
from torch import nn

from src.models import ANN, EVALUATION_NAMES, make_ann
from src.preprocess import ARTIFACTS, CLASSES, ROOT, SEED, class_counts, prepare, write_json

matplotlib.use("Agg")
import matplotlib.pyplot as plt

CODES = np.array(list(CLASSES))
COLORS = {"baseline": "#B8AFA6", "tuned": "#FF7A1A", "forest": "#E8B84A",
          "logistic": "#7BB9C8", "naive_bayes": "#A598D2", "majority": "#89A879"}


def macro_f1(expected, predicted):
    return f1_score(expected, predicted, labels=np.arange(len(CODES)),
                    average="macro", zero_division=0)


def train_ann(name, matrices, labels, epochs, patience):
    torch.manual_seed(SEED)
    model = make_ann(name, matrices[0].shape[1], len(CODES))
    features = [torch.from_numpy(matrix) for matrix in matrices]
    targets = [torch.from_numpy(label.astype(np.int64)) for label in labels]
    train_x, val_x, _ = features
    train_y, val_y, _ = targets
    weights = compute_class_weight("balanced", classes=np.arange(len(CODES)), y=labels[0])
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32))
    optimizer = (torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=0.007)
                 if name == "tuned" else torch.optim.Adam(model.parameters(), lr=0.001))
    scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=0.00015)
                 if name == "tuned" else None)
    history = []
    best_score, best_state, best_epoch = (-np.inf, -np.inf), None, 0
    for epoch in range(1, epochs + 1):
        model.train()
        batches = torch.randperm(len(train_y)).split(512)
        for batch in batches:
            if len(batch) < 2:
                batch = torch.cat((batch, batches[0][:1]))
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(train_x[batch]), train_y[batch])
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            train_logits = torch.cat([model(batch) for batch in train_x.split(4096)])
            val_logits = torch.cat([model(batch) for batch in val_x.split(4096)])
            train_pred, val_pred = train_logits.argmax(1).numpy(), val_logits.argmax(1).numpy()
            entry = {
                "epoch": epoch, "train_loss": criterion(train_logits, train_y).item(),
                "val_loss": criterion(val_logits, val_y).item(),
                "train_accuracy": accuracy_score(labels[0], train_pred),
                "val_accuracy": accuracy_score(labels[1], val_pred),
                "train_macro_f1": macro_f1(labels[0], train_pred),
                "val_macro_f1": macro_f1(labels[1], val_pred),
                "learning_rate": optimizer.param_groups[0]["lr"],
            }
        history.append(entry)
        score = ((entry["val_macro_f1"], -entry["val_loss"]) if name == "tuned"
                 else (-entry["val_loss"], entry["val_macro_f1"]))
        if score > best_score:
            best_score, best_epoch = score, epoch
            best_state = copy.deepcopy(model.state_dict())
        print(f"{name:8} epoch {epoch:2}/{epochs} | validation loss "
              f"{entry['val_loss']:.4f} | macro F1 {entry['val_macro_f1']:.4f}", flush=True)
        if scheduler:
            scheduler.step()
        if epoch - best_epoch >= patience:
            break
    model.load_state_dict(best_state)
    return model, history, best_epoch


def ann_probabilities(model, matrix):
    model.eval()
    with torch.inference_mode():
        return torch.cat([
            model(batch).softmax(dim=1)
            for batch in torch.from_numpy(matrix).split(4096)
        ]).numpy()


def evaluate(expected, probabilities):
    predicted = CODES[probabilities.argmax(axis=1)]
    precision, recall, f1, support = precision_recall_fscore_support(
        expected, predicted, labels=CODES, zero_division=0
    )
    auc = None
    if len(np.unique(expected)) == len(CODES):
        auc = roc_auc_score(expected, probabilities, labels=CODES, average="macro", multi_class="ovr")
    return {
        "accuracy": accuracy_score(expected, predicted),
        "macro_f1": f1_score(expected, predicted, labels=CODES, average="macro", zero_division=0),
        "weighted_f1": f1_score(expected, predicted, labels=CODES, average="weighted", zero_division=0),
        "roc_auc_ovr": auc,
        "per_class": {label: {"precision": float(p), "recall": float(r), "f1": float(f),
                              "support": int(n)}
                      for label, p, r, f, n in zip(CLASSES.values(), precision, recall, f1, support)},
        "confusion_matrix": confusion_matrix(expected, predicted, labels=CODES).tolist(),
    }


def feature_importance(model, transform, test, labels, fields):
    limit = 3500
    if len(test) > limit:
        test, _, labels, _ = train_test_split(
            test, labels, train_size=limit, stratify=labels, random_state=SEED
        )
    expected = np.searchsorted(CODES, labels)
    baseline = macro_f1(expected, ann_probabilities(model, transform(test)).argmax(1))
    rng = np.random.default_rng(SEED)
    importance = []
    for field in fields:
        name = field["name"]
        shuffled = test.copy()
        declines = []
        for _ in range(5):
            shuffled[name] = rng.permutation(test[name].to_numpy())
            predicted = ann_probabilities(model, transform(shuffled)).argmax(1)
            declines.append(baseline - macro_f1(expected, predicted))
        importance.append({"feature": name, "label": field["label"],
                           "mean": float(np.mean(declines)), "std": float(np.std(declines))})
    return {"method": "Tuned ANN permutation importance on the held-out test set",
            "sample_rows": len(test), "repeats": 5,
            "features": sorted(importance, key=lambda field: field["mean"], reverse=True)}


def save_plots(directory, metrics, importance):
    plt.rcParams.update({
        "figure.facecolor": "#1C1C1C", "axes.facecolor": "#1C1C1C", "axes.edgecolor": "#6B625A",
        "axes.labelcolor": "#F4F0EA", "text.color": "#F4F0EA", "xtick.color": "#C8BFB6",
        "ytick.color": "#C8BFB6", "font.size": 10, "savefig.facecolor": "#1C1C1C"
    })

    def save(fig, filename):
        fig.savefig(directory / filename, dpi=220, bbox_inches="tight", pad_inches=0.25)
        plt.close(fig)

    for name, result in metrics.items():
        matrix = np.array(result["confusion_matrix"])
        proportions = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1)
        fig, ax = plt.subplots(figsize=(5.1, 4.1), layout="constrained")
        ax.imshow(proportions, cmap="YlOrBr", vmin=0, vmax=1)
        ax.set_xticks(range(3), CLASSES.values())
        ax.set_yticks(range(3), CLASSES.values())
        for row, col in np.ndindex(matrix.shape):
            color = "white" if proportions[row, col] > 0.73 else "#101010"
            ax.text(col, row, f"{matrix[row,col]:,}\n{proportions[row,col]:.1%}",
                    ha="center", va="center", color=color, fontweight="bold")
        ax.set(xlabel="Predicted severity", ylabel="Actual severity", title=EVALUATION_NAMES[name])
        save(fig, f"{name}_confusion.png")
        if result.get("history"):
            history = result["history"]
            fig, axes = plt.subplots(1, 3, figsize=(11, 3.2), layout="constrained")
            epochs = [point["epoch"] for point in history]
            for ax, metric, title in zip(axes, ("loss", "macro_f1", "accuracy"),
                                         ("Weighted loss", "Macro F1", "Accuracy")):
                for part, color in (("train", "#B8AFA6"), ("val", "#FF7A1A")):
                    ax.plot(epochs, [point[f"{part}_{metric}"] for point in history],
                            color=color, label="Train" if part == "train" else "Validation")
                ax.axvline(result["best_epoch"], ls=":", color="#C8BFB6")
                ax.set(xlabel="Epoch", title=title)
                ax.grid(alpha=0.15)
            axes[0].legend(facecolor="#272422", labelcolor="white")
            save(fig, f"{name}_history.png")

    fig, ax = plt.subplots(figsize=(10, 4), layout="constrained")
    x = np.arange(5)
    width = 0.8 / len(metrics)
    for pos, (key, result) in enumerate(metrics.items()):
        values = [result[metric] for metric in ("accuracy", "macro_f1", "weighted_f1")] + [
            result["per_class"][label]["recall"] for label in ("Serious", "Fatal")
        ]
        offset = (pos - (len(metrics) - 1) / 2) * width
        ax.bar(x + offset, values, width=width, color=COLORS[key], label=EVALUATION_NAMES[key])
    ax.set_xticks(x, ["Accuracy", "Macro F1", "Weighted F1", "Serious recall", "Fatal recall"])
    ax.set(ylim=(0, 1.05), ylabel="Held-out test score")
    ax.grid(axis="y", alpha=0.15)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3, fontsize=8,
              facecolor="#272422", labelcolor="white")
    save(fig, "model_comparison.png")

    ranked = list(reversed(importance["features"][:12]))
    fig, ax = plt.subplots(figsize=(7.4, 3.7), layout="constrained")
    ax.barh([item["label"] for item in ranked], [item["mean"] for item in ranked],
            xerr=[item["std"] for item in ranked], color="#FF7A1A", ecolor="#C8BFB6", capsize=3)
    ax.axvline(0, color="#B8AFA6", linewidth=1)
    ax.set(xlabel="Mean drop in test macro F1 after shuffling", title="Tuned ANN feature importance")
    save(fig, "feature_importance.png")


def run(args):
    torch.set_num_threads(args.threads)
    np.random.seed(SEED)
    preprocessor, schema, metadata, splits, labels = prepare(args.data_dir)

    def transform(frame):
        return np.ascontiguousarray(preprocessor.transform(frame), dtype=np.float32)

    matrices = [transform(frame) for frame in splits]
    nn_labels = [np.searchsorted(CODES, target) for target in labels]
    output = args.artifacts.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output, prefix=".training-") as temp:
        staged = Path(temp)
        plots = staged / "plots"
        plots.mkdir()
        results = {}
        for model_id in ANN:
            model, history, best_epoch = train_ann(
                model_id, matrices, nn_labels, args.epochs, args.patience
            )
            torch.save({"input_size": matrices[0].shape[1], "state_dict": model.state_dict()},
                       staged / f"{model_id}.pt")
            results[model_id] = evaluate(labels[2], ann_probabilities(model, matrices[2]))
            results[model_id].update(history=history, best_epoch=best_epoch)
            if model_id == "tuned":
                importance = feature_importance(model, transform, splits[2], labels[2], schema["features"])

        classifiers = {
            "forest": RandomForestClassifier(n_estimators=args.trees, max_depth=16, min_samples_leaf=12,
                                             class_weight="balanced_subsample", n_jobs=args.threads,
                                             random_state=SEED),
            "logistic": LogisticRegression(class_weight="balanced", max_iter=1000),
            "naive_bayes": GaussianNB(var_smoothing=0.01),
            "majority": DummyClassifier(strategy="constant", constant=3),
        }
        for name, classifier in classifiers.items():
            print(f"Evaluating {EVALUATION_NAMES[name]}", flush=True)
            classifier.fit(matrices[0], labels[0])
            results[name] = evaluate(labels[2], classifier.predict_proba(matrices[2]))
            if name != "majority":
                joblib.dump(classifier, staged / f"{name}.joblib", compress=3)
        joblib.dump(preprocessor, staged / "preprocessor.joblib", compress=3)
        write_json(staged / "feature_schema.json", schema)
        write_json(staged / "dataset.json", metadata)
        write_json(staged / "metrics.json", {
            "evaluation_split": "test", "test_distribution": class_counts(labels[2]),
            "classes": schema["classes"], "models": results, "feature_importance": importance,
            "training_config": {"max_epochs": args.epochs, "patience": args.patience,
                                "forest_trees": args.trees, "seed": SEED},
        })
        save_plots(plots, results, importance)
        # Inference uses the metrics manifest to decide which artifacts to load.
        for file in sorted(staged.rglob("*"), key=lambda path: (path.name == "metrics.json", path)):
            if file.is_file():
                target = output / file.relative_to(staged)
                target.parent.mkdir(parents=True, exist_ok=True)
                # Create the published file under its destination's permissions.
                # A rename from the private training folder can retain its ACL on Windows.
                pending = target.with_name(f"{staged.name}-{target.name}")
                try:
                    shutil.copyfile(file, pending)
                    os.replace(pending, target)
                finally:
                    pending.unlink(missing_ok=True)
    for name, result in results.items():
        print(f"{EVALUATION_NAMES[name]}: accuracy {result['accuracy']:.3f}, "
              f"macro F1 {result['macro_f1']:.3f}", flush=True)
    print(f"Artifacts saved to {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT)
    parser.add_argument("--artifacts", type=Path, default=ARTIFACTS)
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--trees", type=int, default=90)
    parser.add_argument("--threads", type=int, default=min(4, os.cpu_count() or 1))
    arguments = parser.parse_args()
    if min(arguments.epochs, arguments.patience, arguments.trees, arguments.threads) < 1:
        parser.error("Training options must be positive integers.")
    run(arguments)

