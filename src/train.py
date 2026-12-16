"""Train four distinct ANN architectures and an improved MLP on RTA data."""
import argparse
import os
from pathlib import Path

import matplotlib
import numpy as np
import torch
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support, roc_auc_score)
from sklearn.utils.class_weight import compute_class_weight
from torch import nn

from src.models import EVALUATION_NAMES, MODEL_CONFIG, make_model
from src.preprocess import ARTIFACTS, CLASSES, ROOT, prepare, write_json

matplotlib.use("Agg")
import matplotlib.pyplot as plt

IDS = list(MODEL_CONFIG)
SEED = 42


def evaluate(expected, probabilities):
    predicted = probabilities.argmax(axis=1)
    precision, recall, f1, support = precision_recall_fscore_support(
        expected, predicted, labels=list(CLASSES), zero_division=0)
    return {
        "accuracy": float(accuracy_score(expected, predicted)),
        "macro_f1": float(f1_score(expected, predicted, labels=list(CLASSES),
                                   average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(expected, predicted, labels=list(CLASSES),
                                      average="weighted", zero_division=0)),
        "roc_auc_ovr": float(roc_auc_score(expected, probabilities, multi_class="ovr",
                                            labels=list(CLASSES), average="macro")),
        "per_class": {CLASSES[label]: {"precision": float(p), "recall": float(r),
                                       "f1": float(score), "support": int(n)}
                      for label, p, r, score, n in zip(CLASSES, precision, recall, f1, support)},
        "confusion_matrix": confusion_matrix(expected, predicted, labels=list(CLASSES)).tolist(),
    }


def fit_model(model_id, matrices, labels, vocab_sizes, epochs, patience):
    torch.manual_seed(SEED)
    model = make_model(model_id, vocab_sizes, len(CLASSES))
    tensors = [(torch.from_numpy(cat), torch.from_numpy(cycle)) for cat, cycle in matrices]
    targets = [torch.from_numpy(values.astype(np.int64)) for values in labels]
    train_cat, train_time = tensors[0]
    val_cat, val_time = tensors[1]
    train_y, val_y = targets[:2]
    weights = compute_class_weight("balanced", classes=np.arange(len(CLASSES)), y=labels[0])
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32))
    tuned = model_id == "improved"
    optimizer = (torch.optim.AdamW(model.parameters(), lr=.0007, weight_decay=.001)
                 if tuned else torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.003))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=.00005)
    best_score, best_state, best_epoch, history = (-np.inf, -np.inf, -np.inf), None, 0, []
    for epoch in range(1, epochs + 1):
        model.train()
        for batch in torch.randperm(len(train_y)).split(256):
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(train_cat[batch], train_time[batch]), train_y[batch])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            logits = torch.cat([model(c, t) for c, t in zip(val_cat.split(2048), val_time.split(2048))])
            val_pred = logits.argmax(1).numpy()
            probabilities = logits.softmax(1).numpy()
            entry = {"epoch": epoch,
                     "train_loss": float(loss.detach()),
                     "val_loss": float(criterion(logits, val_y)),
                     "val_accuracy": float(accuracy_score(labels[1], val_pred)),
                     "val_macro_f1": float(f1_score(labels[1], val_pred, labels=list(CLASSES),
                                                     average="macro", zero_division=0)),
                     "learning_rate": optimizer.param_groups[0]["lr"]}
        history.append(entry)
        score = (entry["val_macro_f1"], entry["val_accuracy"], -entry["val_loss"])
        if score > best_score:
            best_score, best_epoch = score, epoch
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
        print(f"{model_id:14} epoch {epoch:2}/{epochs} | val accuracy "
              f"{entry['val_accuracy']:.3f} | macro F1 {entry['val_macro_f1']:.3f}", flush=True)
        scheduler.step()
        if epoch - best_epoch >= patience:
            break
    model.load_state_dict(best_state)
    return model.eval(), history, best_epoch


def probabilities(model, matrix):
    cat, cycle = (torch.from_numpy(array) for array in matrix)
    model.eval()
    with torch.inference_mode():
        return torch.cat([model(c, t).softmax(1)
                          for c, t in zip(cat.split(2048), cycle.split(2048))]).numpy()


def save_plots(directory, results, importance):
    directory.mkdir(parents=True, exist_ok=True)
    for model_id, result in results.items():
        matrix = np.asarray(result["confusion_matrix"])
        rates = matrix / np.maximum(matrix.sum(1, keepdims=True), 1)
        fig, ax = plt.subplots(figsize=(5.2, 4.2), layout="constrained")
        ax.imshow(rates, cmap="YlOrBr", vmin=0, vmax=1)
        labels = list(CLASSES.values())
        ax.set_xticks(range(len(labels)), labels, rotation=20, ha="right")
        ax.set_yticks(range(len(labels)), labels)
        for row, col in np.ndindex(matrix.shape):
            ax.text(col, row, f"{matrix[row, col]:,}\n{rates[row, col]:.1%}",
                    ha="center", va="center", color="white" if rates[row, col] > .7 else "#111")
        ax.set(xlabel="Predicted", ylabel="Actual", title=EVALUATION_NAMES[model_id])
        fig.savefig(directory / f"{model_id}_confusion.png", dpi=180, bbox_inches="tight")
        plt.close(fig)
        history = result.get("history", [])
        if history:
            fig, axes = plt.subplots(1, 2, figsize=(8, 3), layout="constrained")
            for ax, key, title in zip(axes, ("val_loss", "val_macro_f1"),
                                      ("Validation loss", "Validation Macro F1")):
                ax.plot([point["epoch"] for point in history], [point[key] for point in history])
                ax.axvline(result["best_epoch"], ls=":", color="#FF7A1A")
                ax.set(xlabel="Epoch", title=title)
                ax.grid(alpha=.2)
            fig.savefig(directory / f"{model_id}_history.png", dpi=180, bbox_inches="tight")
            plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
    ids = list(results)
    x = np.arange(len(ids))
    for index, metric in enumerate(("accuracy", "macro_f1", "weighted_f1")):
        ax.bar(x + (index - 1) * .24, [results[name][metric] for name in ids],
               width=.23, label=metric.replace("_", " ").title())
    ax.set_xticks(x, [EVALUATION_NAMES[name] for name in ids], rotation=18, ha="right")
    ax.set_ylim(0, 1)
    ax.legend()
    ax.set_ylabel("Held-out test score")
    fig.savefig(directory / "model_comparison.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    ranked = sorted(importance, key=lambda item: item["mean"], reverse=True)[:12]
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    ax.barh([item["label"] for item in reversed(ranked)],
            [item["mean"] for item in reversed(ranked)], color="#FF7A1A")
    ax.set_xlabel("Test Macro F1 drop after shuffling feature")
    ax.set_title("Improved MLP permutation importance")
    fig.savefig(directory / "feature_importance.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def run(args):
    torch.set_num_threads(args.threads)
    schema, dataset, vocabs, matrices, labels = prepare(args.data_dir)
    vocab_sizes = [len(vocabs[name]) for name in vocabs]
    args.artifacts.mkdir(parents=True, exist_ok=True)
    results, models = {}, {}
    for model_id in IDS:
        model, history, best_epoch = fit_model(
            model_id, matrices, labels, vocab_sizes, args.epochs, args.patience)
        models[model_id] = model
        torch.save({"model_id": model_id, "vocab_sizes": vocab_sizes,
                    "state_dict": model.state_dict()}, args.artifacts / f"{model_id}.pt")
        results[model_id] = evaluate(labels[2], probabilities(model, matrices[2]))
        results[model_id].update(history=history, best_epoch=best_epoch)
    majority = int(np.bincount(labels[0]).argmax())
    reference = np.zeros((len(labels[2]), len(CLASSES)), dtype=np.float32)
    reference[:, majority] = 1
    results["majority"] = evaluate(labels[2], reference)
    # Permutation importance on the improved MLP, using the held-out test set.
    rng = np.random.default_rng(SEED)
    cat_test, time_test = matrices[2]
    base = f1_score(labels[2], probabilities(models["improved"], matrices[2]).argmax(1),
                     labels=list(CLASSES), average="macro", zero_division=0)
    importance = []
    for index, field in enumerate(schema["features"]):
        shuffled = cat_test.copy()
        shuffled[:, index] = rng.permutation(shuffled[:, index])
        score = f1_score(labels[2], probabilities(models["improved"],
            (shuffled, time_test)).argmax(1), labels=list(CLASSES), average="macro", zero_division=0)
        importance.append({"feature": field["name"], "label": field["label"],
                           "mean": float(base - score), "std": 0.0})
    metrics = {"evaluation_split": "test", "test_distribution": dataset["splits"]["test"]["class_distribution"],
               "classes": schema["classes"], "models": results,
               "feature_importance": {"method": "Improved MLP single-shuffle test Macro F1 drop",
                                      "sample_rows": len(labels[2]), "repeats": 1,
                                      "features": sorted(importance, key=lambda f: f["mean"], reverse=True)},
               "training_config": {"max_epochs": args.epochs, "patience": args.patience, "seed": SEED,
                                   "selection_metric": "validation Macro F1, then accuracy"}}
    write_json(args.artifacts / "feature_schema.json", schema)
    write_json(args.artifacts / "dataset.json", dataset)
    write_json(args.artifacts / "preprocessor.json", {"vocabularies": vocabs})
    write_json(args.artifacts / "metrics.json", metrics)
    save_plots(args.artifacts / "plots", results, importance)
    for name, result in results.items():
        print(f"{EVALUATION_NAMES[name]}: accuracy {result['accuracy']:.3f}, "
              f"macro F1 {result['macro_f1']:.3f}", flush=True)
    print(f"Artifacts saved to {args.artifacts.resolve()}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT)
    parser.add_argument("--artifacts", type=Path, default=ARTIFACTS)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--threads", type=int, default=min(4, os.cpu_count() or 1))
    run(parser.parse_args())
