"""Shared evaluation metrics for CrashNet."""
from __future__ import annotations
import time
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
    precision_recall_fscore_support, roc_auc_score, average_precision_score,
    classification_report
)

CLASSES = {0: "Fatal injury", 1: "Serious Injury", 2: "Slight Injury"}
LABELS = list(CLASSES.keys())
CLASS_NAMES = [CLASSES[i] for i in LABELS]


def evaluate_predictions(y_true, probs, latency_ms_per_sample=None, param_count=None):
    y_true = np.asarray(y_true).astype(int)
    probs = np.asarray(probs, dtype=np.float32)
    pred = probs.argmax(axis=1)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, pred, labels=LABELS, zero_division=0)
    # per-class ROC/PR AUC (one-vs-rest)
    per_class = {}
    for i, name in enumerate(CLASS_NAMES):
        yt = (y_true == i).astype(int)
        ps = probs[:, i]
        try:
            roc = float(roc_auc_score(yt, ps))
        except Exception:
            roc = None
        try:
            pr = float(average_precision_score(yt, ps))
        except Exception:
            pr = None
        per_class[name] = {
            "precision": float(precision[i]), "recall": float(recall[i]), "f1": float(f1[i]),
            "support": int(support[i]), "roc_auc_ovr": roc, "pr_auc": pr,
        }
    try:
        roc_macro = float(roc_auc_score(y_true, probs, multi_class="ovr", labels=LABELS, average="macro"))
    except Exception:
        roc_macro = None
    try:
        pr_macro = float(average_precision_score((np.arange(len(CLASS_NAMES)) == y_true[:, None]).astype(int), probs, average="macro"))
    except Exception:
        pr_macro = None
    out = {
        "accuracy": float(accuracy_score(y_true, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
        "macro_f1": float(f1_score(y_true, pred, labels=LABELS, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, pred, labels=LABELS, average="weighted", zero_division=0)),
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "roc_auc_ovr": roc_macro,
        "pr_auc_macro": pr_macro,
        "per_class": per_class,
        "confusion_matrix": confusion_matrix(y_true, pred, labels=LABELS).tolist(),
        "classification_report": classification_report(y_true, pred, labels=LABELS, target_names=CLASS_NAMES, zero_division=0, output_dict=True),
    }
    if latency_ms_per_sample is not None:
        out["latency_ms_per_sample"] = float(latency_ms_per_sample)
    if param_count is not None:
        out["param_count"] = int(param_count)
    return out


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def measure_latency_ms(model, sample_cat, sample_time, runs=100, warmup=20):
    model.eval()
    with torch.inference_mode():
        for _ in range(warmup):
            model(sample_cat, sample_time)
        t0 = time.perf_counter()
        for _ in range(runs):
            model(sample_cat, sample_time)
        dt = (time.perf_counter() - t0) * 1000 / runs
    return float(dt)
