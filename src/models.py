"""Shared model architecture and display metadata."""
from torch import nn

MODEL_NAMES = {
    "tuned": "CrashNet Tuned ANN",
    "baseline": "CrashNet Baseline ANN",
    "forest": "ML Benchmark (Random Forest)",
    "logistic": "Logistic Regression",
    "naive_bayes": "Gaussian Naïve Bayes",
}
EVALUATION_NAMES = {**MODEL_NAMES, "majority": "Always Slight"}
ANN = {
    "baseline": {"widths": [96, 48], "dropouts": [0.15, 0.15], "activation": "ReLU"},
    "tuned": {"widths": [160, 96, 48], "dropouts": [0.25, 0.20, 0.15], "activation": "GELU"},
}


def make_ann(model, input_size, classes):
    config = ANN[model]
    layers = []
    for width, dropout in zip(config["widths"], config["dropouts"]):
        layers.extend([nn.Linear(input_size, width), nn.BatchNorm1d(width),
                       getattr(nn, config["activation"])(), nn.Dropout(dropout)])
        input_size = width
    layers.append(nn.Linear(input_size, classes))
    return nn.Sequential(*layers)

