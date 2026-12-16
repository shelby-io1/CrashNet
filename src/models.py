"""Distinct neural-network architectures for the RTA tabular dataset."""
import torch
from torch import nn

MODEL_NAMES = {
    "mlp": "ANN Baseline (MLP)",
    "tabnet": "TabNet",
    "ft_transformer": "FT-Transformer",
    "cnn": "1D CNN",
    "improved": "Improved MLP",
}
MODEL_DESCRIPTIONS = {
    "mlp": "Feed-forward dense layers over learned categorical embeddings and cyclic time features.",
    "tabnet": "Sequential feature attention selects and combines tabular columns at each decision step.",
    "ft_transformer": "Self-attention learns interactions between one token per input field.",
    "cnn": "One-dimensional convolutions learn neighboring patterns across embedded feature tokens.",
    "improved": "A wider regularized MLP variant tuned against validation Macro F1.",
}
EVALUATION_NAMES = {**MODEL_NAMES, "majority": "Majority-class reference"}
MODEL_CONFIG = {
    "mlp": {"kind": "mlp", "width": 128, "dropout": .25},
    "tabnet": {"kind": "tabnet", "width": 64, "steps": 3, "dropout": .15},
    "ft_transformer": {"kind": "transformer", "width": 32, "layers": 2, "dropout": .15},
    "cnn": {"kind": "cnn", "width": 64, "dropout": .2},
    "improved": {"kind": "mlp", "width": 128, "dropout": .15},
}


class RtaNetwork(nn.Module):
    def __init__(self, model_id, vocab_sizes, classes):
        super().__init__()
        self.config = MODEL_CONFIG[model_id]
        self.embedding_dim = 16
        self.embeddings = nn.ModuleList(
            nn.Embedding(size + 1, self.embedding_dim, padding_idx=0)
            for size in vocab_sizes
        )
        self.time_token = nn.Linear(2, self.embedding_dim)
        self.token_count = len(vocab_sizes) + 1
        kind, width = self.config["kind"], self.config["width"]
        dropout = self.config["dropout"]
        if kind == "mlp":
            self.network = nn.Sequential(
                nn.Flatten(), nn.Linear(self.token_count * self.embedding_dim, width),
                nn.BatchNorm1d(width), nn.GELU(), nn.Dropout(dropout),
                nn.Linear(width, width // 2), nn.GELU(), nn.Dropout(dropout),
                nn.Linear(width // 2, classes))
        elif kind == "tabnet":
            self.attention = nn.ModuleList(nn.Linear(self.embedding_dim, self.token_count)
                                           for _ in range(self.config["steps"]))
            self.steps = nn.ModuleList(nn.Sequential(
                nn.Linear(self.embedding_dim, width), nn.GELU(), nn.Dropout(dropout),
                nn.Linear(width, self.embedding_dim), nn.GELU())
                for _ in range(self.config["steps"]))
            self.classifier = nn.Linear(self.embedding_dim, classes)
        elif kind == "transformer":
            self.cls_token = nn.Parameter(torch.zeros(1, 1, self.embedding_dim))
            layer = nn.TransformerEncoderLayer(
                d_model=self.embedding_dim, nhead=4, dim_feedforward=width,
                dropout=dropout, batch_first=True, norm_first=True, activation="gelu")
            self.transformer = nn.TransformerEncoder(layer, self.config["layers"])
            self.network = nn.Linear(self.embedding_dim, classes)
        else:
            self.cnn = nn.Sequential(
                nn.Conv1d(self.embedding_dim, width, kernel_size=3, padding=1),
                nn.BatchNorm1d(width), nn.GELU(), nn.Dropout(dropout),
                nn.Conv1d(width, width, kernel_size=3, padding=1), nn.GELU(),
                nn.AdaptiveMaxPool1d(1), nn.Flatten(), nn.Linear(width, classes))
        self.kind = kind

    def forward(self, categorical, cyclical):
        tokens = [embedding(categorical[:, index])
                  for index, embedding in enumerate(self.embeddings)]
        tokens.append(self.time_token(cyclical))
        tokens = torch.stack(tokens, dim=1)
        if self.kind in ("mlp", "cnn"):
            return self.network(tokens) if self.kind == "mlp" else self.cnn(tokens.transpose(1, 2))
        if self.kind == "transformer":
            cls = self.cls_token.expand(tokens.size(0), -1, -1)
            return self.network(self.transformer(torch.cat((cls, tokens), dim=1))[:, 0])
        context = tokens.mean(dim=1)
        output = torch.zeros_like(context)
        for attention, step in zip(self.attention, self.steps):
            mask = attention(context).softmax(dim=1)
            selected = (tokens * mask.unsqueeze(-1)).sum(dim=1)
            context = step(selected)
            output = output + context
        return self.classifier(output)


def make_model(model_id, vocab_sizes, classes):
    return RtaNetwork(model_id, vocab_sizes, classes)
