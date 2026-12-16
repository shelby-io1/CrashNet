"""Neural architectures for CrashNet (baselines + proposed)."""
from __future__ import annotations
import math
import torch
from torch import nn

MODEL_NAMES = {
    "mlp": "MLP Baseline",
    "tabnet": "TabNet",
    "ft_transformer": "FT-Transformer",
    "cnn1d": "1D CNN",
    "proposed": "Proposed Attentive Residual MLP",
}
MODEL_DESCRIPTIONS = {
    "mlp": "Feed-forward dense baseline over learned embeddings and engineered numeric features.",
    "tabnet": "Sequential attentive feature selection for tabular data.",
    "ft_transformer": "Feature-token transformer with self-attention across input fields.",
    "cnn1d": "1D convolution over ordered feature embeddings to capture local interactions.",
    "proposed": "Residual MLP with feature attention/gating and focal-loss training for minority severity classes.",
}
EVALUATION_NAMES = {**MODEL_NAMES, "majority": "Majority-class reference"}

# configs
MODEL_CONFIG = {
    "mlp": {"width": 128, "dropout": 0.25, "depth": 2},
    "tabnet": {"width": 64, "steps": 3, "dropout": 0.15},
    "ft_transformer": {"width": 64, "layers": 2, "dropout": 0.15, "heads": 4},
    "cnn1d": {"width": 64, "dropout": 0.2},
    "proposed": {"width": 192, "dropout": 0.20, "depth": 3, "use_attention": True, "use_residual": True},
    # ablations
    "ablation_no_attention": {"width": 192, "dropout": 0.20, "depth": 3, "use_attention": False, "use_residual": True},
    "ablation_no_residual": {"width": 192, "dropout": 0.20, "depth": 3, "use_attention": True, "use_residual": False},
    "ablation_plain_ce": {"width": 192, "dropout": 0.20, "depth": 3, "use_attention": True, "use_residual": True, "loss": "ce"},
}


class FocalLoss(nn.Module):
    def __init__(self, weight=None, gamma=1.5, label_smoothing=0.0):
        super().__init__()
        self.weight = weight
        self.gamma = gamma
        self.ce = nn.CrossEntropyLoss(weight=weight, reduction="none", label_smoothing=label_smoothing)

    def forward(self, logits, target):
        ce = self.ce(logits, target)
        pt = torch.softmax(logits, dim=1).gather(1, target.unsqueeze(1)).squeeze(1).clamp_min(1e-6)
        loss = ((1 - pt) ** self.gamma) * ce
        return loss.mean()


class FeatureAttention(nn.Module):
    def __init__(self, n_tokens, dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_tokens * dim, n_tokens),
            nn.ReLU(),
            nn.Linear(n_tokens, n_tokens),
            nn.Sigmoid(),
        )

    def forward(self, tokens):
        b, t, d = tokens.shape
        w = self.net(tokens.reshape(b, t * d)).unsqueeze(-1)
        return tokens * (0.5 + w)


class ResidualBlock(nn.Module):
    def __init__(self, width, dropout):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.net = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Dropout(dropout), nn.Linear(width, width))
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return x + self.drop(self.net(self.norm(x)))


class RtaNetwork(nn.Module):
    def __init__(self, model_id, vocab_sizes, classes, numeric_dim=5):
        super().__init__()
        self.model_id = model_id
        cfg = MODEL_CONFIG.get(model_id, MODEL_CONFIG.get("mlp", {})).copy()
        if model_id.startswith("ablation_"):
            cfg = MODEL_CONFIG[model_id]
            family = "proposed"
        # legacy ids not used by this assignment build
        else:
            family = model_id
        self.cfg = cfg
        self.kind = family
        self.emb_dim = 16
        self.embeddings = nn.ModuleList([nn.Embedding(size + 1, self.emb_dim, padding_idx=0) for size in vocab_sizes])
        self.token_count = len(vocab_sizes)
        # Support legacy checkpoints trained with 2-dim time features only
        self.numeric_dim = numeric_dim
        if numeric_dim == 2:
            self.numeric_proj = nn.Linear(2, self.emb_dim)  # legacy name-compatible via time_token alias below
            self.time_token = self.numeric_proj
        else:
            self.numeric_proj = nn.Sequential(nn.Linear(numeric_dim, self.emb_dim), nn.GELU())
        width = cfg.get("width", 128)
        dropout = cfg.get("dropout", 0.2)
        total_tokens = self.token_count + 1

        if family == "mlp":
            in_dim = total_tokens * self.emb_dim
            layers = [nn.Flatten(), nn.Linear(in_dim, width), nn.BatchNorm1d(width), nn.GELU(), nn.Dropout(dropout)]
            layers += [nn.Linear(width, width // 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(width // 2, classes)]
            self.net = nn.Sequential(*layers)
        elif family == "tabnet":
            self.attention = nn.ModuleList([nn.Linear(self.emb_dim, total_tokens) for _ in range(cfg.get("steps", 3))])
            self.steps = nn.ModuleList([nn.Sequential(nn.Linear(self.emb_dim, width), nn.GELU(), nn.Dropout(dropout), nn.Linear(width, self.emb_dim), nn.GELU()) for _ in range(cfg.get("steps", 3))])
            self.out = nn.Linear(self.emb_dim, classes)
        elif family == "ft_transformer":
            # allow legacy checkpoints (width=32) by detecting from cfg; actual load may override
            ff = cfg.get('ff', width)
            self.cls = nn.Parameter(torch.zeros(1, 1, self.emb_dim))
            layer = nn.TransformerEncoderLayer(d_model=self.emb_dim, nhead=cfg.get("heads", 4), dim_feedforward=ff, dropout=dropout, batch_first=True, norm_first=True, activation="gelu")
            self.transformer = nn.TransformerEncoder(layer, num_layers=cfg.get("layers", 2))
            self.out = nn.Linear(self.emb_dim, classes)
        elif family == "cnn1d":
            self.net = nn.Sequential(
                nn.Conv1d(self.emb_dim, width, kernel_size=3, padding=1), nn.BatchNorm1d(width), nn.GELU(), nn.Dropout(dropout),
                nn.Conv1d(width, width, kernel_size=3, padding=1), nn.GELU(),
                nn.AdaptiveMaxPool1d(1), nn.Flatten(), nn.Linear(width, classes)
            )
        elif family == "proposed":
            self.use_attention = cfg.get("use_attention", True)
            self.use_residual = cfg.get("use_residual", True)
            in_dim = total_tokens * self.emb_dim
            self.attn = FeatureAttention(total_tokens, self.emb_dim) if self.use_attention else nn.Identity()
            self.inp = nn.Sequential(nn.Flatten(), nn.Linear(in_dim, width), nn.GELU(), nn.Dropout(dropout))
            if self.use_residual:
                self.blocks = nn.ModuleList([ResidualBlock(width, dropout) for _ in range(cfg.get("depth", 3))])
            else:
                self.blocks = nn.ModuleList([nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Dropout(dropout)) for _ in range(cfg.get("depth", 3))])
            self.out = nn.Sequential(nn.LayerNorm(width), nn.Dropout(dropout), nn.Linear(width, classes))
        else:
            raise ValueError(f"Unknown model_id {model_id}")

    def encode_tokens(self, categorical, numeric):
        tokens = [emb(categorical[:, i]) for i, emb in enumerate(self.embeddings)]
        tokens.append(self.numeric_proj(numeric))
        return torch.stack(tokens, dim=1)

    def forward(self, categorical, numeric):
        tokens = self.encode_tokens(categorical, numeric)
        kind = "proposed" if self.model_id.startswith("ablation_") else self.kind
        if kind == "mlp":
            return self.net(tokens)
        if kind == "tabnet":
            context = tokens.mean(dim=1)
            out = torch.zeros_like(context)
            for attn, step in zip(self.attention, self.steps):
                mask = attn(context).softmax(dim=1)
                selected = (tokens * mask.unsqueeze(-1)).sum(dim=1)
                context = step(selected)
                out = out + context
            return self.out(out)
        if kind == "ft_transformer":
            cls = self.cls.expand(tokens.size(0), -1, -1)
            x = torch.cat([cls, tokens], dim=1)
            x = self.transformer(x)
            return self.out(x[:, 0])
        if kind == "cnn1d":
            return self.net(tokens.transpose(1, 2))
        if kind == "proposed":
            x = self.attn(tokens)
            x = self.inp(x)
            for b in self.blocks: x = b(x)
            return self.out(x)
        raise ValueError(kind)


def make_model(model_id, vocab_sizes, classes, numeric_dim=5):
    return RtaNetwork(model_id, vocab_sizes, classes, numeric_dim=numeric_dim)


def get_loss(model_id, class_weights, gamma=1.5, label_smoothing=0.02):
    cfg = MODEL_CONFIG.get(model_id, {})
    if cfg.get("loss") == "ce":
        return nn.CrossEntropyLoss(weight=class_weights, label_smoothing=label_smoothing)
    if model_id == "proposed" or (model_id.startswith("ablation_") and cfg.get("loss") != "ce"):
        return FocalLoss(weight=class_weights, gamma=gamma, label_smoothing=label_smoothing)
    return nn.CrossEntropyLoss(weight=class_weights, label_smoothing=label_smoothing)
