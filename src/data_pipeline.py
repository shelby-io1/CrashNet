"""Modular, leakage-free data pipeline for RTA severity prediction (Lab 3)."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.preprocess import ROOT, ARTIFACTS, FEATURES, TARGET, TARGET_MAP, CLASSES, EXCLUDED, write_json

SEED = 42


def save_split_indices(indices, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, {k: [int(i) for i in v] for k, v in indices.items()})


def run(data_dir: Path = ROOT, artifacts: Path = ARTIFACTS, saved_preprocessors: Path = ROOT / "saved_models" / "preprocessors", seed: int = SEED):
    path = next((p for p in (data_dir / "RTA Dataset.csv", data_dir / "data" / "RTA Dataset.csv") if p.is_file()), None)
    if path is None:
        raise FileNotFoundError(f"RTA Dataset.csv was not found in {data_dir}")
    frame = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    missing = [n for n in (TARGET, *FEATURES) if n not in frame]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    raw_target = frame[TARGET].str.strip().str.lower()
    y = raw_target.map(TARGET_MAP)
    valid = y.notna()
    frame = frame.loc[valid].copy().reset_index(drop=True)
    y = y.loc[valid].astype(int).to_numpy()

    X = frame[list(FEATURES)].copy()
    for name in X:
        X[name] = X[name].astype(str).str.strip().replace("", "Unknown")
        # rare-category grouping (fit later on train only; mark here)
        X[name] = X[name].replace({"na": "Unknown", "NA": "Unknown", "N/A": "Unknown"})
    X["Time"] = X["Time"].str.slice(0, 5)

    idx = np.arange(len(X))
    train_idx, rem_idx, y_train, y_rem = train_test_split(idx, y, test_size=0.30, stratify=y, random_state=seed)
    val_idx, test_idx, y_val, y_test = train_test_split(rem_idx, y_rem, test_size=0.50, stratify=y_rem, random_state=seed)

    train = X.iloc[train_idx].copy()
    val = X.iloc[val_idx].copy()
    test = X.iloc[test_idx].copy()

    # Fit vocabularies on TRAIN only; group rare categories.
    vocabs = {}
    schema_fields = []
    for name, (label, group) in FEATURES.items():
        counts = train[name].value_counts()
        rare = set(counts[counts < 10].index.tolist())  # group rare categories
        def map_cat(series):
            s = series.astype(str)
            return s.where(~s.isin(rare), "Other")
        train[name] = map_cat(train[name])
        val[name] = map_cat(val[name])
        test[name] = map_cat(test[name])
        values = sorted(train[name].unique().tolist())
        if "Unknown" not in values:
            values = ["Unknown"] + values
        vocabs[name] = {value: i + 1 for i, value in enumerate(values)}  # 0 reserved for unseen
        field = {"name": name, "label": label, "group": group, "kind": "select",
                 "default": train[name].mode().iloc[0],
                 "options": [{"value": v, "label": v} for v in values]}
        if name == "Time":
            field = {"name": name, "label": label, "group": group, "kind": "time",
                     "default": train[name].mode().iloc[0]}
        schema_fields.append(field)

    groups = list(dict.fromkeys(group for _, group in FEATURES.values()))
    schema = {"features": schema_fields, "groups": groups,
              "classes": [{"code": code, "label": label} for code, label in CLASSES.items()]}

    def encode(part):
        categorical = np.column_stack([
            part[name].map(vocabs[name]).fillna(0).to_numpy(dtype=np.int64) for name in FEATURES
        ])
        time_values = pd.to_datetime(part["Time"], format="%H:%M", errors="coerce")
        minutes = (time_values.dt.hour * 60 + time_values.dt.minute).fillna(720).to_numpy()
        angle = minutes * 2 * np.pi / 1440
        cyclical = np.column_stack((np.sin(angle), np.cos(angle))).astype(np.float32)
        # extra engineered numeric feature: weekend flag + night flag encoded as cyclical-like? keep simple: add 2 flags
        day = part["Day_of_week"].astype(str).str.lower()
        weekend = day.isin(["saturday", "sunday"]).astype(np.float32).to_numpy()[:, None]
        hour = (minutes / 60.0).astype(np.float32)
        night = ((hour >= 18) | (hour <= 5)).astype(np.float32)[:, None]
        rush = (((hour >= 7) & (hour <= 9)) | ((hour >= 16) & (hour <= 19))).astype(np.float32)[:, None]
        extra = np.concatenate([cyclical, weekend, night, rush], axis=1).astype(np.float32)
        return categorical, extra

    train_m, val_m, test_m = encode(train), encode(val), encode(test)
    dataset = {
        "file": path.name, "target": TARGET, "source_rows": int(len(frame)),
        "modeled_rows": int(len(X)), "seed": seed,
        "class_distribution": {label: int((y == code).sum()) for code, label in CLASSES.items()},
        "excluded_outcome_features": [n for n in EXCLUDED if n in frame.columns],
        "other_excluded_columns": [n for n in frame.columns if n not in FEATURES and n != TARGET and n not in EXCLUDED],
        "splits": {
            name: {"rows": int(len(arr)), "class_distribution": {label: int((arr == code).sum()) for code, label in CLASSES.items()}}
            for name, arr in [("train", y_train), ("validation", y_val), ("test", y_test)]
        },
        "feature_count": len(FEATURES),
        "engineered_features": ["time_sin", "time_cos", "is_weekend", "is_night", "is_rush_hour"],
    }

    artifacts.mkdir(parents=True, exist_ok=True)
    saved_preprocessors.mkdir(parents=True, exist_ok=True)
    write_json(artifacts / "feature_schema.json", schema)
    write_json(artifacts / "dataset.json", dataset)
    write_json(artifacts / "preprocessor.json", {"vocabularies": vocabs, "rare_grouped": True, "seed": seed})
    # also save under required location
    write_json(saved_preprocessors / "preprocessor.json", {"vocabularies": vocabs, "rare_grouped": True, "seed": seed})
    write_json(saved_preprocessors / "schema.json", schema)
    save_split_indices({"train": train_idx, "validation": val_idx, "test": test_idx}, saved_preprocessors / "split_indices.json")
    # save class map
    write_json(saved_preprocessors / "class_map.json", {str(k): v for k, v in CLASSES.items()})

    return schema, dataset, vocabs, (train_m, val_m, test_m), (y_train, y_val, y_test)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=ROOT)
    parser.add_argument("--artifacts", type=Path, default=ARTIFACTS)
    args = parser.parse_args()
    _, dataset, _, _, _ = run(args.data_dir, args.artifacts)
    print(json.dumps(dataset["splits"], indent=2))
