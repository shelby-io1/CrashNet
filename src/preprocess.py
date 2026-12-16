"""Prepare the RTA accident-severity table without outcome leakage."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"
SEED = 42
CLASSES = {0: "Fatal injury", 1: "Serious Injury", 2: "Slight Injury"}
FEATURES = {
    "Time": ("Time of day", "Time & date"),
    "Day_of_week": ("Day of week", "Time & date"),
    "Age_band_of_driver": ("Driver age band", "Driver"),
    "Sex_of_driver": ("Driver sex", "Driver"),
    "Educational_level": ("Driver education", "Driver"),
    "Vehicle_driver_relation": ("Driver relationship to vehicle", "Driver"),
    "Driving_experience": ("Driving experience", "Driver"),
    "Type_of_vehicle": ("Vehicle type", "Vehicle"),
    "Owner_of_vehicle": ("Vehicle owner", "Vehicle"),
    "Service_year_of_vehicle": ("Vehicle service years", "Vehicle"),
    "Defect_of_vehicle": ("Vehicle defect", "Vehicle"),
    "Area_accident_occured": ("Area type", "Road & Environment"),
    "Lanes_or_Medians": ("Lanes or median", "Road & Environment"),
    "Road_allignment": ("Road alignment", "Road & Environment"),
    "Types_of_Junction": ("Junction type", "Road & Environment"),
    "Road_surface_type": ("Road surface type", "Road & Environment"),
    "Road_surface_conditions": ("Road surface condition", "Road & Environment"),
    "Light_conditions": ("Lighting", "Road & Environment"),
    "Weather_conditions": ("Weather", "Road & Environment"),
    "Vehicle_movement": ("Vehicle movement", "Vehicle"),
}
TARGET = "Accident_severity"
TARGET_MAP = {"fatal injury": 0, "serious injury": 1, "slight injury": 2}
EXCLUDED = ["Casualty_severity", "Number_of_casualties", "Casualty_class",
            "Sex_of_casualty", "Age_band_of_casualty", "Work_of_casuality",
            "Fitness_of_casuality", "Pedestrian_movement", "Type_of_collision",
            "Cause_of_accident", "Number_of_vehicles_involved"]


def write_json(path, data):
    with path.open("w", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)


def prepare(data_dir=ROOT):
    path = next((p for p in (data_dir / "RTA Dataset.csv", data_dir / "data" / "RTA Dataset.csv")
                 if p.is_file()), None)
    if path is None:
        raise FileNotFoundError(f"RTA Dataset.csv was not found in {data_dir} or its data folder")
    frame = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    missing_fields = [name for name in (TARGET, *FEATURES) if name not in frame]
    if missing_fields:
        raise ValueError(f"RTA dataset is missing required columns: {', '.join(missing_fields)}")
    raw_target = frame[TARGET].str.strip().str.lower()
    y = raw_target.map(TARGET_MAP)
    valid = y.notna()
    frame, y = frame.loc[valid].copy(), y.loc[valid].astype(int).to_numpy()
    X = frame[list(FEATURES)].copy()
    for name in X:
        X[name] = X[name].astype(str).str.strip().replace("", "Unknown")
    X["Time"] = X["Time"].str.slice(0, 5)
    train, remainder, y_train, y_remainder = train_test_split(
        X, y, test_size=.30, stratify=y, random_state=SEED)
    val, test, y_val, y_test = train_test_split(
        remainder, y_remainder, test_size=.50, stratify=y_remainder, random_state=SEED)
    vocabs, schema_fields = {}, []
    for name, (label, group) in FEATURES.items():
        values = sorted(train[name].unique().tolist())
        vocabs[name] = {value: index + 1 for index, value in enumerate(values)}
        field = {"name": name, "label": label, "group": group, "kind": "select",
                 "default": train[name].mode().iloc[0],
                 "options": [{"value": value, "label": value} for value in values]}
        if name == "Time":
            field = {"name": name, "label": label, "group": group, "kind": "time",
                     "default": train[name].mode().iloc[0]}
        schema_fields.append(field)
    groups = list(dict.fromkeys(group for _, group in FEATURES.values()))
    schema = {"features": schema_fields, "groups": groups,
              "classes": [{"code": code, "label": label} for code, label in CLASSES.items()]}
    def encode(part):
        categorical = np.column_stack([
            part[name].map(vocabs[name]).fillna(0).to_numpy(dtype=np.int64)
            for name in FEATURES
        ])
        time_values = pd.to_datetime(part["Time"], format="%H:%M", errors="coerce")
        minutes = (time_values.dt.hour * 60 + time_values.dt.minute).fillna(720).to_numpy()
        angle = minutes * 2 * np.pi / 1440
        cyclical = np.column_stack((np.sin(angle), np.cos(angle))).astype(np.float32)
        return categorical, cyclical
    matrices = [encode(part) for part in (train, val, test)]
    counts = {label: int((y == code).sum()) for code, label in CLASSES.items()}
    dataset = {
        "file": path.name, "target": TARGET, "source_rows": len(frame),
        "modeled_rows": len(X), "class_distribution": counts,
        "excluded_outcome_features": [name for name in EXCLUDED if name in frame.columns],
        "other_excluded_columns": [name for name in frame.columns
                                   if name not in FEATURES and name != TARGET and name not in EXCLUDED],
        "seed": SEED,
        "splits": {name: {"rows": len(target), "class_distribution": {
            label: int((target == code).sum()) for code, label in CLASSES.items()}}
            for name, target in zip(("train", "validation", "test"),
                                    (y_train, y_val, y_test))},
    }
    return schema, dataset, vocabs, matrices, (y_train, y_val, y_test)


if __name__ == "__main__":
    _, metadata, _, _, _ = prepare()
    print(json.dumps(metadata, indent=2))
