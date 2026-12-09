"""Load local training artifacts and run scenario inference."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from src.models import ANN, MODEL_NAMES, make_ann
from src.preprocess import ARTIFACTS

PRESETS = [
    {"name": "Urban Daylight Minor", "values": {"speed_limit": 30, "road_type": 6,
        "first_road_class": 6, "weather_conditions": 1, "light_conditions": 1,
        "road_surface_conditions": 1, "time": 840, "day_of_week": 4, "junction_detail": 3,
        "junction_control": 2, "urban_or_rural_area": 1}},
    {"name": "Wet Night High-Speed", "values": {"speed_limit": 70, "road_type": 3,
        "first_road_class": 1, "weather_conditions": 2, "light_conditions": 6,
        "road_surface_conditions": 2, "time": 1380, "day_of_week": 6, "junction_detail": 0,
        "junction_control": 0, "urban_or_rural_area": 2}},
    {"name": "Rural Unlit Junction", "values": {"speed_limit": 60, "road_type": 6,
        "first_road_class": 3, "weather_conditions": 1, "light_conditions": 6,
        "road_surface_conditions": 1, "time": 1260, "day_of_week": 7, "junction_detail": 6,
        "junction_control": 4, "urban_or_rural_area": 2}},
]


def read_json(path):
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def permits(field, value):
    if type(value) not in (float, int):
        return False
    if "options" in field:
        return value in {option["value"] for option in field["options"]}
    if "allowed_values" in field:
        return value in field["allowed_values"]
    if not field["min"] <= value <= field["max"]:
        return False
    steps = (value - field["min"]) / field["step"]
    return bool(np.isclose(steps, round(steps), rtol=0, atol=1e-8))


def format_value(field, value):
    if field["kind"] == "time":
        hours, minutes = divmod(int(value), 60)
        return f"{hours:02d}:{minutes:02d}"
    if field["kind"] == "select":
        return next(option["label"] for option in field["options"] if option["value"] == value)
    return f"{value:g} {field['unit']}"


class Predictor:
    def __init__(self, directory: Path = ARTIFACTS):
        self.schema = read_json(directory / "feature_schema.json")
        self.dataset = read_json(directory / "dataset.json")
        self.metrics = read_json(directory / "metrics.json")
        self.pipeline = joblib.load(directory / "preprocessor.joblib")
        self.fields = {item["name"]: item for item in self.schema["features"]}
        self.classes = [item["label"] for item in self.schema["classes"]]
        self.codes = [item["code"] for item in self.schema["classes"]]
        self.presets = [
            {"name": preset["name"], "values": {
                name: preset["values"][name]
                if name in preset["values"] and permits(field, preset["values"][name])
                else field["default"]
                for name, field in self.fields.items()
            }} for preset in PRESETS
        ]
        self.models = {}
        self.model_names = {name: label for name, label in MODEL_NAMES.items()
                            if name in self.metrics["models"]}
        for name in self.model_names:
            if name in ANN:
                saved = torch.load(directory / f"{name}.pt", map_location="cpu", weights_only=True)
                model = make_ann(name, saved["input_size"], len(self.codes))
                model.load_state_dict(saved["state_dict"])
                self.models[name] = model.eval()
            else:
                self.models[name] = joblib.load(directory / f"{name}.joblib")
        defaults = {name: field["default"] for name, field in self.fields.items()}
        self.predict(defaults, "all")

    def _probs(self, model_id, matrix):
        model = self.models[model_id]
        if model_id not in ANN:
            return model.predict_proba(matrix)[:, [list(model.classes_).index(code) for code in self.codes]]
        with torch.inference_mode():
            return model(torch.from_numpy(matrix)).softmax(dim=1).numpy()

    def predict(self, values, model_id):
        if model_id != "all" and model_id not in self.models:
            raise ValueError("Choose a listed prediction model.")
        if values.keys() != self.fields.keys():
            raise ValueError("Send exactly the fields listed in the active feature schema.")
        for name, value in values.items():
            if not permits(self.fields[name], value):
                raise ValueError(f"Invalid value for {self.fields[name]['label']}.")
        # One-field sensitivity against the urban daylight preset. Each change uses
        # the same scenario as its starting point so the deltas are local.
        reference = self.presets[0]["values"]
        changed = [name for name in self.fields if reference[name] != values[name]]
        rows = [values] + [{**values, name: reference[name]} for name in changed]
        matrix = np.ascontiguousarray(self.pipeline.transform(pd.DataFrame(rows)), dtype=np.float32)
        model_ids = list(self.models) if model_id == "all" else [model_id]
        serious_or_fatal = [self.classes.index(label) for label in ("Serious", "Fatal")]
        predictions = []
        for name in model_ids:
            probabilities = self._probs(name, matrix)
            candidate = int(probabilities[0].argmax())
            totals = probabilities[:, serious_or_fatal].sum(axis=1)
            drivers = sorted(zip(changed, totals[0] - totals[1:]),
                             key=lambda item: item[1], reverse=True)
            predictions.append({
                "model": name, "model_name": MODEL_NAMES[name], "severity": self.classes[candidate],
                "confidence": float(probabilities[0, candidate]),
                "probabilities": {label: float(score) for label, score in
                                  zip(self.classes, probabilities[0])},
                "drivers": [
                    {"feature": self.fields[field]["label"],
                     "value": format_value(self.fields[field], values[field]),
                     "reference": format_value(self.fields[field], reference[field]),
                     "score_delta": float(delta)}
                    for field, delta in drivers if delta >= 0.005
                ][:4],
            })
        return {"predictions": predictions, "scenario": [
            {"label": field["label"], "value": format_value(field, values[name])}
            for name, field in self.fields.items()
        ]}

