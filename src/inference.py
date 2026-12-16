"""Load RTA-trained ANN artifacts and run local severity inference."""
import json
from pathlib import Path

import numpy as np
import torch

from src.models import MODEL_NAMES, make_model
from src.preprocess import ARTIFACTS


def read_json(path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


class Predictor:
    def __init__(self, directory=ARTIFACTS):
        self.schema = read_json(directory / "feature_schema.json")
        self.dataset = read_json(directory / "dataset.json")
        self.metrics = read_json(directory / "metrics.json")
        self.vocabs = read_json(directory / "preprocessor.json")["vocabularies"]
        self.fields = {field["name"]: field for field in self.schema["features"]}
        self.classes = [entry["label"] for entry in self.schema["classes"]]
        self.codes = [entry["code"] for entry in self.schema["classes"]]
        self.model_names = {name: label for name, label in MODEL_NAMES.items()
                            if name in self.metrics["models"]}
        self.models = {}
        vocab_sizes = [len(self.vocabs[name]) for name in self.fields]
        for name in self.model_names:
            saved = torch.load(directory / f"{name}.pt", map_location="cpu", weights_only=True)
            model = make_model(name, saved["vocab_sizes"], len(self.codes))
            model.load_state_dict(saved["state_dict"])
            self.models[name] = model.eval()
        self.defaults = {name: field["default"] for name, field in self.fields.items()}
        self.presets = [{"name": "Typical RTA profile", "values": dict(self.defaults)},
                        {"name": "Wet conditions", "values": self._preset_variant("Weather_conditions", "Raining")},
                        {"name": "Night conditions", "values": self._preset_variant("Light_conditions", "Darkness - no lighting")}]

    def _preset_variant(self, field_name, value):
        result = dict(self.defaults)
        if field_name in self.fields and value in {option["value"] for option in self.fields[field_name]["options"]}:
            result[field_name] = value
        return result

    def _encode(self, values):
        categories = np.array([[self.vocabs[name].get(str(values[name]), 0)
                                for name in self.fields]], dtype=np.int64)
        time = str(values.get("Time", "12:00"))
        try:
            hour, minute = map(int, time.split(":"))
            angle = (hour * 60 + minute) * 2 * np.pi / 1440
        except (ValueError, TypeError):
            angle = np.pi
        cyclical = np.array([[np.sin(angle), np.cos(angle)]], dtype=np.float32)
        return torch.from_numpy(categories), torch.from_numpy(cyclical)

    def _probs(self, model_id, values):
        model = self.models[model_id]
        categorical, cyclical = self._encode(values)
        with torch.inference_mode():
            return model(categorical, cyclical).softmax(1).numpy()[0]

    def predict(self, values, model_id):
        if model_id != "all" and model_id not in self.models:
            raise ValueError("Choose one of the listed ANN models.")
        if values.keys() != self.fields.keys():
            raise ValueError("Send exactly the fields listed in the active RTA schema.")
        for name, value in values.items():
            if name == "Time":
                try:
                    hour, minute = map(int, str(value).split(":"))
                    if not (0 <= hour < 24 and 0 <= minute < 60):
                        raise ValueError
                except (ValueError, TypeError) as exc:
                    raise ValueError("Enter a valid time of day.") from exc
                continue
            allowed = {option["value"] for option in self.fields[name]["options"]}
            if value not in allowed:
                raise ValueError(f"Choose a listed value for {self.fields[name]['label']}.")
        names = list(self.models) if model_id == "all" else [model_id]
        predictions = []
        for name in names:
            scores = self._probs(name, values)
            index = int(scores.argmax())
            predictions.append({"model": name, "model_name": MODEL_NAMES[name],
                "severity": self.classes[index], "confidence": float(scores[index]),
                "probabilities": {label: float(score) for label, score in zip(self.classes, scores)},
                "drivers": []})
        return {"predictions": predictions,
                "scenario": [{"label": self.fields[name]["label"], "value": value}
                             for name, value in values.items()]}
