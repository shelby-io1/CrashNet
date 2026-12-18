"""Load RTA-trained ANN artifacts and run local severity inference."""
from __future__ import annotations
import argparse, json, logging, time
from pathlib import Path
import numpy as np
import torch

from src.models import MODEL_NAMES, make_model

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


class _BasePredictor:
    def __init__(self, directory=ARTIFACTS):
        self.directory = Path(directory)
        self.schema = read_json(self.directory / "feature_schema.json")
        self.dataset = read_json(self.directory / "dataset.json")
        self.metrics = read_json(self.directory / "metrics.json")
        prep = read_json(self.directory / "preprocessor.json")
        self.vocabs = prep["vocabularies"]
        self.fields = {f["name"]: f for f in self.schema["features"]}
        self.field_list = self.schema["features"]
        self.classes = [c["label"] for c in self.schema["classes"]]
        self.codes = [c["code"] for c in self.schema["classes"]]
        names = {**MODEL_NAMES}
        self.model_names = {name: label for name, label in names.items()
                            if name in self.metrics.get("models", {}) and name != "majority"
                            and (self.directory / f"{name}.pt").exists()}
        # Keep non-model references in training artifacts out of app metrics/API.
        self.metrics["models"] = {
            name: self.metrics["models"][name] for name in self.model_names
        }
        self.models = {}
        self.model_numeric_dim = {}
        for name in self.model_names:
            sd = torch.load(self.directory / f"{name}.pt", map_location="cpu", weights_only=True)
            state = sd["state_dict"]
            # infer numeric dim from checkpoint
            numeric_dim = sd.get("numeric_dim")
            if numeric_dim is None:
                if "numeric_proj.0.weight" in state:
                    numeric_dim = int(state["numeric_proj.0.weight"].shape[1])
                elif "time_token.weight" in state:
                    numeric_dim = int(state["time_token.weight"].shape[1])
                else:
                    numeric_dim = 5
            # special-case legacy ft_transformer width mismatch
            model = None
            if name == 'ft_transformer' and any('transformer.layers.0.linear1.weight' in k for k in state):
                ff = int(state['transformer.layers.0.linear1.weight'].shape[0])
                from src.models import RtaNetwork, MODEL_CONFIG
                cfg = MODEL_CONFIG.get('ft_transformer', {}).copy(); cfg['ff']=ff
                oldcfg = MODEL_CONFIG.get('ft_transformer')
                MODEL_CONFIG['ft_transformer']=cfg
                model = RtaNetwork(name, sd['vocab_sizes'], len(self.codes), numeric_dim=numeric_dim)
                MODEL_CONFIG['ft_transformer']=oldcfg
            if model is None:
                model = make_model(name, sd["vocab_sizes"], len(self.codes), numeric_dim=numeric_dim)
            remapped = {}
            for k,v in state.items():
                nk = k
                if name == 'ft_transformer' and nk.startswith('network.'):
                    nk = 'out.' + nk[len('network.'):]
                elif name == 'tabnet' and nk.startswith('classifier.'):
                    nk = 'out.' + nk[len('classifier.'):]
                elif name == 'cnn1d' and nk.startswith('cnn.'):
                    nk = 'net.' + nk[len('cnn.'):]
                elif nk.startswith('network.'):
                    nk = 'net.' + nk[len('network.'):]
                remapped[nk] = v
            missing, unexpected = model.load_state_dict(remapped, strict=False)
            if missing:
                logger.debug('Missing keys loading %s: %s', name, missing)
            self.models[name] = model.eval()
            self.model_numeric_dim[name] = numeric_dim
        self.defaults = {name: f.get("default") for name, f in self.fields.items()}
        self.presets = self._build_presets()
        self.reference = dict(self.defaults)

    def _build_presets(self):
        presets = [{"name": "Typical RTA profile", "values": dict(self.defaults)}]
        def variant(label, field, value):
            vals = dict(self.defaults)
            if field in self.fields:
                options = {o["value"] for o in self.fields[field].get("options", [])}
                if value in options: vals[field] = value
            return {"name": label, "values": vals}
        presets.append(variant("Wet night (higher risk)", "Light_conditions", "Darkness - no lighting"))
        presets.append(variant("Rainy conditions", "Weather_conditions", "Raining"))
        presets.append(variant("Clear daytime", "Weather_conditions", "Normal"))
        # adjust clear daytime
        presets[-1]["values"]["Light_conditions"] = next((o["value"] for o in self.fields.get("Light_conditions",{}).get("options",[]) if "Daylight" in o["value"]), presets[-1]["values"].get("Light_conditions"))
        return presets[:4]

    def _normalize(self, values):
        out = {}
        for name, field in self.fields.items():
            raw = values.get(name, self.defaults.get(name))
            if raw is None: raw = self.defaults.get(name)
            if field.get("kind") == "time":
                s = str(raw).strip()
                try:
                    h, m = map(int, s.split(":"))
                    if not (0 <= h < 24 and 0 <= m < 60): raise ValueError
                    s = f"{h:02d}:{m:02d}"
                except Exception:
                    s = str(self.defaults.get(name, "12:00"))
                out[name] = s
            else:
                s = str(raw).strip()
                options = [o["value"] for o in field.get("options", [])]
                if s in options:
                    out[name] = s
                else:
                    lower = {o.lower(): o for o in options}
                    out[name] = lower.get(s.lower(), self.defaults.get(name, options[0] if options else s))
        return out

    def _encode(self, values, numeric_dim=5):
        cat = np.array([[self.vocabs.get(name, {}).get(str(values.get(name)), 0) for name in self.fields]], dtype=np.int64)
        t = str(values.get("Time", "12:00"))
        try:
            h, m = map(int, t.split(":")); minutes = h*60+m
        except Exception:
            minutes = 720
        angle = minutes * 2 * np.pi / 1440
        day = str(values.get("Day_of_week", "")).lower()
        weekend = 1.0 if day in ["saturday","sunday"] else 0.0
        hour = minutes/60.0
        night = 1.0 if (hour >= 18 or hour <= 5) else 0.0
        rush = 1.0 if ((7 <= hour <= 9) or (16 <= hour <= 19)) else 0.0
        if numeric_dim == 2:
            num = np.array([[np.sin(angle), np.cos(angle)]], dtype=np.float32)
        else:
            num = np.array([[np.sin(angle), np.cos(angle), weekend, night, rush]], dtype=np.float32)
        return torch.from_numpy(cat), torch.from_numpy(num)

    def _probs(self, model, values, numeric_dim=5):
        cat, num = self._encode(values, numeric_dim=numeric_dim)
        with torch.inference_mode():
            return model(cat, num).softmax(1).numpy()[0]

    def _risk_drivers(self, model, values, top_k=5):
        base = self._probs(model, values, numeric_dim=getattr(self,'_current_numeric_dim',5))
        base_risk = float(base[0] + base[1]) if len(base) > 2 else float(1 - base[-1])
        drivers = []
        for name, field in self.fields.items():
            ref_val = self.reference.get(name, self.defaults.get(name))
            if str(values.get(name)) == str(ref_val): continue
            alt = dict(values); alt[name] = ref_val
            p = self._probs(model, alt, numeric_dim=getattr(self,'_current_numeric_dim',5))
            alt_risk = float(p[0] + p[1]) if len(p) > 2 else float(1 - p[-1])
            delta = base_risk - alt_risk
            if abs(delta) < 1e-6: continue
            drivers.append({"feature": field.get("label", name), "value": str(values.get(name)), "reference": str(ref_val), "score_delta": float(delta)})
        drivers.sort(key=lambda d: abs(d["score_delta"]), reverse=True)
        return drivers[:top_k]


class Predictor(_BasePredictor):
    """Web-app predictor."""

    def predict(self, values, model_id):
        if model_id != "all" and model_id not in self.models:
            model_id = "proposed" if "proposed" in self.models else (next(iter(self.models.keys()), None))
            if model_id is None:
                raise ValueError("No trained models are available. Run training first.")
        values = self._normalize(values)
        names = list(self.models) if model_id == "all" else [model_id]
        predictions = []
        for name in names:
            model = self.models[name]
            self._current_numeric_dim = self.model_numeric_dim.get(name, 5)
            t0 = time.perf_counter()
            scores = self._probs(model, values, numeric_dim=self._current_numeric_dim)
            latency_ms = (time.perf_counter() - t0) * 1000
            idx = int(scores.argmax())
            predictions.append({
                "model": name,
                "model_name": self.model_names.get(name, name),
                "severity": self.classes[idx],
                "confidence": float(scores[idx]),
                "probabilities": {label: float(score) for label, score in zip(self.classes, scores)},
                "drivers": self._risk_drivers(model, values),
                "latency_ms": float(latency_ms),
            })
        return {"predictions": predictions, "scenario": [{"label": self.fields[n]["label"], "value": values[n]} for n in self.fields]}


class ModelPredictor(_BasePredictor):
    """Lab 4 decoupled inference interface."""
    def __init__(self, artifacts_dir: Path = ARTIFACTS, model_id: str = "proposed"):
        super().__init__(artifacts_dir)
        if model_id in self.models:
            self.active_model_id = model_id
        elif "proposed" in self.models:
            self.active_model_id = "proposed"
        else:
            self.active_model_id = next(iter(self.models.keys()))

    def predict(self, raw_input: dict) -> dict:
        values = self._normalize(raw_input)
        model = self.models[self.active_model_id]
        self._current_numeric_dim = self.model_numeric_dim.get(self.active_model_id, 5)
        t0 = time.perf_counter()
        probs = self._probs(model, values, numeric_dim=self._current_numeric_dim)
        latency_ms = (time.perf_counter() - t0) * 1000
        idx = int(probs.argmax())
        return {
            "prediction": self.classes[idx],
            "confidence": float(probs[idx]),
            "probabilities": {c: float(p) for c, p in zip(self.classes, probs)},
            "latency_ms": float(latency_ms),
            "explanation": {"method": "local reference perturbation (Serious+Fatal probability delta)", "top_drivers": self._risk_drivers(model, values)},
            "model": self.active_model_id,
        }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='proposed')
    ap.add_argument('--sample', default='{}', help='JSON object of feature values')
    ap.add_argument('--artifacts', default=str(ARTIFACTS))
    args = ap.parse_args()
    predictor = ModelPredictor(Path(args.artifacts), model_id=args.model)
    sample = json.loads(args.sample)
    if not sample:
        sample = predictor.defaults
    print(json.dumps(predictor.predict(sample), indent=2))

if __name__ == '__main__':
    main()
