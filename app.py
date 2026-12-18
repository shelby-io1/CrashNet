"""Start CrashNet with uvicorn app:app --host 127.0.0.1 --port 8000."""
import logging
from contextlib import asynccontextmanager
import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from jinja2 import Undefined
from pydantic import BaseModel

from src.inference import Predictor
from src.models import EVALUATION_NAMES, MODEL_DESCRIPTIONS, MODEL_NAMES
from src.preprocess import ARTIFACTS, ROOT

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app):
    torch.set_num_threads(1)
    app.state.predictor = None
    app.state.training_message = "Run python -m src.train, then restart the server."
    try:
        app.state.predictor = Predictor()
    except FileNotFoundError:
        logger.info("Training artifacts are missing. %s", app.state.training_message)
    except Exception:
        logger.exception("Training artifacts could not be loaded.")
        app.state.training_message = "Artifacts could not be loaded. See the server log, retrain, and restart."
    yield


app = FastAPI(title="CrashNet", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")
templates = Jinja2Templates(directory=ROOT / "templates")


def format_count(value):
    if value is None or isinstance(value, Undefined):
        return "-"
    try:
        return f"{int(value):,}"
    except (TypeError, ValueError):
        return "-"


def format_percent(value):
    if value is None or isinstance(value, Undefined):
        return "-"
    try:
        return f"{float(value):.1%}"
    except (TypeError, ValueError):
        return "-"


templates.env.filters["count"] = format_count
templates.env.filters["percent"] = format_percent


class Scenario(BaseModel):
    model: str = "mlp"
    values: dict[str, object]


@app.get("/")
def index(request: Request):
    engine = app.state.predictor
    data = {"engine": engine, "evaluation_names": EVALUATION_NAMES, "architectures": MODEL_NAMES,
            "model_descriptions": MODEL_DESCRIPTIONS,
            "training_message": app.state.training_message}
    return templates.TemplateResponse(request=request, name="index.html", context=data)


@app.get("/api/health")
@app.get("/health")
def health():
    engine = app.state.predictor
    return {"status": "ready" if engine else "training_required",
            "model_count": len(engine.models) if engine else 0}


@app.get("/api/schema")
def schema():
    engine = app.state.predictor
    if not engine:
        raise HTTPException(503, app.state.training_message)
    return {**engine.schema, "presets": engine.presets, "models": engine.model_names}


@app.get("/api/metrics")
def metrics():
    engine = app.state.predictor
    if not engine:
        raise HTTPException(503, app.state.training_message)
    return engine.metrics


@app.get("/plots/{filename}")
def plot(filename: str):
    allowed = {f"{name}_confusion.png" for name in EVALUATION_NAMES} | {
        f"{name}_history.png" for name in MODEL_NAMES
    } | {"model_comparison.png", "feature_importance.png", "ablation_comparison.png"}
    path = ARTIFACTS / "plots" / filename
    if filename not in allowed or not path.is_file():
        raise HTTPException(404, "Plot unavailable.")
    return FileResponse(path, media_type="image/png", headers={"Cache-Control": "no-store"})


@app.post("/api/predict")
def predict(scenario: Scenario):
    engine = app.state.predictor
    if not engine:
        raise HTTPException(503, app.state.training_message)
    try:
        values = {str(k): (v if isinstance(v, str) else str(v)) for k, v in scenario.values.items()}
        return engine.predict(values, scenario.model)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except Exception as exc:
        logger.exception("Prediction failed")
        raise HTTPException(500, f"Prediction failed: {exc}") from exc


