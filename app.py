"""Start CrashNet with uvicorn app:app --host 127.0.0.1 --port 8000."""
import logging
from contextlib import asynccontextmanager
from typing import Literal

import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, StrictFloat, StrictInt

from src.inference import Predictor
from src.models import ANN, EVALUATION_NAMES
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
    except (ValueError, RuntimeError, OSError, KeyError):
        logger.exception("Training artifacts could not be loaded.")
        app.state.training_message = "Artifacts could not be loaded. See the server log, retrain, and restart."
    yield


app = FastAPI(title="CrashNet", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")
templates = Jinja2Templates(directory=ROOT / "templates")
templates.env.filters["count"] = lambda value: f"{value:,}"
templates.env.filters["percent"] = lambda value: "—" if value is None else f"{value:.1%}"


class Scenario(BaseModel):
    model: Literal["all", "tuned", "baseline", "forest", "logistic", "naive_bayes"] = "tuned"
    values: dict[str, StrictFloat | StrictInt]


@app.get("/")
def index(request: Request):
    engine = app.state.predictor
    data = {"engine": engine, "evaluation_names": EVALUATION_NAMES, "architectures": ANN,
            "training_message": app.state.training_message}
    return templates.TemplateResponse(request=request, name="index.html", context=data)


@app.get("/api/health")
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
        f"{name}_history.png" for name in ANN
    } | {"model_comparison.png", "feature_importance.png"}
    path = ARTIFACTS / "plots" / filename
    if filename not in allowed or not path.is_file():
        raise HTTPException(404, "Plot unavailable.")
    return FileResponse(path, media_type="image/png")


@app.post("/api/predict")
def predict(scenario: Scenario):
    engine = app.state.predictor
    if not engine:
        raise HTTPException(503, app.state.training_message)
    try:
        return engine.predict(scenario.values, scenario.model)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc

