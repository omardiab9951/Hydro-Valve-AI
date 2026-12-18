"""Local FastAPI service for the saved HydroSense model bundles."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
import sys
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import MODELS_DIR
from src.policies import _policy_features, cost_expected_future_errors, stop_indices


DATA_DIR = PROJECT_ROOT / "dataset" / "model_simulation"
BUNDLE_FILES = {
    "logreg_classifiers": "logreg_classifiers.joblib",
    "logreg_extra_posttest": "logreg_extra_posttest.joblib",
    "stopping_policies_main": "stopping_policies_main.joblib",
    "stopping_policies_extra_posttest": "stopping_policies_extra_posttest.joblib",
}
VALVE_LABELS = {0: 100, 1: 90, 2: 80, 3: 73}
EXTRA_TIMES = (9.0, 9.2, 9.4, 9.6, 9.8, 10.0)
EVIDENCE_SENSORS = ("PS1", "PS2", "PS3", "FS1")


class PredictRequest(BaseModel):
    model: Literal[
        "all",
        "logreg_classifiers",
        "logreg_extra_posttest",
        "stopping_policies_main",
        "stopping_policies_extra_posttest",
    ] = "all"


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        app.state.models = {
            name: joblib.load(MODELS_DIR / filename)
            for name, filename in BUNDLE_FILES.items()
        }
    except Exception as error:
        raise RuntimeError(f"Could not load saved model bundles from {MODELS_DIR}: {error}") from error
    yield


app = FastAPI(
    title="HydroSense AI Simulation API",
    description="Runs saved valve classifiers and stopping policies on dataset/model_simulation inputs.",
    version="1.0.0",
    lifespan=lifespan,
)


def _load_inputs(name: str) -> pd.DataFrame:
    path = DATA_DIR / name / "simulation.csv"
    if not path.is_file():
        raise HTTPException(status_code=503, detail=f"Simulation input file is missing: {path}")
    try:
        frame = pd.read_csv(path)
    except Exception as error:
        raise HTTPException(status_code=500, detail=f"Could not read {path.name}: {error}") from error
    if frame.empty or "sample_id" not in frame or frame["sample_id"].isna().any():
        raise HTTPException(status_code=422, detail=f"{path.name} must contain sample_id and at least one row.")
    if frame["sample_id"].duplicated().any():
        raise HTTPException(status_code=422, detail=f"{path.name} contains duplicate sample_id values.")
    return frame


def _classifier_predictions(name: str, artifact: dict) -> dict:
    frame = _load_inputs(name)
    output = {}
    for seconds, estimator in artifact["models"].items():
        horizon = f"{seconds:g}s__"
        columns = [column for column in frame.columns if column.startswith(horizon)]
        if not columns:
            raise HTTPException(status_code=422, detail=f"{name} input is missing the {seconds:g}s features.")
        features = frame[columns].copy()
        features.columns = [column[len(horizon):] for column in columns]
        expected = list(estimator.feature_names_in_)
        missing = sorted(set(expected) - set(features.columns))
        if missing:
            raise HTTPException(status_code=422, detail=f"{seconds:g}s input is missing model features: {missing}")
        features = features[expected]
        if not np.isfinite(features.to_numpy(dtype=float)).all():
            raise HTTPException(status_code=422, detail=f"{seconds:g}s features contain non-finite values.")
        probabilities = estimator.predict_proba(features)
        labels = estimator.named_steps["logreg"].classes_
        predictions = probabilities.argmax(axis=1)
        output[f"{seconds:g}s"] = [
            {
                "sample_id": int(sample_id),
                "predicted_valve": VALVE_LABELS[int(labels[predictions[row]])],
                "confidence": float(probabilities[row, predictions[row]]),
            }
            for row, sample_id in enumerate(frame["sample_id"])
        ]
    return {"input_rows": len(frame), "horizons": output}


def _policy_predictions(name: str, artifact: dict) -> dict:
    frame = _load_inputs(name)
    times = artifact["times"]
    n_rows = len(frame)
    probabilities = np.empty((n_rows, len(times), 4), dtype=float)
    evidence = np.empty((n_rows, len(times), len(EVIDENCE_SENSORS) * 2), dtype=np.float32)
    for time_index, seconds in enumerate(times):
        for class_index, valve in enumerate((100, 90, 80, 73)):
            column = f"p_{seconds:g}s_valve_{valve}"
            if column not in frame:
                raise HTTPException(status_code=422, detail=f"{name} input is missing {column}.")
            probabilities[:, time_index, class_index] = frame[column].to_numpy()
        for sensor_index, sensor in enumerate(EVIDENCE_SENSORS):
            for offset, measure in enumerate(("big_change_count", "seconds_since_big_change")):
                column = f"{sensor}_{measure}_{seconds:g}s"
                if column not in frame:
                    raise HTTPException(status_code=422, detail=f"{name} input is missing {column}.")
                evidence[:, time_index, 2 * sensor_index + offset] = frame[column].to_numpy()

    if (not np.isfinite(probabilities).all() or not np.isfinite(evidence).all()
            or not np.allclose(probabilities.sum(axis=2), 1, atol=1e-5)):
        raise HTTPException(status_code=422, detail=f"{name} class probabilities must be finite and sum to 1.")

    final_models = artifact["final_policy_models"]
    with_evidence = _policy_features(probabilities, times, evidence)
    without_evidence = _policy_features(probabilities, times)
    auxiliary = {
        "evidence": evidence,
        "cost_future": cost_expected_future_errors(probabilities, final_models["cost_model"], times),
        "benefit": final_models["benefit_model"].predict(
            with_evidence.reshape(-1, with_evidence.shape[-1])).reshape(n_rows, -1),
        "no_evidence_benefit": final_models["no_evidence_model"].predict(
            without_evidence.reshape(-1, without_evidence.shape[-1])).reshape(n_rows, -1),
    }

    decisions = []
    for choice in artifact["selected"]:
        stops = stop_indices(probabilities, times, choice["policy"], choice["params"], auxiliary)
        predictions = probabilities[np.arange(n_rows), stops].argmax(axis=1)
        decisions.append({
            "budget_seconds": float(choice["budget"]),
            "policy": choice["policy"],
            "settings": {key: float(value) for key, value in choice["params"].items()},
            "mean_stop_seconds": float(np.asarray(times)[stops].mean()),
            "samples": [
                {
                    "sample_id": int(sample_id),
                    "stop_seconds": float(times[stops[row]]),
                    "predicted_valve": VALVE_LABELS[int(predictions[row])],
                    "confidence": float(probabilities[row, stops[row], predictions[row]]),
                }
                for row, sample_id in enumerate(frame["sample_id"])
            ],
        })
    return {"input_rows": n_rows, "decisions": decisions}


@app.get("/health")
def health():
    return {"status": "ready", "models_loaded": list(BUNDLE_FILES)}


@app.post("/predict")
def predict(request: PredictRequest):
    models = getattr(app.state, "models", None)
    if models is None:
        raise HTTPException(status_code=503, detail="Model bundles have not loaded.")
    selected = BUNDLE_FILES if request.model == "all" else {request.model: BUNDLE_FILES[request.model]}
    results = {}
    for name in selected:
        if name.startswith("logreg_"):
            results[name] = _classifier_predictions(name, models[name])
        else:
            results[name] = _policy_predictions(name, models[name])
    return {"models": results}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
