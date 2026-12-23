import logging
import os
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

import mlflow
from mlflow.exceptions import MlflowException
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from typing_extensions import Annotated

from fastapi import Depends, FastAPI, HTTPException, Request, Response

from schemas import CustomerFeatures, HelpData, PredictionResponse

MODEL_URI = os.environ.get("MODEL_URI", "models:/Dataprophet@production")
HELP_DATA = Path("help_data") 

logger = logging.getLogger("uvicorn.error")

REQUESTS = Counter("http_requests_total", "Number of requests", ["method", "path", "status"])
DURATION = Histogram("http_request_duration_seconds", "Time spent per request, in seconds",
                     ["method", "path"])


def load_model() -> Any | None:
    try:
        with tempfile.TemporaryDirectory() as folder:
            return mlflow.sklearn.load_model(MODEL_URI, dst_path=folder)
    except MlflowException as exc:
        logger.warning("No model loaded from %s: %s", MODEL_URI, exc.message)
        return None


def current_model() -> dict[str, Any]:
    return {"model": load_model()} 


ModelDep = Annotated[dict[str, Any], Depends(current_model, scope="lifespan")]


app = FastAPI(title="DataProphet API", description="Predict client churn", version="1.0.0")


@app.middleware("http")
async def record_metrics(request: Request, call_next):
    if request.url.path == "/metrics":
        return await call_next(request)
    start = time.perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        path = getattr(request.scope.get("route"), "path", "unknown")
        REQUESTS.labels(request.method, path, status).inc()
        DURATION.labels(request.method, path).observe(time.perf_counter() - start)


@app.get("/metrics")
async def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/predict", response_model=PredictionResponse)
async def predict(features: CustomerFeatures, current: ModelDep):
    model = current["model"]
    if model is None:
        raise HTTPException(status_code=503, detail=f"No model at {MODEL_URI}")
    import pandas as pd

    input_df = pd.DataFrame([features.model_dump()]).fillna(float("nan"))
    prediction = model.predict(input_df)
    print(prediction)
    return PredictionResponse(year=prediction[0])


@app.post("/reload")
def reload_model(current: ModelDep):
    model = load_model()
    if model is None:
        raise HTTPException(status_code=503, detail=f"No model at {MODEL_URI}, keeping the current one")
    current["model"] = model
    return {"status": "ok"}


@app.post("/api/helpdata")
async def add_help_data(data: HelpData):
    HELP_DATA.mkdir(exist_ok=True)
    file = HELP_DATA / f"{uuid.uuid4().hex[:8]}.json"
    with file.open("x", encoding="utf-8") as f:
        f.write(data.model_dump_json())
    return {"status": "ok"}


@app.get("/health")
async def health():
    return {"status": "ok"}