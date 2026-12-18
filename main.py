from typing import Any

import joblib
from typing_extensions import Annotated

from fastapi import Depends, FastAPI

from schemas import CustomerFeatures, PredictionResponse

def load_model() -> Any:
    return joblib.load("model.joblib")


ModelDep = Annotated[Any, Depends(load_model, scope="lifespan")]


app = FastAPI(title="DataProphet API", description="Predict client churn", version="1.0.0")

@app.post("/predict", response_model=PredictionResponse)
async def predict(features: CustomerFeatures, model: ModelDep):
    import pandas as pd
    input_df = pd.DataFrame([features.model_dump()])
    prediction = model.predict(input_df)
    print(prediction)
    return PredictionResponse(year=prediction[0])

@app.get("/health")
async def health():
    return {"status": "ok"}