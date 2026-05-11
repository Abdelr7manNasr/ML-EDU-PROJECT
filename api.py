from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel


MODEL_PATH = Path("models/trained_model.joblib")

app = FastAPI(title="ML Dashboard Prediction API")

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictionRequest(BaseModel):
    features: dict[str, Any]


def load_artifacts():
    if not MODEL_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail="No trained model found. Train and save a model from the Streamlit dashboard first.",
        )

    return joblib.load(MODEL_PATH)


@app.get("/")
def health_check():
    return {
        "status": "ok",
        "message": "ML prediction API is running"
    }


@app.post("/predict")
def predict(payload: PredictionRequest):
    try:
        artifacts = load_artifacts()

        input_df = pd.DataFrame([payload.features])

        processed = artifacts["preprocessor"].transform(input_df)

        prediction = artifacts["model"].predict(processed)[0]

        label_encoder = artifacts.get("label_encoder")

        if label_encoder is not None:
            prediction = label_encoder.inverse_transform([prediction])[0]

        return {
            "prediction": str(prediction)
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )