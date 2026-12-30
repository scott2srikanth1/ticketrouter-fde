
from pathlib import Path
from typing import List

import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "ticket_router_model.pkl"

app = FastAPI(
    title="TicketRouter API",
    description="ML-powered support ticket classification",
    version="1.0.0"
)

model = None

@app.on_event("startup")
def load_model():
    global model

    if not MODEL_PATH.exists():
        raise RuntimeError(f"Model not found: {MODEL_PATH}")

    model = joblib.load(MODEL_PATH)


class TicketRequest(BaseModel):
    subject: str = Field(..., min_length=1)
    description: str = Field(..., min_length=1)


class BatchTicketRequest(BaseModel):
    tickets: List[TicketRequest]


@app.get("/")
def root():
    return {
        "application": "TicketRouter",
        "message": "TicketRouter API is running",
        "docs": "/docs"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": model is not None
    }


@app.post("/predict")
def predict(ticket: TicketRequest):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    text = f"{ticket.subject} {ticket.description}"

    prediction = model.predict([text])[0]
    probabilities = model.predict_proba([text])[0]

    return {
        "predicted_queue": str(prediction),
        "confidence": round(float(max(probabilities)), 4)
    }


@app.post("/predict/batch")
def predict_batch(request: BatchTicketRequest):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    texts = [
        f"{ticket.subject} {ticket.description}"
        for ticket in request.tickets
    ]

    predictions = model.predict(texts)
    probabilities = model.predict_proba(texts)

    return {
        "predictions": [
            {
                "predicted_queue": str(prediction),
                "confidence": round(float(max(probability)), 4)
            }
            for prediction, probability in zip(predictions, probabilities)
        ]
    }
