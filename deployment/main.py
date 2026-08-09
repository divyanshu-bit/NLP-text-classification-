"""
FastAPI service for e-commerce product category classification.

Model: Probability-enabled Linear SVM (svm_prob_model.pkl)
        + TF-IDF vectorizer (tfidf_vectorizer.pkl)

Business rule (per project doc): a wrong automated label can cost sales,
so if the model isn't confident enough, we return "Uncertain" instead of
forcing a guess.

Logging: every prediction is recorded (input, output, confidence,
timestamp) to a structured log file. This is the raw data source for
the monitoring dashboard and the drift check built on top of it.
"""

import json
import logging
import os
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler

import joblib
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Structured prediction logging
# ---------------------------------------------------------------------------
# Separate from Uvicorn's own request logs (which just say "POST /predict
# 200 OK") - this logs the actual prediction content, one JSON object per
# line, so it can be read back and analyzed later (monitoring, drift).
LOG_DIR = "logs"
os.makedirs(LOG_DIR, exist_ok=True)
LOG_PATH = os.path.join(LOG_DIR, "predictions.log")

prediction_logger = logging.getLogger("predictions")
prediction_logger.setLevel(logging.INFO)
# RotatingFileHandler caps the log file size (5 MB, keep 3 backups) so it
# can't grow forever on a long-running free-tier host with limited disk.
handler = RotatingFileHandler(LOG_PATH, maxBytes=5_000_000, backupCount=3)
handler.setFormatter(logging.Formatter("%(message)s"))
prediction_logger.addHandler(handler)


def log_prediction(text: str, result: dict) -> None:
    """Write one structured JSON log line per prediction made."""
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "input_text": text,
        "predicted_category": result["predicted_category"],
        "confidence": result["confidence"],
        "is_confident": result["is_confident"],
        "all_probabilities": result["all_probabilities"],
    }
    prediction_logger.info(json.dumps(entry))


# ---------------------------------------------------------------------------
# Load model + vectorizer once, at startup (not per-request — that would be slow)
# ---------------------------------------------------------------------------
MODEL_PATH = "svm_prob_model.pkl"
VECTORIZER_PATH = "tfidf_vectorizer.pkl"

model = joblib.load(MODEL_PATH)
vectorizer = joblib.load(VECTORIZER_PATH)

# Confidence threshold: below this, we don't auto-assign a label.
CONFIDENCE_THRESHOLD = 0.5

app = FastAPI(
    title="E-commerce Product Category Classifier",
    description="Predicts product category (Electronics, Household, Books, "
                 "Clothing & Accessories) from a product description, using a "
                 "TF-IDF + Linear SVM pipeline.",
    version="1.1.0",
)


# ---------------------------------------------------------------------------
# Request / response schemas
# ---------------------------------------------------------------------------
class PredictionRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Product title/description")


class PredictionResponse(BaseModel):
    predicted_category: str
    confidence: float
    is_confident: bool
    all_probabilities: dict[str, float]


class BatchPredictionRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1, description="List of product descriptions")


class BatchPredictionResponse(BaseModel):
    results: list[PredictionResponse]


# ---------------------------------------------------------------------------
# Core prediction logic (shared by single + batch endpoints)
# ---------------------------------------------------------------------------
def predict_single(text: str) -> PredictionResponse:
    vec = vectorizer.transform([text])
    probabilities = model.predict_proba(vec)[0]
    classes = model.classes_

    best_idx = int(np.argmax(probabilities))
    best_label = classes[best_idx]
    best_confidence = float(probabilities[best_idx])

    is_confident = best_confidence >= CONFIDENCE_THRESHOLD

    result = PredictionResponse(
        predicted_category=best_label if is_confident else "Uncertain",
        confidence=round(best_confidence, 4),
        is_confident=is_confident,
        all_probabilities={
            cls: round(float(p), 4) for cls, p in zip(classes, probabilities)
        },
    )

    # Log every prediction - this is the one addition that makes
    # monitoring and drift-checking possible later.
    log_prediction(text, result.model_dump())

    return result


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.get("/")
def root():
    return {
        "message": "E-commerce Product Category Classifier API",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    return predict_single(request.text)


@app.post("/predict/batch", response_model=BatchPredictionResponse)
def predict_batch(request: BatchPredictionRequest):
    return BatchPredictionResponse(
        results=[predict_single(t) for t in request.texts]
    )
