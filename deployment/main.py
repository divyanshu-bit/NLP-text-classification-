"""
FastAPI service for e-commerce product category classification.

Model: Probability-enabled Linear SVM (svm_prob_model.pkl)
        + TF-IDF vectorizer (tfidf_vectorizer.pkl)

Business rule (per project doc): a wrong automated label can cost sales,
so if the model isn't confident enough, we return "Uncertain" instead of
forcing a guess.
"""

import joblib
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Load model + vectorizer once, at startup (not per-request — that would be slow)
# ---------------------------------------------------------------------------
MODEL_PATH = "svm_prob_model.pkl"
VECTORIZER_PATH = "tfidf_vectorizer.pkl"

model = joblib.load(MODEL_PATH)
vectorizer = joblib.load(VECTORIZER_PATH)

# Confidence threshold: below this, we don't auto-assign a label.
# 0.5 is a reasonable starting point for a 4-class problem (well above the
# 0.25 random-guess baseline) — tune this based on real business tolerance
# for wrong labels vs. how many items you're comfortable leaving unlabeled.
CONFIDENCE_THRESHOLD = 0.5

app = FastAPI(
    title="E-commerce Product Category Classifier",
    description="Predicts product category (Electronics, Household, Books, "
                 "Clothing & Accessories) from a product description, using a "
                 "TF-IDF + Linear SVM pipeline.",
    version="1.0.0",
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

    return PredictionResponse(
        predicted_category=best_label if is_confident else "Uncertain",
        confidence=round(best_confidence, 4),
        is_confident=is_confident,
        all_probabilities={
            cls: round(float(p), 4) for cls, p in zip(classes, probabilities)
        },
    )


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
