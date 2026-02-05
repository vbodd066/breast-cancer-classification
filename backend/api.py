from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import numpy as np
import joblib
import random

from tensorflow import keras
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

# Load trained artifacts
model = keras.models.load_model("tmp/best_model.keras")
scaler = joblib.load("tmp/scaler.pkl")

# Recreate deterministic test split
X, y = load_breast_cancer(return_X_y=True)
_, X_test, _, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=67,
    stratify=y
)

app = FastAPI(title="Breast Cancer Diagnosis API")


class PredictRequest(BaseModel):
    features: list[float]


class PredictResponse(BaseModel):
    diagnosis: str
    confidence: float


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    if len(req.features) != 30:
        raise HTTPException(status_code=400, detail="Expected 30 features")

    x = np.asarray(req.features).reshape(1, -1)
    x_std = scaler.transform(x)

    probs = model.predict(x_std, verbose=0)[0]
    pred = int(np.argmax(probs))
    confidence = float(probs[pred])

    diagnosis = "Benign" if pred == 1 else "Malignant"

    return {
        "diagnosis": diagnosis,
        "confidence": confidence
    }


@app.get("/sample")
def sample_test_case():
    idx = random.randrange(len(X_test))

    return {
        "features": X_test[idx].tolist(),
        "true_label": "Benign" if y_test[idx] == 1 else "Malignant"
    }
