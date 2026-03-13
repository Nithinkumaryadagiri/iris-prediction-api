from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import joblib
import numpy as np
import os

# Load model and metadata
model = joblib.load("model/iris_model.pkl")
feature_names = joblib.load("model/feature_names.pkl")
target_names = joblib.load("model/target_names.pkl")

app = FastAPI(title="Iris Species Prediction API")

# Define the input schema using the feature names
class IrisFeatures(BaseModel):
    sepal_length: float = Field(..., example=5.1)
    sepal_width: float = Field(..., example=3.5)
    petal_length: float = Field(..., example=1.4)
    petal_width: float = Field(..., example=0.2)

@app.get("/")
def root():
    return {"message": "Iris Species Prediction API", "docs": "/docs"}

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": True}

@app.post("/predict")
def predict(features: IrisFeatures):
    # Convert input to array in the correct order
    input_array = np.array([[
        features.sepal_length,
        features.sepal_width,
        features.petal_length,
        features.petal_width
    ]])
    prediction = model.predict(input_array)[0]
    probability = model.predict_proba(input_array)[0].tolist()
    species = target_names[prediction]
    return {
        "prediction": int(prediction),
        "species": species,
        "probabilities": probability
    }