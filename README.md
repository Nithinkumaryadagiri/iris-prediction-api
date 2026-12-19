# Iris Species Prediction API

A machine learning API that predicts the species of an iris flower — **setosa**, **versicolor**, or **virginica** — from its sepal and petal measurements. Built with **FastAPI**, **scikit-learn**, and **Docker**, and deployed on Hugging Face Spaces.

## Live demo

- API: https://nithiniris-iris-prediction-api.hf.space
- Interactive docs (Swagger UI): https://nithiniris-iris-prediction-api.hf.space/docs

## Model

`train.py` trains a **RandomForestClassifier** (100 trees) on scikit-learn's built-in Iris dataset, with a **StandardScaler** fitted on the training split (80/20 train/test split, `random_state=42`). The trained model, scaler, and label encoder are saved with joblib to `model/model.pkl`, `model/scaler.pkl`, and `model/label_encoder.pkl`. The training script prints test accuracy when it runs; no accuracy figure is stored in this repository, so none is claimed here.

The `model/` artifacts are **not committed to this repository** — run `python train.py` before starting the API or building the Docker image, otherwise `main.py` cannot load the model files.

## API endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/` | Health check — returns `{"status": "ok", "model": "Iris Classifier", "version": "1.0"}` |
| `POST` | `/predict` | Predicts the species from the four measurements |

### Example request

```bash
curl -X POST https://nithiniris-iris-prediction-api.hf.space/predict \
  -H "Content-Type: application/json" \
  -d '{"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}'
```

Response format:

```json
{
  "prediction": "setosa",
  "confidence": 0.97,
  "probabilities": {"setosa": 0.97, "versicolor": 0.03, "virginica": 0.0}
}
```

(Values above illustrate the response shape; actual probabilities come from the model.)

## How to run locally

```bash
python -m venv venv
# activate the virtual environment, then:
pip install -r requirements.txt
python train.py                 # creates model/*.pkl (required)
uvicorn main:app --reload
```

Then visit http://localhost:8000/docs.

## Docker

Train the model first so `model/` exists, then build. The container listens on port **7860** (the Hugging Face Spaces port set in the `Dockerfile`):

```bash
python train.py
docker build -t iris-api .
docker run -p 8000:7860 iris-api
```

Then visit http://localhost:8000/docs.

## Tech stack

- Python, FastAPI, Uvicorn, Pydantic
- scikit-learn (RandomForestClassifier, StandardScaler), NumPy, joblib
- Docker, Hugging Face Spaces

## Repository structure

```
.
├── main.py            # FastAPI app: GET / and POST /predict
├── train.py           # Trains the model and saves artifacts to model/
├── requirements.txt
├── Dockerfile         # python:3.11-slim, serves on port 7860
└── README.md
```
