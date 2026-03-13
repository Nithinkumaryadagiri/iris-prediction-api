# Iris Species Prediction API

A machine learning API that predicts the species of an iris flower based on its measurements. Built with FastAPI, scikit‑learn, and Docker.

## Live Demo
The API is publicly accessible at:
[https://nithiniris-iris-prediction-api.hf.space](https://nithiniris-iris-prediction-api.hf.space)

Interactive API documentation (Swagger UI) is available at `/docs`:
[https://nithiniris-iris-prediction-api.hf.space/docs](https://nithiniris-iris-prediction-api.hf.space/docs)

## How to Run Locally
1. Clone this repository.
2. Create a virtual environment: `python -m venv venv`
3. Activate it and install dependencies: `pip install -r requirements.txt`
4. Train the model: `python train.py`
5. Start the API: `uvicorn main:app --reload`
6. Visit `http://localhost:8000/docs`

## Docker
```bash
docker build -t iris-api .
docker run -p 8000:8000 iris-api
