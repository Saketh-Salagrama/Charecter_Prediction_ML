from fastapi import FastAPI, HTTPException, Path
from fastapi.responses import FileResponse
from connector import predict_top3, metrics
from pydantic import BaseModel
from pathlib import Path

BASE = Path(__file__).resolve().parent
app = FastAPI()

class check(BaseModel):
    text: str

@app.get("/")
def home():
    return FileResponse(BASE / "index.html")

@app.post("/predict")
def predict(data: check):
    text = data.text.strip()
    if len(text.split()) < 10:
        raise HTTPException(status_code=400, detail="Please paste at least 10 words.")
    if len(text.split()) > 5000:
        raise HTTPException(status_code=400, detail="Please paste less than 5000 words.")
    return {"predictions": predict_top3(text)}

@app.get("/metrics")
def get_metrics():
    return metrics