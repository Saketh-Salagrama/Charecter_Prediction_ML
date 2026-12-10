from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from connector import predict_top3, metrics
from pydantic import BaseModel

app = FastAPI()

class check(BaseModel):
    text = str

@app.get("/")
def home():
    return FileResponse("index.html")

@app.post("/predict")
def predict(data: check):
    text = data.text.strip()
    if len(text) < 10:
        return HTTPException(status_code=400, detail="Input text is too short. Please provide a longer text.")
    return {"predictions": predict_top3(text)}

@app.get("/metrics")
def get_metrics():
    return metrics