import json, joblib
from pathlib import Path
from NLP import lemmatisation, stopwordremoval

BASE = Path(__file__).resolve().parent
tfidf = joblib.load(BASE / "tfidf_final.joblib")
model = joblib.load(BASE / "final_model.joblib")

with open(BASE / "metrics.json", "r") as file:
    metrics = json.load(file)

def predict_top3(text):
    tokens = lemmatisation(stopwordremoval([text]))
    text_vector = tfidf.transform([' '.join(token) for token in tokens])
    probabilities = model.predict_proba(text_vector)[0]
    best_indices = probabilities.argsort()[::-1][:3]
    top3 = []
    for i in best_indices:
        top3.append((str(model.classes_[i]), round(float(probabilities[i]) * 100, 1)))
    return top3
