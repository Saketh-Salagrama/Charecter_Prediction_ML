from sklearn.linear_model import LogisticRegression
import pandas as pd
import joblib
from sklearn.metrics import accuracy_score, recall_score, precision_score, f1_score, confusion_matrix, classification_report
from NLP import stopwordremoval, lemmatisation, tfidf_vectorization
KEEP = ["Arjuna", "Krishna", "Bhima", "Karna", "Yudhishthira",
        "Bhishma", "Drona", "Duryodhana", "Satyaki", "Aswatthaman"]
data = pd.read_csv("mahabharata_chunks.csv")
data = data[data["main_character"].isin(KEEP)].reset_index(drop = True)
y = data["main_character"].tolist()
all_texts = data["text_masked"].tolist()
tfidf_selected, X_selected = tfidf_vectorization(lemmatisation(stopwordremoval(all_texts)))

model = LogisticRegression(max_iter=1000, class_weight='balanced')
model.fit(X_selected, y)
joblib.dump(tfidf_selected, "tfidf_final.joblib")
joblib.dump(model, "final_model.joblib")
