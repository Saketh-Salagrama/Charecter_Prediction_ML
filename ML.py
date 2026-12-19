from NLP import tfidf_vectorization, lemmatisation, stopwordremoval
import pandas as pd
import json
from sklearn.model_selection import GroupShuffleSplit, GroupKFold, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix, classification_report
grp = GroupKFold(n_splits=5)
KEEP = ["Arjuna", "Krishna", "Bhima", "Karna", "Yudhishthira",
        "Bhishma", "Drona", "Duryodhana", "Satyaki", "Aswatthaman"]

NONE_LABEL = "No clear character"

data = pd.read_csv("mahabharata_chunks.csv")
labelled = data[data["main_character"].isin(KEEP)]
nothing = data[data["n_characters_mentioned"] == 0].sample(n=900, random_state=42)
nothing = nothing.assign(main_character=NONE_LABEL)
data = pd.concat([labelled, nothing]).reset_index(drop=True)

X = data["text_masked"]
y = data["main_character"]
Splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, test_idx = next(Splitter.split(X, y, groups=data["group_id"]))
X_train = X.iloc[train_idx]
X_test = X.iloc[test_idx]
y_train = y.iloc[train_idx]
y_test = y.iloc[test_idx]
tfidf, X_train_tfidf = tfidf_vectorization(lemmatisation(stopwordremoval(X_train.tolist())))
test_Lemmas = lemmatisation(stopwordremoval(X_test.tolist()))
X_test_tfidf = tfidf.transform([' '.join(lemma) for lemma in test_Lemmas])
model1 = LogisticRegression(max_iter=1000, class_weight='balanced')
model1.fit(X_train_tfidf, y_train)
y_pred1 = model1.predict(X_test_tfidf)
accuracy = accuracy_score(y_test, y_pred1)
recall = recall_score(y_test, y_pred1, average='macro')
precision = precision_score(y_test, y_pred1, average='macro', zero_division=0)
f1 = f1_score(y_test, y_pred1, average='macro', zero_division=0)
confusion = confusion_matrix(y_test, y_pred1)
report = classification_report(y_test, y_pred1, zero_division=0)
model2 = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
model2.fit(X_train_tfidf, y_train)
y_pred2 = model2.predict(X_test_tfidf)
accuracy2 = accuracy_score(y_test, y_pred2)
recall2 = recall_score(y_test, y_pred2, average='macro')
precision2 = precision_score(y_test, y_pred2, average='macro', zero_division=0)
f1_2 = f1_score(y_test, y_pred2, average='macro', zero_division=0)
confusion2 = confusion_matrix(y_test, y_pred2)
report2 = classification_report(y_test, y_pred2, zero_division=0)
model3 = LinearSVC(class_weight='balanced', max_iter=10000)
model3.fit(X_train_tfidf, y_train)
y_pred3 = model3.predict(X_test_tfidf)
accuracy3 = accuracy_score(y_test, y_pred3)
recall3 = recall_score(y_test, y_pred3, average='macro')
precision3 = precision_score(y_test, y_pred3, average='macro', zero_division=0)
f1_3 = f1_score(y_test, y_pred3, average='macro', zero_division=0)
confusion3 = confusion_matrix(y_test, y_pred3)
report3 = classification_report(y_test, y_pred3, zero_division=0)
results = pd.DataFrame({
        "Model" : ["Logistic Regression", "Random Forest", "Linear SVC"],
        "Accuracy" : [accuracy, accuracy2, accuracy3],
        "Recall" : [recall, recall2, recall3],
        "Precision" : [precision, precision2, precision3],
        "F1 Score" : [f1, f1_2, f1_3],                    
}).set_index("Model")
cv_scores = {}
for name, model in zip(["Logistic Regression", "Random Forest", "Linear SVC"], [model1, model2, model3]):
    scores = cross_val_score(model, X_train_tfidf, y_train, cv = grp, groups=data["group_id"].iloc[train_idx], scoring='accuracy')
    cv_scores[name] = scores
    print(f"Scores for {name}: {scores}\n")
    print(f"Mean accuracy for {name}: {scores.mean()}\n")
    print(f"Standard deviation for {name}: {scores.std()}\n")
print("Classification Report for Logistic Regression:\n", report)
print("Classification Report for Random Forest:\n", report2)
print("Classification Report for Linear SVC:\n", report3)
print("Results:\n", results.round(3))

metrics = {
    "classes": list(model1.classes_),
    "accuracy": float(accuracy),
    "macro_f1": float(f1),
    "report": report,
    "confusion": confusion.tolist(),
    "cv_mean": float(cv_scores["Logistic Regression"].mean()),
    "cv_std": float(cv_scores["Logistic Regression"].std()),
    "baseline": float(y_test.value_counts(normalize=True).max()),
}
with open("metrics.json", "w") as f:
    json.dump(metrics, f)