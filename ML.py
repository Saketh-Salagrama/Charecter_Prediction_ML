from NLP import tfidf_vectorization, lemmatisation, stopwordremoval
import pandas as pd
from sklearn.model_selection import train_test_split, GroupShuffleSplit
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVR, LinearSVC
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import  mean_squared_error, r2_score, accuracy_score, f1_score, precision_score, recall_score, confusion_matrix
KEEP = ["Arjuna", "Krishna", "Bhima", "Karna", "Yudhishthira",
        "Bhishma", "Drona", "Duryodhana", "Satyaki", "Aswatthaman"]
data = pd.read_csv("mahabharata_chunks.csv")
data = data[data["main_character"].isin(KEEP)].reset_index(drop = True)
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
precision = precision_score(y_test, y_pred1, average='macro')
f1 = f1_score(y_test, y_pred1, average='macro')
confusion = confusion_matrix(y_test, y_pred1)
print(f"Predictions: {y_pred1}, Accuracy: {accuracy}, Recall: {recall}, Precision: {precision}, F1: {f1}, Confusion Matrix: {confusion}")

model2 = RandomForestClassifier(n_estimators=100, random_state=42)
model2.fit(X_train_tfidf, y_train)
y_pred2 = model2.predict(X_test_tfidf)
accuracy2 = accuracy_score(y_test, y_pred2)
recall2 = recall_score(y_test, y_pred2, average='macro')
precision2 = precision_score(y_test, y_pred2, average='macro')
f1_2 = f1_score(y_test, y_pred2, average='macro')
confusion2 = confusion_matrix(y_test, y_pred2)
print(f"Predictions: {y_pred2}, Accuracy: {accuracy2}, Recall: {recall2}, Precision: {precision2}, F1: {f1_2}, Confusion Matrix: {confusion2}")

model3 = LinearSVC()
model3.fit(X_train_tfidf, y_train)
y_pred3 = model3.predict(X_test_tfidf)
accuracy3 = accuracy_score(y_test, y_pred3)
recall3 = recall_score(y_test, y_pred3, average='macro')
precision3 = precision_score(y_test, y_pred3, average='macro')
f1_3 = f1_score(y_test, y_pred3, average='macro')
confusion3 = confusion_matrix(y_test, y_pred3)
print(f"Predictions: {y_pred3}, Accuracy: {accuracy3}, Recall: {recall3}, Precision: {precision3}, F1: {f1_3}, Confusion Matrix: {confusion3}")