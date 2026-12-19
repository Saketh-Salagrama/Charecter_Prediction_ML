import nltk
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import pandas as pd
import pickle
#nltk.download("wordnet")
#nltk.download("punkt")
#nltk.download("punkt_tab")
#nltk.download("stopwords")
stop_words = set(stopwords.words("english"))
def stopwordremoval(data):
    all_filtered = []
    for i  in range(len(data)):
        tokens = word_tokenize(data[i].lower())
        filtered = []
        for j in range (len(tokens)):
            if tokens[j] not in stop_words and tokens[j].isalpha():
                filtered.append(tokens[j])
        all_filtered.append(filtered)
    return all_filtered
lemmatization = WordNetLemmatizer()
def lemmatisation(filtered_list):
    all_lemmas = []
    for i in range(len(filtered_list)):
        lemmas = []
        for j in range(len(filtered_list[i])):
            lemma = lemmatization.lemmatize(filtered_list[i][j])
            lemmas.append(lemma)
        all_lemmas.append(lemmas)
    return all_lemmas
def  splitting(text):
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    chunks = splitter.split_text(text)
    return chunks
def tfidf_vectorization(lemmas):
    tfidf = TfidfVectorizer()
    X = tfidf.fit_transform([' '.join(lemma) for lemma in lemmas])
    vocabulary = tfidf.get_feature_names_out()
    return tfidf, X
def search(query, tfidf, X, chunks, top = 3):
    cleaned = stopwordremoval([query])
    query_text = ' '.join(lemmatisation(cleaned)[0])
    query_vector = tfidf.transform([query_text])
    scores = cosine_similarity(query_vector, X)
    top_indices = np.argsort(scores[0])[::-1][:top]
    results = [(chunks[i], scores[0][i]) for i in top_indices]
    return results

if __name__ == "__main__":
    text = open("Mahabharata.txt", encoding="utf-8").read()

    chunks = splitting(text[:200000])
    filtered = stopwordremoval(chunks)
    lemmas = lemmatisation(filtered)
    tfidf, X = tfidf_vectorization(lemmas)
    results = search("the Pandavas were cheated in a game of dice", tfidf, X, chunks)
    for text, score in results:
        print(round(score, 3), text[:150])
