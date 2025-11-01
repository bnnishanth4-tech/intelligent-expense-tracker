# nlp_module.py
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

# Sample dataset (expand as needed)
data = {
    "notes": [
        "pizza", "burger", "grocery shopping", "bus ticket", "train fare",
        "movie ticket", "doctor visit", "medicine", "electricity bill",
        "mobile recharge", "amazon order", "shirt purchase"
    ],
    "category": [
        "Food", "Food", "Food", "Travel", "Travel",
        "Entertainment", "Health", "Health", "Utilities",
        "Utilities", "Shopping", "Shopping"
    ]
}

df = pd.DataFrame(data)

vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df["notes"])
model = MultinomialNB()
model.fit(X, df["category"])

def predict_category(note):
    if not note.strip():
        return "Others"
    x = vectorizer.transform([note])
    return model.predict(x)[0]
