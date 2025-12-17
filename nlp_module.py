# nlp_module.py
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

# -------------------------------------------------
# 1️⃣ Rule-based keyword mapping (fast & accurate)
# -------------------------------------------------
KEYWORD_MAP = {
    # Food
    "pizza": "Food", "burger": "Food", "restaurant": "Food",
    "hotel": "Food", "snacks": "Food", "coffee": "Food",
    "tea": "Food", "lunch": "Food", "dinner": "Food",

    # Travel (specific words only)
    "bus": "Travel", "train": "Travel", "cab": "Travel",
    "taxi": "Travel", "auto": "Travel", "uber": "Travel",
    "ola": "Travel", "flight": "Travel",

    # Entertainment
    "movie": "Entertainment", "cinema": "Entertainment",
    "theatre": "Entertainment", "concert": "Entertainment",
    "netflix": "Entertainment", "prime": "Entertainment",

    # Health
    "doctor": "Health", "hospital": "Health",
    "medicine": "Health", "pharmacy": "Health",
    "medical": "Health", "checkup": "Health",

    # Utilities
    "electricity": "Utilities", "water": "Utilities",
    "gas": "Utilities", "bill": "Utilities",
    "mobile": "Utilities", "recharge": "Utilities",
    "internet": "Utilities", "wifi": "Utilities",

    # Shopping
    "amazon": "Shopping", "flipkart": "Shopping",
    "clothes": "Shopping", "shirt": "Shopping",
    "jeans": "Shopping", "shoes": "Shopping",
    "purchase": "Shopping"
}


# -------------------------------------------------
# 2️⃣ Large training dataset (ML fallback)
# -------------------------------------------------
data = {
    "notes": [
        # Food
        "pizza order", "burger combo", "lunch at restaurant",
        "dinner hotel", "snacks purchase", "coffee shop",
        "tea stall", "food delivery", "swiggy order", "zomato food",

        # Travel
        "bus ticket", "train ticket", "cab fare",
        "taxi ride", "uber trip", "ola ride",
        "flight ticket", "auto fare", "travel expense",

        # Entertainment
        "movie ticket", "cinema show", "theatre ticket",
        "concert pass", "netflix subscription",
        "prime video subscription",

        # Health
        "doctor consultation", "hospital bill",
        "medicine purchase", "pharmacy bill",
        "medical checkup", "health expense",

        # Utilities
        "electricity bill", "water bill",
        "gas bill", "mobile recharge",
        "wifi bill", "internet payment",

        # Shopping
        "amazon order", "flipkart purchase",
        "clothes shopping", "shirt purchase",
        "jeans buy", "shoe purchase"
    ],
    "category": [
        # Food
        "Food", "Food", "Food",
        "Food", "Food", "Food",
        "Food", "Food", "Food", "Food",

        # Travel
        "Travel", "Travel", "Travel",
        "Travel", "Travel", "Travel",
        "Travel", "Travel", "Travel",

        # Entertainment
        "Entertainment", "Entertainment", "Entertainment",
        "Entertainment", "Entertainment", "Entertainment",

        # Health
        "Health", "Health",
        "Health", "Health",
        "Health", "Health",

        # Utilities
        "Utilities", "Utilities",
        "Utilities", "Utilities",
        "Utilities", "Utilities",

        # Shopping
        "Shopping", "Shopping",
        "Shopping", "Shopping",
        "Shopping", "Shopping"
    ]
}

df = pd.DataFrame(data)

# -------------------------------------------------
# 3️⃣ TF-IDF with bigrams (CRITICAL FIX)
# -------------------------------------------------
vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),
    stop_words="english"
)

X = vectorizer.fit_transform(df["notes"])

model = MultinomialNB()
model.fit(X, df["category"])

# -------------------------------------------------
# 4️⃣ Final prediction function (used by app.py)
# -------------------------------------------------
def predict_category(note: str) -> str:
    if not note or not note.strip():
        return "Others"

    note_lower = note.lower()

    # Rule-based first (high confidence)
    for keyword, category in KEYWORD_MAP.items():
        if keyword in note_lower:
            return category

    # ML fallback
    x = vectorizer.transform([note_lower])
    probs = model.predict_proba(x)[0]

    if probs.max() < 0.45:
        return "Others"

    return model.classes_[probs.argmax()]
