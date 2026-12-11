
import re
import joblib
import nltk
import pandas as pd

from pathlib import Path
from nltk.corpus import stopwords

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "data" / "Reviews.csv"
MODEL_FILE = BASE_DIR / "final_sentiment_pipeline.pkl"

LABELS = ["Negative", "Neutral", "Positive"]

# NLTK setup
nltk.download("stopwords", quiet=True)

STOP_WORDS = set(stopwords.words("english"))
STOP_WORDS -= {"not", "no", "nor", "never"}


# Text cleaning
def clean_text(text):

    text = str(text).lower()
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    words = text.split()

    words = [
        word for word in words
        if word not in STOP_WORDS
    ]

    return " ".join(words)


# Load dataset
print("\nLoading dataset...")

data = pd.read_csv(DATA_FILE, nrows=10000)

data["Text"] = data["Text"].fillna("")
data["Score"] = pd.to_numeric(
    data["Score"],
    errors="coerce"
)

data = data.dropna(subset=["Score"])
data = data[data["Score"].between(1, 5)].copy()

# Create sentiment labels
data["Sentiment"] = data["Score"].apply(
    lambda score:
        "Negative" if score <= 2
        else "Neutral" if score == 3
        else "Positive"
)

# Clean reviews
print("\nCleaning reviews...")

data["Cleaned_Text"] = data["Text"].apply(clean_text)

data = data[
    data["Cleaned_Text"].str.strip() != ""
].copy()

X = data["Cleaned_Text"]
y = data["Sentiment"]

# Same train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Build final pipeline
print("\nTraining Balanced Logistic Regression...")

final_model = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            max_features=10000,
            min_df=2,
            ngram_range=(1, 2),
            sublinear_tf=True
        )
    ),
    (
        "classifier",
        LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42
        )
    )
])

final_model.fit(X_train, y_train)

# Evaluate
predictions = final_model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

macro_f1 = f1_score(
    y_test,
    predictions,
    average="macro"
)

print("\n========== FINAL MODEL RESULTS ==========")

print("Accuracy:", round(accuracy, 4))
print("Macro F1:", round(macro_f1, 4))

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        predictions,
        labels=LABELS,
        zero_division=0
    )
)

print("\nConfusion Matrix:")

print(
    confusion_matrix(
        y_test,
        predictions,
        labels=LABELS
    )
)

# Save complete pipeline
joblib.dump(final_model, MODEL_FILE)

print("\nFinal model saved:", MODEL_FILE)

# Sample predictions
samples = [
    "This product is amazing and excellent quality.",
    "The product is terrible and stopped working.",
    "The product is okay, nothing special."
]

sample_predictions = final_model.predict(samples)
sample_probabilities = final_model.predict_proba(samples)

print("\n========== SAMPLE PREDICTIONS ==========")

for i, review in enumerate(samples):

    print("\nReview:", review)
    print("Prediction:", sample_predictions[i])

    confidence = max(sample_probabilities[i]) * 100

    print(f"Estimated probability: {confidence:.2f}%")

print("\nFINAL MODEL TRAINING COMPLETED!")
