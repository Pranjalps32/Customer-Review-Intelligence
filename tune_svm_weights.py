
import re
import nltk
import pandas as pd

from pathlib import Path
from nltk.corpus import stopwords

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# Configuration
BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "data" / "Reviews.csv"

RANDOM_STATE = 42
LABELS = ["Negative", "Neutral", "Positive"]

# Stopwords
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

# Load data
print("\nLoading dataset...")

data = pd.read_csv(DATA_FILE, nrows=10000)

data["Text"] = data["Text"].fillna("")
data["Score"] = pd.to_numeric(data["Score"], errors="coerce")
data = data.dropna(subset=["Score"])
data = data[data["Score"].between(1, 5)].copy()

# Create labels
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
    random_state=RANDOM_STATE,
    stratify=y
)

# Pipeline
pipeline = Pipeline([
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
        LinearSVC(
            max_iter=5000,
            random_state=RANDOM_STATE
        )
    )
])

# Custom class-weight experiments
parameter_grid = {
    "classifier__C": [0.5, 1.0, 2.0],
    "classifier__class_weight": [
        "balanced",
        {
            "Negative": 2.0,
            "Neutral": 2.0,
            "Positive": 1.0
        },
        {
            "Negative": 2.5,
            "Neutral": 2.0,
            "Positive": 1.0
        },
        {
            "Negative": 2.0,
            "Neutral": 2.5,
            "Positive": 1.0
        }
    ]
}

# Grid search
print("\nStarting custom class-weight tuning...")

search = GridSearchCV(
    pipeline,
    parameter_grid,
    scoring="f1_macro",
    cv=3,
    n_jobs=1,
    verbose=2
)

search.fit(X_train, y_train)

best_model = search.best_estimator_

print("\nBest parameters:")
print(search.best_params_)

print("\nBest cross-validation Macro F1:")
print(round(search.best_score_, 4))

# Final evaluation
predictions = best_model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

macro_f1 = f1_score(
    y_test,
    predictions,
    average="macro"
)

print("\n========== FINAL RESULTS ==========")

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

print("\nCLASS-WEIGHT EXPERIMENT COMPLETED!")
