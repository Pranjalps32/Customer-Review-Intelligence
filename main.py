
import re
import time
import nltk
import pandas as pd

from pathlib import Path
from nltk.corpus import stopwords

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

import matplotlib.pyplot as plt

# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "data" / "Reviews.csv"

RANDOM_STATE = 42
MAX_ROWS = 10000

LABELS = ["Negative", "Neutral", "Positive"]

# ==========================================
# 2. TEXT PREPROCESSING
# ==========================================

nltk.download("stopwords", quiet=True)

STOP_WORDS = set(stopwords.words("english"))

STOP_WORDS -= {"not", "no", "nor", "never"}


def clean_text(text):

    text = str(text).lower()

    text = re.sub(r"<.*?>", " ", text)

    text = re.sub(
        r"http\S+|www\S+",
        " ",
        text
    )

    text = re.sub(
        r"[^a-z\s]",
        " ",
        text
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    words = text.split()

    words = [
        word for word in words
        if word not in STOP_WORDS
    ]

    return " ".join(words)


# ==========================================
# 3. LOAD DATA
# ==========================================

print("\nLoading dataset...")

if not DATA_FILE.exists():
    raise FileNotFoundError(
        "Reviews.csv not found inside the data folder."
    )

data = pd.read_csv(
    DATA_FILE,
    nrows=MAX_ROWS
)

data["Text"] = data["Text"].fillna("")

data["Score"] = pd.to_numeric(
    data["Score"],
    errors="coerce"
)

data = data.dropna(subset=["Score"])

data = data[
    data["Score"].between(1, 5)
].copy()


# ==========================================
# 4. CREATE SENTIMENT LABELS
# ==========================================

def assign_sentiment(score):

    if score <= 2:
        return "Negative"

    elif score == 3:
        return "Neutral"

    return "Positive"


data["Sentiment"] = data["Score"].apply(
    assign_sentiment
)

# ==========================================
# 5. CLEAN REVIEWS
# ==========================================

print("\nCleaning reviews...")

data["Cleaned_Text"] = data["Text"].apply(
    clean_text
)

data = data[
    data["Cleaned_Text"].str.strip() != ""
].copy()

data = data.reset_index(drop=True)

X = data["Cleaned_Text"]
y = data["Sentiment"]

print("Total reviews:", len(data))

print("\nSentiment distribution:")
print(y.value_counts())

# ==========================================
# 6. TRAIN-TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=y
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

# ==========================================
# 7. TF-IDF FEATURES
# ==========================================

print("\nCreating TF-IDF features...")

vectorizer = TfidfVectorizer(
    max_features=10000,
    min_df=2,
    ngram_range=(1, 2),
    sublinear_tf=True
)

X_train_tfidf = vectorizer.fit_transform(
    X_train
)

X_test_tfidf = vectorizer.transform(
    X_test
)

print("Training features:", X_train_tfidf.shape)
print("Testing features:", X_test_tfidf.shape)

# ==========================================
# 8. BALANCED LOGISTIC REGRESSION
# ==========================================

print("\nTraining Balanced Logistic Regression...")

start_time = time.time()

logistic_model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    random_state=RANDOM_STATE
)

logistic_model.fit(
    X_train_tfidf,
    y_train
)

logistic_predictions = logistic_model.predict(
    X_test_tfidf
)

logistic_time = time.time() - start_time

# ==========================================
# 9. LINEAR SVM BASELINE
# ==========================================

print("\nTraining Linear SVM baseline...")

start_time = time.time()

svm_baseline = LinearSVC(
    C=1.0,
    class_weight="balanced",
    max_iter=5000,
    random_state=RANDOM_STATE
)

svm_baseline.fit(
    X_train_tfidf,
    y_train
)

svm_baseline_predictions = svm_baseline.predict(
    X_test_tfidf
)

svm_baseline_time = time.time() - start_time

# ==========================================
# 10. TUNE LINEAR SVM
# ==========================================

print("\nStarting Linear SVM hyperparameter tuning...")

svm_pipeline = Pipeline([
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
            class_weight="balanced",
            max_iter=5000,
            random_state=RANDOM_STATE
        )
    )
])

parameter_grid = {
    "classifier__C": [0.1, 0.5, 1.0, 2.0]
}

grid_search = GridSearchCV(
    estimator=svm_pipeline,
    param_grid=parameter_grid,
    scoring="f1_macro",
    cv=3,
    n_jobs=1,
    verbose=2,
    refit=True
)

start_time = time.time()

grid_search.fit(
    X_train,
    y_train
)

svm_tuning_time = time.time() - start_time

best_svm = grid_search.best_estimator_

print("\nBest SVM parameters:")
print(grid_search.best_params_)

print(
    "\nBest SVM cross-validation Macro F1:",
    round(grid_search.best_score_, 4)
)

# ==========================================
# 11. PREDICTIONS
# ==========================================

print("\nEvaluating models on the test set...")

svm_tuned_predictions = best_svm.predict(
    X_test
)

# ==========================================
# 12. EVALUATION FUNCTION
# ==========================================

def evaluate_model(name, actual, predicted):

    accuracy = accuracy_score(
        actual,
        predicted
    )

    macro_f1 = f1_score(
        actual,
        predicted,
        average="macro"
    )

    print("\n====================================")
    print(name)
    print("====================================")

    print("Accuracy:", round(accuracy, 4))
    print("Macro F1:", round(macro_f1, 4))

    print("\nClassification Report:")

    print(
        classification_report(
            actual,
            predicted,
            labels=LABELS,
            zero_division=0
        )
    )

    return accuracy, macro_f1


# ==========================================
# 13. EVALUATE ALL MODELS
# ==========================================

logistic_accuracy, logistic_f1 = evaluate_model(
    "BALANCED LOGISTIC REGRESSION",
    y_test,
    logistic_predictions
)

svm_accuracy, svm_f1 = evaluate_model(
    "LINEAR SVM BASELINE",
    y_test,
    svm_baseline_predictions
)

tuned_svm_accuracy, tuned_svm_f1 = evaluate_model(
    "TUNED LINEAR SVM",
    y_test,
    svm_tuned_predictions
)

# ==========================================
# 14. MODEL COMPARISON
# ==========================================

comparison = pd.DataFrame({
    "Model": [
        "Balanced Logistic Regression",
        "Linear SVM Baseline",
        "Tuned Linear SVM"
    ],
    "Accuracy": [
        logistic_accuracy,
        svm_accuracy,
        tuned_svm_accuracy
    ],
    "Macro F1": [
        logistic_f1,
        svm_f1,
        tuned_svm_f1
    ],
    "Training Time (seconds)": [
        round(logistic_time, 2),
        round(svm_baseline_time, 2),
        round(svm_tuning_time, 2)
    ]
})

print("\n========== FINAL MODEL COMPARISON ==========")

print(
    comparison.to_string(index=False)
)

# ==========================================
# 15. CONFUSION MATRIX FOR TUNED SVM
# ==========================================

cm = confusion_matrix(
    y_test,
    svm_tuned_predictions,
    labels=LABELS
)

print("\nTuned Linear SVM Confusion Matrix:")

print(cm)

matrix_display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=LABELS
)

matrix_display.plot(
    cmap="Blues",
    values_format="d"
)

plt.title("Tuned Linear SVM - Confusion Matrix")

plt.tight_layout()

plt.savefig(
    BASE_DIR / "svm_confusion_matrix.png",
    dpi=150
)

plt.show()

# ==========================================
# 16. SAVE COMPARISON RESULTS
# ==========================================

comparison.to_csv(
    BASE_DIR / "model_comparison.csv",
    index=False
)

print("\nComparison saved to model_comparison.csv")

print("\nALGORITHM COMPARISON COMPLETED!")
