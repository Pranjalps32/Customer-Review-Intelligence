# Customer Review Intelligence

An NLP and Machine Learning application that analyses customer reviews, identifies sentiment, and helps businesses understand customer feedback.

## Overview

Customer reviews contain valuable information about product quality, customer satisfaction, and areas that need improvement. However, manually analysing large volumes of reviews can be time-consuming.

**Customer Review Intelligence** uses Natural Language Processing (NLP) and Machine Learning to classify customer reviews into three sentiment categories:

- Positive
- Neutral
- Negative

The project also provides an interactive Streamlit dashboard where users can explore review distributions and analyse individual reviews.

## Key Features

- **Business Overview:** Total reviews, average rating, positive reviews, and negative reviews.
- **Sentiment Analysis:** Visualisation of customer sentiment distribution.
- **Rating Analysis:** Distribution of one-to-five-star ratings.
- **Review Prediction:** Enter a customer review and predict its sentiment.
- **Model Evaluation:** Evaluate model performance using accuracy, precision, recall, F1-score, and a confusion matrix.
- **Interactive Dashboard:** Explore insights through a Streamlit interface.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| Natural Language Processing | NLTK |
| Machine Learning | Scikit-learn |
| Feature Extraction | TF-IDF |
| Model | Logistic Regression |
| Visualisation | Matplotlib |
| Web Application | Streamlit |
| Model Persistence | Joblib / Pickle |

## Dataset

This project uses the **Amazon Fine Food Reviews** dataset from Kaggle.

Dataset: https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews

The initial implementation uses the first 10,000 rows of the dataset to keep development and experimentation manageable.

Important columns include:

- `Score`: Customer rating from 1 to 5.
- `Summary`: Short review heading.
- `Text`: Full customer review.

## Sentiment Classification

Sentiment labels are derived from customer star ratings:

| Rating | Sentiment |
|---|---|
| 1–2 stars | Negative |
| 3 stars | Neutral |
| 4–5 stars | Positive |

These are rating-derived proxy labels, not independently human-annotated sentiment labels.

## Machine Learning Workflow

1. Dataset loading and inspection
2. Exploratory Data Analysis
3. Missing-value and duplicate checks
4. Text preprocessing and cleaning
5. Sentiment label generation
6. Train-test splitting
7. TF-IDF feature extraction
8. Model training and comparison
9. Hyperparameter experimentation
10. Model evaluation
11. Model integration into Streamlit

## Model Performance

The current balanced Logistic Regression implementation achieved:

| Metric | Result |
|---|---:|
| Accuracy | 81.8% |
| Macro F1-score | 0.665 |

The model is evaluated across all three sentiment classes.

Macro F1 is particularly useful because the dataset has an imbalanced sentiment distribution.

### Important observations

- Positive reviews form the majority of the dataset.
- Negative reviews are less frequent.
- Neutral reviews are the smallest class.
- Class imbalance affects the model's ability to identify minority sentiment categories.

The project compares model performance beyond accuracy to better understand these differences.

## Project Structure

```text
customer-review-intelligence/
│
├── data/
│   ├── Reviews.csv
│   └── processed_reviews.csv
│
├── app.py
├── main.py
├── final_model.py
├── tune_svm_weights.py
│
├── final_sentiment_pipeline.pkl
├── sentiment_model.pkl
├── tfidf_vectorizer.pkl
│
├── model_comparison.csv
├── confusion_matrix.png
├── svm_confusion_matrix.png
│
├── requirements.txt
└── README.md
```

Some files may be generated during model training. The original dataset is not included in this repository unless its redistribution terms permit it.

## Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd customer-review-intelligence
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Download the dataset

Download `Reviews.csv` from the Kaggle dataset and place it inside the `data/` directory.

### 5. Run the Streamlit application

```bash
streamlit run app.py
```

## Future Improvements

- Improve neutral sentiment classification.
- Explore advanced NLP models such as BERT.
- Identify frequently occurring customer complaints and feedback themes.
- Add product-level sentiment comparisons.
- Expand evaluation to a larger, representative dataset.
- Explore aspect-based sentiment analysis.

## Limitations

- The current model is trained on a limited initial sample of 10,000 reviews.
- Sentiment labels are inferred from star ratings, which may not always represent the actual tone of the review.
- The dataset is imbalanced, particularly across sentiment categories.
- Model predictions should be treated as estimates rather than guaranteed interpretations of customer opinions.

## Project Objective

The objective is to explore how NLP and Machine Learning can transform unstructured customer feedback into useful insights that support better product and business decisions.

---

**Built with Python, NLP, Machine Learning, and Streamlit.**
