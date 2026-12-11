
import re
from pathlib import Path

import joblib
import nltk
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from nltk.corpus import stopwords


# =====================================================
# 1. PROJECT CONFIGURATION
# =====================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_FILE = BASE_DIR / "data" / "Reviews.csv"

MODEL_FILE = BASE_DIR / "final_sentiment_pipeline.pkl"

LABELS = ["Negative", "Neutral", "Positive"]


# =====================================================
# 2. STREAMLIT PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Customer Review Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =====================================================
# 3. LOAD NLTK STOPWORDS
# =====================================================

@st.cache_resource
def load_stopwords():

    nltk.download("stopwords", quiet=True)

    words = set(stopwords.words("english"))

    # Preserve important negation words
    words -= {"not", "no", "nor", "never"}

    return words


STOP_WORDS = load_stopwords()


# =====================================================
# 4. TEXT PREPROCESSING
# Must match final_model.py
# =====================================================

def clean_text(text):

    text = str(text).lower()

    # Remove HTML tags
    text = re.sub(r"<.*?>", " ", text)

    # Remove URLs
    text = re.sub(
        r"http\S+|www\S+",
        " ",
        text
    )

    # Keep English letters and spaces
    text = re.sub(
        r"[^a-z\s]",
        " ",
        text
    )

    # Remove extra spaces
    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    words = text.split()

    # Remove stopwords
    words = [
        word for word in words
        if word not in STOP_WORDS
    ]

    return " ".join(words)


# =====================================================
# 5. LOAD TRAINED MODEL
# =====================================================

@st.cache_resource
def load_model():

    if not MODEL_FILE.exists():
        return None

    return joblib.load(MODEL_FILE)


# =====================================================
# 6. LOAD DATASET
# =====================================================

@st.cache_data
def load_data():

    data = pd.read_csv(
        DATA_FILE,
        nrows=10000
    )

    data["Text"] = data["Text"].fillna("")

    data["Score"] = pd.to_numeric(
        data["Score"],
        errors="coerce"
    )

    data = data.dropna(
        subset=["Score"]
    )

    data = data[
        data["Score"].between(1, 5)
    ].copy()

    # Create sentiment labels from ratings
    data["Sentiment"] = data["Score"].apply(
        lambda score:
            "Negative" if score <= 2
            else "Neutral" if score == 3
            else "Positive"
    )

    # Calculate review length
    data["Review_Length"] = (
        data["Text"].str.len()
    )

    return data


# =====================================================
# 7. CHECK REQUIRED FILES
# =====================================================

st.title("📊 Customer Review Intelligence")

st.markdown(
    """
    Understand customer feedback through
    **Natural Language Processing and Machine Learning.**
    """
)

st.write(
    "Analyse customer reviews, identify sentiment "
    "and explore customer feedback patterns."
)

st.divider()


if not DATA_FILE.exists():

    st.error(
        "Reviews.csv not found. "
        "Please check the data folder."
    )

    st.stop()


if not MODEL_FILE.exists():

    st.error(
        "Final model not found. "
        "Please run `python final_model.py` first."
    )

    st.stop()


# Load application resources
try:

    data = load_data()

    model = load_model()

    if model is None:
        st.error("Unable to load the final model.")
        st.stop()

except Exception as error:

    st.error(
        f"An error occurred while loading resources: {error}"
    )

    st.stop()


# =====================================================
# 8. SIDEBAR NAVIGATION
# =====================================================

st.sidebar.title("📊 Customer Intelligence")

st.sidebar.caption(
    "NLP-powered customer feedback analysis"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Business Overview",
        "Sentiment Analysis",
        "Review Predictor",
        "About the Project"
    ]
)

st.sidebar.divider()

st.sidebar.caption(
    "Dataset: Amazon Fine Food Reviews"
)

st.sidebar.caption(
    "Model: Balanced Logistic Regression"
)


# =====================================================
# 9. BUSINESS OVERVIEW
# =====================================================

if page == "Business Overview":

    st.header("Business Overview")

    # Calculate business metrics
    total_reviews = len(data)

    average_rating = data["Score"].mean()

    positive_reviews = (
        data["Sentiment"] == "Positive"
    ).sum()

    negative_reviews = (
        data["Sentiment"] == "Negative"
    ).sum()

    neutral_reviews = (
        data["Sentiment"] == "Neutral"
    ).sum()

    # Display metric cards
    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Reviews",
        f"{total_reviews:,}"
    )

    col2.metric(
        "Average Rating",
        f"{average_rating:.2f} / 5"
    )

    col3.metric(
        "Positive Reviews",
        f"{positive_reviews:,}"
    )

    col4.metric(
        "Negative Reviews",
        f"{negative_reviews:,}"
    )

    st.divider()

    # ---------------------------------------------
    # SENTIMENT ANALYSIS
    # ---------------------------------------------

    st.header("Customer Sentiment Analysis")

    col1, col2 = st.columns(2)

    sentiment_counts = (
        data["Sentiment"]
        .value_counts()
        .reindex(LABELS, fill_value=0)
    )

    with col1:

        st.subheader("Sentiment Distribution")

        fig, ax = plt.subplots()

        sentiment_counts.plot(
            kind="bar",
            ax=ax
        )

        ax.set_xlabel("Sentiment")
        ax.set_ylabel("Number of Reviews")
        ax.tick_params(
            axis="x",
            rotation=0
        )

        st.pyplot(fig)

        plt.close(fig)

    with col2:

        st.subheader("Star Rating Distribution")

        rating_counts = (
            data["Score"]
            .value_counts()
            .sort_index()
        )

        fig, ax = plt.subplots()

        rating_counts.plot(
            kind="bar",
            ax=ax
        )

        ax.set_xlabel("Star Rating")
        ax.set_ylabel("Number of Reviews")
        ax.tick_params(
            axis="x",
            rotation=0
        )

        st.pyplot(fig)

        plt.close(fig)

    st.divider()

    # ---------------------------------------------
    # REVIEW LENGTH ANALYSIS
    # ---------------------------------------------

    st.subheader("Review Length Analysis")

    fig, ax = plt.subplots()

    ax.hist(
        data["Review_Length"],
        bins=30
    )

    ax.set_xlabel("Review Length (characters)")
    ax.set_ylabel("Number of Reviews")
    ax.set_title("Distribution of Review Lengths")

    st.pyplot(fig)

    plt.close(fig)

    st.divider()

    # ---------------------------------------------
    # SENTIMENT SUMMARY TABLE
    # ---------------------------------------------

    st.subheader("Sentiment Summary")

    summary = pd.DataFrame({
        "Sentiment": LABELS,

        "Number of Reviews": [
            int(sentiment_counts[label])
            for label in LABELS
        ],

        "Percentage": [
            round(
                sentiment_counts[label]
                / total_reviews * 100,
                2
            )
            for label in LABELS
        ]
    })

    st.dataframe(
        summary,
        use_container_width=True,
        hide_index=True
    )


# =====================================================
# 10. SENTIMENT ANALYSIS PAGE
# =====================================================

elif page == "Sentiment Analysis":

    st.header("Customer Sentiment Analysis")

    st.write(
        "Explore customer feedback by sentiment category."
    )

    sentiment_counts = (
        data["Sentiment"]
        .value_counts()
        .reindex(LABELS, fill_value=0)
    )

    st.subheader("Sentiment Distribution")

    st.bar_chart(sentiment_counts)

    st.divider()

    # Filter reviews
    selected_sentiment = st.selectbox(
        "Select sentiment category",
        LABELS
    )

    filtered_data = data[
        data["Sentiment"] == selected_sentiment
    ]

    st.write(
        f"Showing {len(filtered_data):,} "
        f"{selected_sentiment.lower()} reviews."
    )

    # Display reviews
    st.dataframe(
        filtered_data[
            ["Score", "Summary", "Text"]
        ],
        use_container_width=True,
        hide_index=True
    )

    # Download filtered reviews
    csv_data = filtered_data.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="Download filtered reviews",
        data=csv_data,
        file_name=f"{selected_sentiment.lower()}_reviews.csv",
        mime="text/csv"
    )


# =====================================================
# 11. REVIEW PREDICTOR
# =====================================================

elif page == "Review Predictor":

    st.header("🔍 Customer Review Predictor")

    st.write(
        """
        Enter a customer review below.

        Our trained Machine Learning model will
        predict whether the review expresses
        positive, neutral or negative sentiment.
        """
    )

    review = st.text_area(
        "Enter customer review",
        placeholder=(
            "Example: The product quality is excellent "
            "and delivery was very fast."
        ),
        height=150
    )

    analyse_button = st.button(
        "Analyse Review",
        type="primary"
    )

    if analyse_button:

        if not review.strip():

            st.warning(
                "Please enter a customer review first."
            )

        else:

            cleaned_review = clean_text(review)

            if not cleaned_review:

                st.warning(
                    "Please enter a review containing "
                    "readable English text."
                )

            else:

                # Predict sentiment
                prediction = model.predict(
                    [cleaned_review]
                )[0]

                # Get estimated probabilities
                probabilities = model.predict_proba(
                    [cleaned_review]
                )[0]

                classes = model.classes_

                # Display prediction
                st.divider()

                st.subheader("Prediction Result")

                if prediction == "Positive":

                    st.success(
                        f"Predicted Sentiment: {prediction} 😊"
                    )

                elif prediction == "Negative":

                    st.error(
                        f"Predicted Sentiment: {prediction} 😞"
                    )

                else:

                    st.info(
                        f"Predicted Sentiment: {prediction} 😐"
                    )

                # Probability table
                probability_data = pd.DataFrame({
                    "Sentiment": classes,
                    "Estimated Probability": probabilities
                })

                probability_data = (
                    probability_data.sort_values(
                        "Estimated Probability",
                        ascending=False
                    )
                )

                st.subheader(
                    "Estimated Sentiment Probabilities"
                )

                st.bar_chart(
                    probability_data.set_index(
                        "Sentiment"
                    )
                )

                # Display probability percentages
                for _, row in probability_data.iterrows():

                    st.write(
                        f"**{row['Sentiment']}:** "
                        f"{row['Estimated Probability'] * 100:.2f}%"
                    )

                st.caption(
                    "Probabilities are model estimates, "
                    "not guarantees of prediction correctness."
                )


# =====================================================
# 12. ABOUT THE PROJECT
# =====================================================

elif page == "About the Project":

    st.header("About Customer Review Intelligence")

    st.write(
        """
        Customer Review Intelligence is a Machine Learning
        and Natural Language Processing project designed
        to analyse customer feedback.

        ### Technology Stack

        - Python
        - Pandas
        - NumPy
        - NLTK
        - Scikit-learn
        - TF-IDF
        - Logistic Regression
        - Streamlit
        - Matplotlib

        ### Machine Learning Workflow

        1. Data collection
        2. Data exploration
        3. Text preprocessing
        4. Sentiment classification
        5. TF-IDF feature extraction
        6. Model training
        7. Model evaluation
        8. Interactive prediction

        ### Sentiment Categories

        - Negative: Ratings 1 and 2
        - Neutral: Rating 3
        - Positive: Ratings 4 and 5

        ### Final Model

        Balanced Logistic Regression with TF-IDF features.
        """
    )

    st.divider()

    st.subheader("Model Performance")

    col1, col2 = st.columns(2)

    col1.metric(
        "Test Accuracy",
        "81.8%"
    )

    col2.metric(
        "Test Macro F1",
        "0.665"
    )

    st.warning(
        """
        Important limitation:

        Sentiment categories are derived from star ratings.
        They are proxy labels rather than independently
        human-annotated sentiment labels.

        This experiment uses the first 10,000 rows of the
        Amazon Fine Food Reviews dataset.
        """
    )


# =====================================================
# 13. FOOTER
# =====================================================

st.divider()

st.caption(
    "Customer Review Intelligence | "
    "NLP & Machine Learning Portfolio Project"
)
