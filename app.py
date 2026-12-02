
import streamlit as st
import pandas as pd

from pathlib import Path
from io import StringIO

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


# Page settings
st.set_page_config(
    page_title="HelpDesk AI",
    page_icon="💻",
    layout="centered"
)

# App title
st.title("HelpDesk AI")

st.write(
    "HelpDesk AI is a beginner AI tool that reads support requests "
    "and predicts whether they belong to Technology, Billing, "
    "or Account Access."
)

st.divider()


# Load the existing CSV file
CSV_PATH = Path(__file__).parent / "tickets.csv"


@st.cache_data
def load_data(csv_contents):
    df = pd.read_csv(StringIO(csv_contents))

    # Check required columns
    if not {"request", "category"}.issubset(df.columns):
        raise ValueError(
            "Your CSV must contain request and category columns."
        )

    df = df[["request", "category"]].copy()

    # Check for missing or blank values
    if df.isnull().any().any():
        raise ValueError(
            "The CSV contains missing values. Please fix the data."
        )

    for column in ["request", "category"]:
        df[column] = df[column].astype(str).str.strip()

        if (df[column] == "").any():
            raise ValueError(
                "The CSV contains blank values. Please fix the data."
            )

    # Check exact dataset size
    if len(df) != 90:
        raise ValueError(
            "The dataset must contain exactly 90 requests."
        )

    # Check category counts
    expected_counts = {
        "Technology": 30,
        "Billing": 30,
        "Account Access": 30
    }

    actual_counts = df["category"].value_counts().to_dict()

    if actual_counts != expected_counts:
        raise ValueError(
            "The dataset must have exactly 30 Technology, "
            "30 Billing, and 30 Account Access requests."
        )

    return df


# Train and evaluate the AI model
@st.cache_data
def train_model(csv_contents):

    df = load_data(csv_contents)

    X = df["request"]
    y = df["category"]

    # Split into 80% training and 20% testing
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    # Build the AI pipeline
    model = Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("classifier", LogisticRegression(max_iter=1000))
    ])

    # Train using training data only
    model.fit(X_train, y_train)

    # Evaluate using testing data
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    return model, accuracy, len(X_test)


# Read CSV and handle errors
try:
    if not CSV_PATH.exists():
        st.error(
            "Could not find tickets.csv. "
            "Place tickets.csv in the same folder as app.py."
        )
        st.stop()

    csv_contents = CSV_PATH.read_text(encoding="utf-8-sig")

    df = load_data(csv_contents)

    model, accuracy, test_examples = train_model(csv_contents)

except (ValueError, pd.errors.ParserError, UnicodeError) as error:
    st.error(f"Dataset error: {error}")
    st.stop()

except Exception as error:
    st.error(f"Something went wrong while loading the dataset: {error}")
    st.stop()


# Dataset information
st.header("Dataset Information")

counts = df["category"].value_counts()

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Technology", counts["Technology"])

with col2:
    st.metric("Billing", counts["Billing"])

with col3:
    st.metric("Account Access", counts["Account Access"])

st.divider()


# Model performance
st.header("AI Model Performance")

col1, col2 = st.columns(2)

with col1:
    st.metric("Test Accuracy", f"{accuracy:.1%}")

with col2:
    st.metric("Test Examples", test_examples)

st.caption(
    "Accuracy measures performance on fictional test data. "
    "It does not measure confidence in an individual prediction."
)

st.divider()


# Request classification
st.header("Classify a Support Request")

st.write(
    "Enter a support request below. The AI will predict "
    "which department should handle it."
)

request = st.text_area(
    "Enter your support request:",
    height=150,
    placeholder="Example: My computer keeps freezing when I open programs."
)

if st.button("Classify Request", type="primary", use_container_width=True):

    if not request.strip():
        st.warning("Please enter a support request first.")

    else:
        prediction = model.predict([request.strip()])[0]

        st.subheader("Predicted Category")

        if prediction == "Technology":
            st.success("💻 Technology")

        elif prediction == "Billing":
            st.success("💳 Billing")

        elif prediction == "Account Access":
            st.success("🔐 Account Access")


st.divider()


# Example requests
st.header("Example Requests")

st.write("Try entering one of these requests:")

st.markdown("""
- **Technology:** My laptop keeps crashing when I open programs.
- **Billing:** I was charged twice for my monthly subscription.
- **Account Access:** I forgot my password and cannot sign in.
""")


st.divider()


# How it works
st.header("How It Works")

st.markdown("""
1. **Training Data:** The AI reads 90 fictional support requests.

2. **Data Split:** 80% is used for training and 20% is used for testing.

3. **TF-IDF:** Turns request words into numbers the AI can understand.

4. **Logistic Regression:** Learns patterns and predicts a category.

5. **Prediction:** The app displays the predicted support department.
""")


st.divider()


# Classroom disclaimer
st.info(
    "Classroom prototype trained on fictional examples. "
    "Predictions may be incorrect. "
    "Unrelated requests may still receive a category."
)
