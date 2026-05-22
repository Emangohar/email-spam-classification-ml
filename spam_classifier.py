"""
Email Spam Classification System - Model Training Script
==========================================================
This script downloads the SMS Spam Collection dataset, preprocesses text,
trains a Multinomial Naive Bayes classifier with TF-IDF features, evaluates
the model, and saves the trained artifacts for the Streamlit app.
"""

import os
import re
import urllib.request
import zipfile

import joblib
import nltk
import pandas as pd
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

# ---------------------------------------------------------------------------
# Paths and constants
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")
DATA_FILE = os.path.join(DATA_DIR, "SMSSpamCollection")

# UCI mirror of the Kaggle SMS Spam Collection Dataset
DATASET_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00228/"
    "smsspamcollection.zip"
)


def download_nltk_resources() -> None:
    """Download required NLTK data packages (run once)."""
    for package in ("punkt", "punkt_tab", "stopwords"):
        nltk.download(package, quiet=True)


def download_dataset() -> str:
    """
    Download and extract the SMS Spam Collection dataset if not present.

    Returns:
        str: Path to the SMSSpamCollection file.
    """
    os.makedirs(DATA_DIR, exist_ok=True)

    if os.path.exists(DATA_FILE):
        print(f"Dataset already exists at: {DATA_FILE}")
        return DATA_FILE

    print("Downloading SMS Spam Collection dataset...")
    zip_path = os.path.join(DATA_DIR, "smsspamcollection.zip")

    urllib.request.urlretrieve(DATASET_URL, zip_path)

    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        zip_ref.extractall(DATA_DIR)

    os.remove(zip_path)
    print(f"Dataset saved to: {DATA_FILE}")
    return DATA_FILE


def load_data(file_path: str) -> pd.DataFrame:
    """
    Load the tab-separated SMS dataset into a pandas DataFrame.

    Columns:
        - label: 'ham' (not spam) or 'spam'
        - message: raw SMS/email text
    """
    df = pd.read_csv(
        file_path,
        sep="\t",
        header=None,
        names=["label", "message"],
        encoding="utf-8",
    )
    print(f"\nDataset loaded: {len(df)} messages")
    print(f"Spam: {(df['label'] == 'spam').sum()} | Ham: {(df['label'] == 'ham').sum()}")
    return df


def preprocess_text(text: str) -> str:
    """
    Clean and normalize a single message for machine learning.

    Steps:
        1. Convert to lowercase
        2. Remove special characters (keep letters and spaces)
        3. Tokenize with NLTK
        4. Remove English stopwords
        5. Join tokens back into a single string
    """
    # Step 1: lowercase
    text = str(text).lower()

    # Step 2: remove special characters using regex (keep a-z and spaces)
    text = re.sub(r"[^a-z\s]", " ", text)

    # Step 3: tokenize
    tokens = word_tokenize(text)

    # Step 4: remove stopwords and very short tokens
    stop_words = set(stopwords.words("english"))
    tokens = [word for word in tokens if word not in stop_words and len(word) > 1]

    # Step 5: return cleaned text as a single string for TF-IDF
    return " ".join(tokens)


def preprocess_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Apply preprocessing to every message in the dataset."""
    print("\nPreprocessing messages (this may take a minute)...")
    df = df.copy()
    df["clean_message"] = df["message"].apply(preprocess_text)
    return df


def train_and_evaluate(df: pd.DataFrame) -> tuple:
    """
    Build TF-IDF features, train Multinomial Naive Bayes, and evaluate.

    Returns:
        tuple: (trained_model, tfidf_vectorizer, accuracy)
    """
    X = df["clean_message"]
    y = df["label"]

    # Split data: 80% train, 20% test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # TF-IDF feature extraction
    print("\nExtracting TF-IDF features...")
    tfidf = TfidfVectorizer(max_features=5000)
    X_train_tfidf = tfidf.fit_transform(X_train)
    X_test_tfidf = tfidf.transform(X_test)

    # Train Multinomial Naive Bayes
    print("Training Multinomial Naive Bayes classifier...")
    model = MultinomialNB()
    model.fit(X_train_tfidf, y_train)

    # Predictions on test set
    y_pred = model.predict(X_test_tfidf)

    # Evaluation metrics
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\n{'=' * 50}")
    print(f"Accuracy Score: {accuracy * 100:.2f}%")
    print(f"{'=' * 50}")

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["ham", "spam"]))

    print("Confusion Matrix:")
    cm = confusion_matrix(y_test, y_pred, labels=["ham", "spam"])
    print(cm)
    print("  Rows = Actual | Columns = Predicted [ham, spam]")

    return model, tfidf, accuracy


def save_artifacts(model, tfidf) -> None:
    """Save trained model and vectorizer for use in the Streamlit app."""
    os.makedirs(MODELS_DIR, exist_ok=True)
    model_path = os.path.join(MODELS_DIR, "spam_model.pkl")
    vectorizer_path = os.path.join(MODELS_DIR, "tfidf_vectorizer.pkl")

    joblib.dump(model, model_path)
    joblib.dump(tfidf, vectorizer_path)

    print(f"\nModel saved to: {model_path}")
    print(f"Vectorizer saved to: {vectorizer_path}")


def main() -> None:
    """Run the full training pipeline."""
    print("=" * 50)
    print("  Email Spam Classification System - Training")
    print("=" * 50)

    download_nltk_resources()
    dataset_path = download_dataset()
    df = load_data(dataset_path)
    df = preprocess_dataframe(df)

    model, tfidf, accuracy = train_and_evaluate(df)
    save_artifacts(model, tfidf)

    print("\n" + "=" * 50)
    if accuracy >= 0.95:
        print("Training complete! Accuracy is 95%+ as expected.")
    else:
        print(f"Training complete. Accuracy: {accuracy * 100:.2f}%")
    print("Run the app with: streamlit run app.py")
    print("=" * 50)


if __name__ == "__main__":
    main()
