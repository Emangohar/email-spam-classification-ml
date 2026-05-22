"""
Email Spam Classification System - Streamlit Web App
======================================================
Interactive web interface to classify messages as Spam or Not Spam (Ham).
Run with: streamlit run app.py
"""

import os

import joblib
import streamlit as st

from spam_classifier import preprocess_text

# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Email Spam Classifier",
    page_icon="📧",
    layout="centered",
    initial_sidebar_state="expanded",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "spam_model.pkl")
VECTORIZER_PATH = os.path.join(BASE_DIR, "models", "tfidf_vectorizer.pkl")


@st.cache_resource
def load_model():
    """
    Load the trained model and TF-IDF vectorizer from disk.
    Cached so the app starts faster on repeat visits.
    """
    if not os.path.exists(MODEL_PATH) or not os.path.exists(VECTORIZER_PATH):
        return None, None
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    return model, vectorizer


def predict_message(message: str, model, vectorizer) -> tuple:
    """
    Classify a single message.

    Returns:
        tuple: (label, confidence_percentage)
    """
    cleaned = preprocess_text(message)
    features = vectorizer.transform([cleaned])
    prediction = model.predict(features)[0]
    probabilities = model.predict_proba(features)[0]
    confidence = max(probabilities) * 100
    return prediction, confidence


def main():
    # Custom styling for a clean, modern look
    st.markdown(
        """
        <style>
        .main-header {
            font-size: 2.2rem;
            font-weight: 700;
            color: #1E3A5F;
            text-align: center;
            margin-bottom: 0.25rem;
        }
        .sub-header {
            font-size: 1rem;
            color: #5A6B7D;
            text-align: center;
            margin-bottom: 2rem;
        }
        .result-spam {
            background: linear-gradient(135deg, #ff6b6b22, #ee5a5a44);
            border-left: 5px solid #e74c3c;
            padding: 1.25rem;
            border-radius: 8px;
            margin: 1rem 0;
        }
        .result-ham {
            background: linear-gradient(135deg, #51cf6622, #40c05744);
            border-left: 5px solid #2ecc71;
            padding: 1.25rem;
            border-radius: 8px;
            margin: 1rem 0;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<p class="main-header">📧 Email Spam Classification System</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="sub-header">Enter a message below to check if it is Spam or Not Spam (Ham)</p>',
        unsafe_allow_html=True,
    )

    # Sidebar with project info
    with st.sidebar:
        st.header("About")
        st.write(
            "This app uses **Multinomial Naive Bayes** with **TF-IDF** features "
            "trained on the SMS Spam Collection dataset."
        )
        st.divider()
        st.subheader("How to use")
        st.markdown(
            """
            1. Paste or type your message
            2. Click **Classify Message**
            3. View the prediction and confidence
            """
        )
        st.divider()
        st.caption("Built with Python, Scikit-learn, NLTK & Streamlit")

    model, vectorizer = load_model()

    if model is None or vectorizer is None:
        st.error(
            "Model files not found. Please train the model first by running:\n\n"
            "```\npython spam_classifier.py\n```"
        )
        st.stop()

    # Example messages for quick testing
    with st.expander("Try sample messages"):
        sample_col1, sample_col2 = st.columns(2)
        with sample_col1:
            if st.button("Load spam example", use_container_width=True):
                st.session_state["user_message"] = (
                    "WINNER!! You have been selected to receive a £1000 cash prize! Call now!"
                )
        with sample_col2:
            if st.button("Load ham example", use_container_width=True):
                st.session_state["user_message"] = (
                    "Hey, are we still meeting for lunch tomorrow at noon?"
                )

    if "user_message" not in st.session_state:
        st.session_state["user_message"] = ""

    user_message = st.text_area(
        "Your message",
        height=150,
        placeholder="Type or paste an email/SMS message here...",
        help="Enter any text message you want to classify.",
        key="user_message",
    )

    col1, col2, col3 = st.columns([1, 1, 1])
    with col2:
        classify_btn = st.button("🔍 Classify Message", use_container_width=True, type="primary")

    if classify_btn:
        if not user_message or not user_message.strip():
            st.warning("Please enter a message before classifying.")
        else:
            with st.spinner("Analyzing message..."):
                prediction, confidence = predict_message(user_message, model, vectorizer)

            if prediction == "spam":
                st.markdown(
                    f"""
                    <div class="result-spam">
                    <h3>🚨 SPAM DETECTED</h3>
                    <p>This message is classified as <strong>Spam</strong>.</p>
                    <p>Confidence: <strong>{confidence:.1f}%</strong></p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.error(f"Classification: **SPAM** ({confidence:.1f}% confidence)")
            else:
                st.markdown(
                    f"""
                    <div class="result-ham">
                    <h3>✅ NOT SPAM (HAM)</h3>
                    <p>This message appears to be <strong>legitimate</strong>.</p>
                    <p>Confidence: <strong>{confidence:.1f}%</strong></p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.success(f"Classification: **NOT SPAM (HAM)** ({confidence:.1f}% confidence)")

            # Show preprocessed preview for learning
            with st.expander("View preprocessed text (for learning)"):
                st.code(preprocess_text(user_message), language=None)

    st.divider()
    st.caption("Email Spam Classification System | Machine Learning Project")


if __name__ == "__main__":
    main()
