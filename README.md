# Email Spam Classification System

A complete Python machine learning project that classifies emails and SMS messages as **Spam** or **Not Spam (Ham)**. The system uses text preprocessing, TF-IDF feature extraction, and a Multinomial Naive Bayes classifier, with an interactive Streamlit web interface for real-time predictions.

---

## Project Overview

Spam messages are unwanted, often fraudulent communications. This project builds an automated classifier trained on the **Kaggle SMS Spam Collection Dataset** (UCI Machine Learning Repository mirror). The pipeline:

1. Downloads and loads the dataset
2. Preprocesses text (lowercase, regex cleaning, stopword removal via NLTK)
3. Converts text to numerical features using **TF-IDF**
4. Trains a **Multinomial Naive Bayes** model
5. Evaluates with accuracy, classification report, and confusion matrix
6. Serves predictions through a **Streamlit** web app

Typical accuracy on this dataset is **95%+**.

---

## Technologies Used

| Technology | Purpose |
|------------|---------|
| Python | Core language |
| Pandas | Data loading and manipulation |
| NumPy | Numerical operations |
| Scikit-learn | TF-IDF, train/test split, Naive Bayes, metrics |
| NLTK | Tokenization and stopword removal |
| Streamlit | Web interface |
| Joblib | Model persistence |

---

## Folder Structure

```
Email-Spam-Classifier/
│
├── data/                    # Dataset (auto-downloaded)
│   └── SMSSpamCollection
│
├── models/                  # Saved model artifacts (after training)
│   ├── spam_model.pkl
│   └── tfidf_vectorizer.pkl
│
├── spam_classifier.py       # Training & evaluation script
├── app.py                   # Streamlit web application
├── requirements.txt         # Python dependencies
└── README.md                # Project documentation
```

---

## Installation Steps

### Prerequisites

- Python 3.9 or higher
- VS Code (recommended)
- Internet connection (for dataset download and NLTK data)

### 1. Clone or open the project

Open the `Email-Spam-Classifier` folder in VS Code.

### 2. Create a virtual environment (recommended)

**Windows (PowerShell):**

```bash
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

---

## How to Run the Project

### Step 1: Train the model

From the project root directory:

```bash
python spam_classifier.py
```

This will:

- Download NLTK resources
- Download the SMS Spam Collection dataset into `data/`
- Preprocess all messages
- Train the classifier and print metrics
- Save model files to `models/`

### Step 2: Launch the Streamlit app

```bash
streamlit run app.py
```

Your browser will open automatically (usually at `http://localhost:8501`).

### Step 3: Classify messages

1. Enter or paste a message in the text area
2. Click **Classify Message**
3. View whether the message is **Spam** or **Not Spam (Ham)** with a confidence score

---

## Expected Output

### Training (`spam_classifier.py`)

```
==================================================
  Email Spam Classification System - Training
==================================================
Dataset loaded: 5574 messages
Spam: 747 | Ham: 4827

Preprocessing messages (this may take a minute)...

Extracting TF-IDF features...
Training Multinomial Naive Bayes classifier...

==================================================
Accuracy Score: 96.xx%
==================================================

Classification Report:
              precision    recall  f1-score   support
         ham       0.98      0.99      0.98       966
        spam       0.92      0.87      0.89       149

Confusion Matrix:
[[958   8]
 [ 19 130]]

Training complete! Accuracy is 95%+ as expected.
Run the app with: streamlit run app.py
```

### Web App (`app.py`)

- Clean header and sidebar with instructions
- Text input for any message
- Green result for **Ham (Not Spam)**
- Red result for **Spam**
- Confidence percentage displayed

---

## Dataset

**SMS Spam Collection Dataset** (same as on Kaggle):

- Source: UCI Machine Learning Repository
- Format: Tab-separated — `label` (ham/spam) and `message`
- Size: 5,574 labeled messages

The training script downloads the dataset automatically. You can also place `SMSSpamCollection` manually in the `data/` folder from [Kaggle](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset).

---

## Troubleshooting

| Issue | Solution |
|-------|----------|
| `Model files not found` in app | Run `python spam_classifier.py` first |
| NLTK errors | Script auto-downloads `punkt` and `stopwords` |
| Low accuracy | Ensure full dataset downloaded; re-run training |
| Streamlit not found | Run `pip install streamlit` |

---

## Author Notes

This project is designed for beginners learning machine learning with Python. Code includes comments explaining each major step. No cloud deployment is required — everything runs locally in VS Code.

---

## License

Educational use. Dataset courtesy of UCI / Kaggle SMS Spam Collection contributors.
