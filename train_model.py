"""
train_model.py
--------------
Trains the Smart Email Reply Generator model using TF-IDF vectorization
on the Hillary Clinton Email dataset and saves the model artifacts.
"""

import os
import re
import pickle
import logging
import numpy as np
import pandas as pd
import nltk

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# -------------------------------------------------------------------
# Setup logging
# -------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S"
)
log = logging.getLogger(__name__)

# -------------------------------------------------------------------
# Download required NLTK data
# -------------------------------------------------------------------
log.info("Downloading NLTK resources...")
for package in ["punkt", "stopwords", "wordnet", "omw-1.4", "punkt_tab"]:
    nltk.download(package, quiet=True)

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# -------------------------------------------------------------------
# Paths
# -------------------------------------------------------------------
DATASET_PATH = os.path.join("dataset", "HillaryClintonEmailReplyPairsWithContext.csv")
MODEL_DIR    = "model"
MODEL_PATH   = os.path.join(MODEL_DIR, "email_model.pkl")

# -------------------------------------------------------------------
# Text preprocessing
# -------------------------------------------------------------------
_stop_words  = set(stopwords.words("english"))
_lemmatizer  = WordNetLemmatizer()

def clean_text(text: str) -> str:
    """Lower-case, remove special chars, lemmatize, strip stopwords."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", " ", text)          # URLs
    text = re.sub(r"[^a-z\s]", " ", text)                # non-alpha
    text = re.sub(r"\s+", " ", text).strip()             # whitespace
    tokens = text.split()
    tokens = [_lemmatizer.lemmatize(t) for t in tokens if t not in _stop_words and len(t) > 2]
    return " ".join(tokens)

# -------------------------------------------------------------------
# Tone classification (rule-based)
# -------------------------------------------------------------------
_FORMAL_KEYWORDS  = ["please", "kindly", "sincerely", "regards", "appreciate",
                     "request", "inform", "pursuant", "accordingly", "therefore",
                     "would", "could", "shall", "hereby", "confirm"]
_BRIEF_THRESHOLD  = 25   # words
_CASUAL_KEYWORDS  = ["hey", "hi", "thanks", "ok", "yep", "sure", "great",
                     "cool", "yeah", "gonna", "wanna", "lol", "btw"]

def classify_tone(reply: str) -> str:
    """Classify reply tone: Formal | Brief | Casual."""
    if not isinstance(reply, str):
        return "Casual"
    lower = reply.lower()
    word_count = len(reply.split())

    formal_score  = sum(1 for kw in _FORMAL_KEYWORDS if kw in lower)
    casual_score  = sum(1 for kw in _CASUAL_KEYWORDS if kw in lower)

    if word_count <= _BRIEF_THRESHOLD and formal_score == 0:
        return "Brief"
    if formal_score > casual_score:
        return "Formal"
    return "Casual"

# -------------------------------------------------------------------
# Load & preprocess dataset
# -------------------------------------------------------------------
def load_dataset(path: str) -> pd.DataFrame:
    log.info(f"Loading dataset from: {path}")
    df = pd.read_csv(path, encoding="utf-8", on_bad_lines="skip")
    log.info(f"Raw rows loaded: {len(df)}")

    # Keep relevant columns; handle missing
    needed = ["EmailSend", "EmailReply", "SubjectSend", "SubjectReply", "From", "To", "Context"]
    for col in needed:
        if col not in df.columns:
            df[col] = ""
    df = df[needed].copy()

    # Drop rows with empty Send or Reply
    df.dropna(subset=["EmailSend", "EmailReply"], inplace=True)
    df = df[df["EmailSend"].str.strip() != ""]
    df = df[df["EmailReply"].str.strip() != ""]
    df.reset_index(drop=True, inplace=True)
    log.info(f"Clean rows after filtering: {len(df)}")

    # Combine email + subject + context for richer retrieval signal
    df["combined_send"] = (
        df["SubjectSend"].fillna("") + " " +
        df["Context"].fillna("") + " " +
        df["EmailSend"].fillna("")
    )

    # Pre-compute cleaned text for vectorization
    df["cleaned_send"]  = df["combined_send"].apply(clean_text)
    df["cleaned_reply"] = df["EmailReply"].apply(clean_text)

    # Classify tone of each reply
    df["tone"] = df["EmailReply"].apply(classify_tone)
    tone_dist  = df["tone"].value_counts().to_dict()
    log.info(f"Tone distribution: {tone_dist}")

    return df

# -------------------------------------------------------------------
# Train (fit) TF-IDF model
# -------------------------------------------------------------------
def train(df: pd.DataFrame):
    log.info("Fitting TF-IDF vectorizer ...")
    vectorizer = TfidfVectorizer(
        max_features=10_000,
        ngram_range=(1, 2),
        min_df=1,
        sublinear_tf=True
    )
    tfidf_matrix = vectorizer.fit_transform(df["cleaned_send"])
    log.info(f"TF-IDF matrix shape: {tfidf_matrix.shape}")
    return vectorizer, tfidf_matrix

# -------------------------------------------------------------------
# Save artefacts
# -------------------------------------------------------------------
def save_model(vectorizer, tfidf_matrix, df: pd.DataFrame, out_path: str):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    payload = {
        "vectorizer":   vectorizer,
        "tfidf_matrix": tfidf_matrix,
        "df":           df,
        "stats": {
            "total_pairs":     len(df),
            "unique_senders":  df["From"].nunique(),
            "tone_dist":       df["tone"].value_counts().to_dict(),
            "avg_reply_len":   round(df["EmailReply"].str.split().apply(len).mean(), 1),
            "avg_email_len":   round(df["EmailSend"].str.split().apply(len).mean(), 1),
        }
    }
    with open(out_path, "wb") as f:
        pickle.dump(payload, f)
    log.info(f"Model saved to: {out_path}  ({os.path.getsize(out_path) / 1024:.1f} KB)")

# -------------------------------------------------------------------
# Quick self-test
# -------------------------------------------------------------------
def self_test(vectorizer, tfidf_matrix, df: pd.DataFrame):
    log.info("Running self-test ...")
    sample     = df["EmailSend"].iloc[0]
    cleaned    = clean_text(sample)
    vec        = vectorizer.transform([cleaned])
    scores     = cosine_similarity(vec, tfidf_matrix).flatten()
    top_idx    = scores.argsort()[-3:][::-1]
    log.info(f"Test email: '{sample[:80]}...'")
    for rank, idx in enumerate(top_idx, 1):
        reply = df["EmailReply"].iloc[idx]
        log.info(f"  Rank {rank} (score={scores[idx]:.3f}): '{reply[:80]}'")

# -------------------------------------------------------------------
# Main
# -------------------------------------------------------------------
if __name__ == "__main__":
    df                        = load_dataset(DATASET_PATH)
    vectorizer, tfidf_matrix  = train(df)
    save_model(vectorizer, tfidf_matrix, df, MODEL_PATH)
    self_test(vectorizer, tfidf_matrix, df)
    log.info("Training complete! ✓")
