# ==============================
# 04_sentiment.py
# Professional Sentiment Analysis
# Includes: TextBlob + VADER + Machine Learning (TF-IDF + Logistic Regression)
# ==============================

import pandas as pd
import numpy as np
from pathlib import Path
import logging
import re
import joblib
from collections import Counter

# Sentiment Libraries
from textblob import TextBlob
from nltk.sentiment.vader import SentimentIntensityAnalyzer
import nltk

# Machine Learning
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.pipeline import Pipeline

import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

# Download required NLTK data
try:
    nltk.data.find('sentiment/vader_lexicon.zip')
except LookupError:
    nltk.download('vader_lexicon', quiet=True)

# Paths
PROCESSED_DIR = Path("data/processed")
OUTPUT_DIR = Path("outputs")
FIGURES_DIR = Path("outputs/figures")
MODELS_DIR = Path("outputs/models")
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# Initialize VADER
sia = SentimentIntensityAnalyzer()


def clean_text(text: str) -> str:
    """Basic text cleaning"""
    if pd.isna(text):
        return ""
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def get_textblob_sentiment(text: str) -> dict:
    """TextBlob polarity & subjectivity"""
    blob = TextBlob(str(text))
    polarity = blob.sentiment.polarity
    subjectivity = blob.sentiment.subjectivity
    
    if polarity > 0.15:
        label = "Positive"
    elif polarity < -0.15:
        label = "Negative"
    else:
        label = "Neutral"
    
    return {
        "tb_polarity": polarity,
        "tb_subjectivity": subjectivity,
        "tb_sentiment": label
    }


def get_vader_sentiment(text: str) -> dict:
    """VADER sentiment scores"""
    scores = sia.polarity_scores(str(text))
    compound = scores['compound']
    
    if compound >= 0.05:
        label = "Positive"
    elif compound <= -0.05:
        label = "Negative"
    else:
        label = "Neutral"
    
    return {
        "vader_neg": scores['neg'],
        "vader_neu": scores['neu'],
        "vader_pos": scores['pos'],
        "vader_compound": compound,
        "vader_sentiment": label
    }


def create_ml_labels(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create ground-truth labels using VADER compound score
    (for training a simple ML model)
    """
    def label_from_compound(c):
        if c >= 0.05:
            return "Positive"
        elif c <= -0.05:
            return "Negative"
        else:
            return "Neutral"
    
    df["ml_label"] = df["vader_compound"].apply(label_from_compound)
    return df


def train_ml_model(df: pd.DataFrame):
    """
    Train a simple but solid TF-IDF + Logistic Regression model
    """
    logger.info("Training Machine Learning Sentiment Model...")
    
    # Prepare data
    X = df["quote"].astype(str).apply(clean_text)
    y = df["ml_label"]
    
    # Remove empty texts
    mask = X.str.len() > 5
    X = X[mask]
    y = y[mask]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    
    # Pipeline
    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(
            max_features=3000,
            ngram_range=(1, 2),
            stop_words='english',
            min_df=2
        )),
        ('clf', LogisticRegression(
            max_iter=1000,
            class_weight='balanced',
            random_state=42,
            C=1.0
        ))
    ])
    
    pipeline.fit(X_train, y_train)
    
    # Evaluation
    y_pred = pipeline.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    
    print("\n" + "="*60)
    print("MACHINE LEARNING MODEL RESULTS")
    print("="*60)
    print(f"Accuracy: {acc:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, digits=3))
    
    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred, labels=["Positive", "Neutral", "Negative"])
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=["Positive", "Neutral", "Negative"],
                yticklabels=["Positive", "Neutral", "Negative"])
    plt.title("Confusion Matrix - ML Sentiment Model", fontweight="bold")
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "09_ml_confusion_matrix.png", dpi=150, bbox_inches="tight")
    plt.close()
    
    # Save model
    model_path = MODELS_DIR / "sentiment_ml_model.joblib"
    joblib.dump(pipeline, model_path)
    logger.info(f"ML Model saved to: {model_path}")
    
    # Add predictions to dataframe
    df["ml_prediction"] = pipeline.predict(df["quote"].astype(str).apply(clean_text))
    
    return df, pipeline, acc


def analyze_all_sentiments(df: pd.DataFrame) -> pd.DataFrame:
    """Run TextBlob + VADER on all quotes"""
    logger.info("Running TextBlob + VADER analysis...")
    
    tb_results = df["quote"].apply(get_textblob_sentiment).apply(pd.Series)
    vader_results = df["quote"].apply(get_vader_sentiment).apply(pd.Series)
    
    df = pd.concat([df, tb_results, vader_results], axis=1)
    return df


def compare_methods(df: pd.DataFrame):
    """Compare agreement between methods"""
    print("\n" + "="*60)
    print("COMPARISON BETWEEN METHODS")
    print("="*60)
    
    # Agreement rates
    tb_vader = (df["tb_sentiment"] == df["vader_sentiment"]).mean()
    tb_ml = (df["tb_sentiment"] == df["ml_prediction"]).mean()
    vader_ml = (df["vader_sentiment"] == df["ml_prediction"]).mean()
    
    print(f"TextBlob ↔ VADER agreement : {tb_vader:.2%}")
    print(f"TextBlob ↔ ML agreement    : {tb_ml:.2%}")
    print(f"VADER ↔ ML agreement       : {vader_ml:.2%}")
    
    print("\nSentiment Distribution Comparison:")
    comparison = pd.DataFrame({
        "TextBlob": df["tb_sentiment"].value_counts(),
        "VADER": df["vader_sentiment"].value_counts(),
        "ML Model": df["ml_prediction"].value_counts()
    }).fillna(0).astype(int)
    print(comparison)


def visualize_sentiment(df: pd.DataFrame):
    """Create professional sentiment visualizations"""
    
    # 1. Side-by-side distribution
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    
    order = ["Positive", "Neutral", "Negative"]
    colors = {"Positive": "#2ecc71", "Neutral": "#95a5a6", "Negative": "#e74c3c"}
    
    for ax, col, title in zip(axes, 
                               ["tb_sentiment", "vader_sentiment", "ml_prediction"],
                               ["TextBlob", "VADER", "ML Model"]):
        counts = df[col].value_counts().reindex(order).fillna(0)
        bars = ax.bar(order, counts.values, color=[colors[o] for o in order])
        ax.set_title(title, fontweight="bold")
        ax.set_ylabel("Count")
        for bar in bars:
            height = bar.get_height()
            ax.annotate(f'{int(height)}',
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3), textcoords="offset points",
                        ha='center', va='bottom', fontsize=10)
    
    plt.suptitle("Sentiment Distribution Comparison", fontsize=15, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "10_sentiment_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()
    
    # 2. VADER Compound Distribution
    plt.figure(figsize=(10, 5))
    sns.histplot(df["vader_compound"], bins=30, kde=True, color="#3498db")
    plt.axvline(0.05, color="green", linestyle="--", alpha=0.7, label="Positive threshold")
    plt.axvline(-0.05, color="red", linestyle="--", alpha=0.7, label="Negative threshold")
    plt.title("VADER Compound Score Distribution", fontweight="bold")
    plt.xlabel("Compound Score (-1 to +1)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "11_vader_compound.png", dpi=150, bbox_inches="tight")
    plt.close()
    
    # 3. Polarity vs Subjectivity (TextBlob)
    plt.figure(figsize=(9, 6))
    sns.scatterplot(data=df, x="tb_polarity", y="tb_subjectivity",
                    hue="tb_sentiment", palette=colors, alpha=0.7, s=60)
    plt.title("TextBlob: Subjectivity vs Polarity", fontweight="bold")
    plt.xlabel("Polarity")
    plt.ylabel("Subjectivity")
    plt.axvline(0, color="gray", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "12_polarity_subjectivity.png", dpi=150, bbox_inches="tight")
    plt.close()
    
    logger.info("Sentiment visualizations saved.")


def main():
    path = PROCESSED_DIR / "quotes_cleaned.csv"
    if not path.exists():
        raise FileNotFoundError("Run 02_eda.py first to generate cleaned data.")
    
    df = pd.read_csv(path)
    logger.info(f"Loaded {len(df)} records")
    
    # 1. TextBlob + VADER
    df = analyze_all_sentiments(df)
    
    # 2. Create labels + Train ML
    df = create_ml_labels(df)
    df, model, accuracy = train_ml_model(df)
    
    # 3. Compare methods
    compare_methods(df)
    
    # 4. Visualizations
    visualize_sentiment(df)
    
    # 5. Save final dataset
    final_path = PROCESSED_DIR / "quotes_final_sentiment.csv"
    df.to_csv(final_path, index=False, encoding="utf-8-sig")
    logger.info(f"Final dataset with all sentiments saved to: {final_path}")
    
    print("\n" + "="*60)
    print("SENTIMENT ANALYSIS COMPLETED SUCCESSFULLY")
    print("="*60)
    print(f"• TextBlob + VADER + ML Model applied")
    print(f"• ML Accuracy: {accuracy:.2%}")
    print(f"• Final file: {final_path}")
    print(f"• Model saved in: outputs/models/")


if __name__ == "__main__":
    main()
