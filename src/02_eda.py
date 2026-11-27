# ==============================
# 02_eda.py
# Professional Exploratory Data Analysis
# ==============================

import pandas as pd
import numpy as np
from pathlib import Path
import logging
from collections import Counter
import re

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def load_latest_raw_data():
    """Load the most recent raw file (or the stable latest)"""
    stable = RAW_DIR / "quotes_raw_latest.csv"
    if stable.exists():
        logger.info(f"Loading stable file: {stable.name}")
        return pd.read_csv(stable)
    
    files = list(RAW_DIR.glob("quotes_raw_*.csv"))
    if not files:
        raise FileNotFoundError("No raw data found. Run 01_scraping.py first.")
    latest = max(files, key=lambda x: x.stat().st_mtime)
    logger.info(f"Loading: {latest.name}")
    return pd.read_csv(latest)


def clean_text(text):
    if pd.isna(text):
        return ""
    text = str(text)
    text = re.sub(r'[“”"]', '"', text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def perform_eda(df: pd.DataFrame) -> pd.DataFrame:
    logger.info("="*60)
    logger.info("STARTING PROFESSIONAL EDA")
    logger.info("="*60)
    
    print("\n1. Shape of data:", df.shape)
    print("\n2. Columns:", df.columns.tolist())
    print("\n3. Data Types:\n", df.dtypes)
    print("\n4. Missing Values:\n", df.isnull().sum())
    
    # Cleaning
    df["quote"] = df["quote"].apply(clean_text)
    df["author"] = df["author"].str.strip()
    df["tags"] = df["tags"].fillna("")
    
    # Feature Engineering
    df["quote_length"] = df["quote"].str.len()
    df["word_count"] = df["quote"].str.split().str.len()
    df["num_tags"] = df["tags"].apply(lambda x: len([t for t in str(x).split(",") if t.strip()]))
    
    print("\n5. Descriptive Statistics (Numerical):")
    print(df[["quote_length", "word_count", "num_tags"]].describe().round(2))
    
    print("\n6. Top 10 Authors:")
    print(df["author"].value_counts().head(10))
    
    print("\n7. Most Frequent Tags:")
    all_tags = []
    for tags in df["tags"]:
        all_tags.extend([t.strip() for t in str(tags).split(",") if t.strip()])
    print(Counter(all_tags).most_common(15))
    
    # Outlier detection
    Q1 = df["quote_length"].quantile(0.25)
    Q3 = df["quote_length"].quantile(0.75)
    IQR = Q3 - Q1
    outliers = df[(df["quote_length"] < Q1 - 1.5*IQR) | (df["quote_length"] > Q3 + 1.5*IQR)]
    print(f"\n8. Number of outliers in quote_length: {len(outliers)}")
    
    # Save cleaned data
    output_path = PROCESSED_DIR / "quotes_cleaned.csv"
    df.to_csv(output_path, index=False, encoding="utf-8-sig")
    logger.info(f"Cleaned data saved to: {output_path}")
    
    return df


def main():
    df = load_latest_raw_data()
    df_clean = perform_eda(df)
    print("\n✅ EDA completed successfully!")


if __name__ == "__main__":
    main()
