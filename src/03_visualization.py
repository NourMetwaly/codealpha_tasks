# ==============================
# 03_visualization.py
# Professional Data Visualization
# ==============================

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from collections import Counter
import warnings
warnings.filterwarnings("ignore")

plt.style.use("seaborn-v0_8-whitegrid")
sns.set_palette("husl")
plt.rcParams["figure.dpi"] = 120
plt.rcParams["font.size"] = 11
plt.rcParams["axes.titlesize"] = 14
plt.rcParams["axes.labelsize"] = 12

PROCESSED_DIR = Path("data/processed")
FIGURES_DIR = Path("outputs/figures")
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def load_cleaned_data():
    path = PROCESSED_DIR / "quotes_cleaned.csv"
    if not path.exists():
        raise FileNotFoundError("Run 02_eda.py first to generate cleaned data.")
    return pd.read_csv(path)


def create_visualizations(df: pd.DataFrame):
    print("Creating professional visualizations...")
    
    # 1. Top Authors
    plt.figure(figsize=(12, 7))
    top_authors = df["author"].value_counts().head(12)
    ax = sns.barplot(x=top_authors.values, y=top_authors.index, palette="viridis")
    plt.title("Top 12 Authors by Number of Quotes", fontweight="bold", pad=15)
    plt.xlabel("Number of Quotes")
    plt.ylabel("")
    for i, v in enumerate(top_authors.values):
        ax.text(v + 0.3, i, str(v), va="center")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "01_top_authors.png", bbox_inches="tight", dpi=150)
    plt.close()
    
    # 2. Distribution of Quote Length
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    sns.histplot(df["quote_length"], bins=25, kde=True, ax=axes[0], color="#3498db")
    axes[0].set_title("Distribution of Quote Length (Characters)")
    axes[0].set_xlabel("Number of Characters")
    
    sns.boxplot(y=df["quote_length"], ax=axes[1], color="#e74c3c")
    axes[1].set_title("Boxplot of Quote Length")
    axes[1].set_ylabel("Characters")
    
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "02_quote_length_distribution.png", bbox_inches="tight", dpi=150)
    plt.close()
    
    # 3. Top Tags
    all_tags = []
    for tags in df["tags"].dropna():
        all_tags.extend([t.strip() for t in str(tags).split(",") if t.strip()])
    
    top_tags = dict(Counter(all_tags).most_common(12))
    
    plt.figure(figsize=(12, 7))
    sns.barplot(x=list(top_tags.values()), y=list(top_tags.keys()), palette="magma")
    plt.title("Top 12 Most Frequent Tags", fontweight="bold", pad=15)
    plt.xlabel("Frequency")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "03_top_tags.png", bbox_inches="tight", dpi=150)
    plt.close()
    
    # 4. Word Count vs Quote Length
    plt.figure(figsize=(10, 6))
    sns.scatterplot(data=df, x="word_count", y="quote_length", alpha=0.6, s=60)
    plt.title("Word Count vs Quote Length", fontweight="bold")
    plt.xlabel("Word Count")
    plt.ylabel("Character Length")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "04_word_vs_length.png", bbox_inches="tight", dpi=150)
    plt.close()
    
    # 5. Average Length by Top Authors
    top5 = df["author"].value_counts().head(5).index
    df_top = df[df["author"].isin(top5)]
    
    plt.figure(figsize=(11, 6))
    sns.boxplot(data=df_top, x="author", y="quote_length", palette="Set2")
    plt.title("Quote Length Distribution by Top 5 Authors", fontweight="bold")
    plt.xticks(rotation=20)
    plt.ylabel("Characters")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "05_length_by_author.png", bbox_inches="tight", dpi=150)
    plt.close()
    
    print(f"\n✅ All figures saved in: {FIGURES_DIR}")


def main():
    df = load_cleaned_data()
    create_visualizations(df)
    print("✅ Visualization completed successfully!")


if __name__ == "__main__":
    main()
