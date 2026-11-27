# 📊 Professional Text Analytics Pipeline

**End-to-End Project**: Web Scraping → Exploratory Data Analysis → Data Visualization → Advanced Sentiment Analysis → Interactive Dashboard

---

## 🎯 Project Overview

This is a complete, production-style text analytics project that demonstrates the full data science lifecycle:

| Stage | Description | Technology |
|-------|-------------|------------|
| **1. Web Scraping** | Multi-page scraping with rate limiting, logging & error handling | `requests` + `BeautifulSoup` |
| **2. EDA** | Data cleaning, feature engineering, outlier detection, statistics | `pandas` + `numpy` |
| **3. Visualization** | Professional static charts | `matplotlib` + `seaborn` |
| **4. Sentiment Analysis** | Three methods: TextBlob + VADER + Machine Learning | `TextBlob`, `NLTK VADER`, `scikit-learn` |
| **5. Dashboard** | Interactive web application | `Streamlit` + `Plotly` |

---

## 📁 Project Structure

```text
text_analytics_project/
│
├── data/
│   ├── raw/                      # Raw scraped data
│   └── processed/                # Cleaned + sentiment-enriched data
│
├── src/
│   ├── 01_scraping.py            # Web Scraping module
│   ├── 02_eda.py                 # Exploratory Data Analysis
│   ├── 03_visualization.py       # Static visualizations
│   └── 04_sentiment.py           # TextBlob + VADER + ML model
│
├── outputs/
│   ├── figures/                  # Generated charts
│   ├── models/                   # Saved ML model
│   └── reports/
│
├── app.py                        # Streamlit Dashboard
├── requirements.txt
└── README.md
```

---

## 🛠️ Installation

```bash
# 1. Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate          # Linux/Mac
# venv\Scripts\activate           # Windows

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download NLTK data (required for VADER)
python -c "import nltk; nltk.download('vader_lexicon')"
python -m textblob.download_corpora
```

---

## 🚀 How to Run the Full Pipeline

Run the scripts **in order**:

```bash
# Step 1: Scrape data
python src/01_scraping.py

# Step 2: Exploratory Data Analysis + Cleaning
python src/02_eda.py

# Step 3: Create static visualizations
python src/03_visualization.py

# Step 4: Advanced Sentiment Analysis (TextBlob + VADER + ML)
python src/04_sentiment.py

# Step 5: Launch Interactive Dashboard
streamlit run app.py
```

---

## 🧠 Sentiment Analysis Methods

This project implements **three complementary approaches**:

### 1. TextBlob
- Lexicon-based
- Returns **Polarity** (-1 to +1) and **Subjectivity** (0 to 1)
- Simple and fast

### 2. VADER (Valence Aware Dictionary and sEntiment Reasoner)
- Specifically designed for social media / short text
- Returns `neg`, `neu`, `pos`, and **compound** score
- Excellent for informal language

### 3. Machine Learning Model
- **TF-IDF** (unigrams + bigrams) + **Logistic Regression**
- Trained on labels derived from VADER
- Balanced class weights
- Full evaluation (Accuracy, Classification Report, Confusion Matrix)
- Model is saved as `outputs/models/sentiment_ml_model.joblib`

---

## 🖥️ Dashboard Features

The Streamlit app (`app.py`) includes:

- **KPI Cards**: Total quotes, unique authors, average length, positive %, avg VADER score
- **Interactive Filters**: Filter by Author and Sentiment
- **Overview Tab**: Length distribution + Top authors
- **Sentiment Tab**: Side-by-side comparison of the three methods + scatter plots
- **Authors & Tags Tab**: Tag frequency + Word Cloud
- **Live Prediction Tab**: Paste any text and get instant predictions from all three models
- **Data Explorer**: View & download filtered data

---

## 📊 Key Outputs

After running the full pipeline you will have:

| File | Description |
|------|-------------|
| `data/processed/quotes_cleaned.csv` | Cleaned data with engineered features |
| `data/processed/quotes_final_sentiment.csv` | Final dataset with all sentiment columns |
| `outputs/models/sentiment_ml_model.joblib` | Trained ML model |
| `outputs/figures/` | All static charts (PNG) |
| Interactive Dashboard | Running on `http://localhost:8501` |

---

## 🔧 Customization Ideas

- Change the scraping target (e.g., product reviews, news headlines, Reddit posts)
- Add more pages or different sources
- Replace Logistic Regression with Random Forest / XGBoost / Transformers
- Deploy the Streamlit app to Streamlit Cloud / Hugging Face Spaces
- Add Arabic language support (using CAMeL Tools or Farasa)

---

## 📦 Requirements

See `requirements.txt` for the full list. Main libraries:

- `requests`, `beautifulsoup4`
- `pandas`, `numpy`
- `matplotlib`, `seaborn`, `plotly`
- `textblob`, `nltk`
- `scikit-learn`
- `streamlit`, `wordcloud`

---

## ✍️ Author Notes

This project is designed to be:

- **Modular** → Each stage is a separate runnable script
- **Professional** → Logging, error handling, clean structure, documentation
- **Extensible** → Easy to plug in new data sources or models
- **Portfolio-ready** → Suitable for GitHub / LinkedIn / job applications

---

**Happy Analyzing!** 🚀
