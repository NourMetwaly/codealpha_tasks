# ==============================
# app.py
# Professional Streamlit Dashboard
# Text Analytics & Sentiment Analysis
# ==============================

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
from collections import Counter
import joblib
from wordcloud import WordCloud
import matplotlib.pyplot as plt
from io import BytesIO

# Page Config
st.set_page_config(
    page_title="Text Analytics Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.4rem;
        font-weight: 700;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        text-align: center;
    }
    .stMetric {
        background-color: #f8f9fa;
        padding: 15px;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
    }
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_data():
    """Load the final processed dataset"""
    path = Path("data/processed/quotes_final_sentiment.csv")
    if not path.exists():
        path = Path("data/processed/quotes_cleaned.csv")
        if not path.exists():
            return None
    df = pd.read_csv(path)
    return df


@st.cache_resource
def load_ml_model():
    """Load trained ML model if exists"""
    model_path = Path("outputs/models/sentiment_ml_model.joblib")
    if model_path.exists():
        return joblib.load(model_path)
    return None


def main():
    # Header
    st.markdown('<p class="main-header">📊 Professional Text Analytics Dashboard</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Web Scraping → EDA → Visualization → Sentiment Analysis (TextBlob + VADER + ML)</p>', unsafe_allow_html=True)
    
    # Load Data
    df = load_data()
    
    if df is None:
        st.error("❌ No data found. Please run the pipeline first:")
        st.code("python src/01_scraping.py\npython src/02_eda.py\npython src/04_sentiment.py")
        st.stop()
    
    # Sidebar
    st.sidebar.title("⚙️ Controls")
    st.sidebar.markdown("---")
    
    # Filters
    st.sidebar.subheader("Filters")
    
    authors = ["All"] + sorted(df["author"].unique().tolist())
    selected_author = st.sidebar.selectbox("Select Author", authors)
    
    if "tb_sentiment" in df.columns:
        sentiments = ["All", "Positive", "Neutral", "Negative"]
        selected_sentiment = st.sidebar.selectbox("Select Sentiment (TextBlob)", sentiments)
    else:
        selected_sentiment = "All"
    
    # Apply filters
    filtered_df = df.copy()
    if selected_author != "All":
        filtered_df = filtered_df[filtered_df["author"] == selected_author]
    if selected_sentiment != "All" and "tb_sentiment" in filtered_df.columns:
        filtered_df = filtered_df[filtered_df["tb_sentiment"] == selected_sentiment]
    
    st.sidebar.markdown("---")
    st.sidebar.info(f"Showing **{len(filtered_df)}** of **{len(df)}** quotes")
    
    # ========== KPI Metrics ==========
    st.subheader("📈 Key Performance Indicators")
    
    col1, col2, col3, col4, col5 = st.columns(5)
    
    with col1:
        st.metric("Total Quotes", f"{len(filtered_df):,}")
    with col2:
        st.metric("Unique Authors", filtered_df["author"].nunique())
    with col3:
        if "quote_length" in filtered_df.columns:
            st.metric("Avg. Length", f"{filtered_df['quote_length'].mean():.0f} chars")
        else:
            st.metric("Avg. Length", "N/A")
    with col4:
        if "tb_sentiment" in filtered_df.columns:
            pos_pct = (filtered_df["tb_sentiment"] == "Positive").mean() * 100
            st.metric("Positive %", f"{pos_pct:.1f}%")
        else:
            st.metric("Positive %", "N/A")
    with col5:
        if "vader_compound" in filtered_df.columns:
            st.metric("Avg. VADER", f"{filtered_df['vader_compound'].mean():.3f}")
        else:
            st.metric("Avg. VADER", "N/A")
    
    st.markdown("---")
    
    # ========== Tabs ==========
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📊 Overview", 
        "😊 Sentiment Analysis", 
        "✍️ Authors & Tags", 
        "🔍 Live Prediction",
        "📋 Data Explorer"
    ])
    
    # ----- Tab 1: Overview -----
    with tab1:
        col_left, col_right = st.columns(2)
        
        with col_left:
            st.subheader("Quote Length Distribution")
            if "quote_length" in filtered_df.columns:
                fig = px.histogram(filtered_df, x="quote_length", nbins=25,
                                   color_discrete_sequence=["#3498db"],
                                   labels={"quote_length": "Characters"})
                fig.update_layout(showlegend=False, height=350)
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("Run EDA first to generate length features.")
        
        with col_right:
            st.subheader("Top 10 Authors")
            top_authors = filtered_df["author"].value_counts().head(10).reset_index()
            top_authors.columns = ["Author", "Count"]
            fig = px.bar(top_authors, x="Count", y="Author", orientation="h",
                         color="Count", color_continuous_scale="Viridis")
            fig.update_layout(yaxis={'categoryorder':'total ascending'}, height=350, showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
    
    # ----- Tab 2: Sentiment -----
    with tab2:
        if "tb_sentiment" not in filtered_df.columns:
            st.warning("Sentiment columns not found. Please run `04_sentiment.py` first.")
        else:
            st.subheader("Sentiment Distribution Comparison")
            
            col1, col2, col3 = st.columns(3)
            
            for col, method, title in zip(
                [col1, col2, col3],
                ["tb_sentiment", "vader_sentiment", "ml_prediction"],
                ["TextBlob", "VADER", "ML Model"]
            ):
                with col:
                    if method in filtered_df.columns:
                        counts = filtered_df[method].value_counts().reindex(
                            ["Positive", "Neutral", "Negative"]
                        ).fillna(0)
                        fig = px.pie(
                            values=counts.values,
                            names=counts.index,
                            color=counts.index,
                            color_discrete_map={
                                "Positive": "#2ecc71",
                                "Neutral": "#95a5a6",
                                "Negative": "#e74c3c"
                            },
                            title=title
                        )
                        fig.update_traces(textposition='inside', textinfo='percent+label')
                        fig.update_layout(height=300, showlegend=False)
                        st.plotly_chart(fig, use_container_width=True)
            
            # VADER Compound Distribution
            st.subheader("VADER Compound Score Distribution")
            if "vader_compound" in filtered_df.columns:
                fig = px.histogram(filtered_df, x="vader_compound", nbins=30,
                                   color_discrete_sequence=["#9b59b6"])
                fig.add_vline(x=0.05, line_dash="dash", line_color="green",
                              annotation_text="Positive")
                fig.add_vline(x=-0.05, line_dash="dash", line_color="red",
                              annotation_text="Negative")
                fig.update_layout(height=350)
                st.plotly_chart(fig, use_container_width=True)
            
            # Scatter: Polarity vs Subjectivity
            if "tb_polarity" in filtered_df.columns:
                st.subheader("TextBlob: Polarity vs Subjectivity")
                fig = px.scatter(
                    filtered_df, x="tb_polarity", y="tb_subjectivity",
                    color="tb_sentiment",
                    color_discrete_map={
                        "Positive": "#2ecc71",
                        "Neutral": "#95a5a6",
                        "Negative": "#e74c3c"
                    },
                    hover_data=["author", "quote"],
                    opacity=0.7
                )
                fig.update_layout(height=450)
                st.plotly_chart(fig, use_container_width=True)
    
    # ----- Tab 3: Authors & Tags -----
    with tab3:
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Most Frequent Tags")
            all_tags = []
            for tags in filtered_df["tags"].dropna():
                all_tags.extend([t.strip() for t in str(tags).split(",") if t.strip()])
            
            if all_tags:
                tag_counts = Counter(all_tags).most_common(15)
                tag_df = pd.DataFrame(tag_counts, columns=["Tag", "Count"])
                fig = px.bar(tag_df, x="Count", y="Tag", orientation="h",
                             color="Count", color_continuous_scale="Magma")
                fig.update_layout(yaxis={'categoryorder':'total ascending'}, height=450, showlegend=False)
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("No tags available.")
        
        with col2:
            st.subheader("Word Cloud of Quotes")
            text = " ".join(filtered_df["quote"].astype(str).tolist())
            if text.strip():
                wordcloud = WordCloud(
                    width=800, height=400,
                    background_color="white",
                    colormap="viridis",
                    max_words=100
                ).generate(text)
                
                fig, ax = plt.subplots(figsize=(10, 5))
                ax.imshow(wordcloud, interpolation="bilinear")
                ax.axis("off")
                st.pyplot(fig)
            else:
                st.info("No text available for word cloud.")
    
    # ----- Tab 4: Live Prediction -----
    with tab4:
        st.subheader("🔮 Live Sentiment Prediction")
        st.markdown("Enter any text below and get predictions from all three methods.")
        
        user_text = st.text_area("Enter text here:", height=120,
                                 placeholder="Type or paste a quote / review / sentence...")
        
        if st.button("Analyze Sentiment", type="primary"):
            if not user_text.strip():
                st.warning("Please enter some text.")
            else:
                from textblob import TextBlob
                from nltk.sentiment.vader import SentimentIntensityAnalyzer
                
                # TextBlob
                blob = TextBlob(user_text)
                tb_pol = blob.sentiment.polarity
                tb_sub = blob.sentiment.subjectivity
                if tb_pol > 0.15:
                    tb_label = "Positive"
                elif tb_pol < -0.15:
                    tb_label = "Negative"
                else:
                    tb_label = "Neutral"
                
                # VADER
                sia = SentimentIntensityAnalyzer()
                vader_scores = sia.polarity_scores(user_text)
                compound = vader_scores["compound"]
                if compound >= 0.05:
                    vader_label = "Positive"
                elif compound <= -0.05:
                    vader_label = "Negative"
                else:
                    vader_label = "Neutral"
                
                # ML Model
                model = load_ml_model()
                ml_label = "Model not found"
                if model is not None:
                    ml_label = model.predict([user_text])[0]
                
                # Display results
                c1, c2, c3 = st.columns(3)
                
                def sentiment_color(label):
                    if label == "Positive":
                        return "🟢"
                    elif label == "Negative":
                        return "🔴"
                    else:
                        return "🟡"
                
                with c1:
                    st.markdown(f"### TextBlob")
                    st.markdown(f"**{sentiment_color(tb_label)} {tb_label}**")
                    st.write(f"Polarity: `{tb_pol:.3f}`")
                    st.write(f"Subjectivity: `{tb_sub:.3f}`")
                
                with c2:
                    st.markdown(f"### VADER")
                    st.markdown(f"**{sentiment_color(vader_label)} {vader_label}**")
                    st.write(f"Compound: `{compound:.3f}`")
                    st.write(f"Pos/Neu/Neg: `{vader_scores['pos']:.2f}` / `{vader_scores['neu']:.2f}` / `{vader_scores['neg']:.2f}`")
                
                with c3:
                    st.markdown(f"### ML Model")
                    st.markdown(f"**{sentiment_color(ml_label)} {ml_label}**")
                    st.caption("TF-IDF + Logistic Regression")
    
    # ----- Tab 5: Data Explorer -----
    with tab5:
        st.subheader("📋 Data Explorer")
        
        # Show columns selection
        available_cols = filtered_df.columns.tolist()
        default_cols = [c for c in ["quote", "author", "tags", "tb_sentiment", "vader_sentiment", "ml_prediction", "vader_compound"] if c in available_cols]
        
        selected_cols = st.multiselect("Select columns to display:", available_cols, default=default_cols)
        
        st.dataframe(
            filtered_df[selected_cols] if selected_cols else filtered_df,
            use_container_width=True,
            height=400
        )
        
        # Download button
        csv = filtered_df.to_csv(index=False, encoding="utf-8-sig")
        st.download_button(
            label="📥 Download Filtered Data (CSV)",
            data=csv,
            file_name="filtered_quotes.csv",
            mime="text/csv"
        )
    
    # Footer
    st.markdown("---")
    st.markdown(
        "<div style='text-align:center; color:gray; font-size:0.9rem;'>"
        "Professional Text Analytics Pipeline • Built with Streamlit + Plotly + scikit-learn"
        "</div>",
        unsafe_allow_html=True
    )


if __name__ == "__main__":
    main()
