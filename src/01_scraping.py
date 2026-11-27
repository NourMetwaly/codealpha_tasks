# ==============================
# 01_scraping.py
# Professional Web Scraping Module
# ==============================

import requests
from bs4 import BeautifulSoup
import pandas as pd
import time
import logging
from pathlib import Path
from datetime import datetime

# ---------- Settings ----------
BASE_URL = "https://quotes.toscrape.com"
MAX_PAGES = 10
OUTPUT_DIR = Path("data/raw")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
Path("outputs").mkdir(exist_ok=True)

# Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler("outputs/scraping.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
}


def scrape_page(page_num: int) -> list:
    """Scrape a single page"""
    url = f"{BASE_URL}/page/{page_num}/"
    try:
        response = requests.get(url, headers=HEADERS, timeout=15)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, "html.parser")
        
        quotes = []
        for quote in soup.select("div.quote"):
            text = quote.select_one("span.text").get_text(strip=True)
            author = quote.select_one("small.author").get_text(strip=True)
            tags = [tag.get_text(strip=True) for tag in quote.select("a.tag")]
            
            quotes.append({
                "quote": text,
                "author": author,
                "tags": ", ".join(tags),
                "page": page_num,
                "scraped_at": datetime.now().isoformat()
            })
        logger.info(f"Page {page_num}: extracted {len(quotes)} quotes")
        return quotes
    
    except Exception as e:
        logger.error(f"Failed to scrape page {page_num}: {e}")
        return []


def main():
    logger.info("="*60)
    logger.info("Starting Professional Scraping Pipeline")
    logger.info("="*60)
    
    all_quotes = []
    
    for page in range(1, MAX_PAGES + 1):
        quotes = scrape_page(page)
        all_quotes.extend(quotes)
        time.sleep(1.2)  # Respectful rate limiting
    
    if not all_quotes:
        logger.error("No data collected!")
        return
    
    df = pd.DataFrame(all_quotes)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = OUTPUT_DIR / f"quotes_raw_{timestamp}.csv"
    json_path = OUTPUT_DIR / f"quotes_raw_{timestamp}.json"
    
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    df.to_json(json_path, orient="records", force_ascii=False, indent=2)
    
    # Also save a stable name for the pipeline
    df.to_csv(OUTPUT_DIR / "quotes_raw_latest.csv", index=False, encoding="utf-8-sig")
    
    logger.info(f"Scraping completed successfully!")
    logger.info(f"Total quotes collected: {len(df)}")
    logger.info(f"Saved to: {csv_path}")
    print("\nSample data:")
    print(df.head())


if __name__ == "__main__":
    main()
