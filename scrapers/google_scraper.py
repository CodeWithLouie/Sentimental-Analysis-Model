"""
Google News scraper — uses Google News RSS (no API key required).
Fires one query per ticker for targeted financial news.
"""

import logging
import re
from datetime import datetime
from email.utils import parsedate_to_datetime
from typing import List, Dict
from urllib.parse import quote_plus

import feedparser
import requests

logger = logging.getLogger(__name__)

GOOGLE_RSS_TEMPLATE = (
    "https://news.google.com/rss/search?q={query}"
    "&hl=en-US&gl=US&ceid=US:en"
)

TICKER_SEARCH_TERMS: Dict[str, str] = {
    "AAPL":  "Apple AAPL stock",
    "MSFT":  "Microsoft MSFT stock",
    "NVDA":  "NVIDIA NVDA stock",
    "AMZN":  "Amazon AMZN stock",
    "META":  "Meta Platforms META stock",
    "GOOGL": "Alphabet Google GOOGL stock",
    "TSLA":  "Tesla TSLA stock",
    "AMD":   "AMD semiconductor stock",
    "JPM":   "JPMorgan JPM stock",
    "SPY":   "S&P 500 SPY market",
}


def _parse_date(entry) -> str:
    for attr in ("published", "updated"):
        raw = getattr(entry, attr, None)
        if raw:
            try:
                return parsedate_to_datetime(raw).isoformat()
            except Exception:
                pass
    return datetime.utcnow().isoformat()


def scrape_google_news(
    tickers: List[str],
    max_per_ticker: int = 20,
) -> List[Dict]:
    """
    For each ticker, query Google News RSS and return article dicts.
    """
    articles = []
    headers = {"User-Agent": "Mozilla/5.0 (compatible; MarketSentimentBot/1.0)"}

    for ticker in tickers:
        search_term = TICKER_SEARCH_TERMS.get(ticker, f"{ticker} stock market")
        url = GOOGLE_RSS_TEMPLATE.format(query=quote_plus(search_term))

        try:
            logger.info("Google News: %s (%s)", ticker, search_term)
            resp = requests.get(url, headers=headers, timeout=15)
            feed = feedparser.parse(resp.text)

            count = 0
            for entry in feed.entries[:max_per_ticker]:
                title = entry.get("title", "").strip()
                # Google News title often includes source: "Headline - Source"
                if " - " in title:
                    parts = title.rsplit(" - ", 1)
                    clean_title = parts[0].strip()
                    source_hint = f"Google News / {parts[1].strip()}"
                else:
                    clean_title = title
                    source_hint = "Google News"

                if not clean_title:
                    continue

                articles.append({
                    "source":    source_hint,
                    "ticker":    ticker,
                    "title":     clean_title,
                    "body":      entry.get("summary", "")[:2000],
                    "url":       entry.get("link", ""),
                    "published": _parse_date(entry),
                })
                count += 1

            logger.info("  %s → %d articles", ticker, count)

        except Exception as e:
            logger.warning("Google News failed [%s]: %s", ticker, e)

    return articles
