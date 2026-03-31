"""
RSS scraper — Reuters, CNBC, MarketWatch, Seeking Alpha, Investopedia.
Matches articles to tickers by keyword scanning the title + summary.
"""

import logging
import re
from datetime import datetime
from email.utils import parsedate_to_datetime
from typing import List, Dict

import feedparser
import requests

logger = logging.getLogger(__name__)

# Extra aliases for ticker matching (company name → ticker)
TICKER_ALIASES: Dict[str, List[str]] = {
    "AAPL":  ["apple", "aapl"],
    "MSFT":  ["microsoft", "msft"],
    "NVDA":  ["nvidia", "nvda"],
    "AMZN":  ["amazon", "amzn", "aws"],
    "META":  ["meta", "facebook", "instagram", "whatsapp"],
    "GOOGL": ["alphabet", "google", "googl", "goog", "youtube"],
    "TSLA":  ["tesla", "tsla", "elon musk"],
    "AMD":   ["amd", "advanced micro"],
    "JPM":   ["jpmorgan", "jp morgan", "jpm", "jamie dimon"],
    "SPY":   ["s&p 500", "sp500", "s&p500", "spy", "index"],
}


def _parse_date(entry) -> str:
    """Attempt to parse a feed entry's date into ISO format."""
    for attr in ("published", "updated"):
        raw = getattr(entry, attr, None)
        if raw:
            try:
                return parsedate_to_datetime(raw).isoformat()
            except Exception:
                pass
    return datetime.utcnow().isoformat()


def _match_tickers(text: str, tickers: List[str]) -> List[str]:
    """Return which tickers are mentioned in the given text."""
    text_lower = text.lower()
    matched = []
    for ticker in tickers:
        aliases = TICKER_ALIASES.get(ticker, [ticker.lower()])
        for alias in aliases:
            if re.search(r"\b" + re.escape(alias) + r"\b", text_lower):
                matched.append(ticker)
                break
    return matched


def scrape_rss(
    feeds: Dict[str, str],
    tickers: List[str],
    max_per_feed: int = 50,
) -> List[Dict]:
    """
    Scrape all configured RSS feeds and return a list of article dicts.
    Each article is tagged with matched tickers (may be multiple, or None for general market news).
    """
    articles = []
    headers = {"User-Agent": "Mozilla/5.0 (compatible; MarketSentimentBot/1.0)"}

    for source_name, feed_url in feeds.items():
        try:
            logger.info("Fetching RSS: %s", source_name)
            resp = requests.get(feed_url, headers=headers, timeout=15)
            feed = feedparser.parse(resp.text)
            count = 0

            for entry in feed.entries[:max_per_feed]:
                title   = entry.get("title", "").strip()
                summary = entry.get("summary", "") or entry.get("description", "")
                url     = entry.get("link", "")
                pub     = _parse_date(entry)

                if not title:
                    continue

                combined = f"{title} {summary}"
                matched  = _match_tickers(combined, tickers)

                if matched:
                    for ticker in matched:
                        articles.append({
                            "source":    source_name,
                            "ticker":    ticker,
                            "title":     title,
                            "body":      summary[:2000],
                            "url":       url,
                            "published": pub,
                        })
                else:
                    # Keep general market articles untagged (ticker=None)
                    articles.append({
                        "source":    source_name,
                        "ticker":    None,
                        "title":     title,
                        "body":      summary[:2000],
                        "url":       url,
                        "published": pub,
                    })

                count += 1

            logger.info("  %s → %d entries", source_name, count)

        except Exception as e:
            logger.warning("RSS feed failed [%s]: %s", source_name, e)

    return articles
