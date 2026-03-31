"""
Yahoo Finance scraper — uses yfinance to pull ticker-level news.
Most reliable source for per-security news with timestamps.
"""

import logging
from datetime import datetime
from typing import List, Dict

import yfinance as yf

logger = logging.getLogger(__name__)


def scrape_yahoo_finance(
    tickers: List[str],
    max_per_ticker: int = 20,
) -> List[Dict]:
    """
    Pull news from Yahoo Finance for each ticker.
    Returns list of article dicts.
    """
    articles = []

    for ticker in tickers:
        try:
            logger.info("Yahoo Finance: %s", ticker)
            yticker = yf.Ticker(ticker)
            news    = yticker.news or []
            count   = 0

            for item in news[:max_per_ticker]:
                title = item.get("title", "").strip()
                if not title:
                    continue

                # Yahoo Finance returns UNIX timestamps
                pub_ts  = item.get("providerPublishTime")
                pub_iso = (
                    datetime.utcfromtimestamp(pub_ts).isoformat()
                    if pub_ts else datetime.utcnow().isoformat()
                )

                publisher = item.get("publisher", "Yahoo Finance")
                url       = item.get("link", "")
                summary   = item.get("summary", "")

                articles.append({
                    "source":    f"Yahoo Finance / {publisher}",
                    "ticker":    ticker,
                    "title":     title,
                    "body":      summary[:2000],
                    "url":       url,
                    "published": pub_iso,
                })
                count += 1

            logger.info("  %s → %d articles", ticker, count)

        except Exception as e:
            logger.warning("Yahoo Finance failed [%s]: %s", ticker, e)

    return articles
