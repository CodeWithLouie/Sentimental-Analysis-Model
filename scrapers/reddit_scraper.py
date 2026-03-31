"""
Reddit scraper using PRAW.
Scrapes top/hot posts and their top comments from finance subreddits.
Requires REDDIT_CLIENT_ID and REDDIT_CLIENT_SECRET in .env.
"""

import logging
import re
from datetime import datetime
from typing import List, Dict, Optional

logger = logging.getLogger(__name__)

# Ticker mention pattern — matches $AAPL or plain AAPL (uppercase, 2-5 chars)
CASHTAG_RE = re.compile(r"\$([A-Z]{1,5})\b")
TICKER_RE   = re.compile(r"\b([A-Z]{2,5})\b")

# Noise words that look like tickers but aren't
STOPWORDS = {
    "I", "A", "IS", "IT", "IN", "AT", "BE", "OR", "DO", "TO", "US",
    "OF", "ON", "IF", "NO", "UP", "MY", "SO", "GO", "BY", "AS", "AN",
    "AM", "PM", "ET", "AI", "EV", "IV", "PE", "CEO", "IPO", "ETF", "VC",
    "DD", "OG", "RE", "SEC", "GDP", "CPI", "FED", "IMF",
}


def _extract_tickers_from_text(text: str, known_tickers: List[str]) -> List[str]:
    """Extract known ticker mentions from free text."""
    found = set()
    # Cashtag mentions ($AAPL) are high confidence
    for match in CASHTAG_RE.finditer(text):
        t = match.group(1)
        if t in known_tickers:
            found.add(t)
    # Plain uppercase matches against our known list
    for match in TICKER_RE.finditer(text):
        t = match.group(1)
        if t in known_tickers and t not in STOPWORDS:
            found.add(t)
    return list(found)


def scrape_reddit(
    subreddits: List[str],
    tickers: List[str],
    client_id: str,
    client_secret: str,
    user_agent: str,
    post_limit: int = 75,
    comment_limit: int = 10,
) -> List[Dict]:
    """
    Scrape Reddit posts and comments, tagging each with matched tickers.
    Returns [] gracefully if credentials are missing or PRAW unavailable.
    """
    if not client_id or not client_secret:
        logger.warning("Reddit credentials not set — skipping Reddit scraper.")
        return []

    try:
        import praw
    except ImportError:
        logger.warning("praw not installed — skipping Reddit scraper.")
        return []

    articles = []
    ticker_set = set(tickers)

    try:
        reddit = praw.Reddit(
            client_id=client_id,
            client_secret=client_secret,
            user_agent=user_agent,
            read_only=True,
        )
        logger.info("Reddit connected (read-only)")
    except Exception as e:
        logger.warning("Reddit connection failed: %s", e)
        return []

    for sub_name in subreddits:
        try:
            logger.info("Reddit: r/%s", sub_name)
            subreddit = reddit.subreddit(sub_name)
            count = 0

            for post in subreddit.hot(limit=post_limit):
                title    = post.title or ""
                selftext = post.selftext or ""
                combined = f"{title} {selftext}"
                matched  = _extract_tickers_from_text(combined, tickers)

                pub_iso = datetime.utcfromtimestamp(post.created_utc).isoformat()

                if matched:
                    for ticker in matched:
                        articles.append({
                            "source":    f"Reddit / r/{sub_name}",
                            "ticker":    ticker,
                            "title":     title[:500],
                            "body":      selftext[:2000],
                            "url":       f"https://reddit.com{post.permalink}",
                            "published": pub_iso,
                        })
                else:
                    # General market sentiment post
                    articles.append({
                        "source":    f"Reddit / r/{sub_name}",
                        "ticker":    None,
                        "title":     title[:500],
                        "body":      selftext[:2000],
                        "url":       f"https://reddit.com{post.permalink}",
                        "published": pub_iso,
                    })

                # Also scrape top comments for richer signal
                try:
                    post.comments.replace_more(limit=0)
                    for comment in list(post.comments)[:comment_limit]:
                        body = comment.body or ""
                        if len(body) < 20:
                            continue
                        c_tickers = _extract_tickers_from_text(body, tickers) or matched

                        for ticker in (c_tickers or [None]):
                            articles.append({
                                "source":    f"Reddit / r/{sub_name} (comment)",
                                "ticker":    ticker,
                                "title":     body[:200],  # first 200 chars as title
                                "body":      body[:2000],
                                "url":       f"https://reddit.com{comment.permalink}",
                                "published": datetime.utcfromtimestamp(
                                    comment.created_utc
                                ).isoformat(),
                            })
                except Exception:
                    pass  # comments are best-effort

                count += 1

            logger.info("  r/%s → %d posts", sub_name, count)

        except Exception as e:
            logger.warning("Reddit scrape failed [r/%s]: %s", sub_name, e)

    return articles
