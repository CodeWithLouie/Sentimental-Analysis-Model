"""
Central configuration for the Market Sentiment Analyzer.
Edit this file to change tickers, sources, and scheduling behavior.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ─── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"
LOG_DIR = BASE_DIR / "logs"
DASHBOARD_DIR = BASE_DIR / "dashboard" / "output"

DB_PATH = DATA_DIR / "sentiment.db"
DASHBOARD_OUTPUT = DASHBOARD_DIR / "index.html"

# ─── Target Securities ────────────────────────────────────────────────────────
# Default tickers — override via CLI with --tickers
DEFAULT_TICKERS = [
    "AAPL", "MSFT", "NVDA", "AMZN", "META",
    "GOOGL", "TSLA", "AMD", "JPM", "SPY"
]

# Human-readable names for dashboard display
TICKER_NAMES = {
    "AAPL":  "Apple",
    "MSFT":  "Microsoft",
    "NVDA":  "NVIDIA",
    "AMZN":  "Amazon",
    "META":  "Meta",
    "GOOGL": "Alphabet",
    "TSLA":  "Tesla",
    "AMD":   "AMD",
    "JPM":   "JPMorgan",
    "SPY":   "S&P 500 ETF",
}

# ─── RSS Feeds ────────────────────────────────────────────────────────────────
RSS_FEEDS = {
    "Reuters":    "https://feeds.reuters.com/reuters/businessNews",
    "CNBC":       "https://www.cnbc.com/id/100003114/device/rss/rss.html",
    "MarketWatch":"https://feeds.content.dowjones.io/public/rss/mw_marketpulse",
    "Seeking Alpha": "https://seekingalpha.com/market_currents.xml",
    "Investopedia": "https://www.investopedia.com/feedbuilder/feed/getfeed/?feedName=rss_headline",
}

# Google News RSS (ticker-based search)
GOOGLE_NEWS_BASE = (
    "https://news.google.com/rss/search?q={query}"
    "+stock+market&hl=en-US&gl=US&ceid=US:en"
)

# ─── Reddit ───────────────────────────────────────────────────────────────────
REDDIT_CLIENT_ID     = os.getenv("REDDIT_CLIENT_ID", "")
REDDIT_CLIENT_SECRET = os.getenv("REDDIT_CLIENT_SECRET", "")
REDDIT_USER_AGENT    = os.getenv("REDDIT_USER_AGENT", "MarketSentimentBot/1.0")
REDDIT_SUBREDDITS    = ["investing", "stocks", "wallstreetbets", "StockMarket"]
REDDIT_POST_LIMIT    = 75   # posts per subreddit per run
REDDIT_COMMENT_LIMIT = 10   # top-level comments per post

# ─── Yahoo Finance ────────────────────────────────────────────────────────────
YAHOO_NEWS_PER_TICKER = 20  # max articles per ticker

# ─── FinBERT ──────────────────────────────────────────────────────────────────
FINBERT_MODEL    = "ProsusAI/finbert"
FINBERT_BATCH    = 16       # batch size for inference
FINBERT_MAX_LEN  = 512      # max token length

# ─── Scheduler ───────────────────────────────────────────────────────────────
SCHEDULE_INTERVAL_HOURS = 4   # how often the job runs
SCHEDULE_START_ON_BOOT  = True  # run immediately on scheduler start

# ─── Dashboard ───────────────────────────────────────────────────────────────
DASHBOARD_LOOKBACK_DAYS = 30  # days of history shown in trend charts
DASHBOARD_TITLE = "Market Sentiment Dashboard"

# ─── Logging ─────────────────────────────────────────────────────────────────
LOG_LEVEL = "INFO"
LOG_FILE  = LOG_DIR / "sentiment.log"
