# Market Sentiment Analyzer

A production-grade Python pipeline that scrapes financial news from multiple sources, runs FinBERT NLP inference, and renders a live HTML dashboard with per-security sentiment trends.

---

## Architecture

```
market-sentiment/
├── config/
│   └── settings.py          ← tickers, sources, schedule config
├── scrapers/
│   ├── rss_scraper.py       ← Reuters, CNBC, MarketWatch, Seeking Alpha
│   ├── google_scraper.py    ← Google News RSS (per ticker)
│   ├── yahoo_scraper.py     ← Yahoo Finance news (yfinance)
│   └── reddit_scraper.py   ← r/investing, r/stocks, r/wallstreetbets
├── sentiment/
│   ├── finbert.py           ← FinBERT inference engine (batched)
│   └── aggregator.py        ← score aggregation, trend building
├── storage/
│   └── db.py                ← SQLite persistence layer
├── dashboard/
│   └── renderer.py          ← Plotly HTML dashboard generator
├── main.py                  ← CLI (run / dashboard / status)
├── scheduler.py             ← APScheduler cron job
└── requirements.txt
```

**Sentiment Model:** [ProsusAI/finbert](https://huggingface.co/ProsusAI/finbert)  
**Labels:** `positive` | `negative` | `neutral`  
**Composite Score:** `positive_prob − negative_prob` → range [−1, +1]

---

## Setup

### 1. Clone and install

```bash
git clone <your-repo-url>
cd market-sentiment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

> **Note:** First run downloads FinBERT (~500 MB) from HuggingFace. It caches locally after that.

### 2. Configure Reddit (optional but recommended)

```bash
cp .env.example .env
```

Then edit `.env`:
```
REDDIT_CLIENT_ID=your_id
REDDIT_CLIENT_SECRET=your_secret
REDDIT_USER_AGENT=MarketSentimentBot/1.0
```

To get credentials: go to [reddit.com/prefs/apps](https://www.reddit.com/prefs/apps) → Create App → Script type.

If you skip this, use `--skip-reddit` and all other sources still work.

### 3. Configure tickers and settings

Edit `config/settings.py`:
```python
DEFAULT_TICKERS = ["AAPL", "MSFT", "NVDA", ...]   # your securities
SCHEDULE_INTERVAL_HOURS = 4                         # how often to run
DASHBOARD_LOOKBACK_DAYS = 30                        # trend window
```

---

## Usage

### CLI — Run on demand

```bash
# Full pipeline (all sources, default tickers)
python main.py run

# Specific tickers
python main.py run --tickers AAPL MSFT NVDA AMZN

# Skip Reddit (no credentials needed)
python main.py run --skip-reddit

# Skip multiple sources
python main.py run --skip-reddit --skip-google

# Regenerate dashboard without re-scraping
python main.py dashboard --days 14

# Check DB stats
python main.py status
```

### Scheduler — Run on a cron schedule

```bash
# Run every 4 hours (from settings.py)
python scheduler.py

# Run every 6 hours, specific tickers
python scheduler.py --interval 6 --tickers AAPL NVDA TSLA

# Run at specific market times (UTC)
python scheduler.py --at "13:30,17:00,21:00"

# Skip Reddit and run every 4 hours
python scheduler.py --skip-reddit
```

### Dashboard

After running the pipeline, open:
```
dashboard/output/index.html
```

The dashboard contains:
- **Fear & Greed Gauge** — composite market sentiment score (0–100)
- **Per-Ticker Cards** — sentiment label, score, pos/neg/neutral breakdown
- **Sentiment Trend Charts** — daily bars + EWM smoothed trend per security
- **Source Breakdown** — stacked bar showing sentiment distribution by source
- **Recent Headlines Table** — live feed with sentiment badges and scores

---

## How It Works

### 1. Data Collection
| Source | Method | Per Run |
|--------|--------|---------|
| Reuters, CNBC, MarketWatch | feedparser (RSS) | ~50 articles/feed |
| Yahoo Finance | yfinance ticker.news | ~20 articles/ticker |
| Google News | RSS search per ticker | ~20 articles/ticker |
| Reddit | PRAW read-only API | ~75 posts + top comments |

### 2. Ticker Tagging
Articles are matched to tickers by scanning titles and summaries for:
- Exact ticker symbols (`AAPL`, `$NVDA`)
- Company name aliases (`Apple`, `NVIDIA`, `Alphabet`)
- Reddit cashtag mentions (`$TSLA`)

### 3. FinBERT Inference
- Model: `ProsusAI/finbert` (fine-tuned on financial text)
- Input: `"<title>. <first 256 chars of body>"`
- Output: `positive`, `negative`, `neutral` probabilities
- Composite score: `positive_prob − negative_prob`
- Batched inference (16 articles/batch, GPU if available)

### 4. Storage
SQLite database with three tables:
- `articles` — deduplicated raw articles
- `sentiment_scores` — FinBERT scores linked to articles
- `run_log` — pipeline run history

### 5. Dashboard Rendering
- Plotly charts embedded in a single self-contained HTML file
- Dark theme, designed for Bloomberg Terminal-style analytics
- Exponentially weighted moving average (EWM) trend smoothing

---

## Running as a Background Service (Linux)

Create `/etc/systemd/system/market-sentiment.service`:

```ini
[Unit]
Description=Market Sentiment Analyzer
After=network.target

[Service]
Type=simple
User=your_user
WorkingDirectory=/path/to/market-sentiment
ExecStart=/path/to/venv/bin/python scheduler.py --interval 4
Restart=on-failure
RestartSec=30

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl enable market-sentiment
sudo systemctl start market-sentiment
sudo journalctl -u market-sentiment -f  # tail logs
```

---

## Extending the Model

### Add a new ticker
```python
# config/settings.py
DEFAULT_TICKERS.append("INTC")
TICKER_NAMES["INTC"] = "Intel"

# scrapers/rss_scraper.py — add to TICKER_ALIASES
TICKER_ALIASES["INTC"] = ["intel", "intc"]

# scrapers/google_scraper.py — add to TICKER_SEARCH_TERMS
TICKER_SEARCH_TERMS["INTC"] = "Intel INTC semiconductor stock"
```

### Add a new RSS feed
```python
# config/settings.py
RSS_FEEDS["FT"] = "https://www.ft.com/rss/home"
```

### Re-train or fine-tune FinBERT
The `FinBERTAnalyzer` class in `sentiment/finbert.py` accepts any HuggingFace model compatible with `AutoModelForSequenceClassification`. You can swap in a fine-tuned checkpoint:
```python
# config/settings.py
FINBERT_MODEL = "your_username/your-finetuned-finbert"
```

---

## Performance Notes

| Scenario | Approximate Time |
|----------|-----------------|
| ~500 articles, CPU only | ~3–5 minutes |
| ~500 articles, GPU (T4) | ~20–30 seconds |
| Dashboard render | < 2 seconds |

FinBERT is downloaded once to `~/.cache/huggingface/`. Subsequent runs use the local cache.

---

## Dependencies

| Package | Purpose |
|---------|---------|
| `transformers` + `torch` | FinBERT NLP inference |
| `praw` | Reddit API |
| `feedparser` | RSS parsing |
| `yfinance` | Yahoo Finance news |
| `apscheduler` | Cron scheduling |
| `plotly` | Interactive dashboard charts |
| `pandas` / `numpy` | Data aggregation |
| `click` | CLI interface |
| `python-dotenv` | `.env` credential loading |
