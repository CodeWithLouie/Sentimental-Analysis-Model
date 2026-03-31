"""
Market Sentiment Analyzer — CLI entry point.

Usage examples:
  python main.py run                          # run full pipeline (default tickers)
  python main.py run --tickers AAPL MSFT NVDA # run for specific tickers
  python main.py run --skip-reddit            # skip Reddit (no credentials)
  python main.py dashboard                    # regenerate dashboard from existing DB
  python main.py status                       # show DB stats
"""

import logging
import sys
import time
from pathlib import Path
from typing import List, Optional, Tuple

import click

# ─── Bootstrap paths before any local imports ────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent))

from config.settings import (
    DEFAULT_TICKERS, RSS_FEEDS, GOOGLE_NEWS_BASE,
    REDDIT_CLIENT_ID, REDDIT_CLIENT_SECRET, REDDIT_USER_AGENT,
    REDDIT_SUBREDDITS, REDDIT_POST_LIMIT, REDDIT_COMMENT_LIMIT,
    YAHOO_NEWS_PER_TICKER, FINBERT_MODEL, FINBERT_BATCH,
    DB_PATH, DASHBOARD_OUTPUT, DASHBOARD_LOOKBACK_DAYS, LOG_LEVEL, LOG_FILE,
)
from storage.db import init_db, insert_articles, insert_scores, log_run, fetch_scores_df, fetch_unscored_articles
from scrapers.rss_scraper import scrape_rss
from scrapers.google_scraper import scrape_google_news
from scrapers.yahoo_scraper import scrape_yahoo_finance
from scrapers.reddit_scraper import scrape_reddit
from sentiment.finbert import FinBERTAnalyzer, score_articles
from dashboard.renderer import render_dashboard


# ─── Logging setup ───────────────────────────────────────────────────────────

def setup_logging(level: str = "INFO") -> None:
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    handlers = [logging.StreamHandler(sys.stdout)]
    try:
        import colorlog
        fmt = colorlog.ColoredFormatter(
            "%(log_color)s%(asctime)s %(levelname)-8s%(reset)s %(message)s",
            datefmt="%H:%M:%S",
        )
        handlers[0].setFormatter(fmt)
    except ImportError:
        logging.basicConfig(format="%(asctime)s %(levelname)-8s %(message)s")

    file_handler = logging.FileHandler(str(LOG_FILE))
    file_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)-8s %(message)s"))
    handlers.append(file_handler)

    logging.basicConfig(level=getattr(logging, level.upper(), logging.INFO), handlers=handlers)


# ─── Core pipeline ───────────────────────────────────────────────────────────

def run_pipeline(
    tickers: List[str],
    skip_reddit: bool = False,
    skip_google: bool = False,
    skip_yahoo:  bool = False,
    skip_rss:    bool = False,
) -> Tuple[int, int]:
    """
    Full data collection → sentiment scoring → dashboard render pipeline.
    Returns (articles_scraped, articles_scored).
    """
    logger = logging.getLogger(__name__)
    t0 = time.time()

    # ── 1. Init DB ────────────────────────────────────────────────────────────
    init_db(DB_PATH)

    # ── 2. Scrape ─────────────────────────────────────────────────────────────
    all_articles = []

    if not skip_rss:
        click.echo("📡  Scraping RSS feeds …")
        all_articles.extend(scrape_rss(RSS_FEEDS, tickers))

    if not skip_yahoo:
        click.echo("📈  Scraping Yahoo Finance …")
        all_articles.extend(scrape_yahoo_finance(tickers, max_per_ticker=YAHOO_NEWS_PER_TICKER))

    if not skip_google:
        click.echo("🔍  Scraping Google News …")
        all_articles.extend(scrape_google_news(tickers))

    if not skip_reddit:
        click.echo("🤖  Scraping Reddit …")
        all_articles.extend(scrape_reddit(
            subreddits=REDDIT_SUBREDDITS,
            tickers=tickers,
            client_id=REDDIT_CLIENT_ID,
            client_secret=REDDIT_CLIENT_SECRET,
            user_agent=REDDIT_USER_AGENT,
            post_limit=REDDIT_POST_LIMIT,
            comment_limit=REDDIT_COMMENT_LIMIT,
        ))

    click.echo(f"✅  Collected {len(all_articles)} raw articles")

    # ── 3. Persist raw articles ───────────────────────────────────────────────
    new_ids = insert_articles(DB_PATH, all_articles)
    click.echo(f"💾  Inserted {len(new_ids)} new articles into DB")

    # ── 4. Score unscored articles ────────────────────────────────────────────
    unscored = fetch_unscored_articles(DB_PATH)
    click.echo(f"🧠  Scoring {len(unscored)} articles with FinBERT …")

    scored_count = 0
    if unscored:
        analyzer = FinBERTAnalyzer(model_name=FINBERT_MODEL, batch_size=FINBERT_BATCH)
        scores   = score_articles(unscored, analyzer)
        insert_scores(DB_PATH, scores)
        scored_count = len(scores)
        click.echo(f"✅  Scored {scored_count} articles")

    # ── 5. Render dashboard ───────────────────────────────────────────────────
    click.echo("📊  Rendering dashboard …")
    scores_df = fetch_scores_df(DB_PATH, days=DASHBOARD_LOOKBACK_DAYS, tickers=tickers)
    render_dashboard(scores_df, tickers, DASHBOARD_OUTPUT, DASHBOARD_LOOKBACK_DAYS)
    click.echo(f"✅  Dashboard → {DASHBOARD_OUTPUT}")

    duration = time.time() - t0
    log_run(DB_PATH, tickers, len(all_articles), scored_count, duration)
    click.echo(f"⏱️   Done in {duration:.1f}s")

    return len(all_articles), scored_count


# ─── CLI commands ─────────────────────────────────────────────────────────────

@click.group()
@click.option("--log-level", default=LOG_LEVEL, help="Logging level (DEBUG/INFO/WARNING)")
def cli(log_level):
    """Market Sentiment Analyzer — FinBERT-powered NLP on live financial news."""
    setup_logging(log_level)


@cli.command()
@click.option("--tickers", "-t", multiple=True, default=DEFAULT_TICKERS,
              help="Ticker symbols to analyze (e.g. --tickers AAPL MSFT NVDA)")
@click.option("--skip-reddit",  is_flag=True, help="Skip Reddit scraper")
@click.option("--skip-google",  is_flag=True, help="Skip Google News scraper")
@click.option("--skip-yahoo",   is_flag=True, help="Skip Yahoo Finance scraper")
@click.option("--skip-rss",     is_flag=True, help="Skip RSS feed scraper")
def run(tickers, skip_reddit, skip_google, skip_yahoo, skip_rss):
    """Run the full pipeline: scrape → score → dashboard."""
    tickers = list(tickers)
    click.echo(f"\n🚀  Market Sentiment Analyzer")
    click.echo(f"    Tickers : {', '.join(tickers)}")
    click.echo(f"    Sources : RSS={'✗' if skip_rss else '✓'}  "
               f"Yahoo={'✗' if skip_yahoo else '✓'}  "
               f"Google={'✗' if skip_google else '✓'}  "
               f"Reddit={'✗' if skip_reddit else '✓'}\n")

    run_pipeline(
        tickers=tickers,
        skip_reddit=skip_reddit,
        skip_google=skip_google,
        skip_yahoo=skip_yahoo,
        skip_rss=skip_rss,
    )


@cli.command()
@click.option("--tickers", "-t", multiple=True, default=DEFAULT_TICKERS)
@click.option("--days", default=DASHBOARD_LOOKBACK_DAYS, help="Lookback window in days")
def dashboard(tickers, days):
    """Regenerate the HTML dashboard from existing DB data (no scraping)."""
    setup_logging()
    init_db(DB_PATH)
    tickers   = list(tickers)
    scores_df = fetch_scores_df(DB_PATH, days=days, tickers=tickers)
    if scores_df.empty:
        click.echo("⚠️  No scored data found. Run `python main.py run` first.")
        return
    render_dashboard(scores_df, tickers, DASHBOARD_OUTPUT, days)
    click.echo(f"✅  Dashboard regenerated → {DASHBOARD_OUTPUT}")


@cli.command()
@click.option("--tickers", "-t", multiple=True, default=DEFAULT_TICKERS[:5])
@click.option("--days",    default=60, help="Lookback window for price + sentiment data")
@click.option("--output",  default="data/backtest_report.html")
def backtest(tickers, days, output):
    """Backtest sentiment signals against historical price returns. Outputs HTML report."""
    setup_logging()
    from sentiment.backtester import run_backtest
    tickers = list(tickers)
    click.echo(f"\n📉  Running backtest — tickers: {', '.join(tickers)} | {days}d window")
    run_backtest(
        db_path=DB_PATH,
        tickers=tickers,
        days=days,
        output_path=Path(output),
    )
    click.echo(f"✅  Backtest report → {output}")


@cli.command()
@click.option("--data",   required=True, help="Path to labelled CSV (text,label)")
@click.option("--model",  default="ProsusAI/finbert", help="Model path or HuggingFace name")
@click.option("--output", default="data/eval_report.html")
def evaluate(data, model, output):
    """Evaluate FinBERT accuracy on a labelled dataset. Outputs HTML report."""
    setup_logging()
    from sentiment.evaluator import evaluate as run_eval
    click.echo(f"\n🔬  Evaluating model: {model}")
    metrics = run_eval(
        data_path=Path(data),
        model_name=model,
        output_path=Path(output),
    )
    click.echo(f"✅  Accuracy: {metrics['accuracy']:.1%} | Macro F1: {metrics['macro_f1']:.4f}")
    click.echo(f"    Report → {output}")


@cli.command()
@click.option("--data",    required=True, help="Path to labelled CSV (text,label)")
@click.option("--output",  default="models/finbert-custom")
@click.option("--model",   default="ProsusAI/finbert")
@click.option("--epochs",  default=3, type=int)
@click.option("--batch",   default=8,  type=int)
def train(data, output, model, epochs, batch):
    """Fine-tune FinBERT on your own labelled dataset."""
    setup_logging()
    from sentiment.trainer import fine_tune
    click.echo(f"\n🏋️   Fine-tuning {model} for {epochs} epochs …")
    out = fine_tune(
        data_path=Path(data),
        output_dir=Path(output),
        base_model=model,
        epochs=epochs,
        batch_size=batch,
    )
    click.echo(f"✅  Model saved → {out}")
    click.echo(f"    Update FINBERT_MODEL in config/settings.py to use it.")


@cli.command()
def status():
    """Show database statistics."""
    setup_logging()
    import sqlite3
    init_db(DB_PATH)
    with sqlite3.connect(str(DB_PATH)) as conn:
        articles = conn.execute("SELECT COUNT(*) FROM articles").fetchone()[0]
        scored   = conn.execute("SELECT COUNT(*) FROM sentiment_scores").fetchone()[0]
        runs     = conn.execute("SELECT COUNT(*) FROM run_log").fetchone()[0]
        last_run = conn.execute(
            "SELECT run_at FROM run_log ORDER BY run_at DESC LIMIT 1"
        ).fetchone()

    click.echo(f"\n📊  Database: {DB_PATH}")
    click.echo(f"    Articles      : {articles:,}")
    click.echo(f"    Scored        : {scored:,}")
    click.echo(f"    Pipeline runs : {runs:,}")
    click.echo(f"    Last run      : {last_run[0] if last_run else 'never'}\n")


if __name__ == "__main__":
    cli()
