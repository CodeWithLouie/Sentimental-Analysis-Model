"""
SQLite storage layer.
Stores raw articles and computed sentiment scores with full history.
"""

import sqlite3
import json
import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Dict, Optional

import pandas as pd

logger = logging.getLogger(__name__)


def get_connection(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


def init_db(db_path: Path) -> None:
    """Create tables if they don't exist."""
    with get_connection(db_path) as conn:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS articles (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                source      TEXT NOT NULL,
                ticker      TEXT,
                title       TEXT NOT NULL,
                url         TEXT,
                body        TEXT,
                published   TEXT,
                fetched_at  TEXT NOT NULL,
                UNIQUE(url)
            );

            CREATE TABLE IF NOT EXISTS sentiment_scores (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                article_id  INTEGER NOT NULL REFERENCES articles(id),
                ticker      TEXT,
                label       TEXT NOT NULL,           -- positive | negative | neutral
                score       REAL NOT NULL,           -- composite: pos - neg  (-1 to 1)
                positive    REAL NOT NULL,
                negative    REAL NOT NULL,
                neutral     REAL NOT NULL,
                model       TEXT NOT NULL DEFAULT 'finbert',
                scored_at   TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS run_log (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                run_at      TEXT NOT NULL,
                tickers     TEXT,
                articles_scraped INTEGER,
                articles_scored  INTEGER,
                duration_sec     REAL
            );

            CREATE INDEX IF NOT EXISTS idx_scores_ticker   ON sentiment_scores(ticker);
            CREATE INDEX IF NOT EXISTS idx_scores_scored   ON sentiment_scores(scored_at);
            CREATE INDEX IF NOT EXISTS idx_articles_ticker ON articles(ticker);
        """)
    logger.info("Database initialised at %s", db_path)


def insert_articles(db_path: Path, articles: List[Dict]) -> List[int]:
    """
    Insert a list of article dicts. Returns list of new row IDs.
    Silently skips duplicates (same URL).
    """
    ids = []
    with get_connection(db_path) as conn:
        for art in articles:
            try:
                cur = conn.execute(
                    """
                    INSERT OR IGNORE INTO articles
                        (source, ticker, title, url, body, published, fetched_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        art.get("source"),
                        art.get("ticker"),
                        art.get("title", "")[:1000],
                        art.get("url"),
                        art.get("body", "")[:5000],
                        art.get("published"),
                        datetime.utcnow().isoformat(),
                    ),
                )
                if cur.lastrowid:
                    ids.append(cur.lastrowid)
            except Exception as e:
                logger.warning("Failed to insert article '%s': %s", art.get("title"), e)
    return ids


def insert_scores(db_path: Path, scores: List[Dict]) -> None:
    """Insert sentiment scores linked to article IDs."""
    with get_connection(db_path) as conn:
        conn.executemany(
            """
            INSERT INTO sentiment_scores
                (article_id, ticker, label, score, positive, negative, neutral, scored_at)
            VALUES (:article_id, :ticker, :label, :score, :positive, :negative, :neutral, :scored_at)
            """,
            [
                {**s, "scored_at": datetime.utcnow().isoformat()}
                for s in scores
            ],
        )


def log_run(db_path: Path, tickers: List[str], scraped: int, scored: int, duration: float) -> None:
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO run_log (run_at, tickers, articles_scraped, articles_scored, duration_sec)
            VALUES (?, ?, ?, ?, ?)
            """,
            (datetime.utcnow().isoformat(), json.dumps(tickers), scraped, scored, duration),
        )


def fetch_scores_df(db_path: Path, days: int = 30, tickers: Optional[List[str]] = None) -> pd.DataFrame:
    """
    Return a DataFrame of scored articles for dashboard rendering.
    Columns: ticker, title, source, label, score, positive, negative, neutral, scored_at, published, url
    """
    since = (datetime.utcnow() - timedelta(days=days)).isoformat()
    ticker_filter = ""
    params: List = [since]

    if tickers:
        placeholders = ",".join("?" * len(tickers))
        ticker_filter = f"AND ss.ticker IN ({placeholders})"
        params.extend(tickers)

    query = f"""
        SELECT
            ss.ticker,
            a.title,
            a.source,
            ss.label,
            ss.score,
            ss.positive,
            ss.negative,
            ss.neutral,
            ss.scored_at,
            a.published,
            a.url
        FROM sentiment_scores ss
        JOIN articles a ON a.id = ss.article_id
        WHERE ss.scored_at >= ?
        {ticker_filter}
        ORDER BY ss.scored_at DESC
    """
    with get_connection(db_path) as conn:
        df = pd.read_sql_query(query, conn, params=params)

    if not df.empty:
        df["scored_at"] = pd.to_datetime(df["scored_at"])
        df["published"] = pd.to_datetime(df["published"], errors="coerce")

    return df


def fetch_unscored_articles(db_path: Path) -> List[Dict]:
    """Return articles that haven't been scored yet."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT a.id, a.ticker, a.title, a.body, a.source
            FROM articles a
            LEFT JOIN sentiment_scores ss ON ss.article_id = a.id
            WHERE ss.id IS NULL
            """
        ).fetchall()
    return [dict(r) for r in rows]
