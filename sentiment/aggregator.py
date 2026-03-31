"""
Sentiment aggregation layer.
Produces per-ticker and overall market metrics for the dashboard.
"""

import logging
from datetime import datetime, timedelta
from typing import List, Dict, Optional

import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)


def _ewm_score(series: pd.Series, span: int = 7) -> pd.Series:
    """Exponentially weighted mean — recent articles matter more."""
    return series.ewm(span=span, adjust=False).mean()


def ticker_summary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate per-ticker sentiment for the summary table.
    Returns one row per ticker with: avg_score, label, article_count,
    positive_pct, negative_pct, neutral_pct, latest_article.
    """
    if df.empty:
        return pd.DataFrame()

    rows = []
    for ticker, group in df.groupby("ticker"):
        if ticker is None or str(ticker) == "None":
            continue
        n = len(group)
        avg_score = group["score"].mean()
        pos_pct   = (group["label"] == "positive").sum() / n * 100
        neg_pct   = (group["label"] == "negative").sum() / n * 100
        neu_pct   = (group["label"] == "neutral").sum()  / n * 100
        latest    = group["scored_at"].max()

        if avg_score > 0.05:
            label = "Bullish 🟢"
        elif avg_score < -0.05:
            label = "Bearish 🔴"
        else:
            label = "Neutral ⚪"

        rows.append({
            "ticker":        ticker,
            "label":         label,
            "avg_score":     round(avg_score, 4),
            "article_count": n,
            "positive_pct":  round(pos_pct, 1),
            "negative_pct":  round(neg_pct, 1),
            "neutral_pct":   round(neu_pct, 1),
            "latest_article": latest,
        })

    return pd.DataFrame(rows).sort_values("avg_score", ascending=False)


def market_overview(df: pd.DataFrame) -> Dict:
    """
    Overall market sentiment metrics.
    Returns dict with: avg_score, label, fear_greed_index (0–100),
    total_articles, source_breakdown.
    """
    if df.empty:
        return {"avg_score": 0.0, "label": "No Data", "fear_greed_index": 50,
                "total_articles": 0, "source_breakdown": {}}

    avg_score = df["score"].mean()
    total     = len(df)

    # Fear & Greed proxy: scale [-1, 1] score to [0, 100]
    fear_greed = int(round((avg_score + 1) / 2 * 100))
    fear_greed = max(0, min(100, fear_greed))

    if fear_greed >= 75:
        fg_label = "Extreme Greed"
    elif fear_greed >= 60:
        fg_label = "Greed"
    elif fear_greed >= 40:
        fg_label = "Neutral"
    elif fear_greed >= 25:
        fg_label = "Fear"
    else:
        fg_label = "Extreme Fear"

    source_breakdown = (
        df.groupby("source")["score"]
        .agg(["mean", "count"])
        .rename(columns={"mean": "avg_score", "count": "articles"})
        .round(4)
        .to_dict("index")
    )

    return {
        "avg_score":        round(avg_score, 4),
        "label":            fg_label,
        "fear_greed_index": fear_greed,
        "total_articles":   total,
        "source_breakdown": source_breakdown,
        "generated_at":     datetime.utcnow().isoformat(),
    }


def build_trend_series(df: pd.DataFrame, tickers: List[str]) -> Dict[str, pd.DataFrame]:
    """
    Build daily rolling sentiment trend per ticker.
    Returns dict: ticker → DataFrame(date, avg_score, ewm_score, article_count)
    """
    trends = {}
    df = df.copy()
    df["date"] = df["scored_at"].dt.normalize()

    for ticker in tickers:
        sub = df[df["ticker"] == ticker]
        if sub.empty:
            continue

        daily = (
            sub.groupby("date")["score"]
            .agg(avg_score="mean", article_count="count")
            .reset_index()
            .sort_values("date")
        )
        daily["ewm_score"] = _ewm_score(daily["avg_score"])
        trends[ticker] = daily

    return trends


def source_sentiment_breakdown(df: pd.DataFrame) -> pd.DataFrame:
    """
    Per-source sentiment breakdown for the source analysis chart.
    """
    if df.empty:
        return pd.DataFrame()

    # Simplify source names (strip ticker-specific suffixes)
    df = df.copy()
    df["source_clean"] = df["source"].str.split("/").str[0].str.strip()

    return (
        df.groupby(["source_clean", "label"])
        .size()
        .reset_index(name="count")
    )
