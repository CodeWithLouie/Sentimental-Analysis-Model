"""
Sentiment Backtester.

Correlates FinBERT sentiment scores with subsequent price returns.
Answers the core buy-side question: does sentiment predict alpha?

Methodology:
  1. Pull OHLCV data via yfinance for each ticker
  2. Compute daily sentiment score from DB (EWM-smoothed)
  3. Compute next-day and next-5-day forward returns
  4. Run Pearson correlation + Spearman rank correlation
  5. Simulate a long/flat/short paper strategy based on sentiment threshold
  6. Output HTML backtest report with equity curve and IC chart

Usage:
  python -m sentiment.backtester --tickers AAPL MSFT NVDA --days 60
  python -m sentiment.backtester --tickers AAPL --days 90 --output data/backtest.html
"""

import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ─── Price data ───────────────────────────────────────────────────────────────

def _fetch_prices(tickers: List[str], days: int) -> pd.DataFrame:
    """Fetch daily close prices via yfinance. Returns wide-format DataFrame."""
    import yfinance as yf
    start = (datetime.utcnow() - timedelta(days=days + 10)).strftime("%Y-%m-%d")
    prices = yf.download(tickers, start=start, auto_adjust=True, progress=False)["Close"]
    if isinstance(prices, pd.Series):
        prices = prices.to_frame(name=tickers[0])
    return prices


# ─── Sentiment time series ────────────────────────────────────────────────────

def _sentiment_series(db_path: Path, ticker: str, days: int) -> pd.Series:
    """Build daily EWM-smoothed sentiment series for one ticker."""
    from storage.db import fetch_scores_df
    df = fetch_scores_df(db_path, days=days, tickers=[ticker])
    if df.empty:
        return pd.Series(dtype=float)

    df["date"] = df["scored_at"].dt.normalize()
    daily = df.groupby("date")["score"].mean().rename(ticker)
    # EWM smoothing — recent signal dominates
    return daily.ewm(span=5, adjust=False).mean()


# ─── Signal construction ──────────────────────────────────────────────────────

def _build_signal(
    sent: pd.Series,
    prices: pd.Series,
    long_thresh: float = 0.05,
    short_thresh: float = -0.05,
) -> pd.DataFrame:
    """
    Align sentiment with prices and compute forward returns + signal.
    Signal: +1 (bullish), 0 (neutral), -1 (bearish).
    """
    prices = prices.dropna()
    returns_1d  = prices.pct_change().shift(-1)   # next day return
    returns_5d  = prices.pct_change(5).shift(-5)  # next 5-day return

    aligned = pd.DataFrame({
        "sentiment": sent,
        "price":     prices,
        "ret_1d":    returns_1d,
        "ret_5d":    returns_5d,
    }).dropna()

    aligned["signal"] = np.where(
        aligned["sentiment"] > long_thresh,  1,
        np.where(aligned["sentiment"] < short_thresh, -1, 0)
    )
    aligned["strategy_ret"] = aligned["signal"].shift(1) * aligned["ret_1d"]
    aligned["cumret_strat"] = (1 + aligned["strategy_ret"].fillna(0)).cumprod() - 1
    aligned["cumret_bnh"]   = (1 + aligned["ret_1d"].fillna(0)).cumprod() - 1

    return aligned


# ─── Performance stats ────────────────────────────────────────────────────────

def _performance_stats(aligned: pd.DataFrame, ticker: str) -> Dict:
    """Compute IC, hit rate, Sharpe, and drawdown."""
    clean = aligned.dropna(subset=["sentiment", "ret_1d", "ret_5d"])

    if len(clean) < 5:
        return {"ticker": ticker, "n": 0}

    ic_1d  = clean["sentiment"].corr(clean["ret_1d"])
    ic_5d  = clean["sentiment"].corr(clean["ret_5d"])
    rank_1d = clean["sentiment"].rank().corr(clean["ret_1d"].rank())

    strat  = aligned["strategy_ret"].dropna()
    sharpe = (strat.mean() / strat.std() * np.sqrt(252)) if strat.std() > 0 else 0.0

    cumret  = aligned["cumret_strat"]
    drawdown = (cumret - cumret.cummax()).min()

    hit_rate = (strat > 0).sum() / len(strat) if len(strat) > 0 else 0.0
    total_ret = aligned["cumret_strat"].iloc[-1] if not aligned.empty else 0.0
    bnh_ret   = aligned["cumret_bnh"].iloc[-1]   if not aligned.empty else 0.0

    return {
        "ticker":       ticker,
        "n":            len(clean),
        "ic_1d":        round(float(ic_1d), 4),
        "ic_5d":        round(float(ic_5d), 4),
        "rank_ic_1d":   round(float(rank_1d), 4),
        "sharpe":       round(float(sharpe), 2),
        "hit_rate":     round(float(hit_rate), 4),
        "max_drawdown": round(float(drawdown), 4),
        "total_return_strat": round(float(total_ret), 4),
        "total_return_bnh":   round(float(bnh_ret), 4),
    }


# ─── HTML report ─────────────────────────────────────────────────────────────

def _render_backtest_report(
    results: Dict[str, Dict],
    aligned_dfs: Dict[str, pd.DataFrame],
    output_path: Path,
) -> None:
    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
    except ImportError:
        logger.error("plotly not installed. Cannot render report.")
        return

    BG    = "#0D1117"
    SURF  = "#161B22"
    BORD  = "#30363D"
    TEXT  = "#E6EDF3"
    SUBT  = "#8B949E"
    ACC   = "#58A6FF"
    POS   = "#00C896"
    NEG   = "#FF4757"

    layout_base = dict(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=TEXT, family="IBM Plex Mono, monospace"),
        xaxis=dict(gridcolor=BORD, linecolor=BORD),
        yaxis=dict(gridcolor=BORD, linecolor=BORD),
        margin=dict(l=50, r=20, t=40, b=40),
    )

    charts_html = ""
    for ticker, aligned in aligned_dfs.items():
        if aligned.empty:
            continue

        fig = make_subplots(
            rows=2, cols=1,
            subplot_titles=[
                f"<b>{ticker}</b> — Cumulative Returns: Sentiment Strategy vs Buy-and-Hold",
                f"<b>{ticker}</b> — Daily Sentiment Score",
            ],
            vertical_spacing=0.15,
        )

        fig.add_trace(go.Scatter(
            x=aligned.index, y=aligned["cumret_strat"] * 100,
            name="Sentiment Strategy",
            line=dict(color=ACC, width=2),
        ), row=1, col=1)

        fig.add_trace(go.Scatter(
            x=aligned.index, y=aligned["cumret_bnh"] * 100,
            name="Buy & Hold",
            line=dict(color=SUBT, width=1.5, dash="dash"),
        ), row=1, col=1)

        colors = [POS if s > 0.05 else NEG if s < -0.05 else SUBT for s in aligned["sentiment"]]
        fig.add_trace(go.Bar(
            x=aligned.index, y=aligned["sentiment"],
            name="Sentiment", marker_color=colors, opacity=0.7,
        ), row=2, col=1)

        fig.add_hline(y=0, line_color=BORD, line_width=1, row=2, col=1)

        fig.update_layout(**layout_base, height=500, showlegend=True,
                          legend=dict(bgcolor="rgba(0,0,0,0)", bordercolor=BORD))
        for ann in fig.layout.annotations:
            ann.font.color = SUBT
            ann.font.size  = 12
        fig.update_yaxes(ticksuffix="%", row=1, col=1)

        charts_html += f"""
        <div style="background:{SURF};border:1px solid {BORD};border-radius:10px;
                    padding:20px;margin-bottom:24px;">
          {fig.to_html(full_html=False, include_plotlyjs=False, config={"displayModeBar": False})}
        </div>"""

    # ── Summary table ─────────────────────────────────────────────────────────
    stats_rows = ""
    for ticker, stats in results.items():
        if stats.get("n", 0) < 5:
            continue
        ic     = stats["ic_1d"]
        ric    = stats["rank_ic_1d"]
        sharpe = stats["sharpe"]
        hr     = stats["hit_rate"]
        dd     = stats["max_drawdown"]
        tr_s   = stats["total_return_strat"]
        tr_b   = stats["total_return_bnh"]

        def _c(v, threshold=0, reverse=False):
            good = v > threshold if not reverse else v < threshold
            return POS if good else NEG

        stats_rows += f"""
        <tr style="border-bottom:1px solid {BORD};">
          <td style="padding:10px 12px;font-weight:700;color:{ACC};font-family:'IBM Plex Mono',monospace;">{ticker}</td>
          <td style="padding:10px 12px;text-align:right;color:{_c(ic)};">{ic:+.4f}</td>
          <td style="padding:10px 12px;text-align:right;color:{_c(ric)};">{ric:+.4f}</td>
          <td style="padding:10px 12px;text-align:right;color:{_c(sharpe)};">{sharpe:.2f}</td>
          <td style="padding:10px 12px;text-align:right;color:{_c(hr, 0.5)};">{hr:.1%}</td>
          <td style="padding:10px 12px;text-align:right;color:{_c(dd, 0, reverse=True)};">{dd:.1%}</td>
          <td style="padding:10px 12px;text-align:right;color:{_c(tr_s)};">{tr_s:.1%}</td>
          <td style="padding:10px 12px;text-align:right;color:{SUBT};">{tr_b:.1%}</td>
          <td style="padding:10px 12px;text-align:right;color:{SUBT};">{stats['n']}</td>
        </tr>"""

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8"/>
  <title>Sentiment Backtest Report</title>
  <script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
  <link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600;700&family=Inter:wght@300;400;500;600&display=swap" rel="stylesheet"/>
  <style>
    *{{box-sizing:border-box;margin:0;padding:0}}
    body{{background:{BG};color:{TEXT};font-family:'Inter',sans-serif;font-size:14px;padding:32px;}}
    .topbar{{background:{SURF};border:1px solid {BORD};border-radius:10px;padding:20px 28px;margin-bottom:28px;display:flex;justify-content:space-between;align-items:center;}}
    .title{{font-family:'IBM Plex Mono',monospace;font-size:16px;font-weight:700;color:{ACC};}}
    .section-title{{font-size:11px;font-weight:600;letter-spacing:1.5px;text-transform:uppercase;color:{SUBT};margin-bottom:16px;padding-bottom:8px;border-bottom:1px solid {BORD};margin-top:32px;}}
    .card{{background:{SURF};border:1px solid {BORD};border-radius:10px;padding:20px 24px;margin-bottom:24px;overflow-x:auto;}}
    .note{{font-size:12px;color:{SUBT};background:{SURF};border:1px solid {BORD};border-radius:8px;padding:14px 18px;margin-bottom:24px;line-height:1.7;}}
  </style>
</head>
<body>
  <div class="topbar">
    <div>
      <div class="title">⬡ Sentiment Backtest Report</div>
      <div style="font-size:12px;color:{SUBT};margin-top:4px;">
        Strategy: Long (sent > 0.05) | Flat (−0.05 to 0.05) | Short (sent &lt; −0.05)
      </div>
    </div>
    <div style="font-size:12px;color:{SUBT};">{datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')}</div>
  </div>

  <div class="note">
    <strong style="color:{TEXT};">Methodology:</strong>
    Daily sentiment scores (EWM-smoothed) are correlated with next-day and 5-day forward returns.
    The paper strategy enters long at open next day when sentiment &gt; 0.05,
    short when &lt; −0.05, and stays flat otherwise.
    IC (Information Coefficient) measures predictive power.
    <strong style="color:{NEG};">This is a backtest — past performance is not indicative of future results.</strong>
  </div>

  <div class="section-title">Performance Summary</div>
  <div class="card">
    <table style="width:100%;border-collapse:collapse;font-size:13px;">
      <thead>
        <tr style="border-bottom:2px solid {BORD};">
          <th style="padding:10px 12px;text-align:left;color:{SUBT};font-weight:500;">Ticker</th>
          <th style="padding:10px 12px;text-align:right;color:{SUBT};font-weight:500;">IC (1d)</th>
          <th style="padding:10px 12px;text-align:right;color:{SUBT};font-weight:500;">Rank IC</th>
          <th style="padding:10px 12px;text-align:right;color:{SUBT};font-weight:500;">Sharpe</th>
          <th style="padding:10px 12px;text-align:right;color:{SUBT};font-weight:500;">Hit Rate</th>
          <th style="padding:10px 12px;text-align:right;color:{SUBT};font-weight:500;">Max DD</th>
          <th style="padding:10px 12px;text-align:right;color:{SUBT};font-weight:500;">Strat Ret</th>
          <th style="padding:10px 12px;text-align:right;color:{SUBT};font-weight:500;">B&H Ret</th>
          <th style="padding:10px 12px;text-align:right;color:{SUBT};font-weight:500;">N Days</th>
        </tr>
      </thead>
      <tbody>{stats_rows}</tbody>
    </table>
  </div>

  <div class="section-title">Equity Curves & Sentiment Signals</div>
  {charts_html}

</body>
</html>"""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html, encoding="utf-8")
    logger.info("Backtest report → %s", output_path)


# ─── Main ─────────────────────────────────────────────────────────────────────

def run_backtest(
    db_path: Path,
    tickers: List[str],
    days: int = 60,
    output_path: Optional[Path] = None,
) -> Dict[str, Dict]:
    prices_df  = _fetch_prices(tickers, days)
    results    = {}
    aligned_dfs = {}

    for ticker in tickers:
        logger.info("Backtesting %s …", ticker)
        sent = _sentiment_series(db_path, ticker, days)

        if sent.empty:
            logger.warning("No sentiment data for %s — skipping", ticker)
            continue

        price_col = prices_df[ticker] if ticker in prices_df.columns else None
        if price_col is None or price_col.dropna().empty:
            logger.warning("No price data for %s — skipping", ticker)
            continue

        aligned       = _build_signal(sent, price_col)
        results[ticker]    = _performance_stats(aligned, ticker)
        aligned_dfs[ticker] = aligned

        stats = results[ticker]
        logger.info(
            "  IC(1d)=%.4f  Rank IC=%.4f  Sharpe=%.2f  Hit Rate=%.1f%%",
            stats.get("ic_1d", 0), stats.get("rank_ic_1d", 0),
            stats.get("sharpe", 0), stats.get("hit_rate", 0) * 100,
        )

    if output_path:
        _render_backtest_report(results, aligned_dfs, output_path)

    return results


if __name__ == "__main__":
    import argparse, sys
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from config.settings import DB_PATH, DEFAULT_TICKERS
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-8s %(message)s")

    parser = argparse.ArgumentParser(description="Backtest sentiment signals vs price returns")
    parser.add_argument("--tickers", nargs="+", default=DEFAULT_TICKERS[:5])
    parser.add_argument("--days",    type=int,  default=60)
    parser.add_argument("--output",  default="data/backtest_report.html")
    args = parser.parse_args()

    run_backtest(
        db_path=DB_PATH,
        tickers=args.tickers,
        days=args.days,
        output_path=Path(args.output),
    )
