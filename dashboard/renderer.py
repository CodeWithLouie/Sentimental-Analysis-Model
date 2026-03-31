"""
Dashboard renderer — generates a self-contained HTML file with:
  1. Market Fear & Greed gauge
  2. Per-ticker sentiment summary cards
  3. Sentiment trend line charts (with EWM smoothing)
  4. Source breakdown stacked bar
  5. Recent headlines table with sentiment badges
"""

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

from sentiment.aggregator import (
    ticker_summary,
    market_overview,
    build_trend_series,
    source_sentiment_breakdown,
)
from config.settings import TICKER_NAMES, DASHBOARD_TITLE

logger = logging.getLogger(__name__)

# ─── Colour palette ───────────────────────────────────────────────────────────
COLORS = {
    "positive": "#00C896",
    "negative": "#FF4757",
    "neutral":  "#A0AEC0",
    "bg":       "#0D1117",
    "surface":  "#161B22",
    "border":   "#30363D",
    "text":     "#E6EDF3",
    "subtext":  "#8B949E",
    "accent":   "#58A6FF",
}

PLOTLY_TEMPLATE = dict(
    layout=dict(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=COLORS["text"], family="'IBM Plex Mono', monospace"),
        xaxis=dict(gridcolor=COLORS["border"], linecolor=COLORS["border"]),
        yaxis=dict(gridcolor=COLORS["border"], linecolor=COLORS["border"]),
        margin=dict(l=40, r=20, t=40, b=40),
    )
)


def _fig_to_html(fig: go.Figure) -> str:
    return fig.to_html(
        full_html=False,
        include_plotlyjs=False,
        config={"displayModeBar": False, "responsive": True},
    )


# ─── Chart builders ───────────────────────────────────────────────────────────

def _gauge_chart(fear_greed: int, label: str) -> str:
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=fear_greed,
        title={"text": f"<b>{label}</b>", "font": {"size": 18, "color": COLORS["text"]}},
        number={"font": {"size": 48, "color": COLORS["accent"]}},
        gauge={
            "axis": {"range": [0, 100], "tickcolor": COLORS["subtext"],
                     "tickfont": {"color": COLORS["subtext"], "size": 11}},
            "bar":  {"color": COLORS["accent"], "thickness": 0.3},
            "steps": [
                {"range": [0,  25], "color": "#FF4757"},
                {"range": [25, 40], "color": "#FF6B35"},
                {"range": [40, 60], "color": "#2D3748"},
                {"range": [60, 75], "color": "#38A169"},
                {"range": [75, 100],"color": "#00C896"},
            ],
            "threshold": {
                "line": {"color": "white", "width": 2},
                "thickness": 0.8,
                "value": fear_greed,
            },
            "bgcolor": COLORS["surface"],
        },
    ))
    fig.update_layout(**PLOTLY_TEMPLATE["layout"], height=280)
    return _fig_to_html(fig)


def _trend_charts(trends: Dict[str, pd.DataFrame]) -> str:
    """Multi-panel trend chart — one subplot per ticker."""
    tickers = list(trends.keys())
    if not tickers:
        return "<p style='color:#8B949E;'>No trend data available yet.</p>"

    n = len(tickers)
    cols = min(3, n)
    rows = (n + cols - 1) // cols

    fig = make_subplots(
        rows=rows, cols=cols,
        subplot_titles=[f"<b>{t}</b> — {TICKER_NAMES.get(t, t)}" for t in tickers],
        shared_yaxes=False,
        vertical_spacing=0.12,
        horizontal_spacing=0.06,
    )

    for i, ticker in enumerate(tickers):
        row = i // cols + 1
        col = i % cols + 1
        df  = trends[ticker]

        # Raw daily bars
        fig.add_trace(go.Bar(
            x=df["date"], y=df["avg_score"],
            name=ticker,
            marker_color=[
                COLORS["positive"] if s > 0.05 else
                COLORS["negative"] if s < -0.05 else
                COLORS["neutral"]
                for s in df["avg_score"]
            ],
            opacity=0.6,
            showlegend=False,
        ), row=row, col=col)

        # EWM trend line
        fig.add_trace(go.Scatter(
            x=df["date"], y=df["ewm_score"],
            mode="lines",
            line=dict(color=COLORS["accent"], width=2),
            name=f"{ticker} EWM",
            showlegend=False,
        ), row=row, col=col)

        # Zero line
        fig.add_hline(y=0, line_color=COLORS["border"], line_width=1,
                      row=row, col=col)

    fig.update_layout(
        **PLOTLY_TEMPLATE["layout"],
        height=max(280, 280 * rows),
        title_text="<b>Sentiment Trend by Security</b>",
        title_font=dict(size=16, color=COLORS["text"]),
    )
    for ann in fig.layout.annotations:
        ann.font.color = COLORS["subtext"]
        ann.font.size  = 12

    return _fig_to_html(fig)


def _source_chart(source_df: pd.DataFrame) -> str:
    if source_df.empty:
        return ""

    color_map = {
        "positive": COLORS["positive"],
        "negative": COLORS["negative"],
        "neutral":  COLORS["neutral"],
    }

    fig = px.bar(
        source_df,
        x="source_clean",
        y="count",
        color="label",
        barmode="stack",
        color_discrete_map=color_map,
        labels={"source_clean": "Source", "count": "Articles", "label": "Sentiment"},
        title="<b>Sentiment by Source</b>",
    )
    fig.update_layout(**PLOTLY_TEMPLATE["layout"], height=320)
    fig.update_xaxes(tickangle=-30, tickfont=dict(size=11))
    return _fig_to_html(fig)


def _score_badge(label: str) -> str:
    color = {
        "positive": COLORS["positive"],
        "negative": COLORS["negative"],
    }.get(label, COLORS["neutral"])
    return (
        f'<span style="background:{color}22;color:{color};'
        f'border:1px solid {color}44;padding:2px 8px;border-radius:4px;'
        f'font-size:11px;font-weight:600;text-transform:uppercase;">'
        f'{label}</span>'
    )


def _headlines_table(df: pd.DataFrame, max_rows: int = 50) -> str:
    if df.empty:
        return "<p style='color:#8B949E;'>No headlines available.</p>"

    recent = df.nlargest(max_rows, "scored_at")
    rows_html = ""
    for _, row in recent.iterrows():
        ticker = row.get("ticker") or "—"
        title  = str(row.get("title", ""))[:120]
        url    = row.get("url", "#") or "#"
        source = str(row.get("source", "")).split("/")[0].strip()[:25]
        label  = row.get("label", "neutral")
        score  = row.get("score", 0)
        date   = row.get("scored_at")
        date_s = date.strftime("%b %d %H:%M") if pd.notna(date) else "—"

        title_link = (
            f'<a href="{url}" target="_blank" '
            f'style="color:{COLORS["text"]};text-decoration:none;">'
            f'{title}</a>'
        ) if url != "#" else title

        rows_html += f"""
        <tr style="border-bottom:1px solid {COLORS['border']};">
          <td style="padding:10px 8px;color:{COLORS['accent']};font-weight:600;white-space:nowrap;">{ticker}</td>
          <td style="padding:10px 8px;max-width:420px;line-height:1.4;">{title_link}</td>
          <td style="padding:10px 8px;color:{COLORS['subtext']};font-size:12px;white-space:nowrap;">{source}</td>
          <td style="padding:10px 8px;text-align:center;">{_score_badge(label)}</td>
          <td style="padding:10px 8px;text-align:right;font-family:'IBM Plex Mono',monospace;
                     color:{COLORS['positive'] if score > 0.05 else COLORS['negative'] if score < -0.05 else COLORS['neutral']};">
            {score:+.3f}</td>
          <td style="padding:10px 8px;color:{COLORS['subtext']};font-size:12px;white-space:nowrap;">{date_s}</td>
        </tr>"""

    return f"""
    <div style="overflow-x:auto;">
    <table style="width:100%;border-collapse:collapse;font-size:13px;color:{COLORS['text']};">
      <thead>
        <tr style="border-bottom:2px solid {COLORS['border']};">
          <th style="padding:10px 8px;text-align:left;color:{COLORS['subtext']};font-weight:500;">Ticker</th>
          <th style="padding:10px 8px;text-align:left;color:{COLORS['subtext']};font-weight:500;">Headline</th>
          <th style="padding:10px 8px;text-align:left;color:{COLORS['subtext']};font-weight:500;">Source</th>
          <th style="padding:10px 8px;text-align:center;color:{COLORS['subtext']};font-weight:500;">Sentiment</th>
          <th style="padding:10px 8px;text-align:right;color:{COLORS['subtext']};font-weight:500;">Score</th>
          <th style="padding:10px 8px;text-align:right;color:{COLORS['subtext']};font-weight:500;">Time (UTC)</th>
        </tr>
      </thead>
      <tbody>{rows_html}</tbody>
    </table>
    </div>"""


def _ticker_cards(summary_df: pd.DataFrame) -> str:
    if summary_df.empty:
        return "<p style='color:#8B949E;'>Run the pipeline to populate data.</p>"

    cards = ""
    for _, row in summary_df.iterrows():
        ticker  = row["ticker"]
        name    = TICKER_NAMES.get(ticker, ticker)
        label   = row["label"]
        score   = row["avg_score"]
        n       = int(row["article_count"])
        pos_pct = row["positive_pct"]
        neg_pct = row["negative_pct"]
        neu_pct = row["neutral_pct"]

        score_color = (
            COLORS["positive"] if score > 0.05 else
            COLORS["negative"] if score < -0.05 else
            COLORS["neutral"]
        )
        bar_pos = f'width:{pos_pct:.0f}%;background:{COLORS["positive"]};height:6px;border-radius:3px 0 0 3px;'
        bar_neg = f'width:{neg_pct:.0f}%;background:{COLORS["negative"]};height:6px;'
        bar_neu = f'width:{neu_pct:.0f}%;background:{COLORS["neutral"]};height:6px;border-radius:0 3px 3px 0;'

        cards += f"""
        <div style="background:{COLORS['surface']};border:1px solid {COLORS['border']};
                    border-radius:10px;padding:18px 20px;min-width:220px;">
          <div style="display:flex;justify-content:space-between;align-items:flex-start;margin-bottom:10px;">
            <div>
              <div style="font-size:20px;font-weight:700;color:{COLORS['accent']};
                          font-family:'IBM Plex Mono',monospace;">{ticker}</div>
              <div style="font-size:12px;color:{COLORS['subtext']};margin-top:2px;">{name}</div>
            </div>
            <div style="font-size:22px;font-weight:700;color:{score_color};
                        font-family:'IBM Plex Mono',monospace;">{score:+.3f}</div>
          </div>
          <div style="font-size:13px;color:{score_color};margin-bottom:10px;font-weight:600;">{label}</div>
          <div style="display:flex;border-radius:3px;overflow:hidden;margin-bottom:8px;">
            <div style="{bar_pos}"></div>
            <div style="{bar_neg}"></div>
            <div style="{bar_neu}"></div>
          </div>
          <div style="display:flex;justify-content:space-between;font-size:11px;color:{COLORS['subtext']};">
            <span>🟢 {pos_pct:.0f}%</span>
            <span>🔴 {neg_pct:.0f}%</span>
            <span>⚪ {neu_pct:.0f}%</span>
            <span>{n} articles</span>
          </div>
        </div>"""
    return cards


# ─── Main renderer ────────────────────────────────────────────────────────────

def render_dashboard(
    scores_df: pd.DataFrame,
    tickers: List[str],
    output_path: Path,
    lookback_days: int = 30,
) -> None:
    """
    Build the complete HTML dashboard and write it to output_path.
    """
    overview   = market_overview(scores_df)
    summary_df = ticker_summary(scores_df)
    trends     = build_trend_series(scores_df, tickers)
    source_df  = source_sentiment_breakdown(scores_df)

    gauge_html   = _gauge_chart(overview["fear_greed_index"], overview["label"])
    trend_html   = _trend_charts(trends)
    source_html  = _source_chart(source_df)
    cards_html   = _ticker_cards(summary_df)
    table_html   = _headlines_table(scores_df)

    generated_at = datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")
    total_arts   = overview["total_articles"]
    avg_score    = overview["avg_score"]

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1.0"/>
  <title>{DASHBOARD_TITLE}</title>
  <script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
  <link rel="preconnect" href="https://fonts.googleapis.com"/>
  <link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600;700&family=Inter:wght@300;400;500;600&display=swap" rel="stylesheet"/>
  <style>
    *, *::before, *::after {{ box-sizing: border-box; margin: 0; padding: 0; }}

    body {{
      background: {COLORS['bg']};
      color: {COLORS['text']};
      font-family: 'Inter', sans-serif;
      font-size: 14px;
      line-height: 1.6;
      min-height: 100vh;
    }}

    .topbar {{
      background: {COLORS['surface']};
      border-bottom: 1px solid {COLORS['border']};
      padding: 0 32px;
      height: 56px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      position: sticky;
      top: 0;
      z-index: 100;
    }}
    .topbar-logo {{
      font-family: 'IBM Plex Mono', monospace;
      font-size: 15px;
      font-weight: 700;
      color: {COLORS['accent']};
      letter-spacing: 0.5px;
    }}
    .topbar-meta {{
      font-size: 12px;
      color: {COLORS['subtext']};
      display: flex;
      gap: 24px;
    }}
    .topbar-meta span {{ display: flex; align-items: center; gap: 6px; }}
    .dot {{
      width: 8px; height: 8px; border-radius: 50%;
      background: {COLORS['positive']};
      display: inline-block;
      animation: pulse 2s infinite;
    }}
    @keyframes pulse {{
      0%, 100% {{ opacity: 1; }}
      50% {{ opacity: 0.3; }}
    }}

    .container {{
      max-width: 1400px;
      margin: 0 auto;
      padding: 28px 24px;
    }}

    .section-title {{
      font-size: 11px;
      font-weight: 600;
      letter-spacing: 1.5px;
      text-transform: uppercase;
      color: {COLORS['subtext']};
      margin-bottom: 16px;
      padding-bottom: 8px;
      border-bottom: 1px solid {COLORS['border']};
    }}

    .overview-grid {{
      display: grid;
      grid-template-columns: 320px 1fr;
      gap: 20px;
      margin-bottom: 32px;
    }}

    .card {{
      background: {COLORS['surface']};
      border: 1px solid {COLORS['border']};
      border-radius: 10px;
      padding: 20px 24px;
    }}

    .stats-row {{
      display: grid;
      grid-template-columns: repeat(3, 1fr);
      gap: 16px;
    }}
    .stat-box {{
      text-align: center;
      padding: 16px;
    }}
    .stat-val {{
      font-family: 'IBM Plex Mono', monospace;
      font-size: 32px;
      font-weight: 700;
      color: {COLORS['accent']};
    }}
    .stat-label {{
      font-size: 12px;
      color: {COLORS['subtext']};
      margin-top: 4px;
    }}

    .cards-grid {{
      display: flex;
      flex-wrap: wrap;
      gap: 16px;
      margin-bottom: 32px;
    }}

    .chart-section {{ margin-bottom: 32px; }}

    .table-card {{
      background: {COLORS['surface']};
      border: 1px solid {COLORS['border']};
      border-radius: 10px;
      padding: 20px 24px;
      margin-bottom: 32px;
    }}

    a {{ color: {COLORS['accent']}; }}
    a:hover {{ text-decoration: underline; }}

    .footer {{
      text-align: center;
      padding: 24px;
      color: {COLORS['subtext']};
      font-size: 12px;
      border-top: 1px solid {COLORS['border']};
    }}
    .footer span {{ color: {COLORS['accent']}; font-family: 'IBM Plex Mono', monospace; }}

    @media (max-width: 900px) {{
      .overview-grid {{ grid-template-columns: 1fr; }}
      .stats-row {{ grid-template-columns: repeat(2, 1fr); }}
    }}
  </style>
</head>
<body>

  <header class="topbar">
    <div class="topbar-logo">⬡ {DASHBOARD_TITLE}</div>
    <div class="topbar-meta">
      <span><span class="dot"></span> FinBERT Powered</span>
      <span>📊 {total_arts:,} articles</span>
      <span>🕐 {generated_at}</span>
    </div>
  </header>

  <main class="container">

    <!-- Overview Row -->
    <section style="margin-bottom:32px;">
      <div class="section-title">Market Overview — Last {lookback_days} Days</div>
      <div class="overview-grid">
        <div class="card">{gauge_html}</div>
        <div class="card">
          <div class="stats-row">
            <div class="stat-box">
              <div class="stat-val">{total_arts:,}</div>
              <div class="stat-label">Articles Analysed</div>
            </div>
            <div class="stat-box">
              <div class="stat-val" style="color:{'#00C896' if avg_score > 0.05 else '#FF4757' if avg_score < -0.05 else '#A0AEC0'};">
                {avg_score:+.3f}
              </div>
              <div class="stat-label">Composite Score</div>
            </div>
            <div class="stat-box">
              <div class="stat-val">{len(tickers)}</div>
              <div class="stat-label">Securities Tracked</div>
            </div>
          </div>
        </div>
      </div>
    </section>

    <!-- Ticker Cards -->
    <section style="margin-bottom:32px;">
      <div class="section-title">Per-Security Sentiment</div>
      <div class="cards-grid">{cards_html}</div>
    </section>

    <!-- Trend Charts -->
    <section class="chart-section">
      <div class="section-title">Sentiment Trends</div>
      <div class="card">{trend_html}</div>
    </section>

    <!-- Source Breakdown -->
    <section class="chart-section">
      <div class="section-title">Source Breakdown</div>
      <div class="card">{source_html}</div>
    </section>

    <!-- Headlines Table -->
    <section>
      <div class="section-title">Recent Headlines</div>
      <div class="table-card">{table_html}</div>
    </section>

  </main>

  <footer class="footer">
    Generated by <span>MarketSentimentAnalyzer</span> · FinBERT (ProsusAI) ·
    Sources: Reuters · CNBC · MarketWatch · Yahoo Finance · Google News · Reddit
  </footer>

</body>
</html>"""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html, encoding="utf-8")
    logger.info("Dashboard written → %s", output_path)
