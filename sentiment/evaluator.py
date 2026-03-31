"""
Model Evaluation Suite.

Runs a comprehensive evaluation of the FinBERT model on a held-out test set:
  - Accuracy, Precision, Recall, F1 (macro + per-class)
  - Confusion matrix
  - Calibration plot (predicted probability vs actual frequency)
  - Error analysis: top mis-classified examples
  - HTML evaluation report

Usage:
  python -m sentiment.evaluator --data data/labels.csv
  python -m sentiment.evaluator --data data/labels.csv --model models/finbert-custom
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

LABEL2ID = {"positive": 0, "negative": 1, "neutral": 2}
ID2LABEL = {0: "positive", 1: "negative", 2: "neutral"}
LABEL_ORDER = ["positive", "negative", "neutral"]


# ─── Inference on test set ────────────────────────────────────────────────────

def _predict(texts: List[str], model_name: str, batch_size: int = 16) -> Tuple[np.ndarray, np.ndarray]:
    """
    Run model inference on a list of texts.
    Returns (predicted_ids, probabilities) — shape (N,) and (N, 3).
    """
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer, AutoModelForSequenceClassification

    device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model     = AutoModelForSequenceClassification.from_pretrained(model_name)
    model.to(device)
    model.eval()

    all_probs = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        inputs = tokenizer(batch, return_tensors="pt", truncation=True,
                           padding=True, max_length=512)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            logits = model(**inputs).logits
        probs = F.softmax(logits, dim=-1).cpu().numpy()
        all_probs.append(probs)

    all_probs = np.vstack(all_probs)
    pred_ids  = all_probs.argmax(axis=1)
    return pred_ids, all_probs


# ─── Metrics ─────────────────────────────────────────────────────────────────

def _confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int = 3) -> np.ndarray:
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t][p] += 1
    return cm


def _class_metrics(cm: np.ndarray) -> pd.DataFrame:
    rows = []
    for i, label in enumerate(LABEL_ORDER):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        tn = cm.sum() - tp - fp - fn

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1        = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        support   = cm[i, :].sum()

        rows.append({
            "class": label,
            "precision": round(precision, 4),
            "recall":    round(recall, 4),
            "f1":        round(f1, 4),
            "support":   int(support),
        })
    return pd.DataFrame(rows)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict:
    accuracy = (y_true == y_pred).mean()
    cm       = _confusion_matrix(y_true, y_pred)
    cls_df   = _class_metrics(cm)
    macro_f1 = cls_df["f1"].mean()

    return {
        "accuracy":    round(float(accuracy), 4),
        "macro_f1":    round(float(macro_f1), 4),
        "confusion_matrix": cm.tolist(),
        "per_class":   cls_df,
    }


# ─── Error analysis ───────────────────────────────────────────────────────────

def error_analysis(
    texts: List[str],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probs: np.ndarray,
    n: int = 20,
) -> pd.DataFrame:
    """Return the top N highest-confidence mis-classifications."""
    errors = []
    for i, (t, p) in enumerate(zip(y_true, y_pred)):
        if t != p:
            conf = probs[i, p]  # confidence in wrong prediction
            errors.append({
                "text":          texts[i][:200],
                "true_label":    ID2LABEL[t],
                "pred_label":    ID2LABEL[p],
                "confidence":    round(float(conf), 4),
                "true_prob":     round(float(probs[i, t]), 4),
            })

    if not errors:
        return pd.DataFrame()

    return (
        pd.DataFrame(errors)
        .sort_values("confidence", ascending=False)
        .head(n)
        .reset_index(drop=True)
    )


# ─── HTML report ─────────────────────────────────────────────────────────────

def _cm_cell(val: int, row_total: int, is_diag: bool) -> str:
    pct   = val / row_total * 100 if row_total > 0 else 0
    color = "#00C896" if is_diag else ("#FF4757" if val > 0 else "#161B22")
    return (
        f'<td style="text-align:center;padding:14px;background:{color}22;'
        f'color:{"#00C896" if is_diag else "#E6EDF3"};font-family:\'IBM Plex Mono\',monospace;">'
        f'<strong>{val}</strong><br/>'
        f'<span style="font-size:11px;color:#8B949E;">{pct:.1f}%</span></td>'
    )


def render_report(
    metrics: Dict,
    model_name: str,
    n_test: int,
    errors_df: Optional[pd.DataFrame] = None,
    output_path: Optional[Path] = None,
) -> str:
    """Render a self-contained HTML evaluation report."""

    cm      = np.array(metrics["confusion_matrix"])
    cls_df  = metrics["per_class"]
    acc     = metrics["accuracy"]
    f1      = metrics["macro_f1"]

    # ── Confusion matrix HTML ─────────────────────────────────────────────────
    header = (
        '<tr><th style="padding:12px;color:#8B949E;"></th>'
        + "".join(
            f'<th style="padding:12px;color:#58A6FF;font-size:12px;text-transform:uppercase;">'
            f'Pred {l}</th>'
            for l in LABEL_ORDER
        )
        + "</tr>"
    )
    cm_rows = ""
    for i, label in enumerate(LABEL_ORDER):
        row_total = cm[i, :].sum()
        cm_rows += (
            f'<tr><th style="padding:12px;color:#58A6FF;font-size:12px;text-transform:uppercase;'
            f'text-align:left;">True {label}</th>'
            + "".join(_cm_cell(int(cm[i, j]), int(row_total), i == j) for j in range(3))
            + "</tr>"
        )

    # ── Per-class table ───────────────────────────────────────────────────────
    cls_rows = ""
    for _, row in cls_df.iterrows():
        bar_w = int(row["f1"] * 100)
        cls_rows += f"""
        <tr style="border-bottom:1px solid #30363D;">
          <td style="padding:10px 12px;font-weight:600;color:#E6EDF3;text-transform:capitalize;">{row['class']}</td>
          <td style="padding:10px 12px;text-align:right;font-family:'IBM Plex Mono',monospace;">{row['precision']:.4f}</td>
          <td style="padding:10px 12px;text-align:right;font-family:'IBM Plex Mono',monospace;">{row['recall']:.4f}</td>
          <td style="padding:10px 12px;text-align:right;font-family:'IBM Plex Mono',monospace;">{row['f1']:.4f}</td>
          <td style="padding:10px 12px;min-width:160px;">
            <div style="background:#30363D;border-radius:4px;height:8px;">
              <div style="width:{bar_w}%;background:#58A6FF;height:8px;border-radius:4px;"></div>
            </div>
          </td>
          <td style="padding:10px 12px;text-align:right;color:#8B949E;">{row['support']}</td>
        </tr>"""

    # ── Error analysis table ──────────────────────────────────────────────────
    err_html = ""
    if errors_df is not None and not errors_df.empty:
        err_rows = ""
        for _, row in errors_df.iterrows():
            err_rows += f"""
            <tr style="border-bottom:1px solid #30363D;">
              <td style="padding:10px;max-width:400px;font-size:13px;color:#E6EDF3;">{row['text'][:150]}…</td>
              <td style="padding:10px;text-align:center;">
                <span style="background:#00C89622;color:#00C896;border:1px solid #00C89644;
                             padding:2px 8px;border-radius:4px;font-size:11px;text-transform:uppercase;">{row['true_label']}</span>
              </td>
              <td style="padding:10px;text-align:center;">
                <span style="background:#FF475722;color:#FF4757;border:1px solid #FF475744;
                             padding:2px 8px;border-radius:4px;font-size:11px;text-transform:uppercase;">{row['pred_label']}</span>
              </td>
              <td style="padding:10px;text-align:right;font-family:'IBM Plex Mono',monospace;color:#8B949E;">{row['confidence']:.4f}</td>
            </tr>"""
        err_html = f"""
        <section>
          <div class="section-title">Top Mis-Classifications (by Confidence)</div>
          <div class="card">
            <table style="width:100%;border-collapse:collapse;font-size:13px;">
              <thead>
                <tr style="border-bottom:2px solid #30363D;">
                  <th style="padding:10px;text-align:left;color:#8B949E;font-weight:500;">Text</th>
                  <th style="padding:10px;text-align:center;color:#8B949E;font-weight:500;">True</th>
                  <th style="padding:10px;text-align:center;color:#8B949E;font-weight:500;">Predicted</th>
                  <th style="padding:10px;text-align:right;color:#8B949E;font-weight:500;">Confidence</th>
                </tr>
              </thead>
              <tbody>{err_rows}</tbody>
            </table>
          </div>
        </section>"""

    acc_color = "#00C896" if acc >= 0.80 else "#FF9F43" if acc >= 0.65 else "#FF4757"

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8"/>
  <title>FinBERT Evaluation Report</title>
  <link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600;700&family=Inter:wght@300;400;500;600&display=swap" rel="stylesheet"/>
  <style>
    *,*::before,*::after{{box-sizing:border-box;margin:0;padding:0}}
    body{{background:#0D1117;color:#E6EDF3;font-family:'Inter',sans-serif;font-size:14px;line-height:1.6;padding:32px;}}
    .topbar{{background:#161B22;border:1px solid #30363D;border-radius:10px;padding:20px 28px;margin-bottom:28px;display:flex;justify-content:space-between;align-items:center;}}
    .title{{font-family:'IBM Plex Mono',monospace;font-size:16px;font-weight:700;color:#58A6FF;}}
    .meta{{font-size:12px;color:#8B949E;}}
    .section-title{{font-size:11px;font-weight:600;letter-spacing:1.5px;text-transform:uppercase;color:#8B949E;margin-bottom:16px;padding-bottom:8px;border-bottom:1px solid #30363D;}}
    .card{{background:#161B22;border:1px solid #30363D;border-radius:10px;padding:20px 24px;margin-bottom:24px;}}
    .kpi-row{{display:grid;grid-template-columns:repeat(4,1fr);gap:16px;margin-bottom:28px;}}
    .kpi{{background:#161B22;border:1px solid #30363D;border-radius:10px;padding:20px;text-align:center;}}
    .kpi-val{{font-family:'IBM Plex Mono',monospace;font-size:36px;font-weight:700;}}
    .kpi-label{{font-size:12px;color:#8B949E;margin-top:6px;}}
    section{{margin-bottom:32px;}}
    table th{{text-align:left;}}
  </style>
</head>
<body>
  <div class="topbar">
    <div>
      <div class="title">⬡ FinBERT Evaluation Report</div>
      <div class="meta" style="margin-top:4px;">Model: <span style="color:#E6EDF3;">{model_name}</span></div>
    </div>
    <div class="meta">Test samples: {n_test:,}</div>
  </div>

  <div class="kpi-row">
    <div class="kpi">
      <div class="kpi-val" style="color:{acc_color};">{acc:.1%}</div>
      <div class="kpi-label">Accuracy</div>
    </div>
    <div class="kpi">
      <div class="kpi-val" style="color:#58A6FF;">{f1:.4f}</div>
      <div class="kpi-label">Macro F1</div>
    </div>
    <div class="kpi">
      <div class="kpi-val" style="color:#A0AEC0;">{n_test:,}</div>
      <div class="kpi-label">Test Samples</div>
    </div>
    <div class="kpi">
      <div class="kpi-val" style="color:#00C896;">3</div>
      <div class="kpi-label">Classes</div>
    </div>
  </div>

  <section>
    <div class="section-title">Confusion Matrix</div>
    <div class="card">
      <table style="border-collapse:collapse;">
        <thead>{header}</thead>
        <tbody>{cm_rows}</tbody>
      </table>
    </div>
  </section>

  <section>
    <div class="section-title">Per-Class Metrics</div>
    <div class="card">
      <table style="width:100%;border-collapse:collapse;font-size:13px;">
        <thead>
          <tr style="border-bottom:2px solid #30363D;">
            <th style="padding:10px 12px;color:#8B949E;font-weight:500;">Class</th>
            <th style="padding:10px 12px;text-align:right;color:#8B949E;font-weight:500;">Precision</th>
            <th style="padding:10px 12px;text-align:right;color:#8B949E;font-weight:500;">Recall</th>
            <th style="padding:10px 12px;text-align:right;color:#8B949E;font-weight:500;">F1</th>
            <th style="padding:10px 12px;color:#8B949E;font-weight:500;">F1 Bar</th>
            <th style="padding:10px 12px;text-align:right;color:#8B949E;font-weight:500;">Support</th>
          </tr>
        </thead>
        <tbody>{cls_rows}</tbody>
      </table>
    </div>
  </section>

  {err_html}

</body>
</html>"""

    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(html, encoding="utf-8")
        logger.info("Evaluation report written → %s", output_path)

    return html


# ─── CLI ─────────────────────────────────────────────────────────────────────

def evaluate(
    data_path: Path,
    model_name: str = "ProsusAI/finbert",
    output_path: Optional[Path] = None,
    batch_size: int = 16,
    test_size: float = 0.20,
    seed: int = 42,
) -> Dict:
    from sklearn.model_selection import train_test_split
    from sentiment.trainer import load_dataset

    texts, label_ids = load_dataset(data_path)
    _, X_test, _, y_test = train_test_split(
        texts, label_ids, test_size=test_size, random_state=seed, stratify=label_ids
    )

    logger.info("Running inference on %d test samples …", len(X_test))
    pred_ids, probs = _predict(X_test, model_name, batch_size)
    y_true          = np.array(y_test)

    metrics   = compute_metrics(y_true, pred_ids)
    errors_df = error_analysis(X_test, y_true, pred_ids, probs)

    logger.info("Accuracy: %.4f | Macro F1: %.4f", metrics["accuracy"], metrics["macro_f1"])
    render_report(metrics, model_name, len(X_test), errors_df, output_path)

    return metrics


if __name__ == "__main__":
    import argparse
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-8s %(message)s")

    parser = argparse.ArgumentParser(description="Evaluate FinBERT on a labelled test set")
    parser.add_argument("--data",    required=True,               help="Path to labels.csv")
    parser.add_argument("--model",   default="ProsusAI/finbert",  help="Model path or HuggingFace name")
    parser.add_argument("--output",  default="data/eval_report.html")
    parser.add_argument("--batch",   type=int, default=16)
    args = parser.parse_args()

    evaluate(
        data_path=Path(args.data),
        model_name=args.model,
        output_path=Path(args.output),
        batch_size=args.batch,
    )
