"""
FinBERT sentiment inference engine.
Model: ProsusAI/finbert (HuggingFace)
Labels: positive | negative | neutral
Composite score = positive_prob - negative_prob  (range: -1 to +1)
"""

import logging
from typing import List, Dict, Optional

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from tqdm import tqdm

logger = logging.getLogger(__name__)

# FinBERT label order as per ProsusAI model config
LABEL_MAP = {0: "positive", 1: "negative", 2: "neutral"}


class FinBERTAnalyzer:
    """
    Singleton-style FinBERT wrapper.
    Load once, run inference in batches for efficiency.
    """

    def __init__(self, model_name: str = "ProsusAI/finbert", batch_size: int = 16):
        self.model_name = model_name
        self.batch_size = batch_size
        self.device     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._loaded    = False
        self.tokenizer  = None
        self.model      = None

    def load(self) -> None:
        """Download and load FinBERT. Call once at startup."""
        if self._loaded:
            return
        logger.info("Loading FinBERT (%s) on %s …", self.model_name, self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model     = AutoModelForSequenceClassification.from_pretrained(self.model_name)
        self.model.to(self.device)
        self.model.eval()
        self._loaded = True
        logger.info("FinBERT loaded.")

    def _infer_batch(self, texts: List[str]) -> List[Dict]:
        """Run a single batch through FinBERT."""
        inputs = self.tokenizer(
            texts,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=512,
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            logits = self.model(**inputs).logits

        probs = F.softmax(logits, dim=-1).cpu().tolist()

        results = []
        for prob in probs:
            pos, neg, neu = prob[0], prob[1], prob[2]
            dominant_idx  = prob.index(max(prob))
            results.append({
                "label":    LABEL_MAP[dominant_idx],
                "score":    round(pos - neg, 4),   # composite sentiment score
                "positive": round(pos, 4),
                "negative": round(neg, 4),
                "neutral":  round(neu, 4),
            })
        return results

    def analyze(self, texts: List[str]) -> List[Dict]:
        """
        Analyze a list of texts. Returns one sentiment dict per text.
        Handles batching and progress display automatically.
        """
        if not self._loaded:
            self.load()

        all_results = []
        batches = [
            texts[i : i + self.batch_size]
            for i in range(0, len(texts), self.batch_size)
        ]

        for batch in tqdm(batches, desc="FinBERT inference", unit="batch"):
            try:
                all_results.extend(self._infer_batch(batch))
            except Exception as e:
                logger.warning("Batch inference failed: %s — using neutral fallback", e)
                all_results.extend(
                    [{"label": "neutral", "score": 0.0, "positive": 0.33,
                      "negative": 0.33, "neutral": 0.34}]
                    * len(batch)
                )

        return all_results

    def analyze_one(self, text: str) -> Dict:
        """Convenience wrapper for single-text inference."""
        return self.analyze([text])[0]


def score_articles(
    articles: List[Dict],
    analyzer: FinBERTAnalyzer,
) -> List[Dict]:
    """
    Given a list of article dicts (with id, ticker, title, body),
    run FinBERT on title + first 256 chars of body and return score records.
    """
    if not articles:
        return []

    # Build inference text: title is the strongest signal; body provides context
    texts = []
    for art in articles:
        title = art.get("title", "") or ""
        body  = (art.get("body", "") or "")[:256]
        texts.append(f"{title}. {body}".strip())

    sentiments = analyzer.analyze(texts)

    scores = []
    for art, sent in zip(articles, sentiments):
        scores.append({
            "article_id": art["id"],
            "ticker":     art.get("ticker"),
            "label":      sent["label"],
            "score":      sent["score"],
            "positive":   sent["positive"],
            "negative":   sent["negative"],
            "neutral":    sent["neutral"],
        })

    return scores
