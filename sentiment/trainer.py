"""
FinBERT Fine-Tuning Pipeline.

Allows you to fine-tune ProsusAI/finbert on your own labelled dataset
to improve accuracy for your specific securities and news sources.

Label schema: positive=0, negative=1, neutral=2

Dataset format (CSV):
  text,label
  "Apple beats earnings expectations",positive
  "Fed raises rates sharply",negative
  "Markets hold steady ahead of NFP",neutral

Usage:
  python -m sentiment.trainer --data data/labels.csv --epochs 3
  python -m sentiment.trainer --data data/labels.csv --epochs 5 --output models/finbert-custom
"""

import logging
import os
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup,
)
from tqdm import tqdm

logger = logging.getLogger(__name__)

LABEL2ID = {"positive": 0, "negative": 1, "neutral": 2}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}


# ─── Dataset ─────────────────────────────────────────────────────────────────

class SentimentDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len: int = 512):
        self.encodings = tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=max_len,
            return_tensors="pt",
        )
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            "input_ids":      self.encodings["input_ids"][idx],
            "attention_mask": self.encodings["attention_mask"][idx],
            "labels":         self.labels[idx],
        }


# ─── Training helpers ─────────────────────────────────────────────────────────

def load_dataset(csv_path: Path) -> Tuple[list, list]:
    """
    Load a CSV with 'text' and 'label' columns.
    Returns (texts, label_ids).
    """
    df = pd.read_csv(csv_path)
    required = {"text", "label"}
    if not required.issubset(df.columns):
        raise ValueError(f"CSV must have columns: {required}. Found: {df.columns.tolist()}")

    df["label"] = df["label"].str.strip().str.lower()
    unknown = set(df["label"].unique()) - set(LABEL2ID.keys())
    if unknown:
        raise ValueError(f"Unknown labels in dataset: {unknown}. Expected: {set(LABEL2ID.keys())}")

    texts     = df["text"].fillna("").tolist()
    label_ids = [LABEL2ID[l] for l in df["label"]]
    logger.info(
        "Loaded %d samples — pos=%d neg=%d neu=%d",
        len(texts),
        label_ids.count(0), label_ids.count(1), label_ids.count(2),
    )
    return texts, label_ids


def _train_epoch(model, loader, optimizer, scheduler, device) -> float:
    model.train()
    total_loss = 0.0
    for batch in tqdm(loader, desc="  Train", unit="batch"):
        optimizer.zero_grad()
        input_ids      = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels         = batch["labels"].to(device)

        outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        loss    = outputs.loss
        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()
        total_loss += loss.item()

    return total_loss / len(loader)


def _eval_epoch(model, loader, device) -> Tuple[float, float]:
    model.eval()
    total_loss  = 0.0
    correct     = 0
    total       = 0

    with torch.no_grad():
        for batch in tqdm(loader, desc="  Eval ", unit="batch"):
            input_ids      = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels         = batch["labels"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            total_loss += outputs.loss.item()

            preds   = outputs.logits.argmax(dim=-1)
            correct += (preds == labels).sum().item()
            total   += labels.size(0)

    return total_loss / len(loader), correct / total


# ─── Main fine-tuning function ────────────────────────────────────────────────

def fine_tune(
    data_path: Path,
    output_dir: Path,
    base_model: str = "ProsusAI/finbert",
    epochs: int = 3,
    batch_size: int = 8,
    learning_rate: float = 2e-5,
    max_len: int = 256,
    test_size: float = 0.15,
    seed: int = 42,
) -> Path:
    """
    Fine-tune FinBERT on a labelled CSV. Saves the model to output_dir.
    Returns the path to the saved model.
    """
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Fine-tuning on %s", device)

    # ── Load data ─────────────────────────────────────────────────────────────
    texts, labels = load_dataset(data_path)

    X_train, X_val, y_train, y_val = train_test_split(
        texts, labels, test_size=test_size, random_state=seed, stratify=labels
    )
    logger.info("Train: %d | Val: %d", len(X_train), len(X_val))

    # ── Tokeniser + model ─────────────────────────────────────────────────────
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    model     = AutoModelForSequenceClassification.from_pretrained(
        base_model,
        num_labels=3,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
        ignore_mismatched_sizes=True,
    )
    model.to(device)

    train_ds = SentimentDataset(X_train, y_train, tokenizer, max_len)
    val_ds   = SentimentDataset(X_val,   y_val,   tokenizer, max_len)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False)

    # ── Optimiser + scheduler ─────────────────────────────────────────────────
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    total_steps    = len(train_loader) * epochs
    warmup_steps   = total_steps // 10
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )

    # ── Training loop ─────────────────────────────────────────────────────────
    best_val_acc = 0.0
    best_epoch   = 0
    history      = []

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Starting fine-tuning for %d epochs …", epochs)
    for epoch in range(1, epochs + 1):
        logger.info("\nEpoch %d / %d", epoch, epochs)
        train_loss             = _train_epoch(model, train_loader, optimizer, scheduler, device)
        val_loss, val_acc      = _eval_epoch(model, val_loader, device)

        logger.info(
            "  train_loss=%.4f | val_loss=%.4f | val_acc=%.4f",
            train_loss, val_loss, val_acc,
        )
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "val_acc": val_acc})

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch   = epoch
            model.save_pretrained(str(output_dir))
            tokenizer.save_pretrained(str(output_dir))
            logger.info("  ✓ Best model saved (val_acc=%.4f)", val_acc)

    # ── Save training history ─────────────────────────────────────────────────
    hist_df = pd.DataFrame(history)
    hist_df.to_csv(output_dir / "training_history.csv", index=False)
    logger.info("\nFine-tuning complete. Best epoch: %d (val_acc=%.4f)", best_epoch, best_val_acc)
    logger.info("Model saved to: %s", output_dir)
    logger.info("To use: set FINBERT_MODEL = '%s' in config/settings.py", output_dir)

    return output_dir


# ─── CLI ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-8s %(message)s")

    parser = argparse.ArgumentParser(description="Fine-tune FinBERT on labelled financial text")
    parser.add_argument("--data",    required=True,                     help="Path to labels.csv")
    parser.add_argument("--output",  default="models/finbert-custom",   help="Output directory")
    parser.add_argument("--model",   default="ProsusAI/finbert",        help="Base model")
    parser.add_argument("--epochs",  type=int,   default=3)
    parser.add_argument("--batch",   type=int,   default=8)
    parser.add_argument("--lr",      type=float, default=2e-5)
    parser.add_argument("--max-len", type=int,   default=256)
    args = parser.parse_args()

    fine_tune(
        data_path=Path(args.data),
        output_dir=Path(args.output),
        base_model=args.model,
        epochs=args.epochs,
        batch_size=args.batch,
        learning_rate=args.lr,
        max_len=args.max_len,
    )
