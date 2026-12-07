"""Step 2: Fine-tune a BERT baseline and export test predictions, latency, and VRAM metrics."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from common import (
    DEFAULT_SEED,
    ID_TO_LABEL,
    LABEL_TO_ID,
    LABELS,
    clean_text,
    resolve_path,
    set_seed,
    stratified_subsample,
)


def maybe_segment_vietnamese(texts: list[str], enabled: bool) -> list[str]:
    """Optionally apply underthesea word segmentation (required for PhoBERT)."""
    if not enabled:
        return texts
    try:
        from underthesea import word_tokenize
    except ImportError as exc:
        raise ImportError(
            "Vietnamese word segmentation was enabled (e.g., for vinai/phobert-base-v2), "
            "but 'underthesea' is not installed. Run: pip install underthesea"
        ) from exc

    return [word_tokenize(t, format="text") if t else "" for t in texts]


class TextClassificationDataset(Dataset):
    """Dataset yielding (aspect, text, label_id) items."""

    def __init__(self, df: pd.DataFrame) -> None:
        self.aspects = [clean_text(x)[:64] for x in df["aspect"].tolist()]
        self.texts = [clean_text(x) for x in df["text"].tolist()]
        self.labels = [LABEL_TO_ID[str(x)] for x in df["gold"].tolist()]

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> tuple[str, str, int]:
        return self.aspects[idx], self.texts[idx], self.labels[idx]


def make_collate_fn(tokenizer: Any, max_len: int):
    """Build dynamic-padding collate function pairing aspect and text."""

    def collate_fn(batch: list[tuple[str, str, int]]) -> dict[str, torch.Tensor]:
        aspects = [item[0] if item[0] else "General" for item in batch]
        texts = [item[1] for item in batch]
        labels = torch.tensor([item[2] for item in batch], dtype=torch.long)
        encoded = tokenizer(
            aspects,
            texts,
            truncation="only_second",
            max_length=max_len,
            padding=True,
            return_tensors="pt",
        )
        encoded["labels"] = labels
        return encoded

    return collate_fn


@torch.no_grad()
def evaluate_model(
    model: Any,
    loader: DataLoader,
    device: torch.device,
    use_fp16: bool,
) -> tuple[float, float, list[int], list[int]]:
    """Run evaluation and return (accuracy, macro_f1, y_true, y_pred)."""
    model.eval()
    y_true: list[int] = []
    y_pred: list[int] = []
    amp_device = "cuda" if device.type == "cuda" else "cpu"

    for batch in loader:
        labels = batch["labels"]
        inputs = {k: v.to(device, non_blocking=True) for k, v in batch.items() if k != "labels"}
        with torch.amp.autocast(amp_device, enabled=use_fp16):
            outputs = model(**inputs)
            preds = outputs.logits.argmax(dim=-1)
        y_true.extend(labels.tolist())
        y_pred.extend(preds.cpu().tolist())

    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    return acc, macro_f1, y_true, y_pred


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune BERT baseline for trend classification.")
    parser.add_argument("--splits-dir", type=str, default="data/splits", help="Directory with train/val/test CSVs.")
    parser.add_argument("--output-dir", type=str, default="predictions", help="Directory for test predictions.")
    parser.add_argument("--model-save-dir", type=str, default="models/bert_best", help="Best checkpoint directory.")
    parser.add_argument(
        "--model-name",
        type=str,
        default="bert-base-multilingual-cased",
        help="HuggingFace model ID (default: bert-base-multilingual-cased; also supports vinai/phobert-base-v2).",
    )
    parser.add_argument("--lr", type=float, default=2e-5, help="Learning rate (default: 2e-5).")
    parser.add_argument("--batch-size", type=int, default=16, help="Training batch size (default: 16).")
    parser.add_argument("--eval-batch-size", type=int, default=32, help="Eval/test batch size (default: 32).")
    parser.add_argument("--epochs", type=int, default=4, help="Training epochs (default: 4).")
    parser.add_argument("--max-len", type=int, default=256, help="Max token length (default: 256).")
    parser.add_argument("--weight-decay", type=float, default=0.01, help="AdamW weight decay.")
    parser.add_argument("--warmup-ratio", type=float, default=0.1, help="Linear warmup ratio.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Random seed (default: 42).")
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader worker processes.")
    parser.add_argument("--no-fp16", action="store_true", help="Disable CUDA mixed precision.")
    parser.add_argument(
        "--vi-word-segment",
        action="store_true",
        help="Force underthesea Vietnamese word segmentation (auto-enabled for PhoBERT).",
    )
    parser.add_argument("--max-train-samples", type=int, default=None, help="Optional stratified train cap.")
    parser.add_argument("--max-val-samples", type=int, default=None, help="Optional stratified val cap.")
    parser.add_argument("--max-test-samples", type=int, default=None, help="Optional stratified test cap.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    splits_dir = resolve_path(args.splits_dir)
    output_dir = resolve_path(args.output_dir)
    model_save_dir = resolve_path(args.model_save_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_save_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(splits_dir / "train.csv")
    val_df = pd.read_csv(splits_dir / "val.csv")
    test_df = pd.read_csv(splits_dir / "test.csv")

    train_df = stratified_subsample(train_df, args.max_train_samples, seed=args.seed)
    val_df = stratified_subsample(val_df, args.max_val_samples, seed=args.seed)
    test_df = stratified_subsample(test_df, args.max_test_samples, seed=args.seed)

    use_vi_seg = args.vi_word_segment or ("phobert" in args.model_name.lower())
    if use_vi_seg:
        print("Applying Vietnamese word segmentation with underthesea...")
        train_df["text"] = maybe_segment_vietnamese(train_df["text"].fillna("").tolist(), True)
        val_df["text"] = maybe_segment_vietnamese(val_df["text"].fillna("").tolist(), True)
        test_df["text"] = maybe_segment_vietnamese(test_df["text"].fillna("").tolist(), True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_fp16 = (device.type == "cuda") and (not args.no_fp16)
    print(f"Device: {device} | fp16: {use_fp16} | Model: {args.model_name}")
    print(f"Samples -> train: {len(train_df):,}, val: {len(val_df):,}, test: {len(test_df):,}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=len(LABELS),
        id2label=ID_TO_LABEL,
        label2id=LABEL_TO_ID,
    ).to(device)

    collate_fn = make_collate_fn(tokenizer, args.max_len)
    train_loader = DataLoader(
        TextClassificationDataset(train_df),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        TextClassificationDataset(val_df),
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=(device.type == "cuda"),
    )
    test_loader = DataLoader(
        TextClassificationDataset(test_df),
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=(device.type == "cuda"),
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = max(1, len(train_loader) * args.epochs)
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)
    amp_device = "cuda" if device.type == "cuda" else "cpu"

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    best_val_f1 = -1.0
    best_epoch = 0
    history: list[dict[str, float | int]] = []
    train_start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        progress = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}", leave=True)
        for batch in progress:
            optimizer.zero_grad(set_to_none=True)
            inputs = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with torch.amp.autocast(amp_device, enabled=use_fp16):
                outputs = model(**inputs)
                loss = outputs.loss

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            running_loss += float(loss.item())
            progress.set_postfix(loss=f"{loss.item():.4f}")

        avg_loss = running_loss / max(1, len(train_loader))
        val_acc, val_macro_f1, _, _ = evaluate_model(model, val_loader, device, use_fp16)
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(avg_loss, 6),
                "val_accuracy": round(val_acc, 6),
                "val_macro_f1": round(val_macro_f1, 6),
            }
        )
        print(
            f"Epoch {epoch}/{args.epochs} - train_loss={avg_loss:.4f} | "
            f"val_acc={val_acc:.4f} | val_macro_f1={val_macro_f1:.4f}"
        )

        if val_macro_f1 > best_val_f1:
            best_val_f1 = val_macro_f1
            best_epoch = epoch
            model.save_pretrained(model_save_dir)
            tokenizer.save_pretrained(model_save_dir)
            print(f"  -> Saved new best checkpoint to {model_save_dir} (val_macro_f1={best_val_f1:.4f})")

    train_seconds = time.perf_counter() - train_start
    train_peak_vram_mb = (
        torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else 0.0
    )

    # Load best checkpoint and evaluate on test set
    best_model = AutoModelForSequenceClassification.from_pretrained(model_save_dir).to(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    infer_start = time.perf_counter()
    test_acc, test_macro_f1, y_true, y_pred = evaluate_model(best_model, test_loader, device, use_fp16)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    infer_seconds = time.perf_counter() - infer_start

    infer_peak_vram_mb = (
        torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else 0.0
    )
    peak_vram_mb = max(train_peak_vram_mb, infer_peak_vram_mb)
    infer_ms_per_sample = (infer_seconds * 1000.0) / max(1, len(test_df))

    pred_df = pd.DataFrame(
        {
            "id": test_df["id"].astype(str),
            "text": test_df["text"].astype(str),
            "aspect": test_df["aspect"].astype(str),
            "gold": [ID_TO_LABEL[idx] for idx in y_true],
            "pred_bert": [ID_TO_LABEL[idx] for idx in y_pred],
        }
    )
    pred_path = output_dir / "bert_test.csv"
    pred_df.to_csv(pred_path, index=False, encoding="utf-8")

    metrics: dict[str, Any] = {
        "model_name": args.model_name,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "fp16": use_fp16,
        "seed": args.seed,
        "hyperparameters": {
            "lr": args.lr,
            "batch_size": args.batch_size,
            "eval_batch_size": args.eval_batch_size,
            "epochs": args.epochs,
            "max_len": args.max_len,
            "weight_decay": args.weight_decay,
            "warmup_ratio": args.warmup_ratio,
            "vi_word_segment": use_vi_seg,
        },
        "sample_counts": {
            "train": int(len(train_df)),
            "val": int(len(val_df)),
            "test": int(len(test_df)),
        },
        "best_epoch": best_epoch,
        "best_val_macro_f1": round(best_val_f1, 6),
        "test_accuracy": round(test_acc, 6),
        "test_macro_f1": round(test_macro_f1, 6),
        "train_seconds": round(train_seconds, 3),
        "infer_seconds": round(infer_seconds, 3),
        "infer_ms_per_sample": round(infer_ms_per_sample, 4),
        "peak_vram_mb": round(peak_vram_mb, 2),
        "history": history,
    }
    metrics_path = output_dir / "bert_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    print(f"BERT test complete: acc={test_acc:.4f}, macro_f1={test_macro_f1:.4f}")
    print(f"  Train time: {train_seconds:.2f}s | Infer: {infer_ms_per_sample:.3f} ms/sample | Peak VRAM: {peak_vram_mb:.1f} MB")
    print(f"  Saved predictions to {pred_path} and metrics to {metrics_path}")


if __name__ == "__main__":
    main()
