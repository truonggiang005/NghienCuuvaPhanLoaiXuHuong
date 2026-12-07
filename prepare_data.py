"""Step 1: Inspect the dataset archive, extract text + labels (ignoring images), and build 80/10/10 splits."""

from __future__ import annotations

import argparse
import io
import json
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from common import (
    DEFAULT_SEED,
    LABELS,
    clean_text,
    resolve_path,
    resolve_zip_path,
    select_balanced_fewshot,
    set_seed,
)


def guess_language_bucket(text: str) -> str:
    """Rough Unicode-script heuristic for dataset reporting only."""
    if not text:
        return "empty"
    if any("\u4e00" <= ch <= "\u9fff" for ch in text):
        return "zh"
    vi_chars = "ăâđêôơưáàảãạắằẳẵặấầẩẫậéèẻẽẹếềểễệíìỉĩịóòỏõọốồổỗộớờởỡợúùủũụứừửữựýỳỷỹỵ"
    lower = text.lower()
    if any(ch in vi_chars for ch in lower):
        return "vi"
    if any("\u0430" <= ch <= "\u044f" for ch in lower):
        return "ru"
    if any("\u3040" <= ch <= "\u30ff" for ch in text):
        return "ja"
    if any("\uac00" <= ch <= "\ud7af" for ch in text):
        return "ko"
    return "en/latin/other"


def _find_zip_member(zf: zipfile.ZipFile, suffix: str) -> str:
    matches = [name for name in zf.namelist() if name.endswith(suffix)]
    if not matches:
        raise FileNotFoundError(f"Expected entry ending with '{suffix}' inside {zf.filename}")
    return matches[0]


def load_smtpd_dataframe(zf: zipfile.ZipFile) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load deduplicated text + 30-day popularity scores from SMTPD basic_view_pn.csv."""
    member_name = _find_zip_member(zf, "basic_view_pn.csv")
    day_cols = [f"Day {i}" for i in range(1, 31)]
    usecols = ["video_id", "category", "title", "tags", "description", *day_cols]

    with zf.open(member_name) as raw_file:
        df = pd.read_csv(raw_file, usecols=usecols)

    raw_rows = len(df)
    df = df.drop_duplicates(subset=["video_id"], keep="first").reset_index(drop=True)
    dedup_rows = len(df)

    df["raw_score"] = df[day_cols].astype(np.float64).mean(axis=1)
    titles = df["title"].map(clean_text)
    tags = df["tags"].map(clean_text)
    descs = df["description"].map(clean_text)

    combined_texts: list[str] = []
    for title, tag, desc in zip(titles, tags, descs):
        parts: list[str] = []
        if title:
            parts.append(f"Title: {title}")
        if tag:
            parts.append(f"Tags: {tag}")
        if desc:
            parts.append(f"Description: {desc}")
        combined_texts.append(" | ".join(parts) if parts else "[EMPTY]")

    out = pd.DataFrame(
        {
            "id": "smtpd_" + df["video_id"].astype(str),
            "source": "smtpd",
            "aspect": df["category"].map(clean_text),
            "text": combined_texts,
            "raw_score": df["raw_score"].astype(np.float64),
        }
    )

    stats = {
        "member": member_name,
        "raw_rows": int(raw_rows),
        "dedup_unique_rows": int(dedup_rows),
        "duplicate_video_ids_removed": int(raw_rows - dedup_rows),
        "target_definition": "Mean of Day 1..Day 30 log-popularity scores",
        "raw_score_summary": {
            "min": float(out["raw_score"].min()),
            "q33": float(np.quantile(out["raw_score"], 1 / 3)),
            "median": float(out["raw_score"].median()),
            "q67": float(np.quantile(out["raw_score"], 2 / 3)),
            "max": float(out["raw_score"].max()),
        },
        "aspect_counts": out["aspect"].value_counts().to_dict(),
    }
    return out, stats


def load_smpd_dataframe(zf: zipfile.ZipFile) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load labeled SMPD metadata + continuous labels from train_allmetadata_json.zip."""
    train_zip_member = _find_zip_member(zf, "train_allmetadata_json.zip")
    test_zip_member = _find_zip_member(zf, "test_allmetadata_json.zip")

    with zf.open(train_zip_member) as raw_zip:
        buf = io.BytesIO(raw_zip.read())

    with zipfile.ZipFile(buf, "r") as nzf:
        txts = json.load(nzf.open("train_allmetadata_json/train_text.json"))
        cats = json.load(nzf.open("train_allmetadata_json/train_category.json"))
        with nzf.open("train_allmetadata_json/train_label.txt") as lf:
            labels = [float(line.strip()) for line in io.TextIOWrapper(lf, encoding="utf-8") if line.strip()]

    if not (len(txts) == len(cats) == len(labels)):
        raise ValueError(
            f"SMPD length mismatch: text={len(txts)}, category={len(cats)}, labels={len(labels)}"
        )

    # Verify whether SMPD test archive contains any labels
    with zf.open(test_zip_member) as raw_test_zip:
        test_buf = io.BytesIO(raw_test_zip.read())
    with zipfile.ZipFile(test_buf, "r") as tzf:
        test_files = [n for n in tzf.namelist() if not n.startswith("__MACOSX") and not n.endswith("/")]
        test_texts = json.load(tzf.open("test_allmetadata_json/test_text.json"))
        test_has_labels = any("label" in n.lower() for n in test_files)

    ids: list[str] = []
    aspects: list[str] = []
    combined_texts: list[str] = []
    for txt_obj, cat_obj in zip(txts, cats):
        uid = clean_text(txt_obj.get("Uid", ""))
        pid = clean_text(txt_obj.get("Pid", ""))
        ids.append(f"smpd_{uid}_{pid}")

        aspect = clean_text(cat_obj.get("Category", "")) or "Unknown"
        aspects.append(aspect)

        title = clean_text(txt_obj.get("Title", ""))
        alltags = clean_text(txt_obj.get("Alltags", ""))
        subcat = clean_text(cat_obj.get("Subcategory", ""))
        concept = clean_text(cat_obj.get("Concept", ""))
        parts: list[str] = []
        if title:
            parts.append(f"Title: {title}")
        if alltags:
            parts.append(f"Tags: {alltags}")
        if subcat and subcat != aspect:
            parts.append(f"Subcategory: {subcat}")
        if concept:
            parts.append(f"Concept: {concept}")
        combined_texts.append(" | ".join(parts) if parts else "[EMPTY]")

    out = pd.DataFrame(
        {
            "id": ids,
            "source": "smpd",
            "aspect": aspects,
            "text": combined_texts,
            "raw_score": np.asarray(labels, dtype=np.float64),
        }
    )

    stats = {
        "member": train_zip_member,
        "labeled_rows": int(len(out)),
        "unique_ids": int(out["id"].nunique()),
        "unlabeled_test_member": test_zip_member,
        "unlabeled_test_rows": int(len(test_texts)),
        "unlabeled_test_has_labels": bool(test_has_labels),
        "target_definition": "SMPD popularity score from train_label.txt",
        "raw_score_summary": {
            "min": float(out["raw_score"].min()),
            "q33": float(np.quantile(out["raw_score"], 1 / 3)),
            "median": float(out["raw_score"].median()),
            "q67": float(np.quantile(out["raw_score"], 2 / 3)),
            "max": float(out["raw_score"].max()),
        },
        "aspect_counts": out["aspect"].value_counts().to_dict(),
    }
    return out, stats


def build_stratify_key(df: pd.DataFrame) -> pd.Series:
    """Create a fine-grained stratification key while guaranteeing >= 10 items per stratum for 80/10/10 split."""
    deciles = pd.Series(index=df.index, dtype="object")
    for src, grp in df.groupby("source"):
        binned = pd.qcut(grp["raw_score"], q=10, labels=False, duplicates="drop")
        deciles.loc[grp.index] = binned.astype(str)

    fine_key = df["source"].astype(str) + "|" + df["aspect"].astype(str) + "|" + deciles.astype(str)
    counts = fine_key.value_counts()
    rare_fine = set(counts[counts < 10].index)
    if not rare_fine:
        return fine_key

    med_key = df["source"].astype(str) + "|" + df["aspect"].astype(str)
    resolved = fine_key.where(~fine_key.isin(rare_fine), med_key)
    med_counts = resolved.value_counts()
    rare_med = set(med_counts[med_counts < 10].index)
    if rare_med:
        resolved = resolved.where(~resolved.isin(rare_med), df["source"].astype(str))
    return resolved


def assign_train_tertile_labels(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, list[float]]]:
    """Fit per-source tertile thresholds strictly on train_df (zero leakage) and label all splits."""
    thresholds: dict[str, list[float]] = {}
    for src in sorted(train_df["source"].unique()):
        src_scores = train_df.loc[train_df["source"] == src, "raw_score"].to_numpy()
        q1, q2 = np.quantile(src_scores, [1 / 3, 2 / 3]).tolist()
        thresholds[src] = [float(q1), float(q2)]

    def _apply(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        gold = np.empty(len(out), dtype=object)
        for src, (q1, q2) in thresholds.items():
            mask = (out["source"] == src).to_numpy()
            scores = out.loc[mask, "raw_score"].to_numpy()
            labels = np.where(scores <= q1, LABELS[0], np.where(scores <= q2, LABELS[1], LABELS[2]))
            gold[mask] = labels
        out["gold"] = gold
        return out

    return _apply(train_df), _apply(val_df), _apply(test_df), thresholds


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare 80/10/10 text+label splits from dataset archive.")
    parser.add_argument("--zip-path", type=str, default=None, help="Path to the dataset .zip archive.")
    parser.add_argument("--output-dir", type=str, default="data/splits", help="Directory for output splits.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Random seed (default: 42).")
    parser.add_argument("--num-fewshot", type=int, default=5, help="Number of balanced few-shot examples.")
    parser.add_argument("--force", action="store_true", help="Regenerate splits even if files already exist.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    zip_path = resolve_zip_path(args.zip_path)
    output_dir = resolve_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_path = output_dir / "train.csv"
    val_path = output_dir / "val.csv"
    test_path = output_dir / "test.csv"
    fewshot_path = output_dir / "fewshot_examples.json"
    report_path = output_dir / "dataset_report.json"

    if not args.force and all(p.is_file() for p in (train_path, val_path, test_path, fewshot_path)):
        print(f"Existing splits found in {output_dir}. Use --force to regenerate.")
        for split_name, path in [("train", train_path), ("val", val_path), ("test", test_path)]:
            df_existing = pd.read_csv(path)
            print(f"  {split_name}: {len(df_existing)} rows, labels={df_existing['gold'].value_counts().to_dict()}")
        return

    print(f"Reading archive (text & labels only, ignoring images): {zip_path.name}")
    with zipfile.ZipFile(zip_path, "r") as zf:
        archive_entries = [
            {"filename": info.filename, "size_bytes": info.file_size}
            for info in zf.infolist()
        ]
        smtpd_df, smtpd_stats = load_smtpd_dataframe(zf)
        smpd_df, smpd_stats = load_smpd_dataframe(zf)

    full_df = pd.concat([smtpd_df, smpd_df], ignore_index=True)
    if full_df["id"].nunique() != len(full_df):
        full_df = full_df.drop_duplicates(subset=["id"], keep="first").reset_index(drop=True)

    strat_key = build_stratify_key(full_df)
    train_raw, temp_raw, _, strat_temp = train_test_split(
        full_df,
        strat_key,
        test_size=0.20,
        random_state=args.seed,
        stratify=strat_key,
    )
    val_raw, test_raw = train_test_split(
        temp_raw,
        test_size=0.50,
        random_state=args.seed,
        stratify=strat_temp,
    )

    train_df, val_df, test_df, thresholds = assign_train_tertile_labels(
        train_raw.reset_index(drop=True),
        val_raw.reset_index(drop=True),
        test_raw.reset_index(drop=True),
    )

    cols = ["id", "source", "aspect", "text", "raw_score", "gold"]
    train_df[cols].to_csv(train_path, index=False, encoding="utf-8")
    val_df[cols].to_csv(val_path, index=False, encoding="utf-8")
    test_df[cols].to_csv(test_path, index=False, encoding="utf-8")

    fewshot_examples = select_balanced_fewshot(train_df, n_examples=args.num_fewshot, seed=args.seed)
    with open(fewshot_path, "w", encoding="utf-8") as f:
        json.dump(fewshot_examples, f, ensure_ascii=False, indent=2)

    lang_counts = full_df["text"].map(guess_language_bucket).value_counts().to_dict()
    report = {
        "archive_name": zip_path.name,
        "archive_entries": archive_entries,
        "seed": args.seed,
        "split_ratio": "80/10/10",
        "split_reason": (
            "Archive contains no pre-made labeled train/val/test split across all labeled data "
            "(SMTPD has raw CSV only; SMPD test_allmetadata_json.zip has no ground-truth labels)."
        ),
        "labels": LABELS,
        "label_discretization": (
            "Per-source tertiles (low <= q33.33 < medium <= q66.67 < high) fitted strictly on train split"
        ),
        "train_tertile_thresholds": thresholds,
        "columns": cols,
        "total_labeled_samples": int(len(full_df)),
        "language_script_distribution": lang_counts,
        "splits": {
            "train": {
                "rows": int(len(train_df)),
                "label_counts": train_df["gold"].value_counts().to_dict(),
                "source_counts": train_df["source"].value_counts().to_dict(),
            },
            "val": {
                "rows": int(len(val_df)),
                "label_counts": val_df["gold"].value_counts().to_dict(),
                "source_counts": val_df["source"].value_counts().to_dict(),
            },
            "test": {
                "rows": int(len(test_df)),
                "label_counts": test_df["gold"].value_counts().to_dict(),
                "source_counts": test_df["source"].value_counts().to_dict(),
            },
        },
        "aspect_total_counts": full_df["aspect"].value_counts().to_dict(),
        "sources": {"smtpd": smtpd_stats, "smpd": smpd_stats},
        "fewshot_examples_count": len(fewshot_examples),
        "fewshot_label_counts": pd.Series([ex["gold"] for ex in fewshot_examples]).value_counts().to_dict(),
    }
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("Data preparation complete:")
    print(f"  Total labeled samples: {len(full_df):,}")
    print(f"  Train: {len(train_df):,} | Val: {len(val_df):,} | Test: {len(test_df):,}")
    print(f"  Thresholds (train-fitted): {thresholds}")
    print(f"  Train labels: {report['splits']['train']['label_counts']}")
    print(f"  Val labels:   {report['splits']['val']['label_counts']}")
    print(f"  Test labels:  {report['splits']['test']['label_counts']}")
    print(f"  Saved to: {output_dir}")


if __name__ == "__main__":
    main()
