"""Shared utilities, constants, seeding, and path resolution for the BERT vs. LLM comparison project."""

from __future__ import annotations

import os
import random
import re
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
LABELS: list[str] = ["low", "medium", "high"]
LABEL_TO_ID: dict[str, int] = {label: idx for idx, label in enumerate(LABELS)}
ID_TO_LABEL: dict[int, str] = {idx: label for idx, label in enumerate(LABELS)}
DEFAULT_SEED: int = 42
DEFAULT_ZIP_NAME: str = "Bộ dữ liệu nghiên cứu phân loại xu hướng.zip"

_WHITESPACE_RE = re.compile(r"\s+")


def set_seed(seed: int = DEFAULT_SEED) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch (if available)."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def clean_text(value: Any) -> str:
    """Normalize whitespace and handle missing values safely."""
    if value is None:
        return ""
    if isinstance(value, float) and np.isnan(value):
        return ""
    text = str(value).strip()
    if text.lower() in {"nan", "none", "null"}:
        return ""
    return _WHITESPACE_RE.sub(" ", text).strip()


def resolve_path(path_str: str | Path, base_dir: Path = PROJECT_ROOT) -> Path:
    """Resolve a path relative to project root when not already absolute."""
    p = Path(path_str)
    return p if p.is_absolute() else (base_dir / p).resolve()


def resolve_zip_path(cli_path: Optional[str] = None) -> Path:
    """Locate the dataset archive via CLI arg, DATA_ZIP_PATH env var, or relative project directory."""
    candidates: list[Path] = []
    if cli_path:
        candidates.append(resolve_path(cli_path))
    env_zip = os.environ.get("DATA_ZIP_PATH")
    if env_zip:
        candidates.append(resolve_path(env_zip))
    candidates.append(PROJECT_ROOT / DEFAULT_ZIP_NAME)
    candidates.extend(sorted(PROJECT_ROOT.glob("*.zip")))

    for candidate in candidates:
        if candidate.is_file():
            return candidate

    raise FileNotFoundError(
        "Dataset zip archive not found. Pass --zip-path, set DATA_ZIP_PATH, or place the .zip file "
        f"inside {PROJECT_ROOT}."
    )


def stratified_subsample(
    df: pd.DataFrame,
    max_samples: Optional[int],
    seed: int = DEFAULT_SEED,
    strata_cols: Sequence[str] = ("source", "aspect", "gold"),
) -> pd.DataFrame:
    """Deterministically subsample up to max_samples rows while preserving class/aspect proportions."""
    if max_samples is None or max_samples <= 0 or max_samples >= len(df):
        return df.reset_index(drop=True)

    from sklearn.model_selection import StratifiedShuffleSplit

    candidate_cols = [c for c in strata_cols if c in df.columns]
    stratify_series = None

    for k in range(len(candidate_cols), 0, -1):
        cols = candidate_cols[:k]
        key = df[cols].astype(str).agg("||".join, axis=1)
        counts = key.value_counts()
        # Need at least 2 samples per stratum for StratifiedShuffleSplit and >= n_classes total
        if (counts >= 2).all() and len(counts) <= max_samples:
            stratify_series = key
            break

    if stratify_series is None and "gold" in df.columns:
        counts = df["gold"].astype(str).value_counts()
        if (counts >= 2).all() and len(counts) <= max_samples:
            stratify_series = df["gold"].astype(str)

    if stratify_series is not None:
        splitter = StratifiedShuffleSplit(n_splits=1, train_size=max_samples, random_state=seed)
        chosen_idx, _ = next(splitter.split(df, stratify_series))
        sampled = df.iloc[sorted(chosen_idx)].reset_index(drop=True)
        return sampled

    return df.sample(n=max_samples, random_state=seed).sort_index().reset_index(drop=True)


def select_balanced_fewshot(
    train_df: pd.DataFrame,
    n_examples: int = 5,
    seed: int = DEFAULT_SEED,
    min_chars: int = 30,
    max_chars: int = 400,
) -> list[dict[str, str]]:
    """Select n_examples label-balanced examples from train_df deterministically."""
    if n_examples <= 0:
        return []

    rng = np.random.default_rng(seed)
    work_df = train_df.copy()
    work_df["_len"] = work_df["text"].astype(str).str.len()

    # Prefer concise, informative examples so few-shot prompts stay compact and readable
    preferred = work_df[(work_df["_len"] >= min_chars) & (work_df["_len"] <= max_chars)]
    pool_df = preferred if len(preferred) >= n_examples * 3 else work_df[work_df["_len"] > 0]

    # Allocate target counts per label as evenly as possible (e.g., 5 examples across 3 labels -> 2, 2, 1)
    base_count, rem = divmod(n_examples, len(LABELS))
    label_order = list(LABELS)
    rng.shuffle(label_order)
    target_counts = {
        label: base_count + (1 if idx < rem else 0)
        for idx, label in enumerate(label_order)
    }

    selected: list[dict[str, str]] = []
    has_source = "source" in pool_df.columns
    sources = sorted(pool_df["source"].unique().tolist()) if has_source else [None]

    for label in LABELS:
        need = target_counts[label]
        if need == 0:
            continue
        sub = pool_df[pool_df["gold"] == label]
        if len(sub) < need:
            sub = work_df[work_df["gold"] == label]

        chosen_rows: list[pd.Series] = []
        if has_source and len(sources) > 1 and need >= len(sources):
            # Spread examples across platforms when multiple sources are present
            for s_idx in range(need):
                src = sources[s_idx % len(sources)]
                src_sub = sub[sub["source"] == src]
                already_ids = {str(r["id"]) for r in chosen_rows}
                src_sub = src_sub[~src_sub["id"].astype(str).isin(already_ids)]
                if len(src_sub) > 0:
                    pick = src_sub.sample(n=1, random_state=seed + s_idx + LABEL_TO_ID[label] * 100).iloc[0]
                    chosen_rows.append(pick)
        while len(chosen_rows) < need and len(sub) > len(chosen_rows):
            already_ids = {str(r["id"]) for r in chosen_rows}
            avail = sub[~sub["id"].astype(str).isin(already_ids)]
            pick = avail.sample(n=1, random_state=seed + len(chosen_rows) + LABEL_TO_ID[label] * 1000).iloc[0]
            chosen_rows.append(pick)

        for row in chosen_rows:
            selected.append(
                {
                    "id": str(row["id"]),
                    "source": str(row["source"]) if "source" in row else "",
                    "aspect": clean_text(row.get("aspect", "")),
                    "text": clean_text(row["text"])[:max_chars],
                    "gold": str(row["gold"]),
                }
            )

    # Interleave labels so prompt examples are balanced in order too
    rng.shuffle(selected)
    return selected


def format_model_input(aspect: str, text: str) -> str:
    """Format aspect and text consistently across BERT and LLM."""
    aspect_clean = clean_text(aspect)
    text_clean = clean_text(text)
    if aspect_clean:
        return f"Category: {aspect_clean} | {text_clean}"
    return text_clean
