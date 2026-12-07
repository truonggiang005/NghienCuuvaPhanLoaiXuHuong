"""Step 4: Evaluate BERT vs. Zero-shot/Few-shot LLM, run McNemar test, plot confusion matrices, and export summary.md."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import binomtest, chi2
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from common import LABELS, clean_text, resolve_path


def sanitize_md(text: str, max_len: int = 120) -> str:
    """Make arbitrary multilingual text safe for single-line markdown table cells."""
    cleaned = clean_text(text).replace("|", "\\|").replace("`", "'")
    if len(cleaned) > max_len:
        cleaned = cleaned[: max_len - 3] + "..."
    return cleaned


def compute_model_metrics(df: pd.DataFrame, pred_col: str) -> dict[str, Any]:
    """Compute Accuracy, Macro-F1, per-label F1, per-aspect F1, and invalid prediction stats."""
    y_true = df["gold"].astype(str).tolist()
    y_pred = df[pred_col].astype(str).tolist()

    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0))
    per_label_vals = f1_score(y_true, y_pred, labels=LABELS, average=None, zero_division=0)
    per_label_f1 = {label: float(val) for label, val in zip(LABELS, per_label_vals)}

    invalid_count = int(sum(1 for p in y_pred if p == "invalid"))
    invalid_rate = invalid_count / max(1, len(y_pred))

    per_aspect: dict[str, dict[str, float | int]] = {}
    for aspect, grp in df.groupby("aspect"):
        gt = grp["gold"].astype(str).tolist()
        gp = grp[pred_col].astype(str).tolist()
        present_labels = [lbl for lbl in LABELS if lbl in set(gt)]
        asp_f1 = float(
            f1_score(gt, gp, labels=present_labels or LABELS, average="macro", zero_division=0)
        )
        asp_acc = float(accuracy_score(gt, gp))
        per_aspect[str(aspect)] = {
            "n": int(len(grp)),
            "accuracy": asp_acc,
            "macro_f1": asp_f1,
        }

    return {
        "n": int(len(df)),
        "accuracy": acc,
        "macro_f1": macro_f1,
        "per_label_f1": per_label_f1,
        "invalid_count": invalid_count,
        "invalid_rate": invalid_rate,
        "per_aspect": per_aspect,
    }


def plot_confusion_matrix(
    y_true: list[str],
    y_pred: list[str],
    title: str,
    save_path: Path,
) -> None:
    """Save a confusion matrix heatmap with counts and row-normalized percentages."""
    has_invalid = any(p == "invalid" for p in y_pred)
    col_labels = [*LABELS, "invalid"] if has_invalid else list(LABELS)

    # Build rectangular matrix manually so invalid predictions appear as an explicit extra column
    row_idx = {lbl: i for i, lbl in enumerate(LABELS)}
    col_idx = {lbl: j for j, lbl in enumerate(col_labels)}
    mat = np.zeros((len(LABELS), len(col_labels)), dtype=int)
    for gt, pr in zip(y_true, y_pred):
        if gt in row_idx and pr in col_idx:
            mat[row_idx[gt], col_idx[pr]] += 1

    row_sums = np.maximum(mat.sum(axis=1, keepdims=True), 1)
    pct = (mat / row_sums) * 100.0
    annot = np.empty_like(mat, dtype=object)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            annot[i, j] = f"{mat[i, j]}\n({pct[i, j]:.1f}%)"

    fig, ax = plt.subplots(figsize=(6.5 if has_invalid else 5.5, 4.6))
    sns.heatmap(
        pct,
        annot=annot,
        fmt="",
        cmap="Blues",
        xticklabels=col_labels,
        yticklabels=LABELS,
        cbar_kws={"label": "Row %"},
        ax=ax,
    )
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("Gold Label")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(save_path, dpi=180)
    plt.close(fig)


def plot_model_comparison(metrics_by_model: dict[str, dict[str, Any]], save_path: Path) -> None:
    """Plot bar chart comparing Accuracy and Macro-F1 across evaluated models."""
    models = list(metrics_by_model.keys())
    accs = [metrics_by_model[m]["accuracy"] for m in models]
    f1s = [metrics_by_model[m]["macro_f1"] for m in models]

    x = np.arange(len(models))
    width = 0.34
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    b1 = ax.bar(x - width / 2, accs, width, label="Accuracy", color="#2b6cb0")
    b2 = ax.bar(x + width / 2, f1s, width, label="Macro-F1", color="#dd6b20")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.4f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylim(0, min(1.08, max([*accs, *f1s, 0.5]) + 0.12))
    ax.set_ylabel("Score")
    ax.set_title("Model Performance Comparison (Accuracy vs Macro-F1)")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(save_path, dpi=180)
    plt.close(fig)


def run_mcnemar_test(gold: pd.Series, pred_a: pd.Series, pred_b: pd.Series) -> dict[str, Any]:
    """Run exact binomial and continuity-corrected chi2 McNemar test between model A (BERT) and B (LLM)."""
    a_ok = (pred_a.astype(str) == gold.astype(str)).to_numpy()
    b_ok = (pred_b.astype(str) == gold.astype(str)).to_numpy()

    n11 = int(np.sum(a_ok & b_ok))
    n10 = int(np.sum(a_ok & ~b_ok))  # A right, B wrong
    n01 = int(np.sum(~a_ok & b_ok))  # A wrong, B right
    n00 = int(np.sum(~a_ok & ~b_ok))

    discordant = n01 + n10
    if discordant == 0:
        exact_p = 1.0
        chi2_stat = 0.0
        chi2_p = 1.0
    else:
        exact_p = float(binomtest(min(n01, n10), n=discordant, p=0.5, alternative="two-sided").pvalue)
        num = max(0.0, abs(n01 - n10) - 1.0) ** 2
        chi2_stat = float(num / discordant)
        chi2_p = float(chi2.sf(chi2_stat, df=1))

    return {
        "both_correct_n11": n11,
        "bert_right_llm_wrong_n10": n10,
        "bert_wrong_llm_right_n01": n01,
        "both_wrong_n00": n00,
        "discordant_total": discordant,
        "exact_binomial_p": exact_p,
        "chi2_corrected_stat": chi2_stat,
        "chi2_corrected_p": chi2_p,
        "significant_at_0_05": bool(exact_p < 0.05),
    }


def load_aligned_predictions(
    bert_path: Path,
    zeroshot_path: Path,
    fewshot_path: Path,
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Load available prediction CSVs and align them strictly on shared sample IDs."""
    sources: list[tuple[str, str, Path]] = [
        ("BERT", "pred_bert", bert_path),
        ("LLM Zero-Shot", "pred_zeroshot", zeroshot_path),
        ("LLM Few-Shot", "pred_fewshot", fewshot_path),
    ]
    loaded: list[tuple[str, str, pd.DataFrame]] = []
    for display_name, target_col, path in sources:
        if path.is_file():
            df = pd.read_csv(path)
            raw_col = "pred_bert" if target_col == "pred_bert" else "pred_llm"
            if raw_col not in df.columns:
                raise ValueError(f"Expected column '{raw_col}' in {path}")
            df = df.rename(columns={raw_col: target_col})
            loaded.append((display_name, target_col, df))

    if not loaded:
        raise FileNotFoundError("No prediction CSV files found in predictions directory.")

    base_name, base_col, base_df = loaded[0]
    merged = base_df[["id", "text", "aspect", "gold", base_col]].copy()
    merged["id"] = merged["id"].astype(str)
    merged["gold"] = merged["gold"].astype(str)

    model_cols = {base_name: base_col}
    for display_name, target_col, df in loaded[1:]:
        df_sub = df[["id", "gold", target_col]].copy()
        df_sub["id"] = df_sub["id"].astype(str)
        df_sub["gold"] = df_sub["gold"].astype(str)
        merged = merged.merge(df_sub, on="id", how="inner", suffixes=("", "_other"))
        if (merged["gold"] != merged["gold_other"]).any():
            raise ValueError(f"Gold label mismatch detected when aligning {display_name} on 'id'.")
        merged = merged.drop(columns=["gold_other"])
        model_cols[display_name] = target_col

    if len(merged) == 0:
        raise ValueError("Zero overlapping sample IDs across loaded prediction files.")

    return merged, model_cols


def build_summary_markdown(
    aligned_df: pd.DataFrame,
    model_cols: dict[str, str],
    metrics_by_model: dict[str, dict[str, Any]],
    mcnemar_res: dict[str, Any] | None,
    best_llm_name: str | None,
    bert_wrong_llm_right: pd.DataFrame | None,
    bert_right_llm_wrong: pd.DataFrame | None,
    bert_sys: dict[str, Any] | None,
    llm_sys: dict[str, Any] | None,
) -> str:
    """Render concise, evidence-grounded summary.md report in Vietnamese."""
    lines: list[str] = []
    lines.append("# Báo cáo So sánh BERT vs. LLM trên Dữ liệu Phân loại Xu hướng\n")
    lines.append(f"- **Số mẫu kiểm thử đối chiếu chung (aligned test IDs):** `{len(aligned_df):,}`")
    lines.append(f"- **Nhãn phân loại:** `{', '.join(LABELS)}`")
    lines.append(f"- **Số khía cạnh/danh mục (`aspect`):** `{aligned_df['aspect'].nunique()}`\n")

    lines.append("## 1. Tổng hợp Accuracy, Macro-F1 và F1 theo từng nhãn\n")
    lines.append("| Mô hình | N | Accuracy | Macro-F1 | F1 (low) | F1 (medium) | F1 (high) | Invalid |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for name, m in metrics_by_model.items():
        pl = m["per_label_f1"]
        lines.append(
            f"| {name} | {m['n']:,} | {m['accuracy']:.4f} | {m['macro_f1']:.4f} | "
            f"{pl['low']:.4f} | {pl['medium']:.4f} | {pl['high']:.4f} | "
            f"{m['invalid_count']} ({m['invalid_rate']*100:.2f}%) |"
        )
    lines.append("")

    lines.append("## 2. Macro-F1 theo từng Aspect (`category`)\n")
    aspects_sorted = sorted(
        aligned_df["aspect"].astype(str).unique(),
        key=lambda a: -metrics_by_model[next(iter(metrics_by_model))]["per_aspect"][a]["n"],
    )
    header_cols = ["Aspect", "N"] + [f"{m} F1" for m in metrics_by_model]
    lines.append("| " + " | ".join(header_cols) + " |")
    lines.append("|---|---:" + "|---:" * len(metrics_by_model) + "|")
    for asp in aspects_sorted:
        first_m = next(iter(metrics_by_model.values()))
        n_asp = first_m["per_aspect"][asp]["n"]
        vals = [f"{metrics_by_model[m]['per_aspect'][asp]['macro_f1']:.4f}" for m in metrics_by_model]
        lines.append(f"| {sanitize_md(asp, 40)} | {n_asp:,} | " + " | ".join(vals) + " |")
    lines.append("")

    lines.append("## 3. Kiểm định McNemar (BERT vs. LLM tốt nhất)\n")
    if mcnemar_res and best_llm_name:
        lines.append(f"- **LLM tốt nhất (theo Macro-F1):** `{best_llm_name}`")
        lines.append(
            f"- **Bảng 2×2:** Cả hai đúng = `{mcnemar_res['both_correct_n11']:,}`, "
            f"BERT đúng / LLM sai (`n10`) = `{mcnemar_res['bert_right_llm_wrong_n10']:,}`, "
            f"BERT sai / LLM đúng (`n01`) = `{mcnemar_res['bert_wrong_llm_right_n01']:,}`, "
            f"Cả hai sai = `{mcnemar_res['both_wrong_n00']:,}`"
        )
        lines.append(
            f"- **Exact binomial p-value:** `{mcnemar_res['exact_binomial_p']:.6g}` | "
            f"**Chi-squared (continuity-corrected):** `{mcnemar_res['chi2_corrected_stat']:.4f}` "
            f"(p = `{mcnemar_res['chi2_corrected_p']:.6g}`)"
        )
        sig_txt = "Có ý nghĩa thống kê (p < 0.05)" if mcnemar_res["significant_at_0_05"] else "Không có ý nghĩa thống kê (p >= 0.05)"
        lines.append(f"- **Kết luận kiểm định:** {sig_txt}\n")
    else:
        lines.append("- Cần có cả dự đoán của BERT và ít nhất một chế độ LLM để chạy kiểm định McNemar.\n")

    lines.append("## 4. Bảng so sánh chi phí, thời gian và tính tái lập\n")
    lines.append("| Hạng mục | BERT Fine-tune | LLM Zero-Shot | LLM Few-Shot (5 ví dụ) |")
    lines.append("|---|---|---|---|")

    def _fmt_bert(key: str, fmt: str = "{}", suffix: str = "") -> str:
        if not bert_sys or key not in bert_sys:
            return "N/A"
        return fmt.format(bert_sys[key]) + suffix

    def _fmt_llm(mode: str, key: str, fmt: str = "{}", suffix: str = "") -> str:
        if not llm_sys or mode not in llm_sys or key not in llm_sys[mode]:
            return "N/A"
        return fmt.format(llm_sys[mode][key]) + suffix

    lines.append(
        f"| Thời gian huấn luyện | {_fmt_bert('train_seconds', '{:.2f}', ' s')} | 0 s (không train) | 0 s (chỉ prompt) |"
    )
    lines.append(
        f"| Tốc độ suy luận / mẫu | {_fmt_bert('infer_ms_per_sample', '{:.3f}', ' ms')} | "
        f"{_fmt_llm('zeroshot', 'ms_per_sample', '{:.2f}', ' ms')} | "
        f"{_fmt_llm('fewshot', 'ms_per_sample', '{:.2f}', ' ms')} |"
    )
    if bert_sys and "gpu_name" in bert_sys:
        if bert_sys["gpu_name"] == "CPU":
            bert_hw = "CPU (VRAM `0.0 MB`)"
        else:
            bert_hw = f"GPU `{bert_sys['gpu_name']}` — VRAM `{_fmt_bert('peak_vram_mb', '{:.1f}', ' MB')}`"
    else:
        bert_hw = "N/A"

    lines.append(
        f"| Tài nguyên / Chi phí | {bert_hw} | "
        f"`{_fmt_llm('zeroshot', 'total_tokens', '{:,}', ' tok')}` ({_fmt_llm('zeroshot', 'estimated_cost_usd', '{:.4f}', ' USD')}) | "
        f"`{_fmt_llm('fewshot', 'total_tokens', '{:,}', ' tok')}` ({_fmt_llm('fewshot', 'estimated_cost_usd', '{:.4f}', ' USD')}) |"
    )
    lines.append(
        "| Tính tái lập | Cao (seed=42 cố định, trọng số local cố định) | "
        "Trung bình-Cao (`temperature=0`, phụ thuộc phiên bản model API & SQLite cache) | "
        "Trung bình-Cao (`temperature=0`, 5 ví dụ cố định seed=42 & SQLite cache) |"
    )
    lines.append("")

    if bert_wrong_llm_right is not None and bert_right_llm_wrong is not None and best_llm_name:
        best_col = model_cols[best_llm_name]
        lines.append(f"## 5. Phân tích lỗi: BERT sai nhưng {best_llm_name} đúng (tối đa 20 mẫu)\n")
        if len(bert_wrong_llm_right) == 0:
            lines.append("_Không có mẫu nào BERT sai mà LLM đúng._\n")
        else:
            lines.append("| # | ID | Aspect | Gold | BERT | LLM | Text |")
            lines.append("|---:|---|---|---|---|---|---|")
            for idx, (_, r) in enumerate(bert_wrong_llm_right.iterrows(), 1):
                lines.append(
                    f"| {idx} | `{r['id']}` | {sanitize_md(str(r['aspect']), 25)} | "
                    f"`{r['gold']}` | `{r['pred_bert']}` | `{r[best_col]}` | "
                    f"{sanitize_md(str(r['text']), 90)} |"
                )
            lines.append("")

        lines.append(f"## 6. Phân tích lỗi: BERT đúng nhưng {best_llm_name} sai (tối đa 20 mẫu)\n")
        if len(bert_right_llm_wrong) == 0:
            lines.append("_Không có mẫu nào BERT đúng mà LLM sai._\n")
        else:
            lines.append("| # | ID | Aspect | Gold | BERT | LLM | Text |")
            lines.append("|---:|---|---|---|---|---|---|")
            for idx, (_, r) in enumerate(bert_right_llm_wrong.iterrows(), 1):
                lines.append(
                    f"| {idx} | `{r['id']}` | {sanitize_md(str(r['aspect']), 25)} | "
                    f"`{r['gold']}` | `{r['pred_bert']}` | `{r[best_col]}` | "
                    f"{sanitize_md(str(r['text']), 90)} |"
                )
            lines.append("")

    lines.append("## 7. Nhận xét ngắn\n")
    best_overall = max(metrics_by_model.items(), key=lambda kv: kv[1]["macro_f1"])
    lines.append(
        f"- Trên tập đối chiếu `{len(aligned_df):,}` mẫu, mô hình đạt Macro-F1 cao nhất là "
        f"**{best_overall[0]}** (`Macro-F1 = {best_overall[1]['macro_f1']:.4f}`, "
        f"`Accuracy = {best_overall[1]['accuracy']:.4f}`)."
    )
    if "LLM Zero-Shot" in metrics_by_model and "LLM Few-Shot" in metrics_by_model:
        delta_fs = metrics_by_model["LLM Few-Shot"]["macro_f1"] - metrics_by_model["LLM Zero-Shot"]["macro_f1"]
        direction = "cải thiện" if delta_fs >= 0 else "giảm"
        lines.append(
            f"- So với Zero-Shot, bổ sung 5 ví dụ cân bằng nhãn (Few-Shot) làm Macro-F1 {direction} "
            f"`{delta_fs:+.4f}`."
        )
    if mcnemar_res and best_llm_name:
        lines.append(
            f"- Kiểm định McNemar giữa BERT và {best_llm_name} cho `p = {mcnemar_res['exact_binomial_p']:.4g}` "
            f"({mcnemar_res['bert_wrong_llm_right_n01']:,} mẫu BERT sai/LLM đúng vs. "
            f"{mcnemar_res['bert_right_llm_wrong_n10']:,} mẫu BERT đúng/LLM sai)."
        )
    lines.append(
        "- Biểu đồ confusion matrix và biểu đồ tổng hợp được lưu trong thư mục `results/figures/`."
    )
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare BERT and LLM predictions and generate summary/figures.")
    parser.add_argument("--predictions-dir", type=str, default="predictions", help="Directory with prediction CSVs.")
    parser.add_argument("--results-dir", type=str, default="results", help="Directory to output summary and figures.")
    parser.add_argument("--bert-file", type=str, default="bert_test.csv", help="BERT prediction CSV filename.")
    parser.add_argument("--zeroshot-file", type=str, default="llm_zeroshot.csv", help="LLM zero-shot CSV filename.")
    parser.add_argument("--fewshot-file", type=str, default="llm_fewshot.csv", help="LLM few-shot CSV filename.")
    parser.add_argument("--max-error-examples", type=int, default=20, help="Error examples per direction (default: 20).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pred_dir = resolve_path(args.predictions_dir)
    results_dir = resolve_path(args.results_dir)
    figures_dir = results_dir / "figures"
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    aligned_df, model_cols = load_aligned_predictions(
        pred_dir / args.bert_file,
        pred_dir / args.zeroshot_file,
        pred_dir / args.fewshot_file,
    )

    metrics_by_model: dict[str, dict[str, Any]] = {}
    slug_map = {
        "BERT": "bert",
        "LLM Zero-Shot": "llm_zeroshot",
        "LLM Few-Shot": "llm_fewshot",
    }

    y_true = aligned_df["gold"].astype(str).tolist()
    for name, col in model_cols.items():
        metrics_by_model[name] = compute_model_metrics(aligned_df, col)
        plot_confusion_matrix(
            y_true,
            aligned_df[col].astype(str).tolist(),
            title=f"Confusion Matrix — {name} (N={len(aligned_df):,})",
            save_path=figures_dir / f"cm_{slug_map[name]}.png",
        )

    plot_model_comparison(metrics_by_model, figures_dir / "model_comparison.png")

    llm_candidates = [m for m in ("LLM Few-Shot", "LLM Zero-Shot") if m in metrics_by_model]
    best_llm_name = (
        max(llm_candidates, key=lambda m: (metrics_by_model[m]["macro_f1"], metrics_by_model[m]["accuracy"]))
        if llm_candidates
        else None
    )

    mcnemar_res = None
    bert_wrong_llm_right_top = None
    bert_right_llm_wrong_top = None
    if "BERT" in model_cols and best_llm_name is not None:
        best_col = model_cols[best_llm_name]
        mcnemar_res = run_mcnemar_test(aligned_df["gold"], aligned_df["pred_bert"], aligned_df[best_col])

        bert_ok = aligned_df["pred_bert"].astype(str) == aligned_df["gold"].astype(str)
        llm_ok = aligned_df[best_col].astype(str) == aligned_df["gold"].astype(str)

        bw_lr = aligned_df[~bert_ok & llm_ok][["id", "aspect", "gold", "pred_bert", best_col, "text"]]
        br_lw = aligned_df[bert_ok & ~llm_ok][["id", "aspect", "gold", "pred_bert", best_col, "text"]]

        bw_lr.to_csv(results_dir / "bert_wrong_llm_right.csv", index=False, encoding="utf-8")
        br_lw.to_csv(results_dir / "bert_right_llm_wrong.csv", index=False, encoding="utf-8")

        bert_wrong_llm_right_top = bw_lr.head(args.max_error_examples)
        bert_right_llm_wrong_top = br_lw.head(args.max_error_examples)

    bert_sys = None
    if (pred_dir / "bert_metrics.json").is_file():
        with open(pred_dir / "bert_metrics.json", "r", encoding="utf-8") as f:
            bert_sys = json.load(f)

    llm_sys = None
    if (pred_dir / "llm_metrics.json").is_file():
        with open(pred_dir / "llm_metrics.json", "r", encoding="utf-8") as f:
            llm_sys = json.load(f)

    summary_md = build_summary_markdown(
        aligned_df=aligned_df,
        model_cols=model_cols,
        metrics_by_model=metrics_by_model,
        mcnemar_res=mcnemar_res,
        best_llm_name=best_llm_name,
        bert_wrong_llm_right=bert_wrong_llm_right_top,
        bert_right_llm_wrong=bert_right_llm_wrong_top,
        bert_sys=bert_sys,
        llm_sys=llm_sys,
    )
    summary_path = results_dir / "summary.md"
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(summary_md)

    report_json = {
        "aligned_samples": int(len(aligned_df)),
        "metrics_by_model": metrics_by_model,
        "best_llm": best_llm_name,
        "mcnemar_test": mcnemar_res,
        "bert_system_metrics": bert_sys,
        "llm_system_metrics": llm_sys,
    }
    with open(results_dir / "evaluation_report.json", "w", encoding="utf-8") as f:
        json.dump(report_json, f, ensure_ascii=False, indent=2)

    print(f"Evaluation complete on {len(aligned_df):,} aligned samples.")
    print(f"  Summary saved to: {summary_path}")
    print(f"  Figures saved to: {figures_dir}")


if __name__ == "__main__":
    main()
