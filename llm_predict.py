"""Step 3: Run zero-shot and few-shot LLM prediction with strict JSON output, retry, caching, and cost logging."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Optional

import pandas as pd
from dotenv import load_dotenv
from tqdm.auto import tqdm

from common import (
    DEFAULT_SEED,
    LABELS,
    clean_text,
    resolve_path,
    select_balanced_fewshot,
    set_seed,
    stratified_subsample,
)

PROMPT_VERSION = "v1.0"
VALID_LABEL_SET = set(LABELS)

# Optional default price lookup (USD per 1M tokens) when LLM_INPUT_COST_PER_1M / LLM_OUTPUT_COST_PER_1M are unset
DEFAULT_MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1-nano": (0.10, 0.40),
    "gemini-2.0-flash": (0.10, 0.40),
    "gemini-2.5-flash": (0.15, 0.60),
}

SYSTEM_PROMPT = (
    "You are an expert social media popularity classification system. "
    "Given a post's platform/category (aspect) and its text metadata (title, tags, description/subcategory/concept), "
    "predict its relative popularity tier within that platform as exactly one of: "
    '"low", "medium", or "high".\n'
    "Rules:\n"
    '1. Respond with ONLY a valid JSON object of the exact form: {"label": "<low|medium|high>"}.\n'
    "2. Do not output any explanation, markdown fences, comments, or extra keys."
)

RETRY_REMINDER = (
    "Your previous output could not be parsed as valid JSON with an allowed label. "
    'Return ONLY raw JSON matching {"label": "low"}, {"label": "medium"}, or {"label": "high"}.'
)

_FENCE_RE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL | re.IGNORECASE)


def parse_strict_json_label(raw_text: str) -> Optional[str]:
    """Parse strict JSON containing only a valid label in {'low','medium','high'}."""
    if not raw_text:
        return None
    cleaned = raw_text.strip()
    fence_match = _FENCE_RE.match(cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError:
        return None

    if not isinstance(payload, dict) or "label" not in payload:
        return None
    if any(k != "label" for k in payload.keys()):
        return None

    label = str(payload["label"]).strip().lower()
    return label if label in VALID_LABEL_SET else None


def format_user_query(aspect: str, text: str, max_text_chars: int) -> str:
    aspect_clean = clean_text(aspect) or "General"
    text_clean = clean_text(text)[:max_text_chars]
    return f"Aspect/Category: {aspect_clean}\nContent: {text_clean}"


def build_messages(
    aspect: str,
    text: str,
    fewshot_examples: list[dict[str, str]] | None,
    max_text_chars: int,
) -> list[dict[str, str]]:
    """Construct fixed zero-shot or few-shot chat messages."""
    messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    if fewshot_examples:
        for ex in fewshot_examples:
            messages.append(
                {
                    "role": "user",
                    "content": format_user_query(ex["aspect"], ex["text"], max_text_chars),
                }
            )
            messages.append(
                {
                    "role": "assistant",
                    "content": json.dumps({"label": ex["gold"]}, ensure_ascii=False),
                }
            )
    messages.append(
        {
            "role": "user",
            "content": format_user_query(aspect, text, max_text_chars),
        }
    )
    return messages


def resolve_llm_config(args: argparse.Namespace) -> dict[str, Any]:
    """Read API key, model name, base URL, and optional pricing strictly from environment / CLI."""
    load_dotenv()

    api_key = (
        os.environ.get("LLM_API_KEY")
        or os.environ.get("OPENAI_API_KEY")
        or os.environ.get("GEMINI_API_KEY")
        or ""
    ).strip()
    model = (
        args.model
        or os.environ.get("LLM_MODEL")
        or os.environ.get("OPENAI_MODEL")
        or os.environ.get("GEMINI_MODEL")
        or ""
    ).strip()
    base_url = (
        args.base_url
        or os.environ.get("LLM_BASE_URL")
        or os.environ.get("OPENAI_BASE_URL")
        or ""
    ).strip()

    provider = args.provider
    if provider == "auto":
        if os.environ.get("GEMINI_API_KEY") and not base_url and not os.environ.get("OPENAI_API_KEY"):
            provider = "gemini"
        else:
            provider = "openai"

    if not args.dry_run_prompts:
        if not api_key:
            raise EnvironmentError(
                "Missing LLM API key. Set LLM_API_KEY (or OPENAI_API_KEY / GEMINI_API_KEY) in environment or .env."
            )
        if not model:
            raise EnvironmentError(
                "Missing LLM model name. Set LLM_MODEL (or OPENAI_MODEL / GEMINI_MODEL) or pass --model."
            )

    in_cost = os.environ.get("LLM_INPUT_COST_PER_1M")
    out_cost = os.environ.get("LLM_OUTPUT_COST_PER_1M")
    if in_cost is not None and out_cost is not None:
        pricing = (float(in_cost), float(out_cost))
        pricing_source = "env"
    else:
        matched = next(
            (price for name, price in DEFAULT_MODEL_PRICING_PER_1M.items() if name in model.lower()),
            (0.0, 0.0),
        )
        pricing = matched
        pricing_source = "builtin_estimate" if matched != (0.0, 0.0) else "unset"

    return {
        "provider": provider,
        "api_key": api_key,
        "model": model or "UNSET_MODEL",
        "base_url": base_url or None,
        "input_cost_per_1m": pricing[0],
        "output_cost_per_1m": pricing[1],
        "pricing_source": pricing_source,
    }


class PredictionCache:
    """Thread-safe SQLite cache keyed by mode, model, prompt version, sample_id, and input hash."""

    def __init__(self, db_path: Path) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.db_path = db_path
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS llm_cache (
                    cache_key TEXT PRIMARY KEY,
                    mode TEXT NOT NULL,
                    model TEXT NOT NULL,
                    sample_id TEXT NOT NULL,
                    pred_llm TEXT NOT NULL,
                    raw_response TEXT,
                    retried INTEGER NOT NULL,
                    prompt_tokens INTEGER NOT NULL,
                    completion_tokens INTEGER NOT NULL,
                    total_tokens INTEGER NOT NULL,
                    created_at REAL NOT NULL
                )
                """
            )
            conn.commit()

    @staticmethod
    def make_key(mode: str, model: str, sample_id: str, messages: list[dict[str, str]]) -> str:
        payload = json.dumps(
            {"mode": mode, "model": model, "version": PROMPT_VERSION, "id": sample_id, "messages": messages},
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def get(self, cache_key: str) -> Optional[dict[str, Any]]:
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute(
                """
                SELECT pred_llm, raw_response, retried, prompt_tokens, completion_tokens, total_tokens
                FROM llm_cache WHERE cache_key = ?
                """,
                (cache_key,),
            ).fetchone()
        if row is None:
            return None
        return {
            "pred_llm": row[0],
            "raw_response": row[1],
            "retried": int(row[2]),
            "prompt_tokens": int(row[3]),
            "completion_tokens": int(row[4]),
            "total_tokens": int(row[5]),
            "cached": True,
        }

    def put(
        self,
        cache_key: str,
        mode: str,
        model: str,
        sample_id: str,
        result: dict[str, Any],
    ) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO llm_cache (
                    cache_key, mode, model, sample_id, pred_llm, raw_response,
                    retried, prompt_tokens, completion_tokens, total_tokens, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    cache_key,
                    mode,
                    model,
                    sample_id,
                    result["pred_llm"],
                    result.get("raw_response", ""),
                    int(result["retried"]),
                    int(result["prompt_tokens"]),
                    int(result["completion_tokens"]),
                    int(result["total_tokens"]),
                    time.time(),
                ),
            )
            conn.commit()


def call_chat_api(
    cfg: dict[str, Any],
    messages: list[dict[str, str]],
    temperature: float,
    seed: int,
    max_retries_transient: int = 3,
) -> tuple[str, int, int, int]:
    """Invoke OpenAI-compatible or Gemini API with transient rate-limit backoff."""
    last_err: Optional[Exception] = None
    for attempt in range(max_retries_transient):
        try:
            if cfg["provider"] == "gemini":
                from google import genai
                from google.genai import types

                client = genai.Client(api_key=cfg["api_key"])
                system_txt = messages[0]["content"]
                contents = []
                for msg in messages[1:]:
                    role = "model" if msg["role"] == "assistant" else "user"
                    contents.append(types.Content(role=role, parts=[types.Part.from_text(msg["content"])]))
                resp = client.models.generate_content(
                    model=cfg["model"],
                    contents=contents,
                    config=types.GenerateContentConfig(
                        system_instruction=system_txt,
                        temperature=temperature,
                        response_mime_type="application/json",
                    ),
                )
                text = resp.text or ""
                usage = getattr(resp, "usage_metadata", None)
                pt = int(getattr(usage, "prompt_token_count", 0) or 0)
                ct = int(getattr(usage, "candidates_token_count", 0) or 0)
                tt = int(getattr(usage, "total_token_count", pt + ct) or (pt + ct))
                return text, pt, ct, tt

            from openai import OpenAI

            client_kwargs: dict[str, Any] = {"api_key": cfg["api_key"]}
            if cfg["base_url"]:
                client_kwargs["base_url"] = cfg["base_url"]
            client = OpenAI(**client_kwargs)

            create_kwargs: dict[str, Any] = {
                "model": cfg["model"],
                "messages": messages,
                "temperature": temperature,
                "max_tokens": 32,
                "seed": seed,
            }
            # Try JSON mode when supported; fall back cleanly if endpoint rejects response_format
            try:
                resp = client.chat.completions.create(
                    **create_kwargs,
                    response_format={"type": "json_object"},
                )
            except Exception as rf_exc:
                if "response_format" in str(rf_exc).lower():
                    resp = client.chat.completions.create(**create_kwargs)
                else:
                    raise

            text = (resp.choices[0].message.content or "").strip()
            usage = getattr(resp, "usage", None)
            pt = int(getattr(usage, "prompt_tokens", 0) or 0)
            ct = int(getattr(usage, "completion_tokens", 0) or 0)
            tt = int(getattr(usage, "total_tokens", pt + ct) or (pt + ct))
            return text, pt, ct, tt
        except Exception as exc:
            last_err = exc
            if attempt < max_retries_transient - 1:
                time.sleep(2**attempt)

    raise RuntimeError(f"API request failed after {max_retries_transient} transient retries: {last_err}") from last_err


def predict_one_sample(
    sample_id: str,
    aspect: str,
    text: str,
    mode: str,
    fewshot_examples: list[dict[str, str]] | None,
    cfg: dict[str, Any],
    cache: PredictionCache,
    temperature: float,
    seed: int,
    max_text_chars: int,
) -> dict[str, Any]:
    """Predict a single sample with cache lookup and strict 1-retry JSON parse fallback."""
    messages = build_messages(aspect, text, fewshot_examples, max_text_chars)
    cache_key = cache.make_key(mode, cfg["model"], sample_id, messages)
    cached = cache.get(cache_key)
    if cached is not None:
        return cached

    raw1, pt1, ct1, tt1 = call_chat_api(cfg, messages, temperature=temperature, seed=seed)
    label = parse_strict_json_label(raw1)
    retried = 0
    raw_final = raw1
    pt_total, ct_total, tt_total = pt1, ct1, tt1

    if label is None:
        retried = 1
        retry_messages = [
            *messages,
            {"role": "assistant", "content": raw1 or "{}"},
            {"role": "user", "content": RETRY_REMINDER},
        ]
        raw2, pt2, ct2, tt2 = call_chat_api(cfg, retry_messages, temperature=temperature, seed=seed)
        pt_total += pt2
        ct_total += ct2
        tt_total += tt2
        raw_final = raw2
        label = parse_strict_json_label(raw2) or "invalid"

    result = {
        "pred_llm": label,
        "raw_response": raw_final,
        "retried": retried,
        "prompt_tokens": pt_total,
        "completion_tokens": ct_total,
        "total_tokens": tt_total,
        "cached": False,
    }
    cache.put(cache_key, mode, cfg["model"], sample_id, result)
    return result


def run_mode(
    mode: str,
    test_df: pd.DataFrame,
    fewshot_examples: list[dict[str, str]] | None,
    cfg: dict[str, Any],
    cache: PredictionCache,
    output_dir: Path,
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Run zero-shot or few-shot prediction across test_df and save CSV + metrics."""
    rows = test_df.to_dict("records")
    results: list[Optional[dict[str, Any]]] = [None] * len(rows)

    start_time = time.perf_counter()
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        future_map = {
            pool.submit(
                predict_one_sample,
                str(row["id"]),
                str(row["aspect"]),
                str(row["text"]),
                mode,
                fewshot_examples,
                cfg,
                cache,
                args.temperature,
                args.seed,
                args.max_text_chars,
            ): idx
            for idx, row in enumerate(rows)
        }
        for future in tqdm(as_completed(future_map), total=len(rows), desc=f"LLM {mode}"):
            idx = future_map[future]
            results[idx] = future.result()

    elapsed = time.perf_counter() - start_time

    preds = [r["pred_llm"] for r in results]
    cache_hits = sum(1 for r in results if r["cached"])
    retries = sum(r["retried"] for r in results)
    invalid_count = sum(1 for p in preds if p == "invalid")
    prompt_tokens = sum(r["prompt_tokens"] for r in results)
    completion_tokens = sum(r["completion_tokens"] for r in results)
    total_tokens = sum(r["total_tokens"] for r in results)
    est_cost_usd = (
        (prompt_tokens / 1_000_000.0) * cfg["input_cost_per_1m"]
        + (completion_tokens / 1_000_000.0) * cfg["output_cost_per_1m"]
    )

    out_df = pd.DataFrame(
        {
            "id": test_df["id"].astype(str),
            "text": test_df["text"].astype(str),
            "aspect": test_df["aspect"].astype(str),
            "gold": test_df["gold"].astype(str),
            "pred_llm": preds,
        }
    )
    out_csv = output_dir / f"llm_{mode}.csv"
    out_df.to_csv(out_csv, index=False, encoding="utf-8")

    mode_metrics = {
        "mode": mode,
        "model": cfg["model"],
        "provider": cfg["provider"],
        "temperature": args.temperature,
        "seed": args.seed,
        "num_samples": int(len(rows)),
        "num_fewshot": len(fewshot_examples) if fewshot_examples else 0,
        "wall_seconds": round(elapsed, 3),
        "ms_per_sample": round((elapsed * 1000.0) / max(1, len(rows)), 4),
        "cache_hits": int(cache_hits),
        "api_calls_made": int(len(rows) - cache_hits + retries),
        "parse_retries": int(retries),
        "invalid_count": int(invalid_count),
        "prompt_tokens": int(prompt_tokens),
        "completion_tokens": int(completion_tokens),
        "total_tokens": int(total_tokens),
        "estimated_cost_usd": round(est_cost_usd, 6),
        "pricing_per_1m_usd": {
            "input": cfg["input_cost_per_1m"],
            "output": cfg["output_cost_per_1m"],
            "source": cfg["pricing_source"],
        },
        "output_csv": str(out_csv),
    }
    print(
        f"LLM {mode} complete: samples={len(rows)}, cache_hits={cache_hits}, "
        f"retries={retries}, invalid={invalid_count}, tokens={total_tokens:,}, "
        f"est_cost=${est_cost_usd:.4f}, time={elapsed:.2f}s"
    )
    return mode_metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run zero-shot & few-shot LLM predictions.")
    parser.add_argument("--splits-dir", type=str, default="data/splits", help="Directory containing test.csv & train.csv.")
    parser.add_argument("--output-dir", type=str, default="predictions", help="Directory to write prediction CSVs.")
    parser.add_argument("--cache-path", type=str, default="cache/llm_cache.sqlite", help="SQLite cache file path.")
    parser.add_argument(
        "--mode",
        type=str,
        choices=["zeroshot", "fewshot", "both"],
        default="both",
        help="Prompting mode to run.",
    )
    parser.add_argument(
        "--provider",
        type=str,
        choices=["auto", "openai", "gemini"],
        default="auto",
        help="API provider backend.",
    )
    parser.add_argument("--model", type=str, default=None, help="Override LLM_MODEL env var.")
    parser.add_argument("--base-url", type=str, default=None, help="Override LLM_BASE_URL env var.")
    parser.add_argument("--num-fewshot", type=int, default=5, help="Number of balanced train examples (default: 5).")
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (default: 0.0).")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Random seed (default: 42).")
    parser.add_argument("--max-text-chars", type=int, default=1200, help="Max text characters per prompt example.")
    parser.add_argument("--workers", type=int, default=4, help="Concurrent API request threads.")
    parser.add_argument("--max-test-samples", type=int, default=None, help="Optional stratified test cap.")
    parser.add_argument(
        "--match-predictions",
        type=str,
        default=None,
        help="Optional CSV (e.g., predictions/bert_test.csv) whose exact 'id' list should be evaluated.",
    )
    parser.add_argument(
        "--dry-run-prompts",
        action="store_true",
        help="Print sample zero-shot and few-shot prompts without calling any API.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    splits_dir = resolve_path(args.splits_dir)
    output_dir = resolve_path(args.output_dir)
    cache_path = resolve_path(args.cache_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    test_df = pd.read_csv(splits_dir / "test.csv")
    if args.match_predictions:
        ref_df = pd.read_csv(resolve_path(args.match_predictions))
        id_order = {sid: idx for idx, sid in enumerate(ref_df["id"].astype(str))}
        test_df = test_df[test_df["id"].astype(str).isin(id_order)].copy()
        test_df["_order"] = test_df["id"].astype(str).map(id_order)
        test_df = test_df.sort_values("_order").drop(columns=["_order"]).reset_index(drop=True)
    else:
        test_df = stratified_subsample(test_df, args.max_test_samples, seed=args.seed)

    fewshot_file = splits_dir / "fewshot_examples.json"
    if fewshot_file.is_file() and args.num_fewshot == 5:
        with open(fewshot_file, "r", encoding="utf-8") as f:
            fewshot_examples = json.load(f)
    else:
        train_df = pd.read_csv(splits_dir / "train.csv")
        fewshot_examples = select_balanced_fewshot(train_df, n_examples=args.num_fewshot, seed=args.seed)

    cfg = resolve_llm_config(args)

    if args.dry_run_prompts:
        sample = test_df.iloc[0]
        print("=== ZERO-SHOT PROMPT SAMPLE ===")
        print(json.dumps(build_messages(str(sample["aspect"]), str(sample["text"]), None, args.max_text_chars), ensure_ascii=False, indent=2))
        print("=== FEW-SHOT PROMPT SAMPLE ===")
        print(json.dumps(build_messages(str(sample["aspect"]), str(sample["text"]), fewshot_examples, args.max_text_chars), ensure_ascii=False, indent=2))
        return

    cache = PredictionCache(cache_path)
    metrics_path = output_dir / "llm_metrics.json"
    all_metrics: dict[str, Any] = {}
    if metrics_path.is_file():
        with open(metrics_path, "r", encoding="utf-8") as f:
            all_metrics = json.load(f)

    if args.mode in ("zeroshot", "both"):
        all_metrics["zeroshot"] = run_mode("zeroshot", test_df, None, cfg, cache, output_dir, args)
    if args.mode in ("fewshot", "both"):
        all_metrics["fewshot"] = run_mode("fewshot", test_df, fewshot_examples, cfg, cache, output_dir, args)

    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(all_metrics, f, ensure_ascii=False, indent=2)
    print(f"Saved LLM metrics to {metrics_path}")


if __name__ == "__main__":
    main()
