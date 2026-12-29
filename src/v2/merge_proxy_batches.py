"""Merge one or more Kaggle Benchmarks Proxy JSONL batches into a full split matrix.

Deduplicates records by cache_key (or trace_id+pass_id), aligns strictly to
data/test.csv (or train.csv) trace_id order, optionally falls back to a baseline
probability array (e.g., artifacts/v2/test_p_s550.npy) on any missing rows,
and prints coverage, mean confidence, NONE share, and generic share.
"""
import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, cast

import numpy as np
import pandas as pd

from src.config import PATHS  # pyrefly: ignore[missing-import]
from src.data.taxonomy import LABEL_NONE  # pyrefly: ignore[missing-import]
from src.v2.eval_harness import load_canonical_data  # pyrefly: ignore[missing-import]
from src.v2.kaggle_benchmarks_proxy_reader import parsed_to_probs  # pyrefly: ignore[missing-import]


def merge_jsonl_records(
    jsonl_paths: Sequence[Path],
    trace_ids: Sequence[str],
    classes: Sequence[str],
    fallback_probs: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Aggregate deduplicated parsed records into an (N, C) probability matrix."""
    n_rows = len(trace_ids)
    n_classes = len(classes)
    id_to_row = {str(t): i for i, t in enumerate(trace_ids)}

    agg = np.zeros((n_rows, n_classes), dtype=np.float64)
    counts = np.zeros(n_rows, dtype=np.int64)
    seen_keys: Set[str] = set()
    total_lines = 0
    dup_skipped = 0
    invalid_skipped = 0
    unknown_id_skipped = 0
    ans_ok = 0
    ans_n = 0

    for path in jsonl_paths:
        with open(path, "r", encoding="utf-8") as fin:
            for line in fin:
                s = line.strip()
                if not s:
                    continue
                total_lines += 1
                try:
                    rec = json.loads(s)
                except json.JSONDecodeError:
                    invalid_skipped += 1
                    continue
                parsed = rec.get("parsed")
                if not isinstance(parsed, dict):
                    invalid_skipped += 1
                    continue
                tid = str(rec.get("trace_id", ""))
                ri = id_to_row.get(tid)
                if ri is None:
                    unknown_id_skipped += 1
                    continue
                ck = str(rec.get("cache_key") or f"{tid}|p{rec.get('pass_id', 0)}")
                if ck in seen_keys:
                    dup_skipped += 1
                    continue
                seen_keys.add(ck)
                agg[ri] += np.array(parsed_to_probs(parsed, classes), dtype=np.float64)
                counts[ri] += 1
                if isinstance(parsed.get("final_answer_correct"), bool):
                    ans_n += 1
                    ans_ok += int(parsed["final_answer_correct"])

    valid_mask = counts > 0
    agg[valid_mask] /= counts[valid_mask, None]
    missing_idx = np.where(~valid_mask)[0]
    fallback_filled = 0
    if len(missing_idx) > 0 and fallback_probs is not None:
        if fallback_probs.shape != (n_rows, n_classes):
            raise ValueError(
                f"Fallback shape {fallback_probs.shape} does not match {(n_rows, n_classes)}"
            )
        agg[missing_idx] = fallback_probs[missing_idx]
        fallback_filled = int(len(missing_idx))

    row_sums = agg.sum(axis=1, keepdims=True)
    nz = (row_sums[:, 0] > 0)
    agg[nz] /= np.maximum(row_sums[nz], 1e-12)

    stats: Dict[str, Any] = {
        "n_rows": n_rows,
        "covered_rows": int(np.sum(valid_mask)),
        "missing_rows": int(len(missing_idx)),
        "coverage_pct": round(100.0 * float(np.mean(valid_mask)), 2),
        "fallback_filled": fallback_filled,
        "total_lines": total_lines,
        "dup_skipped": dup_skipped,
        "invalid_skipped": invalid_skipped,
        "unknown_id_skipped": unknown_id_skipped,
        "mean_passes_on_covered": float(np.mean(counts[valid_mask])) if np.any(valid_mask) else 0.0,
        "mean_top_prob": float(np.mean(agg[valid_mask].max(axis=1))) if np.any(valid_mask) else 0.0,
        "pred_fac_true_share": (ans_ok / ans_n) if ans_n else None,
        "missing_trace_ids_sample": [str(trace_ids[int(i)]) for i in missing_idx[:10]],
    }
    return agg, valid_mask, stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge proxy JSONL batches into one aligned .npy matrix.")
    parser.add_argument("--split", choices=["train", "test"], default="test")
    parser.add_argument("--jsonl", action="append", required=True, help="Repeatable batch JSONL path.")
    parser.add_argument("--fallback-npy", default="", help="Optional baseline .npy to fill missing rows.")
    parser.add_argument("--out-npy", required=True, help="Output .npy path.")
    parser.add_argument("--out-summary", default="", help="Optional summary JSON path.")
    args = parser.parse_args()

    train_df, test_df, _splits, classes, generic_codes = load_canonical_data()
    df = cast(pd.DataFrame, test_df if args.split == "test" else train_df)
    trace_ids = df["trace_id"].astype(str).tolist()

    paths = [Path(p) for p in args.jsonl]
    for p in paths:
        if not p.exists():
            raise FileNotFoundError(f"Missing JSONL batch: {p}")

    fallback: Optional[np.ndarray] = None
    if args.fallback_npy:
        fb_path = Path(args.fallback_npy)
        if not fb_path.exists():
            raise FileNotFoundError(f"Missing fallback array: {fb_path}")
        fallback = np.load(fb_path).astype(np.float64)

    probs, valid_mask, stats = merge_jsonl_records(paths, trace_ids, classes, fallback_probs=fallback)
    top1_codes = [classes[int(i)] for i in np.argmax(probs[valid_mask], axis=1)] if np.any(valid_mask) else []
    stats["split"] = args.split
    stats["inputs"] = [str(p) for p in paths]
    stats["top1_none_share"] = float(np.mean([c == LABEL_NONE for c in top1_codes])) if top1_codes else None
    stats["top1_generic_share"] = float(np.mean([c in generic_codes for c in top1_codes])) if top1_codes else None

    out_npy = Path(args.out_npy)
    out_npy.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_npy, probs.astype(np.float64))

    summary_path = Path(args.out_summary) if args.out_summary else out_npy.with_suffix(".merge_summary.json")
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"[MergeBatches] Saved {probs.shape} -> {out_npy}")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
