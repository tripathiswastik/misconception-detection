"""Canonical 5-fold CV evaluator for v2 pipelines.

Tracks overall, seen/unseen weighted composite, hard-row (true code absent from
other workings of the same question), rare/ultra-rare, NONE/generic share,
recall@{3,8,10}, and question-cluster paired bootstrap against frozen S550.
"""
import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, cast

import numpy as np
import pandas as pd

from src.config import PATHS  # pyrefly: ignore[missing-import]
from src.data.taxonomy import LABEL_NONE, TaxonomyManager  # pyrefly: ignore[missing-import]

SEEN_WEIGHT = 0.957
UNSEEN_WEIGHT = 0.043


def load_canonical_data() -> Tuple[pd.DataFrame, pd.DataFrame, List[Dict[str, Any]], List[str], Set[str]]:
    """Load train, test, canonical 5-fold splits, ordered 76 class list, and generic codes."""
    train_df = cast(pd.DataFrame, pd.read_csv(PATHS.train_csv))
    test_df = cast(pd.DataFrame, pd.read_csv(PATHS.test_csv))
    with open(PATHS.splits_cache, "r", encoding="utf-8") as f:
        splits = json.load(f)["folds"]
    tax = TaxonomyManager(PATHS.taxonomy_csv)
    classes = tax.all_codes(include_none=True)
    generic_codes: Set[str] = set()
    for code in classes:
        if code == LABEL_NONE:
            continue
        item = tax.get(code)
        if item is not None and item.section in ("CROSS-STRAND", "CATCH-ALL"):
            generic_codes.add(code)
    return train_df, test_df, splits, classes, generic_codes


def compute_row_scores(
    probs: np.ndarray,
    y_true: Sequence[str],
    classes: Sequence[str],
    k: int = 3,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return per-row MAP@k scores and sorted top-k class index matrix."""
    n_samples, n_classes = probs.shape
    k_eff = min(k, n_classes)
    order = np.argsort(-probs.astype(np.float64), axis=1, kind="mergesort")
    top_idx = order[:, :k_eff]

    class_to_idx = {c: i for i, c in enumerate(classes)}
    y_idx = np.array([class_to_idx.get(y, -1) for y in y_true], dtype=np.int64)

    scores = np.zeros(n_samples, dtype=np.float64)
    for rank in range(k_eff):
        hit = (top_idx[:, rank] == y_idx) & (scores == 0.0)
        scores[hit] = 1.0 / (rank + 1)
    return scores, order


def compute_hard_row_mask(train_df: pd.DataFrame) -> np.ndarray:
    """True where a row's root_code labels no other working of the same question_id."""
    counts = train_df.groupby(["question_id", "root_code"])["trace_id"].transform("count")
    return np.asarray(counts.values == 1, dtype=bool)


def compute_seen_question_mask(train_df: pd.DataFrame, splits: Sequence[Dict[str, Any]]) -> np.ndarray:
    """True for each validation row whose question_id appears in its fold's train split."""
    n_samples = len(train_df)
    seen = np.zeros(n_samples, dtype=bool)
    qids = train_df["question_id"].astype(str).values
    for fold in splits:
        tr_q = set(qids[fold["train_indices"]])
        for i in fold["val_indices"]:
            seen[i] = qids[i] in tr_q
    return seen


def paired_question_cluster_bootstrap(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    question_ids: Sequence[str],
    n_resamples: int = 10000,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Paired cluster bootstrap over question_id groups (H0: A <= B)."""
    deltas = scores_a - scores_b
    q_to_indices: Dict[str, List[int]] = {}
    for idx, q in enumerate(question_ids):
        q_to_indices.setdefault(q, []).append(idx)

    q_sums = np.array([float(np.sum(deltas[idxs])) for idxs in q_to_indices.values()], dtype=np.float64)
    q_counts = np.array([len(idxs) for idxs in q_to_indices.values()], dtype=np.float64)
    n_q = len(q_sums)

    rng = np.random.RandomState(random_state)
    boot_means = np.empty(n_resamples, dtype=np.float64)
    batch_size = 1000
    for start in range(0, n_resamples, batch_size):
        end = min(start + batch_size, n_resamples)
        idx = rng.randint(0, n_q, size=(end - start, n_q))
        boot_means[start:end] = np.sum(q_sums[idx], axis=1) / np.sum(q_counts[idx], axis=1)

    ci_lo = float(np.percentile(boot_means, 2.5))
    ci_hi = float(np.percentile(boot_means, 97.5))
    return {
        "n_questions": n_q,
        "mean_delta": float(np.mean(deltas)),
        "se_delta": float(np.std(boot_means, ddof=1)),
        "ci_95": [ci_lo, ci_hi],
        "p_value": float(np.mean(boot_means <= 0.0)),
        "significant_gain": ci_lo > 0.0,
    }


def evaluate_oof(
    probs: np.ndarray,
    train_df: pd.DataFrame,
    splits: Sequence[Dict[str, Any]],
    classes: Sequence[str],
    generic_codes: Set[str],
    baseline_probs: Optional[np.ndarray] = None,
    n_resamples: int = 10000,
) -> Dict[str, Any]:
    """Evaluate a (1500, 76) OOF probability matrix across all canonical slices."""
    expected_shape = (len(train_df), len(classes))
    if probs.shape != expected_shape:
        raise ValueError(f"Expected probs shape {expected_shape}, got {probs.shape}")
    if not np.all(np.isfinite(probs)):
        raise ValueError("OOF probability matrix contains NaN or Inf values")

    y_true = train_df["root_code"].fillna(LABEL_NONE).astype(str).tolist()
    class_to_idx = {c: i for i, c in enumerate(classes)}
    y_idx = np.array([class_to_idx[y] for y in y_true], dtype=np.int64)
    scores, full_order = compute_row_scores(probs, y_true, classes, k=3)
    top1_idx = full_order[:, 0]
    top1_codes = [classes[i] for i in top1_idx]

    seen_mask = compute_seen_question_mask(train_df, splits)
    unseen_mask = ~seen_mask
    hard_mask = compute_hard_row_mask(train_df)

    vc = train_df["root_code"].fillna(LABEL_NONE).astype(str).value_counts()
    rare_mask = np.array([vc.get(y, 0) <= 5 and y != LABEL_NONE for y in y_true], dtype=bool)
    ultra_rare_mask = np.array([vc.get(y, 0) <= 2 and y != LABEL_NONE for y in y_true], dtype=bool)
    none_mask = np.array([y == LABEL_NONE for y in y_true], dtype=bool)

    seen_map3 = float(np.mean(scores[seen_mask])) if np.any(seen_mask) else 0.0
    unseen_map3 = float(np.mean(scores[unseen_mask])) if np.any(unseen_mask) else 0.0
    composite_map3 = SEEN_WEIGHT * seen_map3 + UNSEEN_WEIGHT * unseen_map3

    # Recall@K
    recalls: Dict[str, float] = {}
    for k in (1, 3, 5, 8, 10):
        hits = np.any(full_order[:, :k] == y_idx[:, None], axis=1)
        recalls[f"recall_at_{k}"] = float(np.mean(hits))

    none_idx = class_to_idx[LABEL_NONE]
    false_none_demotions = int(np.sum(none_mask & (top1_idx != none_idx)))

    fold_scores: List[float] = []
    for fold in splits:
        val_idx = fold["val_indices"]
        fold_scores.append(float(np.mean(scores[val_idx])))

    report: Dict[str, Any] = {
        "raw_oof_map3": float(np.mean(scores)),
        "composite_map3": float(composite_map3),
        "seen_map3": seen_map3,
        "unseen_map3": unseen_map3,
        "seen_count": int(np.sum(seen_mask)),
        "unseen_count": int(np.sum(unseen_mask)),
        "hard_row_map3": float(np.mean(scores[hard_mask])) if np.any(hard_mask) else 0.0,
        "hard_row_count": int(np.sum(hard_mask)),
        "rare_map3": float(np.mean(scores[rare_mask])) if np.any(rare_mask) else 0.0,
        "rare_count": int(np.sum(rare_mask)),
        "ultra_rare_map3": float(np.mean(scores[ultra_rare_mask])) if np.any(ultra_rare_mask) else 0.0,
        "ultra_rare_count": int(np.sum(ultra_rare_mask)),
        "top1_acc": float(np.mean(top1_idx == y_idx)),
        "none_pred_share": float(np.mean([c == LABEL_NONE for c in top1_codes])),
        "none_true_share": float(np.mean(none_mask)),
        "generic_pred_share": float(np.mean([c in generic_codes for c in top1_codes])),
        "generic_true_share": float(np.mean([y in generic_codes for y in y_true])),
        "false_none_demotions": false_none_demotions,
        "total_none_rows": int(np.sum(none_mask)),
        "fold_map3": fold_scores,
        "recalls": recalls,
    }

    if baseline_probs is not None:
        base_scores, _ = compute_row_scores(baseline_probs, y_true, classes, k=3)
        report["vs_baseline_bootstrap"] = paired_question_cluster_bootstrap(
            scores, base_scores, train_df["question_id"].astype(str).tolist(), n_resamples=n_resamples
        )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate an OOF probability matrix on canonical 5-fold CV.")
    parser.add_argument("--oof", required=True, help="Path to (1500, 76) .npy probability matrix.")
    parser.add_argument("--baseline", default=None, help="Optional baseline .npy matrix for cluster bootstrap.")
    parser.add_argument("--out", default=None, help="Optional path to save JSON report.")
    args = parser.parse_args()

    train_df, _test_df, splits, classes, generic_codes = load_canonical_data()
    probs = np.load(args.oof)
    base_probs = np.load(args.baseline) if args.baseline else None
    report = evaluate_oof(probs, train_df, splits, classes, generic_codes, baseline_probs=base_probs)

    print(json.dumps(report, indent=2))
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
