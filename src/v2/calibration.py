"""Unsupervised label-shift alignment (Saerens et al., 2002) and binary question mask.

Reproduces the 2nd-place calibration stage without any test labels:
1. EM label-shift alignment updates class priors so mean predicted shares match
   the training-fold class shares (single largest gain in 2nd place: +0.0347 CV).
2. Binary per-question mask multiplies codes never observed on that question_id
   in the training fold by 0.90 (NONE exempt).
"""
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

from src.data.taxonomy import LABEL_NONE  # pyrefly: ignore[missing-import]


def compute_class_shares(
    y_train: Sequence[str],
    classes: Sequence[str],
    smoothing: float = 1e-6,
) -> np.ndarray:
    """Return smoothed empirical class share vector summing to 1.0."""
    n_classes = len(classes)
    class_to_idx = {c: i for i, c in enumerate(classes)}
    counts = np.full(n_classes, smoothing, dtype=np.float64)
    for y in y_train:
        idx = class_to_idx.get(y)
        if idx is not None:
            counts[idx] += 1.0
    return counts / np.sum(counts)


def saerens_align(
    probs: np.ndarray,
    target_prior: np.ndarray,
    source_prior: Optional[np.ndarray] = None,
    max_iter: int = 200,
    tol: float = 1e-7,
    damping: float = 1.0,
    eps: float = 1e-12,
) -> Tuple[np.ndarray, np.ndarray]:
    """Align predicted probability shares to target_prior via Saerens EM.

    Args:
        probs: (N, C) probability matrix (rows normalized internally).
        target_prior: (C,) desired marginal class shares (e.g. train_fold shares).
        source_prior: (C,) optional initial model prior; defaults to mean(probs, axis=0).
        max_iter: Maximum EM iterations.
        tol: Stop when max |w_new - w_old| < tol.
        damping: Strength in [0, 1]; 1.0 is full alignment, <1.0 interpolates multipliers.
        eps: Floor to avoid division by zero.

    Returns:
        Tuple of (aligned_probs, multipliers).
    """
    p = np.asarray(probs, dtype=np.float64)
    if p.ndim != 2:
        raise ValueError(f"Expected 2D probs array, got shape {p.shape}")
    if len(target_prior) != p.shape[1]:
        raise ValueError(f"target_prior length {len(target_prior)} != n_classes {p.shape[1]}")

    row_sums = np.maximum(np.sum(p, axis=1, keepdims=True), eps)
    p = np.clip(p / row_sums, 0.0, 1.0)

    t_prior = np.maximum(np.asarray(target_prior, dtype=np.float64), eps)
    t_prior = t_prior / np.sum(t_prior)

    if source_prior is None:
        s_prior = np.maximum(np.mean(p, axis=0), eps)
    else:
        s_prior = np.maximum(np.asarray(source_prior, dtype=np.float64), eps)
    s_prior = s_prior / np.sum(s_prior)

    est_prior = s_prior.copy()
    q = p.copy()
    for _ in range(max_iter):
        ratio = np.clip(t_prior / np.maximum(est_prior, eps), 1e-6, 1e6)
        weighted = p * ratio[None, :]
        q_new = weighted / np.maximum(np.sum(weighted, axis=1, keepdims=True), eps)
        mean_q = np.mean(q_new, axis=0)
        delta = float(np.max(np.abs(mean_q - t_prior)))
        q = q_new
        if delta < tol:
            break
        # Multiplicative fixed-point update toward target marginal shares
        est_prior = np.maximum(est_prior * (mean_q / t_prior), eps)
        est_prior = est_prior / np.sum(est_prior)

    multipliers = np.clip(t_prior / np.maximum(est_prior, eps), 1e-6, 1e6)
    if damping < 1.0:
        eff_mult = multipliers ** damping
        weighted = p * eff_mult[None, :]
        q = weighted / np.maximum(np.sum(weighted, axis=1, keepdims=True), eps)
        multipliers = eff_mult
    return q, multipliers


def apply_binary_question_mask(
    probs: np.ndarray,
    question_ids: Sequence[str],
    allowed_by_question: Dict[str, Set[str]],
    classes: Sequence[str],
    unseen_penalty: float = 0.90,
) -> np.ndarray:
    """Multiply codes never observed for a seen question_id by unseen_penalty (NONE exempt).

    Questions absent from allowed_by_question are left completely unchanged.
    """
    out = np.asarray(probs, dtype=np.float64).copy()
    class_to_idx = {c: i for i, c in enumerate(classes)}
    none_idx = class_to_idx.get(LABEL_NONE, -1)
    n_classes = len(classes)

    for row_i, qid in enumerate(question_ids):
        allowed = allowed_by_question.get(qid)
        if not allowed:
            continue
        mask = np.full(n_classes, unseen_penalty, dtype=np.float64)
        for code in allowed:
            idx = class_to_idx.get(code)
            if idx is not None:
                mask[idx] = 1.0
        if none_idx >= 0:
            mask[none_idx] = 1.0
        out[row_i] *= mask

    row_sums = np.maximum(np.sum(out, axis=1, keepdims=True), 1e-12)
    return out / row_sums


def fit_and_apply_oof_calibration(
    oof_probs: np.ndarray,
    train_df: pd.DataFrame,
    splits: Sequence[Dict[str, List[int]]],
    classes: Sequence[str],
    damping: float = 1.0,
    unseen_penalty: float = 0.90,
    use_question_mask: bool = True,
) -> np.ndarray:
    """Apply strictly in-fold Saerens alignment + binary per-question mask to OOF matrix."""
    calibrated = np.zeros_like(oof_probs, dtype=np.float64)
    y_all = train_df["root_code"].fillna(LABEL_NONE).astype(str).tolist()
    q_all = train_df["question_id"].astype(str).tolist()

    for fold in splits:
        tr_idx = fold["train_indices"]
        va_idx = fold["val_indices"]
        tr_y = [y_all[i] for i in tr_idx]
        target_prior = compute_class_shares(tr_y, classes)

        val_aligned, _ = saerens_align(
            oof_probs[va_idx],
            target_prior=target_prior,
            damping=damping,
        )

        if use_question_mask:
            allowed_by_q: Dict[str, Set[str]] = {}
            for i in tr_idx:
                allowed_by_q.setdefault(q_all[i], set()).add(y_all[i])
            val_q = [q_all[i] for i in va_idx]
            val_aligned = apply_binary_question_mask(
                val_aligned, val_q, allowed_by_q, classes, unseen_penalty=unseen_penalty
            )
        calibrated[va_idx] = val_aligned

    return calibrated


def bias_summary(
    probs: np.ndarray,
    y_true: Sequence[str],
    classes: Sequence[str],
    generic_codes: Set[str],
) -> Dict[str, float]:
    """Compare predicted vs true NONE and generic shares to monitor opposite biases."""
    top1 = [classes[int(i)] for i in np.argmax(probs, axis=1)]
    return {
        "none_pred_share": float(np.mean([c == LABEL_NONE for c in top1])),
        "none_true_share": float(np.mean([y == LABEL_NONE for y in y_true])),
        "generic_pred_share": float(np.mean([c in generic_codes for c in top1])),
        "generic_true_share": float(np.mean([y in generic_codes for y in y_true])),
    }
