"""Build and 5-gate validate v2 test submission without touching frozen S550.

Combines S550 test probabilities (if provided) with one or more v2 reader
probability matrices via weighted geometric mean (Product of Experts), applies
in-fold/full-train Saerens EM code-share alignment and binary per-question mask
(NONE exempt), and runs full 5-gate competition integrity verification.
"""
import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, cast

import numpy as np
import pandas as pd

from src.config import PATHS  # pyrefly: ignore[missing-import]
from src.data.taxonomy import LABEL_NONE  # pyrefly: ignore[missing-import]
from src.v2.calibration import (  # pyrefly: ignore[missing-import]
    apply_binary_question_mask,
    compute_class_shares,
    saerens_align,
)
from src.v2.eval_harness import load_canonical_data  # pyrefly: ignore[missing-import]
from src.v2.proxy_shortlist_judge import combine_judge_with_h1b  # pyrefly: ignore[missing-import]

DEFAULT_OUT_CSV = PATHS.project_root / "submissions" / "v2" / "blend_v2_target075_submission.csv"
DEFAULT_MANIFEST = PATHS.project_root / "artifacts" / "v2" / "submission_manifest_v2.json"


def _parse_weighted_specs(specs: Sequence[str]) -> List[Tuple[Path, float]]:
    parsed: List[Tuple[Path, float]] = []
    for raw in specs:
        if "=" not in raw:
            raise ValueError(f"Expected path=weight format, got {raw!r}")
        p_str, w_str = raw.rsplit("=", 1)
        weight = float(w_str)
        if weight <= 0.0:
            raise ValueError(f"Weight must be > 0, got {weight} for {p_str}")
        path = Path(p_str)
        if not path.exists():
            raise FileNotFoundError(f"Missing probability matrix: {path}")
        parsed.append((path, weight))
    return parsed


def combine_poe(matrices: Sequence[np.ndarray], weights: Sequence[float], eps: float = 1e-6) -> np.ndarray:
    """Weighted geometric mean (Product of Experts) across probability matrices."""
    total_w = float(sum(weights))
    log_sum = np.zeros_like(matrices[0], dtype=np.float64)
    for mat, w in zip(matrices, weights):
        m = np.asarray(mat, dtype=np.float64)
        m = m / np.maximum(np.sum(m, axis=1, keepdims=True), eps)
        log_sum += (w / total_w) * np.log(np.maximum(m, eps))
    log_sum -= np.max(log_sum, axis=1, keepdims=True)
    probs = np.exp(log_sum)
    return probs / np.maximum(np.sum(probs, axis=1, keepdims=True), eps)


def validate_submission_csv(csv_path: Path, test_df: pd.DataFrame, valid_codes: Set[str]) -> Dict[str, Any]:
    """Run 5-gate structural, alignment, uniqueness, taxonomy, and hash audit."""
    raw_bytes = csv_path.read_bytes()
    sha256_h = hashlib.sha256(raw_bytes).hexdigest()
    md5_h = hashlib.md5(raw_bytes).hexdigest()

    sub_df = cast(pd.DataFrame, pd.read_csv(csv_path))
    assert len(sub_df) == len(test_df) == 3498, f"Row count mismatch: {len(sub_df)}"
    assert list(sub_df.columns) == ["trace_id", "root_code"], f"Bad columns: {list(sub_df.columns)}"
    assert sub_df["trace_id"].astype(str).tolist() == test_df["trace_id"].astype(str).tolist(), "ID order mismatch"
    assert int(sub_df.isna().sum().sum()) == 0, "Null values found"

    used: Set[str] = set()
    r1_none = 0
    for row_i, val in enumerate(sub_df["root_code"].astype(str).tolist()):
        toks = val.strip().split()
        assert len(toks) == 3, f"Row {row_i} has {len(toks)} tokens: {val!r}"
        assert len(set(toks)) == 3, f"Row {row_i} has duplicate tokens: {val!r}"
        for t in toks:
            assert t in valid_codes, f"Invalid taxonomy code {t!r} at row {row_i}"
            used.add(t)
        if toks[0] == LABEL_NONE:
            r1_none += 1

    return {
        "path": str(csv_path),
        "file_size_bytes": len(raw_bytes),
        "rows": int(len(sub_df)),
        "distinct_codes_top3": len(used),
        "rank1_none_count": r1_none,
        "rank1_none_share": float(r1_none / len(sub_df)),
        "sha256": sha256_h,
        "md5": md5_h,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build and validate v2 PoE submission CSV.")
    parser.add_argument(
        "--model",
        action="append",
        required=True,
        help="Repeatable 'path/to/test_probs.npy=weight' specification.",
    )
    parser.add_argument(
        "--power",
        action="append",
        default=[],
        help="Optional per-model exponent 'index=alpha' (0-based, e.g. '1=0.7' for G38^0.7).",
    )
    parser.add_argument("--judge", default="", help="Optional 'path/to/judge_probs.npy=weight' for H1b blend.")
    parser.add_argument("--judge-conf", default="", help="Optional path to judge_conf.npy (1.0 agree, 0.5 disagree).")
    parser.add_argument("--damping", type=float, default=0.5, help="Saerens EM damping in [0, 1].")
    parser.add_argument("--min-cnt", type=int, default=5, help="Skip Saerens scaling on rare classes below count.")
    parser.add_argument("--unseen-penalty", type=float, default=0.90, help="Binary per-question unseen-code multiplier.")
    parser.add_argument("--out-csv", default=str(DEFAULT_OUT_CSV))
    parser.add_argument("--out-manifest", default=str(DEFAULT_MANIFEST))
    args = parser.parse_args()

    train_df, test_df, _splits, classes, _gc = load_canonical_data()
    valid_codes = set(classes)
    specs = _parse_weighted_specs(args.model)

    powers: Dict[int, float] = {}
    for raw_p in args.power:
        idx_s, alpha_s = raw_p.split("=", 1)
        powers[int(idx_s)] = float(alpha_s)

    matrices: List[np.ndarray] = []
    weights: List[float] = []
    for m_idx, (path, w) in enumerate(specs):
        arr = np.load(path).astype(np.float64)
        expected = (len(test_df), len(classes))
        if arr.shape != expected:
            raise ValueError(f"{path} has shape {arr.shape}, expected {expected}")
        if m_idx in powers:
            alpha = powers[m_idx]
            arr = np.power(np.maximum(arr, 1e-6), alpha)
            arr = arr / np.maximum(np.sum(arr, axis=1, keepdims=True), 1e-12)
        matrices.append(arr)
        weights.append(w)

    blended = combine_poe(matrices, weights)

    judge_meta: Optional[Dict[str, Any]] = None
    if args.judge:
        j_spec = _parse_weighted_specs([args.judge])[0]
        j_probs = np.load(j_spec[0]).astype(np.float64)
        if args.judge_conf:
            j_conf = np.load(Path(args.judge_conf)).astype(np.float64)
        else:
            j_conf = (np.sum(j_probs, axis=1) > 0.0).astype(np.float64)
        s550_ref = matrices[0]
        reader_ref = matrices[1] if len(matrices) > 1 else matrices[0]
        blended = combine_judge_with_h1b(
            blended, j_probs, j_conf, s550_ref, reader_ref, base_weight=j_spec[1]
        )
        judge_meta = {"path": str(j_spec[0]), "weight": j_spec[1], "conf_path": args.judge_conf}

    y_train = train_df["root_code"].fillna(LABEL_NONE).astype(str).tolist()
    counts = np.array([y_train.count(c) for c in classes], dtype=np.float64)
    target_prior = compute_class_shares(y_train, classes)

    if args.damping > 0.0:
        _, mult = saerens_align(blended, target_prior=target_prior, damping=args.damping)
        mult = np.where(counts >= args.min_cnt, np.clip(mult, 0.4, 2.5), 1.0)
        blended = blended * mult[None, :]
        blended = blended / np.maximum(np.sum(blended, axis=1, keepdims=True), 1e-12)

    allowed_by_q: Dict[str, Set[str]] = {}
    for qid, rc in zip(train_df["question_id"].astype(str).tolist(), y_train):
        allowed_by_q.setdefault(qid, set()).add(rc)

    blended = apply_binary_question_mask(
        blended,
        test_df["question_id"].astype(str).tolist(),
        allowed_by_q,
        classes,
        unseen_penalty=args.unseen_penalty,
    )

    top3_idx = np.argsort(-blended, axis=1, kind="mergesort")[:, :3]
    preds = [" ".join(classes[int(i)] for i in row) for row in top3_idx]

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    sub_df = pd.DataFrame({
        "trace_id": test_df["trace_id"].astype(str).tolist(),
        "root_code": preds,
    })
    sub_df.to_csv(out_csv, index=False)

    audit = validate_submission_csv(out_csv, test_df, valid_codes)
    manifest: Dict[str, Any] = {
        "models": [{"path": str(p), "weight": w, "power": powers.get(i, 1.0)} for i, (p, w) in enumerate(specs)],
        "judge": judge_meta,
        "calibration": {
            "saerens_damping": args.damping,
            "min_cnt": args.min_cnt,
            "unseen_penalty": args.unseen_penalty,
        },
        "audit": audit,
    }
    out_manifest = Path(args.out_manifest)
    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    out_manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("[v2 Submission] PASSED 5-GATE AUDIT:", json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
