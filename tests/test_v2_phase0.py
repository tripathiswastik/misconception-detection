"""Unit tests for v2 Phase 0 evaluation harness, Saerens calibration, taxonomy prompts, and reader parsing."""
import json

import numpy as np
import pandas as pd

from src.data.taxonomy import LABEL_NONE, TaxonomyManager  # pyrefly: ignore[missing-import]
from src.config import PATHS  # pyrefly: ignore[missing-import]
from src.v2.calibration import (  # pyrefly: ignore[missing-import]
    apply_binary_question_mask,
    compute_class_shares,
    saerens_align,
)
from src.v2.eval_harness import compute_hard_row_mask, paired_question_cluster_bootstrap  # pyrefly: ignore[missing-import]
from src.v2.reader_multipass import extract_json_object, make_cache_key, scores_to_prob_vector  # pyrefly: ignore[missing-import]
from src.v2.taxonomy_prompt import (  # pyrefly: ignore[missing-import]
    extract_root_teacher_finding,
    format_shortlist_taxonomy,
    format_student_target,
    retrieve_cross_question_examples,
)


def test_saerens_align_converges_to_target_prior():
    rng = np.random.RandomState(42)
    raw = rng.dirichlet(np.array([5.0, 1.0, 1.0, 0.5]), size=400)
    target = np.array([0.34, 0.26, 0.25, 0.15], dtype=np.float64)

    aligned, mult = saerens_align(raw, target_prior=target, damping=1.0)
    assert aligned.shape == raw.shape
    assert np.allclose(np.sum(aligned, axis=1), 1.0, atol=1e-9)
    assert np.allclose(np.mean(aligned, axis=0), target, atol=1e-4)
    assert np.all(mult > 0.0)


def test_binary_question_mask_exempts_none_and_unseen_questions():
    classes = [LABEL_NONE, "FRA-01", "CAL-01"]
    probs = np.array([
        [0.4, 0.3, 0.3],
        [0.4, 0.3, 0.3],
    ], dtype=np.float64)
    allowed = {"Q1": {"FRA-01"}}
    masked = apply_binary_question_mask(probs, ["Q1", "Q_UNSEEN"], allowed, classes, unseen_penalty=0.9)

    assert np.allclose(np.sum(masked, axis=1), 1.0, atol=1e-9)
    # Q1: NONE exempt (0.4), FRA-01 kept (0.3), CAL-01 scaled by 0.9 (0.27)
    assert np.isclose(masked[0, 0] / masked[0, 1], 0.4 / 0.3)
    assert np.isclose(masked[0, 2] / masked[0, 1], 0.27 / 0.3)
    # Q_UNSEEN: unchanged
    assert np.allclose(masked[1], probs[1])


def test_compute_class_shares_and_hard_row_mask():
    df = pd.DataFrame({
        "trace_id": ["a", "b", "c"],
        "question_id": ["Q1", "Q1", "Q1"],
        "root_code": ["NONE", "NONE", "FRA-01"],
    })
    shares = compute_class_shares(df["root_code"].tolist(), [LABEL_NONE, "FRA-01"], smoothing=0.0)
    assert np.allclose(shares, [2.0 / 3.0, 1.0 / 3.0])
    hard = compute_hard_row_mask(df)
    assert hard.tolist() == [False, False, True]


def test_question_cluster_bootstrap_detects_gain():
    rng = np.random.RandomState(0)
    qids = [f"Q{i // 3}" for i in range(120)]
    base = rng.uniform(0.0, 0.5, size=120)
    better = base + 0.25
    res = paired_question_cluster_bootstrap(better, base, qids, n_resamples=500)
    assert res["n_questions"] == 40
    assert res["significant_gain"] is True
    assert res["ci_95"][0] > 0.0


def test_taxonomy_prompt_and_cross_question_invariant():
    tax = TaxonomyManager(PATHS.taxonomy_csv)
    short = format_shortlist_taxonomy(tax, [LABEL_NONE, "FRA-01", "CAL-01"])
    assert "A. NONE" in short and "B. FRA-01" in short and "C. CAL-01" in short

    misc_json = json.dumps([
        {"step": "L2", "root": False, "text": "Minor note"},
        {"step": "L5", "root": True, "text": "Added numerator and denominator directly."},
    ])
    finding = extract_root_teacher_finding(misc_json, max_words=20)
    assert finding.startswith("[L5]")
    target = format_student_target("FRA-01", misc_json)
    assert target.startswith("ROOT: FRA-01\n[L5]")

    df = pd.DataFrame({
        "trace_id": ["t1", "t2", "t3"],
        "question_id": ["Q1", "Q2", "Q3"],
        "topic_name": ["fractions", "fractions", "algebra"],
        "question_text": ["q1", "q2", "q3"],
        "root_code": ["FRA-01", "FRA-02", "ALG-01"],
        "misconceptions": [misc_json, misc_json, misc_json],
    })
    examples = retrieve_cross_question_examples(df, "Q1", "fractions", max_examples=5)
    assert len(examples) == 1
    assert examples[0]["question_id"] == "Q2"


def test_reader_json_extraction_and_prob_normalization():
    raw = 'Sure!\n```json\n{"top3_codes": ["FRA-01", "NONE", "CAL-01"], "code_probs": {"fra-01": 0.7, "NONE": 0.2, "CAL-01": 0.1}}\n```'
    parsed = extract_json_object(raw)
    assert parsed is not None
    classes = [LABEL_NONE, "CAL-01", "FRA-01", "EXP-01"]
    vec = scores_to_prob_vector(parsed, classes, eps_floor=0.0)
    assert np.isclose(sum(vec), 1.0)
    assert np.isclose(vec[classes.index("FRA-01")], 0.7)
    assert make_cache_key("t1", "m", 0, "h") == make_cache_key("t1", "m", 0, "h")
    assert make_cache_key("t1", "m", 0, "h") != make_cache_key("t1", "m", 1, "h")
