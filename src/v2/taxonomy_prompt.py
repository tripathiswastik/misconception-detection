"""Deterministic taxonomy prompt blocks, teacher rationale formatting, and cross-question retrieval."""
import json
from typing import Any, Dict, List, Optional, Sequence

import pandas as pd

from src.data.taxonomy import LABEL_NONE, TaxonomyManager  # pyrefly: ignore[missing-import]


def format_full_taxonomy(tax: TaxonomyManager, include_examples: bool = False) -> str:
    """Serialize all 75 misconception codes plus NONE into a compact prompt catalog."""
    lines: List[str] = [
        f"{LABEL_NONE} | Clean or correct working (no root misconception; minor harmless slips only) | nature=clean | severity=none"
    ]
    for code in tax.all_codes(include_none=False):
        item = tax.get(code)
        if item is None:
            continue
        desc = " ".join(item.description.split())
        if not include_examples and len(desc) > 220:
            desc = desc[:217].rstrip() + "..."
        lines.append(
            f"{code} | {item.name}: {desc} | nature={item.nature} | severity={item.default_severity} | grades={item.typical_grade_band}"
        )
    return "\n".join(lines)


def format_shortlist_taxonomy(tax: TaxonomyManager, candidate_codes: Sequence[str]) -> str:
    """Format a labeled multiple-choice shortlist (A, B, C, ...) with full descriptions."""
    letters = "ABCDEFGHIJKLMNOP"
    lines: List[str] = []
    for idx, code in enumerate(candidate_codes):
        label = letters[idx] if idx < len(letters) else str(idx)
        if code == LABEL_NONE:
            lines.append(f"{label}. {LABEL_NONE} — Clean/correct working with no major root misconception.")
            continue
        item = tax.get(code)
        if item is None:
            lines.append(f"{label}. {code}")
            continue
        desc = " ".join(item.description.split())
        lines.append(
            f"{label}. {code} ({item.name}, {item.nature}/{item.default_severity}, grades {item.typical_grade_band}): {desc}"
        )
    return "\n".join(lines)


def extract_root_teacher_finding(misconceptions_raw: Any, max_words: int = 40) -> str:
    """Extract the root=true teacher explanation from train.csv's misconceptions JSON."""
    if misconceptions_raw is None or (isinstance(misconceptions_raw, float) and pd.isna(misconceptions_raw)):
        return "No root misconception."
    raw = str(misconceptions_raw).strip()
    if not raw:
        return "No root misconception."
    try:
        items = json.loads(raw)
    except json.JSONDecodeError:
        return " ".join(raw.split()[:max_words])

    if not isinstance(items, list) or not items:
        return "No root misconception."

    chosen: Optional[Dict[str, Any]] = None
    for entry in items:
        if isinstance(entry, dict) and entry.get("root") is True:
            chosen = entry
            break
    if chosen is None:
        chosen = items[0] if isinstance(items[0], dict) else None
    if chosen is None:
        return "No root misconception."

    step = str(chosen.get("step", "")).strip()
    text = " ".join(str(chosen.get("text", "")).split())
    words = text.split()
    if len(words) > max_words:
        text = " ".join(words[:max_words]) + "..."
    return f"[{step}] {text}" if step else text


def format_student_target(root_code: str, misconceptions_raw: Any, max_words: int = 40) -> str:
    """Format the 2nd-place LoRA naming student target: ROOT: <code> on line 1, finding <= 40w."""
    code = (root_code or LABEL_NONE).strip()
    if code == LABEL_NONE:
        return f"ROOT: {LABEL_NONE}\nNo major misconception; work is clean or contains only harmless slips."
    finding = extract_root_teacher_finding(misconceptions_raw, max_words=max_words)
    return f"ROOT: {code}\n{finding}"


def retrieve_cross_question_examples(
    train_df: pd.DataFrame,
    target_question_id: str,
    target_topic: str,
    max_examples: int = 8,
    allowed_indices: Optional[Sequence[int]] = None,
) -> List[Dict[str, str]]:
    """Retrieve same-topic teacher examples strictly from OTHER questions (prevents hard-row shortcut)."""
    pool = train_df.iloc[list(allowed_indices)] if allowed_indices is not None else train_df
    other_q = pool[pool["question_id"].astype(str) != target_question_id]
    same_topic = other_q[other_q["topic_name"].astype(str) == target_topic]
    if len(same_topic) == 0:
        return []

    selected: List[Dict[str, str]] = []
    seen_codes: Dict[str, int] = {}
    for _, row in same_topic.iterrows():
        code = str(row.get("root_code", LABEL_NONE))
        if seen_codes.get(code, 0) >= 1 and len(selected) < max_examples:
            continue
        selected.append({
            "trace_id": str(row["trace_id"]),
            "question_id": str(row["question_id"]),
            "question_text": str(row.get("question_text", ""))[:200],
            "root_code": code,
            "finding": extract_root_teacher_finding(row.get("misconceptions", ""), max_words=30),
        })
        seen_codes[code] = seen_codes.get(code, 0) + 1
        if len(selected) >= max_examples:
            break
    return selected
