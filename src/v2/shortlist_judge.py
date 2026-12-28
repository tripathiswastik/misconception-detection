"""Dual-order Top-K shortlist judge using Groq qwen/qwen3.8-27b + teacher-usage cards.

Reproduces 2nd place's close-call jury & 1st place's compact judge at ~1/6 the tokens
of full-taxonomy reading (avoids Groq HTTP_413 ITPM limits):
1. Shortlist K=10 codes from the pre-judge blend (Recall@10 ~0.94+ on pilot).
2. Pass compact student photo (+ question diagram), reader consensus transcription/finding,
   and K candidates annotated with offline teacher-usage cards (taxonomy_cards.json).
3. Run BOTH orders (forward & reversed) to cancel option-position bias; halve vote
   weight when the two orders disagree on Rank-1.
4. Resumable JSONL caching keyed by (trace_id, model, order, shortlist_hash).
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, cast

import numpy as np
import pandas as pd

from src.config import PATHS  # pyrefly: ignore[missing-import]
from src.data.taxonomy import LABEL_NONE, TaxonomyManager  # pyrefly: ignore[missing-import]
from src.v2.eval_harness import compute_row_scores, load_canonical_data  # pyrefly: ignore[missing-import]
from src.v2.openai_compat_reader import (  # pyrefly: ignore[missing-import]
    PROVIDER_DEFAULTS,
    _call_chat_once,
    _encode_resized_image,
    _load_api_key,
)
from src.v2.reader_multipass import (  # pyrefly: ignore[missing-import]
    _resolve_image_map,
    _select_pilot_indices,
    extract_json_object,
)

from src.v2.taxonomy_prompt import extract_root_teacher_finding  # pyrefly: ignore[missing-import]

CARDS_PATH = PATHS.project_root / "artifacts" / "v2" / "taxonomy_cards.json"
DEFAULT_OUT_DIR = PATHS.project_root / "artifacts" / "v2" / "judge"
LETTERS = "ABCDEFGHIJKLMNOP"
GENERIC_CODES = {
    "WOP-01", "WOP-02", "CAL-01", "ANS-01", "ANS-02",
    "VIS-01", "FRM-01", "NOT-01", "NOT-02", "CHK-01", "UNT-01", "REL-01", "OTH-00",
}


def _load_consensus_notes(jsonl_paths: Sequence[Path]) -> Dict[str, str]:
    """Extract concise reader transcription + first_wrong_step per trace_id."""
    notes: Dict[str, List[str]] = {}
    for p in jsonl_paths:
        if not p.exists():
            continue
        with open(p, "r", encoding="utf-8") as fin:
            for line in fin:
                s = line.strip()
                if not s:
                    continue
                rec = json.loads(s)
                parsed = rec.get("parsed")
                if not isinstance(parsed, dict):
                    continue
                tid = str(rec.get("trace_id", ""))
                fws = str(parsed.get("first_wrong_step", "")).strip()
                ans = str(parsed.get("student_final_answer", "")).strip()
                fc = parsed.get("final_answer_correct")
                tr_txt = str(parsed.get("transcription", "")).replace("\n", " / ")[:220]
                tag = f"[{rec.get('model_id', 'reader')}] ans={ans} (correct={fc}) | first_err={fws} | work={tr_txt}"
                notes.setdefault(tid, []).append(tag)
    return {tid: "\n".join(vals[:2]) for tid, vals in notes.items()}


def _index_cross_question_examples(train_df: pd.DataFrame) -> Dict[str, List[Tuple[str, str]]]:
    """Map each root_code -> list of (question_id, short_teacher_finding) from train_df."""
    out: Dict[str, List[Tuple[str, str]]] = {}
    for _, row in train_df.iterrows():
        code = str(row.get("root_code", LABEL_NONE))
        qid = str(row.get("question_id", ""))
        finding = extract_root_teacher_finding(row.get("misconceptions", ""), max_words=18)
        out.setdefault(code, []).append((qid, finding))
    return out


def _pick_cross_q_example(
    code: str,
    target_qid: str,
    ex_index: Dict[str, List[Tuple[str, str]]],
) -> str:
    """Return 1 real teacher annotation strictly from ANOTHER question (prevents hard-row shortcut)."""
    for qid, finding in ex_index.get(code, []):
        if qid != str(target_qid):
            return finding
    return ""


def _format_card_options(
    candidate_codes: Sequence[str],
    cards: Dict[str, Any],
    tax: TaxonomyManager,
    target_qid: str,
    ex_index: Dict[str, List[Tuple[str, str]]],
) -> str:
    lines: List[str] = []
    for idx, code in enumerate(candidate_codes):
        letter = LETTERS[idx]
        if code == LABEL_NONE:
            lines.append(
                f"{letter}. NONE [CLEAN] — Correct working or only harmless minor slips; strongly prefer when final answer is correct."
            )
            continue
        c = cards.get(code)
        card_txt = " ".join(str(c.get("usage_card", "")).split()) if isinstance(c, dict) else ""
        if not card_txt or "[ERROR" in card_txt:
            item = tax.get(code)
            if item is None:
                lines.append(f"{letter}. {code}")
                continue
            card_txt = " ".join(item.description.split())
            name = item.name
        else:
            name = str(c.get("name", ""))
        if len(card_txt) > 135:
            card_txt = card_txt[:132].rstrip() + "..."
        tag = "[GENERIC]" if code in GENERIC_CODES else "[SPECIFIC]"
        ex_txt = _pick_cross_q_example(code, target_qid, ex_index)
        ex_part = f" | Ex: {ex_txt}" if ex_txt else ""
        lines.append(f"{letter}. {code} {tag} ({name}): {card_txt}{ex_part}")
    return "\n".join(lines)


def _build_judge_prompt(
    question_text: str,
    grade: Any,
    topic_name: str,
    correct_answer: str,
    reader_notes: str,
    options_block: str,
    has_q_img: bool,
    n_options: int,
) -> str:
    img_note = (
        "Images: (1) Question Diagram, (2) Student Handwritten Work.\n"
        if has_q_img
        else "Image: Student Handwritten Work.\n"
    )
    valid_letters = ",".join(LETTERS[:n_options])
    return (
        "You are a senior math-pedagogy judge choosing the single best root misconception code.\n"
        f"{img_note}"
        f"Grade: {grade} | Topic: {topic_name}\n"
        f"Question: {question_text[:300]}\n"
        f"Official Answer: {correct_answer}\n"
        f"Prior Reader Notes:\n{reader_notes[:650]}\n\n"
        f"Candidates (choose strictly from {valid_letters}):\n{options_block}\n\n"
        "Decision rules (strictly apply in order):\n"
        "1. If the student's final answer matches the Official Answer AND work has no major conceptual breakdown, choose NONE (minor notation/copy slips are STILL NONE!).\n"
        "2. Otherwise, prefer a [SPECIFIC] topic code over any [GENERIC] code (WOP-01/CAL-01/ANS-01/VIS-01/OTH-00) whenever the error matches that topic's mechanism.\n"
        "3. Match the actual handwriting against the real teacher example ('Ex:') on each option; ignore prior reader guesses if handwriting disagrees.\n"
        "Respond ONLY with JSON:\n"
        '{"probs": {"A": 0.65, "B": 0.25, "C": 0.10}, "top1": "A", "reason": "one crisp sentence"}'
    )


def _parsed_to_code_probs(
    parsed: Optional[Dict[str, Any]],
    candidate_codes: Sequence[str],
    n_classes: int,
    class_to_idx: Dict[str, int],
) -> Tuple[Optional[np.ndarray], Optional[str]]:
    if not isinstance(parsed, dict):
        return None, None
    letter_to_code = {LETTERS[i]: code for i, code in enumerate(candidate_codes)}
    vec = np.zeros(n_classes, dtype=np.float64)
    raw_probs = parsed.get("probs")
    assigned = False
    if isinstance(raw_probs, dict):
        for rk, rv in raw_probs.items():
            key = str(rk).strip().upper()[:1]
            code = letter_to_code.get(key)
            if code is None:
                continue
            try:
                val = float(rv)
            except (TypeError, ValueError):
                continue
            if val > 0.0:
                vec[class_to_idx[code]] = max(vec[class_to_idx[code]], val)
                assigned = True
    top1_raw = str(parsed.get("top1", "")).strip().upper()[:1]
    top1_code = letter_to_code.get(top1_raw)
    if not assigned and top1_code is not None:
        vec[class_to_idx[top1_code]] = 1.0
        assigned = True
    if not assigned:
        return None, None
    vec = vec / max(float(np.sum(vec)), 1e-12)
    if top1_code is None:
        top1_code = list(candidate_codes)[int(np.argmax([vec[class_to_idx[c]] for c in candidate_codes]))]
    return vec, top1_code


def main() -> None:
    parser = argparse.ArgumentParser(description="Run dual-order Top-K shortlist judge on pilot or full split.")
    parser.add_argument("--provider", choices=list(PROVIDER_DEFAULTS.keys()), default="groq")
    parser.add_argument("--model", default="qwen/qwen3.8-27b")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--margin-max", type=float, default=1.0, help="Only judge rows with top1-top2 margin <= value.")
    parser.add_argument("--max-side", type=int, default=896)
    parser.add_argument("--sleep-s", type=float, default=1.5)
    parser.add_argument("--limit-rows", type=int, default=None, help="Cap number of routed rows judged.")
    parser.add_argument("--out-tag", default="pilot150")
    args = parser.parse_args()

    endpoint, env_name, _def_m = PROVIDER_DEFAULTS[args.provider]
    api_key = _load_api_key(env_name)
    cards: Dict[str, Any] = json.loads(CARDS_PATH.read_text(encoding="utf-8"))
    tax = TaxonomyManager(PATHS.taxonomy_csv)

    train_full, _test_full, _splits, classes, gc = load_canonical_data()
    ex_index = _index_cross_question_examples(train_full)
    class_to_idx = {c: i for i, c in enumerate(classes)}
    n_classes = len(classes)

    idxs = _select_pilot_indices(train_full, 150, 42) if args.pilot else list(range(len(train_full)))
    df = cast(pd.DataFrame, train_full.loc[idxs].reset_index(drop=True))

    s550 = np.load(PATHS.project_root / "artifacts" / "oof_p_s550.npy")[idxs]
    g35_path = PATHS.project_root / "artifacts" / "v2" / "reads" / "probs_gemini-3.5-flash-lite_train_pilot150.npy"
    g31_path = PATHS.project_root / "artifacts" / "v2" / "reads" / "probs_gemini-3.1-flash-lite_train_pilot150.npy"
    g35 = np.load(g35_path)
    g31 = np.load(g31_path)

    # Pre-judge blend (only use valid reader rows; fallback to S550 if missing)
    r_avg = np.zeros_like(s550, dtype=np.float64)
    for ri in range(len(df)):
        parts: List[np.ndarray] = []
        if np.max(g35[ri]) > 0.05:
            parts.append(g35[ri])
        if np.max(g31[ri]) > 0.05:
            parts.append(g31[ri])
        if parts:
            r_avg[ri] = np.mean(parts, axis=0)
        else:
            r_avg[ri] = s550[ri]
    pre_blend = 0.55 * s550 + 0.45 * r_avg

    notes_map = _load_consensus_notes([
        PATHS.project_root / "artifacts" / "v2" / "reads" / "reads_gemini-3.5-flash-lite_train_pilot150.jsonl",
        PATHS.project_root / "artifacts" / "v2" / "reads" / "reads_gemini-3.1-flash-lite_train_pilot150.jsonl",
    ])

    img_dir = _resolve_image_map(PATHS.data_dir, str(df.iloc[0]["image_file"]))
    if img_dir is None:
        raise FileNotFoundError("Could not locate train image directory")
    q_img_dir: Optional[Path] = None
    q_nn = df["question_image_file"].dropna()
    if len(q_nn) > 0:
        q_img_dir = _resolve_image_map(PATHS.data_dir, str(q_nn.iloc[0]))

    out_dir = DEFAULT_OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", f"{args.provider}_{args.model}_{args.out_tag}")
    jsonl_path = out_dir / f"judge_{slug}.jsonl"

    done_keys: Set[str] = set()
    kept_lines: List[str] = []
    if jsonl_path.exists():
        with open(jsonl_path, "r", encoding="utf-8") as fin:
            for line in fin:
                s = line.strip()
                if not s:
                    continue
                obj = json.loads(s)
                if isinstance(obj.get("parsed"), dict) and obj.get("cache_key"):
                    done_keys.add(str(obj["cache_key"]))
                    kept_lines.append(json.dumps(obj, ensure_ascii=False))
        jsonl_path.write_text(("\n".join(kept_lines) + "\n") if kept_lines else "", encoding="utf-8")

    # Select rows to judge
    routed: List[int] = []
    shortlists: Dict[int, List[str]] = {}
    for ri in range(len(df)):
        order = np.argsort(-pre_blend[ri], kind="mergesort")
        margin = float(pre_blend[ri, order[0]] - pre_blend[ri, order[1]])
        if margin <= args.margin_max:
            cands = [classes[int(c)] for c in order[:args.top_k]]
            if LABEL_NONE not in cands:
                cands[-1] = LABEL_NONE
            shortlists[ri] = cands
            routed.append(ri)
            if args.limit_rows is not None and len(routed) >= args.limit_rows:
                break

    print(f"[Judge] model={args.provider}:{args.model} | routed={len(routed)}/{len(df)} | top_k={args.top_k} | cached={len(done_keys)}")

    with open(jsonl_path, "a", encoding="utf-8") as fout:
        for idx_pos, ri in enumerate(routed, start=1):
            row_dict = df.iloc[ri].to_dict()
            tid = str(row_dict["trace_id"])
            cands_fwd = shortlists[ri]
            cands_rev = list(reversed(cands_fwd))
            image_urls: List[str] = []
            has_q = False
            if q_img_dir is not None and pd.notna(row_dict.get("question_image_file")):
                qp = q_img_dir / str(row_dict["question_image_file"])
                if qp.exists():
                    image_urls.append(_encode_resized_image(qp, max_side=768))
                    has_q = True
            image_urls.append(_encode_resized_image(img_dir / str(row_dict["image_file"]), max_side=args.max_side))

            for order_name, cands in (("fwd", cands_fwd), ("rev", cands_rev)):
                sh = hashlib.sha256(",".join(cands).encode("utf-8")).hexdigest()[:10]
                ck = f"{tid}|{order_name}|{sh}"
                if ck in done_keys:
                    continue
                opts = _format_card_options(cands, cards, tax, str(row_dict.get("question_id", "")), ex_index)
                prompt = _build_judge_prompt(
                    question_text=str(row_dict.get("question_text", "")),
                    grade=row_dict.get("grade", ""),
                    topic_name=str(row_dict.get("topic_name", "")),
                    correct_answer=str(row_dict.get("correct_answer", "")),
                    reader_notes=notes_map.get(tid, "(none)"),
                    options_block=opts,
                    has_q_img=has_q,
                    n_options=len(cands),
                )
                t0 = time.time()
                raw_text, err = _call_chat_once(
                    endpoint=endpoint,
                    api_key=api_key,
                    model_id=args.model,
                    image_urls=image_urls,
                    prompt=prompt,
                    temperature=0.0,
                    max_tokens=256,
                )
                lat = round(time.time() - t0, 3)
                parsed = extract_json_object(raw_text) if err is None else None
                rec = {
                    "cache_key": ck,
                    "trace_id": tid,
                    "row_idx": ri,
                    "order": order_name,
                    "candidates": cands,
                    "latency_s": lat,
                    "error": err,
                    "parsed": parsed,
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
                done_keys.add(ck)
                if args.sleep_s > 0:
                    time.sleep(args.sleep_s)
            if idx_pos % 15 == 0 or idx_pos == len(routed):
                print(f"  judged {idx_pos}/{len(routed)}")

    # Aggregate dual-order judge matrix with order-agreement confidence weighting
    by_row: Dict[int, Dict[str, Tuple[np.ndarray, str]]] = {}
    with open(jsonl_path, "r", encoding="utf-8") as fin:
        for line in fin:
            s = line.strip()
            if not s:
                continue
            rec = json.loads(s)
            vec, top1 = _parsed_to_code_probs(rec.get("parsed"), rec["candidates"], n_classes, class_to_idx)
            if vec is not None and top1 is not None:
                by_row.setdefault(int(rec["row_idx"]), {})[str(rec["order"])] = (vec, top1)

    judge_probs = np.zeros_like(pre_blend, dtype=np.float64)
    judge_conf = np.zeros(len(df), dtype=np.float64)
    n_agree = 0
    n_both = 0
    for ri, od in by_row.items():
        if "fwd" in od and "rev" in od:
            v_f, t_f = od["fwd"]
            v_r, t_r = od["rev"]
            judge_probs[ri] = 0.5 * (v_f + v_r)
            n_both += 1
            if t_f == t_r:
                judge_conf[ri] = 1.0
                n_agree += 1
            else:
                judge_conf[ri] = 0.5  # halve strength when orders disagree (2nd-place rule)
        elif "fwd" in od:
            judge_probs[ri] = od["fwd"][0]
            judge_conf[ri] = 0.5
        elif "rev" in od:
            judge_probs[ri] = od["rev"][0]
            judge_conf[ri] = 0.5

    np.save(out_dir / f"probs_judge_{slug}.npy", judge_probs)

    # Evaluate apples-to-apples on exact judged subset + full pilot
    y_all = df["root_code"].fillna(LABEL_NONE).astype(str).tolist()
    valid_ri = sorted(by_row.keys())
    if not valid_ri:
        print("[Judge] No valid judged rows.")
        return

    def _m3(mat: np.ndarray, sub_idx: List[int]) -> float:
        return float(compute_row_scores(mat[sub_idx], [y_all[i] for i in sub_idx], classes)[0].mean())

    print(f"\n[Judge] Valid rows={len(valid_ri)} | Dual-order agree={n_agree}/{n_both}")
    print(f"  S550 alone:         {_m3(s550, valid_ri):.4f}")
    print(f"  Pre-Judge Blend:    {_m3(pre_blend, valid_ri):.4f}")
    print(f"  Judge alone:        {_m3(judge_probs, valid_ri):.4f}")
    for w in (0.15, 0.25, 0.35, 0.45, 0.55):
        bl = pre_blend.copy()
        for ri in valid_ri:
            eff_w = w * judge_conf[ri]
            # Rule H1b: halve judge weight when S550 and reader block already agree on top-1
            if np.argmax(s550[ri]) == np.argmax(r_avg[ri]):
                eff_w *= 0.5
            bl[ri] = (1.0 - eff_w) * pre_blend[ri] + eff_w * judge_probs[ri]
        print(f"  Blend+Judge (H1b) w={w:.2f}: {_m3(bl, valid_ri):.4f}")

    # Check NONE/generic share of judge
    j_top1 = [classes[int(np.argmax(judge_probs[i]))] for i in valid_ri]
    print(f"  Judge NONE={np.mean([c==LABEL_NONE for c in j_top1]):.3f} | GEN={np.mean([c in gc for c in j_top1]):.3f}")


if __name__ == "__main__":
    main()
