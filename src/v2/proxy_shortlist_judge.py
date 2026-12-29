"""Dual-order Top-10 teacher-example disambiguation judge for Kaggle Benchmarks Proxy.

Targets the #1 remaining error source identified in the G38+S550 autopsy:
- NONE binary accuracy is already 94.9% and Recall@10 is 98.13%.
- 81.6% of Rank-1 errors (336/412) are non-NONE naming confusions.
- Uncertain rows (top_prob < 0.70, ~21-36%) drive 72.7% of all MAP@3 loss.

Key properties (aligned with 1st/2nd place 0.84414 Private LB):
1. Routes ONLY uncertain rows (top_prob < TOP_PROB_THRESH or margin < MARGIN_THRESH).
2. Builds a compact Top-10 shortlist from pre-judge POE(S550, G38), ensuring NONE
   is present whenever final_answer_correct is True or ambiguous.
3. Annotates each candidate with:
   - official concise definition + [SPECIFIC]/[GENERIC] tag,
   - 1 real Indonesian cross-question teacher finding (strictly qid != target_qid),
   - explicit contrast rules for the top observed G38 confusion pairs.
4. Dual-order de-biasing (fwd + rev): averages distributions and halves judge vote
   weight when fwd_top1 != rev_top1.
5. Rule H1b: halves judge vote weight when S550 and Reader#1 already agree on Rank-1.
6. Self-contained for Kaggle Benchmarks CPU notebooks (prefix-cached, MAX_TOKENS=8192).
"""
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import glob
import hashlib
import io
import json
import os
from pathlib import Path
import re
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, cast

import numpy as np
import pandas as pd
from PIL import Image
import requests  # type: ignore[import-untyped]

# ==================== CONFIG (edit inside Benchmarks notebook) ====================
SPLIT: str = "train"                # "train" (validate CV gate first!) | "test"
MODEL_ID: str = "google/gemini-3.8-flash"
REASONING_EFFORT: str = "high"      # "high" for hard rows, or "low" for gemini-4-argon
PRE_JUDGE_PROBS_NPY: str = ""       # Path to POE(S550, G38) .npy (N, 76)
S550_PROBS_NPY: str = ""            # Optional S550 .npy for H1b agreement flag
READER_PROBS_NPY: str = ""          # Optional Reader#1 .npy for H1b agreement flag
READER_JSONL: str = ""              # Optional G38 JSONL for transcription/first_wrong_step notes
TOP_K: int = 10
TOP_PROB_THRESH: float = 0.70
MARGIN_THRESH: float = 0.35
ROW_LIMIT: Optional[int] = None     # e.g., 100 for pilot before scaling
MAX_WORKERS: int = 4
MAX_IMG_SIDE: int = 1024
MAX_TOKENS: int = 8192
STOP_AT_BALANCE_USD: float = 0.25
OUT_DIR = Path("/kaggle/working/v2_judge")
# ==================================================================================

LETTERS = "ABCDEFGHIJKLMNOP"
GENERIC_CODES: Set[str] = {
    "WOP-01", "WOP-02", "CAL-01", "ANS-01", "ANS-02",
    "VIS-01", "FRM-01", "NOT-01", "NOT-02", "CHK-01", "UNT-01", "REL-01", "OTH-00",
}

CONFUSION_CONTRAST_RULES = (
    "Key taxonomy boundary rules (apply strictly when competing options appear):\n"
    "- WOP-01 vs FRM-01: WOP-01 = wrong arithmetic operation from misreading the word-problem relationship "
    "(e.g. adds instead of subtracts). FRM-01 = right problem setup/topic but wrong or recalled formula variant "
    "(e.g. wrong geometry/stats/algebra formula). Prefer FRM-01 if a formula was written incorrectly.\n"
    "- EXP-04 vs EXP-07: Check carefully whether the root error is rewriting/splitting fractional exponents "
    "or roots over sums (EXP-04) vs multiplying/simplifying surd radicals (EXP-07).\n"
    "- NONE vs ANS-01: If the final answer matches the Official Answer with valid reasoning, choose NONE even if "
    "a tiny notation slip occurred. Choose ANS-01 ONLY when the student stopped at an intermediate quantity or "
    "wrote the wrong answer form causing an incorrect final answer.\n"
    "- WOP-01 vs WOP-02: WOP-01 = wrong operation chosen; WOP-02 = wrong equation/variable/quantity translation "
    "from text or missing constraint.\n"
    "- [SPECIFIC] vs [GENERIC]: When a specific topic code genuinely fits the root mathematical mechanism, "
    "choose it over catch-all codes (WOP-01/CAL-01/ANS-01/OTH-00)."
)


def combine_judge_with_h1b(
    pre_probs: np.ndarray,
    judge_probs: np.ndarray,
    judge_conf: np.ndarray,
    s550_probs: np.ndarray,
    reader_probs: np.ndarray,
    base_weight: float,
    agree_scale: float = 0.5,
) -> np.ndarray:
    """Blend dual-order judge into pre-judge probs with order-confidence & H1b halving."""
    out = np.array(pre_probs, dtype=np.float64, copy=True)
    r1_s550 = np.argmax(s550_probs, axis=1)
    r1_reader = np.argmax(reader_probs, axis=1)
    for i in range(len(out)):
        conf = float(judge_conf[i])
        if conf <= 0.0 or float(np.sum(judge_probs[i])) <= 0.0:
            continue
        eff_w = base_weight * conf
        if r1_s550[i] == r1_reader[i]:
            eff_w *= agree_scale
        out[i] = (1.0 - eff_w) * out[i] + eff_w * judge_probs[i]
    out /= np.maximum(np.sum(out, axis=1, keepdims=True), 1e-12)
    return out


def aggregate_dual_order(
    records: Sequence[Dict[str, Any]],
    n_rows: int,
    classes: Sequence[str],
) -> Tuple[np.ndarray, np.ndarray, Dict[str, int]]:
    """Aggregate fwd/rev judge JSONL records into probs + confidence (1.0 agree, 0.5 disagree)."""
    class_to_idx = {c: i for i, c in enumerate(classes)}
    n_classes = len(classes)
    by_row: Dict[int, Dict[str, Tuple[np.ndarray, str]]] = {}

    for rec in records:
        parsed = rec.get("parsed")
        cands = rec.get("candidates")
        if not isinstance(parsed, dict) or not isinstance(cands, list) or not cands:
            continue
        vec, top1 = _parsed_to_code_probs(parsed, cands, n_classes, class_to_idx)
        if vec is None or top1 is None:
            continue
        ri = int(rec["row_idx"])
        if 0 <= ri < n_rows:
            by_row.setdefault(ri, {})[str(rec.get("order", "fwd"))] = (vec, top1)

    probs = np.zeros((n_rows, n_classes), dtype=np.float64)
    conf = np.zeros(n_rows, dtype=np.float64)
    n_both = 0
    n_agree = 0
    for ri, od in by_row.items():
        if "fwd" in od and "rev" in od:
            vf, tf = od["fwd"]
            vr, tr = od["rev"]
            probs[ri] = 0.5 * (vf + vr)
            n_both += 1
            if tf == tr:
                conf[ri] = 1.0
                n_agree += 1
            else:
                conf[ri] = 0.5
        else:
            only = od.get("fwd") or od.get("rev")
            if only is not None:
                probs[ri] = only[0]
                conf[ri] = 0.5
    return probs, conf, {"valid_rows": len(by_row), "both_orders": n_both, "agree": n_agree}


def _parsed_to_code_probs(
    parsed: Dict[str, Any],
    candidate_codes: Sequence[str],
    n_classes: int,
    class_to_idx: Dict[str, int],
) -> Tuple[Optional[np.ndarray], Optional[str]]:
    letter_to_code = {LETTERS[i]: str(code) for i, code in enumerate(candidate_codes)}
    vec = np.zeros(n_classes, dtype=np.float64)
    assigned = False
    raw_probs = parsed.get("probs")
    if isinstance(raw_probs, dict):
        for rk, rv in raw_probs.items():
            code = letter_to_code.get(str(rk).strip().upper()[:1])
            if code is None or code not in class_to_idx:
                continue
            try:
                val = float(rv)
            except (TypeError, ValueError):
                continue
            if val > 0.0:
                vec[class_to_idx[code]] = max(vec[class_to_idx[code]], val)
                assigned = True
    top1_code = letter_to_code.get(str(parsed.get("top1", "")).strip().upper()[:1])
    if not assigned and top1_code is not None and top1_code in class_to_idx:
        vec[class_to_idx[top1_code]] = 1.0
        assigned = True
    if not assigned:
        return None, None
    vec /= max(float(np.sum(vec)), 1e-12)
    if top1_code is None:
        cand_scores = [vec[class_to_idx[c]] if c in class_to_idx else -1.0 for c in candidate_codes]
        top1_code = str(candidate_codes[int(np.argmax(cand_scores))])
    return vec, top1_code


def _extract_root_finding(raw_misc: Any, max_words: int = 20) -> str:
    if raw_misc is None or (isinstance(raw_misc, float) and np.isnan(raw_misc)):
        return "Clean."
    try:
        items = json.loads(str(raw_misc))
    except (ValueError, TypeError):
        return " ".join(str(raw_misc).split()[:max_words])
    if not isinstance(items, list) or not items:
        return "Clean."
    chosen = next((x for x in items if isinstance(x, dict) and x.get("root") is True), items[0])
    step = str(chosen.get("step", "")).strip()
    txt = " ".join(str(chosen.get("text", "")).split()[:max_words])
    return f"[{step}] {txt}" if step else txt


def _parse_json_dict(raw: str) -> Optional[Dict[str, Any]]:
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def _extract_json_object(raw_text: str) -> Optional[Dict[str, Any]]:
    if not raw_text:
        return None
    text = raw_text.strip()
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, flags=re.DOTALL)
    if m:
        fenced = _parse_json_dict(m.group(1))
        if fenced is not None:
            return fenced
    s, e = text.find("{"), text.rfind("}")
    if s >= 0 and e > s:
        return _parse_json_dict(text[s:e + 1])
    return None


def _find_kaggle_file(filename: str) -> Path:
    hits = glob.glob(f"/kaggle/input/**/{filename}", recursive=True)
    if not hits:
        hits = glob.glob(f"/kaggle/**/{filename}", recursive=True)
    if not hits:
        raise FileNotFoundError(f"Could not find {filename}.")
    return Path(hits[0])


def _find_image_dir(sample_filename: str) -> Path:
    hits = glob.glob(f"/kaggle/input/**/{sample_filename}", recursive=True)
    if not hits:
        hits = glob.glob(f"/kaggle/**/{sample_filename}", recursive=True)
    if not hits:
        raise FileNotFoundError(f"Could not locate image {sample_filename}")
    return Path(hits[0]).parent


def _encode_jpeg_url(img_path: Path, max_side: int) -> str:
    img = Image.open(img_path).convert("RGB")
    img.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("utf-8")


def _load_taxonomy_defs(tax_csv: Path) -> Tuple[Dict[str, Tuple[str, str]], List[str]]:
    defs: Dict[str, Tuple[str, str]] = {}
    with open(tax_csv, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            cid = str(row.get("id", "")).strip()
            if not cid:
                continue
            name = " ".join(str(row.get("name", "")).split())
            desc = " ".join(str(row.get("description", "")).split())
            if len(desc) > 165:
                desc = desc[:162].rstrip() + "..."
            defs[cid] = (name, desc)
    return defs, ["NONE"] + sorted(defs.keys())


def _index_cross_q_examples(train_df: pd.DataFrame) -> Dict[str, List[Tuple[str, str]]]:
    out: Dict[str, List[Tuple[str, str]]] = {}
    for _, row in train_df.iterrows():
        code = str(row.get("root_code", "NONE"))
        qid = str(row.get("question_id", ""))
        out.setdefault(code, []).append((qid, _extract_root_finding(row.get("misconceptions"), 18)))
    return out


def _pick_cross_q_example(code: str, target_qid: str, ex_index: Dict[str, List[Tuple[str, str]]]) -> str:
    for qid, finding in ex_index.get(code, []):
        if qid != str(target_qid):
            return finding
    return ""


def _load_reader_notes(jsonl_path: str) -> Dict[str, str]:
    notes: Dict[str, str] = {}
    if not jsonl_path or not Path(jsonl_path).exists():
        return notes
    with open(jsonl_path, "r", encoding="utf-8") as fin:
        for line in fin:
            s = line.strip()
            if not s:
                continue
            rec = json.loads(s)
            p = rec.get("parsed")
            if not isinstance(p, dict):
                continue
            tid = str(rec.get("trace_id", ""))
            ans = str(p.get("student_final_answer", "")).strip()
            fc = p.get("final_answer_correct")
            fws = str(p.get("first_wrong_step", "")).strip()
            tr = str(p.get("transcription", "")).replace("\n", " / ")[:240]
            notes[tid] = f"ans={ans} (correct={fc}) | first_err={fws} | work={tr}"
    return notes


def _format_options(
    cands: Sequence[str],
    defs: Dict[str, Tuple[str, str]],
    target_qid: str,
    ex_index: Dict[str, List[Tuple[str, str]]],
) -> str:
    lines: List[str] = []
    for idx, code in enumerate(cands):
        letter = LETTERS[idx]
        if code == "NONE":
            lines.append(f"{letter}. NONE [CLEAN]: Valid/correct work or harmless minor slips only.")
            continue
        name, desc = defs.get(code, (code, ""))
        tag = "[GENERIC]" if code in GENERIC_CODES else "[SPECIFIC]"
        ex_txt = _pick_cross_q_example(code, target_qid, ex_index)
        ex_part = f" | Ex: {ex_txt}" if ex_txt else ""
        lines.append(f"{letter}. {code} {tag} ({name}): {desc}{ex_part}")
    return "\n".join(lines)


def run() -> None:
    base_url = os.environ.get("MODEL_PROXY_URL", "").strip()
    api_key = os.environ.get("MODEL_PROXY_API_KEY", "").strip()
    if not base_url or not api_key:
        raise RuntimeError("Run inside a Kaggle Benchmarks Task notebook (MODEL_PROXY_* missing).")
    if not PRE_JUDGE_PROBS_NPY or not Path(PRE_JUDGE_PROBS_NPY).exists():
        raise FileNotFoundError(f"Set PRE_JUDGE_PROBS_NPY to existing .npy, got {PRE_JUDGE_PROBS_NPY!r}")

    models_root = os.path.dirname(base_url.rstrip("/"))
    b_resp = requests.get(f"{models_root}/quota/balance", headers={"Authorization": f"Bearer {api_key}"}, timeout=20)
    start_bal = float(b_resp.json().get("balanceUsd", -1.0)) if b_resp.status_code == 200 else -1.0
    if 0 <= start_bal <= STOP_AT_BALANCE_USD:
        raise RuntimeError(f"Insufficient proxy balance (${start_bal:.2f}).")

    tax_path = _find_kaggle_file("taxonomy_v1.csv")
    train_path = _find_kaggle_file("train.csv")
    target_path = train_path if SPLIT == "train" else _find_kaggle_file("test.csv")
    defs, classes = _load_taxonomy_defs(tax_path)
    train_df = cast(pd.DataFrame, pd.read_csv(train_path))
    df = cast(pd.DataFrame, train_df.copy() if SPLIT == "train" else pd.read_csv(target_path))
    ex_index = _index_cross_q_examples(train_df)
    notes_map = _load_reader_notes(READER_JSONL)

    pre = np.load(PRE_JUDGE_PROBS_NPY).astype(np.float64)
    if pre.shape != (len(df), len(classes)):
        raise ValueError(f"Expected pre-judge shape {(len(df), len(classes))}, got {pre.shape}")

    routed: List[int] = []
    shortlists: Dict[int, List[str]] = {}
    for ri in range(len(df)):
        order = np.argsort(-pre[ri], kind="mergesort")
        top1_p = float(pre[ri, order[0]])
        margin = float(top1_p - pre[ri, order[1]])
        if top1_p < TOP_PROB_THRESH or margin < MARGIN_THRESH:
            cands = [classes[int(c)] for c in order[:TOP_K]]
            if "NONE" not in cands:
                cands[-1] = "NONE"
            shortlists[ri] = cands
            routed.append(ri)
            if ROW_LIMIT is not None and len(routed) >= ROW_LIMIT:
                break

    img_dir = _find_image_dir(str(df.iloc[0]["image_file"]))
    q_nn = df["question_image_file"].dropna()
    q_img_dir = _find_image_dir(str(q_nn.iloc[0])) if len(q_nn) > 0 else None

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", f"{MODEL_ID}_{REASONING_EFFORT}_{SPLIT}_k{TOP_K}")
    jsonl_path = OUT_DIR / f"proxy_judge_{slug}.jsonl"

    done_keys: Set[str] = set()
    kept_recs: List[Dict[str, Any]] = []
    if jsonl_path.exists():
        with open(jsonl_path, "r", encoding="utf-8") as fin:
            for line in fin:
                s = line.strip()
                if not s:
                    continue
                obj = json.loads(s)
                if isinstance(obj.get("parsed"), dict) and obj.get("cache_key"):
                    done_keys.add(str(obj["cache_key"]))
                    kept_recs.append(obj)
        jsonl_path.write_text(
            ("\n".join(json.dumps(r, ensure_ascii=False) for r in kept_recs) + "\n") if kept_recs else "",
            encoding="utf-8",
        )

    jobs: List[Tuple[int, str, List[str], str, Dict[str, Any]]] = []
    for ri in routed:
        rd = df.iloc[ri].to_dict()
        tid = str(rd["trace_id"])
        fwd = shortlists[ri]
        rev = list(reversed(fwd))
        for ord_name, cands in (("fwd", fwd), ("rev", rev)):
            sh = hashlib.sha256(",".join(cands).encode("utf-8")).hexdigest()[:10]
            ck = f"{tid}|{MODEL_ID}|{ord_name}|{sh}"
            if ck not in done_keys:
                jobs.append((ri, ord_name, cands, ck, dict(rd)))

    print(f"[ProxyJudge] model={MODEL_ID} | split={SPLIT} | routed={len(routed)}/{len(df)} | jobs={len(jobs)} | resumed={len(done_keys)} | bal=${start_bal:.2f}")
    endpoint = base_url.rstrip("/") + "/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    static_prefix = (
        "You are a senior K-12 mathematics pedagogy judge choosing the single best root misconception code.\n"
        f"{CONFUSION_CONTRAST_RULES}\n"
        'Respond ONLY with JSON: {"probs": {"A": 0.65, "B": 0.25, "C": 0.10}, "top1": "A", "reason": "one sentence"}'
    )
    lock = threading.Lock()
    stop_flag = threading.Event()
    done_cnt = 0
    err_cnt = 0

    def _call(job: Tuple[int, str, List[str], str, Dict[str, Any]]) -> Tuple[bool, str]:
        if stop_flag.is_set():
            return False, "STOPPED_LOW_BALANCE"
        ri, ord_name, cands, ck, rd = job
        urls: List[str] = []
        if q_img_dir is not None and pd.notna(rd.get("question_image_file")):
            qp = q_img_dir / str(rd["question_image_file"])
            if qp.exists():
                urls.append(_encode_jpeg_url(qp, 896))
        urls.append(_encode_jpeg_url(img_dir / str(rd["image_file"]), MAX_IMG_SIDE))

        opts = _format_options(cands, defs, str(rd.get("question_id", "")), ex_index)
        valid_letters = ",".join(LETTERS[:len(cands)])
        note = notes_map.get(str(rd["trace_id"]), "(none)")
        prompt = (
            f"Grade: {rd.get('grade', '')} | Topic: {rd.get('topic_name', '')}\n"
            f"Question: {str(rd.get('question_text', ''))[:320]}\n"
            f"Official Answer: {rd.get('correct_answer', '')}\n"
            f"Prior Reader Note: {note}\n\n"
            f"Candidates (strictly from {valid_letters}):\n{opts}"
        )
        content: List[Dict[str, Any]] = [{"type": "text", "text": static_prefix}]
        content.extend({"type": "image_url", "image_url": {"url": u}} for u in urls)
        content.append({"type": "text", "text": prompt})
        payload: Dict[str, Any] = {
            "model": MODEL_ID,
            "messages": [{"role": "user", "content": content}],
            "temperature": 0.0,
            "max_tokens": MAX_TOKENS,
            "reasoning_effort": REASONING_EFFORT,
        }
        t0 = time.time()
        raw_text = ""
        err: Optional[str] = None
        for att in range(4):
            try:
                r = requests.post(endpoint, headers=headers, json=payload, timeout=120)
                if r.status_code == 200:
                    raw_text = str(r.json()["choices"][0]["message"]["content"] or "").strip()
                    err = None
                    break
                if r.status_code == 400 and "reasoning_effort" in r.text and payload.pop("reasoning_effort", None) is not None:
                    continue
                if r.status_code in (402, 403) and "quota" in r.text.lower():
                    stop_flag.set()
                    err = f"QUOTA_STOP_{r.status_code}"
                    break
                err = f"HTTP_{r.status_code}"
                time.sleep(min(20.0, 2.0 * (2 ** att)))
            except Exception as exc:
                err = type(exc).__name__
                time.sleep(min(20.0, 2.0 * (2 ** att)))
        parsed = _extract_json_object(raw_text) if err is None else None
        rec = {
            "cache_key": ck,
            "trace_id": str(rd["trace_id"]),
            "row_idx": ri,
            "order": ord_name,
            "candidates": cands,
            "latency_s": round(time.time() - t0, 3),
            "error": err,
            "parsed": parsed,
        }
        with lock:
            with open(jsonl_path, "a", encoding="utf-8") as fout:
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return (parsed is not None), (err or "OK")

    if jobs:
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
            futs = [pool.submit(_call, j) for j in jobs]
            for fut in as_completed(futs):
                ok, st = fut.result()
                done_cnt += 1
                if not ok:
                    err_cnt += 1
                if done_cnt % 20 == 0 or done_cnt == len(jobs):
                    bal_now = -1.0
                    try:
                        br = requests.get(f"{models_root}/quota/balance", headers={"Authorization": f"Bearer {api_key}"}, timeout=10)
                        if br.status_code == 200:
                            bal_now = float(br.json().get("balanceUsd", -1.0))
                            if 0 <= bal_now <= STOP_AT_BALANCE_USD:
                                stop_flag.set()
                    except Exception as exc:
                        print(f"  [warn] balance check failed: {type(exc).__name__}")
                    print(f"  progress {done_cnt}/{len(jobs)} | errors={err_cnt} | bal=${bal_now:.2f} | last={st}")

    all_recs: List[Dict[str, Any]] = []
    with open(jsonl_path, "r", encoding="utf-8") as fin:
        for line in fin:
            s = line.strip()
            if s:
                all_recs.append(json.loads(s))
    j_probs, j_conf, j_stats = aggregate_dual_order(all_recs, len(df), classes)
    np.save(OUT_DIR / f"proxy_judge_probs_{slug}.npy", j_probs)
    np.save(OUT_DIR / f"proxy_judge_conf_{slug}.npy", j_conf)

    summary: Dict[str, Any] = {
        "model_id": MODEL_ID,
        "split": SPLIT,
        "reasoning_effort": REASONING_EFFORT,
        "routed_rows": len(routed),
        "start_balance_usd": start_bal,
        **j_stats,
    }
    (OUT_DIR / f"proxy_judge_summary_{slug}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[ProxyJudge] DONE:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    run()
