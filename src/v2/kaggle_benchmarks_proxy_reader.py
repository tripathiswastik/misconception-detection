"""Drop-in CPU script/cell for Kaggle Benchmarks Task notebooks (free $10/day, $100/mo AI Quota).

How to run:
1. Go to https://www.kaggle.com/benchmarks -> Create -> New Task (CPU, NO GPU queue!).
2. Click '+ Add Input' and attach competition: misconception-detection-in-k-12-student-math-workings.
3. Paste this file into a code cell (or upload) and run.
   - Auto-reads MODEL_PROXY_URL and MODEL_PROXY_API_KEY (never printed).
   - Lists live model slugs and checks live balanceUsd before spending quota.
   - Saves resumable JSONL + averaged probs (.npy) + summary.json to /kaggle/working/v2_proxy/.

Design matches 1st/2nd/10th-place winners (0.829-0.844 Private LB):
- Dual-image: student photo + question diagram when present.
- Analysis-before-naming JSON: transcription, worked solution, answer check, findings, top-5 & probs.
- Supports example-free mode (hard-row unbiased) AND leave-one-out same-question mode (10th place).
- Safety budget stop (STOP_AT_BALANCE_USD) + resumable JSONL cache.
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

# ==================== CONFIG (edit these per run) ====================
PILOT_ONLY: bool = True    # True -> 150 balanced rows first (~$0.10-0.50); False -> full split
SPLIT: str = "train"       # "train" | "test"
N_PASSES: int = 1          # 1 = fast initial pass; 2-3 = Read Many Times averaging
PREFERRED_MODELS = [
    "google/gemini-3.8-flash",
    "google/gemini-3.6-flash",
    "google/gemini-4-argon",
    "google/gemini-3.5-flash-lite",
    "google/gemma-4-31b-it",
]
REASONING_EFFORT: str = "low"  # "low" for all rows; "high" for hard rows (top_prob < 0.85)
MAX_SAME_Q_EXAMPLES: int = 0   # 0 = example-free (best on hard rows!); 4-6 = LOO same-Q (10th place)
ROW_START: int = 0             # Slice start (inclusive) for multi-day batching (e.g. 0, 1550, 3100)
ROW_END: Optional[int] = None  # Slice end (exclusive); None = full split
HARD_ONLY_FROM_JSONL: str = "" # Optional path to pass-1 JSONL to re-read only rows with top_prob < 0.85
HARD_TOP_PROB_THRESH = 0.85
MAX_WORKERS: int = 6
MAX_IMG_SIDE: int = 1024
MAX_TOKENS: int = 8192     # Prevents thinking-token truncation mid-JSON
STOP_AT_BALANCE_USD = 0.50
OUT_DIR = Path("/kaggle/working/v2_proxy")
# ===================================================================


def find_kaggle_file(filename: str) -> Path:
    hits = glob.glob(f"/kaggle/input/**/{filename}", recursive=True)
    if not hits:
        hits = glob.glob(f"/kaggle/**/{filename}", recursive=True)
    if not hits:
        raise FileNotFoundError(
            f"Could not find {filename}. Attach 'misconception-detection-in-k-12-student-math-workings' via + Add Input."
        )
    return Path(hits[0])


def find_image_dir(sample_filename: str) -> Path:
    hits = glob.glob(f"/kaggle/input/**/{sample_filename}", recursive=True)
    if not hits:
        hits = glob.glob(f"/kaggle/**/{sample_filename}", recursive=True)
    if not hits:
        raise FileNotFoundError(f"Could not locate image {sample_filename}")
    return Path(hits[0]).parent


def build_taxonomy_block(taxonomy_csv: Path) -> Tuple[str, List[str]]:
    codes: List[str] = []
    lines: List[str] = [
        "NONE | Clean or correct working (no root misconception; harmless slips only)"
    ]
    with open(taxonomy_csv, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            cid = str(row.get("id", "")).strip()
            if not cid:
                continue
            codes.append(cid)
            name = " ".join(str(row.get("name", "")).split())
            desc = " ".join(str(row.get("description", "")).split())
            if len(desc) > 220:
                desc = desc[:217].rstrip() + "..."
            lines.append(f"{cid} | {name}: {desc}")
    return "\n".join(lines), ["NONE"] + sorted(set(codes))


def get_proxy_info() -> Tuple[str, str, str, float, List[str]]:
    base_url = os.environ.get("MODEL_PROXY_URL", "").strip()
    api_key = os.environ.get("MODEL_PROXY_API_KEY", "").strip()
    if not base_url or not api_key:
        raise RuntimeError(
            "MODEL_PROXY_URL / MODEL_PROXY_API_KEY not found. "
            "Run this inside a Kaggle Benchmarks Task notebook (kaggle.com/benchmarks -> Create -> New Task)."
        )
    headers = {"Authorization": f"Bearer {api_key}"}
    models_root = os.path.dirname(base_url.rstrip("/"))
    m_resp = requests.get(models_root, headers=headers, timeout=20)
    slugs: List[str] = []
    if m_resp.status_code == 200:
        data = m_resp.json().get("data", [])
        slugs = [str(x.get("id", "")) for x in data if x.get("id")]
    b_resp = requests.get(f"{models_root}/quota/balance", headers=headers, timeout=20)
    balance = float(b_resp.json().get("balanceUsd", 0.0)) if b_resp.status_code == 200 else -1.0
    return base_url, api_key, models_root, balance, slugs


def pick_model(available: List[str], preferred: Sequence[str]) -> str:
    avail_set = set(available)
    for m in preferred:
        if m in avail_set:
            return m
    for m in available:
        if "gemini" in m.lower() and "flash" in m.lower():
            return m
    raise RuntimeError(f"No matching Gemini Flash model found in proxy catalog: {available[:30]}")


def encode_jpeg_url(img_path: Path, max_side: int) -> str:
    img = Image.open(img_path).convert("RGB")
    img.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("utf-8")


def extract_root_finding_text(raw_misc: Any, max_words: int = 35) -> str:
    if raw_misc is None or (isinstance(raw_misc, float) and np.isnan(raw_misc)):
        return "Clean."
    try:
        items = json.loads(str(raw_misc))
    except Exception:
        return " ".join(str(raw_misc).split()[:max_words])
    if not isinstance(items, list) or not items:
        return "Clean."
    chosen = next((x for x in items if isinstance(x, dict) and x.get("root") is True), items[0])
    step = str(chosen.get("step", "")).strip()
    txt = " ".join(str(chosen.get("text", "")).split()[:max_words])
    return f"[{step}] {txt}" if step else txt


def build_prompt(
    row: Dict[str, Any],
    has_q_img: bool,
    few_shot_block: str,
    pass_idx: int,
) -> str:
    hints = [
        "Trace every handwritten line carefully from top to bottom before picking codes.",
        "Solve the question independently first, then compare line-by-line to find the FIRST root error.",
        "Double-check signs, fractions, units, and whether the student stopped at an intermediate quantity.",
    ]
    img_note = (
        "Two images attached: (1) Question Diagram, (2) Student Handwritten Work.\n"
        if has_q_img
        else "One image attached: Student Handwritten Work.\n"
    )
    ex_section = f"\nLabelled workings from the SAME question (reference only; do NOT copy blindly if error differs):\n{few_shot_block}\n" if few_shot_block else ""
    return (
        f"{img_note}"
        f"Grade: {row.get('grade', '')} | Topic: {row.get('topic_name', '')}\n"
        f"Question: {row.get('question_text', '')}\n"
        f"Official Correct Answer: {row.get('correct_answer', '')}\n"
        f"{ex_section}\n"
        f"Instructions: {hints[pass_idx % len(hints)]}\n"
        "Prefer the most specific topic misconception code over generic codes (WOP-01/CAL-01/ANS-01/OTH-00) whenever a specific code fits. "
        "If final_answer_correct is true and work has no major conceptual error, choose NONE.\n"
        "Respond ONLY with a single valid JSON object:\n"
        "{\n"
        '  "orientation_deg": 0,\n'
        '  "transcription": "L1 | ...\\nL2 | ...",\n'
        '  "model_worked_solution": "concise correct solution",\n'
        '  "student_final_answer": "exact student final answer or UNREADABLE",\n'
        '  "final_answer_correct": true,\n'
        '  "first_wrong_step": "L? | explanation or NONE",\n'
        '  "findings": [{"step": "L?", "code": "CODE", "is_root": true, "explanation": "..."}],\n'
        '  "top5_codes": ["CODE1", "CODE2", "CODE3", "CODE4", "CODE5"],\n'
        '  "code_probs": {"CODE1": 0.65, "CODE2": 0.20, "CODE3": 0.10, "CODE4": 0.03, "CODE5": 0.02}\n'
        "}"
    )


def _parse_json_dict(raw: str) -> Optional[Dict[str, Any]]:
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def extract_json_object(raw_text: str) -> Optional[Dict[str, Any]]:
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


def parsed_to_probs(parsed: Optional[Dict[str, Any]], classes: Sequence[str], floor: float = 1e-4) -> List[float]:
    n_c = len(classes)
    c2i = {c: i for i, c in enumerate(classes)}
    low = {c.lower(): c for c in classes}
    vec = [floor] * n_c
    if isinstance(parsed, dict):
        assigned = False
        cp = parsed.get("code_probs")
        if isinstance(cp, dict):
            for k, v in cp.items():
                code = low.get(str(k).strip().lower())
                if code is None:
                    continue
                try:
                    fv = float(v)
                except (TypeError, ValueError):
                    continue
                if fv > 0:
                    vec[c2i[code]] = max(vec[c2i[code]], fv)
                    assigned = True
        if not assigned:
            top = parsed.get("top5_codes") or parsed.get("top3_codes") or []
            ws = [0.55, 0.22, 0.12, 0.07, 0.04]
            for rk, raw_c in enumerate(top[:5]):
                code = low.get(str(raw_c).strip().lower())
                if code is not None:
                    vec[c2i[code]] = max(vec[c2i[code]], ws[rk])
    tot = sum(vec)
    return [x / tot for x in vec]


def run() -> None:
    base_url, api_key, models_root, start_bal, slugs = get_proxy_info()
    model_id = pick_model(slugs, PREFERRED_MODELS)
    print(f"[Proxy] Balance=${start_bal:.2f} | Selected={model_id} | Gemini models={[s for s in slugs if 'gemini' in s.lower()][:15]}")
    if 0 <= start_bal <= STOP_AT_BALANCE_USD:
        raise RuntimeError(f"Insufficient proxy balance (${start_bal:.2f} <= ${STOP_AT_BALANCE_USD:.2f}).")

    tax_path = find_kaggle_file("taxonomy_v1.csv")
    train_path = find_kaggle_file("train.csv")
    target_path = train_path if SPLIT == "train" else find_kaggle_file("test.csv")
    taxonomy_block, classes = build_taxonomy_block(tax_path)
    p_hash = hashlib.sha256(taxonomy_block.encode("utf-8")).hexdigest()[:10]

    train_df = cast(pd.DataFrame, pd.read_csv(train_path))
    df = cast(pd.DataFrame, train_df.copy() if SPLIT == "train" else pd.read_csv(target_path))

    # Optional hard-row filter or row-range batching
    slice_tag = ""
    if HARD_ONLY_FROM_JSONL and Path(HARD_ONLY_FROM_JSONL).exists():
        hard_ids: Set[str] = set()
        with open(HARD_ONLY_FROM_JSONL, "r", encoding="utf-8") as fin:
            for line in fin:
                r = json.loads(line)
                if isinstance(r.get("parsed"), dict):
                    pv = parsed_to_probs(r["parsed"], classes)
                    if max(pv) < HARD_TOP_PROB_THRESH:
                        hard_ids.add(str(r["trace_id"]))
        df = cast(pd.DataFrame, df[df["trace_id"].astype(str).isin(hard_ids)].reset_index(drop=True))
        slice_tag = "_hard"
        print(f"[Proxy] Hard-only filter (< {HARD_TOP_PROB_THRESH}): {len(df)} rows")
    elif PILOT_ONLY:
        if "final_answer_correct" in df.columns:
            pos = df[df["final_answer_correct"].astype(bool)]
            neg = df[~df["final_answer_correct"].astype(bool)]
            df = cast(
                pd.DataFrame,
                pd.concat([pos.sample(min(75, len(pos)), random_state=42), neg.sample(min(75, len(neg)), random_state=42)])
                .sample(frac=1.0, random_state=42)
                .reset_index(drop=True),
            )
        else:
            df = df.sample(min(150, len(df)), random_state=42).reset_index(drop=True)
    elif ROW_START > 0 or ROW_END is not None:
        end_i = len(df) if ROW_END is None else min(len(df), ROW_END)
        df = cast(pd.DataFrame, df.iloc[ROW_START:end_i].reset_index(drop=True))
        slice_tag = f"_{ROW_START}_{end_i}"
        print(f"[Proxy] Batch slice [{ROW_START}:{end_i}]: {len(df)} rows")

    img_dir = find_image_dir(str(df.iloc[0]["image_file"]))
    q_nn = df["question_image_file"].dropna()
    q_img_dir = find_image_dir(str(q_nn.iloc[0])) if len(q_nn) > 0 else None

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", f"{model_id}_{REASONING_EFFORT}_ex{MAX_SAME_Q_EXAMPLES}")
    tag = f"{SPLIT}_pilot{len(df)}" if PILOT_ONLY else f"{SPLIT}{slice_tag}"
    jsonl_path = OUT_DIR / f"proxy_reads_{slug}_{tag}.jsonl"

    done_keys: Set[str] = set()
    if jsonl_path.exists():
        kept: List[str] = []
        with open(jsonl_path, "r", encoding="utf-8") as fin:
            for line in fin:
                s = line.strip()
                if not s:
                    continue
                obj = json.loads(s)
                if isinstance(obj.get("parsed"), dict) and obj.get("cache_key"):
                    done_keys.add(str(obj["cache_key"]))
                    kept.append(json.dumps(obj, ensure_ascii=False))
        jsonl_path.write_text(("\n".join(kept) + "\n") if kept else "", encoding="utf-8")

    # Pre-index train examples by question_id (strictly leave-one-out on train)
    by_q: Dict[str, List[Dict[str, Any]]] = {}
    if MAX_SAME_Q_EXAMPLES > 0:
        for _, r in train_df.iterrows():
            by_q.setdefault(str(r["question_id"]), []).append(dict(r.to_dict()))

    jobs: List[Tuple[int, str, str, Dict[str, Any]]] = []
    for p_id in range(N_PASSES):
        for i in range(len(df)):
            rd = df.iloc[i].to_dict()
            tid = str(rd["trace_id"])
            ck = hashlib.sha256(f"{tid}|{model_id}|{REASONING_EFFORT}|{p_id}|{p_hash}".encode("utf-8")).hexdigest()[:24]
            if ck not in done_keys:
                jobs.append((p_id, tid, ck, rd))

    print(f"[Proxy] split={tag} | rows={len(df)} x {N_PASSES} | pending={len(jobs)} | resumed={len(done_keys)}")
    endpoint = base_url.rstrip("/") + "/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    lock = threading.Lock()
    stop_flag = threading.Event()
    done_cnt = 0
    err_cnt = 0

    def _call(job: Tuple[int, str, str, Dict[str, Any]]) -> Tuple[bool, str]:
        if stop_flag.is_set():
            return False, "STOPPED_LOW_BALANCE"
        p_id, tid, ck, rd = job
        urls: List[str] = []
        has_q = False
        if q_img_dir is not None and pd.notna(rd.get("question_image_file")):
            qp = q_img_dir / str(rd["question_image_file"])
            if qp.exists():
                urls.append(encode_jpeg_url(qp, 896))
                has_q = True
        urls.append(encode_jpeg_url(img_dir / str(rd["image_file"]), MAX_IMG_SIDE))

        fs_lines: List[str] = []
        if MAX_SAME_Q_EXAMPLES > 0:
            cands = [x for x in by_q.get(str(rd["question_id"]), []) if str(x["trace_id"]) != tid]
            for ex in cands[:MAX_SAME_Q_EXAMPLES]:
                fs_lines.append(
                    f"- root={ex.get('root_code')} | fac={ex.get('final_answer_correct')} | {extract_root_finding_text(ex.get('misconceptions'), 25)}"
                )
        # Static prefix first triggers automatic prefix caching (~8x cheaper input tokens)
        static_prefix = (
            "You are an expert K-12 mathematics teacher diagnosing Indonesian student handwritten work.\n"
            "Valid root codes (choose ONLY from this exact list; code_probs must sum to 1.0):\n"
            f"{taxonomy_block}"
        )
        prompt = build_prompt(rd, has_q, "\n".join(fs_lines), p_id)
        content: List[Dict[str, Any]] = [{"type": "text", "text": static_prefix}]
        content.extend({"type": "image_url", "image_url": {"url": u}} for u in urls)
        content.append({"type": "text", "text": prompt})
        payload: Dict[str, Any] = {
            "model": model_id,
            "messages": [{"role": "user", "content": content}],
            "temperature": 0.0 if p_id == 0 else 0.5,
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
                if r.status_code == 400 and "response_format" in r.text and payload.pop("response_format", None) is not None:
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
        parsed = extract_json_object(raw_text) if err is None else None
        rec = {
            "cache_key": ck,
            "trace_id": tid,
            "model_id": model_id,
            "pass_id": p_id,
            "reasoning_effort": REASONING_EFFORT,
            "has_question_image": has_q,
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
                if done_cnt % 25 == 0 or done_cnt == len(jobs):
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

    # Aggregate & score
    agg = np.zeros((len(df), len(classes)), dtype=np.float64)
    cnt = np.zeros(len(df), dtype=np.int64)
    id2r = {str(t): i for i, t in enumerate(df["trace_id"].astype(str).tolist())}
    ans_ok = 0
    ans_n = 0
    with open(jsonl_path, "r", encoding="utf-8") as fin:
        for line in fin:
            rec = json.loads(line)
            p_obj = rec.get("parsed")
            ri = id2r.get(str(rec.get("trace_id", "")))
            if isinstance(p_obj, dict) and ri is not None:
                agg[ri] += np.array(parsed_to_probs(p_obj, classes), dtype=np.float64)
                cnt[ri] += 1
                if "final_answer_correct" in df.columns and isinstance(p_obj.get("final_answer_correct"), bool):
                    ans_n += 1
                    ans_ok += int(p_obj["final_answer_correct"] == bool(df.iloc[ri]["final_answer_correct"]))
    valid = cnt > 0
    agg[valid] /= cnt[valid, None]
    npy_path = OUT_DIR / f"proxy_probs_{slug}_{tag}.npy"
    np.save(npy_path, agg)

    summary: Dict[str, Any] = {
        "model_id": model_id,
        "split": tag,
        "reasoning_effort": REASONING_EFFORT,
        "max_same_q_examples": MAX_SAME_Q_EXAMPLES,
        "eval_rows": int(np.sum(valid)),
        "answer_check_acc": (ans_ok / ans_n) if ans_n else None,
        "start_balance_usd": start_bal,
    }
    if "root_code" in df.columns and np.any(valid):
        y_true = df["root_code"].fillna("NONE").astype(str).tolist()
        scs: List[float] = []
        for ri in np.where(valid)[0]:
            top3 = [classes[int(c)] for c in np.argsort(-agg[ri], kind="mergesort")[:3]]
            sc = 0.0
            for rk, cand in enumerate(top3, start=1):
                if cand == y_true[ri]:
                    sc = 1.0 / rk
                    break
            scs.append(sc)
        summary["raw_map3"] = float(np.mean(scs))
    (OUT_DIR / f"proxy_summary_{slug}_{tag}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[Proxy] DONE:", json.dumps(summary, indent=2))
    print(f"[Proxy] Outputs saved to {OUT_DIR}")


if __name__ == "__main__":
    run()
