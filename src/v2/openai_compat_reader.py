"""Parallel dual-image OpenAI-compatible VLM reader (Groq qwen/qwen3.8-27b, etc.).

Resolves API keys from env, d:/ag-ai/.omniroute-data/.env, or d:/ag-ai/.env
without printing secrets. Outputs the exact same JSONL/NPY/summary schema as
reader_multipass.py and gemini_reader.py for apples-to-apples evaluation.
"""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import io
import json
import os
from pathlib import Path
import re
import threading
import time
from typing import Any, Dict, List, Optional, Set, Tuple, cast

import numpy as np
import pandas as pd
from PIL import Image
import requests  # type: ignore[import-untyped]

from src.config import PATHS  # pyrefly: ignore[missing-import]
from src.data.taxonomy import LABEL_NONE  # pyrefly: ignore[missing-import]
from src.v2.calibration import compute_class_shares, saerens_align  # pyrefly: ignore[missing-import]
from src.v2.eval_harness import load_canonical_data  # pyrefly: ignore[missing-import]
from src.v2.reader_multipass import (  # pyrefly: ignore[missing-import]
    _resolve_image_map,
    _select_pilot_indices,
    build_reader_prompt,
    build_taxonomy_block,
    extract_json_object,
    make_cache_key,
    scores_to_prob_vector,
)

DEFAULT_OUT_DIR = PATHS.project_root / "artifacts" / "v2" / "reads"
PROVIDER_DEFAULTS: Dict[str, Tuple[str, str, str]] = {
    "groq": ("https://api.groq.com/openai/v1/chat/completions", "GROQ_API_KEY", "qwen/qwen3.8-27b"),
    "deepseek": ("https://api.deepseek.com/chat/completions", "DEEPSEEK_API_KEY", "deepseek-flash"),
}


def _load_api_key(env_name: str) -> str:
    val = os.environ.get(env_name, "").strip()
    if val:
        return val
    candidates = [
        PATHS.project_root.parent / ".omniroute-data" / ".env",
        PATHS.project_root.parent / ".env",
        PATHS.project_root / ".env",
    ]
    for p in candidates:
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if s.startswith(env_name + "="):
                found = s.split("=", 1)[1].strip().strip('"').strip("'")
                if found:
                    return found
    raise RuntimeError(f"Missing {env_name} in env or workspace .env files.")


def _encode_resized_image(image_path: Path, max_side: int = 1280) -> str:
    """Resize preserving aspect ratio and encode as compact JPEG data URL."""
    img = Image.open(image_path).convert("RGB")
    img.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=88)
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    return f"data:image/jpeg;base64,{b64}"


def _call_chat_once(
    endpoint: str,
    api_key: str,
    model_id: str,
    image_urls: List[str],
    prompt: str,
    temperature: float,
    max_tokens: int = 1024,
    max_retries: int = 5,
    timeout_s: int = 90,
) -> Tuple[str, Optional[str]]:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    content: List[Dict[str, Any]] = [
        {"type": "image_url", "image_url": {"url": u}} for u in image_urls
    ]
    content.append({"type": "text", "text": prompt})
    payload: Dict[str, Any] = {
        "model": model_id,
        "messages": [{"role": "user", "content": content}],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "response_format": {"type": "json_object"},
    }

    last_err: Optional[str] = None
    for attempt in range(max_retries):
        try:
            resp = requests.post(endpoint, headers=headers, json=payload, timeout=timeout_s)
            if resp.status_code == 200:
                data = resp.json()
                choices = data.get("choices") or []
                if not choices:
                    return "", "EMPTY_CHOICES"
                msg = choices[0].get("message", {}).get("content", "")
                if isinstance(msg, list):
                    msg = "".join(str(x.get("text", "")) for x in msg if isinstance(x, dict))
                return str(msg).strip(), None
            if resp.status_code == 400 and "response_format" in resp.text and payload.pop("response_format", None) is not None:
                continue
            if resp.status_code in (429, 500, 502, 503, 504):
                last_err = f"HTTP_{resp.status_code}"
                retry_after = resp.headers.get("Retry-After")
                if retry_after:
                    try:
                        wait_s = min(30.0, float(retry_after) + 0.5)
                    except ValueError:
                        wait_s = min(25.0, 2.0 * (2 ** attempt))
                else:
                    wait_s = min(25.0, 2.0 * (2 ** attempt))
                time.sleep(wait_s)
                continue
            return "", f"HTTP_{resp.status_code}: {resp.text[:180]}"
        except requests.RequestException as exc:
            last_err = type(exc).__name__
            time.sleep(min(20.0, 2.0 * (2 ** attempt)))
    return "", last_err or "UNKNOWN_ERROR"


def run_reader(args: argparse.Namespace) -> None:
    default_url, env_name, default_model = PROVIDER_DEFAULTS[args.provider]
    endpoint = args.endpoint or default_url
    model_id = args.model or default_model
    api_key = _load_api_key(env_name)

    taxonomy_block, classes = build_taxonomy_block(PATHS.taxonomy_csv)
    prompt_hash = hashlib.sha256(taxonomy_block.encode("utf-8")).hexdigest()[:12]

    train_full, test_full, _splits, _all_cl, generic_codes = load_canonical_data()
    train_shares = compute_class_shares(
        train_full["root_code"].fillna(LABEL_NONE).astype(str).tolist(), classes
    )

    df = cast(pd.DataFrame, train_full.copy() if args.split == "train" else test_full.copy())
    if args.limit is not None:
        idxs = _select_pilot_indices(df, n_total=args.limit, seed=42)
        df = cast(pd.DataFrame, df.loc[idxs].reset_index(drop=True))
    elif args.pilot:
        idxs = _select_pilot_indices(df, n_total=150, seed=42)
        df = cast(pd.DataFrame, df.loc[idxs].reset_index(drop=True))

    img_dir = _resolve_image_map(PATHS.data_dir, str(df.iloc[0]["image_file"]))
    if img_dir is None:
        raise FileNotFoundError(f"Could not locate {args.split} image directory under {PATHS.data_dir}")

    q_img_dir: Optional[Path] = None
    q_nonnull = df["question_image_file"].dropna()
    if len(q_nonnull) > 0:
        q_img_dir = _resolve_image_map(PATHS.data_dir, str(q_nonnull.iloc[0]))

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", f"{args.provider}_{model_id}")
    tag = f"{args.split}_pilot{len(df)}" if (args.pilot or args.limit is not None) else args.split
    jsonl_path = out_dir / f"reads_{model_slug}_{tag}.jsonl"

    # Keep only valid parsed rows on resume so transient 429/5xx rows retry cleanly
    done_keys: Set[str] = set()
    if jsonl_path.exists():
        kept_lines: List[str] = []
        with open(jsonl_path, "r", encoding="utf-8") as fin:
            for line in fin:
                s = line.strip()
                if not s:
                    continue
                try:
                    obj = json.loads(s)
                except json.JSONDecodeError:
                    continue
                if isinstance(obj.get("parsed"), dict) and obj.get("cache_key"):
                    done_keys.add(str(obj["cache_key"]))
                    kept_lines.append(json.dumps(obj, ensure_ascii=False))
        jsonl_path.write_text(("\n".join(kept_lines) + "\n") if kept_lines else "", encoding="utf-8")

    jobs: List[Tuple[int, int, str, str, Dict[str, Any]]] = []
    for pass_id in range(args.n_passes):
        for row_i in range(len(df)):
            row_dict = df.iloc[row_i].to_dict()
            trace_id = str(row_dict["trace_id"])
            ck = make_cache_key(trace_id, f"{args.provider}:{model_id}", pass_id, prompt_hash)
            if ck not in done_keys:
                jobs.append((pass_id, row_i, trace_id, ck, row_dict))

    print(
        f"[CompatReader] provider={args.provider} | model={model_id} | split={tag} "
        f"| rows={len(df)} x {args.n_passes} | pending={len(jobs)} | resumed={len(done_keys)} | workers={args.workers}"
    )

    write_lock = threading.Lock()
    errors = 0
    done_now = 0

    def _run_job(job: Tuple[int, int, str, str, Dict[str, Any]]) -> Tuple[bool, str]:
        pass_id, _row_i, trace_id, ck, row_dict = job
        temp = 0.0 if pass_id == 0 else float(args.temperature)
        image_urls: List[str] = []
        has_q_img = False
        q_file = row_dict.get("question_image_file")
        if q_img_dir is not None and pd.notna(q_file):
            qp = q_img_dir / str(q_file)
            if qp.exists():
                image_urls.append(_encode_resized_image(qp, max_side=1024))
                has_q_img = True
        sp = img_dir / str(row_dict["image_file"])
        image_urls.append(_encode_resized_image(sp, max_side=args.max_side))

        prompt = build_reader_prompt(
            question_text=str(row_dict.get("question_text", "")),
            grade=row_dict.get("grade", ""),
            topic_name=str(row_dict.get("topic_name", "")),
            correct_answer=str(row_dict.get("correct_answer", "")),
            taxonomy_block=taxonomy_block,
            has_question_image=has_q_img,
            pass_idx=pass_id,
        )
        t0 = time.time()
        raw_text, err = _call_chat_once(
            endpoint=endpoint,
            api_key=api_key,
            model_id=model_id,
            image_urls=image_urls,
            prompt=prompt,
            temperature=temp,
        )
        lat = round(time.time() - t0, 3)
        parsed = extract_json_object(raw_text) if err is None else None
        rec = {
            "cache_key": ck,
            "trace_id": trace_id,
            "model_id": f"{args.provider}:{model_id}",
            "pass_id": pass_id,
            "temperature": temp,
            "has_question_image": has_q_img,
            "latency_s": lat,
            "error": err,
            "parsed": parsed,
            "raw_text": raw_text[:400] if parsed is None else None,
        }
        with write_lock:
            with open(jsonl_path, "a", encoding="utf-8") as fout:
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return (parsed is not None), (err or ("OK" if parsed is not None else "PARSE_FAIL"))

    if jobs:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(_run_job, j) for j in jobs]
            for fut in as_completed(futs):
                ok, status = fut.result()
                done_now += 1
                if not ok:
                    errors += 1
                if done_now % 20 == 0 or done_now == len(jobs):
                    print(f"  progress {done_now}/{len(jobs)} | errors={errors} | last={status}")

    # Aggregate JSONL -> (N, 76) probability matrix + Gate 1 summary
    agg = np.zeros((len(df), len(classes)), dtype=np.float64)
    cnt = np.zeros(len(df), dtype=np.int64)
    id_to_row = {str(tid): i for i, tid in enumerate(df["trace_id"].astype(str).tolist())}
    n_records = 0
    n_parsed = 0
    n_ans_eval = 0
    n_ans_ok = 0
    latencies: List[float] = []

    if jsonl_path.exists():
        with open(jsonl_path, "r", encoding="utf-8") as fin:
            for line in fin:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                n_records += 1
                if rec.get("latency_s") is not None:
                    latencies.append(float(rec["latency_s"]))
                p_obj = rec.get("parsed")
                ri = id_to_row.get(str(rec.get("trace_id", "")))
                if isinstance(p_obj, dict):
                    n_parsed += 1
                    if ri is not None:
                        agg[ri] += np.array(scores_to_prob_vector(p_obj, classes), dtype=np.float64)
                        cnt[ri] += 1
                        if "final_answer_correct" in df.columns:
                            pred_fc = p_obj.get("final_answer_correct")
                            if isinstance(pred_fc, bool):
                                gold_fc = bool(df.iloc[ri]["final_answer_correct"])
                                n_ans_eval += 1
                                if pred_fc == gold_fc:
                                    n_ans_ok += 1

    valid = cnt > 0
    agg[valid] /= cnt[valid, None]
    npy_path = out_dir / f"probs_{model_slug}_{tag}.npy"
    np.save(npy_path, agg)

    summary: Dict[str, Any] = {
        "model_id": f"{args.provider}:{model_id}",
        "split": tag,
        "n_rows": int(len(df)),
        "n_passes": int(args.n_passes),
        "total_records": n_records,
        "json_parse_rate": (n_parsed / n_records) if n_records else 0.0,
        "answer_check_acc": (n_ans_ok / n_ans_eval) if n_ans_eval else None,
        "answer_check_eval_n": n_ans_eval,
        "avg_latency_s": float(np.mean(latencies)) if latencies else None,
        "eval_rows": int(np.sum(valid)),
    }

    if "root_code" in df.columns and np.any(valid):
        y_true = df["root_code"].fillna(LABEL_NONE).astype(str).tolist()
        valid_idx = np.where(valid)[0]

        def _score(mat: np.ndarray) -> Tuple[float, float, float]:
            scs: List[float] = []
            top1_codes: List[str] = []
            for ri in valid_idx:
                order = np.argsort(-mat[ri], kind="mergesort")[:3]
                top3 = [classes[int(c)] for c in order]
                top1_codes.append(top3[0])
                sc = 0.0
                for rk, cand in enumerate(top3, start=1):
                    if cand == y_true[ri]:
                        sc = 1.0 / rk
                        break
                scs.append(sc)
            return (
                float(np.mean(scs)),
                float(np.mean([c == LABEL_NONE for c in top1_codes])),
                float(np.mean([c in generic_codes for c in top1_codes])),
            )

        raw_m, raw_none, raw_gen = _score(agg)
        aligned_valid, _ = saerens_align(agg[valid_idx], target_prior=train_shares, damping=0.5)
        aligned_full = agg.copy()
        aligned_full[valid_idx] = aligned_valid
        cal_m, cal_none, cal_gen = _score(aligned_full)
        summary.update({
            "raw_map3": raw_m,
            "raw_none_share": raw_none,
            "raw_generic_share": raw_gen,
            "saerens_d05_map3": cal_m,
            "saerens_d05_delta": cal_m - raw_m,
            "saerens_d05_none_share": cal_none,
            "saerens_d05_generic_share": cal_gen,
        })

    summary_path = out_dir / f"summary_{model_slug}_{tag}.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[CompatReader] SUMMARY:", json.dumps(summary, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Parallel OpenAI-compatible dual-image VLM reader.")
    parser.add_argument("--provider", choices=list(PROVIDER_DEFAULTS.keys()), default="groq")
    parser.add_argument("--endpoint", default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--split", choices=["train", "test"], default="train")
    parser.add_argument("--n-passes", type=int, default=1)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--max-side", type=int, default=1280)
    parser.add_argument("--output-dir", default=str(DEFAULT_OUT_DIR))
    args = parser.parse_args()
    run_reader(args)


if __name__ == "__main__":
    main()
