"""Self-contained dual-image multi-pass VLM reader ("Read Many Times").

Runs on Kaggle GPU (T4x2/P100 via --backend transformers) or rented A100/H100
(--backend vllm --quant fp8). Pure-Python parsing helpers can be imported and
unit-tested locally without GPU dependencies.

Design principles from 1st & 2nd place (0.84414 Private LB):
1. Separate READING from NAMING: emit orientation, line-by-line transcription,
   independent worked solution, answer check, and step findings BEFORE ranking codes.
2. Dual-image input: pass question_image_file whenever present (273 tr / 606 te rows).
3. Example-free default: zero-shot full-taxonomy reading avoids the hard-row shortcut.
4. Ignore placeholder data/transcriptions_cache.json completely.
5. Resumable JSONL cache keyed by SHA-256 of (trace_id, model_id, pass_id, prompt_hash).
"""
import argparse
import glob
import hashlib
import json
import os
from pathlib import Path
import re
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, cast


def _find_data_file(filename: str, fallback_dir: Optional[Path] = None) -> Path:
    """Locate competition CSV inside /kaggle or local project data/ (notebook-safe)."""
    if fallback_dir is not None and (fallback_dir / filename).exists():
        return fallback_dir / filename
    if "__file__" in globals():
        local = Path(__file__).resolve().parent.parent.parent / "data" / filename
        if local.exists():
            return local
    matches = glob.glob(f"/kaggle/input/**/{filename}", recursive=True)
    if not matches:
        matches = glob.glob(f"/kaggle/**/{filename}", recursive=True)
    if matches:
        return Path(matches[0])
    raise FileNotFoundError(f"Could not locate {filename} (attach competition dataset if running on Kaggle)")


def build_taxonomy_block(taxonomy_csv: Path) -> Tuple[str, List[str]]:
    """Return compact taxonomy prompt block and sorted valid class list (NONE first)."""
    import csv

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
            if len(desc) > 200:
                desc = desc[:197].rstrip() + "..."
            lines.append(f"{cid} | {name}: {desc}")
    classes = ["NONE"] + sorted(set(codes))
    return "\n".join(lines), classes


def build_reader_prompt(
    question_text: str,
    grade: Any,
    topic_name: str,
    correct_answer: str,
    taxonomy_block: str,
    has_question_image: bool,
    pass_idx: int = 0,
) -> str:
    """Construct analysis-before-naming prompt with mild prompt diversity across passes."""
    focus_hints = [
        "Trace every handwritten line carefully from top to bottom before choosing codes.",
        "Solve the question independently first, then compare line-by-line to find the FIRST root error.",
        "Check signs, fractions, units, and whether the student answered the exact quantity asked.",
    ]
    hint = focus_hints[pass_idx % len(focus_hints)]
    img_note = (
        "Two images are attached: (1) the Question Diagram, (2) the Student Handwritten Work.\n"
        if has_question_image
        else "One image is attached: the Student Handwritten Work.\n"
    )
    return (
        "You are an expert K-12 mathematics teacher analyzing Indonesian student handwritten work.\n"
        f"{img_note}"
        f"Grade: {grade} | Topic: {topic_name}\n"
        f"Question: {question_text}\n"
        f"Official Correct Answer: {correct_answer}\n\n"
        f"Instructions: {hint}\n"
        "Respond ONLY with a single valid JSON object with these exact keys:\n"
        "{\n"
        '  "orientation_deg": 0,\n'
        '  "transcription": "L1 | ...\\nL2 | ...",\n'
        '  "model_worked_solution": "concise correct solution",\n'
        '  "student_final_answer": "exact final answer written by student or UNREADABLE",\n'
        '  "final_answer_correct": true,\n'
        '  "first_wrong_step": "L? | brief explanation or NONE",\n'
        '  "findings": "concise root-cause diagnosis",\n'
        '  "top3_codes": ["CODE1", "CODE2", "CODE3"],\n'
        '  "code_probs": {"CODE1": 0.60, "CODE2": 0.25, "CODE3": 0.15}\n'
        "}\n\n"
        "Valid root codes (choose ONLY from this exact list; probabilities must sum to 1.0):\n"
        f"{taxonomy_block}"
    )


def make_cache_key(trace_id: str, model_id: str, pass_id: int, prompt_hash: str) -> str:
    """Deterministic SHA-256 cache key for resumable JSONL reading."""
    raw = f"{trace_id}|{model_id}|{pass_id}|{prompt_hash}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def extract_json_object(raw_text: str) -> Optional[Dict[str, Any]]:
    """Extract the first valid JSON object from raw model output (handles code fences)."""
    if not raw_text:
        return None
    text = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, flags=re.DOTALL)
    if fence_match:
        try:
            obj = json.loads(fence_match.group(1))
            return obj if isinstance(obj, dict) else None
        except json.JSONDecodeError:
            pass

    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        candidate = text[start:end + 1]
        try:
            obj = json.loads(candidate)
            return obj if isinstance(obj, dict) else None
        except json.JSONDecodeError:
            return None
    return None


def scores_to_prob_vector(
    parsed: Optional[Dict[str, Any]],
    classes: Sequence[str],
    eps_floor: float = 1e-4,
) -> List[float]:
    """Convert parsed reader JSON (code_probs / top3_codes) into a normalized 76-way vector."""
    n_classes = len(classes)
    class_to_idx = {c: i for i, c in enumerate(classes)}
    lower_to_code = {c.lower(): c for c in classes}
    vec = [eps_floor] * n_classes

    if parsed is None:
        total = sum(vec)
        return [v / total for v in vec]

    assigned = False
    code_probs = parsed.get("code_probs")
    if isinstance(code_probs, dict):
        for raw_code, raw_val in code_probs.items():
            code = lower_to_code.get(str(raw_code).strip().lower())
            if code is None:
                continue
            try:
                val = float(raw_val)
            except (TypeError, ValueError):
                continue
            if val > 0.0:
                vec[class_to_idx[code]] = max(vec[class_to_idx[code]], val)
                assigned = True

    if not assigned:
        top3 = parsed.get("top3_codes")
        if isinstance(top3, list):
            weights = [0.60, 0.25, 0.15]
            for rank, raw_code in enumerate(top3[:3]):
                code = lower_to_code.get(str(raw_code).strip().lower())
                if code is not None:
                    vec[class_to_idx[code]] = max(vec[class_to_idx[code]], weights[rank])
                    assigned = True

    total = sum(vec)
    return [v / total for v in vec] if total > 0.0 else [1.0 / n_classes] * n_classes


def _load_existing_keys(jsonl_path: Path) -> Set[str]:
    keys: Set[str] = set()
    if not jsonl_path.exists():
        return keys
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
                if "cache_key" in row:
                    keys.add(str(row["cache_key"]))
            except json.JSONDecodeError:
                continue
    return keys


def _resolve_image_map(data_root: Path, sample_filename: str) -> Optional[Path]:
    hits = glob.glob(str(data_root / "**" / sample_filename), recursive=True)
    if hits:
        return Path(hits[0]).parent
    hits = glob.glob(f"/kaggle/**/{sample_filename}", recursive=True)
    return Path(hits[0]).parent if hits else None


def _select_pilot_indices(df: Any, n_total: int = 150, seed: int = 42) -> List[int]:
    """Stratified balanced subset (half correct, half incorrect) when final_answer_correct exists."""
    import pandas as pd

    if "final_answer_correct" not in df.columns:
        return df.sample(n=min(n_total, len(df)), random_state=seed).index.tolist()
    pos = df[df["final_answer_correct"].astype(bool)]
    neg = df[~df["final_answer_correct"].astype(bool)]
    half = n_total // 2
    s_pos = pos.sample(n=min(half, len(pos)), random_state=seed)
    s_neg = neg.sample(n=min(n_total - len(s_pos), len(neg)), random_state=seed)
    merged = pd.concat([s_pos, s_neg]).sample(frac=1.0, random_state=seed)
    return merged.index.tolist()


def run_reader(args: argparse.Namespace) -> None:
    """Execute multi-pass dual-image VLM reading with resumable JSONL output."""
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import numpy as np
    import pandas as pd
    from PIL import Image

    data_dir = Path(args.data_dir) if args.data_dir else None
    tax_path = _find_data_file("taxonomy_v1.csv", data_dir)
    taxonomy_block, classes = build_taxonomy_block(tax_path)
    prompt_hash = hashlib.sha256(taxonomy_block.encode("utf-8")).hexdigest()[:12]

    splits_to_run = ["train", "test"] if args.split == "both" else [args.split]
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", args.model_id)

    # Load VLM backend lazily so unit tests run locally without torch/vllm
    processor: Any = None
    model: Any = None
    vllm_engine: Any = None
    if args.backend == "transformers":
        import subprocess
        import sys

        if Path("/kaggle").exists():
            subprocess.run(
                [
                    sys.executable, "-m", "pip", "install", "-q",
                    "transformers>=4.49.0", "accelerate", "bitsandbytes", "torchvision", "qwen-vl-utils",
                ],
                check=False,
            )

        import torch
        import transformers
        from transformers import AutoProcessor, BitsAndBytesConfig

        vlm_cls: Any = getattr(transformers, "Qwen2_5_VLForConditionalGeneration", None)
        if vlm_cls is None:
            vlm_cls = getattr(transformers, "Qwen2VLForConditionalGeneration", None)
        if vlm_cls is None:
            raise ImportError(
                "Installed transformers lacks Qwen2_5_VLForConditionalGeneration / Qwen2VLForConditionalGeneration; "
                "upgrade transformers>=4.49.0 on GPU."
            )

        bnb = None
        load_kwargs: Dict[str, Any] = {"device_map": "auto"}
        if args.quant == "4bit":
            bnb = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_quant_type="nf4",
            )
            load_kwargs["quantization_config"] = bnb
        else:
            load_kwargs["torch_dtype"] = torch.float16

        processor = AutoProcessor.from_pretrained(
            args.model_id,
            min_pixels=256 * 28 * 28,
            max_pixels=args.max_pixels,
        )
        model = vlm_cls.from_pretrained(args.model_id, **load_kwargs)
    else:
        from vllm import LLM, SamplingParams  # type: ignore[import-not-found]

        vllm_kwargs: Dict[str, Any] = {
            "model": args.model_id,
            "limit_mm_per_prompt": {"image": 2},
            "gpu_memory_utilization": 0.92,
        }
        if args.quant == "fp8":
            vllm_kwargs["quantization"] = "fp8"
        vllm_engine = LLM(**vllm_kwargs)
        _ = SamplingParams

    for split_name in splits_to_run:
        csv_path = _find_data_file(f"{split_name}.csv", data_dir)
        df = cast(pd.DataFrame, pd.read_csv(csv_path))
        if args.pilot:
            idxs = _select_pilot_indices(df, n_total=150, seed=42)
            df = cast(pd.DataFrame, df.loc[idxs].reset_index(drop=True))

        img_dir = _resolve_image_map(csv_path.parent, str(df.iloc[0]["image_file"]))
        if img_dir is None:
            raise FileNotFoundError(f"Could not locate {split_name} image directory")

        q_img_dir: Optional[Path] = None
        q_nonnull = df["question_image_file"].dropna()
        if len(q_nonnull) > 0:
            q_img_dir = _resolve_image_map(csv_path.parent, str(q_nonnull.iloc[0]))

        jsonl_path = out_dir / f"reads_{model_slug}_{split_name}.jsonl"
        done_keys = _load_existing_keys(jsonl_path)
        print(f"[Reader] {split_name}: {len(df)} rows x {args.n_passes} passes | resumed={len(done_keys)} | out={jsonl_path}")

        prob_accum = np.zeros((len(df), len(classes)), dtype=np.float64)
        prob_counts = np.zeros(len(df), dtype=np.int64)

        with open(jsonl_path, "a", encoding="utf-8") as fout:
            for pass_id in range(args.n_passes):
                temp = 0.0 if pass_id == 0 else float(args.temperature)
                for row_i, (_, row) in enumerate(df.iterrows()):
                    trace_id = str(row["trace_id"])
                    cache_key = make_cache_key(trace_id, args.model_id, pass_id, prompt_hash)
                    if cache_key in done_keys:
                        continue

                    student_path = img_dir / str(row["image_file"])
                    images = []
                    has_q_img = False
                    if q_img_dir is not None and pd.notna(row.get("question_image_file")):
                        qp = q_img_dir / str(row["question_image_file"])
                        if qp.exists():
                            qi = Image.open(qp).convert("RGB")
                            qi.thumbnail((1024, 1024))
                            images.append(qi)
                            has_q_img = True
                    si = Image.open(student_path).convert("RGB")
                    si.thumbnail((1280, 1280))
                    images.append(si)

                    prompt = build_reader_prompt(
                        question_text=str(row.get("question_text", "")),
                        grade=row.get("grade", ""),
                        topic_name=str(row.get("topic_name", "")),
                        correct_answer=str(row.get("correct_answer", "")),
                        taxonomy_block=taxonomy_block,
                        has_question_image=has_q_img,
                        pass_idx=pass_id,
                    )

                    t0 = time.time()
                    if args.backend == "transformers":
                        import torch

                        content = [{"type": "image", "image": im} for im in images]
                        content.append({"type": "text", "text": prompt})
                        messages = [{"role": "user", "content": content}]
                        text_prompt = processor.apply_chat_template(
                            messages, tokenize=False, add_generation_prompt=True
                        )
                        inputs = processor(
                            text=[text_prompt], images=images, return_tensors="pt"
                        ).to("cuda")
                        gen_kwargs: Dict[str, Any] = {"max_new_tokens": 512}
                        if temp > 0.0:
                            gen_kwargs["do_sample"] = True
                            gen_kwargs["temperature"] = temp
                        else:
                            gen_kwargs["do_sample"] = False
                        with torch.no_grad():
                            out_ids = model.generate(**inputs, **gen_kwargs)
                        gen_ids = out_ids[:, inputs.input_ids.shape[1]:]
                        raw_text = processor.batch_decode(gen_ids, skip_special_tokens=True)[0].strip()
                        del inputs, out_ids
                        if (row_i + 1) % 10 == 0:
                            torch.cuda.empty_cache()
                    else:
                        from vllm import SamplingParams  # type: ignore[import-not-found]

                        sp = SamplingParams(temperature=temp, max_tokens=512)
                        placeholders = "\n".join(["<|vision_start|><|image_pad|><|vision_end|>"] * len(images))
                        vllm_prompt = f"<|im_start|>user\n{placeholders}\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
                        outputs = vllm_engine.generate(
                            {"prompt": vllm_prompt, "multi_modal_data": {"image": images}},
                            sampling_params=sp,
                        )
                        raw_text = outputs[0].outputs[0].text.strip()

                    lat = round(time.time() - t0, 3)
                    parsed = extract_json_object(raw_text)
                    probs = scores_to_prob_vector(parsed, classes)
                    prob_accum[row_i] += np.array(probs, dtype=np.float64)
                    prob_counts[row_i] += 1

                    record = {
                        "cache_key": cache_key,
                        "trace_id": trace_id,
                        "model_id": args.model_id,
                        "pass_id": pass_id,
                        "temperature": temp,
                        "has_question_image": has_q_img,
                        "latency_s": lat,
                        "parsed": parsed,
                        "raw_text": raw_text if parsed is None else None,
                    }
                    fout.write(json.dumps(record, ensure_ascii=False) + "\n")
                    fout.flush()
                    done_keys.add(cache_key)
                    if (row_i + 1) % 25 == 0:
                        print(f"  [pass {pass_id}] {row_i + 1}/{len(df)} ({lat:.2f}s)")

        # Re-aggregate full JSONL into averaged probability matrix
        agg = np.zeros((len(df), len(classes)), dtype=np.float64)
        cnt = np.zeros(len(df), dtype=np.int64)
        id_to_row = {str(tid): i for i, tid in enumerate(df["trace_id"].astype(str).tolist())}
        with open(jsonl_path, "r", encoding="utf-8") as fin:
            for line in fin:
                row_j = json.loads(line)
                ri = id_to_row.get(str(row_j.get("trace_id", "")))
                if ri is None:
                    continue
                agg[ri] += np.array(scores_to_prob_vector(row_j.get("parsed"), classes), dtype=np.float64)
                cnt[ri] += 1
        valid = cnt > 0
        agg[valid] /= cnt[valid, None]
        npy_path = out_dir / f"probs_{model_slug}_{split_name}.npy"
        np.save(npy_path, agg)
        print(f"[Reader] Saved averaged probabilities {agg.shape} to {npy_path}")

        # Emit Gate 1 summary JSON when ground truth exists
        n_records = 0
        n_parsed = 0
        n_ans_ok = 0
        n_ans_eval = 0
        latencies: List[float] = []
        with open(jsonl_path, "r", encoding="utf-8") as fin:
            for line in fin:
                row_j = json.loads(line)
                n_records += 1
                if row_j.get("latency_s") is not None:
                    latencies.append(float(row_j["latency_s"]))
                p_obj = row_j.get("parsed")
                if isinstance(p_obj, dict):
                    n_parsed += 1
                    ri = id_to_row.get(str(row_j.get("trace_id", "")))
                    if ri is not None and "final_answer_correct" in df.columns:
                        pred_fc = p_obj.get("final_answer_correct")
                        if isinstance(pred_fc, bool):
                            gold_fc = bool(df.iloc[ri]["final_answer_correct"])
                            n_ans_eval += 1
                            if pred_fc == gold_fc:
                                n_ans_ok += 1

        summary: Dict[str, Any] = {
            "model_id": args.model_id,
            "split": split_name,
            "pilot": bool(args.pilot),
            "n_rows": int(len(df)),
            "n_passes": int(args.n_passes),
            "total_records": n_records,
            "json_parse_rate": (n_parsed / n_records) if n_records else 0.0,
            "answer_check_acc": (n_ans_ok / n_ans_eval) if n_ans_eval else None,
            "answer_check_eval_n": n_ans_eval,
            "avg_latency_s": float(np.mean(latencies)) if latencies else None,
        }
        if "root_code" in df.columns:
            y_true = df["root_code"].fillna("NONE").astype(str).tolist()
            map3_scores: List[float] = []
            for ri, yt in enumerate(y_true):
                if cnt[ri] <= 0:
                    continue
                top3 = [classes[int(i)] for i in np.argsort(-agg[ri], kind="mergesort")[:3]]
                sc = 0.0
                for rk, cand in enumerate(top3, start=1):
                    if cand == yt:
                        sc = 1.0 / rk
                        break
                map3_scores.append(sc)
            summary["raw_map3"] = float(np.mean(map3_scores)) if map3_scores else 0.0
            summary["eval_rows"] = len(map3_scores)
        summary_path = out_dir / f"summary_{model_slug}_{split_name}.json"
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"[Reader] Summary: {json.dumps(summary)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-pass dual-image VLM reader.")
    parser.add_argument("--model-id", default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--backend", choices=["transformers", "vllm"], default="transformers")
    parser.add_argument("--quant", choices=["4bit", "fp8", "fp16"], default="4bit")
    parser.add_argument("--split", choices=["train", "test", "both"], default="train")
    parser.add_argument("--n-passes", type=int, default=3)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--max-pixels", type=int, default=1024 * 28 * 28)
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--output-dir", default="artifacts/v2/reads")
    args = parser.parse_args()
    run_reader(args)


if __name__ == "__main__":
    main()
