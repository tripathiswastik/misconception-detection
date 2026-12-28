"""Build offline teacher-usage cards and mechanism guide (2nd-place judge reference).

Strictly uses train.csv + taxonomy_v1.csv (zero test leakage, zero images).
Produces artifacts/v2/taxonomy_cards.json and artifacts/v2/mechanism_guide.md.
"""
import argparse
import json
from pathlib import Path
import time
from typing import Any, Dict, List, cast

import pandas as pd
import requests  # type: ignore[import-untyped]

from src.config import PATHS  # pyrefly: ignore[missing-import]
from src.data.taxonomy import LABEL_NONE, TaxonomyManager  # pyrefly: ignore[missing-import]
from src.v2.openai_compat_reader import _load_api_key  # pyrefly: ignore[missing-import]
from src.v2.taxonomy_prompt import extract_root_teacher_finding  # pyrefly: ignore[missing-import]

OUT_JSON = PATHS.project_root / "artifacts" / "v2" / "taxonomy_cards.json"
OUT_MD = PATHS.project_root / "artifacts" / "v2" / "mechanism_guide.md"


def _call_text(endpoint: str, api_key: str, model_id: str, prompt: str) -> str:
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload: Dict[str, Any] = {
        "model": model_id,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.1,
        "max_tokens": 1200,
    }
    if "gpt-oss" in model_id:
        payload["reasoning_effort"] = "low"
    for attempt in range(4):
        try:
            r = requests.post(endpoint, headers=headers, json=payload, timeout=60)
            if r.status_code == 200:
                msg = r.json()["choices"][0]["message"]
                return str(msg.get("content") or "").strip()
            if r.status_code == 400 and "reasoning_effort" in r.text and payload.pop("reasoning_effort", None) is not None:
                continue
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(min(20.0, 2.0 * (2 ** attempt)))
                continue
            return f"[ERROR HTTP_{r.status_code}]"
        except requests.RequestException:
            time.sleep(min(20.0, 2.0 * (2 ** attempt)))
    return "[ERROR TIMEOUT]"


def main() -> None:
    parser = argparse.ArgumentParser(description="Build offline teacher-usage cards from train.csv.")
    parser.add_argument("--provider", choices=["deepseek", "groq"], default="deepseek")
    parser.add_argument("--model", default="deepseek-flash")
    args = parser.parse_args()

    endpoint = "https://api.deepseek.com/chat/completions" if args.provider == "deepseek" else "https://api.groq.com/openai/v1/chat/completions"
    env_name = "DEEPSEEK_API_KEY" if args.provider == "deepseek" else "GROQ_API_KEY"
    api_key = _load_api_key(env_name)

    tax = TaxonomyManager(PATHS.taxonomy_csv)
    train_df = cast(pd.DataFrame, pd.read_csv(PATHS.train_csv))

    cards: Dict[str, Any] = {}
    if OUT_JSON.exists():
        cards = json.loads(OUT_JSON.read_text(encoding="utf-8"))

    codes = tax.all_codes(include_none=False)
    print(f"[TaxonomyCards] provider={args.provider} | model={args.model} | codes={len(codes)} | cached={len(cards)}")

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    for idx, code in enumerate(codes, start=1):
        prev_txt = str(cards.get(code, {}).get("usage_card", "")).strip()
        if prev_txt and not prev_txt.startswith("[ERROR"):
            continue
        item = tax.get(code)
        if item is None:
            continue
        sub = cast(pd.DataFrame, train_df[train_df["root_code"].astype(str) == code])
        snippets: List[str] = []
        for _, row in sub.head(6).iterrows():
            fnd = extract_root_teacher_finding(row.get("misconceptions", ""), max_words=35)
            q_txt = str(row.get("question_text", ""))[:120].replace("\n", " ")
            snippets.append(f"- Q({row.get('grade', '')}/{row.get('topic_name', '')}): {q_txt} -> {fnd}")
        ex_block = "\n".join(snippets) if snippets else "(No examples in train.csv; rely on official definition.)"
        prompt = (
            f"Write a crisp 2-sentence teacher-usage card AND a 1-sentence 'do NOT confuse with' rule "
            f"for K-12 math misconception code {code} ({item.name}).\n"
            f"Official definition: {item.description}\n"
            f"Nature: {item.nature} | Severity: {item.default_severity} | Grades: {item.typical_grade_band}\n"
            f"Observed teacher annotations in training set (n={len(sub)}):\n{ex_block}\n"
            "Keep total output under 90 words. Plain concise English."
        )
        card_text = _call_text(endpoint, api_key, args.model, prompt)
        cards[code] = {
            "name": item.name,
            "nature": item.nature,
            "severity": item.default_severity,
            "section": item.section,
            "train_count": int(len(sub)),
            "usage_card": card_text,
        }
        OUT_JSON.write_text(json.dumps(cards, indent=2, ensure_ascii=False), encoding="utf-8")
        if idx % 10 == 0 or idx == len(codes):
            print(f"  {idx}/{len(codes)} ({code}, n={len(sub)})")

    md_lines: List[str] = [
        "# Misconception Mechanism Guide & Teacher-Usage Cards",
        "",
        f"Generated offline strictly from `train.csv` + `taxonomy_v1.csv` (`{args.provider}:{args.model}`). Zero test leakage.",
        "",
        f"- **`{LABEL_NONE}`**: Clean or correct working (no root misconception; harmless slips only).",
        "",
    ]
    for code in codes:
        c = cards.get(code)
        if not c:
            continue
        md_lines.append(f"### `{code}` — {c['name']} *(n={c['train_count']}, {c['nature']}/{c['severity']})*")
        md_lines.append(str(c["usage_card"]))
        md_lines.append("")
    OUT_MD.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"[TaxonomyCards] Saved {OUT_JSON} and {OUT_MD}")


if __name__ == "__main__":
    main()
