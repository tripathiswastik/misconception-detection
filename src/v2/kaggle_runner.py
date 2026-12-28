"""Push, poll, and pull parameterized v2 GPU kernels on Kaggle.

Reuses KaggleClient authentication (KAGGLE_API_TOKEN or ~/.kaggle/bearer_token)
without hardcoding secrets or touching the frozen S550 pipeline.
"""
import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests  # type: ignore[import-untyped]

from src.config import PATHS  # pyrefly: ignore[missing-import]
from src.utils.kaggle_client import DEFAULT_COMPETITION, KaggleClient  # pyrefly: ignore[missing-import]

DEFAULT_KERNEL_USER = "tripathiswastik"
DEFAULT_KERNEL_SLUG = "misconception-v2-reader-pilot"
READER_SCRIPT = PATHS.project_root / "src" / "v2" / "reader_multipass.py"
OUT_DIR = PATHS.project_root / "artifacts" / "v2" / "reads"


def render_kernel_script(
    base_script: str,
    model_id: str,
    backend: str,
    quant: str,
    split: str,
    n_passes: int,
    pilot: bool,
    temperature: float,
    max_pixels: int,
) -> str:
    """Inject runtime CLI defaults into reader_multipass.py for unattended Kaggle runs."""
    argv_list = [
        "reader_multipass.py",
        "--model-id", model_id,
        "--backend", backend,
        "--quant", quant,
        "--split", split,
        "--n-passes", str(n_passes),
        "--temperature", str(temperature),
        "--max-pixels", str(max_pixels),
        "--output-dir", "/kaggle/working/v2_reads",
    ]
    if pilot:
        argv_list.append("--pilot")
    bootstrap = (
        "import sys as _sys\n"
        f"_sys.argv = {argv_list!r}\n"
    )
    return bootstrap + base_script


def push_reader_kernel(
    client: KaggleClient,
    user: str,
    slug: str,
    title: str,
    model_id: str,
    backend: str,
    quant: str,
    split: str,
    n_passes: int,
    pilot: bool,
    temperature: float,
    max_pixels: int,
) -> Dict[str, Any]:
    """Push rendered reader_multipass.py to Kaggle GPU."""
    raw_code = READER_SCRIPT.read_text(encoding="utf-8")
    code_text = render_kernel_script(
        raw_code,
        model_id=model_id,
        backend=backend,
        quant=quant,
        split=split,
        n_passes=n_passes,
        pilot=pilot,
        temperature=temperature,
        max_pixels=max_pixels,
    )
    payload: Dict[str, Any] = {
        "slug": f"{user}/{slug}",
        "newTitle": title,
        "text": code_text,
        "language": "python",
        "kernelType": "script",
        "isPrivate": True,
        "enableGpu": True,
        "enableInternet": True,
        "competitionSources": [DEFAULT_COMPETITION],
        "competition_sources": [DEFAULT_COMPETITION],
        "competitionDataSources": [DEFAULT_COMPETITION],
        "competition_data_sources": [DEFAULT_COMPETITION],
        "datasetSources": [],
        "dataset_sources": [],
    }
    resp = client.session.post(f"{client.base_url}/kernels/push", json=payload, timeout=60)
    resp.raise_for_status()
    return resp.json()


def pull_kernel_outputs(
    client: KaggleClient,
    user: str,
    slug: str,
    dest_dir: Path,
) -> List[Path]:
    """Download JSONL/JSON output files reported by Kaggle kernel output API."""
    data = client.get_kernel_output(user_name=user, kernel_slug=slug)
    dest_dir.mkdir(parents=True, exist_ok=True)
    saved: List[Path] = []
    for entry in data.get("files", []):
        file_url: Optional[str] = entry.get("url")
        file_name: Optional[str] = entry.get("fileName")
        if not file_url or not file_name:
            continue
        if not (file_name.endswith(".jsonl") or file_name.endswith(".json")):
            continue
        target = dest_dir / Path(file_name).name
        resp = requests.get(file_url, timeout=120)
        resp.raise_for_status()
        target.write_bytes(resp.content)
        saved.append(target)
    return saved


def _load_dotenv_token() -> None:
    """Populate KAGGLE_API_TOKEN from workspace or repo .env without printing secret values."""
    if os.environ.get("KAGGLE_API_TOKEN"):
        return
    candidates = [
        PATHS.project_root.parent / ".env",
        PATHS.project_root / ".env",
    ]
    for env_file in candidates:
        if not env_file.exists():
            continue
        for line in env_file.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if s.startswith("KAGGLE_API_TOKEN="):
                val = s.split("=", 1)[1].strip().strip('"').strip("'")
                if val:
                    os.environ["KAGGLE_API_TOKEN"] = val
                    return


def main() -> None:
    parser = argparse.ArgumentParser(description="Push, check status, or pull v2 reader kernels on Kaggle.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_push = sub.add_parser("push", help="Push reader_multipass.py kernel to Kaggle GPU.")
    p_push.add_argument("--user", default=DEFAULT_KERNEL_USER)
    p_push.add_argument("--slug", default=DEFAULT_KERNEL_SLUG)
    p_push.add_argument("--title", default="Misconception v2 Reader Pilot")
    p_push.add_argument("--model-id", default="Qwen/Qwen2.5-VL-7B-Instruct")
    p_push.add_argument("--backend", choices=["transformers", "vllm"], default="transformers")
    p_push.add_argument("--quant", choices=["4bit", "fp8", "fp16"], default="4bit")
    p_push.add_argument("--split", choices=["train", "test", "both"], default="train")
    p_push.add_argument("--n-passes", type=int, default=3)
    p_push.add_argument("--pilot", action="store_true")
    p_push.add_argument("--temperature", type=float, default=0.6)
    p_push.add_argument("--max-pixels", type=int, default=1024 * 28 * 28)

    p_stat = sub.add_parser("status", help="Check Kaggle kernel status.")
    p_stat.add_argument("--user", default=DEFAULT_KERNEL_USER)
    p_stat.add_argument("--slug", default=DEFAULT_KERNEL_SLUG)

    p_pull = sub.add_parser("pull", help="Pull JSON/JSONL outputs into artifacts/v2/reads/.")
    p_pull.add_argument("--user", default=DEFAULT_KERNEL_USER)
    p_pull.add_argument("--slug", default=DEFAULT_KERNEL_SLUG)
    p_pull.add_argument("--dest", default=str(OUT_DIR))

    args = parser.parse_args()
    _load_dotenv_token()
    client = KaggleClient()

    if args.cmd == "push":
        res = push_reader_kernel(
            client=client,
            user=args.user,
            slug=args.slug,
            title=args.title,
            model_id=args.model_id,
            backend=args.backend,
            quant=args.quant,
            split=args.split,
            n_passes=args.n_passes,
            pilot=args.pilot,
            temperature=args.temperature,
            max_pixels=args.max_pixels,
        )
        print(json.dumps(res, indent=2))
    elif args.cmd == "status":
        res = client.get_kernel_status(user_name=args.user, kernel_slug=args.slug)
        print(json.dumps(res, indent=2))
    elif args.cmd == "pull":
        files = pull_kernel_outputs(client, args.user, args.slug, Path(args.dest))
        print(f"Downloaded {len(files)} files:")
        for p in files:
            print(f"  {p}")


if __name__ == "__main__":
    main()
