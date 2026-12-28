# Misconception Detection in K-12 Student Math Workings

[![Python 3.7+](https://img.shields.io/badge/python-3.7+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![Public LB SOTA](https://img.shields.io/badge/Public%20LB-0.55049%20%F0%9F%8F%86-brightgreen.svg)](#-leaderboard-progression--milestones)
[![v2 Canonical CV](https://img.shields.io/badge/v2%20CV-0.79991%20MAP%403-blue.svg)](#-v2-track-0800-canonical-5-fold-cv)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Author](https://img.shields.io/badge/Author-Swastik%20Tripathi-blueviolet.svg)](https://github.com/tripathiswastik)

An automated diagnostic AI system designed to analyze phone photographs of handwritten mathematical workings by K-12 students (grades 4–12, Indonesian language + LaTeX math), identifying the foundational root misconception from a 75-code pedagogical taxonomy or determining that the work is clean/correct (`NONE`).

---

## 🏆 Leaderboard Progression & Milestones

| Rank | Model / Submission | Public LB (MAP@3) | Status | Key Innovations |
| :---: | :--- | :---: | :---: | :--- |
| 🥇 | **`blend_sota550_precision_gated_submission`** | **`0.55049` 🏆** | **All-Time Peak & Active Champion** | Precision Gating (tau=0.78, eps=0.04) + M15/DualHead/Composite + Transductive Boost |
| 🥈 | **`blend_sota549_candidate_submission`** | **`0.54999`** | Milestone | Calibrated Gating Thresholds on Binary Error Detector |
| 🥉 | **`blend_sota549_balanced_fusion_submission`** | **`0.54949`** | Milestone | Balanced Foundation Fusion + Honest Text OOF Integration |
| 4 | `blend_rank1_locked_consensus_peak` | `0.54716` | Previous Peak | Rank-1 Invariant Lock + Consensus Topic Filtering |
| 5 | `blend_rank1_locked_quad_champion` | `0.54716` | Previous Peak | Rank-1 Invariant Lock + 80/15/5 Quad-Blend R2 & R3 |
| 6 | `blend_m15_recalibrated_composite_448` | `0.54616` | Previous Peak | ConvNeXt-448 Aspect Ratio Letterbox + Composite Loss |
| 7 | `blend_smooth_dual_champion_448` | `0.54616` | Previous Peak | Smooth 85/15 Champion Blend |
| 8 | `blend_transductive_champion_448` | `0.54599` | Baseline Peak | Question-Conditioned Transductive Prior (+20% R2/R3) |
| 9 | `blend_m15_recalibrated_pseudo` | `0.54566` | Semi-Supervised | 620-trace Knowledge Injection |
| 10 | `baseline_text_diagnoser` | `0.40949` | Phase 1 Benchmark | Word + Char N-gram TF-IDF with SGD Log Loss |

---

## 🚀 v2 Track (`0.800` Canonical 5-Fold CV)

Built under `src/v2/` to break past the `0.55049` multimodal ceiling toward `MAP@3 >= 0.75` (`test.csv` run queued for the next daily free Kaggle Benchmarks quota refill):

- **Design**: Dual-image (question diagram + student work) **analysis-before-naming** JSON reader (`google/gemini-3.8-flash`, `low` effort, example-free) combined with frozen `S550` via **Product of Experts (PoE)**, clipped **Saerens EM** (`damping=0.5`, `min_cnt=5`), and binary per-question masking (`unseen_penalty=0.90`, `NONE` exempt).
- **Prefix caching**: Static taxonomy block placed before images (`~8×` cheaper input tokens) with `MAX_TOKENS=8192` and `ROW_START`/`ROW_END` multi-day batching in [kaggle_benchmarks_proxy_reader.py](src/v2/kaggle_benchmarks_proxy_reader.py).

| Pipeline (`data/splits.json`, `N=1,500`, 5-fold strict in-fold) | Comp MAP@3 | Seen | Unseen | Hard | R@10 | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `S550` raw (`oof_p_s550.npy`) | `0.53939` | — | — | `0.29095` | `0.8953` | Frozen Public LB champion (`0.55049` LB) |
| `G38` raw (`google/gemini-3.8-flash`, `low`, `ex0`) | `0.78243` | `0.78277` | `0.77475` | `0.71360` | `0.9447` | `1,497/1,500` rows, `96.79%` answer-check acc |
| `POE 0.30 S550 + 0.70 G38` + clipped Saerens (`d=0.5`, `p=0.90`) | **`0.79991`** | `0.80050` | `0.78687` | `0.70881` | **`0.9813`** | Beats linear blend (`0.78284`) by `+0.01707` |
| `POE 0.25 S550 + 0.75 G38^0.7` + clipped Saerens (`d=0.5`, `p=0.90`) | `0.80077` | `0.80112` | `0.79293` | — | — | Best power-scaled CV (`0.80171` full-train cal) |
| `google/gemma-4-31b-it` (rejected pilot, `140` common rows) | `0.77738` | — | — | `0.72917` | `0.8286` | `G38` hit `0.85119` (`rare=0.9167` vs `0.5938`) |

- **Error autopsy**: On `POE 0.30/0.70` (`0.79991`), `NONE` binary accuracy is `94.9%` (`37/506` false non-NONE, `39/994` false NONE), `Recall@10` is `98.13%`, `141/169` complete misses already contain the true code inside Top-10, and **`81.6%` of Rank-1 errors (`336/412`)** are non-NONE naming confusions. Raw `G38` biases driving those confusions: `WOP-01` over-predicted (`115` vs `57`), `FRM-01` under-predicted (`24` vs `57`), `EXP-04 ↔ EXP-07` (`21×`), `NONE → ANS-01` (`14×`).
- **Rejected calibration**: In-fold 76-parameter L2 log-linear bias overfit rare classes (`<= 0.79920`, hurting `hard` and `unseen`).

---

## 🧠 Key Scientific Breakthroughs

### 1. The Rank-1 Integrity Law
- The Rank-1-locked `0.54616`–`0.54799` models predicted **$2,452$ traces ($70.10\%$)** as Rank-1 `NONE` across the public test set ($N=3,498$). The active frozen `S550` submission (`0.55049`) predicts **$2,381$ traces ($68.07\%$)** as Rank-1 `NONE` after precision-gated promotion of 11 borderline rows.
- Because MAP@3 weights Rank 1 at **$1.0$** and Rank 2 at **$0.5$**, flipping a correct Rank-1 prediction costs $-0.5$ net score.
- We proved that unconstrained argmax allowed 6 borderline `NONE` swaps that cost $-0.00050$.
- **Solution**: Strictly locking Rank 1 with 100% fidelity to the proven `0.54616` Champion guarantees zero degradation of 1.0-weight terms while enabling Ranks 2 & 3 to be safely promoted.

### 2. 3,500-Trace ConvNeXt-448 Pseudo-Distillation (5,000 Total Samples)
- Harvested 3,500 balanced student traces across all 282 test questions from the 49,875 real unlabelled pool.
- Decoupled multimodal feature extraction (1,944-d):
  - **ConvNeXt-Tiny @ 448x448 Uniform Letterbox** (768-d): Aspect-ratio preserving padding without distorting handwriting.
  - **Swin-T @ 224x224** (768-d): Hierarchical vision transformer tokens.
  - **MiniLM Multilingual** (384-d): Semantic question context embeddings.
  - **Vectorized Perceptual Strokes** (24-d): Ink density, bounding box coverage, and horizontal/vertical stroke run lengths.
- Mathematical uncorrupted soft distillation on pseudo samples + ArcFace angular margin penalty ($s=30, m=0.20$) on gold samples pushed honest standalone OOF MAP@3 from `0.415` to **`0.46433`** (+0.049 gain).

### 3. Elimination of DeiT Token Distraction Noise
- Discovered that DeiT attention across 576 tokens suffered from quadratic attention degradation when letterboxed, as 35–50% solid white margin tokens distracted self-attention from handwriting strokes.
- Switching to pure convolutional GAP (ConvNeXt-448) eliminated border noise and surged vision accuracy.

---

## 📁 Repository Structure

```
misconception-detection/
├── docs/
│   ├── PRD.md                           # Product Requirements & Evaluation Specs
│   ├── ARCHITECTURE.md                  # Multimodal System Topology & VLM Specs
│   └── TASK_DAG.md                      # A-SDLC Task Graph Decomposition
├── src/
│   ├── data/
│   │   ├── downloader.py                # Dataset ingestion & Kaggle resolver
│   │   ├── taxonomy.py                  # 75-code Taxonomy Manager + 'NONE' class
│   │   └── dataset.py                   # PyTorch dataset & transforms
│   ├── reader/                          # Stage 1: Handwriting OCR & strokes
│   ├── diagnoser/                       # Stage 2: Adaptive Prior & text diagnosers
│   ├── metrics/
│   │   └── map3.py                      # Verified MAP@3 competition metric
│   ├── api/                             # FastAPI diagnostic REST service
│   └── v2/                              # v2 dual-image VLM reader + calibration pipeline
│       ├── eval_harness.py              # Canonical 5-fold CV & cluster bootstrap evaluator
│       ├── calibration.py               # Clipped Saerens EM & binary per-Q mask
│       ├── kaggle_benchmarks_proxy_reader.py # Prefix-cached batched Model Proxy reader
│       ├── build_v2_submission.py       # PoE blender & 5-gate submission validator
│       ├── reader_multipass.py          # GPU multi-pass Qwen2.5-VL reader
│       ├── gemini_reader.py             # Direct Gemini REST reader
│       ├── openai_compat_reader.py      # OpenAI-compatible REST reader
│       ├── shortlist_judge.py           # Top-K disambiguation judge
│       ├── build_taxonomy_cards.py      # Offline teacher-usage card builder
│       ├── taxonomy_prompt.py           # Taxonomy prompt formatter
│       └── kaggle_runner.py             # Kaggle kernel CLI wrapper
├── tests/
│   └── test_v2_phase0.py                # 6 unit tests for v2 calibration, masking & parsing
├── submissions/
│   ├── blend_sota550_precision_gated_submission.csv        # SOTA 0.55049 (All-Time Peak Champion 🏆)
│   ├── blend_rank1_locked_consensus_peak_submission.csv    # 0.54716
│   ├── blend_rank1_locked_quad_champion_submission.csv     # 0.54716
│   └── blend_m15_recalibrated_composite_triblend_448_submission.csv # 0.54616
├── artifacts/
│   └── submission_manifest_s550.json    # Frozen S550 operational manifest
├── scratch/
│   └── validate_frozen_s550_submission.py # 5-gate integrity audit for S550
├── FINAL_SUBMISSION_RECORD.md           # Frozen submission provenance & audit log
├── state.json                           # Workspace A-SDLC state & telemetry
└── pyproject.toml
```

---

## 🚀 Quickstart

### Prerequisites
- Python 3.7+
- NVIDIA GPU with CUDA support (e.g., GTX 1050 4GB+)
- PyTorch 2.0+

### Setup & Verify Frozen Champion
```bash
git clone https://github.com/tripathiswastik/misconception-detection.git
cd misconception-detection
pip install -e .
```

### Run Frozen S550 Integrity Audit
```bash
# Verify hashes, row alignment, syntax, taxonomy codes, and manifest (check-only):
python scratch/validate_frozen_s550_submission.py

# Regenerate artifacts/submission_manifest_s550.json if needed:
python scratch/validate_frozen_s550_submission.py --write-manifest

# Build & 5-gate validate a v2 PoE submission once test probs are downloaded:
python -m src.v2.build_v2_submission \
  --model artifacts/v2/test_p_s550.npy=0.30 \
  --model artifacts/v2/reads/proxy_probs_google_gemini-3.8-flash_low_ex0_test.npy=0.70 \
  --damping 0.5 --min-cnt 5 --unseen-penalty 0.90
```

---

## 🎯 Competition Evaluation Metric: MAP@3

$$\text{MAP@3} = \frac{1}{N} \sum_{i=1}^N \sum_{k=1}^{\min(3, P)} P(k) \cdot \text{rel}(k)$$

- **Rank 1**: Score = **1.0**
- **Rank 2**: Score = **0.5**
- **Rank 3**: Score = **0.3333**
- Unmatched or Rank > 3: Score = **0.0**

---

## 👤 Author

- **Swastik Tripathi** — [GitHub (@tripathiswastik)](https://github.com/tripathiswastik) • [LinkedIn](https://www.linkedin.com/in/swastik-tripathi-52333511a/)

---

## 📜 License

This project is licensed under the [MIT License](LICENSE).

---

## 🏷️ Repository Metadata & Topic Tags
- **About Description**: Automated multimodal diagnostic system detecting root misconceptions in K-12 math workings (Public LB `0.55049` frozen S550; v2 canonical CV `0.79991`–`0.80077` MAP@3).
- **Core Topics**: `deep-learning` `pytorch` `computer-vision` `multimodal` `arcface` `convnext` `swin-transformer` `ocr` `kaggle-competition` `pedagogical-ai`
