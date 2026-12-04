# WiMANS — Wi-Fi CSI Sensing & LLM Activity Recognition

A self-contained research repository for **Wi-Fi Channel State Information (CSI)** sensing on the **WiMANS** dataset (`3000 × 3 × 3 × 30` complex MIMO CSI at 1 kHz across 2.4 GHz and 5 GHz bands), combining physics-based RF signal processing (Widar2.0 / Widar3.0 / SAGE / Kalman smoothing) with structured LLM inference.

> **Standalone Root:** This folder is completely self-contained. All commands below assume your working directory is this folder (`cd wimans`).

---

## Key Results Summary (Group-Disjoint Unseen Splits)

| Task | Version / Method | Unseen Split | Accuracy | F1 |
|---|---|---|---|---|
| **Binary Presence** (`present` vs `absent`) | **V0** (`wimans_presence_binary_v0_clean`) | 60 samples (30/30, 2.4 GHz) | **98.33%** (59/60) | **0.9831** |
| **Binary Presence** (`present` vs `absent`) | **V0** (`wimans_presence_binary_v0_clean`) | 198 samples (99/99, 1–5 users) | **96.97%** (192/198) | **0.9694** |
| **9-Class Activity** (single-person) | **V9 Unbiased** (complex phase + Doppler) | 45 samples (Groups 77 & 92) | 15.56% (7/45) | 0.1392 |
| **9-Class Activity** (single-person) | **V10** (train-quartile symbolic) | 45 samples (Groups 77 & 92) | 13.33% (6/45) | 0.1225 |
| **9-Class Activity** (single-person) | **V11** (Widar3.0 PCA-DFS + Kalman + SAGE) | 45 samples (Groups 77 & 92) | 17.78% (8/45) | 0.1598 |
| **9-Class Activity** (single-person) | **V12** (Widar2.0 single-link Eq. 12 + segmented SAGE + DP path matching + Kalman) | 45 samples (Groups 77 & 92) | 15.56% (7/45) | 0.1242 |

> **Scientific Note:** All evaluations above use **group-disjoint** train/test splits (`data/processed/splits/group_disjoint_80_20.json`) with zero test leakage. All pre-extracted `.jsonl` feature files and saved evaluation outputs are included in `data/processed/` and `results/`.

---

## Repository Structure

```text
.
├── README.md
├── requirements.txt
├── metadata/                       # WiMANS annotations & dataset audit
│   ├── annotation.csv
│   ├── annotation_single_person.csv
│   └── manifest_report.json
├── data/
│   └── processed/                  # Pre-extracted CSI features, manifest & splits
│       ├── manifest.jsonl          # 11,286 indexed samples (10,692 present / 594 absent)
│       ├── splits/                 # group_disjoint_80_20.json & paper_random_80_20.json
│       ├── features_v0_*.jsonl     # Binary presence features (train_60, unseen_60, unseen_198)
│       ├── features_v11_*.jsonl    # Widar3.0 / SAGE / Kalman features
│       ├── features_v12_*.jsonl    # Widar2.0 single-link trajectory features
│       └── features_v1..v9*.jsonl  # Earlier feature iterations & user-count splits
├── src/
│   ├── common/llm/                 # OpenAI-compatible LLM client & response parser
│   ├── datasets/                   # Manifest & split builders
│   ├── preprocessing/              # Physics & feature extractors
│   │   ├── csi_physics.py          # Widar2.0/3.0: Conj. Mult. (Eq. 12), SAGE, Kalman, BVP, KNN outlier
│   │   ├── extract_features_v0_presence.py
│   │   ├── extract_features_v11_widar.py
│   │   └── extract_features_v12_widar2.py
│   ├── llm/                        # Prompt builders, classifiers & parsers (V0–V12, user_count, coarse)
│   ├── evaluation/                 # Multi-label & paired statistical evaluation metrics
│   └── visualization/              # CSI & activity plotting utilities
├── experiments/
│   ├── presence/                   # V0 binary presence runner (run_presence_v0.py)
│   ├── activity/                   # V1–V12 single-person activity runners
│   ├── user_count/                 # User-count runner (run_user_count_v1.py)
│   ├── coarse_activity/            # Coarse activity runner (run_coarse_activity_v1.py)
│   └── pilots/                     # Pilot selection, dry-run & smoke-test scripts
├── results/                        # Saved JSONL predictions, evaluation JSONs & plots
└── tests/                          # Unit tests (preprocessing, llm, evaluation)
```

---

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

For live LLM inference, set your OpenAI-compatible endpoint credentials:

```bash
export LLM_API_KEY="your-api-key"
export LLM_BASE_URL="https://generativelanguage.googleapis.com/v1beta/openai/"  # optional override
export LLM_MODEL="gemini-3.5-flash-lite"                                       # optional override
```

---

## Running Experiments

All commands run directly from this folder root without requiring `PYTHONPATH` overrides:

### 1. V0 — Binary Person Presence (`present` vs `absent`)
```bash
# Dry-run (no API calls)
python experiments/presence/run_presence_v0.py --dry-run
python experiments/presence/run_presence_v0.py --full-unseen --dry-run

# Live evaluation (outputs to results/presence_v0/ and results/presence_v0_198/)
python experiments/presence/run_presence_v0.py
python experiments/presence/run_presence_v0.py --full-unseen
```

### 2. V11 / V12 — Widar3.0 & Widar2.0 Activity Recognition
```bash
# Dry-run
python experiments/activity/run_activity_only_v11.py --dry-run
python experiments/activity/run_activity_only_v12.py --dry-run

# Live evaluation
python experiments/activity/run_activity_only_v11.py
python experiments/activity/run_activity_only_v12.py
```

### 3. User-Count & Coarse Activity
```bash
python experiments/user_count/run_user_count_v1.py --dry-run
python experiments/coarse_activity/run_coarse_activity_v1.py --dry-run
```

### 4. Re-Extracting Features from Raw `.mat` Files (Optional)
Pre-extracted `.jsonl` files are already included in `data/processed/`. To re-extract from raw WiMANS `.mat` files, pass `--mat-dir`:
```bash
python src/preprocessing/extract_features_v0_presence.py --full-unseen --mat-dir /path/to/wifi_csi/mat
python src/preprocessing/extract_features_v11_widar.py --train-unseen --mat-dir /path/to/wifi_csi/mat
python src/preprocessing/extract_features_v12_widar2.py --train-unseen --mat-dir /path/to/wifi_csi/mat
```

---

## Running Unit Tests

```bash
pytest tests/ -v
```
