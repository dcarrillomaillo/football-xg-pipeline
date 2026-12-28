# Football Expected Goals (xG) ML Pipeline

End-to-end tabular ML pipeline predicting shot goal probability (**xG**) from StatsBomb Open Data, combining geometric and freeze-frame feature engineering, leakage-free match-grouped validation, probability calibration, latency benchmarking, and out-of-domain generalization across La Liga and the FIFA World Cup.

## 1. Problem Statement & Leakage Prevention

Estimating calibrated event probabilities under severe class imbalance (**11.78%** goal rate across clean open-play shots) is structurally identical to risk modeling problems such as credit scoring, fraud detection, and insurance pricing: accuracy is misleading (a constant "no-goal" classifier scores **88.45%**), and poorly calibrated probabilities degrade downstream decisions.

Key engineering safeguards enforced in `src/load_data.py`:

- **No target or external benchmark leakage:** `load_clean_shots()` raises a `ValueError` at runtime if any input column contains `statsbomb` or `xg`. Official `statsbomb_xg` values are stored separately strictly as an evaluation benchmark on held-out test sets.
- **Strict match-grouped splitting:** Train/test splits use `GroupShuffleSplit(test_size=0.20, random_state=42)` grouped by `match_id` (**693 train matches / 16,700 shots** vs **174 test matches / 4,208 shots**, verified **0 shared matches**). Hyperparameter tuning uses `GroupKFold(5)` inside the training split.
- **Pipeline-scoped preprocessing:** `SimpleImputer(strategy="median")`, `StandardScaler`, `OneHotEncoder`, and optional `PCA` are fit exclusively inside each cross-validation fold.
- **Deterministic shot filtering:** Removes structurally incompatible events before modeling (`21,181` raw shots → `20,908` clean shots after excluding `245` penalties, `26` shots from own half `x < 60`, and `2` direct corner attempts).

## 2. Pipeline & Architecture

```mermaid
flowchart LR
    A[StatsBomb Open Data] --> B[Deterministic Filtering<br/>21,181 → 20,908 shots]
    B --> C[Geometric & Triangle<br/>Features]
    C --> D[Freeze-Frame Geometry<br/>Goalkeeper + Nearest Defender]
    D --> E[GroupShuffleSplit & GroupKFold<br/>by match_id]
    E --> F[LogReg · HGB · RF · KNN<br/>+ Calibration]
    F --> G[La Liga Test · World Cup OOD<br/>Latency Benchmark · Archetypes]
```

- **Geometric & shot-triangle features (`src/prepare_laliga_shots.py`):** Distance to goal center `(120, 40)`, visible goal angle between posts `(120, 36)-(120, 44)`, and counts of outfield defenders, teammates, and goalkeeper inside the shot triangle.
- **Freeze-frame 360 features (`src/preper360.py`):** 5 goalkeeper features (`gk_dist`, `gk_depth`, `gk_lateral`, `gk_off_line`, `free_angle_gk`) and 5 nearest-opponent features (`nearest_opp_dist`, `nr_dx`, `nr_off_line`, `nr_angle`, `nr_in_tri`), bringing the full feature set to **19 features** (**32 encoded columns** after one-hot encoding).
- **Entity bias control:** Excludes `player_id` and `team_id` so models learn spatial shot quality rather than memorizing FC Barcelona / Messi shot share.
- **Secondary module (`src/run_player_similarity_w2.py`):** K-Means (`K = 4`, Silhouette `0.3137`) player archetype clustering using 8 volume-independent style ratios across 155 players (`>= 30` shots).

![Shot geometry and shot-triangle goal rates](outputs/figures/w1_geometry_and_triangle.png)

## 3. Results

### La Liga Held-Out Test Set (`4,208` shots, `174` unseen matches)

Metrics from `outputs/w3_model_comparison.csv`:

| Model | Features | ROC-AUC | PR-AUC | Log-Loss | Brier | ECE (10 bins) |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| Baseline (`dist_goal + angle_deg`) | 2 | 0.7225 | 0.2956 | 0.3223 | 0.0937 | 0.0144 |
| LogReg L2 (no freeze-frame) | 9 | 0.7902 | 0.4008 | 0.2946 | 0.0856 | 0.0124 |
| HistGradientBoosting (no freeze-frame) | 9 | 0.7955 | 0.4180 | 0.2903 | 0.0839 | 0.0127 |
| HistGradientBoosting (no nearest defender) | 14 | 0.8040 | 0.4334 | 0.2857 | 0.0827 | 0.0089 |
| LogReg L2 (no nearest defender) | 14 | 0.8082 | 0.4377 | 0.2844 | 0.0825 | 0.0116 |
| **LogReg L2 (Full)** | **19** | **0.8113** | 0.4415 | **0.2830** | 0.0823 | **0.0084** |
| **LogReg L1 (Full)** | **19** | **0.8113** | 0.4418 | **0.2830** | **0.0822** | **0.0083** |
| **HistGradientBoosting + Isotonic** | **19** | **0.8075** | **0.4494** | **0.2835** | **0.0820** | 0.0124 |
| HistGradientBoosting (uncalibrated) | 19 | 0.8071 | 0.4427 | 0.2842 | 0.0823 | 0.0109 |
| Random Forest (uncalibrated) | 19 | 0.7993 | 0.4319 | 0.2879 | 0.0833 | 0.0117 |
| KNN scaled (`k=151`) + Isotonic | 19 | 0.7968 | 0.4209 | 0.2900 | 0.0839 | 0.0081 |
| KNN (unscaled pitfall) | 19 | 0.7736 | 0.3541 | 0.3110 | 0.0888 | 0.0104 |
| **External Benchmark: `statsbomb_xg`** | — | **0.8071** | **0.4485** | **0.2840** | **0.0820** | **0.0139** |

![Calibration curves on La Liga test set](outputs/figures/w3_calibration_curves.png)

### Out-of-Domain Generalization: World Cup 2018 & 2022 (`3,063` clean shots, `128` matches)

Models trained **exclusively on La Liga** (`16,700` shots) generalize out-of-domain and outperform `statsbomb_xg` on international tournament data (`outputs/w3_laliga_vs_worldcup.csv`):

| Training Regime | Evaluation Set | Model | ROC-AUC | Log-Loss | Brier |
| :--- | :--- | :--- | ---: | ---: | ---: |
| La Liga Train only | World Cup Test (`579` shots) | **HistGradientBoosting** | **0.8136** | **0.2611** | **0.0746** |
| La Liga Train only | World Cup Test (`579` shots) | LogReg L2 | 0.7987 | 0.2636 | **0.0741** |
| External Benchmark | World Cup Test (`579` shots) | `statsbomb_xg` | 0.7926 | 0.2673 | 0.0747 |
| La Liga Train only | Full World Cup (`3,063` shots) | **LogReg L2** | **0.8038** | **0.2510** | 0.0701 |
| External Benchmark | Full World Cup (`3,063` shots) | `statsbomb_xg` | 0.7972 | 0.2513 | 0.0698 |

![La Liga vs World Cup generalization log-loss](outputs/figures/w3_laliga_vs_worldcup_logloss.png)

### Latency Benchmark (`n_jobs=1`, `outputs/w3_model_timing.csv`)

| Model | Features | Fit (ms) | Predict Test (ms) | Predict / 1k shots | 5-Fold CV (s) | Log-Loss |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| Baseline (`dist + angle`) | 2 | 12.8 | 2.2 | 0.52 ms | 0.06 | 0.3223 |
| **LogReg L2 (`C=1.0`)** | **19** | **98.4** | **7.2** | **1.71 ms** | **0.42** | **0.2830** |
| **HistGradientBoosting (300 iter)** | **19** | **278.4** | **12.0** | **2.86 ms** | **1.32** | **0.2843** |
| KNN scaled (`k=151`) | 19 | 35.8 | 269.8 | 64.11 ms | 1.08 | 0.2900 |
| Random Forest (250 trees) | 19 | 4,242.0 | 80.2 | 19.05 ms | 16.93 | 0.2879 |

### Key Ablations

- **PCA vs. raw features:** Unsupervised PCA degraded Log-Loss across all 5 model families (`HistGradientBoosting`: `0.2843` raw vs `0.2853` at 100% variance; `LogReg L2`: `0.2830` raw vs `0.2875` at 95% variance). Rotating axes breaks axis-aligned splits on interpretable geometric signals (`gk_dist`, `free_angle_gk`, `angle_deg`).
- **Top permutation-importance drivers:** `gk_dist` (`+0.0243`), `free_angle_gk` (`+0.0107`), `angle_deg` (`+0.0092`), `body_part` (`+0.0080`), `nr_off_line` (`+0.0056`), and `gk_depth` (`+0.0049`).

## 4. Repository Structure

```text
football-xg-pipeline/
├── data/
│   ├── raw_data/.gitkeep          # Raw StatsBomb JSONs excluded from Git
│   └── processed/                 # Clean engineered feature tables & external benchmark
├── outputs/
│   ├── figures/                   # Evaluation, calibration, and generalization plots
│   └── *.csv / *.json             # Reproducible benchmark and CV result tables
├── src/
│   ├── load_data.py               # Shared loader, leakage checks, match-grouped splits, metrics
│   ├── prepare_laliga_shots.py    # La Liga extraction & shot-triangle geometry
│   ├── preper360.py               # Goalkeeper & nearest-defender freeze-frame features
│   ├── prepare_worldcup_shots.py  # World Cup 2018 & 2022 extraction
│   ├── eda_w1.py                  # Exploratory analysis & cleaning funnel
│   ├── base_line.py               # Geometric baseline vs. DummyClassifier
│   ├── train_evaluate_w2.py       # Pre-freeze-frame models, ablations & calibration
│   ├── train_w3.py                # Full 19-feature models, tuning & permutation importance
│   ├── benchmark_timing_w3.py     # Fit/predict/CV latency benchmark
│   ├── compare_laliga_worldcup.py # Cross-tournament generalization & calibration check
│   ├── compare_pca_w2.py          # Raw vs. PCA ablation (9 features)
│   ├── compare_pca_w3.py          # Raw vs. PCA ablation (19 features)
│   ├── w2_weight_scenarios.py     # Manual feature weighting vs. L2 regularization
│   ├── run_player_similarity_w2.py# K=4 player archetype clustering & similarity lookup
│   └── predictor_gol.py           # Interactive CLI prediction & World Cup evaluation
├── tests/
│   └── test_xg_pipeline.py        # Unit tests for leakage guards, splits & metrics
├── requirements.txt
├── LICENSE
└── README.md
```

## 5. Quickstart

Pre-processed feature CSVs are included in `data/processed/` so the full modeling, benchmarking, and test suite run immediately without downloading raw StatsBomb JSON archives.

```bash
git clone https://github.com/dcarrillomaillo/football-xg-pipeline.git
cd football-xg-pipeline
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Validate data loading, leakage guards, and unit tests
python -m unittest discover -s tests -v
python src/load_data.py

# Train & evaluate full 19-feature models + out-of-domain World Cup validation
python src/train_w3.py
python src/compare_laliga_worldcup.py
python src/benchmark_timing_w3.py
```

## 6. Limitations & Trade-Offs

- **Static data snapshot:** Ingestion operates on local StatsBomb Open Data CSV/JSON exports rather than an incremental scheduled ETL pipeline.
- **Freeze-frame coverage:** Older La Liga seasons lack complete `shot.freeze_frame` snapshots; missing values are handled via median imputation inside the scikit-learn `Pipeline`.
- **Cross-tournament calibration drift:** Mean predicted xG is slightly above the World Cup actual goal rate (`10.6%` vs `9.4%` across 128 matches); a lightweight post-hoc prior adjustment or temperature scaling would further tighten tournament-level ECE.

## Acknowledgments

Built on [StatsBomb Open Data](https://github.com/statsbomb/open-data). Refactored and documented from an earlier university collaborative machine learning project.
