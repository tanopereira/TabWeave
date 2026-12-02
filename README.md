# TabWeave

**TabWeave** is a standalone C++20 machine learning library for tabular data (regression, binary classification, and multiclass classification). It weaves together three complementary model families—smooth regularized curves, slope-aware decision trees, and a residual neural network—using strictly out-of-fold cross-fitting and automatic temperature-scaled probability calibration. It builds with zero external Python/deep-learning frameworks and includes native bindings for R (`evoFE` included), Python, and C/C++.

## How It Works

Each stage trains strictly on out-of-fold predictions from earlier steps over a shared **RLE mode-isolating quantized grid** (`<= 254` bins + missingness bucket, skew-aware `z_soft`, log-odds target encoding, and `nb <= 64` discrete support) so later components fix genuine generalization errors instead of overfitting:

1. **Smooth Baseline (`SmoothBase`)**: Leakage-safe ARD relevance screening (`eb_gate` damped toward `1.0` when $N / D$ is small), Hermite polynomials, hinges, 2D feature pairs, and an OOF-gated **Multi-Scale Nyström Kernel** (`Matérn-3/2`, coarse `RBF`, top-6 continuous subspace), solved with cross-validated Ridge, converged Binary IRLS, or safeguarded Nesterov Böhning MM.
2. **Slope-Aware Decision Trees (`SlopeTrees`)**: Grows histogram-boosted trees with **DOF-gated joint 4×4 tilted leaves** ($\Delta b, \Delta u \in \mathbb{R}^4$), Fisher exact-categorical subset splits (`nb <= 64`), per-node `colsample_bynode` feature subsampling, classification geometric curvature `h_ref`, plateau-triggered **0.35× LR cooldown**, parallel minority-drop bitset subsampling, row-tiled SIMD histograms, and residual vs. direct tree blending.
3. **Dual-Stream True TabM-mini Neural Trunks (`ResidualMLP` + `DirectTabM`)**: Trains cross-fitted per-fold `SiLU` residual MLPs using Rademacher `R_in` / `R2` pathway adapters (`K = 8` for $N \le 30\text{k}$, `K = 4` above), per-feature `PLE-LR` linear bottlenecks, multi-scale `[sin, cos]` periodic embeddings, trainable categorical embeddings (`cat_E`), retained tree knots, FiLM tree context (`ResidualMLP`), and a FiLM-free `DirectTabM` stream—CV-blended with unified paired-$t$ OOF gating and producing all-class regularized PLS latent coordinates ($\psi_{\text{nn}}$) plus pathway epistemic disagreement ($\sigma_{\text{nn}}$).
4. **Final Refinement & Calibration (`FinalBlend` + `TempScale`)**: Runs a parallel **CatBoost-style `ObliviousTable`** stream on `SmoothBase` OOB logits alongside latent **`RefineTrees`**, combines all pillars (`Base`, `SlopeTrees`, `ResidualMLP`, `DirectTabM`, `ObliviousTable`, `RefineTrees`, uncertainty gate, bias) via an 8-parameter 5-fold **Box-QP** solver, and applies **TS-Refinement** temperature calibration with chunked (`< 80 MB`) inference.

See [ARCHITECTURE.md](ARCHITECTURE.md) and [HOW_IT_WORKS.md](HOW_IT_WORKS.md) for a walkthrough of the full pipeline.

---

## Installation & Building the C++ Core

### Prerequisites

- **C++20 compiler** (`clang++`, `g++`, or MSVC)
- **CMake** (`>= 3.16`)
- **Eigen3** (`>= 3.3`, **required** — header-only linear algebra library)
- **OpenMP** (`libomp` on macOS; built into GCC on Linux)

Install prerequisites:

```bash
# macOS (Homebrew)
brew install cmake eigen libomp

# Ubuntu / Debian
sudo apt-get update && sudo apt-get install -y build-essential cmake libeigen3-dev

# Fedora / RHEL
sudo dnf install -y gcc-c++ cmake eigen3-devel

# Conda (any platform)
conda install -c conda-forge cmake eigen compilers
```

### Build

```bash
git clone https://github.com/tanopereira/TabWeave.git
cd TabWeave
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

- If Eigen3 is installed in a custom location, pass `-DEIGEN3_INCLUDE_DIR=/path/to/eigen3` (or set `EIGEN3_INCLUDE_DIR` in your environment).
- Pass `-DTABWEAVE_NATIVE_ARCH=OFF` when building portable binaries across different CPUs.

This produces:
- Shared C ABI library: `build/libtabweave.dylib` (macOS), `build/libtabweave.so` (Linux), or `build/tabweave.dll` (Windows)
- Unit, TS-Refinement, and thread-determinism tests: `build/test_tabweave`
- CSV benchmark runner: `build/bench_runner`

Run the C++ diagnostic suite via CTest:

```bash
ctest --test-dir build --output-on-failure
```

---

## Quick Start

### R (Standalone & `evoFE`)

Source `bindings/r/tabweave.R` from your clone of TabWeave. `tabweave.R` automatically detects the TabWeave repository root from the path of the sourced file (regardless of your current working directory) and compiles `bindings/r/tabweave_r.so` on first load.

```r
source("path/to/TabWeave/bindings/r/tabweave.R")

# Optional: if your workflow loads functions via sys.source()/custom wrappers from another directory,
# set the repository path explicitly via any of:
#   tabweave_set_root("path/to/TabWeave")
#   options(tabweave.root = "path/to/TabWeave")
#   Sys.setenv(TABWEAVE_ROOT = "path/to/TabWeave")

# Standalone training & prediction (with optional sample weights and explicit/auto-detected categoricals)
# R factor / character columns are automatically detected as nominal categoricals, or pass `cat_cols`
fit <- tabweave_train(train_df, y_train, X_val = test_df, weights = w_train,
                      cat_cols = c("region", "category"), task = "classification", verbose = 1L)
preds <- predict(fit$model, test_df)

# Out-of-fold predictions, 8-component blend weights & predictive uncertainty
oof <- fit$oof_predictions
bw <- fit$blend_weights
unc <- tabweave_predict_uncertainty(fit$model, test_df) # $predictions, $tree_std, $nn_std

# Transparent cross-process serialization via RDS or tabweave_save / tabweave_load
saveRDS(fit, "tabweave_fit.rds")
fit2 <- readRDS("tabweave_fit.rds")
preds2 <- tabweave_predict(fit2$model, test_df)

# Register inside evoFE (registers tabweave, tabweave_v0.1..v0.5, tabweave_mbo [10D], tabweave_tabarena [17D])
library(evoFE)
register_tabweave_evaluator()

res <- evolve_features(
  data = train_df,
  target_col = "target",
  task = "classification",
  evaluator = "tabweave",
  metric = "ts_refinement",
  threads = 12L,
  verbose = TRUE
)
```

Use `"tabweave_mbo"` (compact 10D continuous/log multi-pillar space) or `"tabweave_tabarena"` (17D structural-diversity portfolio space) as `evaluator` (or `tune_final`) for Bayesian / TabArena-style hyperparameter tuning.

### R (`mlr3` & `mlr3mbo`)

Source `bindings/r/tabweave_mlr3.R` to register `lrn("regr.tabweave")` (supporting `predict_type = "response"` and `"se"`) and `lrn("classif.tabweave")` (`"response"` and `"prob"`):

```r
library(mlr3); library(mlr3tuning); library(mlr3mbo)
source("path/to/TabWeave/bindings/r/tabweave_mlr3.R")
register_tabweave_mlr3()

# 1. Tune TabWeave with mlr3mbo
inst <- ti(
  task = tsk("mtcars"),
  learner = lrn("regr.tabweave", preset = "fast", n_threads = 4L),
  resampling = rsmp("cv", folds = 5L),
  measure = msr("regr.rmse"),
  search_space = tabweave_mlr3_search_space("mbo"), # or "tabarena"
  terminator = trm("evals", n_evals = 50L)
)
tnr("mbo")$optimize(inst)

# 2. Use TabWeave itself as the mlr3mbo surrogate on mixed continuous + categorical domains
surrogate <- tabweave_mlr3mbo_surrogate(stage = 3L, preset = "fast", n_threads = 2L)
```

### Python (Standalone, `sklearn`, & TabArena)

Install via [pyproject.toml](pyproject.toml) (`pip install .`) or use [bindings/python/tabweave.py](bindings/python/tabweave.py) and [bindings/python/tabweave_tabarena.py](bindings/python/tabweave_tabarena.py) directly. Works with NumPy arrays, Pandas `DataFrame`s (auto-handling `category`/`object`/`string` columns), or Python nested lists:

```python
import pickle
from bindings.python.tabweave import (
    TabWeaveRegressor,
    TabWeaveClassifier,
    tabweave_mbo_search_space,
    tabweave_tabarena_search_space,
)
from bindings.python.tabweave_tabarena import TabWeaveTabArenaModel, get_tabarena_portfolio_configs

reg = TabWeaveRegressor(
    n_threads=4, seed=42, preset="fast", time_limit_sec=30.0,
    categorical_features=["region"], colsample_bynode=0.8, direct_hidden_dim=96,
).fit(X_train, y_train, sample_weight=w_train)
y_hat, se = reg.predict_with_se(X_test)                  # calibrated GP + ensemble SE
y_hat, tree_std, nn_std = reg.predict_with_uncertainty(X_test)
oof_reg = reg.oof_predictions_
weights = reg.blend_weights_

clf = TabWeaveClassifier(n_threads=4, seed=42, use_ts_refinement=True).fit(X_train, y_cls)
probs = clf.predict_proba(X_test)
clf_restored = pickle.loads(pickle.dumps(clf))

# TabArena portfolio + AutoGluon AbstractModel adapter
portfolio = get_tabarena_portfolio_configs(n_configs=25, seed=42)
mbo_space = tabweave_mbo_search_space()          # 10D continuous/log space
tabarena_space = tabweave_tabarena_search_space() # 17D structural-diversity space
```

### C / C++

Include [include/tabweave/c_api.h](include/tabweave/c_api.h) and link against `libtabweave` (`tabweave_create`, `tabweave_set_params`, `tabweave_set_tree_options`, `tabweave_set_hpo_options`, `tabweave_set_categorical_cols`, `tabweave_set_runtime_options`, `tabweave_fit`, `tabweave_fit_weighted`, `tabweave_predict`, `tabweave_predict_uncertainty`, `tabweave_predict_se`, `tabweave_get_oof`, `tabweave_blend_weights`, `tabweave_serialize`, `tabweave_deserialize`, `tabweave_destroy`), or include [include/tabweave/tabweave_model.hpp](include/tabweave/tabweave_model.hpp) (Eigen3 header paths required) directly for header-only C++20 usage.

## Production Capabilities

- **Versioned Binary Serialization (`"TWV1"` v3, backward-compatible with v1/v2)**: Compact little-endian snapshot of fitted inference weights, categorical schemas, embeddings, and calibrated GP uncertainty heads across all stages with 64-bit FNV-1a integrity verification (`serialize()` / `deserialize()`, C ABI `tabweave_serialize`, transparent R `saveRDS`/`readRDS`, and Python `pickle`/`copy`).
- **Runtime Presets, `k_folds`, & `time_limit_sec`**: Speed/accuracy tradeoffs (`"fast"`, `"balanced"`, `"best"`), tunable internal CV folds (`2..10`), and deadline-aware graceful early stopping across boosting rounds, MLP epochs, and pipeline stages.
- **Distance-Aware Calibrated Uncertainty (`predict_with_se`) & MBO Surrogate Mode**: Mixed Matérn-3/2 continuous + categorical Hamming GP LOO variance fused with ensemble spread via OOF Gaussian NLL simplex calibration, plus tiny-$N$ (`N >= 8`) MBO surrogate support.
- **Explicit & Auto-Detected Nominal Categoricals**: Native categorical handling (`cat_cols` / `categorical_features`, R `factor`/`character`, Pandas `category`/`object`/`string`) routing nominal columns into OOF target encoding, Fisher subset splits, and trainable neural embeddings (`cat_E`).
- **Decoupled Multi-Pillar HPO**: Expose regularization, node subsampling (`colsample_bynode`), Nyström bandwidth (`nystrom_bw_mult`), decoupled `ResidualMLP`/`DirectTabM` width/pathways/dropout/weight-decay, and `ObliviousTable` depth/rounds (`obv_depth`/`obv_rounds`) across C ABI, R (`mlr3` / `evoFE`), and Python (`TabArena`).
- **Per-Row Sample Weights & OOF Export**: Weighted empirical risk minimization across all pillars (with an exact unweighted/uniform fast-path), `oof_predictions` / `oof_predictions_` export, and 8-entry `blend_weights`.

---

## Headline Benchmarks (16 Datasets, Identical 5-Fold CV)

Evaluated against `XGBoost`, `LightGBM`, `Ranger`, `RealMLP`, and `TabM` across 16 regression, binary, and multiclass datasets (`N` from `208` to `58,000`):

| Model | Avg Rank (All 16, Lower = Better) | Secondary Rank (R² / AUC / Acc) | First-Place Wins | Large-Tier Rank (`N >= 4,500`) |
|---|---:|---:|---:|---:|
| **TabWeave (`v0.5`)** | **1.25** | **1.44** | **12** | **1.38** |
| XGBoost | 3.31 | 3.81 | 1 | 2.88 |
| LightGBM | 3.31 | 3.25 | 1 | 2.62 |
| TabM | 3.50 | 3.81 | 2 | 3.62 |
| RealMLP | 4.69 | 4.50 | 0 | 5.00 |
| Ranger | 4.94 | 4.19 | 0 | 5.50 |

Full per-dataset scores, ablation progression (`v0.1`–`v0.5`), and wall-clock timings are in [BENCHMARKS.md](BENCHMARKS.md).
