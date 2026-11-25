# TabWeave

**TabWeave** is a standalone C++20 machine learning library for tabular data (regression, binary classification, and multiclass classification). It weaves together three complementary model families—smooth regularized curves, slope-aware decision trees, and a residual neural network—using strictly out-of-fold cross-fitting and automatic temperature-scaled probability calibration. It builds with zero external Python/deep-learning frameworks and includes native bindings for R (`evoFE` included), Python, and C/C++.

## How It Works

Each stage trains strictly on out-of-fold predictions from earlier steps so later components fix genuine generalization errors instead of overfitting:

1. **Smooth Baseline (`SmoothBase`)**: Screens linear terms, 1D curves, discrete bins, and 2D feature pairs, then fits a cross-validated Ridge or logistic model.
2. **Slope-Aware Decision Trees (`SlopeTrees`)**: Grows histogram-boosted trees whose leaves can tilt linearly along key directions, and automatically blends "residual" trees with "direct" trees so noisy baselines are safely down-weighted.
3. **Residual Neural Network (`ResidualMLP`)**: Trains cross-fitted 2-layer `SiLU` neural ensembles using quantile piecewise-linear bin encodings (`Q-PLE`), periodic embeddings, tree split cut points, and tree context modulation—automatically damping to `0` if trees already captured the signal.
4. **Final Refinement & Calibration (`FinalBlend` + `TempScale`)**: Finishes with shallow cleanup trees, blends all five components via 5-fold cross-validation, and applies **TS-Refinement** temperature calibration for sharp classification probabilities.

See [ARCHITECTURE.md](file:///Users/tano/git/XGMLP/ARCHITECTURE.md) for a plain-English walkthrough of the full pipeline.

---

## Building the C++ Core

Requirements: a C++20 compiler, CMake (`>= 3.16`), Eigen3, and OpenMP (`libomp` on macOS).

```bash
cmake -S /Users/tano/git/XGMLP -B /Users/tano/git/XGMLP/build -DCMAKE_BUILD_TYPE=Release
cmake --build /Users/tano/git/XGMLP/build -j
```

Pass `-DTABWEAVE_NATIVE_ARCH=OFF` when building portable binaries across different CPUs.

This produces:
- Shared C ABI library: `build/libtabweave.dylib` (or `.so` on Linux)
- Unit, TS-Refinement, and thread-determinism tests: `build/test_tabweave`
- CSV benchmark runner: `build/bench_runner`

Run the C++ diagnostic suite via CTest or directly:

```bash
ctest --test-dir /Users/tano/git/XGMLP/build --output-on-failure
```

---

## Quick Start

### R (Standalone & `evoFE`)

```r
source("/Users/tano/git/XGMLP/bindings/r/tabweave.R")

# Standalone training & prediction
fit <- tabweave_train(X_train, y_train, X_val = X_test, task = "classification", verbose = 1L)
preds <- tabweave_predict(fit$model, X_test)

# Register inside evoFE (registers tabweave, tabweave_v0.1..v0.5, tabweave_mbo, tabweave_tabarena)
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

Use `"tabweave_mbo"` or `"tabweave_tabarena"` as `evaluator` (or `tune_final`) for Bayesian / TabArena-style hyperparameter tuning.

### Python

Works with NumPy arrays or plain Python nested lists (`bindings/python/tabweave.py`):

```python
from bindings.python.tabweave import TabWeaveRegressor, TabWeaveClassifier

reg = TabWeaveRegressor(n_threads=4, seed=42).fit(X_train, y_train)
y_hat = reg.predict(X_test)

clf = TabWeaveClassifier(n_threads=4, seed=42, use_ts_refinement=True).fit(X_train, y_cls)
probs = clf.predict_proba(X_test)
```

### C / C++

Include [c_api.h](file:///Users/tano/git/XGMLP/include/tabweave/c_api.h) and link against `libtabweave` (`tabweave_create`, `tabweave_set_metric`, `tabweave_set_params`, `tabweave_fit`, `tabweave_predict`, `tabweave_temp_scale`, `tabweave_destroy`), or include [tabweave_model.hpp](file:///Users/tano/git/XGMLP/include/tabweave/tabweave_model.hpp) directly for header-only C++20 usage.

---

## Headline Benchmarks (16 Datasets, Identical 5-Fold CV)

Evaluated against `XGBoost`, `LightGBM`, `Ranger`, `RealMLP`, and `TabM` across 16 regression, binary, and multiclass datasets (`N` from `208` to `58,000`):

| Model | Avg Rank (All 16, Lower = Better) | Secondary Rank (R² / AUC / Acc) | First-Place Wins | Large-Tier Rank (`N >= 4,500`) |
|---|---:|---:|---:|---:|
| **TabWeave (`v0.5`)** | **1.44** | **1.62** | **11** | **1.62** |
| LightGBM | 3.19 | 3.19 | 2 | 2.38 |
| XGBoost | 3.31 | 3.81 | 1 | 2.88 |
| TabM | 3.50 | 3.69 | 2 | 3.75 |
| RealMLP | 4.69 | 4.50 | 0 | 5.00 |
| Ranger | 4.88 | 4.19 | 0 | 5.38 |

Full per-dataset scores, ablation progression (`v0.1`–`v0.5`), and wall-clock timings are in [BENCHMARKS.md](file:///Users/tano/git/XGMLP/BENCHMARKS.md).
