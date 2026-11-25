# TabWeave Architecture Guide

**TabWeave** is a standalone C++20 tabular learning library designed for regression, binary classification, and multiclass classification. It combines the complementary strengths of **smooth regularized curve fitting**, **slope-aware decision trees**, and a **residual neural network** on a single shared feature representation, with zero external runtime dependencies beyond C++20, Eigen3, OpenMP, and Apple Accelerate (on macOS; Eigen fallback on Linux).

## Why Combine Three Model Families?

Different tabular problems favor different inductive biases:
- Smooth linear/spline models excel on additive trends, smooth curves, and global pairwise interactions, where trees waste splits building staircases.
- Decision trees excel on sharp step thresholds, missing-value routing, high-order rules, and noisy columns.
- Neural networks with continuous bin encodings excel on smooth multi-feature surfaces that neither pure splines nor axis-aligned splits capture compactly.

Instead of blindly averaging independent models after training, TabWeave weaves them together sequentially using **strictly out-of-fold (OOF) cross-fitting** — each step only sees the true out-of-fold residuals left behind by earlier steps, and later steps can safely shrink or zero-out earlier components that didn't help.

```mermaid
flowchart LR
    X["Raw Features X, Target y"] --> Grid["Shared Quantized Grid\n(<= 254 quantile bins + NaN bucket + soft z)"]
    Grid --> S1["Step 1/4: SmoothBase\n(Curves, Hinges, Waves & Pairs)"]
    S1 -->|"OOB residuals + 4D summary psi"| S2["Step 2/4: SlopeTrees\n(Tilted Leaves + Residual/Direct Blend)"]
    S2 -->|"OOB residuals + tree context + split knots"| S3["Step 3/4: ResidualMLP\n(Cross-Fitted K=4 MLP with Q-PLE + Periodic)"]
    S3 -->|"OOB residuals + 4D neural coords"| S4["Step 4/4: FinalBlend\n(RefineTable + RefineTrees + 5-Fold Weight Blend)"]
    S4 -->|"Classification only (when TS-Refinement active)"| Cal["TempScale Calibration\n(1D OOB inverse temperature T = 1/scale)"]
    S4 -->|"Regression"| Out["Predictions"]
    Cal --> Out
```

---

## Component Walkthrough

### 0. Shared Quantized Feature Grid ([quantized_grid.hpp](file:///Users/tano/git/XGMLP/include/tabweave/quantized_grid.hpp))
Every feature column is encoded once into a compact dual representation (`DualFeatureGrid`):
- **Discrete bins (`uint8_t`)**: up to `254` adaptive quantile bins (or exact value midpoints for discrete/low-cardinality columns), with bin `255` (`kMissingBin`) reserved for `NaN`/`Inf`.
- **Intra-bin fraction (`float`)**: exact position `[0, 1]` inside the assigned quantile bin, enabling continuous piecewise-linear embeddings in Step 3 without recomputing quantiles.
- **Outlier-safe continuous scaling (`z_soft`)**: standardized values compressed smoothly via $\tilde{z} = \frac{z}{\sqrt{1 + (z / 8)^2}}$ (using median/IQR blending on heavy-tailed columns), plus explicit binary missingness indicator columns (`miss_ind`).
- **Out-of-fold discrete target statistics (`DiscreteTargetEncoder`)**: automatically detects multi-level discrete columns across low (`3..32`), medium (`33..254`), and high-cardinality (`255..2048`) exact integer categories using adaptive Empirical-Bayes smoothing priors, positive-covariance + OOF $R^2$ screening, a single bounded top-`12` candidate selector, unseen finite high-cardinality test sentinel isolation (`-2 -> 0.0`, distinct from missingness `-1`), and the shared CV fold assignment aligned with Step 1 `SmoothBase` (feeding top passing encodings into both `SmoothBase` and `ResidualMLP`, with full-sample Empirical-Bayes lookup at test time).
- **Tree-to-neural feedback (`mark_split_knot` & `feat_gain_totals`)**: high-gain numeric split thresholds and categorical split gains discovered by retained (`0 .. best_round - 1`) and blend-weighted trees in Step 2 are committed post-gating so Step 3's neural network receives clean hinge basis features around surviving cut points without discarded/rejected-round pollution.

### 1. Step 1/4 — Smooth Baseline (`SmoothBase`, [spectral_anchor.hpp](file:///Users/tano/git/XGMLP/include/tabweave/spectral_anchor.hpp))
Fast screening and regularized linear/logistic baseline:
- **Subsample screening ($O(N D)$, up to `32,768` rows)**: standardizes `X_s` columns to unit scale on non-constant features and scores marginal linear correlation, 1D curve fit (polynomials + cosines/sines), 1D bin gain, and **pairwise 2D products** normalized by $\mathbb{E}[(X_u X_v)^2]$ across top candidates (up to 24 pairs). This catches pure XOR-like interactions without letting heavy-tailed noise flood the pairwise budget, while shrinking feature volume weights (`eb_gate`) toward `1.0` near the random-noise floor.
- **Adaptive basis ($\Phi$)**: combines gated continuous features, missingness flags, out-of-fold discrete target encodings, quadratic/cubic polynomials on top columns, multi-scale Orthogonal Random Fourier wave pairs, quantile hinges, and screened 2D pairs.
- **Fold-block cross-validation & redundancy-free slanted coordinates**: uses 5-fold CV for $N < 100{,}000$ and 3-fold CV for $N \ge 100{,}000$ (shared with `DiscreteTargetEncoder`) to select regularization $\lambda$ and shrinkage $\alpha$ strictly on out-of-fold error via backtracked Binary IRLS or upper-bounded Multiclass MM. Fold design matrices (`Phi_f` / `Phi_f32` for classification $N \ge 50{,}000$) are stored once per fold and processed blockwise without duplicating `Phi_tr` matrices, while `predict_eta` dispatches via BLAS `gemm_f64_raw`. Step 1 then constructs 4 orthogonal summary coordinates $\psi^{(0)}$ from strictly out-of-fold `train_loo_eta`, deflating `eta_anchor` and each residual projection against prior axes with a `1e-4` post-Gram-Schmidt energy guard.

### 2. Step 2/4 — Slope-Aware Decision Trees (`SlopeTrees`, [regime_trees.hpp](file:///Users/tano/git/XGMLP/include/tabweave/regime_trees.hpp))
Cross-fitted histogram gradient boosting with scale-adaptive capacity and **uncapped `0.80` subsampling** (`3` folds / `64` leaves / `450` rounds / `lr = 0.07` / `min_child_cnt = 20` for $N \ge 100{,}000$; `3` folds / `52` leaves / `240` rounds for $N \in [30{,}000, 100{,}000)$; `4` folds / `52` leaves / `220` rounds for $N \in [12{,}000, 30{,}000)$; `5` folds with smaller depth/leaves and `min_child_cnt = 4..6` for smaller tables), using compact 64-byte `TreeRowData`, packed variable-width column histograms (`ColHistLayout`, including `{const, NaN}` missingness-only columns and empty-bin zeroing/clamping in `BinAcc::sub_from`), sorted partial Fisher-Yates subsample indices, single-pass `node_stats_from_hist` child statistics, adaptive cross-tree vs. deterministic block-parallel OpenMP histogram construction (`blk_sz = max(8192, ceil(n_r / 32))`), and chunk-parallel row scoring:
- **Fisher target-ordered categorical subset splits**: on discrete columns with `3..20` categories (and sufficient node samples `count >= max(8 * min_cnt, 16 * k_act)`), evaluates exact 1D Fisher target-ordered subset bitmask splits sorted by regularized bin gradient ratio `G / (H + eff_lam_l + 15 * h_bar)` alongside numeric thresholds, guarded by a linear degrees-of-freedom complexity penalty `(k_act - 2 + 0.5 * log2(k_act)) * sigma^2`.
- **Why tilted leaves**: ordinary trees put one constant per leaf, needing many splits to approximate smooth slopes. When `enable_regime_gain` is enabled (`v0.3+`), split scoring uses the exact **Schur-complement** residual slope variance `Q_schur = max(0, Q_tilde - W_tilde^2 / (H + lam_l))` so each node jointly estimates constant offset $\Delta b$ and linear slopes $\Delta u \in \mathbb{R}^4$ over $\psi^{(0)}$, orthogonalized against the parent node, with weak slopes shrunk toward `0.5 * parent_prior` and active slopes ($t^2 > 2.0$) using smooth positive-part James-Stein shrinkage.
- **Residual vs. Direct blend (`allow_dual_stream`)**: Step 2 grows two forests in parallel — **Residual** trees correcting `SmoothBase`'s OOB errors, and **Direct** trees grown from the target prior alone. A 5-fold OOB projected Gauss-Seidel box-QP Newton solver (using exact softmax covariance Hessians for multiclass) chooses bounded non-negative blend weights `[base, Residual, Direct]` and outputs strict CV OOB logits, committing split knots only from retained weighted rounds.

### 3. Step 3/4 — Residual Neural Network (`ResidualMLP`, [modulated_trunk.hpp](file:///Users/tano/git/XGMLP/include/tabweave/modulated_trunk.hpp))
Trains an isolated neural sub-network (`SubTrunk`) per fold so every training prediction remains strictly out-of-fold:
- **Architecture, Variance-Preserving Kernels & Tree-Query Attention**: `K = 4` parameter-efficient ensemble pathways sharing weights through two `SiLU` residual blocks (hidden width `H` scaling `32`–`96`) without a redundant linear shortcut. Matrix scales use `SiLU` variance-preserving gains (`1.55 / sqrt(d_in)` on `W1`, `1.60 / sqrt(H)` on `W2`), and output heads (`W_out`) initialize with small zero-sum pathway-diverse weights (`std = 0.02`) so initial output starts near `0` while providing clean pathway gradients from Epoch 1. Inputs are transposed row-major with L1-tiled gather, layers execute stacked `(K*B)` FP32 BLAS GEMMs with vectorized `vexp_f32`/`vtanh_f32` activations, and large tables ($N \ge 40{,}000$) run fixed `kTrainSlice = 64` dynamic slices. A **Tree-Query Pathway Attention** head (`W_attn_ctx`, `W_attn_h`, `b_attn`) routes weights across pathways (`softmax`, trained with a `0.75` attended + `0.25` uniform objective).
- **Inputs, Context & Fold-Aligned Active Latent (`psi_nn`)**: scaled continuous features, missingness flags, discrete target encodings, retained tree split hinge knots, **Quantile Piecewise-Linear Encodings (Q-PLE)**, and learnable periodic cosine encodings, modulated by normalized tree context via `FiLM` (`Gamma_film`, `Beta_film`). Hidden penultimate representations from **active folds only** are Ridge-aligned (`fold_P_nn[f]`, `fold_h_mean[f]`) onto the first active fold's PCA + residual subspace on a deterministic strided subsample and standardized across active OOB rows, skipping inactive folds (`1 / n_active` test averaging).
- **2-Cycle Cosine Cooldown, Damped Checkpointing & Two-Half Gating**: CV fold splits are deterministically permuted (`seed + 503`). Cycle 1 (warmup `0.20x -> 1.0x`, decay to `0.03x`) resets first-moment velocity `m` and `m_step` at checkpoint restore while preserving accumulated second moments `v` for Cycle 2 (brief half-epoch warmup `0.15x -> 0.60x`, cosine decay to `0.03x`, saddle-escape tolerance when Cycle 1 ended near zero change) plus Cycle 1 + Cycle 2 **SWA-2** blending. Epoch and SWA checkpoints evaluate a damped 5-point sweep `{0.05, 0.15, 0.35, 0.65, 1.00}` jointly on raw loss and `TS-Refinement`; final fold gating searches an 11-point `alpha` grid requiring DOF-scaled margins on full validation plus both validation halves, and global activation requires majority active folds plus global split-half OOB improvement.

### 4. Step 4/4 — Final Refinement & Blend (`FinalBlend`, [tabweave_model.hpp](file:///Users/tano/git/XGMLP/include/tabweave/tabweave_model.hpp))
- **Gated residual clean-up trees**: fits shallow symmetric decision tables (`RefineTable`, depth 3–5) and shallow residual trees (`RefineTrees`, depth 3–4) on a hybrid grid combining top raw features, $\psi^{(0)}$, fold-aligned neural coordinates $\psi_{\text{nn}}$ (only computed when `wave2_rounds > 0 && refine_uses_psi_nn`), local tree slopes $u_{\text{oob}}$, and tree spread $\sigma_{\text{tree}}$, gated by $1/\sqrt{N}$-scaled raw-loss + two-half agreement checks.
- **Monotonic prefix prior & Box-QP OOB Blending**: evaluates stage prefixes out-of-fold before running a 5-fold cross-validated $7 \times 7$ **projected Gauss-Seidel box-QP** solver (`solve_box_qp`, using exact multiclass softmax covariance Hessians and dynamic class buffers for arbitrary `num_classes`) over component weights plus uncertainty gate `cons_w_gate`. Strictly CV OOB logits (`cons_oob_eta`) feed final OOB metrics and `TempScale` calibration (requiring `N >= 40` and a DOF-scaled LogLoss margin).

### 5. Classification Calibration & TS-Refinement ([math_primitives.hpp](file:///Users/tano/git/XGMLP/include/tabweave/math_primitives.hpp))
Raw cross-entropy (LogLoss) mixes **ranking accuracy** (how well logits separate classes) with **temperature calibration** (whether logits are slightly overconfident or underconfident). During boosting or neural training, slight logit overconfidence can cause raw LogLoss to trigger premature early stopping even when class separation is still improving.

When **TS-Refinement** is enabled (default for Binary and Multiclass classification, or explicitly via `metric = "ts_refinement"`):
1. **Temperature-invariant model selection**: every early-stopping check, fold damping decision, and blend weight search optimizes a 1D inverse temperature $\beta = 1/T \in [0.1, 100.0]$ using Laplace-smoothed class counts ($\alpha = 1.0$) via safeguarded Newton-bisection, then scores the unsmoothed LogLoss at $\beta \cdot \eta$.
2. **Out-of-fold probability calibration (`TempScale`)**: once training completes, TabWeave fits one final `temp_scale` scalar strictly on the final OOB logits vs. training labels (`[0.1, 10.0]`, accepted only when it strictly lowers OOB LogLoss) and multiplies predicted logits by `temp_scale` at inference time. Probabilities become sharply calibrated while ranking metrics like ROC-AUC are preserved.

---

## Ablation Presets

You can inspect or benchmark individual building blocks using the `stage` preset (`v0.1`–`v0.5`):

| Preset | Evaluator / Stage | Active Steps |
|---|---:|---|
| `v0.1` | `stage = 1` / `tabweave_v0.1` | `SmoothBase` only |
| `v0.2` | `stage = 2` / `tabweave_v0.2` | `SmoothBase` + **PlainTrees** (constant leaves; clean GBDT baseline) |
| `v0.3` | `stage = 3` / `tabweave_v0.3` | `SmoothBase` + **SlopeTrees** (`Residual` / `Direct` blend) |
| `v0.4` | `stage = 4` / `tabweave_v0.4` | `v0.3` + **ResidualMLP** |
| `v0.5` | `stage = 5` / `tabweave` *(default)* | Full **TabWeave** (`v0.4` + `FinalBlend` + `TempScale`) |

---

## Multithreading, Bitwise Determinism & Build Hardening

Heavy kernels — grid binning/encoding, basis construction, multi-fold anchor solves, histogram tree building across `(stream, fold, class)` with chunk-parallel scoring, cross-fitted MLP training (fixed `kTrainSlice = 64` dynamic slices per mini-batch for $N \ge 40{,}000$), fixed-block (`kLossBlock = 4096`) parallel loss/TS reductions with serial ascending block summation, and final OOF blending — run in parallel with OpenMP using dynamic scheduling where helpful on P/E-core CPUs. Eigen internal OpenMP threading is disabled (`-DEIGEN_DONT_PARALLELIZE`) and an RAII `OmpThreadsGuard` restores the caller's `omp_get_max_threads()` on exit so external libraries retain deterministic threading. All reductions affecting saved state, RNG seeds per fold/stream, and 1D TS-Refinement optimization remain strictly order-independent, and `n_threads = 1` vs `n_threads = 8`/`12` is verified **bitwise identical** (`0.000e+00`).

The CMake build (`TABWEAVE_NATIVE_ARCH` opt-in native ISA tuning, `TABWEAVE_NO_ACCELERATE` opt-out, hidden shared-library symbol visibility, Debug-friendly compiler flags, and `ctest` integration) and C/R/Python wrappers validate finite labels/targets, exact fitted feature dimensions, fitted state, dynamic class counts (`num_classes >= 2`, tested beyond 64 classes), and external-pointer tags.

## Repository Layout

```text
├── CMakeLists.txt                     # Builds libtabweave, test_tabweave, and bench_runner
├── README.md                          # Quick-start guide and headline results
├── ARCHITECTURE.md                    # This architecture guide
├── BENCHMARKS.md                      # Complete 16-dataset 5-fold CV tables
├── include/tabweave/
│   ├── c_api.h                        # Stable C ABI (tabweave_*)
│   ├── math_primitives.hpp            # BLAS/SIMD math, losses, TS-Refinement, AdamW
│   ├── quantized_grid.hpp             # Shared 254-bin quantized grid + split knots
│   ├── spectral_anchor.hpp            # Step 1: SmoothBase + feature/pair screening
│   ├── regime_trees.hpp               # Step 2: SlopeTrees + Residual/Direct stream blend
│   ├── modulated_trunk.hpp            # Step 3: Cross-fitted ResidualMLP (Q-PLE + FiLM)
│   └── tabweave_model.hpp             # Step 4: Full orchestrator, FinalBlend & TempScale
├── src/c_api.cpp                      # C ABI implementation
├── bindings/
│   ├── r/
│   │   ├── tabweave_r.cpp             # R native C interface (persistent handle + GC)
│   │   └── tabweave.R                 # R API + evoFE evaluators (incl. MBO & TabArena)
│   └── python/
│       └── tabweave.py                # Python ctypes wrapper (NumPy or pure Python)
├── tests/test_tabweave.cpp            # C++ unit, TS-Refinement & determinism tests
└── benchmarks/
    ├── bench_runner.cpp               # Native C++ CSV 5-fold runner
    ├── prepare_datasets.R             # Prepares 16 stratified 5-fold CSV datasets
    ├── run_literature_benchmarks.R    # Compares TabWeave vs XGBoost, LightGBM, Ranger, RealMLP, TabM
    └── results_5fold.csv              # Stored 5-fold CV benchmark results
```
