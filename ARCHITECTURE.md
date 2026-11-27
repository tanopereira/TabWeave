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
    X["Raw Features X, Target y"] --> Grid["Shared RLE Mode-Isolating Grid\n(<= 254 bins + NaN + skew-aware z_soft + log-odds TE)"]
    Grid --> S1["Step 1/4: SmoothBase\n(ARD + OOF-Gated Multi-Scale Nystrom + Pairs)"]
    S1 -->|"OOB residuals + 4D summary psi0"| S2["Step 2/4: SlopeTrees\n(DOF Joint 4x4 Tilted Leaves + 0.35x Cooldown)"]
    S2 -->|"OOB residuals + all-class context + knots"| S3["Step 3/4: TabM-Dual (ResidualMLP + DirectTabM)\n(K=8/4 Rademacher, PLE-LR, PLR, PLS psi_nn, sigma_nn)"]
    Grid & S1 -->|"Parallel symmetric residual stream"| Obv["ObliviousTable (Depth 4-6 Fisher Cat + Tiny-Leaf Shrinkage)"]
    S3 & Obv -->|"OOB residuals + all-class latent coords"| S4["Step 4/4: FinalBlend\n(RefineTrees + 8-Param 5-Fold Box-QP)"]
    S4 -->|"Classification only (when TS-Refinement active)"| Cal["TempScale Calibration\n(1D OOB inverse temperature T = 1/scale)"]
    S4 -->|"Regression"| Out["Chunked Inference (< 80 MB RAM)"]
    Cal --> Out
```

---

## Component Walkthrough

### 0. Shared RLE Mode-Isolating Quantized Grid ([quantized_grid.hpp](file:///Users/tano/git/XGMLP/include/tabweave/quantized_grid.hpp))
Every feature column is encoded once into a compact dual representation (`DualFeatureGrid`, with `bins_only` mode for Step 4 refinement):
- **Mode-isolating discrete bins (`uint8_t`)**: run-length weighted quantiles isolate heavy point masses (`cnt >= nf / max_bins`) into dedicated exact bins bounded by neighbor midpoints before allocating remaining bins across continuous runs (up to `254` bins), with bin `255` (`kMissingBin`) reserved for `NaN`/`Inf`.
- **Intra-bin fraction (`float`)**: exact position `[0, 1]` inside the assigned quantile bin, enabling continuous piecewise-linear embeddings in Step 3 without recomputing quantiles.
- **Skew-aware continuous scaling (`z_soft`)**: outlier-compressed standardized values (triggering signed-log / normal transform when `|skew| > 1.5` and `n_unique > 16`) plus explicit binary missingness indicator columns (`miss_ind`).
- **Imbalance-aware out-of-fold discrete target statistics (`DiscreteTargetEncoder`)**: automatically detects multi-level discrete columns across low (`3..64`), medium (`65..254`), and high-cardinality (`255..2048`) integer categories using an analytical $O(K \cdot B)$ fit, imbalance-aware log-odds smoothing priors, positive-covariance + OOF $R^2$ screening, unseen finite sentinel isolation (`-2 -> 0.0`), and the shared stratified CV folds aligned with Step 1 `SmoothBase`.
- **Tree-to-neural feedback (`mark_split_knot` & `feat_gain_totals`)**: high-gain numeric split thresholds and categorical split gains from retained weighted trees in Step 2 are committed post-gating alongside zero-copy raw-bin reuse for Step 4 refinement.

### 1. Step 1/4 — Smooth Baseline (`SmoothBase`, [spectral_anchor.hpp](file:///Users/tano/git/XGMLP/include/tabweave/spectral_anchor.hpp))
Leakage-safe feature/pair screening and multi-scale kernel/spline baseline:
- **Subsample & ARD screening ($O(N D)$, up to `32,768` rows)**: scores marginal linear correlation, 1D curve fit, 1D bin gain, and $\mathbb{E}[(X_u X_v)^2]$-normalized 2D pairs (up to `24`), while feeding ARD relevance (`eb_gate`, smoothly damped toward `1.0` for small $N / D$ to avoid leakage) into column penalty multipliers `col_penalty_mult`.
- **OOF-Gated Multi-Scale Nyström & Adaptive Basis ($\Phi$)**: combines linear terms, missingness flags, log-odds TE, Hermite quadratic/cubic polynomials, quantile hinges, 2D pairs, and deterministic farthest-point Nyström blocks (full-space **Matérn-3/2**, coarse **RBF**, and top-6 continuous subspace when $N \ge 16 D$; projected in FP32 when $N \ge 8{,}000$). For $N < 20{,}000$, Step 1 evaluates a strictly leakage-free lean basis against Nyström on the shared stratified CV folds and accepts Nyström only when it clears the OOF complexity threshold (`>= 4%` for $N < 1{,}500$, `>= 2.5%` otherwise).
- **Streaming solvers & deflated coordinates**: runs chunked (`16,384`-row) Regression Gram solves + batched multi-fold GEMMs, converged Binary IRLS with intercept-preserving TS refinement, and safeguarded Nesterov Böhning MM (`0.5 * (1 - 1/C)` with stratified `16,384`-row Hessians and `Phi_f32` for $N \ge 8{,}000$), emitting 4 orthogonal summary coordinates $\psi^{(0)}$.

### 2. Step 2/4 — Slope-Aware Decision Trees (`SlopeTrees`, [regime_trees.hpp](file:///Users/tano/git/XGMLP/include/tabweave/regime_trees.hpp))
Cross-fitted histogram gradient boosting with stratified CV folds, scale-adaptive budgets (`3` folds / `64` leaves / `190` rounds + `20`-round cooldown for $N \ge 250\text{k}$; `3` folds / `64` leaves / `320` rounds for $N \in [100\text{k}, 250\text{k})$; `4–5` folds / `64` leaves / `360–400` rounds for $N \in [12\text{k}, 100\text{k})$), parallel Floyd minority-drop bitset subsampling, chunk-parallel `vvexp` grad/hess, row-tiled SIMD histograms over `128B`-aligned `SlopeBinAcc` / `24B` `PlainBinAcc`, parallel branchless in-place row partitioning with reusable histogram slab pools, empty-bin-skipping SIMD `find_best_split_t`, `(stream, class)`-grouped Phase-2 scoring (zero false sharing), compact `PredNode`, and plateau-triggered **0.35× LR cooldown** with deterministic rejected-tree rollback:
- **Expanded Fisher categorical splits (`nb <= 64`)**: evaluates exact 1D Fisher target-ordered 64-bit mask splits (plus high-cardinality `65..2048` fold-local splits) alongside numeric thresholds with DOF complexity penalties.
- **DOF-gated joint 4×4 tilted leaves**: uses geometric classification curvature `h_ref = sqrt(h_bar * H2/H)` and DOF-gated Schur-complement slope split scoring with joint 4×4 Ridge solves ($\Delta b, \Delta u \in \mathbb{R}^4$), trust-region clamping, and positive-part James-Stein shrinkage, followed by deferred all-class `u_oob` and RMS `tree_std` scoring and `Box-QP` `[base, Residual, Direct]` blending.

### 3. Step 3/4 — Dual-Stream True TabM-mini Neural Trunks (`ResidualMLP` + `DirectTabM`, [modulated_trunk.hpp](file:///Users/tano/git/XGMLP/include/tabweave/modulated_trunk.hpp))
Trains cross-fitted per-fold `SiLU` residual ensembles (`SubTrunk`) in two complementary streams (`ResidualMLP` with `FiLM` tree context modulation, plus a FiLM-free `DirectTabM` stream from the target prior), blended out-of-fold via unified paired-$t$ gating:
- **True TabM-mini & Representation Efficiency**: uses `K = 8` (`N <= 30k`) or `K = 4` pathways sharing two `SiLU` residual blocks via deterministic Rademacher `R_in` and `R2` pathway adapters with independent pathway loss (`1/K`), per-feature `PLE-LR` linear bottlenecks over implicit prefix/suffix FMA `Q-PLE` bins, multi-scale `[sin, cos]` PLR periodic embeddings, and retained tree split knots.
- **Fused Compute, Regularization & All-Class Context**: fuses `W1_eff(d_in, K * H)` GEMMs, zero-transpose L1-tiled gather (`CblasTrans`), stride-1 contiguous Pre-Layer-2 `RMSNorm`, counter-based deterministic Dropout, scale-corrected AdamW weight decay, Pseudo-Huber loss for regression, 2-cycle cosine SWA-2 with Cycle-1 early exit and majority-impossible fold short-circuiting, parallel ascending `SliceGrad` reduction (`kTrainSlice = 128` for `eff_batch >= 512`), and worker `BLASSetThreading` pinning. Active folds project hidden states onto all-class regularized PLS/CCA coordinates ($\psi_{\text{nn}}$, orthogonalized against $\psi^{(0)}$) and emit pathway epistemic disagreement ($\sigma_{\text{nn}}$).

### 4. Step 4/4 — Parallel `ObliviousTable`, `RefineTrees` & `FinalBlend` ([tabweave_model.hpp](file:///Users/tano/git/XGMLP/include/tabweave/tabweave_model.hpp))
- **Parallel CatBoost-style `ObliviousTable` + `RefineTrees`**: fits a parallel symmetric decision-table forest (`ObliviousTable`, depth `4–6`, Fisher `nb <= 64` categorical splits, tiny-leaf shrinkage) directly on `SmoothBase` OOB logits, alongside shallow `RefineTrees` over a zero-copy `bins_only` hybrid grid combining ranked raw features, $\psi^{(0)}$, fold-aligned all-class $\psi_{\text{nn}}$, $u_{\text{oob}}$, $\sigma_{\text{tree}}$, and $\sigma_{\text{nn}}$.
- **8-Param Box-QP Blend & `< 80 MB` Chunked Inference**: solves an 8-parameter 5-fold CV `Box-QP` over `[Base, SlopeTrees, ResidualMLP, DirectTabM, ObliviousTable, RefineTrees, UncertaintyGate, Bias]` + CV Affine Calibration / `TempScale`, skips zero-weight pillars at test time, and streams `predict()` in `32,768`-row chunks within `< 80 MB` peak RAM.

### 5. Classification Calibration & TS-Refinement ([math_primitives.hpp](file:///Users/tano/git/XGMLP/include/tabweave/math_primitives.hpp))
Raw cross-entropy (LogLoss) mixes **ranking accuracy** (how well logits separate classes) with **temperature calibration** (whether logits are slightly overconfident or underconfident). During boosting or neural training, slight logit overconfidence can cause raw LogLoss to trigger premature early stopping even when class separation is still improving.

When **TS-Refinement** is enabled (default for Binary and Multiclass classification, or explicitly via `metric = "ts_refinement"`):
1. **Temperature-invariant model selection**: every early-stopping check, fold damping decision, and blend weight search optimizes a 1D inverse temperature $\beta = 1/T \in [0.1, 100.0]$ using vectorized warm-started Accelerate `vvexp`/`vvlog1p` Newton-bisection loops across L1-safe `<= 4096` blocks.
2. **Out-of-fold probability calibration (`TempScale`)**: once training completes, TabWeave fits one final `temp_scale` scalar strictly on final CV OOB logits (`[0.1, 10.0]`, accepted only when lowering OOB LogLoss) and scales test logits at inference time.

---

## Ablation Presets

You can inspect or benchmark individual building blocks using the `stage` preset (`v0.1`–`v0.5`):

| Preset | Evaluator / Stage | Active Steps |
|---|---|---|
| `v0.1` | `stage = 1` / `tabweave_v0.1` | `SmoothBase` only |
| `v0.2` | `stage = 2` / `tabweave_v0.2` | `SmoothBase` + **PlainTrees** (constant leaves; clean GBDT baseline) |
| `v0.3` | `stage = 3` / `tabweave_v0.3` | `SmoothBase` + **SlopeTrees** (`Residual` / `Direct` blend + cooldown) |
| `v0.4` | `stage = 4` / `tabweave_v0.4` | `v0.3` + **TabM-Dual** (`ResidualMLP` + `DirectTabM` CV blend) |
| `v0.5` | `stage = 5` / `tabweave` *(default)* | Full **TabWeave** (`v0.4` + parallel `ObliviousTable` + `RefineTrees` + 8-param `FinalBlend` + `TempScale`) |

---

## Multithreading, Bitwise Determinism & Build Hardening

Heavy kernels — mode-isolating grid binning, Nyström/basis construction, multi-fold anchor solves, minority-drop bitset subsampling, row-tiled SIMD histograms, `(stream, class)`-grouped Phase-2 scoring, cross-fitted True TabM-mini training, parallel ascending reductions, and final OOF blending — run under OpenMP with `schedule(dynamic, 1)` where helpful on P/E-core CPUs. Eigen internal threading is disabled (`-DEIGEN_DONT_PARALLELIZE`), Accelerate BLAS is pinned single-threaded inside parallel neural workers, and an RAII `OmpThreadsGuard` restores `omp_get_max_threads()` on exit. Fixed SplitMix64 stream/fold/round seeds and deterministic ascending block reductions guarantee **bitwise identical** predictions (`|t1 - t8| == 0.000e+00`) across thread counts.

The CMake build (`TABWEAVE_NATIVE_ARCH`, `TABWEAVE_NO_ACCELERATE`, hidden symbol visibility, and `ctest` covering Tests 1–10 including 68-class multiclass) and C/R/Python bindings (`tabweave_set_tree_options` HPO knobs, persistent R factor levels across character columns) validate finite targets, exact feature dimensions, fitted state, and external pointers.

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
