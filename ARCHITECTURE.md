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
- **Out-of-fold discrete target statistics (`DiscreteTargetEncoder`)**: automatically detects multi-level discrete columns across low (`3..32`), medium (`33..254`), and high-cardinality (`255..2048`) exact integer categories using adaptive Empirical-Bayes smoothing priors, stricter OOF $R^2$ screening, and a deterministic multiplicative-hash CV fold assignment (preventing modulo fold aliasing on cyclical or blocked IDs), feeding top passing encodings into both `SmoothBase` and `ResidualMLP` (with full-sample Empirical-Bayes lookup at test time).
- **Tree-to-neural feedback (`mark_split_knot` & `feat_gain_totals`)**: high-gain numeric split thresholds discovered by trees in Step 2 are recorded so Step 3's neural network receives exact hinge basis features around those cut points, while `feat_gain_totals` accumulates split gains across both numeric threshold splits and categorical subset splits for overall feature importance scoring.

### 1. Step 1/4 — Smooth Baseline (`SmoothBase`, [spectral_anchor.hpp](file:///Users/tano/git/XGMLP/include/tabweave/spectral_anchor.hpp))
Fast screening and regularized linear/logistic baseline:
- **Subsample screening ($O(N D)$, up to `32,768` rows)**: scores each feature's marginal linear correlation, 1D curve fit (polynomials + cosines/sines), 1D bin gain, and **pairwise 2D products** across top candidates (up to 24 pairs). This catches pure XOR-like interactions where individual features have zero marginal correlation. Feature volume weights (`eb_gate`) shrink smoothly toward `1.0` when even the strongest column is close to the random-noise floor.
- **Adaptive basis ($\Phi$)**: combines gated continuous features, missingness flags, out-of-fold discrete target encodings, quadratic/cubic polynomials on top columns, multi-scale Orthogonal Random Fourier wave pairs, quantile hinges, and screened 2D pairs.
- **Scale-adaptive cross-validation & redundancy-free slanted coordinates**: uses 5-fold CV for $N < 100{,}000$ and 3-fold CV for $N \ge 100{,}000$ to select the regularization penalty $\lambda$ (with descending-$\lambda$ warm-started logits and early stopping) and shrinkage multiplier $\alpha$ strictly on out-of-fold error. For classification with $N \ge 50{,}000$, fold design matrices (`Phi_tr32` / `Phi_f32`) are stored in FP32 while Gram matrices and `LDLT` solves remain in FP64, cutting memory traffic via Apple Accelerate BLAS (`cblas_dgemv` / `cblas_sgemv` / `cblas_dgemm` / `cblas_sgemm`, Eigen fallback elsewhere). Then constructs 4 orthogonal summary coordinates $\psi^{(0)}$ for Step 2 trees by pooling the top 12 screened columns, subtracting overlap after each selected feature axis so duplicates cannot waste coordinate slots, blending strongly correlated near-ties, and damping sub-noise axes toward `0.0`.

### 2. Step 2/4 — Slope-Aware Decision Trees (`SlopeTrees`, [regime_trees.hpp](file:///Users/tano/git/XGMLP/include/tabweave/regime_trees.hpp))
Cross-fitted histogram gradient boosting with scale-adaptive capacity and **uncapped `0.80` subsampling** (`3` folds / `64` leaves / `450` rounds / `lr = 0.07` / `min_child_cnt = 20` for $N \ge 100{,}000$; `3` folds / `52` leaves / `240` rounds for $N \in [30{,}000, 100{,}000)$; `4` folds / `52` leaves / `220` rounds for $N \in [12{,}000, 30{,}000)$; `5` folds with smaller depth/leaves and `min_child_cnt = 4..6` for smaller tables), using compact 64-byte `TreeRowData`, packed variable-width column histograms (`ColHistLayout`), sorted partial Fisher-Yates subsample indices, single-pass `node_stats_from_hist` child statistics (eliminating child row rescans on expanded nodes), adaptive cross-tree (`n_jobs >= 6`) vs. deterministic block-parallel within-tree (`n_jobs < 6 && max_sub_rows >= 32,768`) OpenMP histogram construction (`blk_sz = max(8192, ceil(n_r / 32))`), and chunk-parallel row scoring (`schedule(dynamic, 2)`):
- **Fisher target-ordered categorical subset splits**: on discrete columns with `3..20` categories (and sufficient node samples `count >= max(8 * min_cnt, 16 * k_act)`), evaluates exact 1D Fisher target-ordered subset bitmask splits sorted by regularized bin gradient ratio `G / (H + eff_lam_l + 15 * h_bar)` alongside numeric thresholds, guarded by a linear degrees-of-freedom complexity penalty `(k_act - 2 + 0.5 * log2(k_act)) * sigma^2` above the null order-statistic gain.
- **Why tilted leaves**: ordinary trees put one constant per leaf, needing many splits to approximate smooth slopes. When `enable_regime_gain` is enabled (`v0.3+`), each node estimates both a constant offset $\Delta b$ and small linear slopes $\Delta u \in \mathbb{R}^4$ over $\psi^{(0)}$, orthogonalized against the parent node so level shifts and slope changes are never double-counted. Weak slopes ($t^2 \le 2.0$) fall back toward `0.5 * parent_prior`, and active slopes ($t^2 > 2.0$) apply smooth positive-part James-Stein shrinkage $(t^2 - 2)/t^2$.
- **Residual vs. Direct blend (`allow_dual_stream`)**: Step 2 grows two forests in parallel — **Residual** trees correcting `SmoothBase`'s OOB errors, and **Direct** trees grown from the target prior alone. A 5-fold OOB Newton solver chooses non-negative blend weights `[base, Residual, Direct]`. On datasets dominated by hard rules where smooth curves add ringing noise, TabWeave automatically down-weights `SmoothBase` and relies on `Direct` trees.

### 3. Step 3/4 — Residual Neural Network (`ResidualMLP`, [modulated_trunk.hpp](file:///Users/tano/git/XGMLP/include/tabweave/modulated_trunk.hpp))
Trains an isolated neural sub-network (`SubTrunk`) per fold so every training prediction remains strictly out-of-fold:
- **Architecture, Variance-Preserving Kernels & Tree-Query Attention**: `K = 4` parameter-efficient ensemble pathways sharing weights through two `SiLU` residual blocks (hidden width `H` scaling from `32`–`80` below $30{,}000$ rows, `88` for $N \in [30{,}000, 100{,}000)$, and `96` with `14` epochs for $N \ge 100{,}000$ or `12` epochs / batch `2048` for $N \ge 250{,}000$, or user-configured via `hidden_dim`) without a redundant linear shortcut (`W_skip` omitted so the trunk focuses strictly on smooth nonlinear residuals left by `SmoothBase` + `SlopeTrees`). Layer forward/backward matrix scales use `SiLU` variance-preserving gains (`1.55 / sqrt(d_in)` on `W1`, `1.60 / sqrt(H)` on `W2`), and output heads (`W_out`) initialize with small zero-sum pathway-diverse weights (`std = 0.005`) so initial ensemble shift starts near `0` while providing non-zero gradients and pathway attention diversity from Step 1. Inputs are transposed row-major with L1-tiled gather, layers execute stacked `(K*B)` FP32 BLAS GEMMs with vectorized `vexp_f32`/`vtanh_f32` activations and zero-exp backward `SiLU` derivatives (`sig + h * (1 - sig)`), and large tables ($N \ge 40{,}000$) run a persistent epoch OpenMP region over fixed `kTrainSlice = 64` dynamic slices. Rather than averaging all `K` pathways equally on every sample, a **Tree-Query Pathway Attention** head (`W_attn_ctx`, `W_attn_h`, `b_attn`) uses each row's tree context vector together with pathway hidden states to route weights dynamically across pathways (`softmax` trained jointly with a `0.75` attended + `0.25` uniform auxiliary objective).
- **Inputs & Leakage-Free Tree Context**: scaled continuous features, missingness flags, discrete target encodings, tree split hinge knots, **Quantile Piecewise-Linear Encodings (Q-PLE)** built directly from the shared grid's bins and intra-bin fractions, and learnable periodic cosine encodings. Tree context (pooled leaf slopes, tree predictions, and strictly out-of-bag within-fold tree spread) modulates Layer-2 hidden activations via `inv_sqrt(d_ctx)`-scaled `FiLM` scale/shift conditioning (`Gamma_film`, `Beta_film`) and drives pathway attention.
- **2-Cycle Cosine Cooldown, Damped Epoch Checkpointing & Two-Half Gating**: CV fold splits are deterministically permuted (`seed + 503`) to decorrelate from `SlopeTrees`'s folds. Each fold runs a first cosine cooldown cycle (1-epoch warmup from `0.20x -> 1.0x`, µP-style `0.65x` readout `W_out` / `0.40x` `b_out` / `0.5x` FiLM LR scaling, cosine decay to `0.03x`, stopping cleanly if Cycle 1 found zero improvement) followed by a second fine-tuning cosine cycle (`0.60x -> 0.03x` with patience early stopping) and Cycle 1 + Cycle 2 **weight-space snapshot averaging (SWA-2)**. Rather than evaluating checkpoints only at unscaled step size `1.0`, every epoch and SWA candidate evaluates a damped 4-point step sweep `{0.15, 0.35, 0.65, 1.00}` before checking raw + `TS-Refinement` improvement; the final checkpoint searches an 11-point damping grid `alpha in {0.05, 0.10, ..., 1.00}` requiring a selection-DOF and $1/\sqrt{N}$-aware relative margin on the full fold alongside strict raw-loss improvement on *both* validation halves ($V_A$ and $V_B$), applies `0.85` shrinkage, and activates globally only when a majority of folds stay active and overall out-of-fold error improves across both OOB halves by a $1/\sqrt{N}$-scaled margin (`max(0.50 / N, 0.0006 / sqrt(max(1, N / 500)))`).

### 4. Step 4/4 — Final Refinement & Blend (`FinalBlend`, [tabweave_model.hpp](file:///Users/tano/git/XGMLP/include/tabweave/tabweave_model.hpp))
- **Gated residual clean-up trees**: fits shallow symmetric decision tables (`RefineTable`, depth 3–5, up to `32–60` rounds using a pooled level-wide split penalty and cross-level histogram subtraction) on post-MLP residuals, followed by shallow residual trees (`RefineTrees`, depth 3–4, up to `28–60` rounds) splitting directly on a dedicated **hybrid grid** combining the top 12 raw features, Step 1's coordinates ($\psi^{(0)}$), Step 3's learned 4D neural coordinates ($\psi_{\text{nn}}$), Step 2's local tree slopes ($u_{\text{oob}}$), and tree disagreement ($\sigma_{\text{tree}}$). Both refinement stages use uncapped `0.80` subsampling with deterministically permuted CV folds (breaking fold-noise correlation with Step 2), a gentle polishing learning rate (`0.025`) with cosine cooldown to `0.25x`, aligned raw + `TS-Refinement` early stopping (`patience = 8–12`), and a $1/\sqrt{N}$-scaled **relative raw-loss margin + two-half agreement gate** (`0.02% / sqrt(max(1, N / 2000))` with a `1e-12` precision floor, logging exact drop and rejection reason at `verbose >= 2`).
- **Monotonic prefix prior & uncertainty-gated blending**: evaluates stage prefixes (`SmoothBase+SlopeTrees`, `+ResidualMLP`, `+RefineTrees`, `+All`) out-of-fold requiring $1/\sqrt{N}$-scaled relative improvements in both raw loss and `TS-Refinement` (`0.025% / sqrt(max(1, N / 2000))`) across both halves so noisy late stages default to weight `0.0`. It then runs a 5-fold cross-validated $7 \times 7$ damped Newton solve over the 5 component weights plus a bounded row-wise uncertainty gate (`cons_w_gate` on $\tanh((\sigma_{\text{tree}} - \bar{\sigma})/s) \cdot \Delta_{\text{MLP}}$) only when the learned blend clears the clean stage prefix by a $1/\sqrt{N}$-scaled relative margin (`0.10% / sqrt(max(1, N / 2000))`) across both halves out-of-fold.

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

## Multithreading & Bitwise Determinism

Heavy kernels — grid binning/encoding, basis construction, multi-fold anchor solves, histogram tree building across `(stream, fold, class)` with chunk-parallel scoring, cross-fitted MLP training (fixed `kTrainSlice = 64` dynamic slices per mini-batch for $N \ge 40{,}000$), fixed-block (`kLossBlock = 4096`) parallel loss/TS reductions with serial ascending block summation, and final OOF blending — run in parallel with OpenMP using dynamic scheduling where helpful on P/E-core CPUs. All reductions affecting saved state, RNG seeds per fold/stream, and 1D TS-Refinement optimization remain strictly order-independent, and `n_threads = 1` vs `n_threads = 12` is verified **bitwise identical** (`0.000e+00`) up to $N = 100{,}000$.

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
