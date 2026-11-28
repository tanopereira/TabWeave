# TabWeave: Strictly Cross-Fitted Multi-Paradigm Learning on Tabular Data

**Technical Methodology & Architecture Report (`v0.5`)**  
**Keywords:** *Tabular Machine Learning, Cross-Fitting, Nyström Kernel Approximation, Linear-Leaf Gradient Boosting, Fisher Categorical Splits, TabM-mini Parameter-Efficient Ensembling, Feature-wise Linear Modulation (FiLM), Oblivious Decision Trees, Temperature Scaling*

---

## Abstract

Tabular prediction problems exhibit heterogeneous inductive structures: some datasets are governed by globally smooth manifolds, others by axis-aligned piecewise-constant regimes, sharp threshold interactions, or high-cardinality discrete effects. Single-paradigm learners—whether kernel ridge regression, gradient boosted decision trees (GBDTs), or tabular neural networks—suffer characteristic structural blind spots when applied uniformly across these regimes.

We present **TabWeave**, a self-contained C++20/Eigen tabular modeling architecture that unifies four distinct functional families—(1) an **out-of-fold-gated multi-scale Nyström kernel and spline anchor (`SmoothBase`)**, (2) **dual-stream slope-aware gradient boosted trees (`SlopeTrees`)**, (3) **dual-stream parameter-efficient ensemble neural networks (`ResidualMLP` and `DirectTabM`)**, and (4) **symmetric oblivious decision tables (`ObliviousTable`) paired with latent-space refinement trees (`RefineTrees`)**—inside a single **strictly cross-fitted** training graph. Every cross-stage signal passed downstream (residual targets, target encodings, tree split knots, orthogonal latent coordinates, and per-row disagreement statistics) is generated exclusively from held-out folds, preventing stacking leakage without requiring a separate validation holdout. Stages are consolidated via a 5-fold cross-validated, box-constrained quadratic program (**Box-QP**) and calibrated with Laplace-smoothed **TS-Refinement**. Across a 16-dataset 5-fold cross-validation suite ($N \in [208, 58\,000]$) against `XGBoost`, `LightGBM`, `Ranger`, `RealMLP`, and `TabM`, `TabWeave v0.5` achieves an all-16 primary mean rank of **1.38** (12/16 first-place wins), while scaling to $N \approx 560\,000$ rows in **18–25 seconds** on 12 CPU threads with exact bitwise thread-count determinism.

---

## 1. Introduction & Design Philosophy

Empirical benchmarks on tabular data reveal an enduring structural tension:

1. **Global smoothness vs. local discontinuities.** Kernel methods and neural networks represent smooth, oblique, and additive trends accurately, but struggle to isolate sharp axis-aligned thresholds, zero-inflated point masses, and irregular missingness patterns.
2. **Axis-aligned partitions vs. diagonal manifolds.** Standard GBDTs excel at sharp splits and irregular feature interactions, yet approximate simple diagonal hyperplanes or smooth curves with high-variance staircase functions that extrapolate poorly.
3. **Stacking leakage in sequential pipelines.** Feeding in-sample predictions, leaf encodings, or neural embeddings from Stage $k$ into Stage $k+1$ causes downstream learners to over-trust upstream artifacts—an error mode that compounds severely in small- and medium-$N$ tabular regimes.

TabWeave addresses these three failure modes through three core principles:

- **Shared, unified representation:** All paradigms read from one column-major quantized representation (`DualFeatureGrid`) that simultaneously preserves exact discrete modes, continuous intra-bin geometry, heavy-tail robustness, and explicit missingness indicators.
- **Bidirectional, strictly out-of-fold (OOF) information flow:** Smooth global geometry ($\psi^{(0)}$) informs local linear slopes inside tree leaves; conversely, retained tree split knots, fold-averaged leaf predictions ($u_{\text{oob}}$), and ensemble disagreement ($\sigma_{\text{tree}}$) guide neural representations and FiLM conditioning. Every such signal is strictly out-of-fold.
- **Explicit dual-stream hypothesis hedging:** Both trees (`SlopeTrees`) and neural networks (`ResidualMLP` + `DirectTabM`) train *residual* streams (correcting prior stages) alongside *direct* streams (learning from scratch or a constant prior), letting out-of-fold statistical gates and convex Box-QP consolidation discard any stage that fails to improve generalization.

```mermaid
flowchart TD
    X["Raw Matrix X (N x D), Targets y"] --> G["DualFeatureGrid & OOF Empirical-Bayes TE"]
    G --> S1["Stage 1: SmoothBase<br/>(ARD-scaled Splines/Pairs + OOF-Gated Multi-Scale Nyström)"]
    S1 -->|"Strictly OOF eta^(1), 4D orthogonal coords psi^(0)"| S2["Stage 2: SlopeTrees<br/>(Schur Tilted Leaves, Fisher 3..64 Cats, Residual+Direct Box-QP)"]
    S1 -->|"OOF eta^(1)"| OBV["Stage 4a: ObliviousTable<br/>(Parallel Symmetric Depth 4-6 Trees)"]
    S2 -->|"Retained Split Knots + Gain Totals"| G
    S2 -->|"OOF eta^(2), u_oob, sigma_tree"| S3A["Stage 3a: ResidualMLP<br/>(True TabM-mini + Q-PLE/PLR + FiLM)"]
    G -->|"Zero-tree-bias prior"| S3B["Stage 3b: DirectTabM<br/>(True TabM-mini from Constant Prior, no FiLM)"]
    S3A -->|"OOF delta_res, PLS coords psi_nn, sigma_nn"| S4["Stage 4b: RefineTrees<br/>(Shallow Residual Trees on Top-12 Raw + Latents)"]
    S3B -->|"OOF delta_dir, sigma_nn"| S4
    S1 & S2 & S3A & S3B & OBV & S4 --> QP["Stage 4c: FinalBlend<br/>(8-Parameter 5-Fold CV Box-QP + UncertaintyGate)"]
    QP --> CAL["Stage 4d: TS-Refinement & Scalar TempScale"]
    CAL --> YHAT["Calibrated Predictions (Mean / Probabilities)"]
```

---

## 2. Preliminaries & Cross-Fitting Invariant

Let $\mathcal{D} = \{(x_i, y_i)\}_{i=1}^{N}$ with $x_i \in (\mathbb{R} \cup \{\text{NaN}\})^D$. TabWeave supports three canonical supervised tasks, each parameterized in raw linear-predictor (margin/logit) space $\eta \in \mathbb{R}^{N \times C}$:

| Task | Output Dimension $C$ | Loss $\ell(y_i, \eta_i)$ | Prediction Link |
|---|---|---|---|
| **Regression** | $C = 1$ | $\tfrac{1}{2}(y_i - \eta_i)^2$ (or Pseudo-Huber in Stage 3) | $\hat{y}_i = \eta_i$ |
| **Binary Classification** | $C = 1$ | $\log(1 + e^{\eta_i}) - y_i \eta_i$ | $\hat{p}_i = \sigma(\eta_i) = (1 + e^{-\eta_i})^{-1}$ |
| **Multiclass Classification** | $C = K_{\text{cls}}$ | $-\eta_{i, y_i} + \log \sum_{c=1}^{C} e^{\eta_{i,c}}$ | $\hat{p}_{i,c} = \text{softmax}(\eta_i)_c$ |

### The Shared Stratified Cross-Fitting Partition

At initialization, TabWeave partitions $\{1, \dots, N\}$ deterministically into $K_{\text{cv}}$ stratified folds ($K_{\text{cv}} = 5$ for $N < 100\,000$, and $K_{\text{cv}} = 3$ for $N \ge 100\,000$): class-stratified for classification and quantile-stratified on $y$ for regression. Let $f(i) \in \{1, \dots, K_{\text{cv}}\}$ denote the fold containing row $i$.

**Strict OOF Cross-Fitting Invariant.** For every stage $s$ and every fold $f$, the fold-$f$ sub-model $\hat{g}^{(s)}_{-f}$ is fitted exclusively on $\{i : f(i) \neq f\}$ and evaluated on $\{i : f(i) = f\}$ to form the out-of-fold prediction:

$$\tilde{\eta}^{(s)}_i = \hat{g}^{(s)}_{-f(i)}(x_i), \qquad i = 1, \dots, N.$$

At test time, an ensemble of fold models (or a full-data refit when analytically closed-form, as in `SmoothBase`) averages predictions:

$$\hat{\eta}^{(s)}(x^*) = \frac{1}{K_{\text{cv}}} \sum_{f=1}^{K_{\text{cv}}} \hat{g}^{(s)}_{-f}(x^*).$$

Because every downstream learner (target encoder, `SlopeTrees`, `ResidualMLP`, `RefineTrees`, `FinalBlend`, and `TS-Refinement`) consumes $\tilde{\eta}^{(s)}$ rather than in-sample fits, out-of-fold errors faithfully mirror generalization error even when $N \approx 200$.

---

## 3. Shared Quantized Grid & Empirical-Bayes Target Encoding

### 3.1 Mode-Isolating `DualFeatureGrid`

Each column $j \in \{1, \dots, D\}$ is summarized once on training data into four aligned views stored column-major for cache locality:

1. **Mode-isolating quantile bins** $b_{i,j} \in \{0, \dots, B_j - 1\} \cup \{255\}$, with $B_j \le 254$ and `kMissingBin` $= 255$. Standard equal-frequency quantile binning merges high-frequency point masses (e.g., exact zeros, integer counts, sentinel codes) with neighboring continuous values. TabWeave first run-length-encodes sorted finite values and isolates any value $v$ whose frequency satisfies $\text{count}(v) \ge N_{\text{finite}} / B_{\max}$ into its own dedicated bin bounded by midpoints to adjacent distinct values, allocating the remaining bin budget proportionally across continuous intervals.
2. **Intra-bin continuous fraction** $f_{i,j} \in [0, 1]$ capturing relative position within $[e_{b}, e_{b+1}]$ for piecewise-linear neural encodings.
3. **Skew-warped, smoothly clipped standardized coordinate** $z_{i,j}$: starting from robust standardization $z_0 = (x_{i,j} - c_j) s_j^{-1}$, columns exhibiting strong skew ($|\text{skew}| > 1.5$ and $n_{\text{unique}} > 16$) receive a smooth signed-logarithm warp:
   $$w = \text{sign}(z_0)\,\log(1 + |z_0|), \qquad z_1 = (w - \mu_w) s_w^{-1},$$
   followed by algebraic soft clipping (`soft_clip_bound` $M = 8.0$) so outliers remain smooth and bounded without flat gradient saturation:
   $$z_{\text{soft}}(z_1) = \frac{z_1}{\sqrt{1 + (z_1 / M)^2}} \in (-M, M).$$
   Missing values map to $z_{\text{soft}} = 0$ paired with an explicit binary indicator column $m_{i,j} = \mathbb{I}[\text{NaN}(x_{i,j})]$.
4. **High-cardinality integer slots** (`hi_card_slots`): integer-valued columns exceeding standard bin capacity map observed keys into compact `int16_t` slots, explicitly distinguishing missingness (`-1`) from unseen finite test categories (`-2`, mapped to zero effect rather than the missing bin).

### 3.2 Analytical $O(K_{\text{cv}} \cdot B)$ OOF Target Encoding (`DiscreteTargetEncoder`)

For discrete columns ($3 \le B_j \le 254$) and high-cardinality integer columns, TabWeave computes strictly out-of-fold Empirical-Bayes target encodings over $C_{\text{te}} = \min(\max(2, C), 6)$ target channels in a single linear pass by subtracting fold totals from global totals.

For slot $s$ in fold $f$, let $n_{-f,s} = n_{\text{tot},s} - n_{f,s}$ and $S_{-f,s} = S_{\text{tot},s} - S_{f,s}$ be the out-of-fold count and target sum, and let $\bar{y}_{-f}$ be the fold-out prior mean.
- **Regression / Multiclass:**
  $$\text{TE}_{-f}(s) = \frac{S_{-f,s} + w_0 \bar{y}_{-f}}{n_{-f,s} + w_0} - \bar{y}_{-f}, \qquad w_0 = \begin{cases} 20 & B_j > 32, \\ 12 & B_j \le 32. \end{cases}$$
- **Binary Classification (Imbalance-Aware Log-Odds TE):** Raw probability differences compress toward zero under severe class imbalance (e.g., $1.8\%$ fraud prevalence). TabWeave encodes centered log-odds with variance-scaled prior strength:
  $$w_{\text{eff}} = w_0 \cdot \text{clip}\!\left(\frac{0.25}{\max(10^{-4},\, \bar{p}_{-f}(1 - \bar{p}_{-f}))},\, 1,\, 20\right),$$
  $$\hat{p}_{-f,s} = \text{clip}\!\left(\frac{S_{-f,s} + w_{\text{eff}}\bar{p}_{-f}}{n_{-f,s} + w_{\text{eff}}},\, 10^{-4},\, 1 - 10^{-4}\right), \qquad \text{TE}_{-f}(s) = \text{logit}(\hat{p}_{-f,s}) - \text{logit}(\bar{p}_{-f}).$$

An encoded column is admitted only if its out-of-fold squared correlation with $y$ exceeds a noise threshold ($R^2_{\text{OOF}} > 2.5/N$, floored at $0.002$ for $B_j > 32$).

---

## 4. Stage 1: `SmoothBase` & OOF-Gated Multi-Scale Nyström Kernels

`SmoothBase` solves a globally regularized linear/generalized-linear model over a rich, adaptively screened nonlinear basis $\Phi(X) \in \mathbb{R}^{N \times P}$. Its purpose is twofold: (i) to absorb global linear, polynomial, periodic, piecewise-linear, and smooth kernel trends directly—freeing downstream trees from wasting splits on smooth curves—and (ii) to emit low-dimensional orthogonal summary coordinates $\psi^{(0)} \in \mathbb{R}^{N \times 4}$ that serve as local slope regressors in Stage 2.

### 4.1 Subsample Screening & Leakage-Damped ARD Scaling

On a deterministic subsample of size $N_s = \min(N, 32\,768)$, `SmoothBase` scores each raw feature via linear correlation, a 7-term 1D orthogonal-like spectral basis
$$\big\{z,\; z^2 - 1,\; \tfrac{1}{4}z(z^2 - 3),\; \cos(1.5z),\; \sin(1.5z),\; \cos(3z),\; \sin(3z)\big\},$$
1D binned variance reduction (up to 32 bins), and $\mathbb{E}[(z_u z_v)^2]$-normalized 2D pairwise products (selecting up to 24 informative pairs).

To assign per-feature ridge regularization without overfitting when $D/N$ is large, TabWeave computes an **Automatic Relevance Determination (ARD)** empirical-Bayes relevance gate $g_j$ modulated by a sample-to-dimension **leakage damping factor**:

$$\text{leak\_damp} = \text{clip}\!\left(\frac{N - 12D}{N + 12D},\; 0,\; 1\right), \qquad g_{\min} = \text{clip}\!\left(0.55 + 1.5\frac{D}{N},\; 0.55,\; 0.95\right),$$

producing a bounded relevance factor $g_j \in [g_{\min}, 1.4]$. Each basis block receives a structured diagonal penalty multiplier $d_p$ in the penalized objective $\mathcal{L}(\theta) + \tfrac{\lambda}{2} \theta^\top \operatorname{diag}(d)\,\theta$:
- Intercept: $d_p = 0.0$
- Linear terms: $d_p = 0.25 / g_j^2$
- Missingness & OOF TE terms: $d_p = 0.35$
- Polynomial/spectral terms: $d_p = 0.75 / g_j^2$
- Nyström kernel basis: $d_p = 0.75$
- Quantile hinge splines $\max(0, z_j - t)$: $d_p = 1.0$
- Pairwise interaction terms: $d_p = 1.25$

### 4.2 Multi-Scale Deterministic Nyström Kernel Features

**What is the Nyström approximation?** An exact kernel machine evaluates an $N \times N$ Gram matrix $K_{ij} = k(x_i, x_j)$ of pairwise similarities, requiring $O(N^2)$ memory and $O(N^3)$ solve time. The **Nyström method** selects $M \ll N$ representative landmark points $\{c_1, \dots, c_M\}$ and constructs an explicit $M$-dimensional feature map approximating $K \approx \Phi_{\text{nys}} \Phi_{\text{nys}}^\top$:

$$\Phi_{\text{nys}}(X) = K_{NM}\, K_{MM}^{-1/2},$$

where $(K_{NM})_{i,m} = k(x_i, c_m)$ and $(K_{MM})_{m,m'} = k(c_m, c_{m'})$. Computing $K_{MM}^{-1/2}$ via eigendecomposition with spectral truncation $\lambda_r \ge 5 \times 10^{-4}\lambda_{\max}$ costs $O(M^3)$ once and yields an $O(N M)$ explicit basis usable inside ordinary Ridge, IRLS, or MM solvers.

TabWeave selects landmarks via **deterministic farthest-point $k$-center clustering** (greedily picking the point farthest from already-chosen landmarks, ensuring geometric space coverage without random-sampling variance) in an ARD-weighted metric, and constructs up to three complementary multi-scale kernel blocks:

1. **Medium-scale Matérn-3/2 kernel** (bandwidth $0.8\,\sigma_{\text{bw}}$):
   $$k_{\text{Mat3/2}}(x, c) = \big(1 + \sqrt{3}\,d\big)\exp(-\sqrt{3}\,d), \qquad d = \frac{\|x - c\|_{W}}{0.8\,\sigma_{\text{bw}}}.$$
   Unlike an infinitely differentiable Gaussian kernel, Matérn-3/2 is once mean-square differentiable—capturing sharp but continuous tabular ridges without ringing artifacts.
2. **Coarse-scale RBF (Gaussian) kernel** (bandwidth $1.5\,\sigma_{\text{bw}}$):
   $$k_{\text{RBF}}(x, c) = \exp\!\left(-\frac{1}{2}\left(\frac{\|x - c\|_{W}}{1.5\,\sigma_{\text{bw}}}\right)^2\right),$$
   modeling broad global curvature across the feature space.
3. **Focused top-6 continuous subspace Matérn-3/2 kernel** (bandwidth $0.55\,\sigma_{\text{sub}}$, active only when $N \ge 16D$): isolates high-resolution smooth interactions among the six highest-relevance continuous features without dilution from noisy dimensions.

For $N \ge 8\,000$, distance matrices and $K_{NM} K_{MM}^{-1/2}$ projections execute in FP32 to double SIMD throughput and halve memory bandwidth.

### 4.3 Out-of-Fold Lean-vs-Nyström Gate

In high-dimensional low-$N$ or purely axis-aligned problems, kernel bases can add variance. For $N < 20\,000$, TabWeave fits **both** a *lean* basis (splines/hinges/pairs only) and the *Nyström-augmented* basis across the shared stratified folds, retaining the Nyström blocks **if and only if** out-of-fold loss improves by a relative margin $\tau$:

$$\mathcal{L}_{\text{OOF}}^{\text{kern}} < (1 - \tau)\,\mathcal{L}_{\text{OOF}}^{\text{lean}}, \qquad \tau = \begin{cases} 0.04 & N < 1\,500, \\ 0.025 & 1\,500 \le N < 20\,000. \end{cases}$$

### 4.4 Convex Solvers & 4D Orthogonal Summary Coordinates $\psi^{(0)}$

Regularization strength $\lambda$ is selected over a log-spaced grid via fold-exact cross-validation:
- **Regression:** Streaming $16\,384$-row block Gram accumulation $G_f = \Phi_f^\top \Phi_f$, forming out-of-fold normal equations $G_{-f} = G_{\text{tot}} - G_f$ in $O(P^2)$ per fold with batched multi-fold GEMMs.
- **Binary Classification:** Converged, Armijo-backtracked **Iteratively Reweighted Least Squares (IRLS)** with intercept-preserving temperature scaling $\tilde{\eta} = \eta_{\text{prior}} + \beta(\eta - \eta_{\text{prior}})$ ($\beta \in [0.1, 1.0]$ for $N < 2\,000$, $[0.1, 1.5]$ otherwise).
- **Multiclass Classification:** Safeguarded Nesterov-accelerated **Böhning Majorization-Minimization (MM)**—which replaces the coupled softmax Hessian with the uniform upper bound $\mathbf{B} = \tfrac{1}{2}(I_C - \tfrac{1}{C}\mathbf{1}\mathbf{1}^\top)$ (diagonal factor $\alpha_B = \tfrac{1}{2}(1 - 1/C)$), decoupling the $C$-class Newton step into a single factorizable $P \times P$ Cholesky system—optionally accelerated via stratified $16\,384$-row subsampled Hessians at large $N$.

Finally, `SmoothBase` constructs a 4-column orthonormal summary matrix $\psi^{(0)} \in \mathbb{R}^{N \times 4}$ from strictly out-of-fold `train_loo_eta` and the leading ARD-weighted principal directions of $z_{\text{soft}}$ (orthogonalized via Gram–Schmidt). These four smooth coordinates become the local linear basis inside Stage 2 tree leaves.

---

## 5. Stage 2: `SlopeTrees` (Tilted-Leaf GBDT with Fisher Splits)

Standard GBDTs fit a constant shift $\Delta b$ inside each leaf, requiring deep trees to approximate smooth linear responses. **Linear-leaf** (or *model*) trees instead predict an affine function $\Delta b + \Delta u^\top \psi(x)$ inside each leaf. However, naively fitting linear models *after* splitting on standard constant-leaf gain misses splits whose value comes from a *change in slope* (e.g., XOR or regime-switching surfaces). `SlopeTrees` evaluates the exact tilted-leaf gain **during split finding** using a closed-form Schur complement.

### 5.1 Tilted-Leaf Schur-Complement Split Gain

Let a candidate child node contain rows $i \in \mathcal{I}$ with first- and second-order loss derivatives $g_i = \partial \ell / \partial \eta_i$ and $h_i = \partial^2 \ell / \partial \eta_i^2$, and smooth 4D coordinates $\psi_i = (\psi_{i,1}, \dots, \psi_{i,4})^\top$. For each bin, a single streaming pass accumulates the sufficient statistics:

$$G = \sum_{i \in \mathcal{I}} g_i, \quad H = \sum_{i \in \mathcal{I}} h_i, \quad W_m = \sum_{i \in \mathcal{I}} h_i \psi_{i,m}, \quad S_m = \sum_{i \in \mathcal{I}} g_i \psi_{i,m}, \quad Q_m = \sum_{i \in \mathcal{I}} h_i \psi_{i,m}^2 \quad (m=1,\dots,4).$$

To ensure translation invariance and eliminate intercept–slope collinearity, statistics are centered around the parent node's Hessian-weighted mean $\mu_{p,m} = W_{p,m} / H_p$:

$$\tilde{W}_m = W_m - \mu_{p,m} H, \qquad \tilde{Q}_m = Q_m - 2\mu_{p,m} W_m + \mu_{p,m}^2 H.$$

The constant-leaf step is $\Delta b = -G / (H + \lambda_l)$. **What is the Schur complement?** Eliminating the intercept variable $\Delta b$ from the block $2 \times 2$ Hessian of $(\Delta b, \Delta u_m)$ produces an effective residual curvature $Q_{\text{schur},m}$ and residual gradient $\tilde{S}_m$ orthogonal to the constant shift:

$$\tilde{S}_m = (S_m - \mu_{p,m} G) + \Delta b\,\tilde{W}_m, \qquad Q_{\text{schur},m} = \max\!\left(0,\; \tilde{Q}_m - \frac{\tilde{W}_m^2}{H + \lambda_l}\right).$$

The node's quadratic score combines its constant reduction and diagonalized slope reduction:

$$\mathcal{J}(\mathcal{I}) = \frac{G^2}{H + \lambda_l} + \alpha_{\text{reg}} \sum_{m=1}^{4} \frac{\tilde{S}_m^2}{Q_{\text{schur},m} + \lambda_s},$$

and the gain of partitioning parent $\mathcal{P}$ into $(\mathcal{L}, \mathcal{R})$ is $\Delta \mathcal{J} = \mathcal{J}(\mathcal{L}) + \mathcal{J}(\mathcal{R}) - \mathcal{J}(\mathcal{P})$.

#### Curvature-Calibrated Noise Floor & Degrees-of-Freedom Guard
A split is accepted only if $\Delta \mathcal{J}$ exceeds a variance-calibrated penalty $\gamma_{\text{pen}}$ (and its slope contribution clears a degrees-of-freedom floor). Because binary/multiclass Hessians $h_i = p_i(1-p_i)$ vary over orders of magnitude across easy vs. uncertain examples, the average Hessian $\bar{h}$ can mis-scale the effective noise variance $\sigma^2$ under class imbalance. TabWeave calibrates curvature with the **geometric mean** of the arithmetic mean and the second-moment ratio:

$$h_{\text{ref}} = \sqrt{\bar{h} \cdot \max\!\left(\bar{h},\; \frac{\sum_i h_i^2}{\sum_i h_i}\right)},$$

using a DOF floor of $2.0\,\sigma^2$ (regression) or $1.0\,\sigma^2$ (classification) and $\gamma_{\text{pen}} = t_{\min}^2 \sigma^2$ (regression) or $0.55\,t_{\min}^2 \sigma^2$ (classification).

### 5.2 Joint $4 \times 4$ Leaf Finalization & James–Stein Shrinkage

Once a leaf is finalized, instead of relying on the diagonal split approximation, `SlopeTrees` forms the exact coupled $5 \times 5$ (intercept + 4 centered slopes) Hessian system and solves the $4 \times 4$ ridge-regularized slope system jointly via Cholesky, applies a trust-region clamp on $|\Delta u^\top (\psi_i - \mu_p)|$ to prevent extrapolation spikes on extreme test coordinates, and shrinks the 4D slope vector via **positive-part James–Stein shrinkage**:

$$\Delta u_{\text{JS}} = \max\!\left(0,\; 1 - \frac{c_{\text{JS}}\,\sigma^2}{\|\Delta u\|_{H_{\text{leaf}}}^2 + \epsilon}\right) \Delta u.$$

**What is James–Stein shrinkage?** In dimensions $d \ge 3$, shrinking a noisy parameter vector jointly toward zero strictly dominates the unshrunk maximum-likelihood estimator in expected squared error whenever signal-to-noise is finite. Inside leaves with small sample counts, it smoothly collapses weak tilted planes back to safe constant leaves.

### 5.3 Fisher 1D Target-Ordered Categorical Splits ($3 \le B_j \le 64$)

Evaluating all $2^{B_j - 1} - 1$ binary subsets of a discrete feature with $B_j$ categories is exponential. By **Fisher's (1958) optimal partitioning theorem**, for any convex scalar loss, the globally optimal binary partition of categories is always a contiguous prefix when categories are sorted by their regularized target statistics:

$$r_b = \frac{G_b}{H_b + \lambda_l + 15\bar{h}}, \qquad b \in \{0, \dots, B_j - 1\}.$$

TabWeave sorts non-empty bins by $r_b$, scans all $k - 1$ prefix splits in $O(k \log k)$, stores the resulting subset compactly as a single `uint64_t` bitmask (supporting up to 64 categories natively in branchless $O(1)$ inference), and deducts a complexity penalty $(0.8(k - 2) + 0.5\log_2 k)\,\sigma^2$ to guard against overfitting high-cardinality categorical partitions. Columns with $> 64$ integer categories use fold-local Fisher splits over `hi_card_slots`.

### 5.4 Dual-Stream Blending & Two-Stage Plateau Cooldown

`SlopeTrees` runs two complementary cross-fitted tree streams per dataset:
- **Residual stream:** Boosts starting from Stage 1's strictly OOF prediction $\tilde{\eta}^{(1)}$.
- **Direct stream:** Boosts starting from the constant global prior $\eta_{\text{prior}}$, protecting against cases where Stage 1's global smooth basis creates harmful residuals.

Scale-adaptive leaf and round budgets grow smoothly with $N$ (up to 80 leaves and 190 rounds for $N \ge 250\,000$). When out-of-fold validation loss plateaus, each stream triggers a **two-stage plateau cooldown**: learning rate drops by $0.35\times$ for up to 20 fine-grained rounds, with **deterministic rollback** of any rejected tail trees that fail to improve OOF loss (calibrated via TS-Refinement for classification).

The two streams and Stage 1 are combined via a 3-component, 5-fold CV **Box-QP** over `[SmoothBase, ResidualTrees, DirectTrees]`. Post-gating, only *retained* blend-weighted trees commit their split thresholds (`mark_split_knot`) and feature gain totals back to `DualFeatureGrid`, and deferred all-class leaf predictions $u_{\text{oob}} \in \mathbb{R}^{N \times C}$ plus root-mean-square fold disagreement $\sigma_{\text{tree}}(x)$ are extracted for Stage 3 and Stage 4.

---

## 6. Stage 3: Dual-Stream True TabM-mini (`ResidualMLP` & `DirectTabM`)

Tree ensembles—even with 4D leaf slopes—are inherently local axis-aligned partitioners. Stage 3 introduces a parameter-efficient tabular neural ensemble modeled on **TabM-mini** (Gorishniy et al., 2024), trained strictly per fold with two decoupled streams.

### 6.1 Numerical & Tree-Aware Feature Encodings

Raw standardized numbers are difficult for shallow MLPs to threshold sharply. Stage 3 concatenates five complementary input blocks:

1. Standardized soft-clipped coordinates $z_{\text{soft}}$ and explicit binary missingness indicators $m$.
2. Strictly OOF `DiscreteTargetEncoder` features.
3. **Tree-discovered split knots:** ReLU hinge indicators centered at the highest-gain split thresholds committed by Stage 2, transferring axis-aligned boundary knowledge directly into the neural input layer.
4. **Quantile Piecewise-Linear Encoding with Linear Bottleneck (`Q-PLE` + `PLE-LR`):** Each continuous feature $j$ is expanded into a thermometer-like piecewise-linear vector across its quantile bins using the grid's `(bin, frac)` pair (giving exact local resolution around dense modes), then immediately compressed via a per-feature learnable linear projection (`PLE-LR`) to prevent input width explosion.
5. **Multi-Scale Periodic Embeddings (`PLR`):** Learnable-frequency sinusoidal projections $[\sin(2\pi \omega_{j,r} z_j),\, \cos(2\pi \omega_{j,r} z_j)]$ capturing smooth high-frequency nonlinearities.

### 6.2 True TabM-mini Architecture with Rademacher Adapters

**What is TabM-mini?** Training $K$ independent neural networks multiplies memory and FLOPs by $K$. TabM-mini instead maintains a **single shared weight trunk** $(W_1, W_2)$ while giving each of $K$ parallel ensemble pathways ($K = 8$ for $N \le 30\,000$, $K = 4$ for larger $N$) its own lightweight multiplicative scaling vectors—**rank-1 Rademacher adapters** $r^{(k)}_{\text{in}}, r^{(k)}_2$, initialized deterministically in $\{-1, +1\}$:

$$h_1^{(k)} = \operatorname{SiLU}\!\Big(W_1\big(x_{\text{enc}} \odot r^{(k)}_{\text{in}}\big) + b_1^{(k)}\Big),$$

$$\tilde{h}_1^{(k)} = \operatorname{RMSNorm}\!\big(h_1^{(k)}\big), \qquad s_2^{(k)} = \operatorname{SiLU}\!\Big(W_2\big(\tilde{h}_1^{(k)} \odot r^{(k)}_2\big) + b_2^{(k)}\Big).$$

Each pathway produces its own output head $\delta^{(k)}(x) = W_{\text{out}}^{(k)} h_2^{(k)} + b_{\text{out}}^{(k)}$ and is trained under an **independent per-pathway loss** (never averaging logits before the loss):

$$\mathcal{L}_{\text{TabM}} = \frac{1}{K} \sum_{k=1}^{K} \ell\!\left(y_i,\; \eta_{\text{base}, i} + \delta^{(k)}(x_i)\right).$$

Training pathways independently prevents gradient collapse and forces genuinely diverse sub-networks, while inference averages their predictions $\bar{\delta}(x) = \tfrac{1}{K}\sum_k \delta^{(k)}(x)$ and exposes their **epistemic disagreement**:

$$\sigma_{\text{nn}}(x) = \sqrt{\frac{1}{K} \sum_{k=1}^{K} \big\|\delta^{(k)}(x) - \bar{\delta}(x)\big\|_2^2}.$$

Optimization uses scale-corrected **AdamW** weight decay, deterministic counter-based dropout, optional **Pseudo-Huber** loss $\delta_H^2(\sqrt{1 + (r/\delta_H)^2} - 1)$ for heavy-tailed regression, and **2-cycle cosine Stochastic Weight Averaging (`SWA-2`)** to flatten local minima.

### 6.3 Why Two Streams? `ResidualMLP` (FiLM-Conditioned) vs. `DirectTabM` (Prior-Anchored)

Stage 3 fits two structurally distinct TabM-mini models in parallel:

1. **`ResidualMLP` (Tree-Conditioned Residual Stream):**
   - **Starting baseline:** $\eta_{\text{base}} = \tilde{\eta}^{(2)}_{\text{aligned}}$ (the cross-fitted Stage 1 + Stage 2 prediction, scale-aligned via OOF TS-Refinement for classification).
   - **FiLM Conditioning (`use_film = true`):** **Feature-wise Linear Modulation (FiLM)** projects the Stage 2 tree context vector $c_{\text{tree}} = (u_{\text{oob}}, \Delta\eta_{\text{tree}}, \sigma_{\text{tree}})$ through a lightweight affine head into channel-wise scale and shift vectors $(\gamma_{\text{ctx}}, \beta_{\text{ctx}})$, modulating the second hidden representation before the residual skip connection:
     $$h_2^{(k)} = s_2^{(k)} \odot \big(1 + \gamma_{\text{ctx}}\big) + \beta_{\text{ctx}} + 0.5\, h_1^{(k)}.$$
     This enables `ResidualMLP` to apply different smooth corrections in different tree regimes (e.g., relying heavily on neural smoothing where $\sigma_{\text{tree}}$ is high).
2. **`DirectTabM` (Unconditioned Direct Stream):**
   - **Starting baseline:** $\eta_{\text{base}} = \eta_{\text{prior}}$ (the constant dataset mean or class log-prior), with `use_film = false` ($h_2^{(k)} = s_2^{(k)} + 0.5\, h_1^{(k)}$).
   - **Motivation:** When the underlying data-generating process is globally smooth or oblique (e.g., neural/manifold-dominated datasets like `satellite` or `sonar`), `SlopeTrees` introduces staircase residuals that can obscure smooth gradients. Starting directly from $\eta_{\text{prior}}$ without tree conditioning gives `DirectTabM` an uncorrupted optimization landscape.

Within Stage 3, a 1D cross-validated **paired-$t$ OOF gate** ($t > 1.28$) checks whether blending `DirectTabM` into `ResidualMLP` significantly improves fold-level generalization.

### 6.4 All-Class Regularized PLS/CCA Latent Coordinates $\psi_{\text{nn}}$

From the hidden representations of the active neural trunk, TabWeave extracts low-dimensional supervised latent coordinates $\psi_{\text{nn}}$ via **regularized Partial Least Squares / Canonical Correlation Analysis (PLS/CCA)** against all target channels (capturing cross-class shared directions in multiclass tasks), and Gram–Schmidt orthogonalizes $\psi_{\text{nn}}$ against $\psi^{(0)}$ so Stage 4 receives strictly novel neural manifold directions rather than redundant copies of Stage 1.

---

## 7. Stage 4: `ObliviousTable`, `RefineTrees`, `FinalBlend` & `TS-Refinement`

### 7.1 Parallel Symmetric Decision Tables (`ObliviousTable`)

**What is an oblivious (symmetric) decision tree?** Unlike standard depth-wise or leaf-wise trees where every branch splits on a different feature, an oblivious tree of depth $d \in \{4, 5, 6\}$ uses the **exact same `(feature, threshold)` pair across all $2^\ell$ nodes at level $\ell$**. Consequently:
- Every tree acts as a compact $2^d$-entry lookup table indexed by a $d$-bit binary code, providing strong structural regularization against memorizing isolated outlier paths.
- Because all $2^\ell$ nodes evaluate the same split, histograms are updated simultaneously and inference is branchless and cache-friendly.

TabWeave trains `ObliviousTable` in parallel starting from Stage 1's $\tilde{\eta}^{(1)}$, supporting Fisher 1D categorical splits ($3 \le B_j \le 64$) and applying **tiny-leaf adaptive $L_2$ shrinkage**:

$$\lambda_{\text{leaf}} = \lambda_l \cdot \frac{n_{\min}}{\max(1, n_{\text{leaf}})},$$

which aggressively dampens sparse cells in the $2^d$ Cartesian grid without penalizing well-populated cells.

### 7.2 Latent-Space `RefineTrees`

`RefineTrees` fits shallow (depth 3–4) residual trees on a zero-copy `bins_only` hybrid grid combining:
- The **top-12 raw features** ranked by Stage 2 gain, and
- The **cross-stage latent and uncertainty signals**: $(\psi^{(0)},\, \psi_{\text{nn}},\, u_{\text{oob}},\, \sigma_{\text{tree}},\, \sigma_{\text{nn,res}},\, \sigma_{\text{nn,dir}})$.

This allows shallow trees to discover high-order interactions between raw features and learned neural/smooth representations (e.g., splitting along an oblique neural coordinate $\psi_{\text{nn}}$ or correcting predictions specifically where tree and neural uncertainties diverge).

### 7.3 8-Parameter Box-QP `FinalBlend` & Uncertainty Gating

Let $\eta^{(1)}$ be Stage 1's prediction, $\Delta_{\text{leaf}} = \eta^{(2)}_{\text{aligned}} - \eta^{(1)}$, $\Delta_{\text{res}}$ be `ResidualMLP`'s delta, $\Delta_{\text{dir}} = (\eta_{\text{prior}} + \delta_{\text{dir}}) - \eta^{(2)}_{\text{aligned}}$ be `DirectTabM`'s relative correction, $\Delta_{\text{obv}} = (\eta^{(1)} + \delta_{\text{obv}}) - \eta^{(2)}_{\text{aligned}}$ be `ObliviousTable`'s relative correction, and $\Delta_{\text{w2}}$ be `RefineTrees`'s delta.

TabWeave consolidates all pillars into a single additive logit/margin prediction:

$$\hat{\eta}(x) = w_0 \eta^{(1)} + w_1 \Delta_{\text{leaf}} + w_2 \Delta_{\text{res}} + w_3 \Delta_{\text{dir}} + w_4 \Delta_{\text{obv}} + w_5 \Delta_{\text{w2}} + w_{\text{gate}}\, u_{\text{gate}}\!\big(\sigma_{\text{tree}}(x)\big)\,\Delta_{\text{nn}}^{\star}(x) + b_{\text{cons}},$$

where $u_{\text{gate}}(\sigma_{\text{tree}})$ is a bounded, monotone function of Stage 2 fold disagreement and $\Delta_{\text{nn}}^{\star} \in \{\Delta_{\text{res}}, \Delta_{\text{dir}}\}$ is the winning neural stream. Intuitively, the `UncertaintyGate` term lets the blend dynamically lean more heavily on the neural pillar on test rows where the tree folds disagree.

The 8 parameters $(w_0, \dots, w_5, w_{\text{gate}}, b_{\text{cons}})$ are fitted exclusively on out-of-fold predictions using a **5-fold cross-validated Projected Gauss–Seidel Box-Constrained Quadratic Program (Box-QP)** with ridge shrinkage toward the identity prior, enforcing non-negativity and upper bounds on pillar weights. Any pillar assigned $|w_k| \le 10^{-12}$ is pruned completely at inference—skipping its computation and any exclusive upstream features (`u_leaf`, `psi_nn`, `sig_res`, `sig_dir`).

### 7.4 `TS-Refinement` & Final Temperature Calibration

Classification log-loss is sensitive to slight logit overconfidence accumulated across cross-fitting stages. Both during per-stage OOF early stopping / model selection and as a final post-blend calibration step, TabWeave solves a 1D safeguarded Newton–bisection problem for inverse temperature $\beta \in [0.1, 100]$ minimizing **Laplace-smoothed cross-entropy** ($\alpha = 1.0$):

$$\min_{\beta \in [0.1, 100]} \sum_{i=1}^{N} \ell_{\text{CE}}\!\big(\tilde{y}_i,\; \beta\,\hat{\eta}_i\big),$$

where binary targets are lightly smoothed to prevent infinite-logit blowup on near-separable datasets (such as `shuttle`):

$$\tilde{y}_i = \begin{cases} \dfrac{N_1 + \alpha}{N_1 + 2\alpha} & y_i = 1, \\[6pt] \dfrac{\alpha}{N_0 + 2\alpha} & y_i = 0, \end{cases}$$

followed by a final OOF scalar temperature `temp_scale` $\in [0.1, 10.0]$ applied at inference prior to the sigmoid/softmax link.

---

## 8. Systems Engineering, Complexity & Exact Determinism

TabWeave is implemented as a header-only C++20/Eigen core with zero external ML dependencies, bound natively to R (`Rcpp`) and Python (`pybind11`):

- **Parallel Floyd Minority-Drop Subsampling:** When subsampling rows per tree round, TabWeave uses deterministic Floyd sampling into a compact bitset, keeping memory $O(N/8)$ bytes and iteration cache-linear.
- **Row-Tiled SIMD Histograms:** Tree histogram accumulation tiles rows into L1-resident blocks over cache-aligned accumulators (`128 B` `SlopeBinAcc` for tilted leaves; `24 B` `PlainBinAcc` for plain/oblivious trees), using parent-minus-smaller-child subtraction to halve scan volume.
- **`(stream, class)`-Grouped Parallel Scoring & Fused `W1_eff` GEMM:** Multiclass tree evaluation groups work by `(stream, class)` for balanced OpenMP utilization; neural inference fuses per-pathway Rademacher input adapters directly into effective weight matrices (`W1_eff`) to execute dense BLAS/Eigen GEMMs.
- **Bounded-Memory Chunked Inference (`< 80 MB`):** For large test sets ($N_{\text{test}} > 32\,768$), `predict_raw_logits` streams `32,768`-row chunks through `grid_spec.encode_chunk`, capping peak prediction memory independently of $N_{\text{test}}$.
- **Exact Bitwise Determinism:** Every RNG stream (row subsampling, feature subsampling, neural dropout, weight initialization) uses stateless counter-based hashing keyed by `(seed, stage, fold, step, index)`, and all floating-point reductions follow deterministic block ordering. Automated CI verifies exact invariance across thread counts:

$$\max_{i} \big|\hat{y}_{1\text{-thread}}(x_i) - \hat{y}_{8\text{-thread}}(x_i)\big| = 0.000 \times 10^{0}.$$

---

## 9. Empirical Evaluation

### 9.1 16-Dataset 5-Fold Cross-Validation Suite

All methods are evaluated on identical stratified (classification) or quantile-stratified (regression) 5-fold splits across 16 public/synthetic benchmarks spanning $N \in [208, 58\,000]$ and $D \in [8, 69]$ (full tables in [BENCHMARKS.md](file:///Users/tano/git/XGMLP/BENCHMARKS.md)).

#### Aggregate Rank Summary (Head-to-Head Final Models; Lower Rank = Better)

| Model | All-16 Primary Rank | All-16 Secondary Rank | All-16 First-Place Wins | Large-Tier ($N \ge 4.5\text{k}$) Primary Rank | Large-Tier Wins |
|---|---:|---:|---:|---:|---:|
| **`TabWeave_v0.5`** | **1.38** | **1.44** | **12 / 16** | **1.62** | **5 / 8** |
| `XGBoost` | 3.25 | 3.81 | 1 / 16 | 2.75 | 1 / 8 |
| `LightGBM` | 3.31 | 3.19 | 1 / 16 | 2.62 | 1 / 8 |
| `TabM` | 3.50 | 3.81 | 2 / 16 | 3.62 | 1 / 8 |
| `RealMLP` | 4.62 | 4.50 | 0 / 16 | 4.88 | 0 / 8 |
| `Ranger` | 4.94 | 4.25 | 0 / 16 | 5.50 | 0 / 8 |

#### Selected Head-to-Head Results (Primary Metric; Lower = Better)

| Dataset | $N$ | $D$ | Task (Metric) | XGBoost | LightGBM | TabM | RealMLP | `TabWeave_v0.5` |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| `diamonds` | 53,940 | 26 | Reg (RMSE) | 544.66 | 539.43 | 553.30 | 552.67 | **524.34** |
| `california_housing` | 20,640 | 13 | Reg (RMSE) | 45,734.4 | 44,868.0 | 46,406.7 | 49,882.5 | **44,591.2** |
| `letter_vowels` | 20,000 | 16 | Bin (LogLoss) | 0.0576 | 0.0396 | 0.0419 | 0.0803 | **0.0385** |
| `txhousing` | 8,034 | 53 | Reg (RMSE) | 0.0283 | 0.0280 | 0.0401 | 0.0354 | **0.0249** |
| `satellite` | 6,435 | 36 | Multi (LogLoss) | 0.2296 | 0.2337 | 0.2219 | 0.2862 | **0.2092** |
| `regime_xor_switch` | 3,000 | 16 | Reg (RMSE) | 0.8321 | 0.7957 | 0.4487 | 0.4058 | **0.3830** |
| `friedman1_noisy` | 2,500 | 30 | Reg (RMSE) | 2.0772 | 2.0801 | 2.1159 | 2.0603 | **1.9117** |
| `german_credit` | 1,000 | 69 | Bin (LogLoss) | 0.4932 | 0.4965 | 0.4968 | 0.5204 | **0.4921** |
| `vehicle` | 846 | 18 | Multi (LogLoss) | 0.5003 | 0.5177 | 0.4143 | 0.4840 | **0.3795** |
| `ionosphere` | 351 | 34 | Bin (LogLoss) | 0.2183 | 0.1935 | 0.1862 | 0.2263 | **0.1693** |

### 9.2 Stage-by-Stage Ablation Insights (`v0.1` $\to$ `v0.5`)

Comparing the five built-in ablation presets isolates each architectural contribution:
- **`v0.1` (`SmoothBase` alone):** Already outperforms all tree and neural baselines on smooth small-$N$ manifolds (`vehicle`: 0.3940 vs. TabM 0.4143; `ionosphere`: 0.1694 vs. TabM 0.1862; `friedman1_noisy`: 2.0415 vs. RealMLP 2.0603).
- **`v0.2` $\to$ `v0.3` (Plain Trees $\to$ `SlopeTrees`):** Tilted Schur-complement leaves cut error sharply on diagonal/regime-switching surfaces (`regime_xor_switch`: 0.5685 $\to$ 0.3874; `letter_vowels`: 0.0429 $\to$ 0.0386; `diamonds`: 533.29 $\to$ 527.27; `friedman1_noisy`: 1.9674 $\to$ 1.9126).
- **`v0.3` $\to$ `v0.4` (+ Dual-Stream TabM-mini):** Adds clear gains on smooth/multiclass geometry (`satellite`: 0.2127 $\to$ 0.2092; `regime_xor_switch`: 0.3874 $\to$ 0.3839; `letter_vowels`: 0.0386 $\to$ 0.0385) while staying neutral via OOF gating where trees already saturate.
- **`v0.4` $\to$ `v0.5` (+ `ObliviousTable`, `RefineTrees`, Box-QP `FinalBlend`):** Delivers the strongest large-scale improvements (`diamonds`: 527.28 $\to$ **524.34**; `flchain`: 0.4234 $\to$ **0.4219**, AUC **0.8429**) by combining symmetric tables, latent interaction refinement, and uncertainty-gated blending.

### 9.3 Large-Scale Throughput Benchmark ($N \approx 700\,000$, 12 CPU Threads)

Measured on Apple Silicon (12 OpenMP threads, single fit + test prediction):

| Benchmark | $N_{\text{train}}$ | $N_{\text{test}}$ | $D$ | `SmoothBase` | Total Fit | Predict | Test LogLoss | Test ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Kaggle Playground `s6e8` | 553,095 | 138,274 | 12 | 1.681 s | **24.994 s** | 0.919 s | 0.21803 | 0.96446 |
| Kaggle Playground `s6e11` (1.8% pos) | 559,968 | 139,992 | 24 | 1.492 s | **18.014 s** | 0.416 s | 0.04553 | 0.94906 |

---

## 10. Concise Technical Glossary & Method Reference

| Named Method | Definition & Role in TabWeave |
|---|---|
| **ARD (Automatic Relevance Determination)** | Per-feature empirical-Bayes prior precision scaling that shrinks noisy features harder than informative ones; damped by $(N-12D)/(N+12D)$ in `SmoothBase`. |
| **Nyström Approximation** | Low-rank kernel feature map $K_{NM} K_{MM}^{-1/2}$ built from $M \ll N$ landmarks, reducing exact kernel regression from $O(N^3)$ to $O(N M^2)$. |
| **Matérn-3/2 & RBF Kernels** | Positive-definite radial similarity functions; Matérn-3/2 models once-differentiable sharp ridges while coarse RBF captures smooth global curvature. |
| **Farthest-Point $k$-Center** | Deterministic greedy landmark selection maximizing minimum distance to chosen centers for uniform geometric coverage. |
| **Böhning Majorization-Minimization (MM)** | Surrogate optimization replacing the coupled multiclass softmax Hessian with a constant upper bound $\frac{1}{2}(I_C - \frac{1}{C}\mathbf{1}\mathbf{1}^\top)$, decoupling $C$-class Newton steps. |
| **Schur Complement** | Block-matrix elimination of the leaf intercept $\Delta b$ from the joint intercept–slope Hessian, giving exact orthogonal slope gain during tree split search. |
| **James–Stein Shrinkage** | Joint shrinkage of a $\ge 3$-dimensional parameter vector toward zero, improving MSE over unshrunk OLS inside finite-sample tilted leaves. |
| **Fisher 1D Categorical Ordering** | Optimal binary partitioning of $k$ unordered categories in $O(k \log k)$ by sorting categories on regularized target statistics and scanning prefixes. |
| **TabM-mini & Rademacher Adapters** | Parameter-efficient neural ensemble sharing trunk weights across $K$ pathways differentiated by rank-1 multiplicative vectors initialized in $\{-1, +1\}$, trained with independent pathway losses. |
| **Q-PLE / PLE-LR & PLR** | Quantile Piecewise-Linear Encoding (compressed per feature via linear bottleneck `PLE-LR`) and Periodic Linear Representations (`[sin, cos]`), giving MLPs sharp local and smooth high-frequency expressivity. |
| **FiLM (Feature-wise Linear Modulation)** | Conditioning neural activations via affine modulation $s \odot (1 + \gamma) + \beta$ driven by an auxiliary context vector (Stage 2 tree outputs and uncertainty). |
| **Oblivious (Symmetric) Decision Tree** | Depth-$d$ tree sharing one `(feature, threshold)` split across every node at depth $\ell$, acting as a regularized $2^d$-cell decision table. |
| **Box-QP (Projected Gauss–Seidel)** | Convex quadratic program subject to box constraints $l_k \le w_k \le u_k$, used for leak-free out-of-fold ensemble consolidation and zero-weight pruning. |
| **TS-Refinement** | Safeguarded 1D Newton–bisection optimizing inverse temperature $\beta$ on Laplace-smoothed cross-entropy for calibrated OOF model selection and probability output. |

---

### Implementation Reference
- Quantized grid & OOF target encoding: [quantized_grid.hpp](file:///Users/tano/git/XGMLP/include/tabweave/quantized_grid.hpp)
- Stage 1 `SmoothBase` & Nyström kernels: [spectral_anchor.hpp](file:///Users/tano/git/XGMLP/include/tabweave/spectral_anchor.hpp)
- Stage 2 `SlopeTrees` & Stage 4 `ObliviousTable`: [regime_trees.hpp](file:///Users/tano/git/XGMLP/include/tabweave/regime_trees.hpp)
- Stage 3 Dual-Stream TabM-mini (`ResidualMLP` & `DirectTabM`): [modulated_trunk.hpp](file:///Users/tano/git/XGMLP/include/tabweave/modulated_trunk.hpp)
- Orchestrator, `RefineTrees`, `FinalBlend` & chunked inference: [tabweave_model.hpp](file:///Users/tano/git/XGMLP/include/tabweave/tabweave_model.hpp)
- Math primitives, Box-QP & `TS-Refinement`: [math_primitives.hpp](file:///Users/tano/git/XGMLP/include/tabweave/math_primitives.hpp)
- Full 16-dataset benchmark tables: [BENCHMARKS.md](file:///Users/tano/git/XGMLP/BENCHMARKS.md)
