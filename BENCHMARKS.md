# TabWeave Literature Benchmarks & Model Progression (5-Fold CV)

Generated: 2026-11-25 09:27:10

All models are evaluated on identical stratified/quantile-stratified 5-fold cross-validation splits across 16 benchmark datasets (`8` larger datasets with $N \in [4\,601, 58\,000]$ and `8` classic/synthetic datasets with $N \in [208, 3\,000]$).

Baselines include gradient boosted trees (`XGBoost`, `LightGBM`), random forests (`Ranger`), and modern tabular neural networks (`RealMLP` and `TabM` via `evoFE`). `TabWeave` classification runs use TS-Refinement for out-of-fold early stopping, model selection, and final temperature calibration.

## Ablation Presets (Step-by-Step Progression)
- `TabWeave_v0.1`: Smooth baseline only (`SmoothBase`: cross-validated Ridge / logistic regression over splines, hinges, waves, and feature pairs).
- `TabWeave_v0.2`: `v0.1` + plain histogram gradient boosted trees (constant leaf values, used as a clean baseline against `v0.3`).
- `TabWeave_v0.3`: `v0.1` + slope-aware decision trees (`SlopeTrees`, tilted linear leaves + automatic residual vs. direct tree blend).
- `TabWeave_v0.4`: `v0.3` + cross-fitted residual neural network (`ResidualMLP` with quantile bin encodings and tree context modulation).
- `TabWeave_v0.5`: Full `TabWeave` (`v0.4` + shallow symmetric refinement tables, neural-context residual trees, and out-of-fold ensemble blending + TS-Refinement calibration).

## Large-Scale Dataset Head-to-Head Comparison (N >= 4,500)

### Primary Metric (lower is better — RMSE / LogLoss / MultiLogLoss)

| Dataset | N | D | Task | Metric | XGBoost | LightGBM | Ranger | RealMLP | TabM | TabWeave_v0.5 |
|---|---:|---:|---|---|---:|---:|---:|---:|---:|---:|
| shuttle | 58000 | 9 | binary | LogLoss | **0.0003** | 0.0004 | 0.0005 | 0.0481 | 0.0010 | 0.0004 |
| diamonds | 53940 | 26 | regression | RMSE | 544.6561 | 539.4291 | 572.9627 | 552.6707 | 553.2950 | **525.6355** |
| california_housing | 20640 | 13 | regression | RMSE | 45734.4186 | **44868.0233** | 51180.8582 | 49882.5445 | 46406.6584 | 44958.1387 |
| letter_vowels | 20000 | 16 | binary | LogLoss | 0.0576 | **0.0396** | 0.0908 | 0.0803 | 0.0419 | 0.0422 |
| txhousing | 8034 | 53 | regression | RMSE | 0.0283 | 0.0280 | 0.0630 | 0.0354 | 0.0401 | **0.0264** |
| flchain | 7874 | 8 | binary | LogLoss | 0.4205 | 0.4231 | 0.4345 | 0.4217 | 0.4193 | **0.4155** |
| satellite | 6435 | 36 | multiclass | MultiLogLoss | 0.2296 | 0.2337 | 0.2635 | 0.2862 | 0.2219 | **0.2011** |
| spam | 4601 | 57 | binary | LogLoss | 0.1290 | **0.1225** | 0.1593 | 0.1707 | 0.1347 | 0.1242 |

### Secondary Metric (higher is better — R2 / ROC-AUC / Accuracy)

| Dataset | N | D | Task | Metric | XGBoost | LightGBM | Ranger | RealMLP | TabM | TabWeave_v0.5 |
|---|---:|---:|---|---|---:|---:|---:|---:|---:|---:|
| shuttle | 58000 | 9 | binary | AUC | 1.0000 | 1.0000 | **1.0000** | 1.0000 | 1.0000 | 1.0000 |
| diamonds | 53940 | 26 | regression | R2 | 0.9814 | 0.9817 | 0.9794 | 0.9808 | 0.9808 | **0.9826** |
| california_housing | 20640 | 13 | regression | R2 | 0.8429 | **0.8488** | 0.8033 | 0.8131 | 0.8383 | 0.8482 |
| letter_vowels | 20000 | 16 | binary | AUC | 0.9968 | **0.9983** | 0.9976 | 0.9970 | 0.9980 | 0.9977 |
| txhousing | 8034 | 53 | regression | R2 | 0.9974 | 0.9975 | 0.9872 | 0.9959 | 0.9948 | **0.9977** |
| flchain | 7874 | 8 | binary | AUC | 0.8385 | 0.8356 | 0.8265 | 0.8381 | 0.8399 | **0.8422** |
| satellite | 6435 | 36 | multiclass | Accuracy | 0.9144 | 0.9150 | 0.9128 | 0.9186 | 0.9136 | **0.9228** |
| spam | 4601 | 57 | binary | AUC | 0.9879 | **0.9891** | 0.9865 | 0.9780 | 0.9881 | 0.9889 |

## Average Rank Summary (Head-to-Head Final Models, Lower Rank = Better)

| Model | All-16 Primary Rank | All-16 Secondary Rank | All-16 Wins | Large-Tier Primary Rank | Large-Tier Wins |
|---|---:|---:|---:|---:|---:|
| TabWeave_v0.5 | 1.69 | 1.81 | 9 | 1.62 | 4 |
| LightGBM | 3.12 | 3.12 | 3 | 2.38 | 3 |
| XGBoost | 3.25 | 3.69 | 2 | 2.88 | 1 |
| TabM | 3.44 | 3.69 | 2 | 3.62 | 0 |
| RealMLP | 4.69 | 4.50 | 0 | 5.00 | 0 |
| Ranger | 4.81 | 4.19 | 0 | 5.50 | 0 |

## Complete 16-Dataset Primary Metrics & Ablation Evolution (lower is better)

| Dataset | N | D | Task | Metric | XGBoost | LightGBM | Ranger | RealMLP | TabM | TabWeave_v0.1 | TabWeave_v0.2 | TabWeave_v0.3 | TabWeave_v0.4 | TabWeave_v0.5 |
|---|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| shuttle | 58000 | 9 | binary | LogLoss | 0.0003 | 0.0004 | 0.0005 | 0.0481 | 0.0010 | 0.0127 | **0.0002** | 0.0004 | 0.0003 | 0.0004 |
| diamonds | 53940 | 26 | regression | RMSE | 544.6561 | 539.4291 | 572.9627 | 552.6707 | 553.2950 | 701.0947 | 541.8870 | 529.0567 | 526.6823 | **525.6355** |
| california_housing | 20640 | 13 | regression | RMSE | 45734.4186 | **44868.0233** | 51180.8582 | 49882.5445 | 46406.6584 | 56862.8999 | 45537.2008 | 45010.8995 | 45007.3221 | 44958.1387 |
| letter_vowels | 20000 | 16 | binary | LogLoss | 0.0576 | **0.0396** | 0.0908 | 0.0803 | 0.0419 | 0.1635 | 0.0493 | 0.0428 | 0.0426 | 0.0422 |
| txhousing | 8034 | 53 | regression | RMSE | 0.0283 | 0.0280 | 0.0630 | 0.0354 | 0.0401 | 0.0345 | 0.0271 | 0.0269 | 0.0264 | **0.0264** |
| flchain | 7874 | 8 | binary | LogLoss | 0.4205 | 0.4231 | 0.4345 | 0.4217 | 0.4193 | 0.4156 | 0.4155 | 0.4155 | 0.4155 | **0.4155** |
| satellite | 6435 | 36 | multiclass | MultiLogLoss | 0.2296 | 0.2337 | 0.2635 | 0.2862 | 0.2219 | 0.2713 | 0.2073 | 0.2042 | **0.2009** | 0.2011 |
| spam | 4601 | 57 | binary | LogLoss | 0.1290 | **0.1225** | 0.1593 | 0.1707 | 0.1347 | 0.1586 | 0.1274 | 0.1244 | 0.1244 | 0.1242 |
| regime_xor_switch | 3000 | 16 | regression | RMSE | 0.8321 | 0.7957 | 1.7337 | 0.4058 | 0.4487 | 0.9936 | 0.6495 | 0.4183 | 0.4039 | **0.4032** |
| friedman1_noisy | 2500 | 30 | regression | RMSE | 2.0772 | 2.0801 | 2.9603 | 2.0603 | 2.1159 | 1.9440 | 1.9119 | 1.9075 | 1.9075 | **1.9067** |
| german_credit | 1000 | 69 | binary | LogLoss | 0.4932 | 0.4965 | 0.4944 | 0.5204 | 0.4968 | 0.4971 | **0.4874** | 0.4963 | 0.4963 | 0.4958 |
| vehicle | 846 | 18 | multiclass | MultiLogLoss | 0.5003 | 0.5177 | 0.5252 | 0.4840 | 0.4143 | 0.3779 | 0.3625 | 0.3552 | 0.3552 | **0.3550** |
| boston_housing | 506 | 13 | regression | RMSE | 3.3365 | 3.4942 | 3.3156 | 3.7658 | 3.8295 | 3.5463 | 3.2761 | **3.1447** | 3.1447 | 3.1448 |
| ozone | 361 | 59 | regression | RMSE | 4.4120 | 4.3193 | 4.0540 | 4.7280 | 4.2203 | 3.9437 | 3.8500 | 3.8207 | 3.8207 | **3.8183** |
| ionosphere | 351 | 34 | binary | LogLoss | 0.2183 | 0.1935 | 0.2049 | 0.2263 | **0.1862** | 0.2375 | 0.2022 | 0.2170 | 0.2170 | 0.2163 |
| sonar | 208 | 60 | binary | LogLoss | 0.3781 | 0.4020 | 0.4202 | 0.4149 | **0.2910** | 0.4491 | 0.3370 | 0.3244 | 0.3244 | 0.3246 |

## Complete 16-Dataset Secondary Metrics & Ablation Evolution (higher is better)

| Dataset | N | D | Task | Metric | XGBoost | LightGBM | Ranger | RealMLP | TabM | TabWeave_v0.1 | TabWeave_v0.2 | TabWeave_v0.3 | TabWeave_v0.4 | TabWeave_v0.5 |
|---|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| shuttle | 58000 | 9 | binary | AUC | 1.0000 | 1.0000 | **1.0000** | 1.0000 | 1.0000 | 0.9990 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| diamonds | 53940 | 26 | regression | R2 | 0.9814 | 0.9817 | 0.9794 | 0.9808 | 0.9808 | 0.9691 | 0.9815 | 0.9824 | 0.9826 | **0.9826** |
| california_housing | 20640 | 13 | regression | R2 | 0.8429 | **0.8488** | 0.8033 | 0.8131 | 0.8383 | 0.7572 | 0.8443 | 0.8478 | 0.8479 | 0.8482 |
| letter_vowels | 20000 | 16 | binary | AUC | 0.9968 | **0.9983** | 0.9976 | 0.9970 | 0.9980 | 0.9673 | 0.9970 | 0.9976 | 0.9977 | 0.9977 |
| txhousing | 8034 | 53 | regression | R2 | 0.9974 | 0.9975 | 0.9872 | 0.9959 | 0.9948 | 0.9961 | 0.9976 | 0.9977 | 0.9977 | **0.9977** |
| flchain | 7874 | 8 | binary | AUC | 0.8385 | 0.8356 | 0.8265 | 0.8381 | 0.8399 | 0.8421 | 0.8421 | 0.8422 | 0.8422 | **0.8422** |
| satellite | 6435 | 36 | multiclass | Accuracy | 0.9144 | 0.9150 | 0.9128 | 0.9186 | 0.9136 | 0.9015 | 0.9226 | **0.9242** | 0.9239 | 0.9228 |
| spam | 4601 | 57 | binary | AUC | 0.9879 | **0.9891** | 0.9865 | 0.9780 | 0.9881 | 0.9834 | 0.9885 | 0.9889 | 0.9889 | 0.9889 |
| regime_xor_switch | 3000 | 16 | regression | R2 | 0.8784 | 0.8888 | 0.4723 | 0.9711 | 0.9646 | 0.8267 | 0.9259 | 0.9693 | 0.9714 | **0.9715** |
| friedman1_noisy | 2500 | 30 | regression | R2 | 0.8244 | 0.8239 | 0.6434 | 0.8273 | 0.8178 | 0.8462 | 0.8513 | 0.8519 | 0.8519 | **0.8521** |
| german_credit | 1000 | 69 | binary | AUC | 0.7895 | 0.7872 | 0.7967 | 0.7674 | 0.7849 | 0.7892 | **0.7969** | 0.7885 | 0.7885 | 0.7884 |
| vehicle | 846 | 18 | multiclass | Accuracy | 0.7624 | 0.7719 | 0.7577 | 0.7884 | 0.7896 | **0.8333** | 0.8310 | 0.8286 | 0.8286 | 0.8286 |
| boston_housing | 506 | 13 | regression | R2 | 0.8681 | 0.8554 | 0.8698 | 0.8320 | 0.8263 | 0.8510 | 0.8729 | **0.8829** | 0.8829 | 0.8828 |
| ozone | 361 | 59 | regression | R2 | 0.6885 | 0.7014 | 0.7370 | 0.6423 | 0.7150 | 0.7511 | 0.7628 | 0.7664 | 0.7664 | **0.7667** |
| ionosphere | 351 | 34 | binary | AUC | 0.9653 | 0.9732 | **0.9756** | 0.9570 | 0.9722 | 0.9568 | 0.9655 | 0.9641 | 0.9641 | 0.9647 |
| sonar | 208 | 60 | binary | AUC | 0.9126 | 0.9043 | 0.9319 | 0.8917 | **0.9479** | 0.8716 | 0.9289 | 0.9353 | 0.9353 | 0.9353 |

## Wall-Clock Time (5-Fold Total Seconds)

| Dataset | N | D | XGBoost | LightGBM | Ranger | RealMLP | TabM | TabWeave_v0.1 | TabWeave_v0.2 | TabWeave_v0.3 | TabWeave_v0.4 | TabWeave_v0.5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| shuttle | 58000 | 9 | 1.78s | 5.24s | 2.31s | 6.37s | 16.66s | 4.02s | 13.49s | 15.43s | 28.72s | 29.73s |
| diamonds | 53940 | 26 | 3.00s | 6.45s | 9.73s | 10.46s | 15.96s | 0.45s | 14.33s | 15.42s | 27.88s | 28.92s |
| california_housing | 20640 | 13 | 4.80s | 17.56s | 5.32s | 4.54s | 8.38s | 0.15s | 7.62s | 12.52s | 17.86s | 18.48s |
| letter_vowels | 20000 | 16 | 3.75s | 13.63s | 2.49s | 4.08s | 8.16s | 2.80s | 10.83s | 14.93s | 22.55s | 23.43s |
| txhousing | 8034 | 53 | 2.34s | 3.81s | 1.90s | 2.70s | 3.39s | 0.15s | 3.48s | 5.13s | 8.49s | 8.81s |
| flchain | 7874 | 8 | 0.41s | 1.00s | 1.26s | 1.06s | 0.88s | 0.79s | 1.44s | 1.63s | 3.85s | 4.11s |
| satellite | 6435 | 36 | 5.86s | 6.60s | 1.05s | 1.34s | 2.62s | 0.67s | 12.50s | 24.58s | 27.82s | 28.87s |
| spam | 4601 | 57 | 2.05s | 3.11s | 0.88s | 1.59s | 1.63s | 1.13s | 3.11s | 5.28s | 7.22s | 7.56s |
| regime_xor_switch | 3000 | 16 | 3.36s | 4.57s | 1.60s | 0.79s | 1.69s | 0.05s | 1.16s | 2.84s | 4.08s | 4.38s |
| friedman1_noisy | 2500 | 30 | 1.68s | 2.24s | 1.36s | 0.80s | 1.50s | 0.07s | 1.46s | 3.66s | 4.61s | 5.04s |
| german_credit | 1000 | 69 | 0.43s | 0.79s | 0.21s | 0.22s | 0.37s | 0.19s | 0.39s | 0.37s | 0.70s | 0.78s |
| vehicle | 846 | 18 | 3.47s | 4.95s | 0.15s | 0.31s | 0.43s | 0.13s | 0.58s | 1.01s | 1.37s | 1.52s |
| boston_housing | 506 | 13 | 0.92s | 1.57s | 0.11s | 0.16s | 0.15s | 0.02s | 0.10s | 0.20s | 0.34s | 0.36s |
| ozone | 361 | 59 | 0.19s | 0.42s | 0.10s | 0.14s | 0.19s | 0.03s | 0.11s | 0.15s | 0.24s | 0.27s |
| ionosphere | 351 | 34 | 0.62s | 0.80s | 0.07s | 0.08s | 0.15s | 0.06s | 0.16s | 0.23s | 0.32s | 0.38s |
| sonar | 208 | 60 | 0.68s | 0.62s | 0.06s | 0.08s | 0.19s | 0.05s | 0.34s | 0.92s | 1.03s | 1.14s |
