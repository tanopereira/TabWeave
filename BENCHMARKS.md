# TabWeave Literature Benchmarks & Model Progression (5-Fold CV)

Generated: 2026-12-02 19:34:17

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
| shuttle | 58000 | 9 | binary | LogLoss | **0.0003** | 0.0004 | 0.0005 | 0.0481 | 0.0010 | 0.0003 |
| diamonds | 53940 | 26 | regression | RMSE | 544.6561 | 539.4291 | 572.9627 | 552.6707 | 553.2950 | **519.7068** |
| california_housing | 20640 | 13 | regression | RMSE | 45734.4186 | 44868.0233 | 51180.8582 | 49882.5445 | 46406.6584 | **44284.0735** |
| letter_vowels | 20000 | 16 | binary | LogLoss | 0.0576 | 0.0396 | 0.0908 | 0.0803 | 0.0419 | **0.0353** |
| txhousing | 8034 | 53 | regression | RMSE | 0.0283 | 0.0280 | 0.0630 | 0.0354 | 0.0401 | **0.0245** |
| flchain | 7874 | 8 | binary | LogLoss | 0.4205 | 0.4231 | 0.4345 | 0.4217 | **0.4193** | 0.4195 |
| satellite | 6435 | 36 | multiclass | MultiLogLoss | 0.2296 | 0.2337 | 0.2635 | 0.2862 | 0.2219 | **0.2085** |
| spam | 4601 | 57 | binary | LogLoss | 0.1290 | **0.1225** | 0.1593 | 0.1707 | 0.1347 | 0.1240 |

### Secondary Metric (higher is better — R2 / ROC-AUC / Accuracy)

| Dataset | N | D | Task | Metric | XGBoost | LightGBM | Ranger | RealMLP | TabM | TabWeave_v0.5 |
|---|---:|---:|---|---|---:|---:|---:|---:|---:|---:|
| shuttle | 58000 | 9 | binary | AUC | 1.0000 | 1.0000 | **1.0000** | 1.0000 | 1.0000 | 1.0000 |
| diamonds | 53940 | 26 | regression | R2 | 0.9814 | 0.9817 | 0.9794 | 0.9808 | 0.9808 | **0.9830** |
| california_housing | 20640 | 13 | regression | R2 | 0.8429 | 0.8488 | 0.8033 | 0.8131 | 0.8383 | **0.8527** |
| letter_vowels | 20000 | 16 | binary | AUC | 0.9968 | 0.9983 | 0.9976 | 0.9970 | 0.9980 | **0.9984** |
| txhousing | 8034 | 53 | regression | R2 | 0.9974 | 0.9975 | 0.9872 | 0.9959 | 0.9948 | **0.9981** |
| flchain | 7874 | 8 | binary | AUC | 0.8385 | 0.8356 | 0.8265 | 0.8381 | 0.8399 | **0.8429** |
| satellite | 6435 | 36 | multiclass | Accuracy | 0.9144 | 0.9150 | 0.9128 | 0.9186 | 0.9136 | **0.9195** |
| spam | 4601 | 57 | binary | AUC | 0.9879 | **0.9891** | 0.9865 | 0.9780 | 0.9881 | 0.9889 |

## Average Rank Summary (Head-to-Head Final Models, Lower Rank = Better)

| Model | All-16 Primary Rank | All-16 Secondary Rank | All-16 Wins | Large-Tier Primary Rank | Large-Tier Wins |
|---|---:|---:|---:|---:|---:|
| TabWeave_v0.5 | 1.25 | 1.44 | 12 | 1.38 | 5 |
| XGBoost | 3.31 | 3.81 | 1 | 2.88 | 1 |
| LightGBM | 3.31 | 3.25 | 1 | 2.62 | 1 |
| TabM | 3.50 | 3.81 | 2 | 3.62 | 1 |
| RealMLP | 4.69 | 4.50 | 0 | 5.00 | 0 |
| Ranger | 4.94 | 4.19 | 0 | 5.50 | 0 |

## Complete 16-Dataset Primary Metrics & Ablation Evolution (lower is better)

| Dataset | N | D | Task | Metric | XGBoost | LightGBM | Ranger | RealMLP | TabM | TabWeave_v0.1 | TabWeave_v0.2 | TabWeave_v0.3 | TabWeave_v0.4 | TabWeave_v0.5 |
|---|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| shuttle | 58000 | 9 | binary | LogLoss | **0.0003** | 0.0004 | 0.0005 | 0.0481 | 0.0010 | 0.0039 | 0.0003 | 0.0003 | 0.0003 | 0.0003 |
| diamonds | 53940 | 26 | regression | RMSE | 544.6561 | 539.4291 | 572.9627 | 552.6707 | 553.2950 | 723.2690 | 532.9116 | 527.0778 | 520.2368 | **519.7068** |
| california_housing | 20640 | 13 | regression | RMSE | 45734.4186 | 44868.0233 | 51180.8582 | 49882.5445 | 46406.6584 | 56903.4673 | 44668.0322 | 44559.6378 | 44400.8900 | **44284.0735** |
| letter_vowels | 20000 | 16 | binary | LogLoss | 0.0576 | 0.0396 | 0.0908 | 0.0803 | 0.0419 | 0.1550 | 0.0429 | 0.0386 | 0.0358 | **0.0353** |
| txhousing | 8034 | 53 | regression | RMSE | 0.0283 | 0.0280 | 0.0630 | 0.0354 | 0.0401 | 0.0337 | 0.0249 | 0.0248 | 0.0245 | **0.0245** |
| flchain | 7874 | 8 | binary | LogLoss | 0.4205 | 0.4231 | 0.4345 | 0.4217 | **0.4193** | 0.4237 | 0.4231 | 0.4234 | 0.4199 | 0.4195 |
| satellite | 6435 | 36 | multiclass | MultiLogLoss | 0.2296 | 0.2337 | 0.2635 | 0.2862 | 0.2219 | 0.2527 | 0.2140 | 0.2127 | 0.2085 | **0.2085** |
| spam | 4601 | 57 | binary | LogLoss | 0.1290 | **0.1225** | 0.1593 | 0.1707 | 0.1347 | 0.1656 | 0.1247 | 0.1239 | 0.1240 | 0.1240 |
| regime_xor_switch | 3000 | 16 | regression | RMSE | 0.8321 | 0.7957 | 1.7337 | 0.4058 | 0.4487 | 1.1229 | 0.5685 | 0.3874 | 0.3564 | **0.3556** |
| friedman1_noisy | 2500 | 30 | regression | RMSE | 2.0772 | 2.0801 | 2.9603 | 2.0603 | 2.1159 | 2.0415 | 1.9676 | 1.9098 | 1.8846 | **1.8831** |
| german_credit | 1000 | 69 | binary | LogLoss | 0.4932 | 0.4965 | 0.4944 | 0.5204 | 0.4968 | 0.5011 | 0.4949 | **0.4889** | 0.4913 | 0.4912 |
| vehicle | 846 | 18 | multiclass | MultiLogLoss | 0.5003 | 0.5177 | 0.5252 | 0.4840 | 0.4143 | 0.3940 | 0.3776 | 0.3788 | 0.3612 | **0.3601** |
| boston_housing | 506 | 13 | regression | RMSE | 3.3365 | 3.4942 | 3.3156 | 3.7658 | 3.8295 | 3.3457 | 3.0850 | **3.0135** | 3.1410 | 3.1632 |
| ozone | 361 | 59 | regression | RMSE | 4.4120 | 4.3193 | 4.0540 | 4.7280 | 4.2203 | 4.0535 | 3.8995 | **3.8765** | 3.9455 | 3.9027 |
| ionosphere | 351 | 34 | binary | LogLoss | 0.2183 | 0.1935 | 0.2049 | 0.2263 | 0.1862 | 0.1694 | 0.1699 | 0.1605 | 0.1625 | **0.1605** |
| sonar | 208 | 60 | binary | LogLoss | 0.3781 | 0.4020 | 0.4202 | 0.4149 | **0.2910** | 0.3687 | 0.3335 | 0.3317 | 0.3406 | 0.3374 |

## Complete 16-Dataset Secondary Metrics & Ablation Evolution (higher is better)

| Dataset | N | D | Task | Metric | XGBoost | LightGBM | Ranger | RealMLP | TabM | TabWeave_v0.1 | TabWeave_v0.2 | TabWeave_v0.3 | TabWeave_v0.4 | TabWeave_v0.5 |
|---|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| shuttle | 58000 | 9 | binary | AUC | 1.0000 | 1.0000 | **1.0000** | 1.0000 | 1.0000 | 0.9998 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| diamonds | 53940 | 26 | regression | R2 | 0.9814 | 0.9817 | 0.9794 | 0.9808 | 0.9808 | 0.9671 | 0.9822 | 0.9825 | 0.9830 | **0.9830** |
| california_housing | 20640 | 13 | regression | R2 | 0.8429 | 0.8488 | 0.8033 | 0.8131 | 0.8383 | 0.7568 | 0.8502 | 0.8509 | 0.8519 | **0.8527** |
| letter_vowels | 20000 | 16 | binary | AUC | 0.9968 | 0.9983 | 0.9976 | 0.9970 | 0.9980 | 0.9701 | 0.9978 | 0.9982 | 0.9984 | **0.9984** |
| txhousing | 8034 | 53 | regression | R2 | 0.9974 | 0.9975 | 0.9872 | 0.9959 | 0.9948 | 0.9963 | 0.9980 | 0.9980 | 0.9980 | **0.9981** |
| flchain | 7874 | 8 | binary | AUC | 0.8385 | 0.8356 | 0.8265 | 0.8381 | 0.8399 | 0.8423 | 0.8425 | 0.8425 | **0.8430** | 0.8429 |
| satellite | 6435 | 36 | multiclass | Accuracy | 0.9144 | 0.9150 | 0.9128 | 0.9186 | 0.9136 | 0.9029 | 0.9179 | 0.9178 | 0.9190 | **0.9195** |
| spam | 4601 | 57 | binary | AUC | 0.9879 | **0.9891** | 0.9865 | 0.9780 | 0.9881 | 0.9816 | 0.9888 | 0.9888 | 0.9889 | 0.9889 |
| regime_xor_switch | 3000 | 16 | regression | R2 | 0.8784 | 0.8888 | 0.4723 | 0.9711 | 0.9646 | 0.7786 | 0.9432 | 0.9736 | 0.9777 | **0.9778** |
| friedman1_noisy | 2500 | 30 | regression | R2 | 0.8244 | 0.8239 | 0.6434 | 0.8273 | 0.8178 | 0.8304 | 0.8425 | 0.8516 | 0.8555 | **0.8557** |
| german_credit | 1000 | 69 | binary | AUC | 0.7895 | 0.7872 | **0.7967** | 0.7674 | 0.7849 | 0.7836 | 0.7888 | 0.7957 | 0.7933 | 0.7930 |
| vehicle | 846 | 18 | multiclass | Accuracy | 0.7624 | 0.7719 | 0.7577 | 0.7884 | 0.7896 | **0.8369** | 0.8310 | 0.8298 | 0.8251 | 0.8239 |
| boston_housing | 506 | 13 | regression | R2 | 0.8681 | 0.8554 | 0.8698 | 0.8320 | 0.8263 | 0.8674 | 0.8873 | **0.8924** | 0.8831 | 0.8815 |
| ozone | 361 | 59 | regression | R2 | 0.6885 | 0.7014 | 0.7370 | 0.6423 | 0.7150 | 0.7371 | 0.7566 | **0.7595** | 0.7509 | 0.7563 |
| ionosphere | 351 | 34 | binary | AUC | 0.9653 | 0.9732 | 0.9756 | 0.9570 | 0.9722 | 0.9776 | 0.9769 | **0.9785** | 0.9781 | 0.9785 |
| sonar | 208 | 60 | binary | AUC | 0.9126 | 0.9043 | 0.9319 | 0.8917 | **0.9479** | 0.9145 | 0.9323 | 0.9324 | 0.9264 | 0.9285 |

## Wall-Clock Time (5-Fold Total Seconds)

| Dataset | N | D | XGBoost | LightGBM | Ranger | RealMLP | TabM | TabWeave_v0.1 | TabWeave_v0.2 | TabWeave_v0.3 | TabWeave_v0.4 | TabWeave_v0.5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| shuttle | 58000 | 9 | 1.78s | 5.24s | 2.31s | 6.37s | 16.66s | 3.46s | 8.08s | 12.37s | 12.88s | 13.06s |
| diamonds | 53940 | 26 | 3.00s | 6.45s | 9.73s | 10.46s | 15.96s | 0.61s | 24.93s | 24.59s | 82.42s | 87.11s |
| california_housing | 20640 | 13 | 4.80s | 17.56s | 5.32s | 4.54s | 8.38s | 0.26s | 12.44s | 21.07s | 56.37s | 58.60s |
| letter_vowels | 20000 | 16 | 3.75s | 13.63s | 2.49s | 4.08s | 8.16s | 1.98s | 8.50s | 12.72s | 45.69s | 48.28s |
| txhousing | 8034 | 53 | 2.34s | 3.81s | 1.90s | 2.70s | 3.39s | 0.43s | 4.99s | 6.49s | 33.29s | 33.71s |
| flchain | 7874 | 8 | 0.41s | 1.00s | 1.26s | 1.06s | 0.88s | 1.41s | 2.04s | 2.44s | 12.69s | 12.93s |
| satellite | 6435 | 36 | 5.86s | 6.60s | 1.05s | 1.34s | 2.62s | 1.89s | 9.28s | 15.20s | 32.57s | 35.44s |
| spam | 4601 | 57 | 2.05s | 3.11s | 0.88s | 1.59s | 1.63s | 2.27s | 4.67s | 6.35s | 16.04s | 17.05s |
| regime_xor_switch | 3000 | 16 | 3.36s | 4.57s | 1.60s | 0.79s | 1.69s | 0.10s | 1.36s | 2.99s | 12.77s | 13.35s |
| friedman1_noisy | 2500 | 30 | 1.68s | 2.24s | 1.36s | 0.80s | 1.50s | 0.14s | 1.85s | 4.20s | 9.07s | 9.49s |
| german_credit | 1000 | 69 | 0.43s | 0.79s | 0.21s | 0.22s | 0.37s | 0.21s | 0.49s | 0.60s | 2.43s | 2.50s |
| vehicle | 846 | 18 | 3.47s | 4.95s | 0.15s | 0.31s | 0.43s | 0.25s | 0.67s | 1.00s | 3.51s | 3.68s |
| boston_housing | 506 | 13 | 0.92s | 1.57s | 0.11s | 0.16s | 0.15s | 0.06s | 0.15s | 0.23s | 1.13s | 1.20s |
| ozone | 361 | 59 | 0.19s | 0.42s | 0.10s | 0.14s | 0.19s | 0.09s | 0.19s | 0.25s | 0.91s | 0.93s |
| ionosphere | 351 | 34 | 0.62s | 0.80s | 0.07s | 0.08s | 0.15s | 0.43s | 0.53s | 0.61s | 1.22s | 1.28s |
| sonar | 208 | 60 | 0.68s | 0.62s | 0.06s | 0.08s | 0.19s | 0.47s | 0.66s | 0.95s | 2.05s | 2.12s |
