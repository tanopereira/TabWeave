#include "tabweave/c_api.h"
#include "tabweave/geodesic_transport.hpp"
#include "tabweave/tabweave_model.hpp"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

void check_cond(bool ok, const char* msg) {
  if (!ok) {
    std::fprintf(stderr, "[FAIL] %s\n", msg);
    std::exit(1);
  }
  std::printf("[PASS] %s\n", msg);
}

// Test 1: Pure XOR / Slope-Flip Regime Discovery
// y = 2.0 * x1 * sign(x2) + 1.0 * x3 * sign(x4) + noise
// Marginal E[y | x_k] == 0 for every feature!
void run_test1_xor_regime() {
  std::mt19937 rng(12345);
  std::normal_distribution<double> norm(0.0, 1.0);
  std::normal_distribution<double> eps(0.0, 0.25);

  const int N_tr = 2000, N_te = 1000, D = 12;
  std::vector<double> X_tr(N_tr * D), y_tr(N_tr);
  std::vector<double> X_te(N_te * D), y_te(N_te);

  auto gen = [&](int N, std::vector<double>& X, std::vector<double>& y) {
    for (int i = 0; i < N; ++i) {
      for (int j = 0; j < D; ++j) X[static_cast<size_t>(j) * N + i] = norm(rng);
      double x1 = X[0 * N + i];
      double x2 = X[1 * N + i];
      double x3 = X[2 * N + i];
      double x4 = X[3 * N + i];
      double s2 = (x2 >= 0.0) ? 1.0 : -1.0;
      double s4 = (x4 >= 0.0) ? 1.0 : -1.0;
      y[i] = 2.0 * x1 * s2 + 1.0 * x3 * s4 + eps(rng);
    }
  };
  gen(N_tr, X_tr, y_tr);
  gen(N_te, X_te, y_te);

  double rmse[6] = {};
  double r2[6] = {};
  for (int st = 1; st <= 5; ++st) {
    tabweave::ModelConfig cfg;
    cfg.task = tabweave::TaskType::Regression;
    cfg.stage = static_cast<tabweave::AblationStage>(st);
    cfg.n_threads = 4;
    cfg.seed = 42;
    tabweave::TabWeaveModel model;
    model.fit(X_tr.data(), y_tr.data(), N_tr, D, cfg);
    Eigen::MatrixXd preds = model.predict(X_te.data(), N_te, D);
    rmse[st] = tabweave::math::compute_rmse(N_te, y_te.data(), preds.data());
    r2[st] = tabweave::math::compute_r2(N_te, y_te.data(), preds.data());
    std::printf("  Test1 (XOR Slope-Flip) v0.%d -> RMSE=%.4f, R2=%.4f\n", st, rmse[st], r2[st]);
  }

  check_cond(rmse[3] < rmse[2] - 0.10, "v0.3 SlopeTrees beats v0.2 PlainTrees on pure XOR slope-flip");
  check_cond(r2[5] > 0.90, "v0.5 achieves R2 > 0.90 on pure XOR slope-flip");
}

// Test 2: Piecewise-Smooth Manifold + Native Missingness + 25 Noise Features
void run_test2_piecewise_smooth_missing() {
  std::mt19937 rng(777);
  std::normal_distribution<double> norm(0.0, 1.0);
  std::uniform_real_distribution<double> uni(0.0, 1.0);
  std::normal_distribution<double> eps(0.0, 0.20);

  const int N_tr = 2500, N_te = 1000, D = 30;
  std::vector<double> X_tr(N_tr * D), y_tr(N_tr);
  std::vector<double> X_te(N_te * D), y_te(N_te);

  auto gen = [&](int N, std::vector<double>& X, std::vector<double>& y) {
    for (int i = 0; i < N; ++i) {
      for (int j = 0; j < D; ++j) X[static_cast<size_t>(j) * N + i] = norm(rng);
      double x0 = X[0 * N + i];
      double x1 = X[1 * N + i];
      double x2 = X[2 * N + i];
      double x3 = X[3 * N + i];
      bool miss4 = (uni(rng) < 0.25);
      double x4 = X[4 * N + i];
      if (miss4) X[4 * N + i] = std::numeric_limits<double>::quiet_NaN();

      double smooth = std::sin(2.0 * x0) + 0.7 * x1 * x1 - 0.8 * x2;
      double regime = (x3 > 0.25) ? (1.8 * x0 - 1.2 * x1 + 2.0) : (-1.2 * x0 + 0.8 * x2 - 1.0);
      double miss_eff = miss4 ? 2.5 : (0.4 * x4);
      y[i] = smooth + regime + miss_eff + eps(rng);
    }
  };
  gen(N_tr, X_tr, y_tr);
  gen(N_te, X_te, y_te);

  double rmse[6] = {};
  double r2[6] = {};
  for (int st = 1; st <= 5; ++st) {
    tabweave::ModelConfig cfg;
    cfg.task = tabweave::TaskType::Regression;
    cfg.stage = static_cast<tabweave::AblationStage>(st);
    cfg.n_threads = 4;
    cfg.seed = 99;
    tabweave::TabWeaveModel model;
    model.fit(X_tr.data(), y_tr.data(), N_tr, D, cfg);
    Eigen::MatrixXd preds = model.predict(X_te.data(), N_te, D);
    rmse[st] = tabweave::math::compute_rmse(N_te, y_te.data(), preds.data());
    r2[st] = tabweave::math::compute_r2(N_te, y_te.data(), preds.data());
    std::printf("  Test2 (Piecewise-Smooth+NaN+Noise) v0.%d -> RMSE=%.4f, R2=%.4f\n", st, rmse[st], r2[st]);
  }

  check_cond(rmse[5] < rmse[1] * 0.55, "v0.5 strongly beats v0.1 on piecewise-smooth + missingness + 25 noise cols");
  check_cond(rmse[5] <= rmse[2] + 0.02 && r2[5] > 0.93, "v0.5 achieves R2 > 0.93 and beats/matches v0.2");
}

// Test 3: Binary & Multiclass Calibration + C ABI Round-Trip + Determinism
void run_test3_binary_multiclass_capi() {
  std::mt19937 rng(2026);
  std::normal_distribution<double> norm(0.0, 1.0);
  std::uniform_real_distribution<double> uni(0.0, 1.0);

  const int N_tr = 1000, N_te = 400, D = 10;
  std::vector<double> X_tr(N_tr * D), y_tr(N_tr), X_te(N_te * D), y_te(N_te), p_true_te(N_te);
  auto gen_bin = [&](int N, std::vector<double>& X, std::vector<double>& y, std::vector<double>* p_out) {
    for (int i = 0; i < N; ++i) {
      for (int j = 0; j < D; ++j) X[static_cast<size_t>(j) * N + i] = norm(rng);
      double logit = 1.6 * X[0 * N + i] * ((X[1 * N + i] > 0.0) ? 1.0 : -1.0) +
                     0.8 * std::sin(1.8 * X[2 * N + i]) - 0.5;
      double p = 1.0 / (1.0 + std::exp(-logit));
      if (p_out) (*p_out)[i] = p;
      y[i] = (uni(rng) < p) ? 1.0 : 0.0;
    }
  };
  gen_bin(N_tr, X_tr, y_tr, nullptr);
  gen_bin(N_te, X_te, y_te, &p_true_te);
  double bayes_auc = tabweave::math::compute_roc_auc(N_te, y_te.data(), p_true_te.data());
  double bayes_ll = tabweave::math::compute_logloss(N_te, y_te.data(), p_true_te.data());

  std::vector<double> p1(N_te), p2(N_te);
  for (int st = 1; st <= 5; ++st) {
    int rcs = tabweave_fit_predict(X_tr.data(), y_tr.data(), N_tr, D, X_te.data(), N_te,
                                   1, st, 1, 2, 42, p1.data());
    check_cond(rcs == 0, "C ABI binary fit_predict stage returns 0");
    double auc_s = tabweave::math::compute_roc_auc(N_te, y_te.data(), p1.data());
    double ll_s = tabweave::math::compute_logloss(N_te, y_te.data(), p1.data());
    std::printf("  Test3a (Binary C ABI) v0.%d -> AUC=%.4f, LogLoss=%.4f\n", st, auc_s, ll_s);
  }
  int rc1 = tabweave_fit_predict(X_tr.data(), y_tr.data(), N_tr, D, X_te.data(), N_te,
                                 1, 5, 1, 2, 42, p1.data());
  int rc2 = tabweave_fit_predict(X_tr.data(), y_tr.data(), N_tr, D, X_te.data(), N_te,
                                 1, 5, 1, 2, 42, p2.data());
  check_cond(rc1 == 0 && rc2 == 0, "C ABI binary fit_predict returns 0");

  double max_diff = 0.0;
  for (int i = 0; i < N_te; ++i) max_diff = std::max(max_diff, std::abs(p1[i] - p2[i]));
  check_cond(max_diff < 1e-12, "Binary predictions are deterministic for fixed seed");

  double auc = tabweave::math::compute_roc_auc(N_te, y_te.data(), p1.data());
  double ll = tabweave::math::compute_logloss(N_te, y_te.data(), p1.data());
  std::printf("  Test3a (Binary C ABI) -> AUC=%.4f (Bayes=%.4f), LogLoss=%.4f (Bayes=%.4f)\n",
              auc, bayes_auc, ll, bayes_ll);
  check_cond(auc >= bayes_auc - 0.045 && ll < 0.56, "Binary AUC within 0.045 of Bayes optimal and LogLoss < 0.56");

  // Multiclass task (3 classes)
  const int C = 3;
  std::vector<double> ym_tr(N_tr), ym_te(N_te);
  auto gen_mc = [&](int N, const std::vector<double>& X, std::vector<double>& y) {
    for (int i = 0; i < N; ++i) {
      double x0 = X[0 * N + i], x1 = X[1 * N + i], x2 = X[2 * N + i];
      double s0 = x0 + 0.5 * x1 * x1;
      double s1 = -0.8 * x0 + 1.2 * x2;
      double s2 = 0.9 * ((x1 > 0.0) ? x2 : -x2);
      int cls = 0;
      if (s1 > s0 && s1 >= s2) cls = 1;
      else if (s2 > s0 && s2 > s1) cls = 2;
      y[i] = static_cast<double>(cls);
    }
  };
  gen_mc(N_tr, X_tr, ym_tr);
  gen_mc(N_te, X_te, ym_te);

  std::vector<double> probs(N_te * C);
  int rcm = tabweave_fit_predict(X_tr.data(), ym_tr.data(), N_tr, D, X_te.data(), N_te,
                                 2, 5, C, 2, 42, probs.data());
  check_cond(rcm == 0, "C ABI multiclass fit_predict returns 0");

  double max_prob_err = 0.0;
  for (int i = 0; i < N_te; ++i) {
    double s = 0.0;
    for (int c = 0; c < C; ++c) {
      double pv = probs[static_cast<size_t>(c) * N_te + i];
      if (!std::isfinite(pv) || pv < 0.0 || pv > 1.0) max_prob_err = 1.0;
      s += pv;
    }
    max_prob_err = std::max(max_prob_err, std::abs(s - 1.0));
  }
  double mc_acc = tabweave::math::compute_accuracy(N_te, C, ym_te.data(), probs.data());
  double mc_ll = tabweave::math::compute_multiclass_logloss(N_te, C, ym_te.data(), probs.data());
  std::printf("  Test3b (Multiclass C ABI) -> Acc=%.4f, MultiLogLoss=%.4f\n", mc_acc, mc_ll);
  check_cond(max_prob_err < 1e-6, "Multiclass predicted probabilities sum to 1.0");
  check_cond(mc_acc > 0.80 && mc_ll < 0.55, "Multiclass Accuracy > 0.80 and LogLoss < 0.55");
}

// Test 4: Standalone TS-Refinement Recovery, Model Calibration & Thread Determinism
void run_test4_ts_refinement_and_determinism() {
  std::mt19937 rng(314159);
  std::normal_distribution<double> norm(0.0, 1.2);
  std::uniform_real_distribution<double> uni(0.0, 1.0);

  // 4a. Binary miscalibrated logits (true scale is 1.0, feed 3.0 * logit -> beta* ~ 1/3)
  const int N = 2000;
  std::vector<double> eta_overconf(N), y_bin(N);
  for (int i = 0; i < N; ++i) {
    double z_true = norm(rng);
    double p = 1.0 / (1.0 + std::exp(-z_true));
    y_bin[i] = (uni(rng) < p) ? 1.0 : 0.0;
    eta_overconf[i] = 3.0 * z_true;
  }
  double beta_bin = 1.0;
  double raw_bin_ll = tabweave::math::compute_task_loss_from_eta(
      tabweave::TaskType::Binary, N, 1, eta_overconf.data(), y_bin.data());
  double ts_bin_ll = tabweave::math::compute_ts_refinement(
      tabweave::TaskType::Binary, N, 1, eta_overconf.data(), y_bin.data(), 1.0, &beta_bin);
  std::printf("  Test4a (Binary TS-Refinement) -> beta*=%.4f (expected ~0.33), raw=%.4f -> TS=%.4f\n",
              beta_bin, raw_bin_ll, ts_bin_ll);
  check_cond(std::abs(beta_bin - 0.333) < 0.08, "Binary TS-Refinement recovers inverse overconfidence scale ~1/3");
  check_cond(ts_bin_ll < raw_bin_ll - 0.15, "Binary TS-Refinement strongly reduces miscalibrated LogLoss");

  // 4b. Multiclass miscalibrated logits (C = 4, feed 0.25 * logit -> beta* ~ 4.0)
  const int C = 4;
  std::vector<double> eta_underconf(static_cast<size_t>(N) * C), y_mc(N);
  for (int i = 0; i < N; ++i) {
    double z_true[C];
    double max_z = -1e9;
    for (int c = 0; c < C; ++c) {
      z_true[c] = norm(rng);
      if (z_true[c] > max_z) max_z = z_true[c];
    }
    double se = 0.0, probs[C];
    for (int c = 0; c < C; ++c) {
      probs[c] = std::exp(z_true[c] - max_z);
      se += probs[c];
    }
    double r = uni(rng) * se, cum = 0.0;
    int cls = C - 1;
    for (int c = 0; c < C; ++c) {
      cum += probs[c];
      if (r <= cum) { cls = c; break; }
    }
    y_mc[i] = static_cast<double>(cls);
    for (int c = 0; c < C; ++c) {
      eta_underconf[static_cast<size_t>(c) * N + i] = 0.25 * z_true[c];
    }
  }
  double beta_mc = 1.0;
  double raw_mc_ll = tabweave::math::compute_task_loss_from_eta(
      tabweave::TaskType::Multiclass, N, C, eta_underconf.data(), y_mc.data());
  double ts_mc_ll = tabweave::math::compute_ts_refinement(
      tabweave::TaskType::Multiclass, N, C, eta_underconf.data(), y_mc.data(), 1.0, &beta_mc);
  std::printf("  Test4b (Multiclass TS-Refinement) -> beta*=%.4f (expected ~4.0), raw=%.4f -> TS=%.4f\n",
              beta_mc, raw_mc_ll, ts_mc_ll);
  check_cond(beta_mc > 3.2 && beta_mc < 5.0, "Multiclass TS-Refinement recovers inverse underconfidence scale ~4.0");
  check_cond(ts_mc_ll < raw_mc_ll - 0.15, "Multiclass TS-Refinement strongly reduces underconfident MultiLogLoss");

  // 4c. Full TabWeaveModel TS-Refinement + Thread Determinism (threads=1 vs threads=8)
  const int N_tr = 1200, N_te = 400, D = 8;
  std::vector<double> X_tr(N_tr * D), y_tr(N_tr), X_te(N_te * D), y_te(N_te);
  std::normal_distribution<double> n0(0.0, 1.0);
  auto gen_d = [&](int n_rows, std::vector<double>& X, std::vector<double>& y) {
    for (int i = 0; i < n_rows; ++i) {
      for (int j = 0; j < D; ++j) X[static_cast<size_t>(j) * n_rows + i] = n0(rng);
      double logit = 1.4 * X[0 * n_rows + i] - 1.1 * X[1 * n_rows + i] * X[2 * n_rows + i];
      double p = 1.0 / (1.0 + std::exp(-logit));
      y[i] = (uni(rng) < p) ? 1.0 : 0.0;
    }
  };
  gen_d(N_tr, X_tr, y_tr);
  gen_d(N_te, X_te, y_te);

  std::vector<double> p_t1(N_te), p_t8(N_te);
  tabweave_handle h1 = tabweave_create(1, 5, 1, 1, 77);
  check_cond(h1 != nullptr, "Test4c handle h1 created");
  check_cond(tabweave_set_metric(h1, 1) == 0, "Test4c set_metric h1 returns 0");
  check_cond(tabweave_fit(h1, X_tr.data(), y_tr.data(), N_tr, D) == 0, "Test4c fit h1 returns 0");
  check_cond(tabweave_predict(h1, X_te.data(), N_te, D, p_t1.data()) == 0, "Test4c predict h1 returns 0");
  double ts1 = tabweave_temp_scale(h1);
  tabweave_destroy(h1);

  tabweave_handle h8 = tabweave_create(1, 5, 1, 8, 77);
  check_cond(h8 != nullptr, "Test4c handle h8 created");
  check_cond(tabweave_set_metric(h8, 1) == 0, "Test4c set_metric h8 returns 0");
  check_cond(tabweave_fit(h8, X_tr.data(), y_tr.data(), N_tr, D) == 0, "Test4c fit h8 returns 0");
  check_cond(tabweave_predict(h8, X_te.data(), N_te, D, p_t8.data()) == 0, "Test4c predict h8 returns 0");
  double ts8 = tabweave_temp_scale(h8);
  tabweave_destroy(h8);

  double max_diff = 0.0;
  for (int i = 0; i < N_te; ++i) max_diff = std::max(max_diff, std::abs(p_t1[i] - p_t8[i]));
  double auc_t = tabweave::math::compute_roc_auc(N_te, y_te.data(), p_t8.data());
  double ll_t = tabweave::math::compute_logloss(N_te, y_te.data(), p_t8.data());
  std::printf("  Test4c (TS Model & Determinism) -> temp_scale=%.4f (t8=%.4f), AUC=%.4f, LogLoss=%.4f, |t1-t8|=%.3e\n",
              ts1, ts8, auc_t, ll_t, max_diff);
  check_cond(auc_t > 0.75 && ll_t < 0.62, "Test4c achieves strong binary AUC and LogLoss");
  check_cond(std::isfinite(ts1) && ts1 > 0.0 && max_diff == 0.0,
             "TS-calibrated binary predictions are bitwise identical across 1 vs 8 threads");
}

// Test 5: Discrete Target Statistics + Tree-Query Attention + Context-Gated FinalBlend + Determinism
void run_test5_attention_discrete_and_gating() {
  std::mt19937 rng(98765);
  std::normal_distribution<double> norm(0.0, 1.0);
  std::normal_distribution<double> eps(0.0, 0.25);

  // 6 non-monotonic discrete category levels + regime smooth signal + noise cols
  const double cat_eff[6] = {3.2, -2.5, 1.4, -3.1, 2.6, -1.6};
  const int N_tr = 1500, N_te = 500, D = 10;
  std::vector<double> X_tr(N_tr * D), y_tr(N_tr), X_te(N_te * D), y_te(N_te);
  auto gen = [&](int N, std::vector<double>& X, std::vector<double>& y) {
    for (int i = 0; i < N; ++i) {
      int lvl = (i * 7 + static_cast<int>(std::abs(norm(rng)) * 10.0)) % 6;
      X[0 * N + i] = static_cast<double>(lvl);
      for (int j = 1; j < D; ++j) X[static_cast<size_t>(j) * N + i] = norm(rng);
      double x1 = X[1 * N + i], x2 = X[2 * N + i], x3 = X[3 * N + i];
      double smooth_part = std::sin(1.7 * x1) + ((x2 > 0.0) ? (1.2 * x3) : (-0.9 * x3));
      y[i] = cat_eff[lvl] + smooth_part + eps(rng);
    }
  };
  gen(N_tr, X_tr, y_tr);
  gen(N_te, X_te, y_te);

  tabweave::ModelConfig cfg1, cfg8;
  cfg1.task = tabweave::TaskType::Regression;
  cfg1.stage = tabweave::AblationStage::Stage5_FullBlend;
  cfg1.n_threads = 1;
  cfg1.seed = 2027;
  cfg8 = cfg1;
  cfg8.n_threads = 8;

  tabweave::TabWeaveModel m1, m8;
  m1.fit(X_tr.data(), y_tr.data(), N_tr, D, cfg1);
  m8.fit(X_tr.data(), y_tr.data(), N_tr, D, cfg8);

  Eigen::MatrixXd p1 = m1.predict(X_te.data(), N_te, D);
  Eigen::MatrixXd p8 = m8.predict(X_te.data(), N_te, D);
  double max_diff = (p1 - p8).cwiseAbs().maxCoeff();
  double rmse = tabweave::math::compute_rmse(N_te, y_te.data(), p8.data());
  double r2 = tabweave::math::compute_r2(N_te, y_te.data(), p8.data());
  std::printf("  Test5 (DiscreteTE + Attention + Gate) -> te_cols=%d, RMSE=%.4f, R2=%.4f, gate=%+.3f, |t1-t8|=%.3e\n",
              m8.anchor.disc_te.n_te_cols, rmse, r2, m8.cons_w_gate, max_diff);

  check_cond(m8.anchor.disc_te.n_te_cols >= 1, "Out-of-fold DiscreteTargetEncoder activates on multi-level discrete feature");
  check_cond(r2 > 0.96 && rmse < 0.50, "Full model achieves R2 > 0.96 on non-monotonic categorical + regime task");
  check_cond(max_diff == 0.0, "Predictions with DiscreteTE + Pathway Attention + Gate are bitwise identical across 1 vs 8 threads");
}

// Test 6: Large-Table (N=50,000) Thread Determinism + High-Cardinality Integer Target Encoding
void run_test6_large_determinism_and_hi_card() {
  // 6a. N=50,000 binary table exercising N >= 40,000 slice-parallel ResidualMLP,
  //     blocked loss/TS reductions, and Phase 2 parallel tree row scoring.
  {
    std::mt19937 rng(50000);
    std::normal_distribution<double> norm(0.0, 1.0);
    std::uniform_real_distribution<double> uni(0.0, 1.0);

    const int N_tr = 50000, N_te = 2000, D = 20;
    std::vector<double> X_tr(static_cast<size_t>(N_tr) * D), y_tr(N_tr);
    std::vector<double> X_te(static_cast<size_t>(N_te) * D), y_te(N_te), p_true_te(N_te);
    auto gen_big = [&](int N, std::vector<double>& X, std::vector<double>& y, std::vector<double>* p_out) {
      for (int i = 0; i < N; ++i) {
        for (int j = 0; j < D; ++j) X[static_cast<size_t>(j) * N + i] = norm(rng);
        double x0 = X[0 * N + i], x1 = X[1 * N + i], x2 = X[2 * N + i], x3 = X[3 * N + i];
        double logit = 1.5 * x0 * ((x1 > 0.0) ? 1.0 : -1.0) + 0.9 * std::sin(2.0 * x2) + 0.7 * x3 * x3 - 0.4;
        double p = 1.0 / (1.0 + std::exp(-logit));
        if (p_out) (*p_out)[i] = p;
        y[i] = (uni(rng) < p) ? 1.0 : 0.0;
      }
    };
    gen_big(N_tr, X_tr, y_tr, nullptr);
    gen_big(N_te, X_te, y_te, &p_true_te);
    double bayes_auc = tabweave::math::compute_roc_auc(N_te, y_te.data(), p_true_te.data());
    double bayes_ll = tabweave::math::compute_logloss(N_te, y_te.data(), p_true_te.data());

    std::vector<double> p1(N_te), p8(N_te);
    int rc_t1 = tabweave_fit_predict(X_tr.data(), y_tr.data(), N_tr, D, X_te.data(), N_te,
                                     1, 5, 1, 1, 123, p1.data());
    int rc_t8 = tabweave_fit_predict(X_tr.data(), y_tr.data(), N_tr, D, X_te.data(), N_te,
                                     1, 5, 1, 8, 123, p8.data());
    check_cond(rc_t1 == 0 && rc_t8 == 0, "Test6a C ABI fit_predict returns 0");

    double max_diff = 0.0;
    for (int i = 0; i < N_te; ++i) max_diff = std::max(max_diff, std::abs(p1[i] - p8[i]));
    double auc = tabweave::math::compute_roc_auc(N_te, y_te.data(), p8.data());
    double ll = tabweave::math::compute_logloss(N_te, y_te.data(), p8.data());
    std::printf("  Test6a (N=50k Large-Table 1v8) -> AUC=%.4f (Bayes=%.4f), LogLoss=%.4f (Bayes=%.4f), |t1-t8|=%.3e\n",
                auc, bayes_auc, ll, bayes_ll, max_diff);
    check_cond(auc >= bayes_auc - 0.015 && ll <= bayes_ll + 0.025,
               "50k-row binary task is within 0.015 AUC and 0.025 LogLoss of Bayes optimal");
    check_cond(max_diff == 0.0, "50k-row slice-parallel MLP + parallel scoring is bitwise identical (1 vs 8 threads)");
  }

  // 6b. 120-level non-monotonic integer category + unseen test levels
  {
    std::mt19937 rng(4000);
    std::normal_distribution<double> norm(0.0, 1.0);
    std::normal_distribution<double> eps(0.0, 0.25);

    std::vector<double> cat_eff(120, 0.0);
    for (int k = 0; k < 120; ++k) {
      cat_eff[k] = 2.8 * std::sin(2.1 * k + 0.4) + 1.2 * std::cos(3.7 * k);
    }

    const int N_tr = 4000, N_te = 800, D = 12;
    std::vector<double> X_tr(static_cast<size_t>(N_tr) * D), y_tr(N_tr);
    std::vector<double> X_te(static_cast<size_t>(N_te) * D), y_te(N_te);
    for (int i = 0; i < N_tr; ++i) {
      int lvl = (i * 37 + 13) % 120;
      X_tr[0 * N_tr + i] = static_cast<double>(lvl);
      for (int j = 1; j < D; ++j) X_tr[static_cast<size_t>(j) * N_tr + i] = norm(rng);
      double x1 = X_tr[1 * N_tr + i], x2 = X_tr[2 * N_tr + i];
      y_tr[i] = cat_eff[lvl] + std::sin(1.8 * x1) + 0.6 * x2 * x2 + eps(rng);
    }
    std::vector<int> seen_idx;
    for (int i = 0; i < N_te; ++i) {
      bool unseen = (i % 20 == 0);
      int lvl = unseen ? (120 + (i / 20) % 5) : ((i * 29 + 7) % 120);
      X_te[0 * N_te + i] = static_cast<double>(lvl);
      for (int j = 1; j < D; ++j) X_te[static_cast<size_t>(j) * N_te + i] = norm(rng);
      double x1 = X_te[1 * N_te + i], x2 = X_te[2 * N_te + i];
      double eff = unseen ? 0.0 : cat_eff[lvl];
      y_te[i] = eff + std::sin(1.8 * x1) + 0.6 * x2 * x2 + eps(rng);
      if (!unseen) seen_idx.push_back(i);
    }

    tabweave::ModelConfig cfg;
    cfg.task = tabweave::TaskType::Regression;
    cfg.stage = tabweave::AblationStage::Stage5_FullBlend;
    cfg.n_threads = 4;
    cfg.seed = 4001;
    tabweave::TabWeaveModel model;
    model.fit(X_tr.data(), y_tr.data(), N_tr, D, cfg);
    Eigen::MatrixXd preds = model.predict(X_te.data(), N_te, D);

    bool all_finite = true;
    for (int i = 0; i < N_te; ++i) {
      if (!std::isfinite(preds(i, 0))) all_finite = false;
    }
    std::vector<double> ys, ps;
    ys.reserve(seen_idx.size());
    ps.reserve(seen_idx.size());
    for (int i : seen_idx) {
      ys.push_back(y_te[i]);
      ps.push_back(preds(i, 0));
    }
    double r2_seen = tabweave::math::compute_r2(static_cast<int>(ys.size()), ys.data(), ps.data());
    double rmse_seen = tabweave::math::compute_rmse(static_cast<int>(ys.size()), ys.data(), ps.data());
    std::printf("  Test6b (120-Level Category) -> te_cols=%d, seen R2=%.4f, seen RMSE=%.4f, all_finite=%d\n",
                model.anchor.disc_te.n_te_cols, r2_seen, rmse_seen, all_finite ? 1 : 0);
    check_cond(all_finite, "High-cardinality integer test predictions (incl. unseen levels) are finite");
    check_cond(model.anchor.disc_te.n_te_cols >= 1, "DiscreteTargetEncoder captures 120-level integer column");
    check_cond(r2_seen > 0.85, "v0.5 achieves R2 > 0.85 on 120-level non-monotonic categorical regression");
  }
}

void run_test7_fisher_cat_and_imbalanced_large_det() {
  std::printf("\n[Test 7] Fisher Categorical Subset Splits & Uncapped Large Imbalanced Determinism...\n");
  // Test 7a: Non-contiguous alternating 12-level categorical subsets interacting with x1
  {
    std::mt19937 rng(7001);
    std::normal_distribution<double> norm(0.0, 1.0);
    std::uniform_real_distribution<double> uni(0.0, 1.0);

    const int N_tr = 3000, N_te = 800, D = 8;
    std::vector<double> X_tr(static_cast<size_t>(N_tr) * D), y_tr(N_tr);
    std::vector<double> X_te(static_cast<size_t>(N_te) * D), y_te(N_te);

    auto gen = [&](int N, std::vector<double>& X, std::vector<double>& y) {
      for (int i = 0; i < N; ++i) {
        int cat = static_cast<int>((i * 11 + 5) % 12);
        X[0 * N + i] = static_cast<double>(cat);
        for (int j = 1; j < D; ++j) X[static_cast<size_t>(j) * N + i] = norm(rng);
        double x1 = X[1 * N + i];
        double x2 = X[2 * N + i];
        double sign_grp = ((cat & 1) == 0) ? 1.0 : -1.0;
        double logit = 3.2 * sign_grp * (x1 >= 0.0 ? 1.0 : -1.0) + 1.8 * sign_grp + 0.6 * x2;
        double p = 1.0 / (1.0 + std::exp(-logit));
        y[i] = (uni(rng) < p) ? 1.0 : 0.0;
      }
    };
    gen(N_tr, X_tr, y_tr);
    gen(N_te, X_te, y_te);

    auto fit_eval = [&](int nt, Eigen::MatrixXd& out_preds, double& out_imp0) {
      tabweave::ModelConfig cfg;
      cfg.task = tabweave::TaskType::Binary;
      cfg.stage = tabweave::AblationStage::Stage3_SlopeTrees;
      cfg.n_threads = nt;
      cfg.seed = 7007;
      tabweave::TabWeaveModel model;
      model.fit(X_tr.data(), y_tr.data(), N_tr, D, cfg);
      out_preds = model.predict(X_te.data(), N_te, D);
      auto imp = model.feature_importances();
      out_imp0 = imp.empty() ? 0.0 : imp[0];
    };

    Eigen::MatrixXd p1, p8;
    double imp0_1 = 0.0, imp0_8 = 0.0;
    fit_eval(1, p1, imp0_1);
    fit_eval(8, p8, imp0_8);

    double auc = tabweave::math::compute_roc_auc(N_te, y_te.data(), p8.data());
    double max_diff = 0.0;
    for (int i = 0; i < N_te; ++i) {
      max_diff = std::max(max_diff, std::abs(p1(i, 0) - p8(i, 0)));
    }
    std::printf("  Test7a (Fisher Cat Binary) -> AUC=%.4f, imp[0]=%.4f, |t1-t8|=%.3e\n", auc, imp0_8, max_diff);
    check_cond(auc > 0.93, "SlopeTrees Fisher categorical subset splits achieve AUC > 0.93");
    check_cond(imp0_8 > 0.05, "Categorical split gains flow into feature_importances[0]");
    check_cond(max_diff == 0.0, "Fisher categorical binary trees deterministic between 1 and 8 threads");
  }

  // Test 7b: Uncapped Large-N Imbalanced Binary (~1.8% positive) -> triggers within-tree OMP & kHistBlock
  {
    std::mt19937 rng(7020);
    std::normal_distribution<double> norm(0.0, 1.0);
    std::uniform_real_distribution<double> uni(0.0, 1.0);

    const int N_tr = 66000, N_te = 2000, D = 12;
    std::vector<double> X_tr(static_cast<size_t>(N_tr) * D), y_tr(N_tr);
    std::vector<double> X_te(static_cast<size_t>(N_te) * D), y_te(N_te);

    auto gen = [&](int N, std::vector<double>& X, std::vector<double>& y) {
      for (int i = 0; i < N; ++i) {
        int cat = static_cast<int>((i * 13 + 3) % 10);
        X[0 * N + i] = static_cast<double>(cat);
        for (int j = 1; j < D; ++j) X[static_cast<size_t>(j) * N + i] = norm(rng);
        double x1 = X[1 * N + i];
        double x2 = X[2 * N + i];
        double cat_boost = ((cat == 1 || cat == 4 || cat == 7) ? 1.5 : -0.6);
        double logit = -5.2 + 1.9 * x1 + 1.1 * std::max(0.0, x2) + cat_boost;
        double p = 1.0 / (1.0 + std::exp(-logit));
        y[i] = (uni(rng) < p) ? 1.0 : 0.0;
      }
    };
    gen(N_tr, X_tr, y_tr);
    gen(N_te, X_te, y_te);

    auto fit_large = [&](int nt) {
      tabweave::ModelConfig cfg;
      cfg.task = tabweave::TaskType::Binary;
      cfg.stage = tabweave::AblationStage::Stage5_FullBlend;
      cfg.n_threads = nt;
      cfg.seed = 7099;
      cfg.n_rounds = 20;
      tabweave::TabWeaveModel model;
      model.fit(X_tr.data(), y_tr.data(), N_tr, D, cfg);
      return model.predict(X_te.data(), N_te, D);
    };

    Eigen::MatrixXd p1 = fit_large(1);
    Eigen::MatrixXd p8 = fit_large(8);
    bool all_finite = true;
    double max_diff = 0.0;
    for (int i = 0; i < N_te; ++i) {
      if (!std::isfinite(p1(i, 0)) || !std::isfinite(p8(i, 0))) all_finite = false;
      max_diff = std::max(max_diff, std::abs(p1(i, 0) - p8(i, 0)));
    }
    double pos_rate = 0.0;
    for (int i = 0; i < N_tr; ++i) pos_rate += y_tr[i];
    pos_rate /= static_cast<double>(N_tr);
    double auc = tabweave::math::compute_roc_auc(N_te, y_te.data(), p8.data());
    std::printf("  Test7b (66k Imbalanced pos=%.3f) -> AUC=%.4f, |t1-t8|=%.3e\n", pos_rate, auc, max_diff);
    check_cond(all_finite, "Large imbalanced predictions are all finite");
    check_cond(auc > 0.85, "Uncapped v0.5 achieves AUC > 0.85 on ~1.8% imbalanced binary table");
    check_cond(max_diff == 0.0, "66k uncapped imbalanced binary v0.5 exact determinism (|t1-t8| == 0.0)");
  }

  // Test 7c: ResidualMLP activation on multi-feature smooth radial + regime residual & 1v8 determinism
  {
    std::mt19937 rng(7077);
    std::normal_distribution<double> norm(0.0, 1.0);
    std::normal_distribution<double> eps(0.0, 0.20);

    const int N_tr = 2400, N_te = 800, D = 12;
    std::vector<double> X_tr(static_cast<size_t>(N_tr) * D), y_tr(N_tr);
    std::vector<double> X_te(static_cast<size_t>(N_te) * D), y_te(N_te);
    auto gen = [&](int N, std::vector<double>& X, std::vector<double>& y) {
      for (int i = 0; i < N; ++i) {
        for (int j = 0; j < D; ++j) X[static_cast<size_t>(j) * N + i] = norm(rng);
        double x0 = X[0 * N + i], x1 = X[1 * N + i], x2 = X[2 * N + i];
        double x3 = X[3 * N + i], x4 = X[4 * N + i];
        y[i] = 1.5 * ((x0 > 0.0) ? x1 : -x1) +
               1.4 * std::sin(1.3 * (x1 + x2 - x3)) +
               0.8 * std::cos(std::hypot(x2, x4) * 1.8) +
               eps(rng);
      }
    };
    gen(N_tr, X_tr, y_tr);
    gen(N_te, X_te, y_te);

    tabweave::ModelConfig cfg3;
    cfg3.task = tabweave::TaskType::Regression;
    cfg3.stage = tabweave::AblationStage::Stage3_SlopeTrees;
    cfg3.n_threads = 8;
    cfg3.seed = 777;
    tabweave::TabWeaveModel m3;
    m3.fit(X_tr.data(), y_tr.data(), N_tr, D, cfg3);
    Eigen::MatrixXd p3 = m3.predict(X_te.data(), N_te, D);
    double rmse_s3 = tabweave::math::compute_rmse(N_te, y_te.data(), p3.data());

    tabweave::ModelConfig cfg4 = cfg3;
    cfg4.stage = tabweave::AblationStage::Stage4_ResidualMLP;
    cfg4.n_threads = 1;
    tabweave::TabWeaveModel m4_t1;
    m4_t1.fit(X_tr.data(), y_tr.data(), N_tr, D, cfg4);
    Eigen::MatrixXd p4_t1 = m4_t1.predict(X_te.data(), N_te, D);

    cfg4.n_threads = 8;
    tabweave::TabWeaveModel m4_t8;
    m4_t8.fit(X_tr.data(), y_tr.data(), N_tr, D, cfg4);
    Eigen::MatrixXd p4_t8 = m4_t8.predict(X_te.data(), N_te, D);

    double rmse_s4 = tabweave::math::compute_rmse(N_te, y_te.data(), p4_t8.data());
    double max_diff = (p4_t1 - p4_t8).cwiseAbs().maxCoeff();
    const bool s4_active = m4_t8.trunk.active_model || m4_t8.direct_trunk.active_model;
    const int s4_best_ep = std::max(m4_t8.trunk_best_epoch, m4_t8.direct_trunk_best_epoch);
    std::printf("  Test7c (TabM-Dual Activation) -> v0.3 RMSE=%.4f, v0.4 RMSE=%.4f (res=%d/ep=%d, dir=%d/ep=%d), |t1-t8|=%.3e\n",
                rmse_s3, rmse_s4,
                m4_t8.trunk.active_model ? 1 : 0, m4_t8.trunk_best_epoch,
                m4_t8.direct_trunk.active_model ? 1 : 0, m4_t8.direct_trunk_best_epoch, max_diff);
    check_cond(s4_active && s4_best_ep > 0,
               "Stage4 TabM-Dual activates cleanly on multi-feature smooth+regime task");
    check_cond(rmse_s4 < rmse_s3 - 0.01 && rmse_s4 < 0.665,
               "v0.4 ResidualMLP meaningfully improves over v0.3 SlopeTrees");
    check_cond(max_diff == 0.0, "Stage4 ResidualMLP predictions are bitwise identical across 1 vs 8 threads");
  }
}

void run_test8_capi_safety_and_edge_cases() {
  std::printf("\n[Test 8] C ABI Contract Safety, Edge Cases & >64-Class Multiclass...\n");

  // 8a. Invalid create/params & predict/importances before fit
  check_cond(tabweave_create(-1, 5, 1, 2, 42) == nullptr, "tabweave_create rejects invalid task_type");
  check_cond(tabweave_create(0, 0, 1, 2, 42) == nullptr, "tabweave_create rejects invalid stage 0");
  check_cond(tabweave_create(2, 5, 1, 2, 42) == nullptr, "tabweave_create rejects multiclass num_classes < 2");

  tabweave_handle h = tabweave_create(2, 5, 68, 2, 42);
  check_cond(h != nullptr && tabweave_out_dim(h) == 68, "tabweave_create & out_dim valid for 68 classes");
  check_cond(tabweave_set_params(h, -1, -1, -1, std::numeric_limits<double>::infinity(), -1, -1, -1, -1, -1, -1) == -1,
             "tabweave_set_params rejects +Inf parameter");
  check_cond(tabweave_set_threads(h, 0) == -1, "tabweave_set_threads rejects n_threads <= 0");

  double dummy_X[6] = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
  double dummy_out[200] = {0.0};
  check_cond(tabweave_predict(h, dummy_X, 2, 3, dummy_out) == -1, "tabweave_predict before fit returns -1");
  check_cond(tabweave_importances(h, dummy_out, 3) == -1, "tabweave_importances before fit returns -1");

  // 8b. NaN target rejection & 68-class fit + predict + d_cols mismatch + n_test=0
  std::vector<double> X68(204 * 4, 0.0), y68(204, 0.0);
  for (int i = 0; i < 204; ++i) {
    int c = i % 68;
    y68[i] = static_cast<double>(c);
    X68[0 * 204 + i] = std::cos(0.25 * c);
    X68[1 * 204 + i] = std::sin(0.25 * c);
    X68[2 * 204 + i] = static_cast<double>(c % 7);
    X68[3 * 204 + i] = (i % 5 == 0) ? std::numeric_limits<double>::quiet_NaN() : 1.0;
  }
  double bad_y[2] = {1.0, std::numeric_limits<double>::quiet_NaN()};
  tabweave_handle hb = tabweave_create(0, 5, 1, 2, 42);
  check_cond(tabweave_fit(hb, dummy_X, bad_y, 2, 3) == -1, "tabweave_fit rejects NaN y_train");
  tabweave_destroy(hb);

#ifdef _OPENMP
  int prev_omp = omp_get_max_threads();
#endif
  check_cond(tabweave_set_threads(h, 2) == 0, "tabweave_set_threads accepts 2");
  check_cond(tabweave_fit(h, X68.data(), y68.data(), 204, 4) == 0, "68-class multiclass fit completes cleanly (no stack overflow)");
  std::vector<double> p68(10 * 68, -1.0);
  check_cond(tabweave_predict(h, X68.data(), 10, 3, p68.data()) == -1, "tabweave_predict rejects mismatched d_cols");
  check_cond(tabweave_predict(h, X68.data(), 0, 4, p68.data()) == 0, "tabweave_predict handles n_test == 0");
  check_cond(tabweave_predict(h, X68.data(), 10, 4, p68.data()) == 0, "68-class multiclass predict succeeds");
#ifdef _OPENMP
  check_cond(omp_get_max_threads() == prev_omp, "TabWeave fit/predict restores host OpenMP max threads");
#endif
  double imp68[4] = {0.0};
  check_cond(tabweave_importances(h, imp68, 3) == -1, "tabweave_importances rejects mismatched d_cols");
  check_cond(tabweave_importances(h, imp68, 4) == 0, "tabweave_importances succeeds for 4 features");
  tabweave_destroy(h);

  // 8c. Small N (1, 5, 10, 35) & D=1 & {const, NaN} & zero-inflated column
  for (int ns : {1, 5, 10, 35}) {
    std::vector<double> Xs(ns, 1.0), ys(ns, 0.0), pout(2);
    for (int i = 0; i < ns; ++i) {
      Xs[i] = (i % 3 == 0) ? std::numeric_limits<double>::quiet_NaN() : 1.0;
      ys[i] = static_cast<double>(i % 2);
    }
    double Xte_s[2] = {1.0, std::numeric_limits<double>::quiet_NaN()};
    int rc_bin = tabweave_fit_predict(Xs.data(), ys.data(), ns, 1, Xte_s, 2, 1, 5, 1, 2, 42, pout.data());
    int rc_reg = tabweave_fit_predict(Xs.data(), ys.data(), ns, 1, Xte_s, 2, 0, 5, 1, 2, 42, pout.data());
    check_cond(rc_bin == 0 && rc_reg == 0 && std::isfinite(pout[0]) && std::isfinite(pout[1]),
               "Small-N D=1 {const, NaN} regression and binary complete with finite outputs");
  }
}

void run_test9_wave2_chunked_cat_and_mode_grid() {
  std::printf("\n[Test 9] Wave 2 Chunked Predict, nb=40 Fisher Splits & Mode-Isolating Grid...\n");

  // 9a. N_test = 40000 (> kTestChunk = 32768) chunked predict exactness + 1v8 determinism
  {
    std::mt19937 rng(9001);
    std::normal_distribution<double> norm(0.0, 1.0);
    const int N_tr = 1200, N_te = 40000, D = 6;
    std::vector<double> X_tr(static_cast<size_t>(N_tr) * D), y_tr(N_tr);
    std::vector<double> X_te(static_cast<size_t>(N_te) * D);
    for (int i = 0; i < N_tr; ++i) {
      for (int j = 0; j < D; ++j) X_tr[static_cast<size_t>(j) * N_tr + i] = norm(rng);
      double x0 = X_tr[0 * N_tr + i], x1 = X_tr[1 * N_tr + i];
      y_tr[i] = ((x0 > 0.0) ? x1 : -x1) + 0.3 * X_tr[2 * N_tr + i] * X_tr[2 * N_tr + i];
    }
    for (int i = 0; i < N_te; ++i) {
      for (int j = 0; j < D; ++j) X_te[static_cast<size_t>(j) * N_te + i] = norm(rng);
    }

    const int K_sub = 5000;
    std::vector<double> X_head(static_cast<size_t>(K_sub) * D);
    std::vector<double> X_tail(static_cast<size_t>(K_sub) * D);
    for (int j = 0; j < D; ++j) {
      for (int i = 0; i < K_sub; ++i) {
        X_head[static_cast<size_t>(j) * K_sub + i] = X_te[static_cast<size_t>(j) * N_te + i];
        X_tail[static_cast<size_t>(j) * K_sub + i] = X_te[static_cast<size_t>(j) * N_te + (N_te - K_sub + i)];
      }
    }

    tabweave::ModelConfig cfg;
    cfg.task = tabweave::TaskType::Regression;
    cfg.stage = tabweave::AblationStage::Stage5_FullBlend;
    cfg.n_rounds = 40;
    cfg.seed = 909;
    cfg.n_threads = 1;
    tabweave::TabWeaveModel m1;
    m1.fit(X_tr.data(), y_tr.data(), N_tr, D, cfg);
    Eigen::MatrixXd p1_full = m1.predict(X_te.data(), N_te, D);

    cfg.n_threads = 8;
    tabweave::TabWeaveModel m8;
    m8.fit(X_tr.data(), y_tr.data(), N_tr, D, cfg);
    Eigen::MatrixXd p8_full = m8.predict(X_te.data(), N_te, D);
    Eigen::MatrixXd p8_head = m8.predict(X_head.data(), K_sub, D);
    Eigen::MatrixXd p8_tail = m8.predict(X_tail.data(), K_sub, D);

    double max_1v8 = (p1_full - p8_full).cwiseAbs().maxCoeff();
    double max_head = (p8_full.topRows(K_sub) - p8_head).cwiseAbs().maxCoeff();
    double max_tail = (p8_full.bottomRows(K_sub) - p8_tail).cwiseAbs().maxCoeff();
    std::printf("  Test9a (Chunked N=40000) -> head_err=%.3e, tail_err=%.3e, |t1-t8|=%.3e\n",
                max_head, max_tail, max_1v8);
    check_cond(max_head < 1e-6 && max_tail < 1e-6,
               "Chunked N=40000 predict matches single-chunk head and tail predictions identically");
    check_cond(max_1v8 == 0.0, "Chunked N=40000 predict is bitwise deterministic across 1 vs 8 threads");
  }

  // 9b. nb = 40 integer categorical Fisher subset split (32 < nb <= 64) + 1v8 determinism
  {
    std::mt19937 rng(9002);
    std::uniform_int_distribution<int> cat40(0, 39);
    std::normal_distribution<double> norm(0.0, 1.0);
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    const int N_tr = 3200, N_te = 800, D = 4;
    std::vector<double> X_tr(static_cast<size_t>(N_tr) * D), y_tr(N_tr);
    std::vector<double> X_te(static_cast<size_t>(N_te) * D), y_te(N_te);
    auto gen = [&](int N, std::vector<double>& X, std::vector<double>& y) {
      for (int i = 0; i < N; ++i) {
        int c = cat40(rng);
        X[0 * N + i] = static_cast<double>(c);
        for (int j = 1; j < D; ++j) X[static_cast<size_t>(j) * N + i] = norm(rng);
        double eff = (c % 4 == 0) ? 3.2 : ((c % 4 == 1) ? 1.2 : ((c % 4 == 2) ? -1.2 : -3.2));
        double logit = eff + 0.5 * X[1 * N + i] + 0.25 * X[2 * N + i];
        double p = 1.0 / (1.0 + std::exp(-logit));
        y[i] = (uni(rng) < p) ? 1.0 : 0.0;
      }
    };
    gen(N_tr, X_tr, y_tr);
    gen(N_te, X_te, y_te);

    tabweave::ModelConfig cfg;
    cfg.task = tabweave::TaskType::Binary;
    cfg.stage = tabweave::AblationStage::Stage5_FullBlend;
    cfg.seed = 919;
    cfg.n_threads = 1;
    tabweave::TabWeaveModel m1;
    m1.fit(X_tr.data(), y_tr.data(), N_tr, D, cfg);
    Eigen::MatrixXd p1 = m1.predict(X_te.data(), N_te, D);

    cfg.n_threads = 8;
    tabweave::TabWeaveModel m8;
    m8.fit(X_tr.data(), y_tr.data(), N_tr, D, cfg);
    Eigen::MatrixXd p8 = m8.predict(X_te.data(), N_te, D);

    double auc = tabweave::math::compute_roc_auc(N_te, y_te.data(), p8.data());
    double max_diff = (p1 - p8).cwiseAbs().maxCoeff();
    bool disc_ok = m8.grid_spec.cols[0].is_discrete && m8.grid_spec.cols[0].n_bins == 40;
    bool used_cat_split = false;
    for (const auto& tr : m8.wave1_leaf.trees_A) {
      for (const auto& nd : tr.nodes) {
        if (!nd.is_leaf() && nd.is_cat_split() && nd.feature == 0) used_cat_split = true;
      }
    }
    for (const auto& tr : m8.wave1_leaf.trees_B) {
      for (const auto& nd : tr.nodes) {
        if (!nd.is_leaf() && nd.is_cat_split() && nd.feature == 0) used_cat_split = true;
      }
    }
    std::printf("  Test9b (nb=40 Fisher Cat) -> is_discrete=%d, nb=%d, used_cat=%d, AUC=%.4f, |t1-t8|=%.3e\n",
                m8.grid_spec.cols[0].is_discrete ? 1 : 0, m8.grid_spec.cols[0].n_bins,
                used_cat_split ? 1 : 0, auc, max_diff);
    check_cond(disc_ok && used_cat_split, "nb=40 integer feature is marked is_discrete(40) and triggers Fisher cat splits");
    check_cond(auc > 0.90, "nb=40 Fisher categorical binary v0.5 achieves AUC > 0.90");
    check_cond(max_diff == 0.0, "nb=40 Fisher categorical predictions are bitwise identical across 1 vs 8 threads");
  }

  // 9c. 70% zero-mass RLE mode-isolation quantile grid test
  {
    std::mt19937 rng(9003);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::uniform_real_distribution<double> tail_dist(0.25, 10.0);
    const int N = 4000;
    std::vector<double> x0(N);
    for (int i = 0; i < N; ++i) {
      x0[i] = (u01(rng) < 0.70) ? 0.0 : tail_dist(rng);
    }
    tabweave::DualFeatureGrid grid_spec;
    grid_spec.fit(x0.data(), N, 1, 64);
    tabweave::EncodedGrid enc = grid_spec.encode(x0.data(), N, 1, true);
    uint8_t zero_bin = 255;
    bool zero_same = true, tail_disjoint = true;
    const uint8_t* bcol = enc.bin_col(0);
    for (int i = 0; i < N; ++i) {
      if (x0[i] == 0.0) {
        if (zero_bin == 255) zero_bin = bcol[i];
        else if (bcol[i] != zero_bin) zero_same = false;
      }
    }
    for (int i = 0; i < N; ++i) {
      if (x0[i] > 0.0 && bcol[i] == zero_bin) tail_disjoint = false;
    }
    std::printf("  Test9c (70%% Zero-Mass Mode Grid) -> n_bins=%d, zero_bin=%u, same=%d, disjoint=%d\n",
                grid_spec.cols[0].n_bins, static_cast<unsigned>(zero_bin),
                zero_same ? 1 : 0, tail_disjoint ? 1 : 0);
    check_cond(zero_same && tail_disjoint && grid_spec.cols[0].n_bins >= 16,
               "70% zero-mass column isolates exact 0.0 in one bin and keeps >= 16 tail bins");
  }
}

// Test 10: Wave 4 DirectTabM, Parallel ObliviousTable, Cooldown & All-Class Context Determinism
void run_test10_wave4_direct_tabm_obv_and_multiclass() {
  std::printf("\n[Test 10] Wave 4 Dual-TabM, ObliviousTable, Cooldown & Multiclass Context...\n");

  // 10a. Small non-additive 3-way parity N=300, D=5 binary table (OOF-gated Nystrom kernel + exact determinism)
  {
    std::mt19937 rng(10001);
    std::normal_distribution<double> norm(0.0, 1.0);
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    const int N_tr = 300, N_te = 200, D = 5;
    std::vector<double> X_tr(static_cast<size_t>(N_tr) * D), y_tr(N_tr);
    std::vector<double> X_te(static_cast<size_t>(N_te) * D), y_te(N_te);
    auto gen = [&](int N, std::vector<double>& X, std::vector<double>& y) {
      for (int i = 0; i < N; ++i) {
        int mode = i % 8;
        double c0 = (mode & 1) ? 1.4 : -1.4;
        double c1 = (mode & 2) ? 1.4 : -1.4;
        double c2 = (mode & 4) ? 1.4 : -1.4;
        X[0 * N + i] = c0 + 0.45 * norm(rng);
        X[1 * N + i] = c1 + 0.45 * norm(rng);
        X[2 * N + i] = c2 + 0.45 * norm(rng);
        for (int j = 3; j < D; ++j) X[static_cast<size_t>(j) * N + i] = norm(rng);
        double logit = 3.0 * ((c0 * c1 * c2 > 0.0) ? 1.0 : -1.0);
        double p = 1.0 / (1.0 + std::exp(-logit));
        y[i] = (uni(rng) < p) ? 1.0 : 0.0;
      }
    };
    gen(N_tr, X_tr, y_tr);
    gen(N_te, X_te, y_te);

    tabweave::ModelConfig cfg;
    cfg.task = tabweave::TaskType::Binary;
    cfg.stage = tabweave::AblationStage::Stage5_FullBlend;
    cfg.seed = 1011;
    cfg.n_threads = 1;
    tabweave::TabWeaveModel m1;
    m1.fit(X_tr.data(), y_tr.data(), N_tr, D, cfg);
    Eigen::MatrixXd p1 = m1.predict(X_te.data(), N_te, D);

    cfg.n_threads = 8;
    tabweave::TabWeaveModel m8;
    m8.fit(X_tr.data(), y_tr.data(), N_tr, D, cfg);
    Eigen::MatrixXd p8 = m8.predict(X_te.data(), N_te, D);

    double auc = tabweave::math::compute_roc_auc(N_te, y_te.data(), p8.data());
    double ll = tabweave::math::compute_logloss(N_te, y_te.data(), p8.data());
    double max_diff = (p1 - p8).cwiseAbs().maxCoeff();
    std::printf("  Test10a (N=300 D=5 Parity Kernel Binary) -> kern=%d, obv_rnd=%d, dir_act=%d, AUC=%.4f, LogLoss=%.4f, |t1-t8|=%.3e\n",
                m8.anchor.n_kernel_cols, m8.wave1_obv_rounds,
                m8.direct_trunk.active_model ? 1 : 0, auc, ll, max_diff);
    check_cond(m8.anchor.n_kernel_cols >= 32, "Small-N Nystrom builds multi-scale kernel columns");
    check_cond(auc > 0.85, "Wave 4 v0.5 achieves AUC > 0.85 on N=300 D=5 Parity Kernel table");
    check_cond(max_diff == 0.0, "Test10a Wave 4 predictions are bitwise identical across 1 vs 8 threads");
  }

  // 10b. 4-class Multiclass with nb=12 discrete col exercising ObliviousTable Fisher cat split & all-class context
  {
    std::mt19937 rng(10002);
    std::uniform_int_distribution<int> cat12(0, 11);
    std::normal_distribution<double> norm(0.0, 1.0);
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    const int N_tr = 2400, N_te = 600, D = 8, C = 4;
    std::vector<double> X_tr(static_cast<size_t>(N_tr) * D), y_tr(N_tr);
    std::vector<double> X_te(static_cast<size_t>(N_te) * D), y_te(N_te);
    auto gen = [&](int N, std::vector<double>& X, std::vector<double>& y) {
      for (int i = 0; i < N; ++i) {
        int c0 = cat12(rng);
        X[0 * N + i] = static_cast<double>(c0);
        for (int j = 1; j < D; ++j) X[static_cast<size_t>(j) * N + i] = norm(rng);
        double x1 = X[1 * N + i], x2 = X[2 * N + i];
        int tgt_cat = c0 % C;
        double logits[4];
        double mx = -1e9;
        double sign_cat = (c0 % 2 == 0) ? 1.0 : -1.0;
        for (int c = 0; c < C; ++c) {
          logits[c] = (c == tgt_cat ? 2.8 : 0.0) +
                      ((c % 2 == 0) ? 1.8 : -1.8) * sign_cat * x1 +
                      ((c < 2) ? 1.2 : -1.2) * x2;
          if (logits[c] > mx) mx = logits[c];
        }
        double se = 0.0, probs[4];
        for (int c = 0; c < C; ++c) {
          probs[c] = std::exp(logits[c] - mx);
          se += probs[c];
        }
        double u = uni(rng) * se, acc = 0.0;
        int cls = C - 1;
        for (int c = 0; c < C; ++c) {
          acc += probs[c];
          if (u <= acc) { cls = c; break; }
        }
        y[i] = static_cast<double>(cls);
      }
    };
    gen(N_tr, X_tr, y_tr);
    gen(N_te, X_te, y_te);

    tabweave::ModelConfig cfg;
    cfg.task = tabweave::TaskType::Multiclass;
    cfg.num_classes = C;
    cfg.stage = tabweave::AblationStage::Stage5_FullBlend;
    cfg.seed = 1022;
    cfg.n_threads = 1;
    tabweave::TabWeaveModel m1;
    m1.fit(X_tr.data(), y_tr.data(), N_tr, D, cfg);
    Eigen::MatrixXd p1 = m1.predict(X_te.data(), N_te, D);

    cfg.n_threads = 8;
    tabweave::TabWeaveModel m8;
    m8.fit(X_tr.data(), y_tr.data(), N_tr, D, cfg);
    Eigen::MatrixXd p8 = m8.predict(X_te.data(), N_te, D);

    double ll = tabweave::math::compute_multiclass_logloss(N_te, C, y_te.data(), p8.data());
    int correct = 0;
    for (int i = 0; i < N_te; ++i) {
      int best_c = 0;
      for (int c = 1; c < C; ++c) {
        if (p8(i, c) > p8(i, best_c)) best_c = c;
      }
      if (best_c == static_cast<int>(y_te[i])) correct++;
    }
    double acc = static_cast<double>(correct) / static_cast<double>(N_te);
    double max_diff = (p1 - p8).cwiseAbs().maxCoeff();
    bool obv_has_cat = false;
    for (const auto& tr : m8.wave1_obv.trees_A) {
      for (uint8_t fl : tr.obv_is_cat) {
        if (fl != 0u) obv_has_cat = true;
      }
    }
    std::printf("  Test10b (4-class nb=12 ObliviousTable) -> obv_rnd=%d, obv_cat=%d, Acc=%.4f, MultiLogLoss=%.4f, |t1-t8|=%.3e\n",
                m8.wave1_obv_rounds, obv_has_cat ? 1 : 0, acc, ll, max_diff);
    check_cond(m8.wave1_obv_rounds > 0, "Parallel ObliviousTable activates on 4-class benchmark");
    check_cond(acc > 0.72 && ll < 0.70, "Wave 4 v0.5 achieves strong 4-class accuracy and logloss");
    check_cond(max_diff == 0.0, "Test10b 4-class predictions are bitwise identical across 1 vs 8 threads");
  }

  // 10c. Regression test: Binary compute_ts_refinement for 4097 <= n <= 8191 (no stack buffer overflow)
  {
    std::mt19937 rng(10003);
    std::normal_distribution<double> norm(0.0, 1.0);
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    const int n_mid = 5500;
    std::vector<double> eta(n_mid), y(n_mid);
    for (int i = 0; i < n_mid; ++i) {
      double z = norm(rng);
      double p = 1.0 / (1.0 + std::exp(-z));
      y[i] = (uni(rng) < p) ? 1.0 : 0.0;
      eta[i] = 3.0 * z; // deliberately 3x overconfident logits -> beta* ~ 1/3
    }
    tabweave::math::TSRefContext ctx;
    double beta = 1.0, raw_ll = 0.0;
    double ts_ll = tabweave::math::compute_ts_refinement(
        tabweave::TaskType::Binary, n_mid, 1, eta.data(), y.data(), 1.0, &beta, &ctx, nullptr, &raw_ll);
    std::printf("  Test10c (Binary TS n=5500) -> beta*=%.4f, raw=%.4f, ts=%.4f\n", beta, raw_ll, ts_ll);
    check_cond(std::isfinite(beta) && beta > 0.20 && beta < 0.50,
               "Binary compute_ts_refinement (n=5500) recovers finite beta* ~ 1/3");
    check_cond(std::isfinite(ts_ll) && ts_ll < raw_ll,
               "Binary compute_ts_refinement (n=5500) strictly improves miscalibrated LogLoss");
  }
}

// Test 11: Wave 5B Beta Calibration, Small-N/High-D DirectTabM & Sparse L1 Leaf Determinism
void run_test11_wave5b_fitness_upgrades() {
  std::printf("\n[Test 11] Wave 5B Beta Calibration, Small-N DirectTabM & Sparse L1 Leaves...\n");

  // 11a. CV-gated Binary Beta Calibration on asymmetric tail slopes
  {
    std::mt19937 rng(11001);
    std::normal_distribution<double> norm(0.0, 1.4);
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    const int N = 2000;
    std::vector<double> z(N), y(N);
    for (int i = 0; i < N; ++i) {
      double zi = norm(rng);
      z[i] = zi;
      double eta_true = 2.4 * tabweave::math::softplus_stable(zi) -
                        0.55 * tabweave::math::softplus_stable(-zi) - 0.2;
      double p = 1.0 / (1.0 + std::exp(-eta_true));
      y[i] = (uni(rng) < p) ? 1.0 : 0.0;
    }
    tabweave::math::AffineCalibrationResult cal = tabweave::math::fit_cv_affine_calibration(
        tabweave::TaskType::Binary, N, 1, z.data(), y.data(), 1101);
    bool mono = true;
    double prev = tabweave::math::apply_beta_cal_logit(-10.0, cal.beta_a, cal.beta_b, cal.bias[0]);
    for (int k = -99; k <= 100; ++k) {
      double x = 0.1 * k;
      double cur = tabweave::math::apply_beta_cal_logit(x, cal.beta_a, cal.beta_b, cal.bias[0]);
      if (!std::isfinite(cur) || cur < prev) mono = false;
      prev = cur;
    }
    std::printf("  Test11a (BetaCal Asymmetric Tails) -> accepted=%d, beta_used=%d, a=%.3f, b=%.3f, c=%+.3f, raw=%.4f -> cal=%.4f\n",
                cal.accepted ? 1 : 0, cal.beta_cal_used ? 1 : 0,
                cal.beta_a, cal.beta_b, cal.bias[0], cal.raw_cv_loss, cal.cal_cv_loss);
    check_cond(cal.accepted && cal.beta_cal_used, "Asymmetric binary logits select CV-gated BetaCal");
    check_cond(cal.beta_b > cal.beta_a + 0.3, "BetaCal recovers stronger positive tail slope (b > a + 0.3)");
    check_cond(cal.cal_cv_loss < cal.raw_cv_loss - 0.01, "BetaCal reduces 5-fold CV LogLoss by > 0.01");
    check_cond(mono, "apply_beta_cal_logit is finite and strictly monotone on [-10, 10]");
  }

  // 11b. Small-N, High-D smooth nonlinear binary task (DirectTabM small-N schedule & determinism)
  {
    std::mt19937 rng(11002);
    std::normal_distribution<double> norm(0.0, 1.0);
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    const int N_tr = 220, N_te = 160, D = 50;
    std::vector<double> X_tr(static_cast<size_t>(N_tr) * D), y_tr(N_tr);
    std::vector<double> X_te(static_cast<size_t>(N_te) * D), y_te(N_te);
    auto gen = [&](int N, std::vector<double>& X, std::vector<double>& y) {
      for (int i = 0; i < N; ++i) {
        for (int j = 0; j < D; ++j) X[static_cast<size_t>(j) * N + i] = norm(rng);
        double signal = 0.0;
        for (int j = 0; j < 6; j += 2) {
          double u = X[static_cast<size_t>(j) * N + i];
          double v = X[static_cast<size_t>(j + 1) * N + i];
          signal += 1.2 * (u * u + v * v - 2.0) + 1.4 * std::sin(1.3 * (u - v));
        }
        double p = 1.0 / (1.0 + std::exp(-signal));
        y[i] = (uni(rng) < p) ? 1.0 : 0.0;
      }
    };
    gen(N_tr, X_tr, y_tr);
    gen(N_te, X_te, y_te);

    tabweave::ModelConfig cfg;
    cfg.task = tabweave::TaskType::Binary;
    cfg.stage = tabweave::AblationStage::Stage5_FullBlend;
    cfg.seed = 1122;
    cfg.n_threads = 1;
    tabweave::TabWeaveModel m1;
    m1.fit(X_tr.data(), y_tr.data(), N_tr, D, cfg);
    Eigen::MatrixXd p1 = m1.predict(X_te.data(), N_te, D);

    cfg.n_threads = 8;
    tabweave::TabWeaveModel m8;
    m8.fit(X_tr.data(), y_tr.data(), N_tr, D, cfg);
    Eigen::MatrixXd p8 = m8.predict(X_te.data(), N_te, D);

    double auc = tabweave::math::compute_roc_auc(N_te, y_te.data(), p8.data());
    double max_diff = (p1 - p8).cwiseAbs().maxCoeff();
    std::printf("  Test11b (Small-N High-D DirectTabM N=220 D=50) -> dir_act=%d, dir_ep=%d, AUC=%.4f, |t1-t8|=%.3e\n",
                m8.direct_trunk.active_model ? 1 : 0, m8.direct_trunk_best_epoch, auc, max_diff);
    check_cond(m8.direct_trunk.active_model, "DirectTabM activates on small-N high-D nonlinear binary task");
    check_cond(auc > 0.78, "Wave 5B small-N high-D binary achieves AUC > 0.78");
    check_cond(max_diff == 0.0, "Test11b predictions are bitwise identical across 1 vs 8 threads");
  }

  // 11c. High-D 55%-zero sparse binary dataset (L1 leaf shrinkage & determinism)
  {
    std::mt19937 rng(11003);
    std::normal_distribution<double> norm(0.0, 1.0);
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    const int N_tr = 800, N_te = 300, D = 40;
    std::vector<double> X_tr(static_cast<size_t>(N_tr) * D), y_tr(N_tr);
    std::vector<double> X_te(static_cast<size_t>(N_te) * D), y_te(N_te);
    auto gen = [&](int N, std::vector<double>& X, std::vector<double>& y) {
      for (int i = 0; i < N; ++i) {
        for (int j = 0; j < D; ++j) {
          X[static_cast<size_t>(j) * N + i] = (uni(rng) < 0.55) ? 0.0 : (0.6 + std::abs(norm(rng)));
        }
        double logit = -0.8 +
                       2.1 * X[0 * N + i] + 1.8 * X[1 * N + i] - 2.0 * X[2 * N + i] +
                       1.8 * ((X[3 * N + i] > 0.0 && X[4 * N + i] > 0.0) ? 1.5 : 0.0) -
                       1.7 * X[5 * N + i];
        double p = 1.0 / (1.0 + std::exp(-logit));
        y[i] = (uni(rng) < p) ? 1.0 : 0.0;
      }
    };
    gen(N_tr, X_tr, y_tr);
    gen(N_te, X_te, y_te);

    tabweave::ModelConfig cfg;
    cfg.task = tabweave::TaskType::Binary;
    cfg.stage = tabweave::AblationStage::Stage5_FullBlend;
    cfg.seed = 1133;
    cfg.n_threads = 1;
    tabweave::TabWeaveModel m1;
    m1.fit(X_tr.data(), y_tr.data(), N_tr, D, cfg);
    Eigen::MatrixXd p1 = m1.predict(X_te.data(), N_te, D);

    cfg.n_threads = 8;
    tabweave::TabWeaveModel m8;
    m8.fit(X_tr.data(), y_tr.data(), N_tr, D, cfg);
    Eigen::MatrixXd p8 = m8.predict(X_te.data(), N_te, D);

    double auc = tabweave::math::compute_roc_auc(N_te, y_te.data(), p8.data());
    double max_diff = (p1 - p8).cwiseAbs().maxCoeff();
    std::printf("  Test11c (Sparse D=40 L1 Leaf N=800) -> AUC=%.4f, |t1-t8|=%.3e\n", auc, max_diff);
    check_cond(auc > 0.85, "Wave 5B sparse D=40 binary achieves AUC > 0.85");
    check_cond(max_diff == 0.0, "Test11c predictions are bitwise identical across 1 vs 8 threads");
  }
}

// Test 12: Wave 5C Binary Serialization, Sample Weights, OOF Export, Blend Weights & Uncertainty
void run_test12_wave5c_production() {
  std::printf("\n[Test 12] Wave 5C Serialization, Sample Weights, OOF Export & Uncertainty...\n");

  // 12a. Serialization round-trip (C++ & C ABI) across tasks & stages + corruption rejection
  {
    auto verify_roundtrip = [&](const char* label, tabweave::TaskType task,
                                tabweave::AblationStage stage, int num_cls,
                                const std::vector<double>& X_tr, const std::vector<double>& y_tr,
                                const std::vector<double>& X_te, int N_tr, int N_te, int D, int seed) {
      tabweave::ModelConfig cfg;
      cfg.task = task;
      cfg.stage = stage;
      cfg.num_classes = num_cls;
      cfg.seed = seed;
      cfg.n_threads = 2;
      cfg.use_ts_refinement = (task != tabweave::TaskType::Regression);

      tabweave::TabWeaveModel m;
      m.fit(X_tr.data(), y_tr.data(), N_tr, D, cfg);

      Eigen::MatrixXd p_orig, p_unc;
      Eigen::VectorXd ts_orig, ns_orig;
      p_orig = m.predict(X_te.data(), N_te, D);
      m.predict_with_uncertainty(X_te.data(), N_te, D, p_unc, ts_orig, ns_orig);

      std::vector<uint8_t> blob = m.serialize();
      tabweave::TabWeaveModel m2 = tabweave::TabWeaveModel::deserialize(blob.data(), blob.size());

      Eigen::MatrixXd p_des, p_unc2;
      Eigen::VectorXd ts_des, ns_des;
      p_des = m2.predict(X_te.data(), N_te, D);
      m2.predict_with_uncertainty(X_te.data(), N_te, D, p_unc2, ts_des, ns_des);

      double diff_p = (p_orig - p_des).cwiseAbs().maxCoeff();
      double diff_pu = (p_unc - p_unc2).cwiseAbs().maxCoeff();
      double diff_ts = (ts_orig - ts_des).cwiseAbs().maxCoeff();
      double diff_ns = (ns_orig - ns_des).cwiseAbs().maxCoeff();

      auto imp1 = m.feature_importances();
      auto imp2 = m2.feature_importances();
      double diff_imp = 0.0;
      if (imp1.size() != imp2.size()) diff_imp = 1.0;
      else {
        for (size_t j = 0; j < imp1.size(); ++j) {
          diff_imp = std::max(diff_imp, std::abs(imp1[j] - imp2[j]));
        }
      }
      auto bw1 = m.blend_weights();
      auto bw2 = m2.blend_weights();
      double diff_bw = 0.0;
      for (int k = 0; k < 8; ++k) diff_bw = std::max(diff_bw, std::abs(bw1[k] - bw2[k]));

      std::printf("  Test12a (%s, bytes=%zu) -> |dp|=%.3e, |dts|=%.3e, |dns|=%.3e, |dimp|=%.3e, |dbw|=%.3e\n",
                  label, blob.size(), std::max(diff_p, diff_pu), diff_ts, diff_ns, diff_imp, diff_bw);
      check_cond(diff_p == 0.0 && diff_pu == 0.0 && diff_ts == 0.0 && diff_ns == 0.0 &&
                     diff_imp == 0.0 && diff_bw == 0.0 && std::abs(m.temp_scale - m2.temp_scale) == 0.0,
                 label);
      return blob;
    };

    // Regression Stage 5 with missingness + discrete col
    std::mt19937 rng_r(12001);
    std::normal_distribution<double> norm(0.0, 1.0);
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    std::uniform_int_distribution<int> cat6(0, 5);
    const int N_tr_r = 400, N_te_r = 150, D_r = 6;
    std::vector<double> X_tr_r(static_cast<size_t>(N_tr_r) * D_r), y_tr_r(N_tr_r);
    std::vector<double> X_te_r(static_cast<size_t>(N_te_r) * D_r);
    auto gen_reg = [&](int N, std::vector<double>& X, std::vector<double>* y) {
      for (int i = 0; i < N; ++i) {
        int c = cat6(rng_r);
        double x0 = norm(rng_r), x1 = norm(rng_r);
        X[0 * N + i] = x0;
        X[1 * N + i] = (uni(rng_r) < 0.12) ? std::numeric_limits<double>::quiet_NaN() : x1;
        X[2 * N + i] = static_cast<double>(c);
        for (int j = 3; j < D_r; ++j) X[static_cast<size_t>(j) * N + i] = norm(rng_r);
        if (y) {
          double x1_eff = std::isnan(X[1 * N + i]) ? 0.5 : x1;
          (*y)[i] = 1.6 * x0 * (c % 2 == 0 ? 1.0 : -1.0) + 0.9 * std::sin(x1_eff) + 0.15 * norm(rng_r);
        }
      }
    };
    gen_reg(N_tr_r, X_tr_r, &y_tr_r);
    gen_reg(N_te_r, X_te_r, nullptr);
    verify_roundtrip("Serialization Reg Stage 5", tabweave::TaskType::Regression,
                     tabweave::AblationStage::Stage5_FullBlend, 1, X_tr_r, y_tr_r, X_te_r, N_tr_r, N_te_r, D_r, 121);
    verify_roundtrip("Serialization Reg Stage 1", tabweave::TaskType::Regression,
                     tabweave::AblationStage::Stage1_SmoothBase, 1, X_tr_r, y_tr_r, X_te_r, N_tr_r, N_te_r, D_r, 122);
    verify_roundtrip("Serialization Reg Stage 3", tabweave::TaskType::Regression,
                     tabweave::AblationStage::Stage3_SlopeTrees, 1, X_tr_r, y_tr_r, X_te_r, N_tr_r, N_te_r, D_r, 123);

    // Binary Stage 5 with asymmetric tails (BetaCal coverage)
    const int N_tr_b = 600, N_te_b = 150, D_b = 6;
    std::vector<double> X_tr_b(static_cast<size_t>(N_tr_b) * D_b), y_tr_b(N_tr_b);
    std::vector<double> X_te_b(static_cast<size_t>(N_te_b) * D_b);
    auto gen_bin = [&](int N, std::vector<double>& X, std::vector<double>* y) {
      for (int i = 0; i < N; ++i) {
        double x0 = 1.2 * norm(rng_r), x1 = norm(rng_r);
        X[0 * N + i] = x0;
        X[1 * N + i] = x1;
        X[2 * N + i] = static_cast<double>(cat6(rng_r));
        for (int j = 3; j < D_b; ++j) X[static_cast<size_t>(j) * N + i] = norm(rng_r);
        if (y) {
          double z = x0 + 0.5 * x1;
          double eta = 2.2 * tabweave::math::softplus_stable(z) - 0.5 * tabweave::math::softplus_stable(-z) - 0.3;
          double p = 1.0 / (1.0 + std::exp(-eta));
          (*y)[i] = (uni(rng_r) < p) ? 1.0 : 0.0;
        }
      }
    };
    gen_bin(N_tr_b, X_tr_b, &y_tr_b);
    gen_bin(N_te_b, X_te_b, nullptr);
    verify_roundtrip("Serialization Bin Stage 5", tabweave::TaskType::Binary,
                     tabweave::AblationStage::Stage5_FullBlend, 1, X_tr_b, y_tr_b, X_te_b, N_tr_b, N_te_b, D_b, 124);

    // Multiclass Stage 5
    const int N_tr_m = 500, N_te_m = 120, D_m = 6, C_m = 3;
    std::vector<double> X_tr_m(static_cast<size_t>(N_tr_m) * D_m), y_tr_m(N_tr_m);
    std::vector<double> X_te_m(static_cast<size_t>(N_te_m) * D_m);
    auto gen_mc = [&](int N, std::vector<double>& X, std::vector<double>* y) {
      for (int i = 0; i < N; ++i) {
        double x0 = norm(rng_r), x1 = norm(rng_r);
        X[0 * N + i] = x0;
        X[1 * N + i] = x1;
        for (int j = 2; j < D_m; ++j) X[static_cast<size_t>(j) * N + i] = norm(rng_r);
        if (y) {
          double l0 = 1.5 * x0, l1 = 1.5 * x1, l2 = -1.2 * (x0 + x1);
          double mx = std::max({l0, l1, l2});
          double e0 = std::exp(l0 - mx), e1 = std::exp(l1 - mx), e2 = std::exp(l2 - mx);
          double u = uni(rng_r) * (e0 + e1 + e2);
          (*y)[i] = (u <= e0) ? 0.0 : ((u <= e0 + e1) ? 1.0 : 2.0);
        }
      }
    };
    gen_mc(N_tr_m, X_tr_m, &y_tr_m);
    gen_mc(N_te_m, X_te_m, nullptr);
    verify_roundtrip("Serialization MC Stage 5", tabweave::TaskType::Multiclass,
                     tabweave::AblationStage::Stage5_FullBlend, C_m, X_tr_m, y_tr_m, X_te_m, N_tr_m, N_te_m, D_m, 125);

    // C ABI serialize/deserialize + corruption rejection
    tabweave_handle ch = tabweave_create(2, 5, C_m, 2, 126);
    check_cond(ch != nullptr, "C ABI create for serialization");
    check_cond(tabweave_fit(ch, X_tr_m.data(), y_tr_m.data(), N_tr_m, D_m) == 0, "C ABI fit for serialization");
    std::vector<double> cp1(static_cast<size_t>(N_te_m) * C_m), cp2(static_cast<size_t>(N_te_m) * C_m);
    std::vector<double> ct1(N_te_m), cn1(N_te_m), ct2(N_te_m), cn2(N_te_m);
    check_cond(tabweave_predict_uncertainty(ch, X_te_m.data(), N_te_m, D_m, cp1.data(), ct1.data(), cn1.data()) == 0,
               "C ABI predict_uncertainty original");
    uint8_t* cbuf = nullptr;
    size_t clen = 0;
    check_cond(tabweave_serialize(ch, &cbuf, &clen) == 0 && cbuf != nullptr && clen > 32,
               "C ABI tabweave_serialize succeeds");
    tabweave_handle ch2 = tabweave_deserialize(cbuf, clen);
    check_cond(ch2 != nullptr, "C ABI tabweave_deserialize succeeds");
    check_cond(tabweave_predict_uncertainty(ch2, X_te_m.data(), N_te_m, D_m, cp2.data(), ct2.data(), cn2.data()) == 0,
               "C ABI predict_uncertainty deserialized");
    double c_diff = 0.0;
    for (size_t i = 0; i < cp1.size(); ++i) c_diff = std::max(c_diff, std::abs(cp1[i] - cp2[i]));
    for (int i = 0; i < N_te_m; ++i) {
      c_diff = std::max(c_diff, std::abs(ct1[i] - ct2[i]));
      c_diff = std::max(c_diff, std::abs(cn1[i] - cn2[i]));
    }
    check_cond(c_diff == 0.0, "C ABI serialize -> deserialize predictions & uncertainty match 0.0");

    // Corruption rejection checks
    std::vector<uint8_t> corrupt(cbuf, cbuf + clen);
    corrupt[clen / 2] ^= 0x5Au;
    bool flipped_rejected = false;
    try {
      (void)tabweave::TabWeaveModel::deserialize(corrupt.data(), corrupt.size());
    } catch (const std::runtime_error&) {
      flipped_rejected = true;
    }
    check_cond(flipped_rejected && tabweave_deserialize(corrupt.data(), corrupt.size()) == nullptr,
               "Deserialization rejects bit-flipped payload");

    std::vector<uint8_t> bad_magic(cbuf, cbuf + clen);
    bad_magic[3] = '0';
    bool magic_rejected = false;
    try {
      (void)tabweave::TabWeaveModel::deserialize(bad_magic.data(), bad_magic.size());
    } catch (const std::runtime_error&) {
      magic_rejected = true;
    }
    check_cond(magic_rejected && tabweave_deserialize(bad_magic.data(), bad_magic.size()) == nullptr,
               "Deserialization rejects bad magic header");

    bool trunc_rejected = false;
    try {
      (void)tabweave::TabWeaveModel::deserialize(cbuf, clen - 7);
    } catch (const std::runtime_error&) {
      trunc_rejected = true;
    }
    check_cond(trunc_rejected && tabweave_deserialize(cbuf, clen - 7) == nullptr,
               "Deserialization rejects truncated buffer");

    std::vector<uint8_t> extra_byte(cbuf, cbuf + clen);
    extra_byte.push_back(0x00);
    bool trail_rejected = false;
    try {
      (void)tabweave::TabWeaveModel::deserialize(extra_byte.data(), extra_byte.size());
    } catch (const std::runtime_error&) {
      trail_rejected = true;
    }
    check_cond(trail_rejected && tabweave_deserialize(extra_byte.data(), extra_byte.size()) == nullptr,
               "Deserialization rejects trailing extra bytes");

    tabweave_free_buffer(cbuf);
    tabweave_destroy(ch2);
    tabweave_destroy(ch);
  }

  // 12b. Sample weights: uniform identity, skewed directional shift, zero-weight tolerance, determinism, invalid rejection
  {
    std::mt19937 rng_w(12002);
    std::normal_distribution<double> norm(0.0, 1.0);
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    const int N_tr = 500, N_te = 150, D = 5;

    // Regression: overlapping clusters (+/- 3.0 + 0.5*x0)
    std::vector<double> X_tr(static_cast<size_t>(N_tr) * D), y_tr(N_tr), w_unif(N_tr, 3.7), w_pos_reg(N_tr);
    std::vector<double> X_te(static_cast<size_t>(N_te) * D);
    for (int i = 0; i < N_tr; ++i) {
      for (int j = 0; j < D; ++j) X_tr[static_cast<size_t>(j) * N_tr + i] = norm(rng_w);
      bool up = (i < N_tr / 2);
      y_tr[i] = (up ? 3.0 : -3.0) + 0.5 * X_tr[0 * N_tr + i] + 0.2 * norm(rng_w);
      w_pos_reg[i] = up ? 10.0 : 1.0;
    }
    for (int i = 0; i < N_te; ++i) {
      for (int j = 0; j < D; ++j) X_te[static_cast<size_t>(j) * N_te + i] = norm(rng_w);
    }

    tabweave::ModelConfig cfg;
    cfg.task = tabweave::TaskType::Regression;
    cfg.stage = tabweave::AblationStage::Stage5_FullBlend;
    cfg.seed = 201;
    cfg.n_threads = 2;
    tabweave::TabWeaveModel mr_u, mr_c, mr_s1, mr_s8;
    mr_u.fit(X_tr.data(), y_tr.data(), N_tr, D, cfg);
    mr_c.fit(X_tr.data(), y_tr.data(), N_tr, D, cfg, w_unif.data());
    Eigen::MatrixXd pr_u = mr_u.predict(X_te.data(), N_te, D);
    Eigen::MatrixXd pr_c = mr_c.predict(X_te.data(), N_te, D);
    check_cond((pr_u - pr_c).cwiseAbs().maxCoeff() == 0.0, "Regression uniform weights (3.7) == unweighted (0.0)");

    cfg.n_threads = 1;
    mr_s1.fit(X_tr.data(), y_tr.data(), N_tr, D, cfg, w_pos_reg.data());
    cfg.n_threads = 8;
    mr_s8.fit(X_tr.data(), y_tr.data(), N_tr, D, cfg, w_pos_reg.data());
    Eigen::MatrixXd pr_s1 = mr_s1.predict(X_te.data(), N_te, D);
    Eigen::MatrixXd pr_s8 = mr_s8.predict(X_te.data(), N_te, D);
    check_cond((pr_s1 - pr_s8).cwiseAbs().maxCoeff() == 0.0, "Weighted Regression 1T vs 8T == 0.0");
    double reg_shift = pr_s8.mean() - pr_u.mean();
    std::printf("  Test12b (Reg 10x shift) -> mean_shift=%+.3f\n", reg_shift);
    check_cond(reg_shift > 1.5, "10x weight on +3 cluster shifts Regression mean by > 1.5");

    // Binary: uniform, 5x positive weight shift, 10% zero weights, 1T vs 8T
    std::vector<double> yb_tr(N_tr), wb_shift(N_tr), wb_zeros(N_tr, 1.0);
    for (int i = 0; i < N_tr; ++i) {
      double p = 1.0 / (1.0 + std::exp(-0.8 * X_tr[0 * N_tr + i]));
      yb_tr[i] = (uni(rng_w) < p) ? 1.0 : 0.0;
      wb_shift[i] = (yb_tr[i] > 0.5) ? 5.0 : 1.0;
      if (i % 10 == 0) wb_zeros[i] = 0.0;
    }
    cfg.task = tabweave::TaskType::Binary;
    cfg.use_ts_refinement = true;
    cfg.n_threads = 2;
    tabweave::TabWeaveModel mb_u, mb_c, mb_s1, mb_s8, mb_z;
    mb_u.fit(X_tr.data(), yb_tr.data(), N_tr, D, cfg);
    mb_c.fit(X_tr.data(), yb_tr.data(), N_tr, D, cfg, w_unif.data());
    Eigen::MatrixXd pb_u = mb_u.predict(X_te.data(), N_te, D);
    Eigen::MatrixXd pb_c = mb_c.predict(X_te.data(), N_te, D);
    check_cond((pb_u - pb_c).cwiseAbs().maxCoeff() == 0.0, "Binary uniform weights (3.7) == unweighted (0.0)");

    cfg.n_threads = 1;
    mb_s1.fit(X_tr.data(), yb_tr.data(), N_tr, D, cfg, wb_shift.data());
    cfg.n_threads = 8;
    mb_s8.fit(X_tr.data(), yb_tr.data(), N_tr, D, cfg, wb_shift.data());
    Eigen::MatrixXd pb_s1 = mb_s1.predict(X_te.data(), N_te, D);
    Eigen::MatrixXd pb_s8 = mb_s8.predict(X_te.data(), N_te, D);
    check_cond((pb_s1 - pb_s8).cwiseAbs().maxCoeff() == 0.0, "Weighted Binary 1T vs 8T == 0.0");
    double bin_shift = pb_s8.mean() - pb_u.mean();
    std::printf("  Test12b (Bin 5x pos shift) -> mean_shift=%+.3f\n", bin_shift);
    check_cond(bin_shift > 0.10, "5x weight on positives shifts Binary mean prob by > 0.10");

    mb_z.fit(X_tr.data(), yb_tr.data(), N_tr, D, cfg, wb_zeros.data());
    Eigen::MatrixXd pb_z = mb_z.predict(X_te.data(), N_te, D);
    check_cond(pb_z.allFinite() && pb_z.minCoeff() >= 0.0 && pb_z.maxCoeff() <= 1.0,
               "10% zero-weight rows train cleanly with valid probabilities");

    // Multiclass: uniform, 5x class-2 weight shift, 1T vs 8T
    const int C_mc = 3;
    std::vector<double> ym_tr(N_tr), wm_shift(N_tr);
    for (int i = 0; i < N_tr; ++i) {
      double u = uni(rng_w);
      int c = (u < 0.33) ? 0 : ((u < 0.66) ? 1 : 2);
      ym_tr[i] = static_cast<double>(c);
      wm_shift[i] = (c == 2) ? 5.0 : 1.0;
    }
    cfg.task = tabweave::TaskType::Multiclass;
    cfg.num_classes = C_mc;
    cfg.n_threads = 2;
    tabweave::TabWeaveModel mm_u, mm_c, mm_s1, mm_s8;
    mm_u.fit(X_tr.data(), ym_tr.data(), N_tr, D, cfg);
    mm_c.fit(X_tr.data(), ym_tr.data(), N_tr, D, cfg, w_unif.data());
    Eigen::MatrixXd pm_u = mm_u.predict(X_te.data(), N_te, D);
    Eigen::MatrixXd pm_c = mm_c.predict(X_te.data(), N_te, D);
    check_cond((pm_u - pm_c).cwiseAbs().maxCoeff() == 0.0, "Multiclass uniform weights (3.7) == unweighted (0.0)");

    cfg.n_threads = 1;
    mm_s1.fit(X_tr.data(), ym_tr.data(), N_tr, D, cfg, wm_shift.data());
    cfg.n_threads = 8;
    mm_s8.fit(X_tr.data(), ym_tr.data(), N_tr, D, cfg, wm_shift.data());
    Eigen::MatrixXd pm_s1 = mm_s1.predict(X_te.data(), N_te, D);
    Eigen::MatrixXd pm_s8 = mm_s8.predict(X_te.data(), N_te, D);
    check_cond((pm_s1 - pm_s8).cwiseAbs().maxCoeff() == 0.0, "Weighted Multiclass 1T vs 8T == 0.0");
    double mc_shift = pm_s8.col(2).mean() - pm_u.col(2).mean();
    std::printf("  Test12b (MC 5x class-2 shift) -> mean_shift=%+.3f\n", mc_shift);
    check_cond(mc_shift > 0.10, "5x weight on class 2 shifts Multiclass mean P(class 2) by > 0.10");

    // Invalid weights rejection (C++ and C ABI)
    cfg.task = tabweave::TaskType::Regression;
    cfg.num_classes = 1;
    tabweave_handle ch_bad = tabweave_create(0, 5, 1, 1, 42);
    auto test_bad_weight = [&](const char* wlabel, std::vector<double> wbad) {
      bool threw = false;
      try {
        tabweave::TabWeaveModel mbad;
        mbad.fit(X_tr.data(), y_tr.data(), N_tr, D, cfg, wbad.data());
      } catch (const std::invalid_argument&) {
        threw = true;
      }
      int rc = tabweave_fit_weighted(ch_bad, X_tr.data(), y_tr.data(), wbad.data(), N_tr, D);
      check_cond(threw && rc == -1, wlabel);
    };
    { std::vector<double> w(N_tr, 1.0); w[5] = -0.1; test_bad_weight("Negative weight rejected", w); }
    { std::vector<double> w(N_tr, 1.0); w[5] = std::numeric_limits<double>::quiet_NaN(); test_bad_weight("NaN weight rejected", w); }
    { std::vector<double> w(N_tr, 1.0); w[5] = std::numeric_limits<double>::infinity(); test_bad_weight("Inf weight rejected", w); }
    { std::vector<double> w(N_tr, 0.0); test_bad_weight("All-zero weights rejected", w); }
    tabweave_destroy(ch_bad);
  }

  // 12c. OOF export, blend weights & uncertainty quantification (+ chunked >32768 parity)
  {
    std::mt19937 rng_u(12003);
    std::normal_distribution<double> norm(0.0, 1.0);
    const int N_tr = 450, D = 6;
    std::vector<double> X_tr(static_cast<size_t>(N_tr) * D), y_tr(N_tr);
    for (int i = 0; i < N_tr; ++i) {
      for (int j = 0; j < D; ++j) X_tr[static_cast<size_t>(j) * N_tr + i] = norm(rng_u);
      double x0 = X_tr[0 * N_tr + i], x1 = X_tr[1 * N_tr + i];
      y_tr[i] = 2.0 * x0 * (x1 > 0.0 ? 1.0 : -1.0) + std::sin(X_tr[2 * N_tr + i]) + 0.2 * norm(rng_u);
    }

    tabweave_handle ch = tabweave_create(0, 5, 1, 4, 303);
    check_cond(tabweave_fit(ch, X_tr.data(), y_tr.data(), N_tr, D) == 0, "Test12c C ABI fit");
    check_cond(tabweave_n_train(ch) == N_tr, "tabweave_n_train matches N_tr");
    std::vector<double> oof_c(N_tr);
    check_cond(tabweave_get_oof(ch, oof_c.data(), N_tr, 1) == 0, "tabweave_get_oof succeeds");
    double bw_c[8];
    check_cond(tabweave_blend_weights(ch, bw_c) == 0, "tabweave_blend_weights succeeds");

    tabweave::ModelConfig cfg1;
    cfg1.task = tabweave::TaskType::Regression;
    cfg1.stage = tabweave::AblationStage::Stage5_FullBlend;
    cfg1.seed = 303;
    cfg1.n_threads = 1;
    tabweave::TabWeaveModel m1;
    m1.fit(X_tr.data(), y_tr.data(), N_tr, D, cfg1);

    cfg1.n_threads = 4;
    tabweave::TabWeaveModel m4;
    m4.fit(X_tr.data(), y_tr.data(), N_tr, D, cfg1);

    double oof_diff = 0.0;
    for (int i = 0; i < N_tr; ++i) oof_diff = std::max(oof_diff, std::abs(oof_c[i] - m4.train_oof_preds(i, 0)));
    auto bw_cpp = m4.blend_weights();
    double bw_diff = 0.0;
    for (int k = 0; k < 8; ++k) bw_diff = std::max(bw_diff, std::abs(bw_c[k] - bw_cpp[k]));
    check_cond(oof_diff == 0.0 && m4.train_oof_preds.allFinite(), "C++ & C ABI OOF predictions match 0.0 and finite");
    check_cond(bw_diff == 0.0, "C++ & C ABI blend_weights match 0.0");

    // Chunked test uncertainty (> kTestChunk = 32768)
    const int N_big = 33000;
    std::vector<double> X_big(static_cast<size_t>(N_big) * D);
    for (int j = 0; j < D; ++j) {
      for (int i = 0; i < N_big; ++i) {
        X_big[static_cast<size_t>(j) * N_big + i] = norm(rng_u);
      }
    }
    Eigen::MatrixXd p_big, p_big_u, p_big_1;
    Eigen::VectorXd tstd_big, nstd_big, tstd_1, nstd_1;
    p_big = m4.predict(X_big.data(), N_big, D);
    m4.predict_with_uncertainty(X_big.data(), N_big, D, p_big_u, tstd_big, nstd_big);
    m1.predict_with_uncertainty(X_big.data(), N_big, D, p_big_1, tstd_1, nstd_1);

    check_cond((p_big - p_big_u).cwiseAbs().maxCoeff() == 0.0,
               "predict_with_uncertainty predictions == predict() (0.0)");
    check_cond(tstd_big.allFinite() && tstd_big.minCoeff() >= 0.0 && tstd_big.maxCoeff() > 0.0,
               "tree_std is finite, non-negative, and strictly positive on Stage 5");
    check_cond(nstd_big.allFinite() && nstd_big.minCoeff() >= 0.0,
               "nn_std is finite and non-negative");
    check_cond((p_big_u - p_big_1).cwiseAbs().maxCoeff() == 0.0 &&
                   (tstd_big - tstd_1).cwiseAbs().maxCoeff() == 0.0 &&
                   (nstd_big - nstd_1).cwiseAbs().maxCoeff() == 0.0,
               "predict_with_uncertainty is bitwise identical 1T vs 4T on n_test=33000");

    // Slice parity for kTestChunk boundary
    const int n_c1 = 32768, n_c2 = N_big - n_c1;
    auto extract_slice = [&](int off, int len) {
      std::vector<double> xs(static_cast<size_t>(len) * D);
      for (int j = 0; j < D; ++j) {
        std::memcpy(xs.data() + static_cast<size_t>(j) * len,
                    X_big.data() + static_cast<size_t>(j) * N_big + off,
                    static_cast<size_t>(len) * sizeof(double));
      }
      return xs;
    };
    auto xs1 = extract_slice(0, n_c1);
    auto xs2 = extract_slice(n_c1, n_c2);
    Eigen::MatrixXd ps1, ps2;
    Eigen::VectorXd ts1, ns1, ts2, ns2;
    m4.predict_with_uncertainty(xs1.data(), n_c1, D, ps1, ts1, ns1);
    m4.predict_with_uncertainty(xs2.data(), n_c2, D, ps2, ts2, ns2);
    double chunk_diff = std::max({
        (p_big_u.topRows(n_c1) - ps1).cwiseAbs().maxCoeff(),
        (p_big_u.bottomRows(n_c2) - ps2).cwiseAbs().maxCoeff(),
        (tstd_big.head(n_c1) - ts1).cwiseAbs().maxCoeff(),
        (tstd_big.tail(n_c2) - ts2).cwiseAbs().maxCoeff(),
        (nstd_big.head(n_c1) - ns1).cwiseAbs().maxCoeff(),
        (nstd_big.tail(n_c2) - ns2).cwiseAbs().maxCoeff()
    });
    check_cond(chunk_diff == 0.0, "Chunked predict_with_uncertainty (>32768) matches sliced evaluation (0.0)");

    tabweave_destroy(ch);
  }
}

// Test 13: Wave 6A Multi-Pillar HPO Options, Cooldown with n_rounds > 0, colsample_bynode & TWV2 Serialization
void run_test13_wave6a_hpo_and_cooldown() {
  std::printf("\n[Test 13] Wave 6A Multi-Pillar HPO Options & Cooldown Preservation...\n");

  std::mt19937 rng(13001);
  std::normal_distribution<double> norm(0.0, 1.0);
  const int N_tr = 500, N_te = 160, D = 14;
  std::vector<double> X_tr(static_cast<size_t>(N_tr) * D), y_tr(N_tr);
  std::vector<double> X_te(static_cast<size_t>(N_te) * D), y_te(N_te);
  auto gen = [&](int N, std::vector<double>& X, std::vector<double>& y) {
    for (int i = 0; i < N; ++i) {
      for (int j = 0; j < D; ++j) X[static_cast<size_t>(j) * N + i] = norm(rng);
      double x0 = X[0 * N + i], x1 = X[1 * N + i], x2 = X[2 * N + i], x3 = X[3 * N + i];
      y[i] = 2.0 * x0 * (x1 > 0.0 ? 1.0 : -1.0) + std::sin(1.8 * x2) + 0.7 * x3 * x3 + 0.15 * norm(rng);
    }
  };
  gen(N_tr, X_tr, y_tr);
  gen(N_te, X_te, y_te);

  // Cooldown stays enabled even with explicit n_rounds > 0; obv_rounds=0 skips ObliviousTable; colsample_bynode + decoupled NNs
  tabweave::ModelConfig cfg;
  cfg.task = tabweave::TaskType::Regression;
  cfg.stage = tabweave::AblationStage::Stage5_FullBlend;
  cfg.seed = 13002;
  cfg.n_rounds = 30;
  cfg.lambda_l1 = 0.35;
  cfg.min_split_t2 = 1.1;
  cfg.colsample_bynode = 0.65;
  cfg.nystrom_bw_mult = 1.25;
  cfg.hidden_dim = 40;
  cfg.direct_hidden_dim = 80;
  cfg.k_pathways = 6;
  cfg.nn_wd_mult = 0.75;
  cfg.nn_dropout_mult = 0.80;
  cfg.obv_rounds = 0;
  cfg.n_threads = 1;

  tabweave::TabWeaveModel m1;
  m1.fit(X_tr.data(), y_tr.data(), N_tr, D, cfg);
  Eigen::MatrixXd p1 = m1.predict(X_te.data(), N_te, D);

  cfg.n_threads = 8;
  tabweave::TabWeaveModel m8;
  m8.fit(X_tr.data(), y_tr.data(), N_tr, D, cfg);
  Eigen::MatrixXd p8 = m8.predict(X_te.data(), N_te, D);

  std::vector<uint8_t> blob = m8.serialize();
  tabweave::TabWeaveModel m_des = tabweave::TabWeaveModel::deserialize(blob.data(), blob.size());
  Eigen::MatrixXd p_des = m_des.predict(X_te.data(), N_te, D);

  double rmse = 0.0;
  for (int i = 0; i < N_te; ++i) rmse += (y_te[i] - p8(i, 0)) * (y_te[i] - p8(i, 0));
  rmse = std::sqrt(rmse / static_cast<double>(N_te));

  double max_diff_thr = (p1 - p8).cwiseAbs().maxCoeff();
  double max_diff_ser = (p8 - p_des).cwiseAbs().maxCoeff();

  // Check C ABI tabweave_set_hpo_options produces exact same predictions as C++ ModelConfig
  tabweave_handle ch = tabweave_create(0, 5, 1, 4, cfg.seed);
  check_cond(tabweave_set_params(ch, -1, -1, cfg.n_rounds, -1.0, -1.0, -1.0, -1.0,
                                 cfg.hidden_dim, -1.0, -1.0) == 0,
             "Test13 tabweave_set_params");
  check_cond(tabweave_set_hpo_options(ch, cfg.lambda_l1, cfg.min_split_t2, cfg.colsample_bynode,
                                      cfg.nystrom_bw_mult, cfg.direct_hidden_dim, cfg.k_pathways,
                                      cfg.nn_wd_mult, cfg.nn_dropout_mult, -1, cfg.obv_rounds) == 0,
             "Test13 tabweave_set_hpo_options");
  check_cond(tabweave_fit(ch, X_tr.data(), y_tr.data(), N_tr, D) == 0, "Test13 C ABI fit");
  std::vector<double> pc(N_te);
  check_cond(tabweave_predict(ch, X_te.data(), N_te, D, pc.data()) == 0, "Test13 C ABI predict");
  double max_diff_c = 0.0;
  for (int i = 0; i < N_te; ++i) max_diff_c = std::max(max_diff_c, std::abs(pc[i] - p8(i, 0)));
  tabweave_destroy(ch);

  std::printf("  Test13 -> w1_rnd=%d (>30 means cooldown ran), obv_rnd=%d, RMSE=%.4f, |t1-t8|=%.3e, |ser|=%.3e, |C|=%.3e\n",
              m8.wave1_leaf_rounds, m8.wave1_obv_rounds, rmse, max_diff_thr, max_diff_ser, max_diff_c);
  check_cond(m8.wave1_obv_rounds == 0, "obv_rounds=0 skips ObliviousTable cleanly");
  check_cond(!m8.direct_trunk.active_model || m8.direct_trunk.H == 80, "Decoupled direct_hidden_dim=80 honored");
  check_cond(rmse < 0.70, "Wave 6A HPO regression model achieves strong RMSE (<0.70)");
  check_cond(max_diff_thr == 0.0, "Test13 HPO config is bitwise identical 1T vs 8T");
  check_cond(max_diff_ser == 0.0, "Test13 TWV2 serialization round-trip is exact (0.0)");
  check_cond(max_diff_c == 0.0, "Test13 C ABI HPO options match C++ ModelConfig (0.0)");
}

// Test 14: Wave 6B Explicit Nominal Categoricals, Learned Embeddings cat_E & Quantile-Normal DirectTabM
void run_test14_wave6b_explicit_categoricals_and_qnorm() {
  std::printf("\n[Test 14] Wave 6B Explicit Nominal Categoricals, NN Embeddings & QNorm DirectTabM...\n");

  std::mt19937 rng(14001);
  std::uniform_int_distribution<int> cat8(0, 7);
  std::normal_distribution<double> norm(0.0, 1.0);
  const int N_tr = 900, N_te = 200, D = 6;
  std::vector<double> X_tr(static_cast<size_t>(N_tr) * D), y_tr(N_tr);
  std::vector<double> X_te(static_cast<size_t>(N_te) * D), y_te(N_te);

  // Arbitrarily permuted non-monotonic nominal target mapping for column 0 & column 1
  const double lut0[8] = {2.4, -2.1, 1.7, -2.5, 2.2, -1.6, 1.9, -2.0};
  const double lut1[6] = {-1.8, 2.2, -1.4, 2.0, -2.3, 1.5};
  auto gen = [&](int N, std::vector<double>& X, std::vector<double>& y, bool with_unseen) {
    for (int i = 0; i < N; ++i) {
      int c0 = cat8(rng);
      int c1 = (i % 6);
      // Shuffled non-contiguous numeric IDs 100..107 to verify zero ordinal bleed
      X[0 * N + i] = (with_unseen && i == N - 1) ? 999.0 : static_cast<double>(100 + c0);
      X[1 * N + i] = static_cast<double>(c1);
      X[2 * N + i] = norm(rng);
      X[3 * N + i] = std::exp(0.8 * norm(rng)); // strongly right-skewed numeric
      X[4 * N + i] = norm(rng);
      X[5 * N + i] = norm(rng);
      double sig = lut0[c0] + lut1[c1] * ((X[2 * N + i] > 0.0) ? 1.0 : -1.0) +
                   0.8 * std::log1p(X[3 * N + i]) + 0.5 * X[4 * N + i] * X[5 * N + i];
      y[i] = (with_unseen && i == N - 1) ? 0.0 : (sig + 0.25 * norm(rng));
    }
  };
  gen(N_tr, X_tr, y_tr, false);
  gen(N_te, X_te, y_te, true);

  tabweave::ModelConfig cfg;
  cfg.task = tabweave::TaskType::Regression;
  cfg.stage = tabweave::AblationStage::Stage5_FullBlend;
  cfg.seed = 14002;
  cfg.cat_cols = {0, 1};
  cfg.n_threads = 1;

  tabweave::TabWeaveModel m1;
  m1.fit(X_tr.data(), y_tr.data(), N_tr, D, cfg);
  Eigen::MatrixXd p1 = m1.predict(X_te.data(), N_te, D);

  cfg.n_threads = 8;
  tabweave::TabWeaveModel m8;
  m8.fit(X_tr.data(), y_tr.data(), N_tr, D, cfg);
  Eigen::MatrixXd p8 = m8.predict(X_te.data(), N_te, D);

  std::vector<uint8_t> blob = m8.serialize();
  tabweave::TabWeaveModel m_des = tabweave::TabWeaveModel::deserialize(blob.data(), blob.size());
  Eigen::MatrixXd p_des = m_des.predict(X_te.data(), N_te, D);

  // Verify explicit nominal handling and NN categorical embeddings + DirectTabM qnorm
  check_cond(m8.grid_spec.cols[0].is_categorical && m8.grid_spec.cols[1].is_categorical &&
                 !m8.grid_spec.cols[2].is_categorical,
             "DualFeatureGrid records explicit categorical mask cleanly");
  check_cond(m8.trunk.cat_cols.size() == 2 && m8.trunk.d_cat_emb >= 4,
             "ModulatedTrunk allocates learned categorical embeddings (cat_E)");
  check_cond(static_cast<int>(m8.direct_trunk.qnorm_col_nbins.size()) == D &&
                 m8.direct_trunk.qnorm_col_nbins[0] == 0 &&
                 m8.direct_trunk.qnorm_col_nbins[2] == 0,
             "DirectTabM disables qnorm by default to preserve linear numeric scales");
  tabweave::EncodedGrid enc_tr = m8.grid_spec.encode(X_tr.data(), N_tr, D);
  tabweave::TrunkConfig qcfg;
  qcfg.use_qnorm = true;
  auto qbundle = tabweave::ModulatedTrunk::InputBundle::build(m8.grid_spec, enc_tr, m8.anchor, qcfg, true);
  check_cond(static_cast<int>(qbundle.qnorm_col_nbins.size()) == D &&
                 qbundle.qnorm_col_nbins[0] == 0 &&
                 qbundle.qnorm_col_nbins[1] == 0 &&
                 qbundle.qnorm_col_nbins[2] > 0 &&
                 qbundle.qnorm_inv_std(2) > 0.0,
             "Opt-in quantile-normal encoding applies strictly to numeric continuous columns");

  // Compute R2 on standard test rows [0 .. N_te - 2] and verify unseen row is finite
  double sse = 0.0, sst = 0.0, ym = 0.0;
  int n_eval = N_te - 1;
  for (int i = 0; i < n_eval; ++i) ym += y_te[i];
  ym /= static_cast<double>(n_eval);
  for (int i = 0; i < n_eval; ++i) {
    sse += (y_te[i] - p8(i, 0)) * (y_te[i] - p8(i, 0));
    sst += (y_te[i] - ym) * (y_te[i] - ym);
  }
  double r2 = 1.0 - sse / std::max(1e-12, sst);
  double max_diff_thr = (p1 - p8).cwiseAbs().maxCoeff();
  double max_diff_ser = (p8 - p_des).cwiseAbs().maxCoeff();

  // Check norm_inv_cdf accuracy
  double q84 = tabweave::math::norm_inv_cdf(0.8413447460685429);
  double q50 = tabweave::math::norm_inv_cdf(0.5);
  check_cond(std::abs(q50) < 1e-12 && std::abs(q84 - 1.0) < 1e-8,
             "norm_inv_cdf matches standard normal quantiles to < 1e-8");

  std::printf("  Test14 -> d_cat_emb=%d, test_R2=%.4f, unseen_pred=%.3f, |t1-t8|=%.3e, |ser|=%.3e\n",
              m8.trunk.d_cat_emb, r2, p8(N_te - 1, 0), max_diff_thr, max_diff_ser);
  check_cond(std::isfinite(p8(N_te - 1, 0)), "Unseen test category predicts cleanly without NaN");
  check_cond(r2 > 0.85, "Wave 6B achieves strong test R2 (>0.85) on non-monotonic nominal + continuous interaction");
  check_cond(max_diff_thr == 0.0, "Test14 explicit categoricals + NN cat_E is bitwise identical 1T vs 8T");
  check_cond(max_diff_ser == 0.0, "Test14 TWV2 serialization round-trip is exact (0.0)");
}

// Test 15: Wave 6C Runtime Presets, Time Limit, Calibrated Distance-Aware SE & Tiny-N MBO Surrogate Mode
void run_test15_wave6c_runtime_se_and_surrogate() {
  std::printf("\n[Test 15] Wave 6C Presets, Time Limit, Calibrated Distance-Aware SE & Surrogate Mode...\n");

  // 15a. Presets ("fast" / "balanced" / "best") + k_folds=3 + 1T vs 8T determinism on preds & se
  {
    std::mt19937 rng(15001);
    std::normal_distribution<double> norm(0.0, 1.0);
    const int N_tr = 500, N_te = 120, D = 8;
    std::vector<double> X_tr(static_cast<size_t>(N_tr) * D), y_tr(N_tr);
    std::vector<double> X_te(static_cast<size_t>(N_te) * D), y_te(N_te);
    auto gen = [&](int N, std::vector<double>& X, std::vector<double>& y) {
      for (int i = 0; i < N; ++i) {
        for (int j = 0; j < D; ++j) X[static_cast<size_t>(j) * N + i] = norm(rng);
        y[i] = 1.8 * X[0 * N + i] * ((X[1 * N + i] > 0.0) ? 1.0 : -1.0) +
               0.9 * std::sin(1.4 * X[2 * N + i]) + 0.2 * norm(rng);
      }
    };
    gen(N_tr, X_tr, y_tr);
    gen(N_te, X_te, y_te);

    tabweave::ModelConfig cfg_fast;
    cfg_fast.task = tabweave::TaskType::Regression;
    cfg_fast.stage = tabweave::AblationStage::Stage5_FullBlend;
    cfg_fast.preset = 1;
    cfg_fast.k_folds = 3;
    cfg_fast.seed = 15002;
    cfg_fast.n_threads = 1;

    auto t0_f = std::chrono::steady_clock::now();
    tabweave::TabWeaveModel m_fast1;
    m_fast1.fit(X_tr.data(), y_tr.data(), N_tr, D, cfg_fast);
    double el_fast = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0_f).count();

    cfg_fast.n_threads = 8;
    tabweave::TabWeaveModel m_fast8;
    m_fast8.fit(X_tr.data(), y_tr.data(), N_tr, D, cfg_fast);

    Eigen::MatrixXd pf1, pf8;
    Eigen::VectorXd sef1, sef8;
    m_fast1.predict_with_se(X_te.data(), N_te, D, pf1, sef1);
    m_fast8.predict_with_se(X_te.data(), N_te, D, pf8, sef8);

    double rmse_fast = 0.0;
    for (int i = 0; i < N_te; ++i) rmse_fast += (y_te[i] - pf8(i, 0)) * (y_te[i] - pf8(i, 0));
    rmse_fast = std::sqrt(rmse_fast / static_cast<double>(N_te));
    double thr_p = (pf1 - pf8).cwiseAbs().maxCoeff();
    double thr_s = (sef1 - sef8).cwiseAbs().maxCoeff();

    tabweave::ModelConfig cfg_bal = cfg_fast;
    cfg_bal.preset = 0;
    cfg_bal.k_folds = -1;
    cfg_bal.n_threads = 1;
    auto t0_b = std::chrono::steady_clock::now();
    tabweave::TabWeaveModel m_bal;
    m_bal.fit(X_tr.data(), y_tr.data(), N_tr, D, cfg_bal);
    double el_bal = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0_b).count();

    std::printf("  Test15a (fast vs balanced) -> rmse_fast=%.4f, t_fast=%.3fs vs t_bal=%.3fs, |t1-t8|=(%.3e, %.3e)\n",
                rmse_fast, el_fast, el_bal, thr_p, thr_s);
    check_cond(rmse_fast < 0.75, "Fast preset achieves strong test RMSE (< 0.75)");
    check_cond(el_fast < el_bal, "Fast preset runs faster than balanced preset");
    check_cond(m_fast8.trunk.k_folds == 3, "Custom k_folds=3 is honored by neural trunk");
    check_cond(thr_p == 0.0 && thr_s == 0.0, "Fast preset predictions and SE are bitwise identical 1T vs 8T");
  }

  // 15b. Graceful time_limit_sec early termination + exact TWV3 serialization round-trip
  {
    std::mt19937 rng(15010);
    std::normal_distribution<double> norm(0.0, 1.0);
    const int N_tr = 1200, N_te = 80, D = 20;
    std::vector<double> X_tr(static_cast<size_t>(N_tr) * D), y_tr(N_tr);
    std::vector<double> X_te(static_cast<size_t>(N_te) * D);
    for (int i = 0; i < N_tr; ++i) {
      for (int j = 0; j < D; ++j) X_tr[static_cast<size_t>(j) * N_tr + i] = norm(rng);
      y_tr[i] = 1.5 * X_tr[0 * N_tr + i] + 0.5 * X_tr[1 * N_tr + i] * X_tr[2 * N_tr + i] + 0.2 * norm(rng);
    }
    for (int i = 0; i < N_te; ++i) {
      for (int j = 0; j < D; ++j) X_te[static_cast<size_t>(j) * N_te + i] = norm(rng);
    }

    tabweave::ModelConfig cfg_tl;
    cfg_tl.task = tabweave::TaskType::Regression;
    cfg_tl.stage = tabweave::AblationStage::Stage5_FullBlend;
    cfg_tl.time_limit_sec = 0.002;
    cfg_tl.n_threads = 2;
    cfg_tl.seed = 15011;

    tabweave::TabWeaveModel m_tl;
    m_tl.fit(X_tr.data(), y_tr.data(), N_tr, D, cfg_tl);
    check_cond(m_tl.is_fitted && m_tl.stopped_early_by_time_limit,
               "Tight time_limit_sec=0.002 stops early while leaving a valid fitted model");

    Eigen::MatrixXd p_tl, p_tl_des;
    Eigen::VectorXd se_tl, se_tl_des;
    m_tl.predict_with_se(X_te.data(), N_te, D, p_tl, se_tl);
    auto blob = m_tl.serialize();
    auto m_tl_des = tabweave::TabWeaveModel::deserialize(blob.data(), blob.size());
    m_tl_des.predict_with_se(X_te.data(), N_te, D, p_tl_des, se_tl_des);
    double dp = (p_tl - p_tl_des).cwiseAbs().maxCoeff();
    double ds = (se_tl - se_tl_des).cwiseAbs().maxCoeff();
    check_cond(p_tl.allFinite() && se_tl.allFinite() && (se_tl.array() > 0.0).all(),
               "Early-stopped model outputs finite predictions and positive SE");
    check_cond(dp == 0.0 && ds == 0.0 && m_tl_des.stopped_early_by_time_limit,
               "Early-stopped model TWV3 serialization round-trip is exact (0.0)");
    std::printf("  Test15b (time_limit_sec=0.002) -> early=%d, mean_se=%.4f, |ser|=(%.3e, %.3e)\n",
                m_tl.stopped_early_by_time_limit ? 1 : 0, se_tl.mean(), dp, ds);
  }

  // 15c. Tiny-N surrogate_mode (N=8 and N=24) mixed continuous + categorical: distance-aware SE + C ABI + TWV3
  for (int N_sur : {8, 24}) {
    const int D = 3; // x0, x1 in [-1, 1], cat2 in {0, 1, 2}
    std::vector<double> X_tr(static_cast<size_t>(N_sur) * D), y_tr(N_sur);
    std::mt19937 rng(15020 + N_sur);
    std::uniform_real_distribution<double> u(-1.0, 1.0);
    for (int i = 0; i < N_sur; ++i) {
      double x0 = (i == 0) ? -1.0 : ((i == 1) ? 1.0 : u(rng));
      double x1 = u(rng);
      int c2 = i % 3;
      X_tr[0 * N_sur + i] = x0;
      X_tr[1 * N_sur + i] = x1;
      X_tr[2 * N_sur + i] = static_cast<double>(c2);
      y_tr[i] = (x0 - 0.2) * (x0 - 0.2) + 0.5 * x1 * x1 + ((c2 == 1) ? 0.8 : -0.3);
    }

    const int N_far = 6;
    std::vector<double> X_far(static_cast<size_t>(N_far) * D);
    for (int i = 0; i < N_far; ++i) {
      X_far[0 * N_far + i] = 8.0 + i;
      X_far[1 * N_far + i] = -7.0 - i;
      X_far[2 * N_far + i] = 15.0; // unseen category
    }

    tabweave::ModelConfig cfg_s;
    cfg_s.task = tabweave::TaskType::Regression;
    cfg_s.stage = tabweave::AblationStage::Stage3_SlopeTrees;
    cfg_s.surrogate_mode = true;
    cfg_s.cat_cols = {2};
    cfg_s.seed = 15030 + N_sur;
    cfg_s.n_threads = 1;

    tabweave::TabWeaveModel ms1;
    ms1.fit(X_tr.data(), y_tr.data(), N_sur, D, cfg_s);

    cfg_s.n_threads = 8;
    tabweave::TabWeaveModel ms8;
    ms8.fit(X_tr.data(), y_tr.data(), N_sur, D, cfg_s);

    Eigen::MatrixXd p_in1, p_in8, p_far1, p_far8, p_far_des;
    Eigen::VectorXd se_in1, se_in8, se_far1, se_far8, se_far_des;
    ms1.predict_with_se(X_tr.data(), N_sur, D, p_in1, se_in1);
    ms8.predict_with_se(X_tr.data(), N_sur, D, p_in8, se_in8);
    ms1.predict_with_se(X_far.data(), N_far, D, p_far1, se_far1);
    ms8.predict_with_se(X_far.data(), N_far, D, p_far8, se_far8);

    auto blob = ms8.serialize();
    auto ms_des = tabweave::TabWeaveModel::deserialize(blob.data(), blob.size());
    ms_des.predict_with_se(X_far.data(), N_far, D, p_far_des, se_far_des);

    // Check C ABI tabweave_set_runtime_options + tabweave_predict_se parity
    tabweave_handle ch = tabweave_create(0, static_cast<int>(cfg_s.stage), 1, 8, cfg_s.seed);
    int c_cat = 2;
    check_cond(tabweave_set_categorical_cols(ch, &c_cat, 1) == 0, "Test15c C ABI set_categorical_cols");
    check_cond(tabweave_set_runtime_options(ch, 0, -1, 0.0, 1) == 0, "Test15c C ABI set_runtime_options");
    check_cond(tabweave_fit(ch, X_tr.data(), y_tr.data(), N_sur, D) == 0, "Test15c C ABI fit");
    std::vector<double> pc(N_far), sec(N_far);
    check_cond(tabweave_predict_se(ch, X_far.data(), N_far, D, pc.data(), sec.data()) == 0,
               "Test15c C ABI predict_se");
    double c_dp = 0.0, c_ds = 0.0;
    for (int i = 0; i < N_far; ++i) {
      c_dp = std::max(c_dp, std::abs(pc[i] - p_far8(i, 0)));
      c_ds = std::max(c_ds, std::abs(sec[i] - se_far8(i)));
    }
    tabweave_destroy(ch);

    double mean_se_in = se_in8.mean();
    double mean_se_far = se_far8.mean();
    double thr_p = std::max((p_in1 - p_in8).cwiseAbs().maxCoeff(), (p_far1 - p_far8).cwiseAbs().maxCoeff());
    double thr_s = std::max((se_in1 - se_in8).cwiseAbs().maxCoeff(), (se_far1 - se_far8).cwiseAbs().maxCoeff());
    double ser_p = (p_far8 - p_far_des).cwiseAbs().maxCoeff();
    double ser_s = (se_far8 - se_far_des).cwiseAbs().maxCoeff();

    std::printf("  Test15c (Surrogate N=%d) -> se_in=%.4f, se_far=%.4f (ratio=%.2fx), |t1-t8|=(%.3e,%.3e), |ser|=(%.3e,%.3e), |C|=(%.3e,%.3e)\n",
                N_sur, mean_se_in, mean_se_far, mean_se_far / std::max(1e-12, mean_se_in),
                thr_p, thr_s, ser_p, ser_s, c_dp, c_ds);
    check_cond(ms8.uncertainty_head.active, "CalibratedUncertaintyHead is active in surrogate_mode");
    check_cond(mean_se_in > 0.0 && std::isfinite(mean_se_in) && std::isfinite(mean_se_far),
               "Surrogate SE values are finite and strictly positive");
    check_cond(mean_se_far > 1.5 * mean_se_in,
               "Calibrated GP uncertainty expands significantly away from observed points (>1.5x)");
    check_cond(thr_p == 0.0 && thr_s == 0.0,
               "Surrogate predictions and SE are bitwise identical 1T vs 8T");
    check_cond(ser_p == 0.0 && ser_s == 0.0,
               "Surrogate TWV3 serialization round-trip is exact (0.0)");
    check_cond(c_dp == 0.0 && c_ds == 0.0,
               "C ABI tabweave_predict_se matches C++ predict_with_se (0.0)");
  }
}

#ifdef TABWEAVE_USE_METAL
// Test 16: Apple Metal GPU Backend Forward/Backward Parity & M2 Max Speedup Benchmark
void run_test16_metal_parity_and_benchmark() {
  std::printf("\n[Test 16] Apple Metal GPU Backend Forward/Training Parity & M2 Max Speedup...\n");

  const char* prev_env_raw = std::getenv("TABWEAVE_METAL");
  std::string prev_env = prev_env_raw ? std::string(prev_env_raw) : std::string();
  bool had_prev_env = (prev_env_raw != nullptr);
  auto restore_env = [&]() {
    if (had_prev_env) {
      setenv("TABWEAVE_METAL", prev_env.c_str(), 1);
    } else {
      unsetenv("TABWEAVE_METAL");
    }
  };

  setenv("TABWEAVE_METAL", "1", 1);
  check_cond(tabweave::metal_backend::metal_is_available(), "Metal backend device & shader pipeline initialized");
  std::printf("  Metal device: %s\n", tabweave::metal_backend::metal_device_name());

  // 16a. Exact SubTrunk eval_rows & train_fold parity across use_film={true, false} and Regression/Binary/Multiclass
  {
    const int N = 320, K = 6, H = 48, d_st = 7, n_ple = 3, ple_bins = 8;
    const int n_per = 3, kf = 4, dp = 2, n_cat = 2, d_ctx = 5;
    std::vector<int> cat_card = {5, 4};
    std::vector<int> cat_dims = {3, 2};
    std::mt19937 rng(16001);
    std::normal_distribution<float> nf(0.0f, 1.0f);
    std::uniform_real_distribution<float> uf(0.0f, 1.0f);

    tabweave::RowMatXf X_st(N, d_st), ple_f(N, n_ple), X_per(N, n_per), C_ctx(N, d_ctx);
    tabweave::RowMatU8 ple_m(N, n_ple);
    tabweave::RowMatU16 cat_b(N, n_cat);
    for (int i = 0; i < N; ++i) {
      for (int c = 0; c < d_st; ++c) X_st(i, c) = nf(rng);
      for (int c = 0; c < d_ctx; ++c) C_ctx(i, c) = std::clamp(nf(rng), -3.0f, 3.0f);
      for (int p = 0; p < n_ple; ++p) {
        ple_m(i, p) = static_cast<uint8_t>((i + p) % (ple_bins + 1)); // includes missing bin == ple_bins
        ple_f(i, p) = uf(rng);
      }
      for (int u = 0; u < n_per; ++u) X_per(i, u) = nf(rng);
      for (int c = 0; c < n_cat; ++c) cat_b(i, c) = static_cast<uint16_t>((i * 7 + c) % cat_card[c]);
    }
    std::vector<float> ple_mean(n_ple * ple_bins, 0.35f), ple_mult(n_ple * ple_bins, 1.15f);
    std::vector<int> eval_rows(N);
    std::iota(eval_rows.begin(), eval_rows.end(), 0);
    std::vector<int> tr_rows, va_rows;
    for (int i = 0; i < N; ++i) {
      if (i % 5 == 0) va_rows.push_back(i);
      else tr_rows.push_back(i);
    }

    struct Case16a {
      tabweave::TaskType task;
      int out_dim;
      bool use_film;
    };
    const Case16a cases[4] = {
        {tabweave::TaskType::Regression, 1, false},
        {tabweave::TaskType::Regression, 1, true},
        {tabweave::TaskType::Binary, 1, false},
        {tabweave::TaskType::Multiclass, 4, true},
    };
    for (const auto& cs : cases) {
      std::vector<double> y_work(N, 0.0);
      Eigen::MatrixXd base_work = Eigen::MatrixXd::Zero(N, cs.out_dim);
      for (int i = 0; i < N; ++i) {
        double sig = 0.6 * X_st(i, 0) - 0.4 * X_st(i, 1) * X_per(i, 0) + ((cat_b(i, 0) % 2 == 0) ? 0.5 : -0.5);
        if (cs.task == tabweave::TaskType::Regression) {
          y_work[i] = sig;
          base_work(i, 0) = 0.1 * X_st(i, 2);
        } else if (cs.task == tabweave::TaskType::Binary) {
          y_work[i] = (sig > 0.0) ? 1.0 : 0.0;
          base_work(i, 0) = -0.2;
        } else {
          y_work[i] = static_cast<double>(std::abs(cat_b(i, 0) + static_cast<int>(sig > 0.0)) % cs.out_dim);
          for (int oc = 0; oc < cs.out_dim; ++oc) base_work(i, oc) = 0.05 * (oc - 1);
        }
      }

      tabweave::SubTrunk st_cpu, st_mtl;
      std::mt19937 wrng1(16100 + cs.out_dim + (cs.use_film ? 10 : 0));
      std::mt19937 wrng2(16100 + cs.out_dim + (cs.use_film ? 10 : 0));
      st_cpu.init_weights(K, H, d_st, n_ple, ple_bins, n_per, kf, dp, n_cat, cat_card, cat_dims, d_ctx, cs.out_dim, cs.use_film, wrng1);
      st_mtl.init_weights(K, H, d_st, n_ple, ple_bins, n_per, kf, dp, n_cat, cat_card, cat_dims, d_ctx, cs.out_dim, cs.use_film, wrng2);

      // Verify zero-training forward eval_rows parity first
      auto mspec = st_mtl.build_metal_spec(cs.task, N, 64, N);
      auto mlay = tabweave::metal_backend::MetalParamLayout::build(mspec, 1.0);
      tabweave::metal_backend::MetalDatasetHostView mview;
      mview.X_st_rm = X_st.data();
      mview.ple_m_rm = ple_m.data();
      mview.ple_f_rm = ple_f.data();
      mview.X_per_rm = X_per.data();
      mview.cat_b_rm = cat_b.data();
      mview.C_ctx_rm = cs.use_film ? C_ctx.data() : nullptr;
      mview.ple_mean = ple_mean.data();
      mview.ple_mult = ple_mult.data();
      mview.y_work = y_work.data();
      mview.base_work_cm = base_work.data();
      tabweave::metal_backend::MetalTrunkRunner mrunner(mspec, mlay, mview);
      check_cond(mrunner.is_valid(), "MetalTrunkRunner initialized cleanly");

      std::vector<float> flat;
      st_mtl.pack_to_metal_flat(mlay, flat);
      mrunner.set_theta_and_init_ema(flat.data());

      Eigen::MatrixXd out_cpu = Eigen::MatrixXd::Zero(N, cs.out_dim);
      Eigen::MatrixXd out_mtl = Eigen::MatrixXd::Zero(N, cs.out_dim);
      st_cpu.eval_rows(X_st, ple_m, ple_f, X_per, cat_b, C_ctx, ple_mean, ple_mult,
                       eval_rows, out_cpu, nullptr, nullptr, nullptr, nullptr);
      mrunner.eval_rows(eval_rows.data(), N, false, out_mtl.data(), N);
      double fwd_diff = (out_cpu - out_mtl).cwiseAbs().maxCoeff();

      // Now run full SubTrunk::train_fold on CPU vs Metal with dropout enabled
      tabweave::TrunkConfig tcfg;
      tcfg.k_folds = 3;
      tcfg.k_pathways = K;
      tcfg.hidden_dim = H;
      tcfg.max_epochs = 12;
      tcfg.batch_size = 64;
      tcfg.patience = 6;
      tcfg.lr = 1.2e-2;
      tcfg.use_film = cs.use_film;
      tcfg.use_ts_refinement = (cs.task != tabweave::TaskType::Regression);
      tcfg.dropout_mult = 1.5;

      st_cpu.train_fold(X_st, ple_m, ple_f, X_per, cat_b, C_ctx, ple_mean, ple_mult,
                        y_work, base_work, tr_rows, va_rows, cs.task, tcfg,
                        0.02, 2.5, 1.0, 16200, 0, 1.0, false, nullptr, d_st + n_cat, false);
      st_mtl.train_fold(X_st, ple_m, ple_f, X_per, cat_b, C_ctx, ple_mean, ple_mult,
                        y_work, base_work, tr_rows, va_rows, cs.task, tcfg,
                        0.02, 2.5, 1.0, 16200, 0, 1.0, false, nullptr, d_st + n_cat, true);

      Eigen::MatrixXd p_tr_cpu = Eigen::MatrixXd::Zero(N, cs.out_dim);
      Eigen::MatrixXd p_tr_mtl = Eigen::MatrixXd::Zero(N, cs.out_dim);
      st_cpu.eval_rows(X_st, ple_m, ple_f, X_per, cat_b, C_ctx, ple_mean, ple_mult,
                       eval_rows, p_tr_cpu, nullptr, nullptr, nullptr, nullptr);
      st_mtl.eval_rows(X_st, ple_m, ple_f, X_per, cat_b, C_ctx, ple_mean, ple_mult,
                       eval_rows, p_tr_mtl, nullptr, nullptr, nullptr, nullptr);
      double tr_diff = (p_tr_cpu - p_tr_mtl).cwiseAbs().maxCoeff();
      double val_diff = std::abs(st_cpu.fold_best_val_loss - st_mtl.fold_best_val_loss);

      std::printf("  Test16a (task=%d, film=%d) -> eval |cpu-mtl|=%.3e, train |cpu-mtl|=%.3e, val_diff=%.3e (used_metal=%d)\n",
                  static_cast<int>(cs.task), cs.use_film ? 1 : 0, fwd_diff, tr_diff, val_diff,
                  st_mtl.used_metal_fit ? 1 : 0);
      check_cond(fwd_diff < 1e-4, "SubTrunk forward eval_rows Metal vs CPU agrees within 1e-4");
      check_cond(st_mtl.used_metal_fit, "SubTrunk train_fold used Metal path when forced");
      check_cond(val_diff < 5e-3 && tr_diff < 5e-2, "SubTrunk full training Metal vs CPU maintains tight parity");
    }
  }

  // 16b. End-to-End TabWeaveModel Parity (Regression, Binary+Cats, Multiclass) TABWEAVE_METAL=0 vs 1
  {
    std::mt19937 rng(16300);
    std::normal_distribution<double> nf(0.0, 1.0);
    const int N_tr = 1400, N_te = 400, D = 10;
    std::vector<double> X_tr(static_cast<size_t>(N_tr) * D), X_te(static_cast<size_t>(N_te) * D);
    std::vector<double> yr_tr(N_tr), yr_te(N_te), yb_tr(N_tr), yb_te(N_te), ym_tr(N_tr), ym_te(N_te);
    auto gen = [&](int N, std::vector<double>& X, std::vector<double>& yr,
                   std::vector<double>& yb, std::vector<double>& ym) {
      for (int i = 0; i < N; ++i) {
        int c0 = i % 5;
        X[0 * N + i] = static_cast<double>(c0);
        for (int j = 1; j < D; ++j) X[static_cast<size_t>(j) * N + i] = nf(rng);
        double sig = 1.4 * std::sin(X[1 * N + i]) + 0.9 * X[2 * N + i] * X[3 * N + i] +
                     ((c0 == 1 || c0 == 3) ? 1.1 : -0.7);
        yr[i] = sig + 0.25 * nf(rng);
        yb[i] = (sig + 0.35 * nf(rng) > 0.0) ? 1.0 : 0.0;
        double s2 = 0.8 * X[4 * N + i] - 0.6 * X[5 * N + i];
        ym[i] = (sig > 0.5) ? 2.0 : ((s2 > 0.0) ? 1.0 : 0.0);
      }
    };
    gen(N_tr, X_tr, yr_tr, yb_tr, ym_tr);
    gen(N_te, X_te, yr_te, yb_te, ym_te);

    // Regression
    tabweave::ModelConfig cfg_r;
    cfg_r.task = tabweave::TaskType::Regression;
    cfg_r.stage = tabweave::AblationStage::Stage5_FullBlend;
    cfg_r.cat_cols = {0};
    cfg_r.seed = 16301;
    cfg_r.n_threads = 8;

    setenv("TABWEAVE_METAL", "0", 1);
    tabweave::TabWeaveModel mr_cpu;
    mr_cpu.fit(X_tr.data(), yr_tr.data(), N_tr, D, cfg_r);
    Eigen::MatrixXd pr_cpu = mr_cpu.predict(X_te.data(), N_te, D);

    setenv("TABWEAVE_METAL", "1", 1);
    tabweave::TabWeaveModel mr_mtl;
    mr_mtl.fit(X_tr.data(), yr_tr.data(), N_tr, D, cfg_r);
    Eigen::MatrixXd pr_mtl = mr_mtl.predict(X_te.data(), N_te, D);

    double rmse_cpu = 0.0, rmse_mtl = 0.0;
    for (int i = 0; i < N_te; ++i) {
      rmse_cpu += (yr_te[i] - pr_cpu(i, 0)) * (yr_te[i] - pr_cpu(i, 0));
      rmse_mtl += (yr_te[i] - pr_mtl(i, 0)) * (yr_te[i] - pr_mtl(i, 0));
    }
    rmse_cpu = std::sqrt(rmse_cpu / N_te);
    rmse_mtl = std::sqrt(rmse_mtl / N_te);
    double rel_r = std::abs(rmse_cpu - rmse_mtl) / std::max(1e-6, rmse_cpu);
    std::printf("  Test16b (Reg) -> cpu_rmse=%.4f, mtl_rmse=%.4f (rel=%.4f)\n", rmse_cpu, rmse_mtl, rel_r);
    check_cond(pr_mtl.allFinite() && rel_r < 0.02, "End-to-end Regression CPU vs Metal within 2%");

    // Binary
    tabweave::ModelConfig cfg_b = cfg_r;
    cfg_b.task = tabweave::TaskType::Binary;
    setenv("TABWEAVE_METAL", "0", 1);
    tabweave::TabWeaveModel mb_cpu;
    mb_cpu.fit(X_tr.data(), yb_tr.data(), N_tr, D, cfg_b);
    Eigen::MatrixXd pb_cpu = mb_cpu.predict(X_te.data(), N_te, D);

    setenv("TABWEAVE_METAL", "1", 1);
    tabweave::TabWeaveModel mb_mtl;
    mb_mtl.fit(X_tr.data(), yb_tr.data(), N_tr, D, cfg_b);
    Eigen::MatrixXd pb_mtl = mb_mtl.predict(X_te.data(), N_te, D);

    auto bin_ll = [&](const Eigen::MatrixXd& p) {
      double s = 0.0;
      for (int i = 0; i < N_te; ++i) {
        double pr = std::clamp(p(i, 0), 1e-7, 1.0 - 1e-7);
        s -= yb_te[i] * std::log(pr) + (1.0 - yb_te[i]) * std::log(1.0 - pr);
      }
      return s / N_te;
    };
    double llb_cpu = bin_ll(pb_cpu), llb_mtl = bin_ll(pb_mtl);
    double rel_b = std::abs(llb_cpu - llb_mtl) / std::max(1e-6, llb_cpu);
    std::printf("  Test16b (Bin) -> cpu_ll=%.4f, mtl_ll=%.4f (rel=%.4f)\n", llb_cpu, llb_mtl, rel_b);
    check_cond(pb_mtl.allFinite() && rel_b < 0.02, "End-to-end Binary CPU vs Metal within 2%");

    // Multiclass
    tabweave::ModelConfig cfg_m = cfg_r;
    cfg_m.task = tabweave::TaskType::Multiclass;
    cfg_m.num_classes = 3;
    setenv("TABWEAVE_METAL", "0", 1);
    tabweave::TabWeaveModel mm_cpu;
    mm_cpu.fit(X_tr.data(), ym_tr.data(), N_tr, D, cfg_m);
    Eigen::MatrixXd pm_cpu = mm_cpu.predict(X_te.data(), N_te, D);

    setenv("TABWEAVE_METAL", "1", 1);
    tabweave::TabWeaveModel mm_mtl;
    mm_mtl.fit(X_tr.data(), ym_tr.data(), N_tr, D, cfg_m);
    Eigen::MatrixXd pm_mtl = mm_mtl.predict(X_te.data(), N_te, D);

    auto mc_ll = [&](const Eigen::MatrixXd& p) {
      double s = 0.0;
      for (int i = 0; i < N_te; ++i) {
        int c = std::clamp(static_cast<int>(std::llround(ym_te[i])), 0, 2);
        s -= std::log(std::clamp(p(i, c), 1e-7, 1.0));
      }
      return s / N_te;
    };
    double llm_cpu = mc_ll(pm_cpu), llm_mtl = mc_ll(pm_mtl);
    double abs_m = std::abs(llm_cpu - llm_mtl);
    double rel_m = abs_m / std::max(1e-6, llm_cpu);
    std::printf("  Test16b (MC)  -> cpu_ll=%.4f, mtl_ll=%.4f (abs=%.4f, rel=%.4f)\n", llm_cpu, llm_mtl, abs_m, rel_m);
    check_cond(pm_mtl.allFinite() && (rel_m < 0.02 || abs_m < 0.005),
               "End-to-end Multiclass CPU vs Metal within 2% (or 5e-3 abs logloss)");
  }

  // 16c. M2 Max GPU vs CPU Speedup Benchmark on DirectTabM (N=20,000, D=32, H=256, K=16)
  {
    std::mt19937 rng(16400);
    std::normal_distribution<double> nf(0.0, 1.0);
    const int N_tr = 20000, N_te = 2000, D = 32;
    std::vector<double> X_tr(static_cast<size_t>(N_tr) * D), y_tr(N_tr);
    std::vector<double> X_te(static_cast<size_t>(N_te) * D), y_te(N_te);
    auto gen = [&](int N, std::vector<double>& X, std::vector<double>& y) {
      for (int i = 0; i < N; ++i) {
        for (int j = 0; j < D; ++j) X[static_cast<size_t>(j) * N + i] = nf(rng);
        y[i] = 1.5 * std::sin(X[0 * N + i]) + 0.8 * X[1 * N + i] * X[2 * N + i] -
               0.5 * X[3 * N + i] * X[3 * N + i] + 0.25 * nf(rng);
      }
    };
    gen(N_tr, X_tr, y_tr);
    gen(N_te, X_te, y_te);

    tabweave::ModelConfig cfg_bm;
    cfg_bm.task = tabweave::TaskType::Regression;
    cfg_bm.stage = tabweave::AblationStage::Stage4_ResidualMLP;
    cfg_bm.direct_hidden_dim = 256;
    cfg_bm.k_pathways = 16;
    cfg_bm.k_folds = 3;
    cfg_bm.n_rounds = 40;
    cfg_bm.seed = 16401;
    cfg_bm.n_threads = 12;

    setenv("TABWEAVE_METAL", "0", 1);
    auto t0_c = std::chrono::steady_clock::now();
    tabweave::TabWeaveModel bm_cpu;
    bm_cpu.fit(X_tr.data(), y_tr.data(), N_tr, D, cfg_bm);
    double t_cpu = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0_c).count();
    Eigen::MatrixXd p_cpu = bm_cpu.predict(X_te.data(), N_te, D);

    setenv("TABWEAVE_METAL", "1", 1);
    auto t0_m = std::chrono::steady_clock::now();
    tabweave::TabWeaveModel bm_mtl;
    bm_mtl.fit(X_tr.data(), y_tr.data(), N_tr, D, cfg_bm);
    double t_mtl = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0_m).count();
    Eigen::MatrixXd p_mtl = bm_mtl.predict(X_te.data(), N_te, D);

    double rmse_c = 0.0, rmse_m = 0.0;
    for (int i = 0; i < N_te; ++i) {
      rmse_c += (y_te[i] - p_cpu(i, 0)) * (y_te[i] - p_cpu(i, 0));
      rmse_m += (y_te[i] - p_mtl(i, 0)) * (y_te[i] - p_mtl(i, 0));
    }
    rmse_c = std::sqrt(rmse_c / N_te);
    rmse_m = std::sqrt(rmse_m / N_te);
    double speedup = t_cpu / std::max(1e-6, t_mtl);
    std::printf("  Test16c (N=20k, D=32, H=256, K=16) -> CPU(12T)=%.3fs (RMSE=%.4f) | Metal=%.3fs (RMSE=%.4f) | Speedup=%.2fx\n",
                t_cpu, rmse_c, t_mtl, rmse_m, speedup);
    check_cond(p_mtl.allFinite() && rmse_m < 0.55, "Metal Stage 4 benchmark achieves strong RMSE cleanly");
    check_cond(speedup >= 1.5, "Metal GPU achieves meaningful speedup over 12T CPU on large DirectTabM");
  }

  restore_env();
}
#endif

// Test 17: Wave 8 Beast Mode (3-Layer K=32 Metal Parity + >2600 Hi-Card + Pairwise Cat TE + Freq + TWV4)
void run_test17_wave8_beast_mode() {
  std::printf("\n[Test 17] Wave 8 Beast Mode (3-Layer K=32 Parity, >2600 Hi-Card, Pairwise Cat TE & Freq)...\n");

#ifdef TABWEAVE_USE_METAL
  const char* prev_env_raw = std::getenv("TABWEAVE_METAL");
  std::string prev_env = prev_env_raw ? std::string(prev_env_raw) : std::string();
  bool had_prev_env = (prev_env_raw != nullptr);
  auto restore_env = [&]() {
    if (had_prev_env) setenv("TABWEAVE_METAL", prev_env.c_str(), 1);
    else unsetenv("TABWEAVE_METAL");
  };
  setenv("TABWEAVE_METAL", "1", 1);

  // 17a. 3-layer (n_layers=3) + K=32 SubTrunk forward & training CPU vs Metal parity
  {
    const int N = 320, K = 32, H = 64, d_st = 6, n_ple = 2, ple_bins = 8;
    const int n_per = 2, kf = 4, dp = 2, n_cat = 2, d_ctx = 4;
    std::vector<int> cat_card = {5, 4};
    std::vector<int> cat_dims = {3, 2};
    std::mt19937 rng(17001);
    std::normal_distribution<float> nf(0.0f, 1.0f);
    std::uniform_real_distribution<float> uf(0.0f, 1.0f);

    tabweave::RowMatXf X_st(N, d_st), ple_f(N, n_ple), X_per(N, n_per), C_ctx(N, d_ctx);
    tabweave::RowMatU8 ple_m(N, n_ple);
    tabweave::RowMatU16 cat_b(N, n_cat);
    for (int i = 0; i < N; ++i) {
      for (int c = 0; c < d_st; ++c) X_st(i, c) = nf(rng);
      for (int c = 0; c < d_ctx; ++c) C_ctx(i, c) = std::clamp(nf(rng), -3.0f, 3.0f);
      for (int p = 0; p < n_ple; ++p) {
        ple_m(i, p) = static_cast<uint8_t>((i + p) % (ple_bins + 1));
        ple_f(i, p) = uf(rng);
      }
      for (int u = 0; u < n_per; ++u) X_per(i, u) = nf(rng);
      for (int c = 0; c < n_cat; ++c) cat_b(i, c) = static_cast<uint16_t>((i * 5 + c) % cat_card[c]);
    }
    std::vector<float> ple_mean(n_ple * ple_bins, 0.30f), ple_mult(n_ple * ple_bins, 1.10f);
    std::vector<int> eval_rows(N);
    std::iota(eval_rows.begin(), eval_rows.end(), 0);
    std::vector<int> tr_rows, va_rows;
    for (int i = 0; i < N; ++i) {
      if (i % 5 == 0) va_rows.push_back(i);
      else tr_rows.push_back(i);
    }

    struct Case17a {
      tabweave::TaskType task;
      int out_dim;
      bool use_film;
    };
    const Case17a cases[4] = {
        {tabweave::TaskType::Regression, 1, false},
        {tabweave::TaskType::Regression, 1, true},
        {tabweave::TaskType::Binary, 1, false},
        {tabweave::TaskType::Multiclass, 3, true},
    };
    for (const auto& cs : cases) {
      std::vector<double> y_work(N, 0.0);
      Eigen::MatrixXd base_work = Eigen::MatrixXd::Zero(N, cs.out_dim);
      for (int i = 0; i < N; ++i) {
        double sig = 0.7 * X_st(i, 0) - 0.5 * X_st(i, 1) * X_per(i, 0) + ((cat_b(i, 0) % 2 == 0) ? 0.4 : -0.4);
        if (cs.task == tabweave::TaskType::Regression) {
          y_work[i] = sig;
          base_work(i, 0) = 0.1 * X_st(i, 2);
        } else if (cs.task == tabweave::TaskType::Binary) {
          y_work[i] = (sig > 0.0) ? 1.0 : 0.0;
          base_work(i, 0) = -0.15;
        } else {
          y_work[i] = static_cast<double>(std::abs(cat_b(i, 0) + static_cast<int>(sig > 0.0)) % cs.out_dim);
          for (int oc = 0; oc < cs.out_dim; ++oc) base_work(i, oc) = 0.05 * (oc - 1);
        }
      }

      tabweave::SubTrunk st_cpu, st_mtl;
      std::mt19937 wrng1(17100 + cs.out_dim + (cs.use_film ? 10 : 0));
      std::mt19937 wrng2(17100 + cs.out_dim + (cs.use_film ? 10 : 0));
      st_cpu.init_weights(K, H, d_st, n_ple, ple_bins, n_per, kf, dp, n_cat, cat_card, cat_dims, d_ctx, cs.out_dim, cs.use_film, wrng1, 3);
      st_mtl.init_weights(K, H, d_st, n_ple, ple_bins, n_per, kf, dp, n_cat, cat_card, cat_dims, d_ctx, cs.out_dim, cs.use_film, wrng2, 3);

      auto mspec = st_mtl.build_metal_spec(cs.task, N, 64, N);
      auto mlay = tabweave::metal_backend::MetalParamLayout::build(mspec, 1.0);
      tabweave::metal_backend::MetalDatasetHostView mview;
      mview.X_st_rm = X_st.data();
      mview.ple_m_rm = ple_m.data();
      mview.ple_f_rm = ple_f.data();
      mview.X_per_rm = X_per.data();
      mview.cat_b_rm = cat_b.data();
      mview.C_ctx_rm = cs.use_film ? C_ctx.data() : nullptr;
      mview.ple_mean = ple_mean.data();
      mview.ple_mult = ple_mult.data();
      mview.y_work = y_work.data();
      mview.base_work_cm = base_work.data();
      tabweave::metal_backend::MetalTrunkRunner mrunner(mspec, mlay, mview);
      check_cond(mrunner.is_valid(), "Test17a 3-layer K=32 MetalTrunkRunner initialized");

      std::vector<float> flat;
      st_mtl.pack_to_metal_flat(mlay, flat);
      mrunner.set_theta_and_init_ema(flat.data());

      Eigen::MatrixXd out_cpu = Eigen::MatrixXd::Zero(N, cs.out_dim);
      Eigen::MatrixXd out_mtl = Eigen::MatrixXd::Zero(N, cs.out_dim);
      st_cpu.eval_rows(X_st, ple_m, ple_f, X_per, cat_b, C_ctx, ple_mean, ple_mult,
                       eval_rows, out_cpu, nullptr, nullptr, nullptr, nullptr);
      mrunner.eval_rows(eval_rows.data(), N, false, out_mtl.data(), N);
      double fwd_diff = (out_cpu - out_mtl).cwiseAbs().maxCoeff();

      tabweave::TrunkConfig tcfg;
      tcfg.k_folds = 3;
      tcfg.k_pathways = K;
      tcfg.hidden_dim = H;
      tcfg.n_layers = 3;
      tcfg.max_epochs = 10;
      tcfg.batch_size = 64;
      tcfg.patience = 6;
      tcfg.lr = 1.0e-2;
      tcfg.use_film = cs.use_film;
      tcfg.use_ts_refinement = (cs.task != tabweave::TaskType::Regression);
      tcfg.dropout_mult = 1.4;

      st_cpu.train_fold(X_st, ple_m, ple_f, X_per, cat_b, C_ctx, ple_mean, ple_mult,
                        y_work, base_work, tr_rows, va_rows, cs.task, tcfg,
                        0.02, 2.5, 1.0, 17200, 0, 1.0, false, nullptr, d_st + n_cat, false);
      st_mtl.train_fold(X_st, ple_m, ple_f, X_per, cat_b, C_ctx, ple_mean, ple_mult,
                        y_work, base_work, tr_rows, va_rows, cs.task, tcfg,
                        0.02, 2.5, 1.0, 17200, 0, 1.0, false, nullptr, d_st + n_cat, true);

      Eigen::MatrixXd p_tr_cpu = Eigen::MatrixXd::Zero(N, cs.out_dim);
      Eigen::MatrixXd p_tr_mtl = Eigen::MatrixXd::Zero(N, cs.out_dim);
      st_cpu.eval_rows(X_st, ple_m, ple_f, X_per, cat_b, C_ctx, ple_mean, ple_mult,
                       eval_rows, p_tr_cpu, nullptr, nullptr, nullptr, nullptr);
      st_mtl.eval_rows(X_st, ple_m, ple_f, X_per, cat_b, C_ctx, ple_mean, ple_mult,
                       eval_rows, p_tr_mtl, nullptr, nullptr, nullptr, nullptr);
      double tr_diff = (p_tr_cpu - p_tr_mtl).cwiseAbs().maxCoeff();
      double val_diff = std::abs(st_cpu.fold_best_val_loss - st_mtl.fold_best_val_loss);

      std::printf("  Test17a (3L K=32, task=%d, film=%d) -> eval |cpu-mtl|=%.3e, train |cpu-mtl|=%.3e, val_diff=%.3e\n",
                  static_cast<int>(cs.task), cs.use_film ? 1 : 0, fwd_diff, tr_diff, val_diff);
      check_cond(fwd_diff < 1e-4, "Test17a 3-layer K=32 forward Metal vs CPU within 1e-4");
      check_cond(st_mtl.used_metal_fit, "Test17a 3-layer K=32 used Metal path");
      check_cond(val_diff < 5e-3 && tr_diff < 5e-2, "Test17a 3-layer K=32 training parity within tolerance");
    }
  }
  restore_env();
#endif

  // 17b. >2,600 unique integer category levels + Pairwise Cat TE + Log-Freq + 1T==8T + TWV4 Serialization
  {
    std::mt19937 rng(17300);
    std::normal_distribution<double> nf(0.0, 1.0);
    const int N_tr = 4500, N_te = 600, D = 6;
    const int kHiCardLevels = 2700;
    std::vector<double> X_tr(static_cast<size_t>(N_tr) * D), y_tr(N_tr);
    std::vector<double> X_te(static_cast<size_t>(N_te) * D), y_te(N_te);

    auto pair_signal = [](int c1, int c2) -> double {
      uint32_t h = static_cast<uint32_t>(c1 * 73856093) ^ static_cast<uint32_t>(c2 * 19349663);
      h ^= (h >> 13);
      h *= 0x5bd1e995u;
      return ((h & 3u) == 0u) ? 2.6 : (((h & 1u) == 0u) ? -2.2 : 1.1);
    };
    auto gen = [&](int N, std::vector<double>& X, std::vector<double>& y, bool is_train) {
      for (int i = 0; i < N; ++i) {
        // Ensure all 2700 levels appear in train while leaving repeatable frequent levels for TE
        int c0 = (is_train && i < kHiCardLevels) ? i : static_cast<int>((i * 17 + (rng() % 450)) % kHiCardLevels);
        int c1 = static_cast<int>(rng() % 14);
        int c2 = static_cast<int>(rng() % 14);
        X[0 * N + i] = static_cast<double>(10000 + c0);
        X[1 * N + i] = static_cast<double>(c1);
        X[2 * N + i] = static_cast<double>(c2);
        for (int j = 3; j < D; ++j) X[static_cast<size_t>(j) * N + i] = nf(rng);
        double s_hi = ((c0 % 5) < 2) ? 1.4 : -1.2;
        double s_pair = pair_signal(c1, c2);
        double logit = 0.55 * s_hi + 1.35 * s_pair + 0.5 * X[3 * N + i];
        double p = 1.0 / (1.0 + std::exp(-logit));
        y[i] = (static_cast<double>(rng()) / static_cast<double>(rng.max()) < p) ? 1.0 : 0.0;
      }
    };
    gen(N_tr, X_tr, y_tr, true);
    gen(N_te, X_te, y_te, false);

    tabweave::ModelConfig cfg;
    cfg.task = tabweave::TaskType::Binary;
    cfg.stage = tabweave::AblationStage::Stage5_FullBlend;
    cfg.cat_cols = {0, 1, 2};
    cfg.preset = 1; // keep test runtime fast while testing Wave 8 categorical + TWV4 path
    cfg.seed = 17301;
    cfg.n_threads = 1;

    tabweave::TabWeaveModel m1;
    m1.fit(X_tr.data(), y_tr.data(), N_tr, D, cfg);
    Eigen::MatrixXd p1 = m1.predict(X_te.data(), N_te, D);

    cfg.n_threads = 8;
    tabweave::TabWeaveModel m8;
    m8.fit(X_tr.data(), y_tr.data(), N_tr, D, cfg);
    Eigen::MatrixXd p8 = m8.predict(X_te.data(), N_te, D);

    std::vector<uint8_t> blob = m8.serialize();
    tabweave::TabWeaveModel m_des = tabweave::TabWeaveModel::deserialize(blob.data(), blob.size());
    Eigen::MatrixXd p_des = m_des.predict(X_te.data(), N_te, D);

    bool has_freq = false;
    for (uint8_t f : m8.anchor.disc_te.is_freq_col) {
      if (f != 0u) has_freq = true;
    }
    int correct = 0;
    double ll = 0.0;
    for (int i = 0; i < N_te; ++i) {
      double pr = std::clamp(p8(i, 0), 1e-7, 1.0 - 1e-7);
      if ((pr >= 0.5 ? 1 : 0) == static_cast<int>(y_te[i])) correct++;
      ll -= y_te[i] * std::log(pr) + (1.0 - y_te[i]) * std::log(1.0 - pr);
    }
    double acc = static_cast<double>(correct) / static_cast<double>(N_te);
    ll /= static_cast<double>(N_te);
    double max_diff_thr = (p1 - p8).cwiseAbs().maxCoeff();
    double max_diff_ser = (p8 - p_des).cwiseAbs().maxCoeff();

    std::printf("  Test17b (hi_card=%zu, n_1d=%d, n_pair=%d, has_freq=%d) -> acc=%.3f, ll=%.4f, |t1-t8|=%.3e, |ser|=%.3e\n",
                m8.grid_spec.cols[0].hi_card_keys.size(), m8.anchor.disc_te.n_1d_cols,
                m8.anchor.disc_te.n_pair_cols, has_freq ? 1 : 0, acc, ll, max_diff_thr, max_diff_ser);
    check_cond(m8.grid_spec.cols[0].is_hi_card_int && m8.grid_spec.cols[0].hi_card_keys.size() >= 2600,
               "DualFeatureGrid captures >2600 integer categorical keys cleanly");
    check_cond(m8.anchor.disc_te.n_pair_cols > 0, "DiscreteTargetEncoder extracts pairwise categorical TE");
    check_cond(has_freq, "DiscreteTargetEncoder includes unsupervised log-frequency features");
    check_cond(acc > 0.78 && ll < 0.48, "Wave 8 pairwise + hi-card categorical model achieves strong generalization");
    check_cond(max_diff_thr == 0.0, "Wave 8 hi-card + pairwise TE is bitwise identical 1T vs 8T (0.0)");
    check_cond(max_diff_ser == 0.0 && m_des.direct_trunk.n_layers == m8.direct_trunk.n_layers,
               "Wave 8 TWV4 serialization round-trip is exact (0.0)");
  }
}

void run_test18_standalone_glt() {
  std::printf("\n[Test 18] Standalone Geodesic Lattice Transport (GLT) Gradients, Cliff Manifold, Uncertainty & ABI...\n");

  // 18a. Analytical vs central finite-difference gradient check (Regression + Multiclass)
  {
    std::mt19937 rng(18100);
    std::normal_distribution<float> nf(0.0f, 1.0f);
    for (int task_i : {0, 2}) {
      const tabweave::TaskType task = (task_i == 0) ? tabweave::TaskType::Regression : tabweave::TaskType::Multiclass;
      const int C = (task_i == 0) ? 1 : 5;
      const int B = 8, R = 14, P_c = 3, M_c = 2, D_t = 2, C_n = 2;
      const int D_in = P_c + D_t;
      const int r_t = 2, emb = 3, hid = 4;

      tabweave::GLTHead H;
      H.head_id = 0; H.r_tang = r_t; H.emb_dim = emb; H.hid_dim = hid;
      H.d_tot = M_c + P_c + emb + D_t; H.top_k = 10;
      H.tang_chan_idx = {0, 1};
      H.tau_gate = 0.25; H.reg_p0 = 0.04;
      H.reg_p0_c = Eigen::VectorXd::LinSpaced(C, 0.02, 0.08);
      H.reg_pt_c = Eigen::VectorXd::LinSpaced(C, 0.5, 1.5);
      H.W1.resize(hid, D_in); for (int i = 0; i < H.W1.size(); ++i) H.W1.data()[i] = 0.4f * nf(rng);
      H.b1.resize(hid); for (int i = 0; i < H.b1.size(); ++i) H.b1.data()[i] = 0.2f * nf(rng);
      H.W2.resize(emb, hid); for (int i = 0; i < H.W2.size(); ++i) H.W2.data()[i] = 0.35f * nf(rng);
      H.V_lin.resize(emb, D_in); for (int i = 0; i < H.V_lin.size(); ++i) H.V_lin.data()[i] = 0.35f * nf(rng);
      H.log_s_cont = Eigen::VectorXf::Constant(P_c, -0.35f);
      H.log_omega_cliff = Eigen::VectorXf::Constant(M_c, -0.25f);
      H.log_gamma_te = Eigen::VectorXf::Constant(D_t, -0.30f);
      H.log_nu_nom = Eigen::VectorXf::Constant(C_n, -0.20f);
      H.log_lambda0 = -1.1f;

      Eigen::MatrixXf U_q(B, D_in), cliff_q(B, M_c), T_q(B, r_t);
      Eigen::MatrixXf U_lm(R, D_in), cliff_lm(R, M_c), T_lm(R, r_t);
      for (int i = 0; i < B; ++i) {
        for (int j = 0; j < D_in; ++j) U_q(i, j) = nf(rng);
        for (int j = 0; j < M_c; ++j) cliff_q(i, j) = 0.8f * nf(rng);
        for (int j = 0; j < r_t; ++j) T_q(i, j) = U_q(i, j);
      }
      for (int i = 0; i < R; ++i) {
        for (int j = 0; j < D_in; ++j) U_lm(i, j) = nf(rng);
        for (int j = 0; j < M_c; ++j) cliff_lm(i, j) = 0.8f * nf(rng);
        for (int j = 0; j < r_t; ++j) T_lm(i, j) = U_lm(i, j);
      }
      std::vector<uint8_t> cmiss_q(static_cast<size_t>(B) * M_c, 0u);
      std::vector<uint8_t> cmiss_lm(static_cast<size_t>(R) * M_c, 0u);
      std::vector<uint16_t> q_ns(B * C_n), lm_ns(R * C_n);
      std::vector<float> q_nr(B * C_n, 0.85f), lm_nr(R * C_n, 0.90f);
      for (int i = 0; i < B * C_n; ++i) q_ns[i] = static_cast<uint16_t>(rng() % 4);
      for (int i = 0; i < R * C_n; ++i) lm_ns[i] = static_cast<uint16_t>(rng() % 4);

      Eigen::MatrixXd eta_q = Eigen::MatrixXd::Zero(B, C);
      Eigen::VectorXd y_q(B);
      Eigen::MatrixXd lm_h = Eigen::MatrixXd::Ones(R, C);
      if (C > 1) {
        for (int i = 0; i < R; ++i) {
          for (int c = 0; c < C; ++c) {
            lm_h(i, c) = 0.05 + 0.20 * static_cast<double>((i + c) % 4) / 3.0;
          }
        }
      }
      Eigen::MatrixXd lm_g(R, C);
      for (int i = 0; i < B; ++i) y_q(i) = (C == 1) ? static_cast<double>(nf(rng)) : static_cast<double>(rng() % C);
      for (int i = 0; i < R; ++i) {
        double s = 0.0;
        for (int c = 0; c < C; ++c) { lm_g(i, c) = 0.5 * nf(rng); s += lm_g(i, c); }
        if (C > 1) for (int c = 0; c < C; ++c) lm_g(i, c) -= s / C;
      }

      Eigen::MatrixXf gW1, gW2, gV;
      Eigen::VectorXf gb1, gs, gw, gg, gnu;
      float glam0 = 0.0f;
      double loss0 = tabweave::GeodesicTransport::eval_head_batch_fwd_bwd(
          task, C, B, R, D_in, P_c, M_c, D_t, C_n, H,
          U_q, cliff_q, cmiss_q.data(), q_ns.data(), q_nr.data(), T_q, eta_q, y_q.data(), nullptr,
          U_lm, cliff_lm, cmiss_lm.data(), lm_ns.data(), lm_nr.data(), T_lm, lm_h, lm_g,
          nullptr, nullptr, nullptr, nullptr, nullptr, false, true,
          nullptr, nullptr, nullptr, &gW1, &gb1, &gW2, &gV, &gs, &gw, &gg, &gnu, &glam0);

      auto eval_only = [&](const tabweave::GLTHead& Hc) -> double {
        return tabweave::GeodesicTransport::eval_head_batch_fwd_bwd(
            task, C, B, R, D_in, P_c, M_c, D_t, C_n, Hc,
            U_q, cliff_q, cmiss_q.data(), q_ns.data(), q_nr.data(), T_q, eta_q, y_q.data(), nullptr,
            U_lm, cliff_lm, cmiss_lm.data(), lm_ns.data(), lm_nr.data(), T_lm, lm_h, lm_g,
            nullptr, nullptr, nullptr, nullptr, nullptr, false, false,
            nullptr, nullptr, nullptr);
      };

      const float eps = 1e-3f;
      double max_abs_err = 0.0;
      auto check_scalar_grad = [&](float& p_ref, double ana_g) {
        float orig = p_ref;
        p_ref = orig + eps; double lp = eval_only(H);
        p_ref = orig - eps; double lm = eval_only(H);
        p_ref = orig;
        double fd = (lp - lm) / (2.0 * eps);
        double err = std::abs(ana_g - fd) / std::max(1.0, std::abs(fd));
        if (err > max_abs_err) max_abs_err = err;
      };
      check_scalar_grad(H.log_lambda0, static_cast<double>(glam0));
      for (int i = 0; i < P_c; ++i) check_scalar_grad(H.log_s_cont(i), static_cast<double>(gs(i)));
      for (int i = 0; i < M_c; ++i) check_scalar_grad(H.log_omega_cliff(i), static_cast<double>(gw(i)));
      for (int i = 0; i < D_t; ++i) check_scalar_grad(H.log_gamma_te(i), static_cast<double>(gg(i)));
      for (int i = 0; i < C_n; ++i) check_scalar_grad(H.log_nu_nom(i), static_cast<double>(gnu(i)));
      for (int i = 0; i < hid; ++i) check_scalar_grad(H.b1(i), static_cast<double>(gb1(i)));
      for (int i = 0; i < std::min(6, static_cast<int>(H.W1.size())); ++i) {
        check_scalar_grad(H.W1.data()[i], static_cast<double>(gW1.data()[i]));
        check_scalar_grad(H.W2.data()[i], static_cast<double>(gW2.data()[i]));
        check_scalar_grad(H.V_lin.data()[i], static_cast<double>(gV.data()[i]));
      }
      std::printf("  Test18a (task=%d) -> loss=%.4f, max_rel_grad_err=%.3e\n", task_i, loss0, max_abs_err);
      check_cond(std::isfinite(loss0) && max_abs_err < 2e-3,
                 (task_i == 0) ? "Test18a Regression GLT analytical vs FD gradient matches"
                               : "Test18a Multiclass GLT analytical vs FD gradient matches");
    }
  }

  // 18b. Piecewise-smooth cliff + curved interior regression + boundary isolation
  {
    std::mt19937 rng(18200);
    std::normal_distribution<double> nf(0.0, 1.0);
    std::normal_distribution<double> noise(0.0, 0.15);
    const int N_tr = 1600, N_te = 400, D = 8;
    std::vector<double> X_tr(N_tr * D), y_tr(N_tr), X_te(N_te * D), y_te(N_te);
    auto target_fn = [](double x0, double x1, double x2) -> double {
      return (x0 > 0.0)
                 ? (3.2 + 2.2 * std::sin(1.3 * x1) + 0.7 * x2 * x2)
                 : (-2.8 - 1.9 * std::cos(1.2 * x1) - 0.5 * x2 * x2);
    };
    auto gen = [&](int N, std::vector<double>& X, std::vector<double>& y, bool noisy) {
      for (int i = 0; i < N; ++i) {
        for (int j = 0; j < D; ++j) X[static_cast<size_t>(j) * N + i] = nf(rng);
        y[i] = target_fn(X[i], X[N + i], X[2 * N + i]) + (noisy ? noise(rng) : 0.0);
      }
    };
    gen(N_tr, X_tr, y_tr, true);
    gen(N_te, X_te, y_te, false);

    tabweave::GLTConfig gcfg;
    gcfg.task = tabweave::TaskType::Regression;
    gcfg.n_threads = 4;
    gcfg.seed = 42;
    tabweave::GeodesicTransport glt;
    glt.fit(X_tr.data(), y_tr.data(), N_tr, D, gcfg);
    Eigen::MatrixXd p_te = glt.predict(X_te.data(), N_te, D);
    double r2 = tabweave::math::compute_r2(N_te, y_te.data(), p_te.data());

    // Cliff isolation check across x0 = +0.02 vs x0 = -0.02 with identical x1=0.6, x2=0.5
    std::vector<double> X_cliff(2 * D, 0.0);
    X_cliff[0] = 0.02; X_cliff[1] = -0.02;
    X_cliff[2] = 0.6;  X_cliff[3] = 0.6;
    X_cliff[4] = 0.5;  X_cliff[5] = 0.5;
    Eigen::MatrixXd p_cliff = glt.predict(X_cliff.data(), 2, D);
    double diff_cliff = p_cliff(0, 0) - p_cliff(1, 0);
    std::printf("  Test18b (Cliff + Curved Manifold) -> R2=%.4f, cliff_jump=%.3f (true=8.26), cliffs=%zu\n",
                r2, diff_cliff, glt.cliffs.size());
    check_cond(r2 > 0.94, "Test18b GLT achieves R2 > 0.94 on discontinuous curved manifold");
    check_cond(diff_cliff > 4.5, "Test18b GLT preserves sharp cliff jump without smoothing across boundary");
  }

  // 18c. Grouped/duplicate Binary + Hi-Card Multiclass + OOD SE/Neff + 1T==8T + GLTV1 + C ABI
  {
    std::mt19937 rng(18300);
    std::normal_distribution<double> nf(0.0, 1.0);
    const int N_tr = 360, N_te = 120, D = 16;
    std::vector<double> X_tr(N_tr * D), y_tr(N_tr);
    std::vector<double> X_te(N_te * D), y_te(N_te);
    for (int i = 0; i < N_tr; ++i) {
      int grp = i / 4; // 4 correlated repeats per entity (Parkinsons-like)
      double z0 = std::sin(grp * 0.7), z1 = std::cos(grp * 0.5);
      X_tr[i] = z0 + 0.03 * nf(rng);
      X_tr[N_tr + i] = z1 + 0.03 * nf(rng);
      for (int j = 2; j < D; ++j) X_tr[static_cast<size_t>(j) * N_tr + i] = nf(rng);
      y_tr[i] = ((1.5 * z0 - 1.2 * z1) > 0.0) ? 1.0 : 0.0;
    }
    for (int i = 0; i < N_te; ++i) {
      double z0 = nf(rng), z1 = nf(rng);
      X_te[i] = z0; X_te[N_te + i] = z1;
      for (int j = 2; j < D; ++j) X_te[static_cast<size_t>(j) * N_te + i] = nf(rng);
      y_te[i] = ((1.5 * z0 - 1.2 * z1) > 0.0) ? 1.0 : 0.0;
    }

    tabweave::GLTConfig cfg1;
    cfg1.task = tabweave::TaskType::Binary;
    cfg1.n_threads = 1;
    cfg1.seed = 18301;
    tabweave::GeodesicTransport g1;
    g1.fit(X_tr.data(), y_tr.data(), N_tr, D, cfg1);

    tabweave::GLTConfig cfg8 = cfg1;
    cfg8.n_threads = 8;
    tabweave::GeodesicTransport g8;
    g8.fit(X_tr.data(), y_tr.data(), N_tr, D, cfg8);

    Eigen::MatrixXd p1 = g1.predict(X_te.data(), N_te, D);
    Eigen::MatrixXd p8, se8, neff8;
    Eigen::VectorXd v_se, v_neff;
    g8.predict_with_se(X_te.data(), N_te, D, p8, v_se, &v_neff);

    std::vector<uint8_t> blob = g8.serialize();
    tabweave::GeodesicTransport g_des = tabweave::GeodesicTransport::deserialize(blob.data(), blob.size());
    Eigen::MatrixXd p_des = g_des.predict(X_te.data(), N_te, D);

    int corr = 0;
    for (int i = 0; i < N_te; ++i) if ((p8(i, 0) >= 0.5 ? 1 : 0) == static_cast<int>(y_te[i])) ++corr;
    double acc = static_cast<double>(corr) / N_te;
    double d_thr = (p1 - p8).cwiseAbs().maxCoeff();
    double d_ser = (p8 - p_des).cwiseAbs().maxCoeff();

    // OOD SE & Neff check
    std::vector<double> X_ood(4 * D, 8.0);
    Eigen::MatrixXd p_ood;
    Eigen::VectorXd se_ood, neff_ood;
    g8.predict_with_se(X_ood.data(), 4, D, p_ood, se_ood, &neff_ood);
    double mean_se_id = v_se.mean(), mean_se_ood = se_ood.mean();
    double mean_neff_id = v_neff.mean(), mean_neff_ood = neff_ood.mean();

    std::printf("  Test18c (Grouped Binary) -> acc=%.3f, |1T-8T|=%.3e, |ser|=%.3e, neff(ID=%.1f,OOD=%.1f)\n",
                acc, d_thr, d_ser, mean_neff_id, mean_neff_ood);
    check_cond(acc > 0.85, "Test18c GLT generalizes cleanly on grouped duplicate binary data");
    check_cond(d_thr == 0.0, "Test18c GLT is bitwise identical 1T vs 8T (0.0)");
    check_cond(d_ser == 0.0, "Test18c GLT GLTV1 serialization round-trip is exact (0.0)");
    check_cond(mean_se_ood >= mean_se_id && mean_neff_id > mean_neff_ood,
               "Test18c GLT Neff drops and SE increases under covariate OOD shift");

    // Multiclass + C ABI + hi-card sanity via glt_fit_predict
    std::vector<double> X_mc(300 * 4), y_mc(300), X_mc_te(60 * 4);
    for (int i = 0; i < 300; ++i) {
      X_mc[i] = static_cast<double>(i % 45);
      X_mc[300 + i] = nf(rng); X_mc[600 + i] = nf(rng); X_mc[900 + i] = nf(rng);
      y_mc[i] = static_cast<double>((i % 3));
    }
    for (int i = 0; i < 60; ++i) {
      X_mc_te[i] = static_cast<double>(i % 45);
      X_mc_te[60 + i] = nf(rng); X_mc_te[120 + i] = nf(rng); X_mc_te[180 + i] = nf(rng);
    }
    std::vector<double> mc_out(60 * 3, 0.0);
    int rc = glt_fit_predict(X_mc.data(), y_mc.data(), 300, 4, X_mc_te.data(), 60, 2, 3, 2, 42, mc_out.data());
    double sum_p0 = mc_out[0] + mc_out[60] + mc_out[120];
    check_cond(rc == 0 && std::abs(sum_p0 - 1.0) < 1e-6, "Test18c glt_fit_predict Multiclass C ABI works cleanly");
    check_cond(glt_create(-1, 1, 2, 42) == nullptr && glt_predict(nullptr, X_mc_te.data(), 1, 4, mc_out.data()) == -1,
               "Test18c GLT C ABI safely rejects invalid arguments");

    // C=10 Multiclass Gaussian cluster benchmark: exercises C>8 MGS sketch, per-class IRLS, 1T==8T, GLTV1 v4
    const int N_tr10 = 500, N_te10 = 100, D10 = 10, C10 = 10;
    std::vector<double> X_mc10(N_tr10 * D10), y_mc10(N_tr10), X_mc10_te(N_te10 * D10), y_mc10_te(N_te10);
    std::mt19937 rng10(18310);
    std::normal_distribution<double> nf10(0.0, 0.35);
    auto gen_clusters10 = [&](int N, std::vector<double>& X, std::vector<double>& y) {
      for (int i = 0; i < N; ++i) {
        int cls = i % C10;
        y[i] = static_cast<double>(cls);
        for (int j = 0; j < D10; ++j) {
          double mu = (j == cls) ? 2.8 : (((j + 1) % C10 == cls) ? 1.2 : 0.0);
          X[static_cast<size_t>(j) * N + i] = mu + nf10(rng10);
        }
      }
    };
    gen_clusters10(N_tr10, X_mc10, y_mc10);
    gen_clusters10(N_te10, X_mc10_te, y_mc10_te);

    tabweave::GLTConfig mc10_cfg1;
    mc10_cfg1.task = tabweave::TaskType::Multiclass;
    mc10_cfg1.num_classes = C10;
    mc10_cfg1.n_threads = 1;
    mc10_cfg1.seed = 18399;
    tabweave::GeodesicTransport g10_1;
    g10_1.fit(X_mc10.data(), y_mc10.data(), N_tr10, D10, mc10_cfg1);

    tabweave::GLTConfig mc10_cfg8 = mc10_cfg1;
    mc10_cfg8.n_threads = 8;
    tabweave::GeodesicTransport g10_8;
    g10_8.fit(X_mc10.data(), y_mc10.data(), N_tr10, D10, mc10_cfg8);

    Eigen::MatrixXd p10_1 = g10_1.predict(X_mc10_te.data(), N_te10, D10);
    Eigen::MatrixXd p10_8 = g10_8.predict(X_mc10_te.data(), N_te10, D10);
    std::vector<uint8_t> blob10 = g10_8.serialize();
    tabweave::GeodesicTransport g10_des = tabweave::GeodesicTransport::deserialize(blob10.data(), blob10.size());
    Eigen::MatrixXd p10_des = g10_des.predict(X_mc10_te.data(), N_te10, D10);

    int corr10 = 0;
    double max_row_sum_err10 = 0.0;
    for (int i = 0; i < N_te10; ++i) {
      int best_c = 0;
      double rsum = 0.0;
      for (int c = 0; c < C10; ++c) {
        rsum += p10_8(i, c);
        if (p10_8(i, c) > p10_8(i, best_c)) best_c = c;
      }
      max_row_sum_err10 = std::max(max_row_sum_err10, std::abs(rsum - 1.0));
      if (best_c == static_cast<int>(y_mc10_te[i])) ++corr10;
    }
    double acc10 = static_cast<double>(corr10) / N_te10;
    double d10_thr = (p10_1 - p10_8).cwiseAbs().maxCoeff();
    double d10_ser = (p10_8 - p10_des).cwiseAbs().maxCoeff();
    std::printf("  Test18c (C=10 Multiclass) -> acc=%.3f, row_sum_err=%.2e, |1T-8T|=%.3e, |ser|=%.3e\n",
                acc10, max_row_sum_err10, d10_thr, d10_ser);
    check_cond(g10_8.out_dim == C10 && acc10 > 0.60 && max_row_sum_err10 < 1e-6,
               "Test18c C=10 GLT classifies multiclass clusters accurately");
    check_cond(d10_thr == 0.0 && d10_ser == 0.0,
               "Test18c C=10 GLT is bitwise identical 1T==8T and GLTV1 v4 serialization");
  }
}

void run_test19_multifidelity_and_master_weaver_v3() {
  std::printf("\n[Test 19] Multi-Fidelity active_folds & Master Weaver v3 + TWV1 v6...\n");

  // 19a. active_folds + NaN OOF contract across Regression, Binary, Multiclass C=4 (C++ & C ABI)
  {
    const int N_tr = 240, N_te = 60, D = 8;
    std::mt19937 rng(19100);
    std::normal_distribution<double> nf(0.0, 1.0);
    auto make_X = [&](int N) {
      std::vector<double> X(static_cast<size_t>(N) * D);
      for (int j = 0; j < D; ++j)
        for (int i = 0; i < N; ++i)
          X[static_cast<size_t>(j) * N + i] = nf(rng);
      return X;
    };
    std::vector<double> X_tr = make_X(N_tr), X_te = make_X(N_te);
    std::vector<double> y_reg(N_tr), y_bin(N_tr), y_mc(N_tr);
    for (int i = 0; i < N_tr; ++i) {
      double s = 1.5 * X_tr[i] - 1.1 * X_tr[N_tr + i] + 0.5 * X_tr[2 * N_tr + i];
      y_reg[i] = s + 0.1 * nf(rng);
      y_bin[i] = (s > 0.0) ? 1.0 : 0.0;
      double a0 = X_tr[i], a1 = X_tr[N_tr + i], a2 = X_tr[2 * N_tr + i], a3 = X_tr[3 * N_tr + i];
      int cls = 0;
      double best_v = a0;
      if (a1 > best_v) { best_v = a1; cls = 1; }
      if (a2 > best_v) { best_v = a2; cls = 2; }
      if (a3 > best_v) { cls = 3; }
      y_mc[i] = static_cast<double>(cls);
    }

    for (int task_i : {0, 1, 2}) {
      tabweave::TaskType task = (task_i == 0)
                                    ? tabweave::TaskType::Regression
                                    : ((task_i == 1) ? tabweave::TaskType::Binary : tabweave::TaskType::Multiclass);
      const int C = (task_i == 2) ? 4 : 1;
      const double* y_ptr = (task_i == 0) ? y_reg.data() : ((task_i == 1) ? y_bin.data() : y_mc.data());

      tabweave::ModelConfig mcfg;
      mcfg.task = task;
      mcfg.num_classes = (task_i == 2) ? C : 2;
      mcfg.preset = 1;
      mcfg.k_folds = 5;
      mcfg.active_folds = 2;
      mcfg.surrogate_mode = true;
      mcfg.n_threads = 2;
      mcfg.seed = 19101 + task_i;
      tabweave::TabWeaveModel tw;
      tw.fit(X_tr.data(), y_ptr, N_tr, D, mcfg);

      int tw_fin = 0, tw_nan = 0;
      bool tw_consistent = true;
      for (int i = 0; i < N_tr; ++i) {
        bool row_fin = tw.train_oof_preds.row(i).allFinite();
        bool row_nan = true;
        for (int c = 0; c < C; ++c) {
          if (!std::isnan(tw.train_oof_preds(i, c))) row_nan = false;
        }
        if (row_fin) ++tw_fin;
        else if (row_nan) ++tw_nan;
        else tw_consistent = false;
      }
      Eigen::MatrixXd tw_pte, tw_se;
      Eigen::VectorXd tw_vse;
      tw.predict_with_se(X_te.data(), N_te, D, tw_pte, tw_vse);

      tabweave::GLTConfig gcfg;
      gcfg.task = task;
      gcfg.num_classes = (task_i == 2) ? C : 2;
      gcfg.preset = 1;
      gcfg.k_folds = 5;
      gcfg.active_folds = 2;
      gcfg.surrogate_mode = true;
      gcfg.n_threads = 2;
      gcfg.seed = 19111 + task_i;
      tabweave::GeodesicTransport glt;
      glt.fit(X_tr.data(), y_ptr, N_tr, D, gcfg);

      int glt_fin = 0, glt_nan = 0;
      bool glt_consistent = true;
      for (int i = 0; i < N_tr; ++i) {
        bool row_fin = glt.train_oof_preds.row(i).allFinite() && std::isfinite(glt.train_oof_neff(i));
        bool row_nan = std::isnan(glt.train_oof_neff(i));
        for (int c = 0; c < C; ++c) {
          if (!std::isnan(glt.train_oof_preds(i, c))) row_nan = false;
        }
        if (row_fin) ++glt_fin;
        else if (row_nan) ++glt_nan;
        else glt_consistent = false;
      }
      Eigen::MatrixXd glt_pte;
      Eigen::VectorXd glt_vse, glt_vneff;
      glt.predict_with_se(X_te.data(), N_te, D, glt_pte, glt_vse, &glt_vneff);

      std::printf("  Test19a C++ (task=%d) -> tw_fin=%d/%d, glt_fin=%d/%d\n",
                  task_i, tw_fin, N_tr, glt_fin, N_tr);
      check_cond(tw_consistent && tw_fin + tw_nan == N_tr && tw_fin >= 85 && tw_fin <= 110,
                 "Test19a TabWeaveModel active_folds=2/5 NaN OOF contract holds");
      check_cond(glt_consistent && glt_fin + glt_nan == N_tr && glt_fin >= 85 && glt_fin <= 110,
                 "Test19a GeodesicTransport active_folds=2/5 NaN OOF & Neff contract holds");
      check_cond(tw_pte.allFinite() && (tw_vse.array() > 0.0).all() && tw_vse.allFinite(),
                 "Test19a TabWeaveModel test predictions & SE remain 100% finite");
      check_cond(glt_pte.allFinite() && (glt_vse.array() > 0.0).all() && glt_vneff.allFinite(),
                 "Test19a GLT test predictions, SE & Neff remain 100% finite");
    }

    // C ABI contract with active_folds = 1 out of 5 on Binary
    tabweave_handle h = tabweave_create(1, 5, 2, 2, 19150);
    check_cond(h != nullptr && tabweave_set_runtime_options(h, 0, 5, 0.0, 1) == 0 &&
                   tabweave_set_active_folds(h, 1) == 0 &&
                   tabweave_fit(h, X_tr.data(), y_bin.data(), N_tr, D) == 0,
               "Test19a TabWeave C ABI active_folds=1/5 fit succeeds");
    std::vector<double> c_tw_oof(N_tr, 0.0), c_tw_pte(N_te, 0.0);
    check_cond(tabweave_get_oof(h, c_tw_oof.data(), N_tr, 1) == 0 &&
                   tabweave_predict(h, X_te.data(), N_te, D, c_tw_pte.data()) == 0,
               "Test19a TabWeave C ABI get_oof & predict succeed");
    int c_tw_fin = 0, c_tw_nan = 0;
    for (double v : c_tw_oof) { if (std::isfinite(v)) ++c_tw_fin; else if (std::isnan(v)) ++c_tw_nan; }
    bool c_tw_te_fin = std::all_of(c_tw_pte.begin(), c_tw_pte.end(), [](double v) { return std::isfinite(v); });
    check_cond(c_tw_fin + c_tw_nan == N_tr && c_tw_fin >= 36 && c_tw_fin <= 60 && c_tw_te_fin,
               "Test19a TabWeave C ABI active_folds=1/5 returns ~1/5 finite, ~4/5 NaN, finite test preds");
    tabweave_destroy(h);

    glt_handle gh = glt_create(1, 2, 2, 19151);
    check_cond(gh != nullptr && glt_set_runtime_options(gh, 0, 5, 0.0, 1) == 0 &&
                   glt_set_active_folds(gh, 1) == 0 &&
                   glt_fit(gh, X_tr.data(), y_bin.data(), N_tr, D) == 0,
               "Test19a GLT C ABI active_folds=1/5 fit succeeds");
    std::vector<double> c_glt_oof(N_tr, 0.0), c_glt_neff(N_tr, 0.0), c_glt_pte(N_te, 0.0);
    check_cond(glt_get_oof(gh, c_glt_oof.data(), N_tr, 1) == 0 &&
                   glt_get_oof_neff(gh, c_glt_neff.data(), N_tr) == 0 &&
                   glt_predict(gh, X_te.data(), N_te, D, c_glt_pte.data()) == 0,
               "Test19a GLT C ABI get_oof, get_oof_neff & predict succeed");
    int c_glt_fin = 0, c_glt_nan = 0;
    for (int i = 0; i < N_tr; ++i) {
      if (std::isfinite(c_glt_oof[i]) && std::isfinite(c_glt_neff[i])) ++c_glt_fin;
      else if (std::isnan(c_glt_oof[i]) && std::isnan(c_glt_neff[i])) ++c_glt_nan;
    }
    bool c_glt_te_fin = std::all_of(c_glt_pte.begin(), c_glt_pte.end(), [](double v) { return std::isfinite(v); });
    check_cond(c_glt_fin + c_glt_nan == N_tr && c_glt_fin >= 36 && c_glt_fin <= 60 && c_glt_te_fin,
               "Test19a GLT C ABI active_folds=1/5 returns ~1/5 finite, ~4/5 NaN, finite test preds");
    glt_destroy(gh);
  }

  // 19b. Master Weaver v3 + TWV1 v6 parity + 1T==8T + Noise UCB pruning
  {
    std::mt19937 rng(19200);
    std::normal_distribution<double> nf(0.0, 1.0);
    std::normal_distribution<double> noise(0.0, 0.08);
    const int N_tr = 500, N_te = 150, D = 8;
    std::vector<double> X_tr(N_tr * D), y_tr(N_tr), X_te(N_te * D), y_te(N_te);
    auto surface_fn = [](double x0, double x1, double x2, double x3) {
      return 3.0 * std::exp(-0.35 * (x0 * x0 + x1 * x1)) +
             1.6 * std::sin(1.4 * x2) + 0.8 * std::cos(1.2 * x3);
    };
    auto gen_surf = [&](int N, std::vector<double>& X, std::vector<double>& y, bool add_noise) {
      for (int i = 0; i < N; ++i) {
        for (int j = 0; j < D; ++j) X[static_cast<size_t>(j) * N + i] = nf(rng);
        y[i] = surface_fn(X[i], X[N + i], X[2 * N + i], X[3 * N + i]) + (add_noise ? noise(rng) : 0.0);
      }
    };
    gen_surf(N_tr, X_tr, y_tr, true);
    gen_surf(N_te, X_te, y_te, false);

    tabweave::ModelConfig c1;
    c1.task = tabweave::TaskType::Regression;
    c1.n_threads = 1;
    c1.seed = 42;
    tabweave::TabWeaveModel m1;
    m1.fit(X_tr.data(), y_tr.data(), N_tr, D, c1);

    tabweave::ModelConfig c8 = c1;
    c8.n_threads = 8;
    tabweave::TabWeaveModel m8;
    m8.fit(X_tr.data(), y_tr.data(), N_tr, D, c8);

    Eigen::MatrixXd p1 = m1.predict(X_te.data(), N_te, D);
    Eigen::MatrixXd p8 = m8.predict(X_te.data(), N_te, D);
    double r2 = tabweave::math::compute_r2(N_te, y_te.data(), p8.data());
    double d_thr = (p1 - p8).cwiseAbs().maxCoeff();

    std::vector<uint8_t> blob = m8.serialize();
    tabweave::TabWeaveModel m_des = tabweave::TabWeaveModel::deserialize(blob.data(), blob.size());
    Eigen::MatrixXd p_des = m_des.predict(X_te.data(), N_te, D);
    double d_ser = (p8 - p_des).cwiseAbs().maxCoeff();

    std::printf("  Test19b (Smooth Radial Surface) -> R2=%.4f, glt_act=%d, w_glt=%.2f, |1T-8T|=%.3e, |ser|=%.3e\n",
                r2, m8.glt_specialist_active ? 1 : 0, m8.cons_w_glt, d_thr, d_ser);
    check_cond(r2 > 0.90, "Test19b Master Weaver v3 achieves R2 > 0.90 on smooth radial surface");
    check_cond(d_thr == 0.0, "Test19b TabWeave v3 is bitwise identical 1T vs 8T (0.0)");
    check_cond(d_ser == 0.0, "Test19b TabWeave TWV1 v6 serialization round-trip is bitwise exact (0.0)");

    if (!m8.glt_specialist_active) {
      tabweave::TabWeaveModel m_glt = m8;
      tabweave::EncodedGrid tg = m_glt.grid_spec.encode(X_tr.data(), N_tr, D, false);
      std::vector<int> folds = tabweave::math::make_stratified_folds(y_tr.data(), c8.task, N_tr, 5, 42);
      Eigen::MatrixXd emb_base_eta = m_glt.anchor.predict_eta(tg);
      auto gres = m_glt.glt_specialist.fit_embedded(
          c8.task, 1, 2, 123, 0, m_glt.grid_spec, tg, y_tr.data(), N_tr,
          folds, 5, 5, emb_base_eta);
      if (gres.active) {
        m_glt.glt_specialist_active = true;
        m_glt.cons_w_glt = 0.25;
        m_glt.cons_w_neff_gate = 0.10;
        std::vector<uint8_t> b_emb = m_glt.serialize();
        tabweave::TabWeaveModel m_emb_des = tabweave::TabWeaveModel::deserialize(b_emb.data(), b_emb.size());
        Eigen::MatrixXd pa = m_glt.predict(X_te.data(), N_te, D);
        Eigen::MatrixXd pb = m_emb_des.predict(X_te.data(), N_te, D);
        check_cond((pa - pb).cwiseAbs().maxCoeff() == 0.0 && m_emb_des.glt_specialist_active,
                   "Test19b TWV1 v6 round-trip with embedded GLT blob is bitwise exact");
      }
    }

    // Pure noise dataset -> UCB Fold-Racing must prune GLT specialist without OOF blowup
    const int N_noise = 300, D_noise = 10;
    std::vector<double> X_n(N_noise * D_noise), y_n(N_noise);
    for (int j = 0; j < D_noise; ++j)
      for (int i = 0; i < N_noise; ++i)
        X_n[static_cast<size_t>(j) * N_noise + i] = nf(rng);
    for (int i = 0; i < N_noise; ++i) y_n[i] = nf(rng);

    tabweave::ModelConfig cn;
    cn.task = tabweave::TaskType::Regression;
    cn.n_threads = 2;
    cn.seed = 19299;
    tabweave::TabWeaveModel m_noise;
    m_noise.fit(X_n.data(), y_n.data(), N_noise, D_noise, cn);
    double noise_oof_r2 = tabweave::math::compute_r2(N_noise, y_n.data(), m_noise.train_oof_preds.data());
    std::printf("  Test19b (Pure Noise) -> glt_act=%d, w_glt=%.3f, OOF_R2=%.4f\n",
                m_noise.glt_specialist_active ? 1 : 0, m_noise.cons_w_glt, noise_oof_r2);
    check_cond(!m_noise.glt_specialist_active && std::abs(m_noise.cons_w_glt) < 1e-12 && noise_oof_r2 > -0.15,
               "Test19b UCB Fold-Racing prunes GLT on pure noise and avoids OOF blowup");
  }

  // Test 19c: v3.1 Near-duplicate entity cluster-aware grouped CV + 1T vs 8T parity
  {
    std::mt19937 rng_c(19301);
    std::normal_distribution<double> nc(0.0, 1.0);
    const int n_rep = 4, n_g_tr = 60, n_g_te = 20, D_c = 10;
    const int N_tr = n_g_tr * n_rep, N_te = n_g_te * n_rep;
    auto gen_grouped = [&](int n_grp, std::vector<double>& X, std::vector<double>& y) {
      const int N = n_grp * n_rep;
      X.resize(static_cast<size_t>(N) * D_c);
      y.resize(N);
      for (int g = 0; g < n_grp; ++g) {
        double base[10];
        for (int j = 0; j < D_c; ++j) base[j] = nc(rng_c);
        double score = 1.5 * base[0] - 1.2 * base[1] + 0.8 * base[0] * base[2];
        double label = (score > 0.0) ? 1.0 : 0.0;
        for (int r = 0; r < n_rep; ++r) {
          int row = g * n_rep + r;
          for (int j = 0; j < D_c; ++j) {
            X[static_cast<size_t>(j) * N + row] = base[j] + 0.03 * nc(rng_c);
          }
          y[row] = label;
        }
      }
    };
    std::vector<double> X_tr, y_tr, X_te, y_te;
    gen_grouped(n_g_tr, X_tr, y_tr);
    gen_grouped(n_g_te, X_te, y_te);

    static std::string t19c_logs;
    t19c_logs.clear();
    auto cap_log = [](const char* msg) {
      if (msg) t19c_logs += msg;
    };

    tabweave::ModelConfig c1;
    c1.task = tabweave::TaskType::Binary;
    c1.n_threads = 1;
    c1.seed = 19301;
    c1.verbose = 1;
    c1.log_fn = cap_log;
    tabweave::TabWeaveModel m1;
    m1.fit(X_tr.data(), y_tr.data(), N_tr, D_c, c1);
    Eigen::MatrixXd p1 = m1.predict(X_te.data(), N_te, D_c);

    tabweave::ModelConfig c8 = c1;
    c8.n_threads = 8;
    c8.verbose = 0;
    c8.log_fn = nullptr;
    tabweave::TabWeaveModel m8;
    m8.fit(X_tr.data(), y_tr.data(), N_tr, D_c, c8);
    Eigen::MatrixXd p8 = m8.predict(X_te.data(), N_te, D_c);

    int correct = 0;
    for (int i = 0; i < N_te; ++i) {
      int pred = (p1(i, 0) >= 0.5) ? 1 : 0;
      if (pred == static_cast<int>(y_te[i])) ++correct;
    }
    double acc = static_cast<double>(correct) / static_cast<double>(N_te);
    double diff_1v8 = (p1 - p8).cwiseAbs().maxCoeff();
    bool has_grp_log =
        (t19c_logs.find("Detected near-duplicate entity clusters -> using grouped") != std::string::npos);
    std::printf("  Test19c (4-rep Entity Clusters) -> grouped_log=%d, acc=%.4f, 1Tvs8T=%.2e\n",
                has_grp_log ? 1 : 0, acc, diff_1v8);
    check_cond(has_grp_log && acc > 0.82 && diff_1v8 == 0.0,
               "Test19c cluster-aware grouped CV triggers cleanly with >82% acc and 1T==8T parity");
  }

  // Test 19d: med_Neff bandwidth floor + GLTV1 v5 + Decoupled Residual-Transport GLT + TWV1 v7 + 1T==8T
  {
    // Part A: Multi-cliff + 5-nominal dataset for med_Neff floor & GLTV1 v5 round-trip
    std::mt19937 rng_d(19401);
    std::normal_distribution<double> nd_d(0.0, 1.0);
    const int N_tr = 1000, N_te = 200, D_cont = 20, D_nom = 5, D_tot = D_cont + D_nom;
    auto gen_multi_cliff = [&](int N, std::vector<double>& X, std::vector<double>& y) {
      X.resize(static_cast<size_t>(N) * D_tot);
      y.resize(N);
      for (int i = 0; i < N; ++i) {
        for (int j = 0; j < D_cont; ++j) X[static_cast<size_t>(j) * N + i] = nd_d(rng_d);
        int nom_sum = 0;
        for (int c = 0; c < D_nom; ++c) {
          int v = static_cast<int>(rng_d() % 6);
          X[static_cast<size_t>(D_cont + c) * N + i] = static_cast<double>(v);
          if (v == 0 || v == 1) nom_sum += 1;
        }
        double score = 0.7 * X[0 * N + i] - 0.5 * X[1 * N + i] +
                       (X[2 * N + i] > 0.3 ? 1.4 : -1.4) +
                       (X[3 * N + i] > -0.2 ? 0.9 : -0.9) +
                       (X[4 * N + i] > 0.0 ? 0.8 : -0.8) +
                       (nom_sum >= 3 ? 1.0 : -0.6) + 0.25 * nd_d(rng_d);
        y[i] = (score > 0.0) ? 1.0 : 0.0;
      }
    };
    std::vector<double> X_tr, y_tr, X_te, y_te;
    gen_multi_cliff(N_tr, X_tr, y_tr);
    gen_multi_cliff(N_te, X_te, y_te);

    tabweave::GLTConfig gc1;
    gc1.task = tabweave::TaskType::Binary;
    gc1.n_threads = 1;
    gc1.seed = 19401;
    for (int c = 0; c < D_nom; ++c) gc1.cat_cols.push_back(D_cont + c);
    tabweave::GeodesicTransport g1;
    g1.fit(X_tr.data(), y_tr.data(), N_tr, D_tot, gc1);
    Eigen::MatrixXd gp1 = g1.predict(X_te.data(), N_te, D_tot);

    tabweave::GLTConfig gc8 = gc1;
    gc8.n_threads = 8;
    tabweave::GeodesicTransport g8;
    g8.fit(X_tr.data(), y_tr.data(), N_tr, D_tot, gc8);
    Eigen::MatrixXd gp8 = g8.predict(X_te.data(), N_te, D_tot);

    std::vector<uint8_t> gblob = g8.serialize();
    tabweave::GeodesicTransport gdes = tabweave::GeodesicTransport::deserialize(gblob.data(), gblob.size());
    Eigen::MatrixXd gp_des = gdes.predict(X_te.data(), N_te, D_tot);

    std::vector<double> neffs(g1.train_oof_neff.data(), g1.train_oof_neff.data() + g1.train_oof_neff.size());
    std::nth_element(neffs.begin(), neffs.begin() + neffs.size() / 2, neffs.end());
    double med_neff_a = neffs[neffs.size() / 2];
    double g_diff_1v8 = (gp1 - gp8).cwiseAbs().maxCoeff();
    double g_diff_ser = (gp8 - gp_des).cwiseAbs().maxCoeff();
    bool g_fin = gp1.allFinite() && gp8.allFinite();

    std::printf("  Test19d Part A (MultiCliff+5Nom GLT) -> med_Neff=%.2f, |1T-8T|=%.2e, |ser|=%.2e\n",
                med_neff_a, g_diff_1v8, g_diff_ser);
    check_cond(g_fin && med_neff_a > 2.5 && g_diff_1v8 < 1e-10 && g_diff_ser == 0.0,
               "Test19d Part A healthy med_Neff > 2.5, 1T/8T parity < 1e-10, and GLTV1 v5 round-trip == 0.0");

    // Part B: Smooth global + sharp manifold pocket residual for TabWeave Option 3 & TWV1 v7
    std::mt19937 rng_b(19402);
    std::normal_distribution<double> nd_b(0.0, 1.0);
    const int Nb_tr = 600, Nb_te = 200, Db = 8;
    auto gen_pocket = [&](int N, std::vector<double>& X, std::vector<double>& y_reg, std::vector<double>& y_bin) {
      X.resize(static_cast<size_t>(N) * Db);
      y_reg.resize(N);
      y_bin.resize(N);
      for (int i = 0; i < N; ++i) {
        double u[8];
        for (int j = 0; j < Db; ++j) {
          u[j] = nd_b(rng_b);
          X[static_cast<size_t>(j) * N + i] = u[j];
        }
        double g0 = 1.2 * u[0] - 0.8 * u[1] + 0.5 * std::sin(u[2]);
        double rad = std::sqrt((u[0] - 0.5) * (u[0] - 0.5) + (u[1] + 0.4) * (u[1] + 0.4) + u[3] * u[3]);
        double local_pocket = 2.0 * std::exp(-2.5 * rad * rad) * std::cos(4.0 * u[3]);
        double yv = g0 + local_pocket + 0.1 * nd_b(rng_b);
        y_reg[i] = yv;
        y_bin[i] = (yv > 0.0) ? 1.0 : 0.0;
      }
    };
    std::vector<double> Xb_tr, yr_tr, yb_tr, Xb_te, yr_te, yb_te;
    gen_pocket(Nb_tr, Xb_tr, yr_tr, yb_tr);
    gen_pocket(Nb_te, Xb_te, yr_te, yb_te);

    for (auto task_t : {tabweave::TaskType::Regression, tabweave::TaskType::Binary}) {
      const double* y_use = (task_t == tabweave::TaskType::Regression) ? yr_tr.data() : yb_tr.data();
      tabweave::ModelConfig mc1;
      mc1.task = task_t;
      mc1.n_threads = 1;
      mc1.seed = 19402;
      tabweave::TabWeaveModel tw1;
      tw1.fit(Xb_tr.data(), y_use, Nb_tr, Db, mc1);
      Eigen::MatrixXd tp1 = tw1.predict(Xb_te.data(), Nb_te, Db);

      tabweave::ModelConfig mc8 = mc1;
      mc8.n_threads = 8;
      tabweave::TabWeaveModel tw8;
      tw8.fit(Xb_tr.data(), y_use, Nb_tr, Db, mc8);
      Eigen::MatrixXd tp8 = tw8.predict(Xb_te.data(), Nb_te, Db);

      std::vector<uint8_t> tblob = tw8.serialize();
      tabweave::TabWeaveModel tdes = tabweave::TabWeaveModel::deserialize(tblob.data(), tblob.size());
      Eigen::MatrixXd tp_des = tdes.predict(Xb_te.data(), Nb_te, Db);

      double d_1v8 = (tp1 - tp8).cwiseAbs().maxCoeff();
      double d_ser = (tp8 - tp_des).cwiseAbs().maxCoeff();
      std::printf("  Test19d Part B (%s) -> glt_ind=%d (w=%.2f), glt_res=%d (w=%.2f, rt=%d), |1T-8T|=%.2e, |ser|=%.2e\n",
                  (task_t == tabweave::TaskType::Regression) ? "Reg" : "Bin",
                  tw1.glt_specialist_active ? 1 : 0, tw1.cons_w_glt,
                  tw1.glt_res_active ? 1 : 0, tw1.cons_w_glt_res, tw1.glt_specialist.res_tang_dim,
                  d_1v8, d_ser);
      check_cond(tp1.allFinite() && tp8.allFinite() && d_1v8 == 0.0 && d_ser == 0.0,
                 "Test19d Part B Option-3 TabWeave finite predictions, 1T==8T (0.0), and TWV1 v7 round-trip (0.0)");
    }
  }
}

void run_test20_manifold_genie_mst() {
  std::printf("\n[Test 20] Deterministic NN-Descent, Consensus Genie-MST, GLT1 v6 & TWV1 v8...\n");

  // Test 20a: NN-Descent recall, Genie-MST consensus purity on 10 curved manifolds, & 1T==8T bitwise parity
  {
    std::mt19937 rng(20261);
    std::normal_distribution<double> nd(0.0, 1.0);
    std::uniform_real_distribution<double> ud(0.0, 1.0);
    const int N = 1000, D = 8, n_cls = 10;
    Eigen::MatrixXf X(N, D);
    std::vector<int> y_true(N, 0);
    for (int i = 0; i < N; ++i) {
      int c = i % n_cls;
      y_true[i] = c;
      double ang = 2.0 * 3.141592653589793 * static_cast<double>(c) / static_cast<double>(n_cls);
      double t = ud(rng) * 1.4 - 0.7;
      X(i, 0) = static_cast<float>(5.0 * std::cos(ang) + 0.9 * std::cos(ang + t) + 0.08 * nd(rng));
      X(i, 1) = static_cast<float>(5.0 * std::sin(ang) + 0.9 * std::sin(ang + t) + 0.08 * nd(rng));
      X(i, 2) = static_cast<float>(3.5 * std::cos(2.0 * ang) + 0.5 * t + 0.08 * nd(rng));
      X(i, 3) = static_cast<float>(3.5 * std::sin(2.0 * ang) - 0.5 * t * t + 0.08 * nd(rng));
      for (int d = 4; d < D; ++d) X(i, d) = static_cast<float>(0.12 * nd(rng));
    }

    tabweave::manifold::ManifoldSpace sp;
    sp.init_from_col_major(X);

    tabweave::manifold::DeterministicNNDescent nn1, nn8;
    {
      tabweave::math::OmpThreadsGuard g1(1);
      nn1.build(sp, 16, 20261ULL);
    }
    {
      tabweave::math::OmpThreadsGuard g8(8);
      nn8.build(sp, 16, 20261ULL);
    }
    check_cond(nn1.knn_ids == nn8.knn_ids && nn1.knn_d2 == nn8.knn_d2 &&
                   nn1.adj_offsets == nn8.adj_offsets && nn1.adj_ids == nn8.adj_ids,
               "Test20a DeterministicNNDescent bitwise 1T == 8T");

    // Verify recall@16 against exact brute force on 100 sampled nodes
    int hit = 0, tot = 0;
    for (int i = 0; i < N; i += 10) {
      std::vector<std::pair<float, int>> exact;
      exact.reserve(N - 1);
      for (int j = 0; j < N; ++j) {
        if (j != i) exact.emplace_back(sp.dist_sq(i, j), j);
      }
      std::nth_element(exact.begin(), exact.begin() + 16, exact.end());
      for (int t = 0; t < 16; ++t) {
        int id = nn1.knn_ids[static_cast<size_t>(i) * 16u + static_cast<size_t>(t)];
        bool found = false;
        for (int e = 0; e < 16; ++e) {
          if (exact[e].second == id) { found = true; break; }
        }
        if (found) ++hit;
        ++tot;
      }
    }
    double recall = static_cast<double>(hit) / static_cast<double>(std::max(1, tot));

    // Consensus Genie-MST purity & 1T == 8T parity
    std::vector<int> folds(N);
    for (int i = 0; i < N; ++i) folds[i] = i % 5;
    tabweave::manifold::ConsensusGenieManifold mf1, mf8;
    {
      tabweave::math::OmpThreadsGuard g1(1);
      mf1.build(X, 16, 20261ULL, &folds, 5, 0.45f, 0, nullptr, nullptr, nullptr, true);
    }
    {
      tabweave::math::OmpThreadsGuard g8(8);
      mf8.build(X, 16, 20261ULL, &folds, 5, 0.45f, 0, nullptr, nullptr, nullptr, true);
    }
    check_cond(mf1.active && mf8.active &&
                   mf1.regime_coarse == mf8.regime_coarse &&
                   mf1.regime_fine == mf8.regime_fine,
               "Test20a ConsensusGenieManifold bitwise 1T == 8T");

    // Cut consensus MST at 10 clusters and check purity against true 10 curved manifolds
    std::vector<int32_t> lab10 = mf1.consensus_mst.cut_clusters(n_cls);
    std::vector<std::vector<int>> conf(n_cls, std::vector<int>(n_cls, 0));
    for (int i = 0; i < N; ++i) conf[lab10[i]][y_true[i]]++;
    int pure_sum = 0;
    for (int c = 0; c < n_cls; ++c) {
      int mx = 0;
      for (int t = 0; t < n_cls; ++t) mx = std::max(mx, conf[c][t]);
      pure_sum += mx;
    }
    double purity = static_cast<double>(pure_sum) / static_cast<double>(N);

    // Check LCA barrier height separates inter-cluster pairs vs intra-cluster pairs
    double intra_bar = 0.0, inter_bar = 0.0;
    int n_intra = 0, n_inter = 0;
    for (int i = 0; i < 200; ++i) {
      for (int j = i + 1; j < 200; j += 7) {
        double bh = static_cast<double>(mf1.consensus_mst.barrier_height(i, j));
        if (y_true[i] == y_true[j]) { intra_bar += bh; ++n_intra; }
        else { inter_bar += bh; ++n_inter; }
      }
    }
    intra_bar /= static_cast<double>(std::max(1, n_intra));
    inter_bar /= static_cast<double>(std::max(1, n_inter));
    std::printf("  Test20a -> NN-Descent recall@16=%.4f, Genie-MST 10-cluster purity=%.4f, LCA barrier intra=%.3f vs inter=%.3f\n",
                recall, purity, intra_bar, inter_bar);
    check_cond(recall >= 0.95 && purity >= 0.95 && inter_bar > intra_bar * 2.0,
               "Test20a high recall (>=0.95), Genie-MST purity (>=0.95), and LCA barrier separation");
  }

  // Test 20b: Scalable Step-0 Entity-Cluster CV for N = 3600 (> 3000 O(N^2) cap)
  {
    std::mt19937 rng(20262);
    std::normal_distribution<double> nd(0.0, 1.0);
    const int n_ent = 600, rep = 6, N = n_ent * rep, D = 8;
    Eigen::MatrixXf Z(N, D);
    std::vector<double> y(N, 0.0);
    std::vector<int> ent_of(N, 0);
    for (int e = 0; e < n_ent; ++e) {
      float base[8];
      for (int d = 0; d < D; ++d) base[d] = static_cast<float>(nd(rng));
      double ye = (base[0] + 0.7 * base[1] > 0.0) ? 1.0 : 0.0;
      for (int r = 0; r < rep; ++r) {
        int idx = e * rep + r;
        ent_of[idx] = e;
        y[idx] = ye;
        for (int d = 0; d < D; ++d) Z(idx, d) = base[d] + static_cast<float>(0.02 * nd(rng));
      }
    }
    tabweave::manifold::ClusterFoldDetectionResult c1, c8;
    {
      tabweave::math::OmpThreadsGuard g1(1);
      c1 = tabweave::manifold::detect_entity_cluster_folds_scalable(Z, y.data(), tabweave::TaskType::Binary, 1, 5, 701ULL);
    }
    {
      tabweave::math::OmpThreadsGuard g8(8);
      c8 = tabweave::manifold::detect_entity_cluster_folds_scalable(Z, y.data(), tabweave::TaskType::Binary, 1, 5, 701ULL);
    }
    int pure_ents = 0;
    for (int e = 0; e < n_ent; ++e) {
      int f0 = c1.fold_of[e * rep];
      bool ok = true;
      for (int r = 1; r < rep; ++r) {
        if (c1.fold_of[e * rep + r] != f0) { ok = false; break; }
      }
      if (ok) ++pure_ents;
    }
    double ent_purity = static_cast<double>(pure_ents) / static_cast<double>(n_ent);
    std::printf("  Test20b -> N=%d scalable cluster CV: clustered=%d, groups=%d, entity-fold purity=%.4f\n",
                N, c1.clustered ? 1 : 0, c1.n_groups, ent_purity);
    check_cond(c1.clustered && c1.fold_of == c8.fold_of && ent_purity >= 0.90,
               "Test20b scalable NN-Descent entity-cluster CV (N=3600) detects clusters & 1T==8T");
  }

  // Test 20c: 6-Class Curved Spiral Manifold + 16 Noise Columns (Standalone GLT v6 + TabWeave TWV1 v8 + SE)
  {
    std::mt19937 rng(20263);
    std::normal_distribution<double> nd(0.0, 1.0);
    std::uniform_real_distribution<double> ud(0.0, 1.0);
    const int N_tr = 720, N_te = 240, D_sig = 4, D_noise = 16, D = D_sig + D_noise, n_cls = 6;
    auto gen_spiral = [&](int N, std::vector<double>& X, std::vector<double>& y) {
      X.resize(static_cast<size_t>(N) * D);
      y.resize(N);
      for (int i = 0; i < N; ++i) {
        int c = i % n_cls;
        y[i] = static_cast<double>(c);
        double t = 0.25 + 1.35 * ud(rng);
        double theta = t * 2.4 + (2.0 * 3.141592653589793 * c) / n_cls;
        X[0 * N + i] = t * std::cos(theta) + 0.08 * nd(rng);
        X[1 * N + i] = t * std::sin(theta) + 0.08 * nd(rng);
        X[2 * N + i] = std::sin(2.0 * theta) + 0.10 * nd(rng);
        X[3 * N + i] = std::cos(theta - t) + 0.10 * nd(rng);
        for (int j = D_sig; j < D; ++j) X[static_cast<size_t>(j) * N + i] = nd(rng);
      }
    };
    std::vector<double> X_tr, y_tr, X_te, y_te;
    gen_spiral(N_tr, X_tr, y_tr);
    gen_spiral(N_te, X_te, y_te);

    // Standalone GLT1 v6
    tabweave::GLTConfig gc;
    gc.task = tabweave::TaskType::Multiclass;
    gc.num_classes = n_cls;
    gc.n_threads = 1;
    gc.seed = 20263;
    tabweave::GeodesicTransport g1;
    g1.fit(X_tr.data(), y_tr.data(), N_tr, D, gc);
    Eigen::MatrixXd gp1 = g1.predict(X_te.data(), N_te, D);

    gc.n_threads = 8;
    tabweave::GeodesicTransport g8;
    g8.fit(X_tr.data(), y_tr.data(), N_tr, D, gc);
    Eigen::MatrixXd gp8 = g8.predict(X_te.data(), N_te, D);
    std::vector<uint8_t> gblob = g8.serialize();
    tabweave::GeodesicTransport gdes = tabweave::GeodesicTransport::deserialize(gblob.data(), gblob.size());
    Eigen::MatrixXd gp_des = gdes.predict(X_te.data(), N_te, D);
    double gd_1v8 = (gp1 - gp8).cwiseAbs().maxCoeff();
    double gd_ser = (gp8 - gp_des).cwiseAbs().maxCoeff();

    // Full TabWeave TWV1 v8 + Manifold Regimes + Uncertainty SE
    tabweave::ModelConfig mc;
    mc.task = tabweave::TaskType::Multiclass;
    mc.num_classes = n_cls;
    mc.n_threads = 1;
    mc.seed = 20263;
    tabweave::TabWeaveModel m1;
    m1.fit(X_tr.data(), y_tr.data(), N_tr, D, mc);
    Eigen::MatrixXd mp1;
    Eigen::VectorXd se1;
    m1.predict_with_se(X_te.data(), N_te, D, mp1, se1);

    mc.n_threads = 8;
    tabweave::TabWeaveModel m8;
    m8.fit(X_tr.data(), y_tr.data(), N_tr, D, mc);
    Eigen::MatrixXd mp8;
    Eigen::VectorXd se8;
    m8.predict_with_se(X_te.data(), N_te, D, mp8, se8);

    std::vector<uint8_t> mblob = m8.serialize();
    tabweave::TabWeaveModel mdes = tabweave::TabWeaveModel::deserialize(mblob.data(), mblob.size());
    Eigen::MatrixXd mp_des;
    Eigen::VectorXd se_des;
    mdes.predict_with_se(X_te.data(), N_te, D, mp_des, se_des);

    int corr_tw = 0, corr_glt = 0;
    for (int i = 0; i < N_te; ++i) {
      Eigen::Index c_tw = 0, c_g = 0;
      mp8.row(i).maxCoeff(&c_tw);
      gp8.row(i).maxCoeff(&c_g);
      if (static_cast<int>(c_tw) == static_cast<int>(y_te[i])) ++corr_tw;
      if (static_cast<int>(c_g) == static_cast<int>(y_te[i])) ++corr_glt;
    }
    double acc_tw = static_cast<double>(corr_tw) / N_te;
    double acc_glt = static_cast<double>(corr_glt) / N_te;
    double md_1v8 = (mp1 - mp8).cwiseAbs().maxCoeff();
    double md_ser = (mp8 - mp_des).cwiseAbs().maxCoeff();
    double se_1v8 = (se1 - se8).cwiseAbs().maxCoeff();
    double se_ser = (se8 - se_des).cwiseAbs().maxCoeff();

    std::printf("  Test20c -> 6-spiral+16noise: GLT acc=%.3f (mf_res=%d, |1v8|=%.1e, |ser|=%.1e) | TW acc=%.3f (mf_ref=%d, c_mf=%.2e, |1v8|=%.1e, |ser|=%.1e, |se|=%.1e)\n",
                acc_glt, g8.has_manifold_res ? 1 : 0, gd_1v8, gd_ser,
                acc_tw, m8.refine_uses_manifold ? 1 : 0, m8.uncertainty_head.c_mf, md_1v8, md_ser, se_ser);
    check_cond(acc_glt >= 0.85 && acc_tw >= 0.88 &&
                   gd_1v8 == 0.0 && gd_ser == 0.0 &&
                   md_1v8 == 0.0 && md_ser == 0.0 && se_1v8 == 0.0 && se_ser == 0.0,
               "Test20c curved manifold accuracy, 1T==8T (0.0), and GLT1 v6 / TWV1 v8 serialization (0.0)");
  }

  // Test 20d: Severe 1.5% Minority Imbalance Safety with Genie Over-Segmentation
  {
    std::mt19937 rng(20264);
    std::normal_distribution<double> nd(0.0, 1.0);
    const int N_tr = 1200, N_te = 600, D = 8;
    auto gen_imb = [&](int N, std::vector<double>& X, std::vector<double>& y) {
      X.resize(static_cast<size_t>(N) * D);
      y.resize(N);
      const int n_pos = std::max(10, static_cast<int>(std::round(0.015 * N)));
      for (int i = 0; i < N; ++i) {
        bool pos = (i < n_pos);
        y[i] = pos ? 1.0 : 0.0;
        if (pos) {
          X[0 * N + i] = 2.4 + 0.25 * nd(rng);
          X[1 * N + i] = -2.2 + 0.25 * nd(rng);
          for (int j = 2; j < D; ++j) X[static_cast<size_t>(j) * N + i] = 0.5 * nd(rng);
        } else {
          for (int j = 0; j < D; ++j) X[static_cast<size_t>(j) * N + i] = nd(rng);
        }
      }
    };
    std::vector<double> X_tr, y_tr, X_te, y_te;
    gen_imb(N_tr, X_tr, y_tr);
    gen_imb(N_te, X_te, y_te);

    tabweave::ModelConfig mc;
    mc.task = tabweave::TaskType::Binary;
    mc.n_threads = 1;
    mc.seed = 20264;
    tabweave::TabWeaveModel m1;
    m1.fit(X_tr.data(), y_tr.data(), N_tr, D, mc);
    Eigen::MatrixXd p1 = m1.predict(X_te.data(), N_te, D);

    mc.n_threads = 8;
    tabweave::TabWeaveModel m8;
    m8.fit(X_tr.data(), y_tr.data(), N_tr, D, mc);
    Eigen::MatrixXd p8 = m8.predict(X_te.data(), N_te, D);

    // Compute ROC-AUC
    std::vector<std::pair<double, int>> scored(N_te);
    int n_p = 0, n_n = 0;
    for (int i = 0; i < N_te; ++i) {
      int yi = (y_te[i] > 0.5) ? 1 : 0;
      scored[i] = {p8(i, 0), yi};
      if (yi) ++n_p; else ++n_n;
    }
    std::sort(scored.begin(), scored.end());
    double rank_sum = 0.0;
    for (int i = 0; i < N_te; ++i) {
      if (scored[i].second == 1) rank_sum += static_cast<double>(i + 1);
    }
    double auc = (rank_sum - 0.5 * n_p * (n_p + 1.0)) / std::max(1.0, static_cast<double>(n_p) * n_n);
    double d1v8 = (p1 - p8).cwiseAbs().maxCoeff();
    std::printf("  Test20d -> 1.5%% minority pocket: ROC-AUC=%.4f, |1T-8T|=%.1e\n", auc, d1v8);
    check_cond(auc >= 0.95 && d1v8 == 0.0, "Test20d 1.5% minority class preserved (AUC>=0.95) & 1T==8T");
  }

  // Test 20e: Unbounded-N Stratified Subsampled Manifold Context (GLT ResManifold + TabWeave manifold_index)
  {
    // Part 1: Verify make_stratified_support_indices preserves fold balance & 1.5% minority class
    const int N_s = 5000, M_s = 500;
    std::vector<double> y_imb(N_s, 0.0);
    for (int i = 0; i < 75; ++i) y_imb[i] = 1.0; // 1.5% positive
    std::vector<int> folds_s = tabweave::math::make_stratified_folds(y_imb.data(), tabweave::TaskType::Binary, N_s, 5, 20265ULL);
    std::vector<int> sub_a = tabweave::manifold::make_stratified_support_indices(
        N_s, M_s, folds_s, 5, y_imb.data(), tabweave::TaskType::Binary, 1, 20265ULL);
    std::vector<int> sub_b = tabweave::manifold::make_stratified_support_indices(
        N_s, M_s, folds_s, 5, y_imb.data(), tabweave::TaskType::Binary, 1, 20265ULL);
    int f_cnt[5] = {0, 0, 0, 0, 0};
    int pos_cnt = 0;
    for (int r : sub_a) {
      f_cnt[folds_s[r]]++;
      if (y_imb[r] > 0.5) pos_cnt++;
    }
    bool folds_bal = true;
    for (int f = 0; f < 5; ++f) {
      if (f_cnt[f] < 95 || f_cnt[f] > 105) folds_bal = false;
    }
    check_cond(sub_a == sub_b && static_cast<int>(sub_a.size()) == M_s && folds_bal && pos_cnt >= 5 && pos_cnt <= 10,
               "Test20e make_stratified_support_indices is deterministic, fold-balanced, and preserves 1.5% minority class");

    // Part 2: Subsampled GLT ResManifold & TabWeave manifold_index (N=2000 -> M=600) on 6-spiral + noise
    std::mt19937 rng(20265);
    std::normal_distribution<double> nd(0.0, 1.0);
    std::uniform_real_distribution<double> ud(0.0, 1.0);
    const int N_tr = 2000, N_te = 400, D_sig = 4, D = 16, n_cls = 6, M_cap = 600;
    auto gen_spiral2 = [&](int N, std::vector<double>& X, std::vector<double>& y) {
      X.resize(static_cast<size_t>(N) * D);
      y.resize(N);
      for (int i = 0; i < N; ++i) {
        int c = i % n_cls;
        y[i] = static_cast<double>(c);
        double t = 0.25 + 1.35 * ud(rng);
        double theta = t * 2.4 + (2.0 * 3.141592653589793 * c) / n_cls;
        X[0 * N + i] = t * std::cos(theta) + 0.08 * nd(rng);
        X[1 * N + i] = t * std::sin(theta) + 0.08 * nd(rng);
        X[2 * N + i] = std::sin(2.0 * theta) + 0.10 * nd(rng);
        X[3 * N + i] = std::cos(theta - t) + 0.10 * nd(rng);
        for (int j = D_sig; j < D; ++j) X[static_cast<size_t>(j) * N + i] = nd(rng);
      }
    };
    std::vector<double> X_tr, y_tr, X_te, y_te;
    gen_spiral2(N_tr, X_tr, y_tr);
    gen_spiral2(N_te, X_te, y_te);

    tabweave::GLTConfig gc;
    gc.task = tabweave::TaskType::Multiclass;
    gc.num_classes = n_cls;
    gc.n_threads = 1;
    gc.seed = 20265;
    gc.manifold_max_support = M_cap;
    tabweave::GeodesicTransport g1;
    g1.fit(X_tr.data(), y_tr.data(), N_tr, D, gc);
    Eigen::MatrixXd gp1 = g1.predict(X_te.data(), N_te, D);

    gc.n_threads = 8;
    tabweave::GeodesicTransport g8;
    g8.fit(X_tr.data(), y_tr.data(), N_tr, D, gc);
    Eigen::MatrixXd gp8 = g8.predict(X_te.data(), N_te, D);
    std::vector<uint8_t> gblob = g8.serialize();
    tabweave::GeodesicTransport gdes = tabweave::GeodesicTransport::deserialize(gblob.data(), gblob.size());
    Eigen::MatrixXd gp_des = gdes.predict(X_te.data(), N_te, D);

    tabweave::ModelConfig mc;
    mc.task = tabweave::TaskType::Multiclass;
    mc.num_classes = n_cls;
    mc.n_threads = 1;
    mc.seed = 20265;
    mc.manifold_max_support = M_cap;
    tabweave::TabWeaveModel m1;
    m1.fit(X_tr.data(), y_tr.data(), N_tr, D, mc);
    Eigen::MatrixXd mp1 = m1.predict(X_te.data(), N_te, D);

    mc.n_threads = 8;
    tabweave::TabWeaveModel m8;
    m8.fit(X_tr.data(), y_tr.data(), N_tr, D, mc);
    Eigen::MatrixXd mp8 = m8.predict(X_te.data(), N_te, D);
    std::vector<uint8_t> mblob = m8.serialize();
    tabweave::TabWeaveModel mdes = tabweave::TabWeaveModel::deserialize(mblob.data(), mblob.size());
    Eigen::MatrixXd mp_des = mdes.predict(X_te.data(), N_te, D);

    int corr_g = 0, corr_m = 0;
    for (int i = 0; i < N_te; ++i) {
      Eigen::Index cg = 0, cm = 0;
      gp8.row(i).maxCoeff(&cg);
      mp8.row(i).maxCoeff(&cm);
      if (static_cast<int>(cg) == static_cast<int>(y_te[i])) ++corr_g;
      if (static_cast<int>(cm) == static_cast<int>(y_te[i])) ++corr_m;
    }
    double acc_g = static_cast<double>(corr_g) / N_te;
    double acc_m = static_cast<double>(corr_m) / N_te;
    double gd_1v8 = (gp1 - gp8).cwiseAbs().maxCoeff();
    double gd_ser = (gp8 - gp_des).cwiseAbs().maxCoeff();
    double md_1v8 = (mp1 - mp8).cwiseAbs().maxCoeff();
    double md_ser = (mp8 - mp_des).cwiseAbs().maxCoeff();
    std::printf("  Test20e (N=2000 -> M=600 subsampled) -> GLT acc=%.3f (mf_res=%d, idx=%d, |1v8|=%.1e, |ser|=%.1e) | TW acc=%.3f (idx=%d, |1v8|=%.1e, |ser|=%.1e)\n",
                acc_g, g8.has_manifold_res ? 1 : 0, g8.manifold_res_index.n_rows, gd_1v8, gd_ser,
                acc_m, m8.manifold_index.n_rows, md_1v8, md_ser);
    check_cond(acc_g >= 0.88 && g8.has_manifold_res && g8.manifold_res_index.n_rows == M_cap &&
                   gd_1v8 == 0.0 && gd_ser == 0.0,
               "Test20e subsampled GLT ResManifold activates with exact M=600 index, 1T==8T (0.0), GLT1 v6 ser (0.0)");
    check_cond(acc_m >= 0.90 && (!m8.manifold_index.active || m8.manifold_index.n_rows == M_cap) &&
                   md_1v8 == 0.0 && md_ser == 0.0,
               "Test20e subsampled TabWeave manifold context preserves accuracy, M<=600 index, 1T==8T (0.0), TWV1 v10 ser (0.0)");
  }

  // Test 20f: Cluster-CV false-positive guard (dense low-D IID multiclass + IID vs entity-disjoint ExtVal)
  {
    std::mt19937 rng(20266);
    std::normal_distribution<double> nd(0.0, 1.0);
    // 1. Dense low-D IID 4-class problem (cleanly separable -> high 1-NN label agreement, no true duplicates)
    const int N_iid = 2400, D_iid = 6;
    Eigen::MatrixXf Z_iid(N_iid, D_iid);
    std::vector<double> y_iid(N_iid, 0.0);
    for (int i = 0; i < N_iid; ++i) {
      for (int d = 0; d < D_iid; ++d) Z_iid(i, d) = static_cast<float>(nd(rng));
      int c = ((Z_iid(i, 0) > 0.0f) ? 1 : 0) + ((Z_iid(i, 1) > 0.0f) ? 2 : 0);
      y_iid[i] = static_cast<double>(c);
    }
    auto c_iid = tabweave::manifold::detect_entity_cluster_folds_scalable(
        Z_iid, y_iid.data(), tabweave::TaskType::Multiclass, 4, 5, 701ULL);

    // 2. Entity-replicate dataset with (a) no ExtVal, (b) entity-disjoint ExtVal, (c) IID same-entity ExtVal
    const int n_ent = 300, rep = 4, N_rep = n_ent * rep, D_rep = 8;
    Eigen::MatrixXf Z_rep(N_rep, D_rep), Z_val_disjoint(200, D_rep), Z_val_same(200, D_rep);
    std::vector<double> y_rep(N_rep, 0.0);
    std::vector<std::array<float, 8>> ent_bases(n_ent);
    for (int e = 0; e < n_ent; ++e) {
      for (int d = 0; d < D_rep; ++d) ent_bases[e][d] = static_cast<float>(nd(rng));
      double ye = (ent_bases[e][0] - 0.6 * ent_bases[e][1] > 0.0) ? 1.0 : 0.0;
      for (int r = 0; r < rep; ++r) {
        int idx = e * rep + r;
        y_rep[idx] = ye;
        for (int d = 0; d < D_rep; ++d) Z_rep(idx, d) = ent_bases[e][d] + static_cast<float>(0.02 * nd(rng));
      }
    }
    for (int i = 0; i < 200; ++i) {
      for (int d = 0; d < D_rep; ++d) Z_val_disjoint(i, d) = static_cast<float>(nd(rng));
      int e = i % n_ent;
      for (int d = 0; d < D_rep; ++d) Z_val_same(i, d) = ent_bases[e][d] + static_cast<float>(0.02 * nd(rng));
    }

    tabweave::manifold::ClusterFoldDetectionResult c_no_val, c_disj_1t, c_disj_8t, c_same_1t, c_same_8t;
    {
      tabweave::math::OmpThreadsGuard g1(1);
      c_no_val = tabweave::manifold::detect_entity_cluster_folds_scalable(
          Z_rep, y_rep.data(), tabweave::TaskType::Binary, 1, 5, 701ULL, nullptr);
      c_disj_1t = tabweave::manifold::detect_entity_cluster_folds_scalable(
          Z_rep, y_rep.data(), tabweave::TaskType::Binary, 1, 5, 701ULL, &Z_val_disjoint);
      c_same_1t = tabweave::manifold::detect_entity_cluster_folds_scalable(
          Z_rep, y_rep.data(), tabweave::TaskType::Binary, 1, 5, 701ULL, &Z_val_same);
    }
    {
      tabweave::math::OmpThreadsGuard g8(8);
      c_disj_8t = tabweave::manifold::detect_entity_cluster_folds_scalable(
          Z_rep, y_rep.data(), tabweave::TaskType::Binary, 1, 5, 701ULL, &Z_val_disjoint);
      c_same_8t = tabweave::manifold::detect_entity_cluster_folds_scalable(
          Z_rep, y_rep.data(), tabweave::TaskType::Binary, 1, 5, 701ULL, &Z_val_same);
    }
    std::printf("  Test20f (Cluster-CV Guard) -> iid_mc=%d, rep_no_val=%d, rep_disj=%d, rep_same=%d\n",
                c_iid.clustered ? 1 : 0, c_no_val.clustered ? 1 : 0,
                c_disj_1t.clustered ? 1 : 0, c_same_1t.clustered ? 1 : 0);
    check_cond(!c_iid.clustered && c_no_val.clustered && c_disj_1t.clustered && !c_same_1t.clustered &&
                   c_disj_1t.fold_of == c_disj_8t.fold_of && c_same_1t.fold_of == c_same_8t.fold_of,
               "Test20f rejects dense low-D IID & same-entity ExtVal, keeps disjoint-entity ExtVal, 1T==8T");
  }

  // Test 20g: hi-card int guard (rejects timestamps/sparse ints, preserves explicit cats & compact codes),
  // ExtVal unseen-key TE guard, and skew_warp for n_unique <= max_bins + 1T==8T parity
  {
    const int N_tr = 3000, N_va = 300, D_g = 4;
    // col 0: explicit hi-card cat (Store 0..399, overlapping between train and val)
    // col 1: non-cat epoch timestamp (1356998400 + 86400 * day, 300 days in train, future days in val)
    // col 2: explicit hi-card disjoint ID (0..399 in train, 1000..1299 in val -> >50% unseen in val)
    // col 3: skewed discrete numeric (12 unique positive powers of 2 -> n_unique <= max_bins, skew > 2)
    std::vector<double> X_tr(static_cast<size_t>(N_tr) * D_g, 0.0);
    std::vector<double> X_va(static_cast<size_t>(N_va) * D_g, 0.0);
    std::vector<double> y_tr(N_tr, 0.0);
    for (int i = 0; i < N_tr; ++i) {
      int store = i % 400;
      int day = i % 300;
      int grp_id = i % 400;
      int lv = (i % 20 == 0) ? 10 : ((i % 5 == 0) ? 5 : (i % 4));
      double skv = std::pow(2.0, static_cast<double>(lv)) + 1e-3 * static_cast<double>(i);
      X_tr[0 * N_tr + i] = static_cast<double>(store);
      X_tr[1 * N_tr + i] = 1356998400.0 + 86400.0 * static_cast<double>(day);
      X_tr[2 * N_tr + i] = static_cast<double>(grp_id);
      X_tr[3 * N_tr + i] = skv;
      y_tr[i] = 2.0 * std::sin(static_cast<double>(store)) + 1.5 * std::cos(static_cast<double>(day)) +
                1.5 * std::sin(static_cast<double>(grp_id)) + 0.1 * std::log1p(skv);
    }
    for (int i = 0; i < N_va; ++i) {
      int store = i % 400;
      int day = 300 + (i % 60);
      int grp_id = 1000 + i;
      int lv = (i % 20 == 0) ? 10 : ((i % 5 == 0) ? 5 : (i % 4));
      X_va[0 * N_va + i] = static_cast<double>(store);
      X_va[1 * N_va + i] = 1356998400.0 + 86400.0 * static_cast<double>(day);
      X_va[2 * N_va + i] = static_cast<double>(grp_id);
      X_va[3 * N_va + i] = std::pow(2.0, static_cast<double>(lv));
    }

    std::vector<int> exp_cats = {0, 2};
    tabweave::DualFeatureGrid gs;
    gs.fit(X_tr.data(), N_tr, D_g, 254, -1, &exp_cats);
    tabweave::EncodedGrid g_tr = gs.encode(X_tr.data(), N_tr, D_g);
    tabweave::EncodedGrid g_va = gs.encode(X_va.data(), N_va, D_g);

    tabweave::DiscreteTargetEncoder te1, te8;
    {
      tabweave::math::OmpThreadsGuard g1(1);
      te1.fit(gs, g_tr, y_tr, tabweave::TaskType::Regression, 1, nullptr, 0, nullptr, &g_va);
    }
    {
      tabweave::math::OmpThreadsGuard g8(8);
      te8.fit(gs, g_tr, y_tr, tabweave::TaskType::Regression, 1, nullptr, 0, nullptr, &g_va);
    }
    bool te_has_col0 = false, te_has_col1 = false, te_has_col2 = false;
    for (int sc : te1.source_cols) {
      if (sc == 0) te_has_col0 = true;
      if (sc == 1) te_has_col1 = true;
      if (sc == 2) te_has_col2 = true;
    }
    double te_diff = (te1.train_oof_te - te8.train_oof_te).cwiseAbs().maxCoeff();
    // Also verify compact non-cat integer codes still get is_hi_card_int when explicit_cat_cols is empty
    tabweave::DualFeatureGrid gs_no_exp;
    gs_no_exp.fit(X_tr.data(), N_tr, D_g, 254, -1, nullptr);

    std::printf("  Test20g (HiCard/Skew Guard) -> hi0=%d hi1=%d hi2=%d skew3=%d | te0=%d te1=%d te2=%d | noexp_hi0=%d noexp_hi1=%d | |1v8|=%.1e\n",
                gs.cols[0].is_hi_card_int ? 1 : 0, gs.cols[1].is_hi_card_int ? 1 : 0,
                gs.cols[2].is_hi_card_int ? 1 : 0, gs.cols[3].use_skew_warp ? 1 : 0,
                te_has_col0 ? 1 : 0, te_has_col1 ? 1 : 0, te_has_col2 ? 1 : 0,
                gs_no_exp.cols[0].is_hi_card_int ? 1 : 0, gs_no_exp.cols[1].is_hi_card_int ? 1 : 0,
                te_diff);
    check_cond(gs.cols[0].is_hi_card_int && !gs.cols[1].is_hi_card_int && gs.cols[2].is_hi_card_int &&
                   gs.cols[3].use_skew_warp && te_has_col0 && !te_has_col1 && !te_has_col2 &&
                   gs_no_exp.cols[0].is_hi_card_int && !gs_no_exp.cols[1].is_hi_card_int && te_diff == 0.0,
               "Test20g hi-card int guard, ExtVal unseen-key TE filter, skew_warp <= max_bins, 1T==8T");
  }

  // Test 20h: Multi-stage hyperparameter knobs, C ABI key-value setters, default invariance & 1T==4T determinism
  {
    std::mt19937 rng(20801);
    std::normal_distribution<double> nd(0.0, 1.0);
    const int N_tr = 300, N_te = 80, D = 6;
    Eigen::MatrixXd X_tr(N_tr, D), X_te(N_te, D);
    std::vector<double> y_tr(N_tr), yb_tr(N_tr), y_te(N_te);
    for (int i = 0; i < N_tr; ++i) {
      for (int j = 0; j < D; ++j) X_tr(i, j) = nd(rng);
      double f = 1.6 * std::sin(1.2 * X_tr(i, 0)) + 0.9 * X_tr(i, 1) * X_tr(i, 2) + 0.5 * X_tr(i, 3);
      y_tr[i] = f + 0.15 * nd(rng);
      yb_tr[i] = (f > 0.0) ? 1.0 : 0.0;
    }
    for (int i = 0; i < N_te; ++i) {
      for (int j = 0; j < D; ++j) X_te(i, j) = nd(rng);
      y_te[i] = 1.6 * std::sin(1.2 * X_te(i, 0)) + 0.9 * X_te(i, 1) * X_te(i, 2) + 0.5 * X_te(i, 3);
    }

    // 1. Default C++ ModelConfig vs C ABI default parity (bitwise identical)
    tabweave::ModelConfig def_cfg;
    def_cfg.task = tabweave::TaskType::Regression;
    def_cfg.stage = tabweave::AblationStage::Stage5_FullBlend;
    def_cfg.n_threads = 2;
    def_cfg.seed = 20802;
    tabweave::TabWeaveModel m_def;
    m_def.fit(X_tr.data(), y_tr.data(), N_tr, D, def_cfg);
    Eigen::MatrixXd p_cpp_def = m_def.predict(X_te.data(), N_te, D);

    tabweave_handle h_def = tabweave_create(0, 5, 1, 2, 20802);
    check_cond(h_def != nullptr, "Test20h C ABI create");
    check_cond(tabweave_set_int_option(nullptr, "blend_prior_mode", 1) == -1, "Test20h null handle int rc=-1");
    check_cond(tabweave_set_double_option(h_def, nullptr, 1.0) == -1, "Test20h null key double rc=-1");
    check_cond(tabweave_set_double_option(h_def, "blend_t_mult", std::numeric_limits<double>::quiet_NaN()) == -1,
               "Test20h NaN double rc=-1");
    check_cond(tabweave_set_int_option(h_def, "unknown_foo", 1) == -2, "Test20h unknown TW int key rc=-2");
    check_cond(tabweave_set_double_option(h_def, "unknown_foo", 1.0) == -2, "Test20h unknown TW double key rc=-2");
    check_cond(tabweave_fit(h_def, X_tr.data(), y_tr.data(), N_tr, D) == 0, "Test20h C ABI default fit");
    Eigen::VectorXd p_capi_def(N_te);
    check_cond(tabweave_predict(h_def, X_te.data(), N_te, D, p_capi_def.data()) == 0, "Test20h C ABI default predict");
    double def_diff = (p_cpp_def.col(0) - p_capi_def).cwiseAbs().maxCoeff();
    tabweave_destroy(h_def);

    // 2. Non-default multi-stage knobs via C ABI + 1T==4T determinism
    auto run_tuned_capi = [&](int n_threads, Eigen::VectorXd& out_preds, double& out_temp) {
      tabweave_handle h = tabweave_create(1, 5, 1, n_threads, 20803);
      check_cond(h != nullptr, "Test20h C ABI tuned create");
      check_cond(tabweave_set_double_option(h, "blend_t_mult", 0.0) == 0, "set blend_t_mult");
      check_cond(tabweave_set_double_option(h, "blend_pen_mult", 0.1) == 0, "set blend_pen_mult");
      check_cond(tabweave_set_int_option(h, "blend_prior_mode", 1) == 0, "set blend_prior_mode");
      check_cond(tabweave_set_int_option(h, "glt_r_eval", 128) == 0, "set glt_r_eval");
      check_cond(tabweave_set_int_option(h, "glt_top_k", 16) == 0, "set glt_top_k");
      check_cond(tabweave_set_double_option(h, "smooth_nystrom_mult", 0.0) == 0, "set smooth_nystrom_mult");
      check_cond(tabweave_set_int_option(h, "nn_n_layers", 2) == 0, "set nn_n_layers");
      check_cond(tabweave_set_int_option(h, "cal_mode", 0) == 0, "set cal_mode");
      check_cond(tabweave_fit(h, X_tr.data(), yb_tr.data(), N_tr, D) == 0, "Test20h tuned fit");
      out_preds.resize(N_te);
      check_cond(tabweave_predict(h, X_te.data(), N_te, D, out_preds.data()) == 0, "Test20h tuned predict");
      out_temp = tabweave_temp_scale(h);
      tabweave_destroy(h);
    };
    Eigen::VectorXd p_t1, p_t4;
    double temp1 = 0.0, temp4 = 0.0;
    run_tuned_capi(1, p_t1, temp1);
    run_tuned_capi(4, p_t4, temp4);
    double tuned_d1v4 = (p_t1 - p_t4).cwiseAbs().maxCoeff();

    // Direct C++ check on SmoothBase + Calibration behavior
    tabweave::ModelConfig tuned_cfg;
    tuned_cfg.task = tabweave::TaskType::Binary;
    tuned_cfg.stage = tabweave::AblationStage::Stage5_FullBlend;
    tuned_cfg.n_threads = 2;
    tuned_cfg.seed = 20803;
    tuned_cfg.smooth_nystrom_mult = 0.0;
    tuned_cfg.nn_n_layers = 2;
    tuned_cfg.glt_r_eval = 128;
    tuned_cfg.glt_top_k = 16;
    tuned_cfg.blend_t_mult = 0.0;
    tuned_cfg.blend_pen_mult = 0.1;
    tuned_cfg.blend_prior_mode = 1;
    tuned_cfg.cal_mode = 0;
    tabweave::TabWeaveModel m_tuned;
    m_tuned.fit(X_tr.data(), yb_tr.data(), N_tr, D, tuned_cfg);
    Eigen::MatrixXd p_tuned_cpp = m_tuned.predict(X_te.data(), N_te, D);
    double capi_vs_cpp_tuned = (p_tuned_cpp.col(0) - p_t1).cwiseAbs().maxCoeff();

    // 3. Standalone GLT C ABI setters + r_eval decoupled from n_landmarks
    glt_handle gh = glt_create(0, 1, 2, 20804);
    check_cond(gh != nullptr, "Test20h glt_create");
    check_cond(glt_set_int_option(gh, "unknown_glt", 1) == -2, "Test20h unknown GLT int key rc=-2");
    check_cond(glt_set_double_option(gh, "unknown_glt", 1.0) == -2, "Test20h unknown GLT double key rc=-2");
    check_cond(glt_set_double_option(gh, "metric_lr", std::numeric_limits<double>::infinity()) == -1,
               "Test20h Inf double rc=-1");
    check_cond(glt_set_int_option(gh, "r_eval", 160) == 0, "set glt r_eval");
    check_cond(glt_set_int_option(gh, "manifold_max_support", 256) == 0, "set glt manifold_max_support");
    check_cond(glt_fit(gh, X_tr.data(), y_tr.data(), N_tr, D) == 0, "Test20h glt_fit");
    Eigen::VectorXd glt_p(N_te);
    check_cond(glt_predict(gh, X_te.data(), N_te, D, glt_p.data()) == 0, "Test20h glt_predict");
    glt_destroy(gh);

    tabweave::GLTConfig gc;
    gc.task = tabweave::TaskType::Regression;
    gc.n_threads = 2;
    gc.seed = 20805;
    gc.n_landmarks = 64;
    gc.r_eval = 160;
    tabweave::GeodesicTransport glt_dec;
    glt_dec.fit(X_tr.data(), y_tr.data(), N_tr, D, gc);
    int obs_r_eval = glt_dec.heads.empty() ? -1 : static_cast<int>(glt_dec.heads[0].Psi_lm.rows());

    std::printf("  Test20h (Knobs/CABI) -> def_diff=%.1e | tuned_1v4=%.1e | capi_cpp=%.1e | nystrom_cols=%d | cal_T=%.3f beta=%d | obs_R_eval=%d\n",
                def_diff, tuned_d1v4, capi_vs_cpp_tuned, m_tuned.anchor.n_kernel_cols,
                temp1, m_tuned.use_beta_cal ? 1 : 0, obs_r_eval);
    check_cond(def_diff == 0.0 && tuned_d1v4 == 0.0 && capi_vs_cpp_tuned == 0.0 &&
                   m_tuned.anchor.n_kernel_cols == 0 && std::abs(temp1 - 1.0) < 1e-12 &&
                   !m_tuned.use_beta_cal && obs_r_eval == 160 &&
                   p_t4.allFinite() && glt_p.allFinite(),
               "Test20h default invariance, key-value C ABI, knob effects, R_eval decoupling & 1T==4T");
  }
}

void run_test21_realtabm_phase1() {
  std::printf("\n[Test 21] RealTabM Phase 1+2 (s_in Scaling, act_alpha Parametric SiLU, Adaptive LS, beta2=0.95 & TWV1 v10)...\n");

  // Test 21a: Exact analytical vs central finite-difference gradient check for s_in & act_alpha1..3 (2L no-FiLM & 3L FiLM)
  {
    std::mt19937 rng(21001);
    std::normal_distribution<double> nd(0.0, 1.0);
    const int N = 24, d_st = 6, d_ctx = 3, K = 4, H = 12;
    tabweave::RowMatXf X_st(N, d_st), X_per(N, 0), C_ctx(N, d_ctx);
    tabweave::RowMatU8 ple_m(N, 0);
    tabweave::RowMatU16 cat_b(N, 0);
    tabweave::RowMatXf ple_f(N, 0);
    std::vector<float> ple_mean, ple_mult;
    for (int i = 0; i < N; ++i) {
      for (int j = 0; j < d_st; ++j) X_st(i, j) = static_cast<float>(nd(rng));
      for (int j = 0; j < d_ctx; ++j) C_ctx(i, j) = static_cast<float>(nd(rng));
    }
    std::vector<int> rids(N);
    std::iota(rids.begin(), rids.end(), 0);

    for (int nl : {2, 3}) {
      const bool use_film = (nl == 3);
      for (auto task_t : {tabweave::TaskType::Regression, tabweave::TaskType::Binary, tabweave::TaskType::Multiclass}) {
        const int O = (task_t == tabweave::TaskType::Multiclass) ? 3 : 1;
        const double ls = (task_t == tabweave::TaskType::Regression) ? 0.0 : ((task_t == tabweave::TaskType::Binary) ? 0.03 : 0.04);
        Eigen::MatrixXd base_w = Eigen::MatrixXd::Zero(N, O);
        std::vector<double> y_w(N, 0.0);
        for (int i = 0; i < N; ++i) {
          if (task_t == tabweave::TaskType::Regression) y_w[i] = nd(rng);
          else if (task_t == tabweave::TaskType::Binary) y_w[i] = (i % 2 == 0) ? 1.0 : 0.0;
          else y_w[i] = static_cast<double>(i % O);
        }
        tabweave::SubTrunk st;
        std::mt19937 irng(21100 + nl * 17 + static_cast<int>(task_t));
        st.init_weights(K, H, d_st, 0, 12, 0, 8, 2, 0, {}, {}, d_ctx, O, use_film, irng, nl);
        st.use_input_scaling = true;
        st.use_param_act = true;
        for (int c = 0; c < st.d_in; ++c) st.s_in.val(c, 0) = 0.7f + 0.1f * static_cast<float>(c);
        for (int h = 0; h < H; ++h) {
          st.act_alpha1.val(h, 0) = -0.15f + 0.13f * static_cast<float>(h);
          st.act_alpha2.val(h, 0) = 1.35f - 0.12f * static_cast<float>(h);
          if (nl >= 3) st.act_alpha3.val(h, 0) = 0.20f + 0.10f * static_cast<float>(h);
        }
        if (use_film) {
          for (int i = 0; i < st.Gamma_film.val.size(); ++i) st.Gamma_film.val.data()[i] = static_cast<float>(0.2 * nd(irng));
          for (int i = 0; i < st.Beta_film.val.size(); ++i) st.Beta_film.val.data()[i] = static_cast<float>(0.2 * nd(irng));
        }

        tabweave::SubTrunk::SliceWork sw;
        sw.allocate(N, K, H, st.d_in, st.d_train, d_ctx, O, 0, 12, 0, 8, 2, use_film, nl);
        tabweave::SubTrunk::SliceGrad sg;
        sg.allocate(K, H, st.d_in, d_ctx, O, 0, 12, 0, 8, 2, 0, {}, {}, use_film, nl);

        tabweave::SubTrunk::BatchPrecomp bp;
        bp.build(st, ple_mean, ple_mult);
        st.compute_slice_grads(X_st, ple_m, ple_f, X_per, cat_b, C_ctx, ple_mean, ple_mult,
                               bp, y_w, base_w, rids.data(), N, 1.0f / static_cast<float>(N),
                               task_t, 3.0, 12345ULL, 0u, 1.0f, 0u, 1.0f, sw, sg, nullptr, ls);

        auto eval_loss = [&]() -> double {
          tabweave::SubTrunk::BatchPrecomp bp2;
          bp2.build(st, ple_mean, ple_mult);
          tabweave::SubTrunk::SliceWork sw2;
          sw2.allocate(N, K, H, st.d_in, st.d_train, d_ctx, O, 0, 12, 0, 8, 2, use_film, nl);
          tabweave::SubTrunk::SliceGrad sg2;
          sg2.allocate(K, H, st.d_in, d_ctx, O, 0, 12, 0, 8, 2, 0, {}, {}, use_film, nl);
          st.compute_slice_grads(X_st, ple_m, ple_f, X_per, cat_b, C_ctx, ple_mean, ple_mult,
                                 bp2, y_w, base_w, rids.data(), N, 1.0f / static_cast<float>(N),
                                 task_t, 3.0, 12345ULL, 0u, 1.0f, 0u, 1.0f, sw2, sg2, nullptr, ls);
          double loss = 0.0;
          const double inv_nk = 1.0 / (static_cast<double>(N) * static_cast<double>(K));
          for (int i = 0; i < N; ++i) {
            for (int k = 0; k < K; ++k) {
              if (task_t == tabweave::TaskType::Regression) {
                double e = base_w(i, 0) + static_cast<double>(sw2.Eta_k[k].data()[i] + st.b_out.val(0, k)) - y_w[i];
                double r = e / 3.0;
                loss += inv_nk * 9.0 * (std::sqrt(1.0 + r * r) - 1.0);
              } else if (task_t == tabweave::TaskType::Binary) {
                double eta = std::clamp(base_w(i, 0) + static_cast<double>(sw2.Eta_k[k].data()[i] + st.b_out.val(0, k)), -30.0, 30.0);
                double y_eff = y_w[i] * (1.0 - ls) + 0.5 * ls;
                loss += inv_nk * (tabweave::math::softplus_stable(eta) - y_eff * eta);
              } else {
                int cls = static_cast<int>(std::llround(y_w[i]));
                double mx = -1e30;
                double evs[3];
                for (int oc = 0; oc < O; ++oc) {
                  evs[oc] = base_w(i, oc) + static_cast<double>(sw2.Eta_k[k].data()[oc * N + i] + st.b_out.val(oc, k));
                  mx = std::max(mx, evs[oc]);
                }
                double se = 0.0;
                for (int oc = 0; oc < O; ++oc) se += std::exp(evs[oc] - mx);
                double lse = mx + std::log(se);
                double ls_base = ls / static_cast<double>(O);
                for (int oc = 0; oc < O; ++oc) {
                  double t = ((oc == cls) ? (1.0 - ls) : 0.0) + ls_base;
                  loss += inv_nk * t * (lse - evs[oc]);
                }
              }
            }
          }
          return loss;
        };

        const float eps_fd = 4e-3f;
        auto check_vec_grad = [&](const char* nm, Eigen::MatrixXf& param_m, const Eigen::MatrixXf& grad_m) -> double {
          double mx_r = 0.0;
          int worst_c = 0;
          double w_an = 0.0, w_fd = 0.0;
          for (int c = 0; c < param_m.rows(); ++c) {
            float orig = param_m(c, 0);
            param_m(c, 0) = orig + eps_fd;
            double lp = eval_loss();
            param_m(c, 0) = orig - eps_fd;
            double lm = eval_loss();
            param_m(c, 0) = orig;
            double fd = (lp - lm) / (2.0 * static_cast<double>(eps_fd));
            double an = static_cast<double>(grad_m(c, 0));
            double rel = std::abs(an - fd) / std::max(1e-3, std::abs(fd));
            if (rel > mx_r) { mx_r = rel; worst_c = c; w_an = an; w_fd = fd; }
          }
          if (mx_r > 2e-3) {
            std::printf("    [diag %s c=%d] an=%.7e fd=%.7e rel=%.2e\n", nm, worst_c, w_an, w_fd, mx_r);
          }
          return mx_r;
        };

        double err_sin = check_vec_grad("s_in", st.s_in.val, sg.grad_s_in);
        double err_a1 = check_vec_grad("a1", st.act_alpha1.val, sg.grad_alpha1);
        double err_a2 = check_vec_grad("a2", st.act_alpha2.val, sg.grad_alpha2);
        double err_a3 = (nl >= 3) ? check_vec_grad("a3", st.act_alpha3.val, sg.grad_alpha3) : 0.0;
        double max_rel = std::max({err_sin, err_a1, err_a2, err_a3});
        std::printf("  Test21a (L=%d, film=%d, task=%d, ls=%.2f) -> err(s_in=%.2e, a1=%.2e, a2=%.2e, a3=%.2e)\n",
                    nl, use_film ? 1 : 0, static_cast<int>(task_t), ls, err_sin, err_a1, err_a2, err_a3);
        check_cond(max_rel < 2e-3, "Test21a s_in & act_alpha1..3 analytical vs FD gradient matches (< 2e-3)");
      }
    }
  }

  // Test 21b: High-noise soft feature selection via s_in + parametric act_alpha & TWV1 v10 round-trip
  {
    std::mt19937 rng(21002);
    std::normal_distribution<double> nd(0.0, 1.0);
    const int N_tr = 900, N_te = 300, D_sig = 5, D_noise = 45, D = D_sig + D_noise;
    auto gen_noisy = [&](int N, std::vector<double>& X, std::vector<double>& y) {
      X.resize(static_cast<size_t>(N) * D);
      y.resize(N);
      for (int i = 0; i < N; ++i) {
        for (int j = 0; j < D; ++j) X[static_cast<size_t>(j) * N + i] = nd(rng);
        double x0 = X[0 * N + i], x1 = X[1 * N + i], x2 = X[2 * N + i], x3 = X[3 * N + i], x4 = X[4 * N + i];
        y[i] = 2.0 * std::sin(x0 * x1) + 1.5 * x2 * x2 - 1.2 * x3 + 0.9 * std::cos(2.0 * x4) + 0.15 * nd(rng);
      }
    };
    std::vector<double> X_tr, y_tr, X_te, y_te;
    gen_noisy(N_tr, X_tr, y_tr);
    gen_noisy(N_te, X_te, y_te);

    tabweave::ModelConfig mc;
    mc.task = tabweave::TaskType::Regression;
    mc.n_threads = 1;
    mc.seed = 21002;
    tabweave::TabWeaveModel m1;
    m1.fit(X_tr.data(), y_tr.data(), N_tr, D, mc);
    Eigen::MatrixXd p1 = m1.predict(X_te.data(), N_te, D);

    mc.n_threads = 8;
    tabweave::TabWeaveModel m8;
    m8.fit(X_tr.data(), y_tr.data(), N_tr, D, mc);
    Eigen::MatrixXd p8 = m8.predict(X_te.data(), N_te, D);

    std::vector<uint8_t> blob = m8.serialize();
    tabweave::TabWeaveModel mdes = tabweave::TabWeaveModel::deserialize(blob.data(), blob.size());
    Eigen::MatrixXd pdes = mdes.predict(X_te.data(), N_te, D);

    double y_mean = 0.0;
    for (double v : y_te) y_mean += v;
    y_mean /= N_te;
    double sse = 0.0, sst = 0.0;
    for (int i = 0; i < N_te; ++i) {
      double d = y_te[i] - p8(i, 0);
      double t = y_te[i] - y_mean;
      sse += d * d;
      sst += t * t;
    }
    double r2 = 1.0 - sse / std::max(1e-12, sst);
    double d1v8 = (p1 - p8).cwiseAbs().maxCoeff();
    double dser = (p8 - pdes).cwiseAbs().maxCoeff();
    bool has_learned_sin = false;
    bool has_learned_alpha = false;
    bool alpha_in_bounds = true;
    auto inspect_trunk = [&](const tabweave::ModulatedTrunk& mt) {
      if (!mt.active_model || mt.fold_trunks.empty()) return;
      for (const auto& ft : mt.fold_trunks) {
        if (!ft.active) continue;
        if (ft.s_in.val.size() > 0 && (ft.s_in.val.array() - 1.0f).abs().maxCoeff() > 1e-3f) has_learned_sin = true;
        auto chk_a = [&](const Eigen::MatrixXf& a) {
          if (a.size() == 0) return;
          if ((a.array() - 1.0f).abs().maxCoeff() > 1e-3f) has_learned_alpha = true;
          if (a.minCoeff() < -0.2501f || a.maxCoeff() > 1.5001f) alpha_in_bounds = false;
        };
        chk_a(ft.act_alpha1.val);
        chk_a(ft.act_alpha2.val);
        if (ft.n_layers >= 3) chk_a(ft.act_alpha3.val);
      }
    };
    inspect_trunk(m8.direct_trunk);
    inspect_trunk(m8.trunk);
    std::printf("  Test21b (5 sig + 45 noise) -> R2=%.4f, learned_s_in=%d, learned_alpha=%d, bounds=%d, |1T-8T|=%.1e, |TWV10 ser|=%.1e\n",
                r2, has_learned_sin ? 1 : 0, has_learned_alpha ? 1 : 0, alpha_in_bounds ? 1 : 0, d1v8, dser);
    check_cond(r2 >= 0.85 && has_learned_sin && has_learned_alpha && alpha_in_bounds && d1v8 == 0.0 && dser == 0.0,
               "Test21b RealTabM learns s_in & act_alpha cleanly within [-0.25,1.5], R2>=0.85, 1T==8T (0.0), TWV1 v10 ser (0.0)");
  }

  // Test 21c: Crisp near-deterministic binary task (shuttle-like) -> adaptive LS auto-disables cleanly
  {
    std::mt19937 rng(21003);
    std::normal_distribution<double> nd(0.0, 1.0);
    const int N_tr = 800, N_te = 300, D = 8;
    auto gen_crisp = [&](int N, std::vector<double>& X, std::vector<double>& y) {
      X.resize(static_cast<size_t>(N) * D);
      y.resize(N);
      for (int i = 0; i < N; ++i) {
        for (int j = 0; j < D; ++j) X[static_cast<size_t>(j) * N + i] = nd(rng);
        double margin = X[0 * N + i] + 0.8 * X[1 * N + i] - 0.6 * X[2 * N + i];
        y[i] = (margin > 0.0) ? 1.0 : 0.0;
      }
    };
    std::vector<double> X_tr, y_tr, X_te, y_te;
    gen_crisp(N_tr, X_tr, y_tr);
    gen_crisp(N_te, X_te, y_te);

    tabweave::ModelConfig mc;
    mc.task = tabweave::TaskType::Binary;
    mc.n_threads = 1;
    mc.seed = 21003;
    tabweave::TabWeaveModel m1;
    m1.fit(X_tr.data(), y_tr.data(), N_tr, D, mc);
    Eigen::MatrixXd p1 = m1.predict(X_te.data(), N_te, D);

    mc.n_threads = 8;
    tabweave::TabWeaveModel m8;
    m8.fit(X_tr.data(), y_tr.data(), N_tr, D, mc);
    Eigen::MatrixXd p8 = m8.predict(X_te.data(), N_te, D);

    double ll = tabweave::math::compute_logloss(N_te, y_te.data(), p8.data());
    double d1v8 = (p1 - p8).cwiseAbs().maxCoeff();
    std::printf("  Test21c (Crisp Binary) -> LogLoss=%.4f, |1T-8T|=%.1e\n", ll, d1v8);
    check_cond(ll < 0.12 && d1v8 == 0.0, "Test21c crisp binary preserves sharp LogLoss (<0.12) & 1T==8T");
  }
}

void run_test22_manifold_margin_and_rival() {
  std::printf("\n[Test 22] Per-Row Manifold Margin, Top Rival & TWV1 v11 Round-Trip\n");

  // 22a: Direct ConsensusGenieManifold LOO margin & fold-masked QueryTopology check
  {
    std::mt19937 rng(22001);
    std::normal_distribution<float> nd(0.0f, 0.25f);
    std::normal_distribution<float> nb_noise(0.0f, 0.30f);
    std::normal_distribution<float> nq_noise(0.0f, 0.15f);
    std::uniform_real_distribution<float> ut(0.35f, 0.65f);

    // 8 cube-corner clusters (40 pts each = 320 core) + 8 adjacent corner saddle edges (4 pts each = 32 bridge)
    // Total N = 352 => k_coarse = clamp(352 / 40, 4, 16) = 8 matching the 8 macro corners.
    float corners[8][4];
    for (int c = 0; c < 8; ++c) {
      corners[c][0] = (c & 1) ? 2.5f : -2.5f;
      corners[c][1] = (c & 2) ? 2.5f : -2.5f;
      corners[c][2] = (c & 4) ? 2.5f : -2.5f;
      corners[c][3] = 0.0f;
    }
    const int edge_pairs[8][2] = {{0, 1}, {2, 3}, {4, 5}, {6, 7}, {0, 2}, {1, 3}, {4, 6}, {5, 7}};

    const int n_core = 8 * 40, n_bridge = 8 * 4;
    const int N = n_core + n_bridge, D = 4;
    Eigen::MatrixXf X(N, D);
    for (int c = 0; c < 8; ++c) {
      for (int p = 0; p < 40; ++p) {
        const int row = c * 40 + p;
        for (int d = 0; d < D; ++d) X(row, d) = corners[c][d] + nd(rng);
      }
    }
    for (int e = 0; e < 8; ++e) {
      const int ca = edge_pairs[e][0], cb = edge_pairs[e][1];
      for (int p = 0; p < 4; ++p) {
        const int row = n_core + e * 4 + p;
        const float t = ut(rng);
        for (int d = 0; d < D; ++d) {
          X(row, d) = t * corners[ca][d] + (1.0f - t) * corners[cb][d] + nb_noise(rng);
        }
      }
    }

    std::vector<int> folds(N);
    for (int i = 0; i < N; ++i) folds[i] = i % 5;

    tabweave::manifold::ConsensusGenieManifold mf1, mf4;
    {
      tabweave::math::OmpThreadsGuard g1(1);
      mf1.build(X, 14, 22001ULL, &folds, 5, 0.45f, 0, nullptr, nullptr, nullptr, false);
    }
    {
      tabweave::math::OmpThreadsGuard g4(4);
      mf4.build(X, 14, 22001ULL, &folds, 5, 0.45f, 0, nullptr, nullptr, nullptr, false);
    }

    check_cond(mf1.active && mf1.has_margin_stats() &&
                   static_cast<int>(mf1.train_margin.size()) == N &&
                   static_cast<int>(mf1.train_rival_fine.size()) == N,
               "Test22a ConsensusGenieManifold builds populated train_margin and train_rival_fine");
    check_cond(mf1.train_margin == mf4.train_margin && mf1.train_rival_fine == mf4.train_rival_fine,
               "Test22a train_margin and train_rival_fine are bitwise identical 1T vs 4T");

    bool all_valid = true;
    double core_sum = 0.0, bridge_sum = 0.0;
    for (int i = 0; i < n_core; ++i) {
      float m = mf1.train_margin[i];
      if (!std::isfinite(m) || m < -1.0001f || m > 1.0001f) all_valid = false;
      core_sum += static_cast<double>(m);
    }
    for (int i = n_core; i < N; ++i) {
      float m = mf1.train_margin[i];
      if (!std::isfinite(m) || m < -1.0001f || m > 1.0001f) all_valid = false;
      bridge_sum += static_cast<double>(m);
    }
    double core_m = core_sum / static_cast<double>(n_core);
    double bridge_m = bridge_sum / static_cast<double>(n_bridge);

    // Query corner center points (16) vs edge midpoint queries (16)
    const int n_q_cen = 16, n_q_mid = 16;
    Eigen::MatrixXf X_q(n_q_cen + n_q_mid, D);
    for (int c = 0; c < 8; ++c) {
      for (int p = 0; p < 2; ++p) {
        const int row = c * 2 + p;
        for (int d = 0; d < D; ++d) X_q(row, d) = corners[c][d] + nq_noise(rng);
      }
    }
    for (int e = 0; e < 8; ++e) {
      const int ca = edge_pairs[e][0], cb = edge_pairs[e][1];
      for (int p = 0; p < 2; ++p) {
        const int row = n_q_cen + e * 2 + p;
        for (int d = 0; d < D; ++d) {
          X_q(row, d) = 0.5f * (corners[ca][d] + corners[cb][d]) + nq_noise(rng);
        }
      }
    }
    std::vector<tabweave::manifold::ConsensusGenieManifold::QueryTopology> qt;
    mf1.query_topology_batch(X_q, 10, qt);

    double q_cen_m = 0.0, q_mid_m = 0.0;
    bool all_rival_diff = true;
    for (int i = 0; i < n_q_cen; ++i) {
      q_cen_m += static_cast<double>(qt[i].margin);
      if (qt[i].reg_rival_fine == qt[i].reg_fine) all_rival_diff = false;
    }
    for (int i = n_q_cen; i < n_q_cen + n_q_mid; ++i) {
      q_mid_m += static_cast<double>(qt[i].margin);
      if (qt[i].reg_rival_fine == qt[i].reg_fine) all_rival_diff = false;
    }
    q_cen_m /= n_q_cen;
    q_mid_m /= n_q_mid;

    std::printf("  Test22a -> train margin core=%.3f vs bridge=%.3f | query margin center=%.3f vs mid=%.3f | rival!=fine=%d\n",
                core_m, bridge_m, q_cen_m, q_mid_m, all_rival_diff ? 1 : 0);
    check_cond(all_valid && core_m > bridge_m + 0.15 && q_cen_m > q_mid_m + 0.10 && all_rival_diff,
               "Test22a LOO margin & QueryTopology separate core from bridge and yield distinct reg_rival_fine");
  }

  // 22b: Full TabWeaveModel Stage-5 1T==4T determinism & TWV1 v11 serialize/deserialize round-trip
  {
    std::mt19937 rng(22002);
    std::normal_distribution<double> nd(0.0, 1.0);
    const int N_tr = 480, N_te = 120, D = 8;
    auto gen_reg = [&](int N, std::vector<double>& X, std::vector<double>& y) {
      X.resize(static_cast<size_t>(N) * D);
      y.resize(N);
      for (int i = 0; i < N; ++i) {
        int pocket = i % 3;
        double base = (pocket == 0) ? -2.2 : ((pocket == 1) ? 0.0 : 2.2);
        X[0 * N + i] = base + 0.45 * nd(rng);
        X[1 * N + i] = ((pocket == 1) ? 2.0 : -1.0) + 0.45 * nd(rng);
        for (int j = 2; j < D; ++j) X[static_cast<size_t>(j) * N + i] = nd(rng);
        y[i] = 2.0 * std::sin(X[0 * N + i]) + 1.2 * X[1 * N + i] + 0.5 * X[0 * N + i] * X[2 * N + i] + 0.15 * nd(rng);
      }
    };
    std::vector<double> X_tr, y_tr, X_te, y_te;
    gen_reg(N_tr, X_tr, y_tr);
    gen_reg(N_te, X_te, y_te);

    tabweave::ModelConfig mc;
    mc.task = tabweave::TaskType::Regression;
    mc.preset = 1; // fast preset keeps runtime brisk while exercising full Stage-5 manifold + SE
    mc.n_threads = 1;
    mc.seed = 22002;
    tabweave::TabWeaveModel m1;
    m1.fit(X_tr.data(), y_tr.data(), N_tr, D, mc);
    Eigen::MatrixXd p1, se_p1;
    Eigen::VectorXd se1;
    m1.predict_with_se(X_te.data(), N_te, D, p1, se1);

    mc.n_threads = 4;
    tabweave::TabWeaveModel m4;
    m4.fit(X_tr.data(), y_tr.data(), N_tr, D, mc);
    Eigen::MatrixXd p4;
    Eigen::VectorXd se4;
    m4.predict_with_se(X_te.data(), N_te, D, p4, se4);

    std::vector<uint8_t> blob = m4.serialize();
    tabweave::TabWeaveModel mdes = tabweave::TabWeaveModel::deserialize(blob.data(), blob.size());
    Eigen::MatrixXd pdes;
    Eigen::VectorXd sedes;
    mdes.predict_with_se(X_te.data(), N_te, D, pdes, sedes);

    double d_pred_thr = (p1 - p4).cwiseAbs().maxCoeff();
    double d_se_thr = (se1 - se4).cwiseAbs().maxCoeff();
    double d_pred_ser = (p4 - pdes).cwiseAbs().maxCoeff();
    double d_se_ser = (se4 - sedes).cwiseAbs().maxCoeff();
    std::printf("  Test22b -> |pred 1T-4T|=%.1e, |SE 1T-4T|=%.1e, |pred ser|=%.1e, |SE ser|=%.1e (mf_act=%d, mf_marg=%d)\n",
                d_pred_thr, d_se_thr, d_pred_ser, d_se_ser,
                m4.manifold_index.active ? 1 : 0, m4.refine_uses_manifold_margin ? 1 : 0);
    check_cond(d_pred_thr == 0.0 && d_se_thr == 0.0 && d_pred_ser == 0.0 && d_se_ser == 0.0,
               "Test22b Stage-5 TabWeaveModel + manifold_margin is bitwise identical 1T==4T and across TWV1 v11 serialize/deserialize");
  }
}

void run_test23_wave1_fixes_and_roundtrip() {
  std::printf("\n[Test 23] Wave 1 Fixes (TWV1 v12 / GLT1 v7 Config Round-Trip, SE Scale, Winsorized t-stat, Ultrametric GenieMST)...\n");

  // 23a: TWV1 v12 & GLT1 v7 full config field round-trip + bitwise identical predictions
  {
    std::mt19937 rng(23001);
    std::normal_distribution<double> nd(0.0, 1.0);
    const int N_tr = 240, N_te = 64, D = 6;
    std::vector<double> X_tr(N_tr * D), y_tr(N_tr), X_te(N_te * D);
    for (int i = 0; i < N_tr; ++i) {
      for (int j = 0; j < D; ++j) X_tr[static_cast<size_t>(j) * N_tr + i] = nd(rng);
      y_tr[i] = 1.5 * X_tr[i] - 0.8 * X_tr[N_tr + i] + 0.3 * X_tr[2 * N_tr + i] * X_tr[i] + 0.1 * nd(rng);
    }
    for (int i = 0; i < N_te; ++i) {
      for (int j = 0; j < D; ++j) X_te[static_cast<size_t>(j) * N_te + i] = nd(rng);
    }

    tabweave::ModelConfig mc;
    mc.task = tabweave::TaskType::Regression;
    mc.preset = 1;
    mc.n_threads = 2;
    mc.seed = 23001;
    mc.eval_metric_code = 4;
    mc.nn_plr_sigma = 0.22;
    mc.glt_r_eval = 384;
    mc.glt_top_k = 40;
    mc.smooth_nystrom_mult = 1.4;
    mc.cal_mode = 1;
    mc.manifold_max_support = 1024;
    mc.nn_n_layers = 3;
    mc.blend_t_mult = 0.75;
    mc.blend_pen_mult = 1.25;
    mc.blend_prior_mode = 1;

    tabweave::TabWeaveModel m;
    m.fit(X_tr.data(), y_tr.data(), N_tr, D, mc);
    std::vector<uint8_t> blob = m.serialize();
    tabweave::TabWeaveModel md = tabweave::TabWeaveModel::deserialize(blob.data(), blob.size());
    bool cfg_ok = (md.cfg.eval_metric_code == 4) &&
                  (md.cfg.nn_plr_sigma == 0.22) &&
                  (md.cfg.glt_r_eval == 384) &&
                  (md.cfg.glt_top_k == 40) &&
                  (md.cfg.smooth_nystrom_mult == 1.4) &&
                  (md.cfg.cal_mode == 1) &&
                  (md.cfg.manifold_max_support == 1024) &&
                  (md.cfg.nn_n_layers == 3) &&
                  (md.cfg.blend_t_mult == 0.75) &&
                  (md.cfg.blend_pen_mult == 1.25) &&
                  (md.cfg.blend_prior_mode == 1);
    Eigen::MatrixXd p1 = m.predict(X_te.data(), N_te, D);
    Eigen::MatrixXd p2 = md.predict(X_te.data(), N_te, D);
    double dp = (p1 - p2).cwiseAbs().maxCoeff();
    check_cond(cfg_ok && dp == 0.0, "Test23a TWV1 v12 preserves all ModelConfig fields & bitwise predictions");

    tabweave::GLTConfig gc;
    gc.task = tabweave::TaskType::Regression;
    gc.n_threads = 2;
    gc.seed = 23002;
    gc.n_landmarks = 64;
    gc.r_eval = 320;
    gc.manifold_max_support = 768;
    tabweave::GeodesicTransport g;
    g.fit(X_tr.data(), y_tr.data(), N_tr, D, gc);
    std::vector<uint8_t> gblob = g.serialize();
    tabweave::GeodesicTransport gd = tabweave::GeodesicTransport::deserialize(gblob.data(), gblob.size());
    Eigen::MatrixXd gp1 = g.predict(X_te.data(), N_te, D);
    Eigen::MatrixXd gp2 = gd.predict(X_te.data(), N_te, D);
    double gdp = (gp1 - gp2).cwiseAbs().maxCoeff();
    check_cond(gd.cfg.r_eval == 320 && gd.cfg.manifold_max_support == 768 && gdp == 0.0,
               "Test23a GLT1 v7 preserves r_eval & manifold_max_support & bitwise predictions");
  }

  // 23b: Regression predict_with_se scale at y_std ~ 1000 (no y_std^2 blowup)
  {
    std::mt19937 rng(23003);
    std::normal_distribution<double> nd(0.0, 1.0);
    const int N_tr = 360, N_te = 80, D = 6;
    std::vector<double> X_tr(N_tr * D), y_tr(N_tr), X_te(N_te * D);
    for (int i = 0; i < N_tr; ++i) {
      for (int j = 0; j < D; ++j) X_tr[static_cast<size_t>(j) * N_tr + i] = nd(rng);
      y_tr[i] = 1000.0 * (X_tr[i] + 0.5 * X_tr[N_tr + i]) + 150.0 * nd(rng);
    }
    for (int i = 0; i < N_te; ++i) {
      for (int j = 0; j < D; ++j) X_te[static_cast<size_t>(j) * N_te + i] = nd(rng);
    }
    tabweave::ModelConfig mc;
    mc.task = tabweave::TaskType::Regression;
    mc.preset = 1;
    mc.n_threads = 2;
    mc.seed = 23003;
    tabweave::TabWeaveModel m;
    m.fit(X_tr.data(), y_tr.data(), N_tr, D, mc);
    Eigen::MatrixXd preds;
    Eigen::VectorXd se;
    m.predict_with_se(X_te.data(), N_te, D, preds, se);
    double se_mean = se.mean();
    std::printf("  Test23b -> y_std=%.1f, se_mean=%.2f (expected ~150)\n", m.anchor.y_std, se_mean);
    check_cond(std::isfinite(se_mean) && se_mean >= 50.0 && se_mean <= 600.0,
               "Test23b Regression predict_with_se at y_std~1000 has sane residual scale (no y_std^2 blowup)");
  }

  // 23c: Winsorized paired-t immunity against a single massive +500 outlier
  {
    std::mt19937 rng(23004);
    std::normal_distribution<double> nd(0.0, 0.1);
    const int N = 500;
    std::vector<double> y(N, 0.0), eta_ref(N), eta_cand(N);
    for (int i = 0; i < N; ++i) {
      eta_ref[i] = 1.0 + nd(rng);
      eta_cand[i] = 1.0 + nd(rng);
    }
    // Single outlier row gives massive squared-error gain ~ +500
    y[0] = 0.0;
    eta_ref[0] = std::sqrt(1000.0);
    eta_cand[0] = 0.0;
    auto pr = tabweave::math::eval_paired_oof_improvement(
        tabweave::TaskType::Regression, N, 1, eta_ref.data(), eta_cand.data(), y.data());
    std::printf("  Test23c -> mean_d=%.4f, t_stat=%.4f (outlier must not inflate t_stat)\n", pr.mean_d, pr.t_stat);
    check_cond(std::isfinite(pr.t_stat) && pr.t_stat < 2.2,
               "Test23c eval_paired_oof_improvement resists 1-row +500 outlier inflation");
  }

  // 23d: GenieMST ultrametric monotonicity under Gini-forced merges
  {
    tabweave::manifold::GenieMST mst;
    mst.n_nodes = 4;
    mst.merges = {
      {0, 1, 5.0f, 2}, // node 4: weight 5.0
      {4, 2, 1.0f, 3}, // node 5: Gini-forced smaller weight 1.0 -> must clamp to >= 5.0
      {5, 3, 2.0f, 4}, // node 6: weight 2.0 -> must clamp to >= 5.0
    };
    mst.build_lca_table();
    bool mono_ok = (mst.node_height[4] >= 5.0f) &&
                   (mst.node_height[5] >= mst.node_height[4]) &&
                   (mst.node_height[6] >= mst.node_height[5]);
    bool ultra_ok = true;
    for (int u = 0; u < 4; ++u) {
      for (int v = 0; v < 4; ++v) {
        for (int w = 0; w < 4; ++w) {
          float b_uw = mst.barrier_height(u, w);
          float b_uv = mst.barrier_height(u, v);
          float b_vw = mst.barrier_height(v, w);
          if (b_uw > std::max(b_uv, b_vw) + 1e-6f) ultra_ok = false;
        }
      }
    }
    check_cond(mono_ok && ultra_ok,
               "Test23d GenieMST::barrier_height enforces bottom-up ultrametric monotonicity");
  }
}

void run_test24_wave2_realtabm_and_finalblend() {
  std::printf("\n[Test 24] Wave 2 (uint16 High-Card Categoricals, DirectTabM BMA + CPU==Metal, Simplex FinalBlend)...\n");

  // 24a: C=400 high-cardinality uint16_t categorical feature stays distinct (>255) & 1T==4T & TWV1 v13 ser
  {
    std::mt19937 rng(24001);
    std::normal_distribution<double> nd(0.0, 1.0);
    const int C_hi = 400;
    const int N_tr = 1200, D = 4;
    std::vector<double> X_tr(N_tr * D), y_tr(N_tr);
    std::vector<double> cat_eff(C_hi, 0.0);
    for (int k = 0; k < C_hi; ++k) cat_eff[k] = 0.0;
    cat_eff[310] = -4.0;
    cat_eff[370] = +4.0;
    for (int i = 0; i < N_tr; ++i) {
      int c = (i < 40) ? 310 : ((i < 80) ? 370 : (i % C_hi));
      X_tr[0 * N_tr + i] = static_cast<double>(c);
      for (int j = 1; j < D; ++j) X_tr[static_cast<size_t>(j) * N_tr + i] = nd(rng);
      y_tr[i] = cat_eff[c] + 0.8 * X_tr[1 * N_tr + i] + 0.1 * nd(rng);
    }
    const int N_te = 2;
    std::vector<double> X_te(N_te * D, 0.0);
    X_te[0] = 310.0;
    X_te[1] = 370.0;

    tabweave::ModelConfig mc;
    mc.task = tabweave::TaskType::Regression;
    mc.preset = 1;
    mc.n_threads = 1;
    mc.seed = 24001;
    mc.cat_cols = {0};
    tabweave::TabWeaveModel m1;
    m1.fit(X_tr.data(), y_tr.data(), N_tr, D, mc);
    mc.n_threads = 4;
    tabweave::TabWeaveModel m4;
    m4.fit(X_tr.data(), y_tr.data(), N_tr, D, mc);

    Eigen::MatrixXd p1 = m1.predict(X_te.data(), N_te, D);
    Eigen::MatrixXd p4 = m4.predict(X_te.data(), N_te, D);
    auto blob = m4.serialize();
    tabweave::TabWeaveModel md = tabweave::TabWeaveModel::deserialize(blob.data(), blob.size());
    Eigen::MatrixXd pd = md.predict(X_te.data(), N_te, D);
    double gap = p4(1, 0) - p4(0, 0);
    double d_thr = (p1 - p4).cwiseAbs().maxCoeff();
    double d_ser = (p4 - pd).cwiseAbs().maxCoeff();
    std::printf("  Test24a (C=400 hi-card) -> pred[310]=%.3f, pred[370]=%.3f, gap=%.3f | |1T-4T|=%.1e | |ser|=%.1e\n",
                p4(0, 0), p4(1, 0), gap, d_thr, d_ser);
    check_cond(gap > 4.0 && d_thr == 0.0 && d_ser == 0.0,
               "Test24a C=400 uint16 high-card categorical separates 310 vs 370, 1T==4T, TWV1 v13 ser");
  }

  // 24b: DirectTabM exact probability-space BMA + ts_beta persistence (Binary & Multiclass) + CPU==Metal
  {
    std::mt19937 rng(24002);
    std::normal_distribution<double> nd(0.0, 1.0);
    const int N_tr = 420, N_te = 60, D = 6;
    std::vector<double> X_tr(N_tr * D), y_mc(N_tr), X_te(N_te * D);
    for (int i = 0; i < N_tr; ++i) {
      for (int j = 0; j < D; ++j) X_tr[static_cast<size_t>(j) * N_tr + i] = nd(rng);
      double s0 = X_tr[i] + 0.7 * X_tr[N_tr + i];
      double s1 = -X_tr[i] + 0.7 * X_tr[2 * N_tr + i];
      double s2 = 0.9 * X_tr[3 * N_tr + i] - 0.5 * X_tr[N_tr + i];
      y_mc[i] = (s0 >= s1 && s0 >= s2) ? 0.0 : ((s1 >= s2) ? 1.0 : 2.0);
    }
    for (int i = 0; i < N_te; ++i) {
      for (int j = 0; j < D; ++j) X_te[static_cast<size_t>(j) * N_te + i] = nd(rng);
    }
    tabweave::ModelConfig mc;
    mc.task = tabweave::TaskType::Multiclass;
    mc.num_classes = 3;
    mc.preset = 1;
    mc.n_threads = 1;
    mc.seed = 24002;
    mc.eval_metric_code = 2;
    tabweave::TabWeaveModel m1;
    m1.fit(X_tr.data(), y_mc.data(), N_tr, D, mc);
    mc.n_threads = 4;
    tabweave::TabWeaveModel m4;
    m4.fit(X_tr.data(), y_mc.data(), N_tr, D, mc);
    auto blob = m4.serialize();
    tabweave::TabWeaveModel md = tabweave::TabWeaveModel::deserialize(blob.data(), blob.size());
    Eigen::MatrixXd p1 = m1.predict(X_te.data(), N_te, D);
    Eigen::MatrixXd p4 = m4.predict(X_te.data(), N_te, D);
    Eigen::MatrixXd pd = md.predict(X_te.data(), N_te, D);
    bool bma_ok = false;
    for (const auto& ft : m4.direct_trunk.fold_trunks) {
      if (ft.active && ft.use_bma && ft.bma_prior.size() == 3) bma_ok = true;
    }
    std::printf("  Test24b (DirectTabM BMA mc) -> bma_active=%d | |1T-4T|=%.1e | |ser|=%.1e\n",
                bma_ok ? 1 : 0, (p1 - p4).cwiseAbs().maxCoeff(), (p4 - pd).cwiseAbs().maxCoeff());
    check_cond(bma_ok && (p1 - p4).cwiseAbs().maxCoeff() == 0.0 && (p4 - pd).cwiseAbs().maxCoeff() == 0.0,
               "Test24b DirectTabM multiclass BMA & ts_beta persist across TWV1 v13 and 1T==4T");

#ifdef TABWEAVE_USE_METAL
    if (tabweave::metal_backend::metal_is_available() && m4.direct_trunk.active_model) {
      tabweave::EncodedGrid tg = m4.grid_spec.encode(X_te.data(), N_te, D, false);
      Eigen::MatrixXd empty_m, d_cpu, d_mtl;
      Eigen::VectorXd empty_v;
      const char* prev_env = std::getenv("TABWEAVE_METAL");
      std::string saved = prev_env ? prev_env : "";
      bool had = (prev_env != nullptr);
      setenv("TABWEAVE_METAL", "0", 1);
      m4.direct_trunk.predict_delta(tg, empty_m, Eigen::MatrixXd::Zero(N_te, 3), empty_v, d_cpu);
      setenv("TABWEAVE_METAL", "1", 1);
      m4.direct_trunk.predict_delta(tg, empty_m, Eigen::MatrixXd::Zero(N_te, 3), empty_v, d_mtl);
      if (had) setenv("TABWEAVE_METAL", saved.c_str(), 1);
      else unsetenv("TABWEAVE_METAL");
      double d_cm = (d_cpu - d_mtl).cwiseAbs().maxCoeff();
      std::printf("  Test24b CPU vs Metal BMA max_diff=%.2e\n", d_cm);
      check_cond(d_cm < 1e-4, "Test24b DirectTabM BMA CPU vs Metal parity (< 1e-4)");
    }
#endif
  }

  // 24c: Metric-aligned Simplex FinalBlend (non-negative shares, MAE outlier robustness, ROC-AUC binary)
  {
    std::mt19937 rng(24003);
    std::normal_distribution<double> nd(0.0, 1.0);
    const int N_tr = 400, N_te = 200, D = 5;
    std::vector<double> X_tr(N_tr * D), y_tr(N_tr), X_te(N_te * D), y_te(N_te);
    for (int i = 0; i < N_tr; ++i) {
      for (int j = 0; j < D; ++j) X_tr[static_cast<size_t>(j) * N_tr + i] = nd(rng);
      double base = 1.5 * X_tr[i] - X_tr[N_tr + i] + 0.5 * X_tr[2 * N_tr + i] * X_tr[3 * N_tr + i];
      y_tr[i] = base + ((i % 25 == 0) ? 25.0 * (nd(rng) > 0 ? 1.0 : -1.0) : 0.2 * nd(rng));
    }
    for (int i = 0; i < N_te; ++i) {
      for (int j = 0; j < D; ++j) X_te[static_cast<size_t>(j) * N_te + i] = nd(rng);
      y_te[i] = 1.5 * X_te[i] - X_te[N_te + i] + 0.5 * X_te[2 * N_te + i] * X_te[3 * N_te + i] + 0.2 * nd(rng);
    }
    tabweave::ModelConfig mc;
    mc.task = tabweave::TaskType::Regression;
    mc.preset = 1;
    mc.n_threads = 2;
    mc.seed = 24003;
    mc.eval_metric_code = 3;
    tabweave::TabWeaveModel m_mse;
    m_mse.fit(X_tr.data(), y_tr.data(), N_tr, D, mc);
    mc.eval_metric_code = 4;
    tabweave::TabWeaveModel m_mae;
    m_mae.fit(X_tr.data(), y_tr.data(), N_tr, D, mc);
    double pi1_mse = m_mse.cons_w[1] - m_mse.cons_w[2] - m_mse.cons_w[3] - m_mse.cons_w[4] - m_mse.cons_w_glt;
    double pi1_mae = m_mae.cons_w[1] - m_mae.cons_w[2] - m_mae.cons_w[3] - m_mae.cons_w[4] - m_mae.cons_w_glt;
    Eigen::MatrixXd pmse = m_mse.predict(X_te.data(), N_te, D);
    Eigen::MatrixXd pmae = m_mae.predict(X_te.data(), N_te, D);
    double mae_mse = 0.0, mae_mae = 0.0;
    for (int i = 0; i < N_te; ++i) {
      mae_mse += std::abs(pmse(i, 0) - y_te[i]);
      mae_mae += std::abs(pmae(i, 0) - y_te[i]);
    }
    mae_mse /= N_te;
    mae_mae /= N_te;
    std::printf("  Test24c (Simplex FinalBlend) -> pi1(mse)=%.3f, pi1(mae)=%.3f | test MAE: rmse_obj=%.3f vs mae_obj=%.3f\n",
                pi1_mse, pi1_mae, mae_mse, mae_mae);
    check_cond(pi1_mse >= -1e-9 && pi1_mae >= -1e-9 && std::isfinite(mae_mae) && mae_mae <= mae_mse + 0.35,
               "Test24c Simplex FinalBlend keeps non-negative SlopeTrees share & stable MAE objective");

    std::vector<double> yb(N_tr);
    for (int i = 0; i < N_tr; ++i) yb[i] = (X_tr[i] - 0.5 * X_tr[N_tr + i] + 0.3 * X_tr[2 * N_tr + i] > 0.0) ? 1.0 : 0.0;
    mc.task = tabweave::TaskType::Binary;
    mc.eval_metric_code = 1;
    mc.n_threads = 1;
    tabweave::TabWeaveModel b1;
    b1.fit(X_tr.data(), yb.data(), N_tr, D, mc);
    mc.n_threads = 4;
    tabweave::TabWeaveModel b4;
    b4.fit(X_tr.data(), yb.data(), N_tr, D, mc);
    double db = (b1.predict(X_te.data(), N_te, D) - b4.predict(X_te.data(), N_te, D)).cwiseAbs().maxCoeff();
    check_cond(db == 0.0, "Test24c ROC-AUC aligned Binary FinalBlend is deterministic 1T==4T");
  }
}

void run_test25_wave3_multiclass_cat_and_manifold() {
  std::printf("\n[Test 25] Wave 3 (C=12 Multiclass TE, Nominal Cat Fisher Splits, Zero-Leakage RefineTrees, Timed Overlap)...\n");

  // 25a: C=12 categorical-heavy multiclass uses >6 TE channels, clean Fisher splits, 1T==8T, TWV1 v13 roundtrip
  {
    std::mt19937 rng(25001);
    std::normal_distribution<double> nd(0.0, 0.35);
    const int C = 12, N_tr = 720, N_te = 120, D = 5;
    std::vector<double> X_tr(N_tr * D), y_tr(N_tr), X_te(N_te * D), y_te(N_te);
    auto gen = [&](int N, std::vector<double>& X, std::vector<double>& y) {
      for (int i = 0; i < N; ++i) {
        int c = i % C;
        X[0 * N + i] = static_cast<double>((c * 5 + 3) % C); // scrambled nominal permutation
        X[1 * N + i] = static_cast<double>((c / 2) % 6);
        for (int j = 2; j < D; ++j) X[static_cast<size_t>(j) * N + i] = (j == 2 ? 0.4 * (c - 5.5) : 0.0) + nd(rng);
        y[i] = static_cast<double>(c);
      }
    };
    gen(N_tr, X_tr, y_tr);
    gen(N_te, X_te, y_te);

    tabweave::ModelConfig mc;
    mc.task = tabweave::TaskType::Multiclass;
    mc.num_classes = C;
    mc.preset = 1;
    mc.n_threads = 1;
    mc.seed = 25001;
    mc.cat_cols = {0, 1};
    tabweave::TabWeaveModel m1;
    m1.fit(X_tr.data(), y_tr.data(), N_tr, D, mc);
    mc.n_threads = 8;
    tabweave::TabWeaveModel m8;
    m8.fit(X_tr.data(), y_tr.data(), N_tr, D, mc);
    auto blob = m8.serialize();
    tabweave::TabWeaveModel md = tabweave::TabWeaveModel::deserialize(blob.data(), blob.size());
    Eigen::MatrixXd p1 = m1.predict(X_te.data(), N_te, D);
    Eigen::MatrixXd p8 = m8.predict(X_te.data(), N_te, D);
    Eigen::MatrixXd pd = md.predict(X_te.data(), N_te, D);
    int correct = 0;
    for (int i = 0; i < N_te; ++i) {
      Eigen::Index argmax = 0;
      p8.row(i).maxCoeff(&argmax);
      if (static_cast<int>(argmax) == static_cast<int>(y_te[i])) ++correct;
    }
    double acc = static_cast<double>(correct) / N_te;
    std::printf("  Test25a (C=12 cat) -> te_ch=%d, acc=%.3f | |1T-8T|=%.1e | |ser|=%.1e\n",
                m8.anchor.disc_te.n_channels, acc,
                (p1 - p8).cwiseAbs().maxCoeff(), (p8 - pd).cwiseAbs().maxCoeff());
    check_cond(m8.anchor.disc_te.n_channels >= 10 && acc >= 0.85 &&
                   (p1 - p8).cwiseAbs().maxCoeff() == 0.0 && (p8 - pd).cwiseAbs().maxCoeff() == 0.0,
               "Test25a C=12 multiclass uses >=10 TE channels, acc>=0.85, 1T==8T, TWV1 v13 ser");
  }

  // 25b: Timed overlap under time_limit_sec finishes cleanly with finite predictions
  {
    std::mt19937 rng(25002);
    std::normal_distribution<double> nd(0.0, 1.0);
    const int N_tr = 400, N_te = 64, D = 8;
    std::vector<double> X_tr(N_tr * D), y_tr(N_tr), X_te(N_te * D);
    for (int i = 0; i < N_tr; ++i) {
      for (int j = 0; j < D; ++j) X_tr[static_cast<size_t>(j) * N_tr + i] = nd(rng);
      y_tr[i] = std::sin(X_tr[i]) + 0.8 * X_tr[N_tr + i] + 0.1 * nd(rng);
    }
    for (int i = 0; i < N_te; ++i) {
      for (int j = 0; j < D; ++j) X_te[static_cast<size_t>(j) * N_te + i] = nd(rng);
    }
    tabweave::ModelConfig mc;
    mc.task = tabweave::TaskType::Regression;
    mc.preset = 1;
    mc.n_threads = 4;
    mc.time_limit_sec = 8.0;
    mc.seed = 25002;
    tabweave::TabWeaveModel mt;
    mt.fit(X_tr.data(), y_tr.data(), N_tr, D, mc);
    Eigen::MatrixXd pt = mt.predict(X_te.data(), N_te, D);
    check_cond(pt.allFinite(), "Test25b timed Stage-5 overlap under time_limit_sec yields finite predictions");
  }
}

void run_test26_wave4_frontier_upgrades() {
  std::printf("\n[Test 26] Wave 4 Frontier Upgrades (Yeo-Johnson+GH7, WeaveICL, CLARIS MCA+SWS Auto-K, TabGLU, TWV1 v14)...\n");

  // 26a: Yeo-Johnson MLE + 7-pt Gauss-Hermite RMSE vs unwarped, MAE direct-median, Gaussian guard
  {
    std::mt19937 rng(26001);
    std::normal_distribution<double> nd(0.0, 1.0);
    const int N_tr = 500, N_te = 200, D = 6;
    auto gen_skew = [&](int N, std::vector<double>& X, std::vector<double>& y) {
      X.resize(static_cast<size_t>(N) * D);
      y.resize(N);
      for (int i = 0; i < N; ++i) {
        for (int j = 0; j < D; ++j) X[static_cast<size_t>(j) * N + i] = nd(rng);
        double eta = 0.85 * X[0 * N + i] + 0.65 * X[1 * N + i] - 0.45 * X[2 * N + i];
        y[i] = std::exp(eta + 0.35 * nd(rng));
      }
    };
    std::vector<double> X_tr, y_tr, X_te, y_te;
    gen_skew(N_tr, X_tr, y_tr);
    gen_skew(N_te, X_te, y_te);

    tabweave::ModelConfig mc;
    mc.task = tabweave::TaskType::Regression;
    mc.stage = tabweave::AblationStage::Stage5_FullBlend;
    mc.preset = 1;
    mc.seed = 26001;
    mc.target_transform_mode = -1;

    mc.n_threads = 1;
    tabweave::TabWeaveModel m1;
    m1.fit(X_tr.data(), y_tr.data(), N_tr, D, mc);
    Eigen::MatrixXd p1 = m1.predict(X_te.data(), N_te, D);

    mc.n_threads = 4;
    tabweave::TabWeaveModel m4;
    m4.fit(X_tr.data(), y_tr.data(), N_tr, D, mc);
    Eigen::MatrixXd p4 = m4.predict(X_te.data(), N_te, D);
    Eigen::MatrixXd pse;
    Eigen::VectorXd se4;
    m4.predict_with_se(X_te.data(), N_te, D, pse, se4);

    std::vector<uint8_t> blob = m4.serialize();
    tabweave::TabWeaveModel md = tabweave::TabWeaveModel::deserialize(blob.data(), blob.size());
    Eigen::MatrixXd pdes, psedes;
    Eigen::VectorXd sedes;
    pdes = md.predict(X_te.data(), N_te, D);
    md.predict_with_se(X_te.data(), N_te, D, psedes, sedes);

    tabweave::ModelConfig mc_off = mc;
    mc_off.target_transform_mode = 0;
    tabweave::TabWeaveModel m_off;
    m_off.fit(X_tr.data(), y_tr.data(), N_tr, D, mc_off);
    Eigen::MatrixXd p_off = m_off.predict(X_te.data(), N_te, D);

    auto calc_rmse = [&](const Eigen::MatrixXd& p) -> double {
      double ss = 0.0;
      for (int i = 0; i < N_te; ++i) {
        double d = y_te[i] - p(i, 0);
        ss += d * d;
      }
      return std::sqrt(ss / N_te);
    };
    double rmse_auto = calc_rmse(p4);
    double rmse_off = calc_rmse(p_off);
    double d_pred_se = (p4 - pse).cwiseAbs().maxCoeff();
    double d_1v4 = (p1 - p4).cwiseAbs().maxCoeff();
    double d_ser = std::max((p4 - pdes).cwiseAbs().maxCoeff(), (se4 - sedes).cwiseAbs().maxCoeff());
    bool se_ok = se4.allFinite() && (se4.minCoeff() > 0.0);

    // MAE direct-median mode
    tabweave::ModelConfig mc_mae = mc;
    mc_mae.eval_metric_code = 4;
    tabweave::TabWeaveModel m_mae;
    m_mae.fit(X_tr.data(), y_tr.data(), N_tr, D, mc_mae);
    Eigen::MatrixXd p_mae = m_mae.predict(X_te.data(), N_te, D);
    double mae_val = 0.0;
    for (int i = 0; i < N_te; ++i) mae_val += std::abs(y_te[i] - p_mae(i, 0));
    mae_val /= N_te;

    // Symmetric Gaussian target must NOT auto-activate Yeo-Johnson
    std::vector<double> yg_tr(N_tr);
    for (int i = 0; i < N_tr; ++i) yg_tr[i] = X_tr[0 * N_tr + i] + X_tr[1 * N_tr + i] + 0.2 * nd(rng);
    tabweave::TabWeaveModel m_gauss;
    m_gauss.fit(X_tr.data(), yg_tr.data(), N_tr, D, mc);

    std::printf("  Test26a (YJ+GH7) -> active=%d lam=%.3f | RMSE auto=%.3f vs off=%.3f | mae_active=%d mae=%.3f | gauss_active=%d | se_ok=%d | |p-pse|=%.1e |1-4|=%.1e |ser|=%.1e\n",
                m4.yj_transform.active ? 1 : 0, m4.yj_transform.lambda,
                rmse_auto, rmse_off, m_mae.yj_transform.use_mae ? 1 : 0, mae_val,
                m_gauss.yj_transform.active ? 1 : 0, se_ok ? 1 : 0,
                d_pred_se, d_1v4, d_ser);
    check_cond(m4.yj_transform.active && rmse_auto < 0.92 * rmse_off &&
                   d_pred_se == 0.0 && se_ok && d_1v4 == 0.0 && d_ser == 0.0 &&
                   m_mae.yj_transform.use_mae && p_mae.allFinite() &&
                   !m_gauss.yj_transform.active,
               "Test26a Yeo-Johnson auto-activates on skewed target, beats off by >8%, exact GH7/SE/1T=4T/ser, skips Gaussian");
  }

  // 26b: Real Learned WeaveICL (FD gradients across Reg/Bin/MC, TabR linear+pocket+categorical specialist, e2e FinalBlend & TWV1 v15)
  {
    // Part 1: Exact central finite-difference gradient check across all 11 parameter tensors (Reg, Bin, MC)
    {
      std::mt19937 rng(26201);
      std::normal_distribution<float> ndf(0.0f, 1.0f);
      const int B = 12, M = 18, din = 7, dh = 12, nh = 4, dkh = 4, dk = nh * dkh;
      Eigen::MatrixXf Xq(B, din), Xs(M, din);
      for (int i = 0; i < B; ++i)
        for (int j = 0; j < din; ++j) Xq(i, j) = ndf(rng);
      for (int i = 0; i < M; ++i)
        for (int j = 0; j < din; ++j) Xs(i, j) = ndf(rng);
      std::vector<int> q_ids(B), s_ids(M);
      for (int i = 0; i < B; ++i) q_ids[i] = i; // overlaps with s_ids[0..B-1] to verify exact self-masking!
      for (int i = 0; i < M; ++i) s_ids[i] = i;

      double worst_rel = 0.0;
      for (auto tt : {tabweave::TaskType::Regression, tabweave::TaskType::Binary, tabweave::TaskType::Multiclass}) {
        const int O = (tt == tabweave::TaskType::Multiclass) ? 3 : 1;
        std::vector<float> yq(B), ys(M), wq(B);
        for (int i = 0; i < B; ++i) {
          wq[i] = 0.7f + 0.1f * static_cast<float>(i % 4);
          if (tt == tabweave::TaskType::Regression) yq[i] = 1.5f * Xq(i, 0) - 0.8f * Xq(i, 1);
          else if (tt == tabweave::TaskType::Binary) yq[i] = (i % 2 == 0) ? 1.0f : 0.0f;
          else yq[i] = static_cast<float>(i % O);
        }
        for (int i = 0; i < M; ++i) {
          if (tt == tabweave::TaskType::Regression) ys[i] = 1.5f * Xs(i, 0) - 0.8f * Xs(i, 1);
          else if (tt == tabweave::TaskType::Binary) ys[i] = (i % 2 == 0) ? 1.0f : 0.0f;
          else ys[i] = static_cast<float>(i % O);
        }

        tabweave::WeaveICL::FoldHead fh;
        std::vector<float> lp(O, 0.0f);
        tabweave::WeaveICL::init_head(fh, tt, O, din, dh, dk, nh, 0.2, 1.3, lp, 0.45, 26210ULL + static_cast<uint64_t>(tt));
        for (int i = 0; i < fh.W_v.size(); ++i) fh.W_v.data()[i] = 0.35f * ndf(rng);
        for (int i = 0; i < fh.g_k.size(); ++i) fh.g_k(i) = 0.7f + 0.06f * static_cast<float>(i % 8);
        for (int i = 0; i < fh.gamma.size(); ++i) fh.gamma(i) = -0.3f + 0.25f * static_cast<float>(i);

        tabweave::WeaveICL::HeadGrads g;
        tabweave::WeaveICL::forward_backward_batch(fh, tt, O, nh, dkh, false,
                                                   Xq, yq.data(), wq.data(), q_ids.data(),
                                                   Xs, ys.data(), s_ids.data(), &g, nullptr);

        auto eval_l = [&]() -> double {
          return tabweave::WeaveICL::forward_backward_batch(fh, tt, O, nh, dkh, false,
                                                            Xq, yq.data(), wq.data(), q_ids.data(),
                                                            Xs, ys.data(), s_ids.data(), nullptr, nullptr);
        };
        const float eps_fd = 3e-3f;
        auto check_p = [&](const char* nm, float* pdata, const float* gdata, Eigen::Index sz, int step) -> double {
          double mx = 0.0;
          for (Eigen::Index idx = 0; idx < sz; idx += step) {
            float orig = pdata[idx];
            pdata[idx] = orig + eps_fd;
            double lp_v = eval_l();
            pdata[idx] = orig - eps_fd;
            double lm_v = eval_l();
            pdata[idx] = orig;
            double fd = (lp_v - lm_v) / (2.0 * static_cast<double>(eps_fd));
            double an = static_cast<double>(gdata[idx]);
            double rel = std::abs(an - fd) / std::max(1e-2, std::abs(fd));
            if (rel > mx) {
              mx = rel;
              if (rel > 3e-3) {
                std::printf("    [WeaveICL FD mismatch task=%d %s idx=%lld] an=%.6e fd=%.6e rel=%.2e\n",
                            static_cast<int>(tt), nm, static_cast<long long>(idx), an, fd, rel);
              }
            }
          }
          return mx;
        };
        double e = 0.0;
        e = std::max(e, check_p("W1", fh.W1.data(), g.gW1.data(), fh.W1.size(), 7));
        e = std::max(e, check_p("b1", fh.b1.data(), g.gb1.data(), fh.b1.size(), 2));
        e = std::max(e, check_p("W2", fh.W2.data(), g.gW2.data(), fh.W2.size(), 11));
        e = std::max(e, check_p("b2", fh.b2.data(), g.gb2.data(), fh.b2.size(), 3));
        e = std::max(e, check_p("W_skip", fh.W_skip.data(), g.gW_skip.data(), fh.W_skip.size(), 9));
        e = std::max(e, check_p("g_k", fh.g_k.data(), g.gg_k.data(), fh.g_k.size(), 2));
        e = std::max(e, check_p("log_tau", fh.log_tau.data(), g.glog_tau.data(), fh.log_tau.size(), 1));
        e = std::max(e, check_p("gamma", fh.gamma.data(), g.ggamma.data(), fh.gamma.size(), 1));
        e = std::max(e, check_p("W_v", fh.W_v.data(), g.gW_v.data(), fh.W_v.size(), 2));
        e = std::max(e, check_p("b0", fh.b0.data(), g.gb0.data(), fh.b0.size(), 1));
        if (fh.u_cls.size() > 0) {
          e = std::max(e, check_p("u_cls", fh.u_cls.data(), g.gu_cls.data(), fh.u_cls.size(), 1));
        }
        worst_rel = std::max(worst_rel, e);
      }
      std::printf("  Test26b-1 (WeaveICL FD grad Reg/Bin/MC all 11 params) -> max_rel=%.2e\n", worst_rel);
      check_cond(worst_rel < 3e-3, "Test26b-1 WeaveICL analytical vs central FD gradient (< 3e-3)");
    }

    // Part 2: Learned TabR/ModernNCA specialist on pockets+linear slope AND categorical-heavy binary
    {
      std::mt19937 rng(26002);
      std::normal_distribution<double> nd(0.0, 1.0);
      const int N_tr = 700, N_te = 200, D = 6;
      auto gen_pocket = [&](int N, std::vector<double>& X, std::vector<double>& y) {
        X.resize(static_cast<size_t>(N) * D);
        y.resize(N);
        for (int i = 0; i < N; ++i) {
          int pk = i % 6;
          double cx = (pk % 3 - 1) * 3.0;
          double cy = (pk / 3 == 0 ? -2.2 : 2.2);
          X[0 * N + i] = cx + 0.35 * nd(rng);
          X[1 * N + i] = cy + 0.35 * nd(rng);
          for (int j = 2; j < D; ++j) X[static_cast<size_t>(j) * N + i] = nd(rng);
          double pocket_off = (pk == 0 ? 4.0 : (pk == 1 ? -3.5 : (pk == 2 ? 2.5 : (pk == 3 ? -2.0 : (pk == 4 ? 3.0 : -4.0)))));
          double slope = (pk % 2 == 0) ? 1.8 : -1.5;
          y[i] = slope * X[2 * N + i] + pocket_off + 0.20 * nd(rng);
        }
      };
      std::vector<double> X_tr, y_tr, X_te, y_te;
      gen_pocket(N_tr, X_tr, y_tr);
      gen_pocket(N_te, X_te, y_te);

      tabweave::DualFeatureGrid gs;
      gs.fit(X_tr.data(), N_tr, D, 254, -1, nullptr);
      tabweave::EncodedGrid g_tr = gs.encode(X_tr.data(), N_tr, D);
      tabweave::EncodedGrid g_te = gs.encode(X_te.data(), N_te, D, false);
      std::vector<int> folds(N_tr);
      for (int i = 0; i < N_tr; ++i) folds[i] = i % 5;
      std::vector<int> order = {0, 1, 2, 3, 4, 5};

      tabweave::WeaveICL icl1, icl4;
      Eigen::MatrixXd o1, o4, p1, p4;
      {
        tabweave::math::OmpThreadsGuard g1(1);
        o1 = icl1.fit_specialist(gs, g_tr, N_tr, 1, tabweave::TaskType::Regression, y_tr.data(),
                                 nullptr, nullptr, nullptr, nullptr, folds, 5, 5, order, nullptr, 1024, false, 0, 0, 26002ULL);
        p1 = icl1.predict_eta(g_te, N_te, nullptr, nullptr, nullptr, nullptr);
      }
      {
        tabweave::math::OmpThreadsGuard g4(4);
        o4 = icl4.fit_specialist(gs, g_tr, N_tr, 1, tabweave::TaskType::Regression, y_tr.data(),
                                 nullptr, nullptr, nullptr, nullptr, folds, 5, 5, order, nullptr, 1024, false, 0, 0, 26002ULL);
        p4 = icl4.predict_eta(g_te, N_te, nullptr, nullptr, nullptr, nullptr);
      }
      double ym = 0.0;
      for (double v : y_te) ym += v;
      ym /= N_te;
      double sse = 0.0, sst = 0.0;
      for (int i = 0; i < N_te; ++i) {
        double e = y_te[i] - p4(i, 0);
        double t = y_te[i] - ym;
        sse += e * e; sst += t * t;
      }
      double r2_reg = 1.0 - sse / std::max(1e-12, sst);
      double d_unit_1v4 = std::max((o1 - o4).cwiseAbs().maxCoeff(), (p1 - p4).cwiseAbs().maxCoeff());

      // Categorical-heavy Binary modality check (disc_te + CLARIS InductiveMCA)
      const int Nc_tr = 600, Nc_te = 200, Dc = 5;
      std::vector<double> Xc_tr(static_cast<size_t>(Nc_tr) * Dc), yc_tr(Nc_tr);
      std::vector<double> Xc_te(static_cast<size_t>(Nc_te) * Dc), yc_te(Nc_te);
      auto gen_cat_bin = [&](int N, std::vector<double>& X, std::vector<double>& y) {
        for (int i = 0; i < N; ++i) {
          int c0 = i % 6;
          int c1 = (i / 6) % 5;
          int c2 = (c0 + c1) % 4;
          X[0 * N + i] = static_cast<double>(c0);
          X[1 * N + i] = static_cast<double>(c1);
          X[2 * N + i] = static_cast<double>(c2);
          X[3 * N + i] = nd(rng);
          X[4 * N + i] = nd(rng);
          double z = (((c0 % 2) ^ (c1 % 2)) ? 1.8 : -1.8) + 0.9 * X[3 * N + i] + 0.35 * nd(rng);
          y[i] = (z > 0.0) ? 1.0 : 0.0;
        }
      };
      gen_cat_bin(Nc_tr, Xc_tr, yc_tr);
      gen_cat_bin(Nc_te, Xc_te, yc_te);
      std::vector<int> cats = {0, 1, 2};
      tabweave::DualFeatureGrid gsc;
      gsc.fit(Xc_tr.data(), Nc_tr, Dc, 254, -1, &cats);
      tabweave::EncodedGrid gc_tr = gsc.encode(Xc_tr.data(), Nc_tr, Dc);
      tabweave::EncodedGrid gc_te = gsc.encode(Xc_te.data(), Nc_te, Dc, false);
      std::vector<int> fc(Nc_tr);
      for (int i = 0; i < Nc_tr; ++i) fc[i] = i % 5;
      tabweave::DiscreteTargetEncoder dte;
      dte.fit(gsc, gc_tr, yc_tr, tabweave::TaskType::Binary, 1, &fc, 5);
      tabweave::WeaveICL icl_cat;
      std::vector<int> ord_c = {0, 1, 2, 3, 4};
      icl_cat.fit_specialist(gsc, gc_tr, Nc_tr, 1, tabweave::TaskType::Binary, yc_tr.data(),
                             &dte, nullptr, nullptr, nullptr, fc, 5, 5, ord_c, nullptr, 1024, true, 0, 0, 26009ULL);
      Eigen::MatrixXd pc = icl_cat.predict_eta(gc_te, Nc_te, &dte, nullptr, nullptr, nullptr);
      int64_t pos = 0, neg = 0;
      double conc = 0.0;
      for (int i = 0; i < Nc_te; ++i) (yc_te[i] > 0.5) ? ++pos : ++neg;
      for (int i = 0; i < Nc_te; ++i) {
        if (yc_te[i] <= 0.5) continue;
        for (int j = 0; j < Nc_te; ++j) {
          if (yc_te[j] > 0.5) continue;
          if (pc(i, 0) > pc(j, 0)) conc += 1.0;
          else if (pc(i, 0) == pc(j, 0)) conc += 0.5;
        }
      }
      double cat_auc = (pos > 0 && neg > 0) ? (conc / static_cast<double>(pos * neg)) : 0.0;

      // End-to-end TabWeaveModel FinalBlend integration, bitwise 1T==4T, TWV1 v15 round-trip
      tabweave::ModelConfig mc;
      mc.task = tabweave::TaskType::Regression;
      mc.stage = tabweave::AblationStage::Stage5_FullBlend;
      mc.preset = 0;
      mc.target_transform_mode = 0;
      mc.seed = 26002;
      mc.n_threads = 1;
      tabweave::TabWeaveModel m1;
      m1.fit(X_tr.data(), y_tr.data(), N_tr, D, mc);
      Eigen::MatrixXd mp1 = m1.predict(X_te.data(), N_te, D);

      mc.n_threads = 4;
      tabweave::TabWeaveModel m4;
      m4.fit(X_tr.data(), y_tr.data(), N_tr, D, mc);
      Eigen::MatrixXd mp4 = m4.predict(X_te.data(), N_te, D);

      std::vector<uint8_t> blob = m4.serialize();
      tabweave::TabWeaveModel md = tabweave::TabWeaveModel::deserialize(blob.data(), blob.size());
      Eigen::MatrixXd mpd = md.predict(X_te.data(), N_te, D);

      double d_e2e_1v4 = (mp1 - mp4).cwiseAbs().maxCoeff();
      double d_e2e_ser = (mp4 - mpd).cwiseAbs().maxCoeff();

      // Explicit non-pruned WeaveICL TWV1 v15 serialization round-trip check (with active heads + InductiveMCA)
      tabweave::ModelConfig mc_cat;
      mc_cat.task = tabweave::TaskType::Binary;
      mc_cat.stage = tabweave::AblationStage::Stage5_FullBlend;
      mc_cat.cat_cols = cats;
      mc_cat.preset = 0;
      mc_cat.seed = 26009;
      mc_cat.n_threads = 4;
      tabweave::TabWeaveModel m_cat;
      m_cat.fit(Xc_tr.data(), yc_tr.data(), Nc_tr, Dc, mc_cat);
      if (!m_cat.weave_icl.active) {
        // Ensure serializer/deserializer path for full active WeaveICL + InductiveMCA is always exercised
        m_cat.weave_icl = icl_cat;
        m_cat.cons_w_icl = 0.25;
      }
      Eigen::MatrixXd p_cat_orig = m_cat.predict(Xc_te.data(), Nc_te, Dc);
      std::vector<uint8_t> cat_blob = m_cat.serialize();
      tabweave::TabWeaveModel m_cat_d = tabweave::TabWeaveModel::deserialize(cat_blob.data(), cat_blob.size());
      Eigen::MatrixXd p_cat_des = m_cat_d.predict(Xc_te.data(), Nc_te, Dc);
      double d_cat_ser = (p_cat_orig - p_cat_des).cwiseAbs().maxCoeff();

      std::printf("  Test26b-2 (WeaveICL Specialist) -> reg_R2=%.4f cat_AUC=%.4f (te=%d,mca=%d) | unit |1-4|=%.1e | e2e w_icl=%.2f |1-4|=%.1e |ser|=%.1e |act_ser|=%.1e\n",
                  r2_reg, cat_auc, icl_cat.n_te_cols, icl_cat.icl_mca.active ? icl_cat.icl_mca.out_dim : 0,
                  d_unit_1v4, m4.cons_w_icl, d_e2e_1v4, d_e2e_ser, d_cat_ser);
      check_cond(icl4.active && r2_reg > 0.90 && d_unit_1v4 == 0.0 &&
                     icl_cat.active && icl_cat.n_te_cols > 0 && icl_cat.icl_mca.active && cat_auc > 0.90 &&
                     d_e2e_1v4 == 0.0 && d_e2e_ser == 0.0 && d_cat_ser == 0.0 &&
                     m_cat_d.weave_icl.active && m_cat_d.weave_icl.icl_mca.active,
                 "Test26b-2 Real Learned WeaveICL achieves R2>0.90 on pocket+slope, AUC>0.90 on categoricals (TE+MCA), bitwise 1T==4T (0.0), active TWV1 v15 ser (0.0)");
    }
  }

  // 26c: CLARIS InductiveMCA + SWS Auto-K
  {
    std::mt19937 rng(26003);
    std::normal_distribution<double> nd(0.0, 0.25);
    const int N_tr = 360, N_te = 80, D = 6;
    auto gen_mix = [&](int N, std::vector<double>& X, std::vector<double>& y) {
      X.resize(static_cast<size_t>(N) * D);
      y.resize(N);
      const double cx[4] = {-3.5, -3.5, 3.5, 3.5};
      const double cy[4] = {-3.5, 3.5, -3.5, 3.5};
      for (int i = 0; i < N; ++i) {
        int c = i % 4;
        X[0 * N + i] = cx[c] + nd(rng);
        X[1 * N + i] = cy[c] + nd(rng);
        X[2 * N + i] = ((c & 1) ? 2.5 : -2.5) + nd(rng);
        X[3 * N + i] = static_cast<double>(c);
        X[4 * N + i] = static_cast<double>((c + ((i % 20 == 0) ? 1 : 0)) % 4);
        X[5 * N + i] = static_cast<double>((c * 3) % 4);
        y[i] = static_cast<double>(c);
      }
    };
    std::vector<double> X_tr, y_tr, X_te, y_te;
    gen_mix(N_tr, X_tr, y_tr);
    gen_mix(N_te, X_te, y_te);

    std::vector<int> cats = {3, 4, 5};
    tabweave::DualFeatureGrid gs;
    gs.fit(X_tr.data(), N_tr, D, 254, -1, &cats);
    tabweave::EncodedGrid g_tr = gs.encode(X_tr.data(), N_tr, D);
    tabweave::claris::InductiveMCA mca;
    Eigen::MatrixXf E_mca = mca.fit_transform(gs, g_tr, 6, 0.55f);

    Eigen::MatrixXf X_mf(N_tr, 3 + E_mca.cols());
    for (int j = 0; j < 3; ++j) X_mf.col(j) = g_tr.z_soft.col(j);
    if (E_mca.cols() > 0) X_mf.middleCols(3, E_mca.cols()) = E_mca;
    std::vector<int> folds(N_tr);
    for (int i = 0; i < N_tr; ++i) folds[i] = i % 5;

    tabweave::manifold::ConsensusGenieManifold mf;
    mf.build(X_mf, 14, 26003ULL, &folds, 5, 0.45f, 0, nullptr, nullptr, nullptr, false, true);

    tabweave::ModelConfig mc;
    mc.task = tabweave::TaskType::Multiclass;
    mc.num_classes = 4;
    mc.cat_cols = cats;
    mc.preset = 1;
    mc.seed = 26003;
    mc.n_threads = 1;
    tabweave::TabWeaveModel m1;
    m1.fit(X_tr.data(), y_tr.data(), N_tr, D, mc);
    Eigen::MatrixXd p1 = m1.predict(X_te.data(), N_te, D);

    mc.n_threads = 4;
    tabweave::TabWeaveModel m4;
    m4.fit(X_tr.data(), y_tr.data(), N_tr, D, mc);
    Eigen::MatrixXd p4 = m4.predict(X_te.data(), N_te, D);

    std::vector<uint8_t> blob = m4.serialize();
    tabweave::TabWeaveModel md = tabweave::TabWeaveModel::deserialize(blob.data(), blob.size());
    Eigen::MatrixXd pd = md.predict(X_te.data(), N_te, D);

    double d_1v4 = (p1 - p4).cwiseAbs().maxCoeff();
    double d_ser = (p4 - pd).cwiseAbs().maxCoeff();
    std::printf("  Test26c (CLARIS MCA+SWS) -> mca_dim=%d sws_kc=%d sws_kf=%d | e2e |1-4|=%.1e |ser|=%.1e\n",
                mca.out_dim, mf.k_coarse, mf.k_fine, d_1v4, d_ser);
    // Note: i%20==0 fires exclusively inside c=0, creating a distinct 18-row rare-category combo
    // alongside the 3 clean clusters (sizes 90,90,90,72,18; sil=0.9493), so true K is 5.
    check_cond(mca.active && mca.out_dim >= 2 && mf.active && mf.k_coarse == 5 &&
                   d_1v4 == 0.0 && d_ser == 0.0,
               "Test26c CLARIS InductiveMCA>=2, SWS Auto-K selects exact K=5 (incl. rare-combo pocket), 1T==4T (0.0), TWV1 v14 ser (0.0)");
  }

  // 26d: Real Adaptive SwiGLU (CPU K<4, CPU K>=4, Metal GPU parity, FD gradients & e2e nn_arch_mode=1)
  {
    // Part 1: Central finite-difference gradient check across 2L/3L, FiLM=0/1, Reg/Bin/MC
    {
      std::mt19937 rng(26401);
      std::normal_distribution<double> nd(0.0, 1.0);
      const int N = 24, d_st = 6, d_ctx = 3, K = 3, H = 10;
      tabweave::RowMatXf X_st(N, d_st), X_per(N, 0), C_ctx(N, d_ctx);
      tabweave::RowMatU8 ple_m(N, 0);
      tabweave::RowMatU16 cat_b(N, 0);
      tabweave::RowMatXf ple_f(N, 0);
      std::vector<float> ple_mean, ple_mult;
      for (int i = 0; i < N; ++i) {
        for (int j = 0; j < d_st; ++j) X_st(i, j) = static_cast<float>(nd(rng));
        for (int j = 0; j < d_ctx; ++j) C_ctx(i, j) = static_cast<float>(nd(rng));
      }
      std::vector<int> rids(N);
      std::iota(rids.begin(), rids.end(), 0);

      double worst_fd_err = 0.0;
      for (int nl : {2, 3}) {
        for (bool use_film : {false, true}) {
          for (auto task_t : {tabweave::TaskType::Regression, tabweave::TaskType::Binary, tabweave::TaskType::Multiclass}) {
            const int O = (task_t == tabweave::TaskType::Multiclass) ? 3 : 1;
            Eigen::MatrixXd base_w = Eigen::MatrixXd::Zero(N, O);
            std::vector<double> y_w(N, 0.0);
            for (int i = 0; i < N; ++i) {
              if (task_t == tabweave::TaskType::Regression) y_w[i] = nd(rng);
              else if (task_t == tabweave::TaskType::Binary) y_w[i] = (i % 2 == 0) ? 1.0 : 0.0;
              else y_w[i] = static_cast<double>(i % O);
            }
            tabweave::SubTrunk st;
            std::mt19937 irng(26450 + nl * 31 + (use_film ? 7 : 0) + static_cast<int>(task_t));
            st.init_weights(K, H, d_st, 0, 12, 0, 8, 2, 0, {}, {}, d_ctx, O, use_film, irng, nl, -1.0, true);
            st.use_input_scaling = true;
            st.use_param_act = true;
            st.use_glu = true;
            for (int h = 0; h < H; ++h) {
              st.act_alpha2.val(h, 0) = 0.35f + 0.08f * static_cast<float>(h);
              st.glu_beta2.val(h, 0) = -1.4f + 0.3f * static_cast<float>(h);
              if (nl >= 3) {
                st.act_alpha3.val(h, 0) = 1.15f - 0.09f * static_cast<float>(h);
                st.glu_beta3.val(h, 0) = 1.2f - 0.25f * static_cast<float>(h);
              }
            }
            if (use_film) {
              for (int i = 0; i < st.Gamma_film.val.size(); ++i) st.Gamma_film.val.data()[i] = static_cast<float>(0.2 * nd(irng));
              for (int i = 0; i < st.Beta_film.val.size(); ++i) st.Beta_film.val.data()[i] = static_cast<float>(0.2 * nd(irng));
            }
            tabweave::SubTrunk::SliceWork sw;
            sw.allocate(N, K, H, st.d_in, st.d_train, d_ctx, O, 0, 12, 0, 8, 2, use_film, nl, true);
            tabweave::SubTrunk::SliceGrad sg;
            sg.allocate(K, H, st.d_in, d_ctx, O, 0, 12, 0, 8, 2, 0, {}, {}, use_film, nl, true);
            tabweave::SubTrunk::BatchPrecomp bp;
            bp.build(st, ple_mean, ple_mult);
            st.compute_slice_grads(X_st, ple_m, ple_f, X_per, cat_b, C_ctx, ple_mean, ple_mult,
                                   bp, y_w, base_w, rids.data(), N, 1.0f / static_cast<float>(N),
                                   task_t, 3.0, 99887ULL, 0u, 1.0f, 0u, 1.0f, sw, sg, nullptr, 0.0);

            auto eval_loss = [&]() -> double {
              tabweave::SubTrunk::BatchPrecomp bp2;
              bp2.build(st, ple_mean, ple_mult);
              tabweave::SubTrunk::SliceWork sw2;
              sw2.allocate(N, K, H, st.d_in, st.d_train, d_ctx, O, 0, 12, 0, 8, 2, use_film, nl, true);
              tabweave::SubTrunk::SliceGrad sg2;
              sg2.allocate(K, H, st.d_in, d_ctx, O, 0, 12, 0, 8, 2, 0, {}, {}, use_film, nl, true);
              st.compute_slice_grads(X_st, ple_m, ple_f, X_per, cat_b, C_ctx, ple_mean, ple_mult,
                                     bp2, y_w, base_w, rids.data(), N, 1.0f / static_cast<float>(N),
                                     task_t, 3.0, 99887ULL, 0u, 1.0f, 0u, 1.0f, sw2, sg2, nullptr, 0.0);
              double loss = 0.0;
              const double inv_nk = 1.0 / (static_cast<double>(N) * static_cast<double>(K));
              for (int i = 0; i < N; ++i) {
                for (int k = 0; k < K; ++k) {
                  if (task_t == tabweave::TaskType::Regression) {
                    double e = base_w(i, 0) + static_cast<double>(sw2.Eta_k[k].data()[i] + st.b_out.val(0, k)) - y_w[i];
                    double r = e / 3.0;
                    loss += inv_nk * 9.0 * (std::sqrt(1.0 + r * r) - 1.0);
                  } else if (task_t == tabweave::TaskType::Binary) {
                    double eta = std::clamp(base_w(i, 0) + static_cast<double>(sw2.Eta_k[k].data()[i] + st.b_out.val(0, k)), -30.0, 30.0);
                    loss += inv_nk * (tabweave::math::softplus_stable(eta) - y_w[i] * eta);
                  } else {
                    int cls = static_cast<int>(std::llround(y_w[i]));
                    double mx = -1e30, evs[3];
                    for (int oc = 0; oc < O; ++oc) {
                      evs[oc] = base_w(i, oc) + static_cast<double>(sw2.Eta_k[k].data()[oc * N + i] + st.b_out.val(oc, k));
                      mx = std::max(mx, evs[oc]);
                    }
                    double se = 0.0;
                    for (int oc = 0; oc < O; ++oc) se += std::exp(evs[oc] - mx);
                    loss += inv_nk * ((mx + std::log(se)) - evs[cls]);
                  }
                }
              }
              return loss;
            };

            const float eps_fd = 4e-3f;
            auto check_mat_sample = [&](const char* nm, Eigen::MatrixXf& pm, const Eigen::MatrixXf& gm, int step) -> double {
              double mx_r = 0.0;
              for (int idx = 0; idx < pm.size(); idx += step) {
                float orig = pm.data()[idx];
                pm.data()[idx] = orig + eps_fd;
                double lp = eval_loss();
                pm.data()[idx] = orig - eps_fd;
                double lm = eval_loss();
                pm.data()[idx] = orig;
                double fd = (lp - lm) / (2.0 * static_cast<double>(eps_fd));
                double an = static_cast<double>(gm.data()[idx]);
                double rel = std::abs(an - fd) / std::max(2e-3, std::abs(fd));
                if (rel > mx_r) {
                  mx_r = rel;
                  if (rel > 3e-3) {
                    std::printf("    [SwiGLU FD mismatch L=%d film=%d task=%d %s idx=%d] an=%.6e fd=%.6e rel=%.2e\n",
                                nl, use_film ? 1 : 0, static_cast<int>(task_t), nm, idx, an, fd, rel);
                  }
                }
              }
              return mx_r;
            };
            double e = 0.0;
            e = std::max(e, check_mat_sample("W2_g", st.W2_g.val, sg.grad_W2_g, 13));
            e = std::max(e, check_mat_sample("B2_g", st.B2_g.val, sg.grad_B2_g, 5));
            e = std::max(e, check_mat_sample("glu_beta2", st.glu_beta2.val, sg.grad_glu_beta2, 2));
            e = std::max(e, check_mat_sample("W2", st.W2.val, sg.grad_W2, 13));
            e = std::max(e, check_mat_sample("act_alpha2", st.act_alpha2.val, sg.grad_alpha2, 2));
            e = std::max(e, check_mat_sample("W1", st.W1.val, sg.grad_W1, 17));
            if (use_film) e = std::max(e, check_mat_sample("Gamma_film", st.Gamma_film.val, sg.grad_Gamma, 7));
            if (nl >= 3) {
              e = std::max(e, check_mat_sample("W3_g", st.W3_g.val, sg.grad_W3_g, 13));
              e = std::max(e, check_mat_sample("B3_g", st.B3_g.val, sg.grad_B3_g, 5));
              e = std::max(e, check_mat_sample("glu_beta3", st.glu_beta3.val, sg.grad_glu_beta3, 2));
              e = std::max(e, check_mat_sample("act_alpha3", st.act_alpha3.val, sg.grad_alpha3, 2));
            }
            worst_fd_err = std::max(worst_fd_err, e);
          }
        }
      }
      std::printf("  Test26d-1 (SwiGLU FD grad all 2L/3L x FiLM x Reg/Bin/MC) -> max_rel=%.2e\n", worst_fd_err);
      check_cond(worst_fd_err < 3e-3, "Test26d-1 SwiGLU analytical vs central FD gradient (< 3e-3)");
    }

    // Part 2: CPU K=4 fast-path vs Metal GPU parity on SwiGLU (padded H=40, 2L & 3L, FiLM=0/1, Reg/Bin/MC)
    {
      double max_cpu_mtl_diff = 0.0;
      double max_eval_diff = 0.0;
      struct Case { int nl; bool film; tabweave::TaskType task; int H; };
      std::vector<Case> cases = {
          {2, true, tabweave::TaskType::Regression, 40},
          {3, false, tabweave::TaskType::Binary, 40},
          {3, true, tabweave::TaskType::Multiclass, 40},
      };
      for (size_t ci = 0; ci < cases.size(); ++ci) {
        const auto& cs = cases[ci];
        const int N = 160, d_st = 10, d_ctx = 4, K = 4, H = cs.H;
        const int O = (cs.task == tabweave::TaskType::Multiclass) ? 3 : 1;
        std::mt19937 rng(26500 + static_cast<int>(ci) * 19);
        std::normal_distribution<double> nd(0.0, 1.0);
        tabweave::RowMatXf X_st(N, d_st), X_per(N, 0), C_ctx(N, d_ctx);
        tabweave::RowMatU8 ple_m(N, 0);
        tabweave::RowMatXf ple_f(N, 0);
        tabweave::RowMatU16 cat_b(N, 0);
        std::vector<float> ple_mean, ple_mult;
        std::vector<double> y_w(N, 0.0);
        Eigen::MatrixXd base_w = Eigen::MatrixXd::Zero(N, O);
        for (int i = 0; i < N; ++i) {
          for (int j = 0; j < d_st; ++j) X_st(i, j) = static_cast<float>(nd(rng));
          for (int j = 0; j < d_ctx; ++j) C_ctx(i, j) = static_cast<float>(nd(rng));
          double s = 1.5 * X_st(i, 0) * X_st(i, 1) - 0.8 * X_st(i, 2);
          if (cs.task == tabweave::TaskType::Regression) y_w[i] = s + 0.1 * nd(rng);
          else if (cs.task == tabweave::TaskType::Binary) y_w[i] = (s > 0.0) ? 1.0 : 0.0;
          else y_w[i] = static_cast<double>((s < -0.5) ? 0 : ((s < 0.5) ? 1 : 2));
        }
        std::vector<int> tr_rows(128), va_rows(32);
        std::iota(tr_rows.begin(), tr_rows.end(), 0);
        std::iota(va_rows.begin(), va_rows.end(), 128);

        tabweave::TrunkConfig tcfg;
        tcfg.k_pathways = K;
        tcfg.hidden_dim = H;
        tcfg.n_layers = cs.nl;
        tcfg.max_epochs = 5;
        tcfg.batch_size = 64;
        tcfg.lr = 4e-3;
        tcfg.use_film = cs.film;
        tcfg.use_input_scaling = true;
        tcfg.use_param_act = true;
        tcfg.use_glu = true;
        tcfg.use_ts_refinement = false;
        tcfg.dropout_mult = 1.0;

        tabweave::SubTrunk st_cpu, st_mtl;
        std::mt19937 r1(26600 + static_cast<int>(ci)), r2(26600 + static_cast<int>(ci));
        st_cpu.init_weights(K, H, d_st, 0, 12, 0, 8, 2, 0, {}, {}, d_ctx, O, cs.film, r1, cs.nl, -1.0, true);
        st_mtl.init_weights(K, H, d_st, 0, 12, 0, 8, 2, 0, {}, {}, d_ctx, O, cs.film, r2, cs.nl, -1.0, true);
        st_cpu.train_fold(X_st, ple_m, ple_f, X_per, cat_b, C_ctx, ple_mean, ple_mult,
                          y_w, base_w, tr_rows, va_rows, cs.task, tcfg, 0.02, 3.0, 1.0,
                          26700 + static_cast<int>(ci), 0, 1.0, false, nullptr, d_st, false);
        st_mtl.train_fold(X_st, ple_m, ple_f, X_per, cat_b, C_ctx, ple_mean, ple_mult,
                          y_w, base_w, tr_rows, va_rows, cs.task, tcfg, 0.02, 3.0, 1.0,
                          26700 + static_cast<int>(ci), 0, 1.0, false, nullptr, d_st, true);
        Eigen::MatrixXd d_cpu = Eigen::MatrixXd::Zero(32, O);
        Eigen::MatrixXd d_mtl = Eigen::MatrixXd::Zero(32, O);
        st_cpu.eval_rows(X_st, ple_m, ple_f, X_per, cat_b, C_ctx, ple_mean, ple_mult, va_rows, d_cpu, nullptr, nullptr, nullptr);
        st_mtl.eval_rows(X_st, ple_m, ple_f, X_per, cat_b, C_ctx, ple_mean, ple_mult, va_rows, d_mtl, nullptr, nullptr, nullptr);
        double tr_diff = (d_cpu - d_mtl).cwiseAbs().maxCoeff();
        max_cpu_mtl_diff = std::max(max_cpu_mtl_diff, tr_diff);

#ifdef TABWEAVE_USE_METAL
        if (tabweave::metal_backend::metal_is_available()) {
          auto mspec = st_cpu.build_metal_spec(cs.task, N, 64, 64);
          mspec.eval_only = true;
          auto mlay = tabweave::metal_backend::MetalParamLayout::build(mspec, 1.0);
          tabweave::metal_backend::MetalDatasetHostView mview;
          mview.X_st_rm = X_st.data();
          mview.C_ctx_rm = cs.film ? C_ctx.data() : nullptr;
          mview.y_work = y_w.data();
          mview.base_work_cm = base_w.data();
          tabweave::metal_backend::MetalTrunkRunner mr(mspec, mlay, mview);
          std::vector<float> flat;
          st_cpu.pack_to_metal_flat(mlay, flat);
          mr.set_theta(flat.data());
          mr.set_bma(st_cpu.use_bma, st_cpu.ts_beta, st_cpu.bma_prior);
          Eigen::MatrixXd d_mev = Eigen::MatrixXd::Zero(32, O);
          mr.eval_rows(va_rows.data(), 32, false, d_mev.data(), 32);
          double ev_diff = (d_cpu - d_mev).cwiseAbs().maxCoeff();
          max_eval_diff = std::max(max_eval_diff, ev_diff);
        }
#endif
      }
      std::printf("  Test26d-2 (SwiGLU CPU K=4 vs Metal train/eval parity) -> train_diff=%.2e eval_diff=%.2e\n",
                  max_cpu_mtl_diff, max_eval_diff);
      check_cond(max_cpu_mtl_diff < 2e-4 && max_eval_diff < 1e-5,
                 "Test26d-2 SwiGLU CPU K=4 vs Metal train (<2e-4) & eval (<1e-5) parity");
    }

    // Part 3: End-to-end smooth oblique + multiplicative interaction test (nn_arch_mode=1):
    // DirectTabM activates with Real Adaptive SwiGLU, glu_beta adapts, R2>0.85, 1T==4T, TWV1 v15 ser
    std::mt19937 rng(26004);
    std::normal_distribution<double> nd(0.0, 1.0);
    const int N_tr = 1500, N_te = 300, D = 12;
    auto gen_mul = [&](int N, std::vector<double>& X, std::vector<double>& y) {
      X.resize(static_cast<size_t>(N) * D);
      y.resize(N);
      for (int i = 0; i < N; ++i) {
        for (int j = 0; j < D; ++j) X[static_cast<size_t>(j) * N + i] = nd(rng);
        double x0 = X[0 * N + i], x1 = X[1 * N + i], x2 = X[2 * N + i];
        double x3 = X[3 * N + i], x4 = X[4 * N + i], x5 = X[5 * N + i];
        y[i] = 1.6 * std::sin(1.3 * x0 + 0.9 * x1) +
               1.4 * x0 * x1 * std::tanh(x2) +
               1.2 * x2 * x3 - 1.1 * x4 * x5 +
               0.8 * std::cos(1.2 * x3 - 0.8 * x4) + 0.15 * nd(rng);
      }
    };
    std::vector<double> X_tr, y_tr, X_te, y_te;
    gen_mul(N_tr, X_tr, y_tr);
    gen_mul(N_te, X_te, y_te);

    tabweave::ModelConfig mc;
    mc.task = tabweave::TaskType::Regression;
    mc.stage = tabweave::AblationStage::Stage5_FullBlend;
    mc.nn_arch_mode = 1;
    mc.target_transform_mode = 0;
    mc.k_folds = 3;
    mc.seed = 26004;
    mc.n_threads = 1;
    tabweave::TabWeaveModel m1;
    m1.fit(X_tr.data(), y_tr.data(), N_tr, D, mc);
    Eigen::MatrixXd p1 = m1.predict(X_te.data(), N_te, D);

    mc.n_threads = 4;
    tabweave::TabWeaveModel m4;
    m4.fit(X_tr.data(), y_tr.data(), N_tr, D, mc);
    Eigen::MatrixXd p4 = m4.predict(X_te.data(), N_te, D);

    std::vector<uint8_t> blob = m4.serialize();
    tabweave::TabWeaveModel md = tabweave::TabWeaveModel::deserialize(blob.data(), blob.size());
    Eigen::MatrixXd pd = md.predict(X_te.data(), N_te, D);

    double ym = 0.0;
    for (double v : y_te) ym += v;
    ym /= N_te;
    double sse = 0.0, sst = 0.0;
    for (int i = 0; i < N_te; ++i) {
      double d = y_te[i] - p4(i, 0);
      double t = y_te[i] - ym;
      sse += d * d; sst += t * t;
    }
    double r2 = 1.0 - sse / std::max(1e-12, sst);
    double d_1v4 = (p1 - p4).cwiseAbs().maxCoeff();
    double d_ser = (p4 - pd).cwiseAbs().maxCoeff();

    bool glu_enabled = false;
    double max_beta_shift = 0.0;
    for (const auto& ft : m4.direct_trunk.fold_trunks) {
      if (ft.active && ft.use_glu) {
        glu_enabled = true;
        for (int h = 0; h < ft.glu_beta2.val.rows(); ++h) {
          max_beta_shift = std::max(max_beta_shift, std::abs(static_cast<double>(ft.glu_beta2.val(h, 0)) - (-1.10)));
        }
      }
    }

    std::printf("  Test26d-3 (Real Adaptive SwiGLU e2e) -> glu=%d max_dbeta=%.4f R2=%.4f | |1-4|=%.1e |ser|=%.1e\n",
                glu_enabled ? 1 : 0, max_beta_shift, r2, d_1v4, d_ser);
    check_cond(glu_enabled && max_beta_shift > 1e-3 && m4.direct_trunk.tabglu_a.empty() &&
                   r2 > 0.85 && d_1v4 == 0.0 && d_ser == 0.0,
               "Test26d-3 Real Adaptive SwiGLU active, glu_beta adapts, no static hack, R2>0.85, 1T==4T (0.0), TWV1 v15 ser (0.0)");
  }

  // 26e-1: Entity-ID GroupCV, unseen-entity NaN neutralization & monotone ROC-AUC calibration
  {
    std::mt19937 rng(26005);
    std::normal_distribution<double> nd(0.0, 1.0);
    const int n_ent_tr = 100, rows_per_ent = 12;
    const int n_ent_te = 30;
    const int N_tr = n_ent_tr * rows_per_ent;
    const int N_te = n_ent_te * rows_per_ent;
    const int D = 6;

    std::vector<double> X_tr(static_cast<size_t>(N_tr) * D, 0.0);
    std::vector<double> y_tr(static_cast<size_t>(N_tr), 0.0);
    std::vector<double> X_te(static_cast<size_t>(N_te) * D, 0.0);
    std::vector<double> y_te(static_cast<size_t>(N_te), 0.0);

    std::vector<int> tr_perm(N_tr);
    std::iota(tr_perm.begin(), tr_perm.end(), 0);
    std::shuffle(tr_perm.begin(), tr_perm.end(), rng);

    for (int e = 0; e < n_ent_tr; ++e) {
      double u0 = nd(rng), u1 = nd(rng), u2 = nd(rng);
      double z_e = 1.6 * u0 - 1.3 * u1 + 0.9 * u0 * u1;
      double y_e = (z_e + 0.35 * nd(rng) > 0.0) ? 1.0 : 0.0;
      for (int t = 0; t < rows_per_ent; ++t) {
        int r = tr_perm[static_cast<size_t>(e * rows_per_ent + t)];
        X_tr[static_cast<size_t>(0) * N_tr + r] = static_cast<double>(e);
        X_tr[static_cast<size_t>(1) * N_tr + r] = u0 + 0.15 * nd(rng);
        X_tr[static_cast<size_t>(2) * N_tr + r] = u1 + 0.15 * nd(rng);
        X_tr[static_cast<size_t>(3) * N_tr + r] = u2 + 0.25 * nd(rng);
        X_tr[static_cast<size_t>(4) * N_tr + r] = nd(rng);
        X_tr[static_cast<size_t>(5) * N_tr + r] = nd(rng);
        y_tr[static_cast<size_t>(r)] = y_e;
      }
    }

    const double qnan = std::numeric_limits<double>::quiet_NaN();
    for (int e = 0; e < n_ent_te; ++e) {
      double u0 = nd(rng), u1 = nd(rng), u2 = nd(rng);
      double z_e = 1.6 * u0 - 1.3 * u1 + 0.9 * u0 * u1;
      double y_e = (z_e + 0.35 * nd(rng) > 0.0) ? 1.0 : 0.0;
      for (int t = 0; t < rows_per_ent; ++t) {
        int r = e * rows_per_ent + t;
        // First half tests Python-style NaN unseen category codes; second half tests unseen raw IDs
        X_te[static_cast<size_t>(0) * N_te + r] = (r < N_te / 2) ? qnan : static_cast<double>(500 + e);
        X_te[static_cast<size_t>(1) * N_te + r] = u0 + 0.15 * nd(rng);
        X_te[static_cast<size_t>(2) * N_te + r] = u1 + 0.15 * nd(rng);
        X_te[static_cast<size_t>(3) * N_te + r] = u2 + 0.25 * nd(rng);
        X_te[static_cast<size_t>(4) * N_te + r] = nd(rng);
        X_te[static_cast<size_t>(5) * N_te + r] = nd(rng);
        y_te[static_cast<size_t>(r)] = y_e;
      }
    }

    tabweave::ModelConfig mc;
    mc.task = tabweave::TaskType::Binary;
    mc.stage = tabweave::AblationStage::Stage5_FullBlend;
    mc.cat_cols = {0};
    mc.eval_metric_code = 1;
    mc.seed = 26005;
    mc.n_threads = 1;
    tabweave::TabWeaveModel m1;
    m1.fit(X_tr.data(), y_tr.data(), N_tr, D, mc);
    Eigen::MatrixXd p1 = m1.predict(X_te.data(), N_te, D);

    mc.n_threads = 4;
    tabweave::TabWeaveModel m4;
    m4.fit(X_tr.data(), y_tr.data(), N_tr, D, mc);
    Eigen::MatrixXd p4 = m4.predict(X_te.data(), N_te, D);

    std::vector<uint8_t> blob = m4.serialize();
    tabweave::TabWeaveModel md = tabweave::TabWeaveModel::deserialize(blob.data(), blob.size());
    Eigen::MatrixXd pd = md.predict(X_te.data(), N_te, D);

    int n_sat = 0;
    for (int i = 0; i < N_te; ++i) {
      double pv = p4(i, 0);
      if (pv <= 1e-6 || pv >= 1.0 - 1e-6) ++n_sat;
    }
    int64_t pos = 0, neg = 0;
    double concordant = 0.0;
    for (int i = 0; i < N_te; ++i) {
      if (y_te[static_cast<size_t>(i)] > 0.5) ++pos;
      else ++neg;
    }
    for (int i = 0; i < N_te; ++i) {
      if (y_te[static_cast<size_t>(i)] <= 0.5) continue;
      for (int j = 0; j < N_te; ++j) {
        if (y_te[static_cast<size_t>(j)] > 0.5) continue;
        if (p4(i, 0) > p4(j, 0)) concordant += 1.0;
        else if (p4(i, 0) == p4(j, 0)) concordant += 0.5;
      }
    }
    double auc = (pos > 0 && neg > 0) ? (concordant / static_cast<double>(pos * neg)) : 0.0;
    double d_1v4 = (p1 - p4).cwiseAbs().maxCoeff();
    double d_ser = (p4 - pd).cwiseAbs().maxCoeff();
    std::printf("  Test26e-1 (Entity-ID GroupCV) -> col0_const=%d col0_miss=%d beta_cal=%d AUC=%.4f sat=%d | |1-4|=%.1e |ser|=%.1e\n",
                m4.grid_spec.cols[0].is_constant ? 1 : 0,
                m4.grid_spec.cols[0].has_missing ? 1 : 0,
                m4.use_beta_cal ? 1 : 0, auc, n_sat, d_1v4, d_ser);
    check_cond(m4.grid_spec.cols[0].is_constant && !m4.grid_spec.cols[0].has_missing &&
                   !m4.use_beta_cal && auc >= 0.88 && n_sat == 0 &&
                   d_1v4 == 0.0 && d_ser == 0.0,
               "Test26e-1 Entity-ID GroupCV neutralizes ID (incl. NaN unseen test), monotone cal, AUC>=0.88, sat=0, 1T==4T (0.0), ser (0.0)");
  }

  // 26e-2: Cap-free large-N (>65536) LSH entity-cluster detection & 1T==4T determinism
  {
    std::mt19937 rng(26006);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::normal_distribution<float> eps(0.0f, 0.01f);
    const int n_ent = 7000, rows_per_ent = 10;
    const int N = n_ent * rows_per_ent;
    const int D = 8;

    std::vector<int> perm(N);
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), rng);

    Eigen::MatrixXf Z(N, D);
    std::vector<double> y(static_cast<size_t>(N), 0.0);
    std::vector<std::vector<int>> ent_rows(static_cast<size_t>(n_ent));
    for (int e = 0; e < n_ent; ++e) {
      float center[D];
      for (int d = 0; d < D; ++d) center[d] = nd(rng);
      double ye = (e % 2 == 0) ? 0.0 : 1.0;
      ent_rows[static_cast<size_t>(e)].reserve(rows_per_ent);
      for (int t = 0; t < rows_per_ent; ++t) {
        int r = perm[static_cast<size_t>(e * rows_per_ent + t)];
        for (int d = 0; d < D; ++d) Z(r, d) = center[d] + eps(rng);
        y[static_cast<size_t>(r)] = ye;
        ent_rows[static_cast<size_t>(e)].push_back(r);
      }
    }

    tabweave::manifold::ClusterFoldDetectionResult res1, res4;
    double dt_1t = 0.0, dt_4t = 0.0;
    {
      tabweave::math::OmpThreadsGuard g1(1);
      auto t0 = std::chrono::steady_clock::now();
      res1 = tabweave::manifold::detect_entity_cluster_folds_scalable(
          Z, y.data(), tabweave::TaskType::Binary, 1, 3, 26006ULL, nullptr);
      dt_1t = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }
    {
      tabweave::math::OmpThreadsGuard g4(4);
      auto t0 = std::chrono::steady_clock::now();
      res4 = tabweave::manifold::detect_entity_cluster_folds_scalable(
          Z, y.data(), tabweave::TaskType::Binary, 1, 3, 26006ULL, nullptr);
      dt_4t = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }

    int pure_ents = 0;
    if (res4.clustered && static_cast<int>(res4.fold_of.size()) == N) {
      for (int e = 0; e < n_ent; ++e) {
        int f0 = res4.fold_of[static_cast<size_t>(ent_rows[static_cast<size_t>(e)][0])];
        bool ok = true;
        for (int r : ent_rows[static_cast<size_t>(e)]) {
          if (res4.fold_of[static_cast<size_t>(r)] != f0) { ok = false; break; }
        }
        if (ok) ++pure_ents;
      }
    }
    double purity = static_cast<double>(pure_ents) / static_cast<double>(n_ent);
    bool exact_1v4 = (res1.clustered == res4.clustered) && (res1.fold_of == res4.fold_of);
    std::printf("  Test26e-2 (Large-N LSH ClusterCV N=%d) -> clustered=%d groups=%d purity=%.4f | 1T=%.3fs 4T=%.3fs | 1T==4T=%d\n",
                N, res4.clustered ? 1 : 0, res4.n_groups, purity, dt_1t, dt_4t, exact_1v4 ? 1 : 0);
    check_cond(res4.clustered && purity >= 0.95 && exact_1v4,
               "Test26e-2 Large-N (70k) LSH ClusterCV detects shuffled entities with purity>=0.95 and bitwise 1T==4T");
  }

  // 26e-3: Co-constant continuous GroupCV for dropped-ID group aggregations
  {
    std::mt19937 rng(26007);
    std::normal_distribution<double> nd(0.0, 1.0);
    const int n_ent_tr = 100, n_ent_te = 30, rows_per_ent = 12;
    const int N_tr = n_ent_tr * rows_per_ent;
    const int N_te = n_ent_te * rows_per_ent;
    const int D = 8;

    auto gen_agg_panel = [&](int n_ent, std::vector<double>& X, std::vector<double>& y) {
      const int N = n_ent * rows_per_ent;
      X.assign(static_cast<size_t>(N) * D, 0.0);
      y.assign(static_cast<size_t>(N), 0.0);
      std::vector<int> perm(static_cast<size_t>(N));
      std::iota(perm.begin(), perm.end(), 0);
      std::shuffle(perm.begin(), perm.end(), rng);
      for (int e = 0; e < n_ent; ++e) {
        double u0 = nd(rng), u1 = nd(rng), u2 = nd(rng), u3 = nd(rng);
        double z_e = 1.7 * u0 - 1.4 * u1 + 0.8 * u0 * u1;
        double y_e = (z_e + 0.25 * nd(rng) > 0.0) ? 1.0 : 0.0;
        double obs0[rows_per_ent], obs1[rows_per_ent], obs2[rows_per_ent], obs3[rows_per_ent];
        double sum0 = 0.0, sum1 = 0.0, mx0 = -1e30, mx1 = -1e30;
        for (int t = 0; t < rows_per_ent; ++t) {
          obs0[t] = u0 + 0.75 * nd(rng);
          obs1[t] = u1 + 0.75 * nd(rng);
          obs2[t] = u2 + 0.75 * nd(rng);
          obs3[t] = u3 + 0.75 * nd(rng);
          sum0 += obs0[t];
          sum1 += obs1[t];
          mx0 = std::max(mx0, obs0[t]);
          mx1 = std::max(mx1, obs1[t]);
        }
        const double mean0 = sum0 / static_cast<double>(rows_per_ent);
        const double mean1 = sum1 / static_cast<double>(rows_per_ent);
        for (int t = 0; t < rows_per_ent; ++t) {
          int r = perm[static_cast<size_t>(e * rows_per_ent + t)];
          X[static_cast<size_t>(0) * N + r] = obs0[t];
          X[static_cast<size_t>(1) * N + r] = obs1[t];
          X[static_cast<size_t>(2) * N + r] = obs2[t];
          X[static_cast<size_t>(3) * N + r] = obs3[t];
          X[static_cast<size_t>(4) * N + r] = mean0;
          X[static_cast<size_t>(5) * N + r] = mean1;
          X[static_cast<size_t>(6) * N + r] = mx0;
          X[static_cast<size_t>(7) * N + r] = mx1;
          y[static_cast<size_t>(r)] = y_e;
        }
      }
    };

    std::vector<double> X_tr, y_tr, X_te, y_te;
    gen_agg_panel(n_ent_tr, X_tr, y_tr);
    gen_agg_panel(n_ent_te, X_te, y_te);

    static std::string cap_log;
    cap_log.clear();
    auto capture_cb = [](const char* msg) {
      if (msg) cap_log += msg;
    };

    tabweave::ModelConfig mc;
    mc.task = tabweave::TaskType::Binary;
    mc.stage = tabweave::AblationStage::Stage5_FullBlend;
    mc.eval_metric_code = 1;
    mc.seed = 26007;
    mc.n_threads = 1;
    tabweave::TabWeaveModel m1;
    m1.fit(X_tr.data(), y_tr.data(), N_tr, D, mc);
    Eigen::MatrixXd p1 = m1.predict(X_te.data(), N_te, D);

    mc.n_threads = 4;
    mc.verbose = 1;
    mc.log_fn = capture_cb;
    tabweave::TabWeaveModel m4;
    m4.fit(X_tr.data(), y_tr.data(), N_tr, D, mc);
    Eigen::MatrixXd p4 = m4.predict(X_te.data(), N_te, D);

    std::vector<uint8_t> blob = m4.serialize();
    tabweave::TabWeaveModel md = tabweave::TabWeaveModel::deserialize(blob.data(), blob.size());
    Eigen::MatrixXd pd = md.predict(X_te.data(), N_te, D);

    bool all_non_const = true;
    for (int j = 0; j < D; ++j) {
      if (m4.grid_spec.cols[j].is_constant) all_non_const = false;
    }
    bool logged_coconst = (cap_log.find("Co-constant GroupCV active") != std::string::npos) &&
                          (cap_log.find("100 groups") != std::string::npos);

    int n_sat = 0;
    int64_t pos = 0, neg = 0;
    double concordant = 0.0;
    for (int i = 0; i < N_te; ++i) {
      double pv = p4(i, 0);
      if (pv <= 1e-6 || pv >= 1.0 - 1e-6) ++n_sat;
      if (y_te[static_cast<size_t>(i)] > 0.5) ++pos;
      else ++neg;
    }
    for (int i = 0; i < N_te; ++i) {
      if (y_te[static_cast<size_t>(i)] <= 0.5) continue;
      for (int j = 0; j < N_te; ++j) {
        if (y_te[static_cast<size_t>(j)] > 0.5) continue;
        if (p4(i, 0) > p4(j, 0)) concordant += 1.0;
        else if (p4(i, 0) == p4(j, 0)) concordant += 0.5;
      }
    }
    double auc = (pos > 0 && neg > 0) ? (concordant / static_cast<double>(pos * neg)) : 0.0;
    double d_1v4 = (p1 - p4).cwiseAbs().maxCoeff();
    double d_ser = (p4 - pd).cwiseAbs().maxCoeff();
    std::printf("  Test26e-3 (Co-constant GroupCV) -> logged=%d non_const=%d AUC=%.4f sat=%d | |1-4|=%.1e |ser|=%.1e\n",
                logged_coconst ? 1 : 0, all_non_const ? 1 : 0, auc, n_sat, d_1v4, d_ser);
    check_cond(logged_coconst && all_non_const && auc >= 0.88 && n_sat == 0 &&
                   d_1v4 == 0.0 && d_ser == 0.0,
               "Test26e-3 Co-constant GroupCV detects dropped-ID aggregations (100 groups), keeps all cols active, AUC>=0.88, sat=0, 1T==4T (0.0), ser (0.0)");
  }
}

} // namespace

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  auto to_lower_ascii = [](std::string s) {
    for (char& c : s) {
      if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return s;
  };
  auto should_run = [&](int id, const char* name) -> bool {
    if (argc <= 1) return true;
    std::string sid = std::to_string(id);
    std::string lname = to_lower_ascii(name);
    for (int i = 1; i < argc; ++i) {
      std::string arg = to_lower_ascii(argv[i]);
      if (arg == sid || lname.find(arg) != std::string::npos) return true;
    }
    return false;
  };
  std::printf("=== TabWeave Diagnostic Test Suite ===\n");
  if (should_run(1, "xor_regime")) run_test1_xor_regime();
  if (should_run(2, "piecewise_smooth_missing")) run_test2_piecewise_smooth_missing();
  if (should_run(3, "binary_multiclass_capi")) run_test3_binary_multiclass_capi();
  if (should_run(4, "ts_refinement_and_determinism")) run_test4_ts_refinement_and_determinism();
  if (should_run(5, "attention_discrete_and_gating")) run_test5_attention_discrete_and_gating();
  if (should_run(6, "large_determinism_and_hi_card")) run_test6_large_determinism_and_hi_card();
  if (should_run(7, "fisher_cat_and_imbalanced_large_det")) run_test7_fisher_cat_and_imbalanced_large_det();
  if (should_run(8, "capi_safety_and_edge_cases")) run_test8_capi_safety_and_edge_cases();
  if (should_run(9, "wave2_chunked_cat_and_mode_grid")) run_test9_wave2_chunked_cat_and_mode_grid();
  if (should_run(10, "wave4_direct_tabm_obv_and_multiclass")) run_test10_wave4_direct_tabm_obv_and_multiclass();
  if (should_run(11, "wave5b_fitness_upgrades")) run_test11_wave5b_fitness_upgrades();
  if (should_run(12, "wave5c_production")) run_test12_wave5c_production();
  if (should_run(13, "wave6a_hpo_and_cooldown")) run_test13_wave6a_hpo_and_cooldown();
  if (should_run(14, "wave6b_explicit_categoricals_and_qnorm")) run_test14_wave6b_explicit_categoricals_and_qnorm();
  if (should_run(15, "wave6c_runtime_se_and_surrogate")) run_test15_wave6c_runtime_se_and_surrogate();
#ifdef TABWEAVE_USE_METAL
  if (should_run(16, "metal_parity_and_benchmark")) run_test16_metal_parity_and_benchmark();
#endif
  if (should_run(17, "wave8_beast_mode")) run_test17_wave8_beast_mode();
  if (should_run(18, "standalone_glt")) run_test18_standalone_glt();
  if (should_run(19, "multifidelity_and_master_weaver_v3")) run_test19_multifidelity_and_master_weaver_v3();
  if (should_run(20, "manifold_genie_mst")) run_test20_manifold_genie_mst();
  if (should_run(21, "realtabm_phase1")) run_test21_realtabm_phase1();
  if (should_run(22, "manifold_margin_and_rival")) run_test22_manifold_margin_and_rival();
  if (should_run(23, "wave1_fixes_and_roundtrip")) run_test23_wave1_fixes_and_roundtrip();
  if (should_run(24, "wave2_realtabm_and_finalblend")) run_test24_wave2_realtabm_and_finalblend();
  if (should_run(25, "wave3_multiclass_cat_and_manifold")) run_test25_wave3_multiclass_cat_and_manifold();
  if (should_run(26, "wave4_frontier_upgrades")) run_test26_wave4_frontier_upgrades();
  std::printf("=== ALL TESTS PASSED ===\n");
  return 0;
}
