#ifndef TABWEAVE_REGIME_TREES_HPP
#define TABWEAVE_REGIME_TREES_HPP

#include "math_primitives.hpp"
#include "quantized_grid.hpp"
#include <Eigen/Dense>
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define TABWEAVE_HAS_NEON 1
#endif

namespace tabweave {

struct RegimeTreeConfig {
  int max_depth = 5;
  int max_leaves = 18;
  int n_rounds = 95;
  int k_oob_folds = 5;
  double learning_rate = 0.075;
  double slope_lr = 0.055;
  double lambda_level = 3.0;
  double lambda_slope = 10.0;
  double min_child_hess = 3.0;
  double min_split_t2 = 1.25;      // scale-free split penalty
  double regime_alpha = 0.40;      // weight of slope-aware regime gain
  double colsample = 0.85;
  double subsample = 0.80;
  int max_subsample_rows = 0;      // <= 0 = uncapped (use full subsample fraction)
  bool enable_cat_splits = true;   // Fisher target-ordered subset splits on discrete columns
  bool enable_regime_gain = true;  // false for v0.2 plain trees, true for v0.3/v0.5 slope trees
  bool oblivious = false;          // false = adaptive leaf-wise tree, true = symmetric decision table
  bool allow_dual_stream = false;  // true in Step 2: combine residual & direct trees via OOB Newton
  bool use_ts_refinement = true;   // true: use TS-Refinement for classification OOB early stopping & blend selection
  double lr_decay_floor = 1.0;     // 1.0 = constant lr (Step 2); < 1.0 = cosine decay to floor * lr (Step 4)
  int fold_perm_seed = 0;          // 0 = sequential i % k_folds; nonzero = deterministic permuted folds
  int min_child_cnt = -1;          // <= 0 = scale-adaptive default
  bool compute_u_oob = true;       // false skips unused train_u_oob work
  bool compute_tree_std = true;    // false skips unused post-fit train_tree_std re-scoring
  int patience = 10;
  int verbose = 0;
  math::LogFn log_fn = nullptr;
  const char* log_label = "SlopeTrees";
};

struct RegimeNode {
  bool is_leaf = true;
  bool is_cat_split = false;
  int feature = -1;
  uint8_t bin_thr = 0;
  uint64_t cat_left_mask = 0ULL;
  bool missing_go_left = true;
  int left_child = -1;
  int right_child = -1;
  double delta_b = 0.0;
  double gain = 0.0;
  double delta_u[4] = {0.0, 0.0, 0.0, 0.0};
};

struct RegimeTree {
  bool oblivious = false;
  int depth = 0;
  int q_dim = 0;
  int fold_id = 0;
  int target_col = 0;

  std::vector<RegimeNode> nodes;

  std::vector<int> obv_feature;
  std::vector<uint8_t> obv_bin_thr;
  std::vector<bool> obv_miss_left;
  std::vector<double> obv_leaf_b;
  std::vector<double> obv_leaf_u; // flattened (n_leaves * q_dim)

  inline double predict_row(const EncodedGrid& grid, int row, const double* psi_row,
                            double* u_out, int q_out_cap) const noexcept {
    int N = grid.n_rows;
    if (oblivious) {
      if (obv_leaf_b.empty()) return 0.0;
      int leaf = 0;
      for (int d = 0; d < depth; ++d) {
        uint8_t b = grid.bins[static_cast<size_t>(obv_feature[d]) * static_cast<size_t>(N) + row];
        bool go_left = (b == kMissingBin) ? obv_miss_left[d] : (b <= obv_bin_thr[d]);
        leaf = (leaf << 1) | (go_left ? 0 : 1);
      }
      double val = obv_leaf_b[leaf];
      const double* lu = obv_leaf_u.data() + static_cast<size_t>(leaf) * static_cast<size_t>(q_dim);
      if (psi_row) {
        for (int m = 0; m < q_dim; ++m) val += lu[m] * psi_row[m];
      }
      if (u_out) {
        int q_use = std::min(q_dim, q_out_cap);
        for (int m = 0; m < q_use; ++m) u_out[m] += lu[m];
      }
      return val;
    }

    if (nodes.empty()) return 0.0;
    int nid = 0;
    while (!nodes[nid].is_leaf) {
      const RegimeNode& nd = nodes[nid];
      uint8_t b = grid.bins[static_cast<size_t>(nd.feature) * static_cast<size_t>(N) + row];
      bool go_left;
      if (b == kMissingBin) {
        go_left = nd.missing_go_left;
      } else if (nd.is_cat_split) {
        go_left = (b < 64) ? (((nd.cat_left_mask >> b) & 1ULL) != 0ULL) : false;
      } else {
        go_left = (b <= nd.bin_thr);
      }
      nid = go_left ? nd.left_child : nd.right_child;
    }
    const RegimeNode& leaf = nodes[nid];
    double val = leaf.delta_b;
    if (psi_row) {
      for (int m = 0; m < q_dim; ++m) val += leaf.delta_u[m] * psi_row[m];
    }
    if (u_out) {
      int q_use = std::min(q_dim, q_out_cap);
      for (int m = 0; m < q_use; ++m) u_out[m] += leaf.delta_u[m];
    }
    return val;
  }
};

struct ForestFitResult {
  Eigen::MatrixXd train_oob_eta;   // N x out_dim (true cross-fitted OOB prediction)
  Eigen::MatrixXd train_u_oob;     // N x q_dim (OOB slope vectors)
  Eigen::VectorXd train_tree_std;  // N (inter-fold std of tree predictions)
  int best_rounds = 0;
  double best_oob_loss = 0.0;
};

class RegimeForest {
public:
  static constexpr int kMaxQ = 4;

  TaskType task = TaskType::Regression;
  int out_dim = 1;
  int q_dim = 0;
  int k_folds = 5;
  double y_mean = 0.0;
  double y_std = 1.0;
  std::vector<double> prior_logits;
  RegimeTreeConfig cfg;

  // Stream A (residual on SmoothBase) and optional Stream B (direct from target prior)
  std::vector<RegimeTree> trees_A;
  std::vector<RegimeTree> trees_B;
  bool dual_stream_active = false;
  double w_base = 1.0;
  double w_A = 1.0;
  double w_B = 0.0;
  double w_bias = 0.0;

  double eval_oob_loss(int N, const double* eta, const double* y_w,
                       math::TSRefContext* ctx = nullptr, double* inout_beta = nullptr,
                       double* out_raw_loss = nullptr) const {
    if (cfg.use_ts_refinement && task != TaskType::Regression) {
      return math::compute_ts_refinement(task, N, out_dim, eta, y_w, 1.0, nullptr, ctx, inout_beta, out_raw_loss);
    }
    double rl = math::compute_task_loss_from_eta(task, N, out_dim, eta, y_w);
    if (out_raw_loss) *out_raw_loss = rl;
    return rl;
  }

  ForestFitResult fit(DualFeatureGrid& feature_grid, const EncodedGrid& grid,
                      const double* y_raw, const Eigen::MatrixXd& base_eta_raw,
                      const Eigen::MatrixXd* psi_mat, TaskType task_type,
                      int num_classes, const RegimeTreeConfig& config, int seed = 42) {
    task = task_type;
    cfg = config;
    cfg.max_leaves = std::max(2, cfg.max_leaves);
    cfg.patience = std::max(1, cfg.patience);
    out_dim = (task == TaskType::Multiclass) ? std::max(2, num_classes) : 1;
    q_dim = (cfg.enable_regime_gain && psi_mat != nullptr)
                ? std::min(kMaxQ, static_cast<int>(psi_mat->cols()))
                : 0;
    int N = grid.n_rows;
    int D = grid.n_cols;
    k_folds = std::clamp(cfg.k_oob_folds, 2, std::max(2, std::min(5, N / 4)));
    y_mean = 0.0;
    y_std = 1.0;
    prior_logits.assign(out_dim, 0.0);
    trees_A.clear();
    trees_B.clear();
    dual_stream_active = false;
    w_base = 1.0;
    w_A = 1.0;
    w_B = 0.0;
    w_bias = 0.0;

    ForestFitResult res;
    res.train_oob_eta = base_eta_raw;
    res.train_u_oob = Eigen::MatrixXd::Zero(N, std::max(1, q_dim));
    res.train_tree_std = Eigen::VectorXd::Zero(N);
    if (N < 12 || D <= 0 || cfg.n_rounds <= 0) return res;

    // Normalize regression target and build prior baseline
    std::vector<double> y_work(N, 0.0);
    Eigen::MatrixXd base_work = base_eta_raw;
    prior_logits.assign(out_dim, 0.0);

    if (task == TaskType::Regression) {
      double s = 0.0;
      for (int i = 0; i < N; ++i) s += y_raw[i];
      y_mean = s / static_cast<double>(N);
      double ss = 0.0;
      for (int i = 0; i < N; ++i) {
        double d = y_raw[i] - y_mean;
        ss += d * d;
      }
      y_std = (N > 1) ? std::sqrt(ss / static_cast<double>(N - 1)) : 1.0;
      if (!std::isfinite(y_std) || y_std < 1e-8) y_std = 1.0;
      for (int i = 0; i < N; ++i) {
        y_work[i] = (y_raw[i] - y_mean) / y_std;
        base_work(i, 0) = (base_eta_raw(i, 0) - y_mean) / y_std;
      }
      prior_logits[0] = 0.0;
    } else if (task == TaskType::Binary) {
      y_mean = 0.0;
      y_std = 1.0;
      double pos = 0.0;
      for (int i = 0; i < N; ++i) {
        y_work[i] = (y_raw[i] > 0.5) ? 1.0 : 0.0;
        pos += y_work[i];
      }
      double p0 = std::clamp((pos + 1.0) / (static_cast<double>(N) + 2.0), 1e-4, 1.0 - 1e-4);
      prior_logits[0] = std::log(p0 / (1.0 - p0));
    } else {
      y_mean = 0.0;
      y_std = 1.0;
      std::vector<double> counts(out_dim, 1.0);
      for (int i = 0; i < N; ++i) {
        int c = std::clamp(static_cast<int>(std::llround(y_raw[i])), 0, out_dim - 1);
        y_work[i] = static_cast<double>(c);
        counts[c] += 1.0;
      }
      double tot = static_cast<double>(N) + static_cast<double>(out_dim);
      double mean_l = 0.0;
      for (int c = 0; c < out_dim; ++c) {
        prior_logits[c] = std::log(counts[c] / tot);
        mean_l += prior_logits[c];
      }
      mean_l /= static_cast<double>(out_dim);
      for (int c = 0; c < out_dim; ++c) prior_logits[c] -= mean_l;
    }

    Eigen::MatrixXd prior_work(N, out_dim);
    for (int c = 0; c < out_dim; ++c) prior_work.col(c).setConstant(prior_logits[c]);

    if (!cfg.allow_dual_stream) {
      std::vector<const Eigen::MatrixXd*> bases = {&base_work};
      std::vector<int> seeds = {seed + (cfg.oblivious ? 733 : 313)};
      std::vector<std::vector<RegimeTree>*> tree_ptrs = {&trees_A};
      std::vector<const char*> stream_names = {"Residual"};
      std::vector<StreamOut> outs = fit_streams(feature_grid, grid, y_work, bases, seeds, psi_mat, tree_ptrs, stream_names);
      StreamOut& out_A = outs[0];
      commit_knots(feature_grid, out_A.retained_knots, 1.0);

      res.best_rounds = out_A.best_rounds;
      res.best_oob_loss = out_A.best_oob_loss;
      res.train_u_oob = std::move(out_A.u_oob);
      res.train_tree_std = std::move(out_A.tree_std);
      if (task == TaskType::Regression) {
        res.train_oob_eta.resize(N, 1);
        for (int i = 0; i < N; ++i) res.train_oob_eta(i, 0) = out_A.oob_eta_work(i, 0) * y_std + y_mean;
      } else {
        res.train_oob_eta = std::move(out_A.oob_eta_work);
      }
      return res;
    }

    // Dual-Stream Lockstep: Residual trees on SmoothBase + Direct trees from target prior
    dual_stream_active = true;
    std::vector<const Eigen::MatrixXd*> bases = {&base_work, &prior_work};
    std::vector<int> seeds = {seed + (cfg.oblivious ? 733 : 313), seed + 1999};
    std::vector<std::vector<RegimeTree>*> tree_ptrs = {&trees_A, &trees_B};
    std::vector<const char*> stream_names = {"Residual", "Direct"};
    std::vector<StreamOut> outs = fit_streams(feature_grid, grid, y_work, bases, seeds, psi_mat, tree_ptrs, stream_names);
    StreamOut& out_A = outs[0];
    StreamOut& out_B = outs[1];

    Eigen::MatrixXd delta_A = out_A.oob_eta_work - base_work;
    Eigen::MatrixXd delta_B = out_B.oob_eta_work - prior_work;
    Eigen::MatrixXd delta_base = base_work - prior_work;

    // 5-fold CV blend selector over (w_base, w_A, w_B)
    Eigen::MatrixXd dual_oob_work;
    resolve_dual_weights(N, y_work, prior_work, delta_base, delta_A, delta_B, &dual_oob_work);

    commit_knots(feature_grid, out_A.retained_knots, w_A);
    commit_knots(feature_grid, out_B.retained_knots, w_B);

    res.best_rounds = std::max(out_A.best_rounds, out_B.best_rounds);
    res.best_oob_loss = eval_oob_loss(N, dual_oob_work.data(), y_work.data());
    double sum_w = std::max(1e-6, w_A + w_B);
    res.train_u_oob = (w_A * out_A.u_oob + w_B * out_B.u_oob) / sum_w;
    res.train_tree_std = w_A * out_A.tree_std + w_B * out_B.tree_std;

    if (task == TaskType::Regression) {
      res.train_oob_eta.resize(N, 1);
      for (int i = 0; i < N; ++i) res.train_oob_eta(i, 0) = dual_oob_work(i, 0) * y_std + y_mean;
    } else {
      res.train_oob_eta = std::move(dual_oob_work);
    }
    return res;
  }

  // Predict delta relative to anchor_eta_opt (if dual_stream_active, adjusts base weight seamlessly)
  void predict_delta(const EncodedGrid& grid, const Eigen::MatrixXd* psi_mat,
                     Eigen::MatrixXd& delta_eta_out,
                     Eigen::MatrixXd* u_pool_out = nullptr,
                     Eigen::VectorXd* tree_std_out = nullptr,
                     const Eigen::MatrixXd* anchor_eta_opt = nullptr) const {
    int N = grid.n_rows;
    delta_eta_out = Eigen::MatrixXd::Zero(N, out_dim);
    if (u_pool_out) *u_pool_out = Eigen::MatrixXd::Zero(N, std::max(1, q_dim));
    if (tree_std_out) *tree_std_out = Eigen::VectorXd::Zero(N);
    if (N <= 0) return;

    Eigen::MatrixXd d_A, u_A;
    Eigen::VectorXd s_A;
    eval_stream_trees(trees_A, grid, psi_mat, d_A, u_pool_out ? &u_A : nullptr, tree_std_out ? &s_A : nullptr);

    if (!dual_stream_active) {
      delta_eta_out = std::move(d_A);
      if (u_pool_out) *u_pool_out = std::move(u_A);
      if (tree_std_out) *tree_std_out = std::move(s_A);
      return;
    }

    Eigen::MatrixXd d_B, u_B;
    Eigen::VectorXd s_B;
    eval_stream_trees(trees_B, grid, psi_mat, d_B, u_pool_out ? &u_B : nullptr, tree_std_out ? &s_B : nullptr);

    delta_eta_out = w_A * d_A + w_B * d_B;
    if (anchor_eta_opt != nullptr && std::abs(w_base - 1.0) > 1e-9) {
      for (int c = 0; c < out_dim; ++c) {
        double pr = (task == TaskType::Regression) ? y_mean : prior_logits[c];
        for (int i = 0; i < N; ++i) {
          delta_eta_out(i, c) += (w_base - 1.0) * ((*anchor_eta_opt)(i, c) - pr);
        }
      }
    }
    if (task == TaskType::Regression) {
      delta_eta_out.array() += w_bias * y_std;
    } else if (task == TaskType::Binary) {
      delta_eta_out.array() += w_bias;
    }

    if (u_pool_out) {
      double sum_w = std::max(1e-6, w_A + w_B);
      *u_pool_out = (w_A * u_A + w_B * u_B) / sum_w;
    }
    if (tree_std_out) {
      *tree_std_out = w_A * s_A + w_B * s_B;
    }
  }

private:
  struct BinAcc {
    double G = 0.0;
    double H = 0.0;
    int count = 0;
    double W[kMaxQ] = {0.0};
    double S[kMaxQ] = {0.0};
    double Q[kMaxQ] = {0.0};

    void reset(int q) {
      G = 0.0;
      H = 0.0;
      count = 0;
      for (int m = 0; m < q; ++m) { W[m] = 0.0; S[m] = 0.0; Q[m] = 0.0; }
    }
    void add_from(const BinAcc& o, int q) {
      G += o.G;
      H += o.H;
      count += o.count;
      for (int m = 0; m < q; ++m) { W[m] += o.W[m]; S[m] += o.S[m]; Q[m] += o.Q[m]; }
    }
    void sub_from(const BinAcc& parent, const BinAcc& other, int q) {
      count = std::max(0, parent.count - other.count);
      if (count <= 0) {
        G = 0.0;
        H = 0.0;
        for (int m = 0; m < q; ++m) {
          W[m] = 0.0;
          S[m] = 0.0;
          Q[m] = 0.0;
        }
        return;
      }
      G = parent.G - other.G;
      H = std::max(0.0, parent.H - other.H);
      for (int m = 0; m < q; ++m) {
        W[m] = parent.W[m] - other.W[m];
        S[m] = parent.S[m] - other.S[m];
        Q[m] = std::max(0.0, parent.Q[m] - other.Q[m]);
      }
    }
  };

  struct SplitEval {
    bool valid = false;
    bool is_cat_split = false;
    int feature = -1;
    uint8_t bin_thr = 0;
    uint64_t cat_left_mask = 0ULL;
    bool missing_go_left = true;
    double gain = 0.0;
  };

  struct ColHistLayout {
    std::vector<int> col_nb;
    std::vector<size_t> col_off;
    size_t total_slots = 0;

    void build(const DualFeatureGrid& feature_grid, const std::vector<int>& cols) {
      const int n_c = static_cast<int>(cols.size());
      col_nb.resize(n_c);
      col_off.resize(n_c);
      size_t off = 0;
      for (int ci = 0; ci < n_c; ++ci) {
        int nb = std::min(feature_grid.cols[cols[ci]].n_bins, 254);
        col_nb[ci] = nb;
        col_off[ci] = off;
        off += static_cast<size_t>(nb) + 1u;
      }
      total_slots = off;
    }
  };

  struct NodePrior {
    double b_hat = 0.0;
    double u_hat[kMaxQ] = {0.0};
  };

  struct LocalKnot {
    int col;
    uint8_t bin;
    double gain;
    bool is_cat;
  };

  struct StreamOut {
    Eigen::MatrixXd oob_eta_work;
    Eigen::MatrixXd u_oob;
    Eigen::VectorXd tree_std;
    std::vector<LocalKnot> retained_knots;
    int best_rounds = 0;
    double best_oob_loss = 0.0;
  };

  static void commit_knots(DualFeatureGrid& feature_grid, const std::vector<LocalKnot>& knots, double weight) {
    if (!(weight > 0.0)) return;
    for (const auto& kn : knots) {
      if (kn.is_cat) {
        feature_grid.mark_feature_gain(kn.col, weight * kn.gain);
      } else {
        feature_grid.mark_split_knot(kn.col, kn.bin, weight * kn.gain);
      }
    }
  }

  void eval_stream_trees(const std::vector<RegimeTree>& trees, const EncodedGrid& grid,
                         const Eigen::MatrixXd* psi_mat,
                         Eigen::MatrixXd& delta_eta_out,
                         Eigen::MatrixXd* u_pool_out,
                         Eigen::VectorXd* tree_std_out) const {
    int N = grid.n_rows;
    delta_eta_out = Eigen::MatrixXd::Zero(N, out_dim);
    if (u_pool_out) *u_pool_out = Eigen::MatrixXd::Zero(N, std::max(1, q_dim));
    if (tree_std_out) *tree_std_out = Eigen::VectorXd::Zero(N);
    if (N <= 0 || trees.empty()) return;

    double fold_scale = 1.0 / static_cast<double>(std::max(1, k_folds));
    double val_scale = (task == TaskType::Regression) ? (y_std * fold_scale) : fold_scale;
    constexpr int kMaxStdFolds = 8;
    std::vector<int> tree_bucket;
    std::vector<int> fold_cnt;
    std::vector<std::array<int, 4>> fold_b_cnt;
    if (tree_std_out) {
      tree_bucket.assign(trees.size(), 0);
      fold_cnt.assign(k_folds, 0);
      fold_b_cnt.assign(k_folds, std::array<int, 4>{0, 0, 0, 0});
      for (size_t ti = 0; ti < trees.size(); ++ti) {
        if (trees[ti].target_col == 0) {
          int f = std::clamp(trees[ti].fold_id, 0, k_folds - 1);
          int b = fold_cnt[f] % 4;
          tree_bucket[ti] = b;
          fold_cnt[f]++;
          fold_b_cnt[f][b]++;
        }
      }
    }

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (N >= 256)
#endif
    for (int i = 0; i < N; ++i) {
      double psi_tmp[kMaxQ] = {0.0};
      const double* psi_r = nullptr;
      if (q_dim > 0 && psi_mat) {
        for (int m = 0; m < q_dim; ++m) psi_tmp[m] = (*psi_mat)(i, m);
        psi_r = psi_tmp;
      }
      double u_acc[kMaxQ] = {0.0};
      double b_preds[kMaxStdFolds][4] = {{0.0}};
      for (size_t ti = 0; ti < trees.size(); ++ti) {
        const auto& tr = trees[ti];
        double dval = tr.predict_row(grid, i, psi_r, (tr.target_col == 0) ? u_acc : nullptr, q_dim);
        delta_eta_out(i, tr.target_col) += dval * val_scale;
        if (tr.target_col == 0 && tree_std_out) {
          int f = std::clamp(tr.fold_id, 0, k_folds - 1);
          if (f < kMaxStdFolds) {
            b_preds[f][tree_bucket[ti]] += dval;
          }
        }
      }
      if (u_pool_out && q_dim > 0) {
        for (int m = 0; m < q_dim; ++m) (*u_pool_out)(i, m) = u_acc[m] * fold_scale;
      }
      if (tree_std_out) {
        double sd_sum = 0.0;
        int n_sd_folds = 0;
        for (int f = 0; f < k_folds && f < kMaxStdFolds; ++f) {
          if (fold_cnt[f] < 2) continue;
          double est[4];
          int nb = 0;
          for (int b = 0; b < 4; ++b) {
            if (fold_b_cnt[f][b] > 0) {
              est[nb++] = b_preds[f][b] * (static_cast<double>(fold_cnt[f]) / static_cast<double>(fold_b_cnt[f][b]));
            }
          }
          if (nb >= 2) {
            double mean_b = 0.0;
            for (int b = 0; b < nb; ++b) mean_b += est[b];
            mean_b /= static_cast<double>(nb);
            double ss = 0.0;
            for (int b = 0; b < nb; ++b) {
              double d = est[b] - mean_b;
              ss += d * d;
            }
            sd_sum += std::sqrt(ss / static_cast<double>(nb));
            n_sd_folds++;
          }
        }
        (*tree_std_out)(i) = (n_sd_folds > 0) ? (sd_sum / static_cast<double>(n_sd_folds)) : 0.0;
      }
    }
  }

  std::vector<StreamOut> fit_streams(DualFeatureGrid& feature_grid, const EncodedGrid& grid,
                                     const std::vector<double>& y_work,
                                     const std::vector<const Eigen::MatrixXd*>& bases,
                                     const std::vector<int>& seeds,
                                     const Eigen::MatrixXd* psi_mat,
                                     const std::vector<std::vector<RegimeTree>*>& out_trees_ptrs,
                                     const std::vector<const char*>& stream_names) {
    const int n_streams = static_cast<int>(bases.size());
    const int N = grid.n_rows;
    const int D = grid.n_cols;

    std::vector<int> row_fold(N);
    if (cfg.fold_perm_seed != 0) {
      std::vector<int> fperm(N);
      std::iota(fperm.begin(), fperm.end(), 0);
      std::mt19937 frng(static_cast<uint32_t>(cfg.fold_perm_seed));
      std::shuffle(fperm.begin(), fperm.end(), frng);
      for (int i = 0; i < N; ++i) row_fold[fperm[i]] = i % k_folds;
    } else {
      for (int i = 0; i < N; ++i) row_fold[i] = i % k_folds;
    }
    std::vector<std::vector<int>> train_rows_fold(k_folds);
    for (int i = 0; i < N; ++i) {
      int rf = row_fold[i];
      for (int f = 0; f < k_folds; ++f) {
        if (f != rf) train_rows_fold[f].push_back(i);
      }
    }

    int eff_max_depth = cfg.max_depth;
    int eff_max_leaves = cfg.max_leaves;
    int min_child_cnt = (cfg.min_child_cnt > 0)
                            ? cfg.min_child_cnt
                            : ((N < 600) ? 4 : ((N >= 100000) ? 20 : 6));
    if (N < 450) {
      eff_max_depth = std::min(eff_max_depth, 3);
      eff_max_leaves = std::min(eff_max_leaves, 8);
    } else if (N < 1200) {
      eff_max_depth = std::min(eff_max_depth, 4);
      eff_max_leaves = std::min(eff_max_leaves, 14);
    }

    math::TSRefContext ts_ctx;
    if (cfg.use_ts_refinement && task != TaskType::Regression) {
      ts_ctx.init(task, N, out_dim, y_work.data(), 1.0);
    }

    struct StreamState {
      bool active = true;
      std::mt19937 rng;
      std::vector<Eigen::MatrixXd> eta_fold;
      Eigen::MatrixXd u_oob;
      Eigen::MatrixXd oob_eta_work;
      double best_loss = 0.0;
      double best_raw_loss = 0.0;
      double prev_ts_beta = 1.0;
      int best_round = 0;
      size_t best_tree_count = 0;
      size_t best_knot_count = 0;
      std::vector<LocalKnot> all_knots;
      Eigen::MatrixXd best_oob_work;
      Eigen::MatrixXd best_u_oob;
      int stale_rounds = 0;
      std::vector<int> col_cand;
      std::vector<std::vector<int>> fold_pool;
      std::vector<std::vector<int>> fold_sub_idx;
      std::vector<Eigen::MatrixXd> grad_sub;
      std::vector<Eigen::MatrixXd> hes_sub;
    };

    std::vector<StreamState> S(n_streams);
    for (int s = 0; s < n_streams; ++s) {
      out_trees_ptrs[s]->clear();
      S[s].active = true;
      S[s].rng.seed(static_cast<uint32_t>(seeds[s]));
      S[s].eta_fold.assign(k_folds, *bases[s]);
      S[s].u_oob = Eigen::MatrixXd::Zero(N, std::max(1, q_dim));
      S[s].oob_eta_work = *bases[s];
      S[s].prev_ts_beta = 1.0;
      S[s].best_loss = eval_oob_loss(N, S[s].oob_eta_work.data(), y_work.data(),
                                     &ts_ctx, &S[s].prev_ts_beta, &S[s].best_raw_loss);
      S[s].best_oob_work = S[s].oob_eta_work;
      S[s].best_u_oob = S[s].u_oob;
      S[s].fold_pool = train_rows_fold;
      S[s].fold_sub_idx.resize(k_folds);
      S[s].grad_sub.resize(k_folds);
      S[s].hes_sub.resize(k_folds);
    }

    auto to_raw_metric = [&](double l) -> double {
      return (task == TaskType::Regression) ? (std::sqrt(std::max(0.0, 2.0 * l)) * y_std) : l;
    };
    const bool use_ts = (cfg.use_ts_refinement && task != TaskType::Regression);
    const char* metric_lbl = math::loss_metric_name(task, use_ts);

    struct TreeWork { int s; int f; int c; int take; };
    const bool has_row_cap = (cfg.max_subsample_rows > 0);
    const int cap_sub = has_row_cap ? std::max(16, cfg.max_subsample_rows) : std::numeric_limits<int>::max();

    for (int rnd = 0; rnd < cfg.n_rounds; ++rnd) {
      double round_lr_scale = 1.0;
      if (cfg.lr_decay_floor < 0.999 && cfg.n_rounds > 1) {
        double prog = static_cast<double>(rnd) / static_cast<double>(cfg.n_rounds - 1);
        round_lr_scale = cfg.lr_decay_floor + (1.0 - cfg.lr_decay_floor) * 0.5 * (1.0 + std::cos(math::kPi * prog));
      }
      bool any_active = false;
      std::vector<TreeWork> gh_jobs;
      std::vector<TreeWork> tree_jobs;

      for (int s = 0; s < n_streams; ++s) {
        if (!S[s].active) continue;
        any_active = true;

        S[s].col_cand.clear();
        int m_try = std::max(1, static_cast<int>(std::ceil(cfg.colsample * D)));
        std::vector<int> all_cols(D);
        std::iota(all_cols.begin(), all_cols.end(), 0);
        if (m_try < D) {
          std::shuffle(all_cols.begin(), all_cols.end(), S[s].rng);
          S[s].col_cand.assign(all_cols.begin(), all_cols.begin() + m_try);
        } else {
          S[s].col_cand = std::move(all_cols);
        }

        for (int f = 0; f < k_folds; ++f) {
          const auto& pool = S[s].fold_pool[f];
          const int pool_n = static_cast<int>(pool.size());
          int take = pool_n;
          if ((cfg.subsample < 0.999 && pool_n > 32) || (has_row_cap && pool_n > cap_sub)) {
            take = std::max(16, static_cast<int>(std::ceil(cfg.subsample * pool_n)));
            take = std::min({take, cap_sub, pool_n});
          }
          if (pool_n > 0 && take > 0) {
            gh_jobs.push_back(TreeWork{s, f, 0, take});
            for (int c = 0; c < out_dim; ++c) {
              tree_jobs.push_back(TreeWork{s, f, c, take});
            }
          } else {
            S[s].fold_sub_idx[f].clear();
          }
        }
      }
      if (!any_active) break;

      const int n_gh = static_cast<int>(gh_jobs.size());
      int max_sub_rows = 0;
      for (int gi = 0; gi < n_gh; ++gi) {
        if (gh_jobs[gi].take > max_sub_rows) max_sub_rows = gh_jobs[gi].take;
      }
      const int n_jobs = static_cast<int>(tree_jobs.size());
      const bool parallel_within_tree = (n_jobs < 6 && max_sub_rows >= 32768);

      // Parallel Floyd O(min(take, drop)) bitset subsampling (sorted ascending with zero std::sort!)
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) if (n_gh >= 2 && N >= 200)
#endif
      for (int gi = 0; gi < n_gh; ++gi) {
        int s = gh_jobs[gi].s;
        int f = gh_jobs[gi].f;
        int take = gh_jobs[gi].take;
        const auto& pool = S[s].fold_pool[f];
        const int pool_n = static_cast<int>(pool.size());
        auto& sub_idx = S[s].fold_sub_idx[f];
        if (take >= pool_n) {
          sub_idx = pool;
        } else {
          sub_idx.resize(take);
          const int drop = pool_n - take;
          const bool sample_drop = (drop < take);
          const int k_pick = sample_drop ? drop : take;
          const int n_words = (pool_n + 63) >> 6;
          std::vector<uint64_t> bits(n_words, 0ULL);
          uint64_t rng_st = math::splitmix64(
              (static_cast<uint64_t>(static_cast<uint32_t>(seeds[s])) << 32) ^
              (static_cast<uint64_t>(rnd) << 8) ^ static_cast<uint64_t>(f) ^ 0x9e3779b97f4a7c15ULL);
          for (int j = pool_n - k_pick; j < pool_n; ++j) {
            rng_st = math::splitmix64(rng_st);
            uint32_t pos = math::lemire_range(rng_st, static_cast<uint32_t>(j + 1));
            int pick = ((bits[pos >> 6] >> (pos & 63)) & 1ULL) ? j : static_cast<int>(pos);
            bits[pick >> 6] |= (1ULL << (pick & 63));
          }
          int out_k = 0;
          if (sample_drop) {
            for (int wi = 0; wi < n_words; ++wi) {
              int base_i = wi << 6;
              int rem = std::min(64, pool_n - base_i);
              uint64_t valid_mask = (rem == 64) ? ~0ULL : ((1ULL << rem) - 1ULL);
              uint64_t w = (~bits[wi]) & valid_mask;
              while (w != 0ULL) {
                int bit = std::countr_zero(w);
                sub_idx[out_k++] = pool[base_i + bit];
                w &= (w - 1ULL);
              }
            }
          } else {
            for (int wi = 0; wi < n_words; ++wi) {
              int base_i = wi << 6;
              uint64_t w = bits[wi];
              while (w != 0ULL) {
                int bit = std::countr_zero(w);
                sub_idx[out_k++] = pool[base_i + bit];
                w &= (w - 1ULL);
              }
            }
          }
        }
        S[s].grad_sub[f].resize(take, out_dim);
        S[s].hes_sub[f].resize(take, out_dim);
      }

      // Chunk-parallel vectorized gradient/hessian pass saturating all threads
      constexpr int kGhChunk = 4096;
      std::vector<std::pair<int, int>> gh_chunks;
      for (int gi = 0; gi < n_gh; ++gi) {
        int m = gh_jobs[gi].take;
        for (int off = 0; off < m; off += kGhChunk) {
          gh_chunks.emplace_back(gi, off);
        }
      }
      const int n_gh_chunks = static_cast<int>(gh_chunks.size());
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) if (n_gh_chunks >= 2 && N >= 512)
#endif
      for (int ci_gh = 0; ci_gh < n_gh_chunks; ++ci_gh) {
        int gi = gh_chunks[ci_gh].first;
        int off = gh_chunks[ci_gh].second;
        int s = gh_jobs[gi].s;
        int f = gh_jobs[gi].f;
        int m = gh_jobs[gi].take;
        math::compute_gradients_hessians_indexed_range(
            task, N, out_dim, S[s].fold_sub_idx[f], off, std::min(m, off + kGhChunk),
            S[s].eta_fold[f].data(), y_work.data(),
            S[s].grad_sub[f].data(), S[s].hes_sub[f].data());
      }

      std::vector<RegimeTree> job_trees(n_jobs);
      std::vector<std::vector<LocalKnot>> job_knots(n_jobs);

      // Phase 1: Fit trees (within-tree OpenMP on huge tables, cross-tree OpenMP on small/medium)
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) if (!parallel_within_tree && n_jobs >= 2 && N >= 200)
#endif
      for (int ji = 0; ji < n_jobs; ++ji) {
        int s = tree_jobs[ji].s;
        int f = tree_jobs[ji].f;
        int c = tree_jobs[ji].c;
        const auto& sub_idx = S[s].fold_sub_idx[f];
        const double* gc = S[s].grad_sub[f].col(c).data();
        const double* hc = S[s].hes_sub[f].col(c).data();

        RegimeTree& tree = job_trees[ji];
        tree.oblivious = cfg.oblivious;
        tree.q_dim = q_dim;
        tree.fold_id = f;
        tree.target_col = c;

        std::vector<SplitKnot> raw_knots;
        if (cfg.oblivious) {
          fit_oblivious_tree(feature_grid, grid, sub_idx, S[s].col_cand, gc, hc, psi_mat,
                             eff_max_depth, min_child_cnt, tree, raw_knots, round_lr_scale,
                             parallel_within_tree);
        } else {
          fit_adaptive_tree(feature_grid, grid, sub_idx, S[s].col_cand, gc, hc, psi_mat,
                            eff_max_depth, eff_max_leaves, min_child_cnt, tree, raw_knots, round_lr_scale,
                            parallel_within_tree);
        }
        job_knots[ji].reserve(raw_knots.size());
        for (const auto& kn : raw_knots) {
          job_knots[ji].push_back(LocalKnot{kn.col, kn.bin, kn.gain_score, kn.is_cat});
        }
      }

      // Phase 2: Score all fitted trees across row chunks to saturate all CPU cores
      constexpr int kPredChunk = 4096;
      const int n_chunks = std::max(1, (N + kPredChunk - 1) / kPredChunk);
      const int n_pred_tasks = n_jobs * n_chunks;
      const bool use_psi_pred = (q_dim > 0 && psi_mat != nullptr);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 2) if (n_pred_tasks >= 2 && N >= 200)
#endif
      for (int pt = 0; pt < n_pred_tasks; ++pt) {
        int ji = pt / n_chunks;
        int ch = pt % n_chunks;
        int i0 = ch * kPredChunk;
        int i1 = std::min(N, i0 + kPredChunk);
        int s = tree_jobs[ji].s;
        int f = tree_jobs[ji].f;
        int c = tree_jobs[ji].c;
        const RegimeTree& tree = job_trees[ji];
        double* eta_c = S[s].eta_fold[f].col(c).data();
        double* oob_c = S[s].oob_eta_work.col(c).data();

        if (use_psi_pred) {
          double psi_tmp[kMaxQ];
          double u_tmp[kMaxQ];
          const bool track_u = (c == 0);
          for (int i = i0; i < i1; ++i) {
            for (int m = 0; m < q_dim; ++m) psi_tmp[m] = (*psi_mat)(i, m);
            if (row_fold[i] == f) {
              if (track_u) {
                for (int m = 0; m < q_dim; ++m) u_tmp[m] = 0.0;
                double dval = tree.predict_row(grid, i, psi_tmp, u_tmp, q_dim);
                eta_c[i] += dval;
                oob_c[i] += dval;
                for (int m = 0; m < q_dim; ++m) S[s].u_oob(i, m) += u_tmp[m];
              } else {
                double dval = tree.predict_row(grid, i, psi_tmp, nullptr, q_dim);
                eta_c[i] += dval;
                oob_c[i] += dval;
              }
            } else {
              double dval = tree.predict_row(grid, i, psi_tmp, nullptr, q_dim);
              eta_c[i] += dval;
            }
          }
        } else {
          for (int i = i0; i < i1; ++i) {
            double dval = tree.predict_row(grid, i, nullptr, nullptr, 0);
            eta_c[i] += dval;
            if (row_fold[i] == f) {
              oob_c[i] += dval;
            }
          }
        }
      }

      for (int ji = 0; ji < n_jobs; ++ji) {
        int s = tree_jobs[ji].s;
        for (const auto& kn : job_knots[ji]) {
          S[s].all_knots.push_back(kn);
        }
        out_trees_ptrs[s]->push_back(std::move(job_trees[ji]));
      }

      for (int s = 0; s < n_streams; ++s) {
        if (!S[s].active) continue;
        double raw_loss = 0.0;
        double oob_loss = eval_oob_loss(N, S[s].oob_eta_work.data(), y_work.data(),
                                        &ts_ctx, &S[s].prev_ts_beta, &raw_loss);
        double eval_eps = std::max(1e-12, 1e-6 * std::abs(S[s].best_loss));
        bool improved = std::isfinite(oob_loss) && (oob_loss < S[s].best_loss - eval_eps);
        if (improved) {
          S[s].best_loss = oob_loss;
          S[s].best_raw_loss = raw_loss;
          S[s].best_round = rnd + 1;
          S[s].best_tree_count = out_trees_ptrs[s]->size();
          S[s].best_knot_count = S[s].all_knots.size();
          S[s].best_oob_work = S[s].oob_eta_work;
          S[s].best_u_oob = S[s].u_oob;
          S[s].stale_rounds = 0;
        } else {
          S[s].stale_rounds++;
        }

        const char* s_lbl = (s < static_cast<int>(stream_names.size())) ? stream_names[s] : "Residual";
        int cur_rnd = rnd + 1;
        bool log_now = (cfg.verbose >= 3 && (cur_rnd == 1 || cur_rnd % 10 == 0 || cur_rnd == cfg.n_rounds)) ||
                       (cfg.verbose == 2 && (cur_rnd % 25 == 0 || cur_rnd == cfg.n_rounds));
        if (log_now) {
          math::log_line(cfg.log_fn, "      [%s | %s] Round %3d/%d | OOB %s: %.4f (best: %.4f%s)\n",
                         cfg.log_label, s_lbl, cur_rnd, cfg.n_rounds, metric_lbl,
                         to_raw_metric(oob_loss), to_raw_metric(S[s].best_loss), improved ? "*" : "");
        }
        bool is_single_refine = (n_streams == 1 && !dual_stream_active);
        int eff_patience = (is_single_refine && S[s].best_round == 0)
                               ? std::min(cfg.patience, 6)
                               : cfg.patience;
        if (S[s].stale_rounds >= eff_patience) {
          S[s].active = false;
          if (cfg.verbose >= 2) {
            math::log_line(cfg.log_fn, "      [%s | %s] Early stop at round %d (best round=%d, OOB %s=%.4f)\n",
                           cfg.log_label, s_lbl, cur_rnd, S[s].best_round, metric_lbl,
                           to_raw_metric(S[s].best_loss));
          }
        }
      }
    }

    if (n_streams == 1 && !dual_stream_active && S[0].best_round > 0) {
      double beta_init = 1.0, beta_cand = 1.0;
      if (use_ts) {
        math::compute_ts_refinement(task, N, out_dim, bases[0]->data(), y_work.data(), 1.0, &beta_init, &ts_ctx);
        math::compute_ts_refinement(task, N, out_dim, S[0].best_oob_work.data(), y_work.data(), 1.0, &beta_cand, &ts_ctx);
      }
      math::PairedOOFResult pr = math::eval_paired_oof_improvement(
          task, N, out_dim, bases[0]->data(), S[0].best_oob_work.data(), y_work.data(),
          beta_init, beta_cand);
      bool ok = std::isfinite(pr.cand_loss) && (pr.mean_d > 0.0) && (pr.t_stat > 1.28);
      if (!ok) {
        S[0].best_round = 0;
        S[0].best_tree_count = 0;
        S[0].best_knot_count = 0;
        S[0].prev_ts_beta = 1.0;
        S[0].best_loss = eval_oob_loss(N, bases[0]->data(), y_work.data(), &ts_ctx, &S[0].prev_ts_beta);
        S[0].best_oob_work = *bases[0];
        S[0].best_u_oob.setZero();
        if (cfg.verbose >= 2) {
          math::log_line(cfg.log_fn,
                         "      [%s | Residual] Rejected by paired-t OOF gate (mean_d=%.2e, t=%.2f <= 1.28; reset to round 0)\n",
                         cfg.log_label, pr.mean_d, pr.t_stat);
        }
      }
    }

    std::vector<StreamOut> outs(n_streams);
    for (int s = 0; s < n_streams; ++s) {
      if (S[s].best_tree_count < out_trees_ptrs[s]->size()) {
        out_trees_ptrs[s]->resize(S[s].best_tree_count);
      }
      if (S[s].best_knot_count < S[s].all_knots.size()) {
        S[s].all_knots.resize(S[s].best_knot_count);
      }
      outs[s].best_rounds = S[s].best_round;
      outs[s].best_oob_loss = S[s].best_loss;
      outs[s].oob_eta_work = std::move(S[s].best_oob_work);
      outs[s].u_oob = cfg.compute_u_oob ? std::move(S[s].best_u_oob) : Eigen::MatrixXd::Zero(N, std::max(1, q_dim));
      outs[s].retained_knots = std::move(S[s].all_knots);
      outs[s].tree_std = Eigen::VectorXd::Zero(N);

      const auto& tr_vec = *out_trees_ptrs[s];
      if (cfg.compute_tree_std && !tr_vec.empty()) {
        std::vector<int> tree_bucket(tr_vec.size(), 0);
        std::vector<int> fold_cnt(k_folds, 0);
        std::vector<std::array<int, 4>> fold_b_cnt(k_folds, std::array<int, 4>{0, 0, 0, 0});
        for (size_t ti = 0; ti < tr_vec.size(); ++ti) {
          if (tr_vec[ti].target_col == 0) {
            int f = std::clamp(tr_vec[ti].fold_id, 0, k_folds - 1);
            int b = fold_cnt[f] % 4;
            tree_bucket[ti] = b;
            fold_cnt[f]++;
            fold_b_cnt[f][b]++;
          }
        }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (N >= 256)
#endif
        for (int i = 0; i < N; ++i) {
          int rf = row_fold[i];
          if (fold_cnt[rf] < 2) continue;
          double psi_tmp[kMaxQ] = {0.0};
          const double* psi_r = nullptr;
          if (q_dim > 0 && psi_mat) {
            for (int m = 0; m < q_dim; ++m) psi_tmp[m] = (*psi_mat)(i, m);
            psi_r = psi_tmp;
          }
          double b_preds[4] = {0.0, 0.0, 0.0, 0.0};
          for (size_t ti = 0; ti < tr_vec.size(); ++ti) {
            const auto& tr = tr_vec[ti];
            if (tr.target_col == 0 && tr.fold_id == rf) {
              b_preds[tree_bucket[ti]] += tr.predict_row(grid, i, psi_r, nullptr, q_dim);
            }
          }
          double est[4];
          int nb = 0;
          for (int b = 0; b < 4; ++b) {
            if (fold_b_cnt[rf][b] > 0) {
              est[nb++] = b_preds[b] * (static_cast<double>(fold_cnt[rf]) / static_cast<double>(fold_b_cnt[rf][b]));
            }
          }
          if (nb >= 2) {
            double mean_b = 0.0;
            for (int b = 0; b < nb; ++b) mean_b += est[b];
            mean_b /= static_cast<double>(nb);
            double ss = 0.0;
            for (int b = 0; b < nb; ++b) {
              double d = est[b] - mean_b;
              ss += d * d;
            }
            outs[s].tree_std(i) = std::sqrt(ss / static_cast<double>(nb));
          }
        }
      }
    }
    return outs;
  }

  void resolve_dual_weights(int N, const std::vector<double>& y_work,
                            const Eigen::MatrixXd& prior_work,
                            const Eigen::MatrixXd& delta_base,
                            const Eigen::MatrixXd& delta_A,
                            const Eigen::MatrixXd& delta_B,
                            Eigen::MatrixXd* out_cv_oof = nullptr) {
    Eigen::MatrixXd eta_A = prior_work + delta_base + delta_A;
    Eigen::MatrixXd eta_B = prior_work + delta_B;
    double loss_A = eval_oob_loss(N, eta_A.data(), y_work.data());
    double loss_B = eval_oob_loss(N, eta_B.data(), y_work.data());

    double best_cv_loss = loss_A;
    w_base = 1.0; w_A = 1.0; w_B = 0.0; w_bias = 0.0;
    if (loss_B < best_cv_loss - std::max(1e-12, 1e-6 * std::abs(best_cv_loss))) {
      best_cv_loss = loss_B;
      w_base = 0.0; w_A = 0.0; w_B = 1.0;
    }
    if (out_cv_oof) *out_cv_oof = (w_B > 0.5 && w_A == 0.0) ? eta_B : eta_A;

    auto solve_fold = [&](const std::vector<int>& rows, double pen_rel,
                          double& ob, double& ow_base, double& ow_a, double& ow_b) {
      double w[4] = {0.0, (loss_B < loss_A) ? 0.0 : 1.0, (loss_B < loss_A) ? 0.0 : 1.0, (loss_B < loss_A) ? 1.0 : 0.0};
      const double lo[4] = {(task == TaskType::Multiclass) ? 0.0 : -1.0, 0.0, 0.0, 0.0};
      const double hi[4] = {(task == TaskType::Multiclass) ? 0.0 : 1.0, 1.25, 1.25, 1.25};
      std::vector<double> e_row(out_dim), p_row(out_dim);
      for (int it = 0; it < 5; ++it) {
        Eigen::Matrix4d H_mat = Eigen::Matrix4d::Zero();
        Eigen::Vector4d g_vec = Eigen::Vector4d::Zero();
        double sum_h = 0.0;

        for (int idx : rows) {
          if (task == TaskType::Multiclass) {
            double max_e = -std::numeric_limits<double>::infinity();
            for (int c = 0; c < out_dim; ++c) {
              double ev = prior_work(idx, c) + w[1] * delta_base(idx, c) + w[2] * delta_A(idx, c) + w[3] * delta_B(idx, c);
              e_row[c] = ev;
              if (ev > max_e) max_e = ev;
            }
            double se = 0.0;
            for (int c = 0; c < out_dim; ++c) {
              p_row[c] = std::exp(std::clamp(e_row[c] - max_e, -60.0, 0.0));
              se += p_row[c];
            }
            int cls = std::clamp(static_cast<int>(std::llround(y_work[idx])), 0, out_dim - 1);
            double p_dot[4] = {0.0, 0.0, 0.0, 0.0};
            for (int c = 0; c < out_dim; ++c) {
              double pc = p_row[c] / std::max(1e-30, se);
              p_row[c] = pc;
              sum_h += std::max(pc * (1.0 - pc), 1e-4);
              p_dot[1] += pc * delta_base(idx, c);
              p_dot[2] += pc * delta_A(idx, c);
              p_dot[3] += pc * delta_B(idx, c);
            }
            for (int c = 0; c < out_dim; ++c) {
              double pc = p_row[c];
              double gc = pc - ((c == cls) ? 1.0 : 0.0);
              double feat[4] = {0.0, delta_base(idx, c), delta_A(idx, c), delta_B(idx, c)};
              for (int a = 1; a < 4; ++a) {
                g_vec(a) += gc * feat[a];
                double fa_c = feat[a] - p_dot[a];
                for (int b = a; b < 4; ++b) {
                  double hv = pc * fa_c * (feat[b] - p_dot[b]);
                  H_mat(a, b) += hv;
                  if (a != b) H_mat(b, a) += hv;
                }
              }
            }
          } else {
            double feat[4] = {1.0, delta_base(idx, 0), delta_A(idx, 0), delta_B(idx, 0)};
            double eta = prior_work(idx, 0);
            for (int a = 0; a < 4; ++a) eta += w[a] * feat[a];
            double gi, hi_val;
            if (task == TaskType::Regression) {
              gi = eta - y_work[idx];
              hi_val = 1.0;
            } else {
              double p = 1.0 / (1.0 + std::exp(-std::clamp(eta, -25.0, 25.0)));
              gi = p - y_work[idx];
              hi_val = std::max(p * (1.0 - p), 1e-4);
            }
            sum_h += hi_val;
            for (int a = 0; a < 4; ++a) {
              g_vec(a) += gi * feat[a];
              for (int b = a; b < 4; ++b) {
                double hv = hi_val * feat[a] * feat[b];
                H_mat(a, b) += hv;
                if (a != b) H_mat(b, a) += hv;
              }
            }
          }
        }
        double lam = pen_rel * std::max(1.0, sum_h);
        if (task == TaskType::Multiclass) H_mat(0, 0) += 1.0;
        else { H_mat(0, 0) += 0.2 * lam; g_vec(0) += 0.2 * lam * w[0]; }
        for (int a = 1; a < 4; ++a) {
          H_mat(a, a) += lam;
          g_vec(a) += lam * w[a];
        }
        double w_new[4];
        math::solve_box_qp(4, H_mat.data(), g_vec.data(), w, lo, hi, w_new, 24);
        double step_sq = 0.0;
        for (int a = 0; a < 4; ++a) {
          double d = w_new[a] - w[a];
          step_sq += d * d;
          w[a] = w_new[a];
        }
        if (step_sq < 1e-8) break;
      }
      ob = w[0]; ow_base = w[1]; ow_a = w[2]; ow_b = w[3];
    };

    const double pen_grid[4] = {0.01, 0.05, 0.25, 1.0};
    std::vector<std::vector<int>> tr_r(k_folds), va_r(k_folds);
    for (int i = 0; i < N; ++i) {
      int f = i % k_folds;
      va_r[f].push_back(i);
      for (int g = 0; g < k_folds; ++g) {
        if (g != f) tr_r[g].push_back(i);
      }
    }
    std::vector<Eigen::MatrixXd> cv_etas(4, Eigen::MatrixXd(N, out_dim));
    const int total_cv = 4 * k_folds;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) if (total_cv >= 4 && N >= 256)
#endif
    for (int pf = 0; pf < total_cv; ++pf) {
      int pi = pf / k_folds;
      int f = pf % k_folds;
      double fb = 0.0, fbase = 1.0, fa = 1.0, fb_w = 0.0;
      solve_fold(tr_r[f], pen_grid[pi], fb, fbase, fa, fb_w);
      for (int idx : va_r[f]) {
        for (int c = 0; c < out_dim; ++c) {
          double ev = prior_work(idx, c) + fbase * delta_base(idx, c) + fa * delta_A(idx, c) + fb_w * delta_B(idx, c);
          if (task != TaskType::Multiclass) ev += fb;
          cv_etas[pi](idx, c) = ev;
        }
      }
    }

    int best_pi = -1;
    double best_pen = -1.0;
    for (int pi = 0; pi < 4; ++pi) {
      double cv_loss = eval_oob_loss(N, cv_etas[pi].data(), y_work.data());
      if (std::isfinite(cv_loss) && cv_loss < best_cv_loss - std::max(1e-12, 1e-5 * std::abs(best_cv_loss))) {
        best_cv_loss = cv_loss;
        best_pen = pen_grid[pi];
        best_pi = pi;
      }
    }
    if (best_pen > 0.0) {
      std::vector<int> all_rows(N);
      std::iota(all_rows.begin(), all_rows.end(), 0);
      solve_fold(all_rows, best_pen, w_bias, w_base, w_A, w_B);
      if (out_cv_oof && best_pi >= 0) *out_cv_oof = std::move(cv_etas[best_pi]);
    }
  }

  struct TreeRowData {
    int row_idx = 0;
    double g = 0.0;
    double h = 0.0;
    double g2_over_h = 0.0;
    double psi[kMaxQ] = {0.0, 0.0, 0.0, 0.0};
  };

  struct NodeStats {
    double G = 0.0;
    double H = 0.0;
    double H2 = 0.0;
    double g2_over_h = 0.0;
    int count = 0;
    double W[kMaxQ] = {0.0};
    double S[kMaxQ] = {0.0};
    double Q[kMaxQ] = {0.0};
  };

  std::vector<TreeRowData> build_tree_row_data(const std::vector<int>& sub_idx,
                                               const double* g_sub, const double* h_sub,
                                               const Eigen::MatrixXd* psi_mat,
                                               bool allow_inner_omp) const {
    const int m = static_cast<int>(sub_idx.size());
    std::vector<TreeRowData> rdata(m);
    const bool use_psi = (q_dim > 0 && psi_mat != nullptr);
    const bool is_reg = (task == TaskType::Regression);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) if (allow_inner_omp && m >= 8192)
#endif
    for (int li = 0; li < m; ++li) {
      TreeRowData& rd = rdata[li];
      int row_i = sub_idx[li];
      double gi = g_sub[li];
      double hi = h_sub[li];
      rd.row_idx = row_i;
      rd.g = gi;
      rd.h = hi;
      rd.g2_over_h = is_reg ? (gi * gi) : 1.0;
      if (use_psi) {
        for (int q = 0; q < q_dim; ++q) {
          rd.psi[q] = (*psi_mat)(row_i, q);
        }
      }
    }
    return rdata;
  }

  NodeStats compute_node_stats(const std::vector<int>& local_rows,
                               const std::vector<TreeRowData>& rdata,
                               bool allow_inner_omp) const {
    const int n_r = static_cast<int>(local_rows.size());
    if (n_r == 0) return NodeStats{};

    auto accum_stats = [&](int r0, int r1) -> NodeStats {
      NodeStats ns;
      ns.count = r1 - r0;
      if (q_dim == 4) {
        for (int idx = r0; idx < r1; ++idx) {
          const TreeRowData& rd = rdata[local_rows[idx]];
          double g = rd.g, h = rd.h;
          ns.G += g;
          ns.H += h;
          ns.H2 += h * h;
          ns.g2_over_h += rd.g2_over_h;
          for (int m = 0; m < 4; ++m) {
            double pm = rd.psi[m];
            double hp = h * pm;
            ns.W[m] += hp;
            ns.S[m] += g * pm;
            ns.Q[m] += hp * pm;
          }
        }
      } else if (q_dim > 0) {
        for (int idx = r0; idx < r1; ++idx) {
          const TreeRowData& rd = rdata[local_rows[idx]];
          double g = rd.g, h = rd.h;
          ns.G += g;
          ns.H += h;
          ns.H2 += h * h;
          ns.g2_over_h += rd.g2_over_h;
          for (int m = 0; m < q_dim; ++m) {
            double pm = rd.psi[m];
            double hp = h * pm;
            ns.W[m] += hp;
            ns.S[m] += g * pm;
            ns.Q[m] += hp * pm;
          }
        }
      } else {
        for (int idx = r0; idx < r1; ++idx) {
          const TreeRowData& rd = rdata[local_rows[idx]];
          double h = rd.h;
          ns.G += rd.g;
          ns.H += h;
          ns.H2 += h * h;
          ns.g2_over_h += rd.g2_over_h;
        }
      }
      return ns;
    };

    constexpr int kStatBlock = 8192;
    if (!allow_inner_omp || n_r < 2 * kStatBlock) {
      return accum_stats(0, n_r);
    }

    const int n_blk = (n_r + kStatBlock - 1) / kStatBlock;
    std::vector<NodeStats> partials(n_blk);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) if (allow_inner_omp && n_blk >= 2)
#endif
    for (int blk = 0; blk < n_blk; ++blk) {
      int r0 = blk * kStatBlock;
      int r1 = std::min(n_r, r0 + kStatBlock);
      partials[blk] = accum_stats(r0, r1);
    }

    NodeStats tot;
    for (int blk = 0; blk < n_blk; ++blk) {
      const NodeStats& p = partials[blk];
      tot.G += p.G;
      tot.H += p.H;
      tot.H2 += p.H2;
      tot.g2_over_h += p.g2_over_h;
      tot.count += p.count;
      for (int m = 0; m < q_dim; ++m) {
        tot.W[m] += p.W[m];
        tot.S[m] += p.S[m];
        tot.Q[m] += p.Q[m];
      }
    }
    return tot;
  }

  NodeStats node_stats_from_hist(const std::vector<BinAcc>& hist, int nb0, double g2_over_h) const {
    NodeStats ns;
    ns.g2_over_h = g2_over_h;
    for (int s = 0; s <= nb0; ++s) {
      const BinAcc& b = hist[s];
      ns.G += b.G;
      ns.H += b.H;
      ns.count += b.count;
      for (int m = 0; m < q_dim; ++m) {
        ns.W[m] += b.W[m];
        ns.S[m] += b.S[m];
        ns.Q[m] += b.Q[m];
      }
    }
    return ns;
  }

  NodePrior compute_node_prior(const NodeStats& st,
                               const NodePrior& parent_prior,
                               double eff_lam_l, double eff_lam_s, double tau0, double tau1,
                               double sigma2_root, bool write_leaf, RegimeNode& out_leaf,
                               double round_lr_scale = 1.0) const {
    NodePrior np;
    np.b_hat = std::clamp((-st.G + tau0 * parent_prior.b_hat) / (st.H + eff_lam_l + tau0), -5.0, 5.0);
    double inv_H = 1.0 / std::max(1e-12, st.H);
    double sigma2 = (task == TaskType::Regression)
                        ? std::max({1e-10, 0.1 * sigma2_root, st.g2_over_h / std::max(1.0, static_cast<double>(st.count))})
                        : 1.0;

    double mu_arr[kMaxQ] = {0.0};
    for (int m = 0; m < q_dim; ++m) {
      double mu = st.W[m] * inv_H;
      mu_arr[m] = mu;
      double S_tilde = (st.S[m] - mu * st.G) + np.b_hat * (st.W[m] - mu * st.H);
      double Q_tilde = std::max(0.0, st.Q[m] - 2.0 * mu * st.W[m] + mu * mu * st.H);
      double t2 = (S_tilde * S_tilde) / (std::max(1e-10, Q_tilde + eff_lam_s) * sigma2 + 1e-12);
      if (t2 > 2.0) {
        double raw_u = std::clamp((-S_tilde + tau1 * parent_prior.u_hat[m]) / (Q_tilde + eff_lam_s + tau1), -1.5, 1.5);
        double shrink = (t2 - 2.0) / t2;
        np.u_hat[m] = shrink * raw_u + (1.0 - shrink) * 0.5 * parent_prior.u_hat[m];
      } else {
        np.u_hat[m] = 0.5 * parent_prior.u_hat[m];
      }
    }

    if (write_leaf) {
      double db = round_lr_scale * cfg.learning_rate * np.b_hat;
      for (int m = 0; m < q_dim; ++m) {
        double du = round_lr_scale * cfg.slope_lr * np.u_hat[m];
        out_leaf.delta_u[m] = du;
        db -= du * mu_arr[m];
      }
      out_leaf.delta_b = db;
    }
    return np;
  }

  void build_histograms(const EncodedGrid& grid,
                        const std::vector<int>& local_rows, const std::vector<int>& cols,
                        const ColHistLayout& layout,
                        const std::vector<TreeRowData>& rdata,
                        std::vector<BinAcc>& hist,
                        std::vector<BinAcc>& part_scratch,
                        bool allow_inner_omp) const {
    const int n_c = static_cast<int>(cols.size());
    const int n_r = static_cast<int>(local_rows.size());
    hist.resize(layout.total_slots);
    if (n_c == 0) return;

    auto accum_range = [&](int ci, int r0, int r1, BinAcc* col_h) {
      const int j = cols[ci];
      const int nb = layout.col_nb[ci];
      for (int s = 0; s <= nb; ++s) col_h[s].reset(q_dim);
      const uint8_t* bcol = grid.bin_col(j);
      if (q_dim == 4) {
        for (int idx = r0; idx < r1; ++idx) {
          const TreeRowData& rd = rdata[local_rows[idx]];
          uint8_t b = bcol[rd.row_idx];
          int slot = (b == kMissingBin) ? nb : (static_cast<int>(b) < nb ? static_cast<int>(b) : nb - 1);
          BinAcc& acc = col_h[slot];
          double g = rd.g, h = rd.h;
          acc.G += g;
          acc.H += h;
          acc.count += 1;
          for (int m = 0; m < 4; ++m) {
            double pm = rd.psi[m];
            double hp = h * pm;
            acc.W[m] += hp;
            acc.S[m] += g * pm;
            acc.Q[m] += hp * pm;
          }
        }
      } else if (q_dim > 0) {
        for (int idx = r0; idx < r1; ++idx) {
          const TreeRowData& rd = rdata[local_rows[idx]];
          uint8_t b = bcol[rd.row_idx];
          int slot = (b == kMissingBin) ? nb : (static_cast<int>(b) < nb ? static_cast<int>(b) : nb - 1);
          BinAcc& acc = col_h[slot];
          double g = rd.g, h = rd.h;
          acc.G += g;
          acc.H += h;
          acc.count += 1;
          for (int m = 0; m < q_dim; ++m) {
            double pm = rd.psi[m];
            double hp = h * pm;
            acc.W[m] += hp;
            acc.S[m] += g * pm;
            acc.Q[m] += hp * pm;
          }
        }
      } else {
        for (int idx = r0; idx < r1; ++idx) {
          const TreeRowData& rd = rdata[local_rows[idx]];
          uint8_t b = bcol[rd.row_idx];
          int slot = (b == kMissingBin) ? nb : (static_cast<int>(b) < nb ? static_cast<int>(b) : nb - 1);
          BinAcc& acc = col_h[slot];
          acc.G += rd.g;
          acc.H += rd.h;
          acc.count += 1;
        }
      }
    };

    if (!allow_inner_omp || n_r < 16384) {
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) if (allow_inner_omp && n_c >= 2 && n_r >= 4096)
#endif
      for (int ci = 0; ci < n_c; ++ci) {
        accum_range(ci, 0, n_r, hist.data() + layout.col_off[ci]);
      }
      return;
    }

    const int blk_sz = std::max(8192, (n_r + 31) / 32);
    const int n_blk = (n_r + blk_sz - 1) / blk_sz;
    part_scratch.resize(static_cast<size_t>(n_blk) * layout.total_slots);
    const int n_tasks = n_c * n_blk;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) if (allow_inner_omp)
#endif
    for (int tid = 0; tid < n_tasks; ++tid) {
      int ci = tid / n_blk;
      int blk = tid % n_blk;
      int r0 = blk * blk_sz;
      int r1 = std::min(n_r, r0 + blk_sz);
      BinAcc* dst = part_scratch.data() + static_cast<size_t>(blk) * layout.total_slots + layout.col_off[ci];
      accum_range(ci, r0, r1, dst);
    }

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (allow_inner_omp && n_c >= 2)
#endif
    for (int ci = 0; ci < n_c; ++ci) {
      const int nb = layout.col_nb[ci];
      const size_t base = layout.col_off[ci];
      BinAcc* dst = hist.data() + base;
      const BinAcc* src0 = part_scratch.data() + base;
      for (int s = 0; s <= nb; ++s) dst[s] = src0[s];
      for (int blk = 1; blk < n_blk; ++blk) {
        const BinAcc* src_b = part_scratch.data() + static_cast<size_t>(blk) * layout.total_slots + base;
        for (int s = 0; s <= nb; ++s) dst[s].add_from(src_b[s], q_dim);
      }
    }
  }

  double eval_side_score(const BinAcc& side, const double* mu_p,
                         double eff_lam_l, double eff_lam_s, double eff_min_hess,
                         int min_cnt) const noexcept {
    if (side.H < eff_min_hess || side.count < min_cnt) return -1e18;
    double inv_H_side = 1.0 / (side.H + eff_lam_l);
    double db_hat = side.G * inv_H_side;
    double score_l = side.G * db_hat;
    if (q_dim <= 0) return score_l;

    double score_r = 0.0;
    for (int m = 0; m < q_dim; ++m) {
      double W_tilde = side.W[m] - mu_p[m] * side.H;
      double S_tilde = (side.S[m] - mu_p[m] * side.G) - db_hat * W_tilde;
      double Q_tilde = std::max(0.0, side.Q[m] - 2.0 * mu_p[m] * side.W[m] + mu_p[m] * mu_p[m] * side.H);
      double Q_schur = std::max(0.0, Q_tilde - (W_tilde * W_tilde) * inv_H_side);
      score_r += (S_tilde * S_tilde) / (Q_schur + eff_lam_s);
    }
    return score_l + cfg.regime_alpha * score_r;
  }

  SplitEval find_best_split(const DualFeatureGrid& feature_grid, const std::vector<int>& cols,
                            const ColHistLayout& layout, const std::vector<BinAcc>& hist,
                            const NodeStats& node_stats, int depth,
                            double h_bar, double h_ref, double sigma2_root, int min_cnt,
                            bool allow_inner_omp) const {
    SplitEval best;
    if (node_stats.count < 2 * min_cnt || cols.empty()) return best;

    BinAcc parent;
    parent.G = node_stats.G;
    parent.H = node_stats.H;
    parent.count = node_stats.count;
    for (int m = 0; m < q_dim; ++m) {
      parent.W[m] = node_stats.W[m];
      parent.S[m] = node_stats.S[m];
      parent.Q[m] = node_stats.Q[m];
    }

    double eff_min_hess = cfg.min_child_hess * std::max(h_bar, 0.25 * h_ref);
    if (parent.H < 2.0 * eff_min_hess) return best;

    double sigma2 = (task == TaskType::Regression)
                        ? std::max({1e-10, 0.1 * sigma2_root,
                                    node_stats.g2_over_h / static_cast<double>(std::max(1, node_stats.count))})
                        : 1.0;

    double eff_lam_l = cfg.lambda_level * h_bar * (1.0 + 0.15 * depth);
    double eff_lam_s = cfg.lambda_slope * h_ref * (1.0 + 0.35 * depth);

    double mu_p[kMaxQ] = {0.0};
    double mu_p2[kMaxQ] = {0.0};
    double two_mu_p[kMaxQ] = {0.0};
    double Sp_c[kMaxQ] = {0.0};
    double Qp_tilde[kMaxQ] = {0.0};
    double inv_Hp = 1.0 / std::max(1e-12, parent.H);
    for (int m = 0; m < q_dim; ++m) {
      double mu = parent.W[m] * inv_Hp;
      mu_p[m] = mu;
      mu_p2[m] = mu * mu;
      two_mu_p[m] = 2.0 * mu;
      Sp_c[m] = parent.S[m] - mu * parent.G;
      Qp_tilde[m] = std::max(0.0, parent.Q[m] - two_mu_p[m] * parent.W[m] + mu_p2[m] * parent.H);
    }

    double parent_score = eval_side_score(parent, mu_p, eff_lam_l, eff_lam_s, eff_min_hess, min_cnt);
    double gamma_pen = cfg.min_split_t2 * sigma2;
    const double reg_alpha = cfg.regime_alpha;
    const int p_count = parent.count;
    const double p_G = parent.G;
    const double p_H = parent.H;

    // Algebraic right-child symmetry helper: W_R_tilde == -W_L_tilde, Q_R_tilde == max(0, Qp_tilde - Q_L_tilde)
    auto score_split_pair = [&](const BinAcc& left) noexcept -> double {
      double r_G = p_G - left.G;
      double r_H = std::max(0.0, p_H - left.H);
      double inv_Hl = 1.0 / (left.H + eff_lam_l);
      double inv_Hr = 1.0 / (r_H + eff_lam_l);
      double dbl = left.G * inv_Hl;
      double dbr = r_G * inv_Hr;
      double sl_total = left.G * dbl + r_G * dbr;
      if (q_dim <= 0) return sl_total;

      double sr_total = 0.0;
#ifdef TABWEAVE_HAS_NEON
      if (q_dim == 4) {
        const float64x2_t v_zero = vdupq_n_f64(0.0);
        const float64x2_t v_lG = vdupq_n_f64(left.G);
        const float64x2_t v_lH = vdupq_n_f64(left.H);
        const float64x2_t v_dbl = vdupq_n_f64(dbl);
        const float64x2_t v_dbr = vdupq_n_f64(dbr);
        const float64x2_t v_invHl = vdupq_n_f64(inv_Hl);
        const float64x2_t v_invHr = vdupq_n_f64(inv_Hr);
        const float64x2_t v_lamS = vdupq_n_f64(eff_lam_s);

        auto eval_2 = [&](int idx) noexcept -> float64x2_t {
          float64x2_t v_mu = vld1q_f64(mu_p + idx);
          float64x2_t v_mu2 = vld1q_f64(mu_p2 + idx);
          float64x2_t v_2mu = vld1q_f64(two_mu_p + idx);
          float64x2_t v_Sp = vld1q_f64(Sp_c + idx);
          float64x2_t v_Qp = vld1q_f64(Qp_tilde + idx);
          float64x2_t v_W = vld1q_f64(left.W + idx);
          float64x2_t v_S = vld1q_f64(left.S + idx);
          float64x2_t v_Q = vld1q_f64(left.Q + idx);

          float64x2_t Wt = vfmsq_f64(v_W, v_mu, v_lH);
          float64x2_t SLc = vfmsq_f64(v_S, v_mu, v_lG);
          float64x2_t SRc = vsubq_f64(v_Sp, SLc);

          float64x2_t St_l = vfmsq_f64(SLc, v_dbl, Wt);
          float64x2_t St_r = vfmaq_f64(SRc, v_dbr, Wt); // -dbr * (-Wt) == +dbr * Wt

          float64x2_t Q_t1 = vfmsq_f64(v_Q, v_2mu, v_W);
          float64x2_t QL_t = vmaxq_f64(v_zero, vfmaq_f64(Q_t1, v_mu2, v_lH));
          float64x2_t QR_t = vmaxq_f64(v_zero, vsubq_f64(v_Qp, QL_t));

          float64x2_t Wt2 = vmulq_f64(Wt, Wt);
          float64x2_t Qs_l = vmaxq_f64(v_zero, vfmsq_f64(QL_t, Wt2, v_invHl));
          float64x2_t Qs_r = vmaxq_f64(v_zero, vfmsq_f64(QR_t, Wt2, v_invHr));

          float64x2_t term_l = vdivq_f64(vmulq_f64(St_l, St_l), vaddq_f64(Qs_l, v_lamS));
          float64x2_t term_r = vdivq_f64(vmulq_f64(St_r, St_r), vaddq_f64(Qs_r, v_lamS));
          return vaddq_f64(term_l, term_r);
        };
        float64x2_t s_tot = vaddq_f64(eval_2(0), eval_2(2));
        sr_total = vgetq_lane_f64(s_tot, 0) + vgetq_lane_f64(s_tot, 1);
        return sl_total + reg_alpha * sr_total;
      }
#endif
      for (int m = 0; m < q_dim; ++m) {
        double W_t = left.W[m] - mu_p[m] * left.H;
        double SL_c = left.S[m] - mu_p[m] * left.G;
        double SR_c = Sp_c[m] - SL_c;
        double St_l = SL_c - dbl * W_t;
        double St_r = SR_c + dbr * W_t;
        double QL_t = std::max(0.0, left.Q[m] - two_mu_p[m] * left.W[m] + mu_p2[m] * left.H);
        double QR_t = std::max(0.0, Qp_tilde[m] - QL_t);
        double Wt2 = W_t * W_t;
        double Qs_l = std::max(0.0, QL_t - Wt2 * inv_Hl);
        double Qs_r = std::max(0.0, QR_t - Wt2 * inv_Hr);
        sr_total += (St_l * St_l) / (Qs_l + eff_lam_s) + (St_r * St_r) / (Qs_r + eff_lam_s);
      }
      return sl_total + reg_alpha * sr_total;
    };

    const int n_c = static_cast<int>(cols.size());
    std::vector<SplitEval> col_best(n_c);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) if (allow_inner_omp && n_c >= 4 && layout.total_slots >= 1024)
#endif
    for (int ci = 0; ci < n_c; ++ci) {
      int j = cols[ci];
      if (feature_grid.cols[j].is_constant && !feature_grid.cols[j].has_missing) continue;
      int nb = layout.col_nb[ci];
      const BinAcc* col_h = hist.data() + layout.col_off[ci];
      const BinAcc& miss_acc = col_h[nb];
      if (nb <= 1 && miss_acc.count == 0) continue;

      SplitEval& cb = col_best[ci];
      int max_dir = (miss_acc.count > 0) ? 2 : 1;
      for (int dir = 0; dir < max_dir; ++dir) {
        bool miss_left = (dir == 0);
        BinAcc left;
        left.reset(q_dim);
        if (miss_left) left.add_from(miss_acc, q_dim);

        int max_b_split = (miss_acc.count > 0) ? (nb - 1) : (nb - 2);
        for (int b = 0; b <= max_b_split; ++b) {
          if (col_h[b].count == 0 && (b > 0 || !miss_left || miss_acc.count == 0)) continue;
          if (col_h[b].count > 0) left.add_from(col_h[b], q_dim);
          int r_cnt = p_count - left.count;
          double r_H = p_H - left.H;
          if (r_cnt < min_cnt || r_H < eff_min_hess) break;
          if (left.count < min_cnt || left.H < eff_min_hess) continue;

          double gain = (score_split_pair(left) - parent_score) - gamma_pen;
          if (gain > cb.gain) {
            cb.valid = true;
            cb.is_cat_split = false;
            cb.feature = j;
            cb.bin_thr = static_cast<uint8_t>(b);
            cb.cat_left_mask = 0ULL;
            cb.missing_go_left = miss_left;
            cb.gain = gain;
          }
        }
      }

      if (cfg.enable_cat_splits && feature_grid.cols[j].is_discrete && nb >= 3 && nb <= 20) {
        uint8_t ord[24];
        int k_act = 0;
        uint64_t empty_mask = 0ULL;
        for (int b = 0; b < nb; ++b) {
          if (col_h[b].count > 0) {
            ord[k_act++] = static_cast<uint8_t>(b);
          } else {
            empty_mask |= (1ULL << b);
          }
        }
        if (k_act >= 3 && node_stats.count >= std::max(8 * min_cnt, 16 * k_act)) {
          double lam_cat = eff_lam_l + 15.0 * h_bar;
          double key[24];
          for (int p = 0; p < k_act; ++p) {
            uint8_t b = ord[p];
            key[b] = col_h[b].G / (col_h[b].H + lam_cat);
          }
          std::sort(ord, ord + k_act, [&](uint8_t a, uint8_t b) {
            return (key[a] != key[b]) ? (key[a] < key[b]) : (a < b);
          });
          double cat_gamma_pen = gamma_pen +
                                 (1.0 * static_cast<double>(k_act - 2) +
                                  0.5 * std::log2(static_cast<double>(k_act))) * sigma2;
          for (int dir = 0; dir < max_dir; ++dir) {
            bool miss_left = (dir == 0);
            BinAcc left;
            left.reset(q_dim);
            if (miss_left) left.add_from(miss_acc, q_dim);
            uint64_t mask = 0ULL;
            for (int p = 0; p < k_act - 1; ++p) {
              uint8_t b = ord[p];
              mask |= (1ULL << b);
              left.add_from(col_h[b], q_dim);
              int r_cnt = p_count - left.count;
              double r_H = p_H - left.H;
              if (r_cnt < min_cnt || r_H < eff_min_hess) break;
              if (left.count < min_cnt || left.H < eff_min_hess) continue;

              double gain = (score_split_pair(left) - parent_score) - cat_gamma_pen;
              if (gain > cb.gain) {
                cb.valid = true;
                cb.is_cat_split = true;
                cb.feature = j;
                cb.bin_thr = 0;
                cb.cat_left_mask = (left.count > r_cnt) ? (mask | empty_mask) : mask;
                cb.missing_go_left = miss_left;
                cb.gain = gain;
              }
            }
          }
        }
      }
    }

    for (int ci = 0; ci < n_c; ++ci) {
      if (col_best[ci].valid && col_best[ci].gain > best.gain) {
        best = col_best[ci];
      }
    }
    return best;
  }

  struct PendingNode {
    int node_id = 0;
    int depth = 0;
    NodePrior prior;
    NodeStats stats;
    std::vector<int> rows;
    std::vector<BinAcc> hist;
    SplitEval split;
  };

  void fit_adaptive_tree(const DualFeatureGrid& feature_grid, const EncodedGrid& grid,
                         const std::vector<int>& sub_idx, const std::vector<int>& cols,
                         const double* g_sub, const double* h_sub, const Eigen::MatrixXd* psi_mat,
                         int max_depth, int max_leaves, int min_cnt,
                         RegimeTree& tree, std::vector<SplitKnot>& out_knots,
                         double round_lr_scale = 1.0, bool allow_inner_omp = false) const {
    tree.nodes.clear();
    tree.nodes.reserve(max_leaves * 2 + 1);
    const int m_rows = static_cast<int>(sub_idx.size());
    if (m_rows <= 0) return;

    std::vector<TreeRowData> rdata = build_tree_row_data(sub_idx, g_sub, h_sub, psi_mat, allow_inner_omp);
    std::vector<int> root_local(m_rows);
    std::iota(root_local.begin(), root_local.end(), 0);

    NodeStats root_stats = compute_node_stats(root_local, rdata, allow_inner_omp);
    double h_bar = std::max(1e-4, root_stats.H / std::max(1.0, static_cast<double>(m_rows)));
    double h_ref = (task == TaskType::Regression)
                       ? h_bar
                       : std::max(h_bar, root_stats.H2 / std::max(1e-12, root_stats.H));
    double sigma2_root = (task == TaskType::Regression)
                             ? std::max(1e-10, root_stats.g2_over_h / std::max(1.0, static_cast<double>(m_rows)))
                             : 1.0;
    if (task == TaskType::Regression) {
      const double g2_cap = 25.0 * sigma2_root;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) if (allow_inner_omp && m_rows >= 8192)
#endif
      for (int li = 0; li < m_rows; ++li) {
        if (rdata[li].g2_over_h > g2_cap) rdata[li].g2_over_h = g2_cap;
      }
    }
    double eff_lam_l = cfg.lambda_level * h_bar;
    double eff_lam_s = cfg.lambda_slope * h_ref;
    double tau0 = 2.0 * h_bar;
    double tau1 = 4.0 * h_ref;

    RegimeNode root_node;
    NodePrior zero_prior;
    NodePrior root_prior = compute_node_prior(root_stats, zero_prior,
                                              eff_lam_l, eff_lam_s, tau0, tau1, sigma2_root, true, root_node,
                                              round_lr_scale);
    tree.nodes.push_back(root_node);

    ColHistLayout layout;
    layout.build(feature_grid, cols);
    std::vector<BinAcc> part_scratch;

    PendingNode p0;
    p0.node_id = 0;
    p0.depth = 0;
    p0.prior = root_prior;
    p0.stats = root_stats;
    p0.rows = std::move(root_local);
    build_histograms(grid, p0.rows, cols, layout, rdata, p0.hist, part_scratch, allow_inner_omp);
    p0.split = find_best_split(feature_grid, cols, layout, p0.hist, p0.stats, 0, h_bar, h_ref, sigma2_root, min_cnt,
                               allow_inner_omp);

    std::vector<PendingNode> pool;
    pool.push_back(std::move(p0));

    int num_leaves = 1;
    while (num_leaves < max_leaves) {
      int best_idx = -1;
      double best_g = 0.0;
      for (int k = 0; k < static_cast<int>(pool.size()); ++k) {
        if (pool[k].depth < max_depth && pool[k].split.valid && pool[k].split.gain > best_g) {
          best_g = pool[k].split.gain;
          best_idx = k;
        }
      }
      if (best_idx < 0) break;

      PendingNode cur = std::move(pool[best_idx]);
      pool.erase(pool.begin() + best_idx);

      const SplitEval& sp = cur.split;
      out_knots.push_back(SplitKnot{sp.feature, sp.bin_thr, 0.0f, sp.gain, sp.is_cat_split});

      std::vector<int> left_rows, right_rows;
      left_rows.reserve(cur.rows.size());
      right_rows.reserve(cur.rows.size());
      double l_g2 = 0.0, r_g2 = 0.0;
      const uint8_t* bcol = grid.bin_col(sp.feature);
      if (sp.is_cat_split) {
        const uint64_t mask = sp.cat_left_mask;
        const bool miss_l = sp.missing_go_left;
        for (int li : cur.rows) {
          const TreeRowData& rd = rdata[li];
          uint8_t b = bcol[rd.row_idx];
          bool go_left = (b == kMissingBin) ? miss_l : ((b < 64) ? (((mask >> b) & 1ULL) != 0ULL) : false);
          if (go_left) {
            left_rows.push_back(li);
            l_g2 += rd.g2_over_h;
          } else {
            right_rows.push_back(li);
            r_g2 += rd.g2_over_h;
          }
        }
      } else {
        const uint8_t thr = sp.bin_thr;
        const bool miss_l = sp.missing_go_left;
        for (int li : cur.rows) {
          const TreeRowData& rd = rdata[li];
          uint8_t b = bcol[rd.row_idx];
          bool go_left = (b == kMissingBin) ? miss_l : (b <= thr);
          if (go_left) {
            left_rows.push_back(li);
            l_g2 += rd.g2_over_h;
          } else {
            right_rows.push_back(li);
            r_g2 += rd.g2_over_h;
          }
        }
      }

      int l_id = static_cast<int>(tree.nodes.size());
      int r_id = l_id + 1;
      tree.nodes[cur.node_id].is_leaf = false;
      tree.nodes[cur.node_id].is_cat_split = sp.is_cat_split;
      tree.nodes[cur.node_id].feature = sp.feature;
      tree.nodes[cur.node_id].bin_thr = sp.bin_thr;
      tree.nodes[cur.node_id].cat_left_mask = sp.cat_left_mask;
      tree.nodes[cur.node_id].missing_go_left = sp.missing_go_left;
      tree.nodes[cur.node_id].left_child = l_id;
      tree.nodes[cur.node_id].right_child = r_id;
      tree.nodes[cur.node_id].gain = sp.gain;
      tree.nodes[cur.node_id].delta_b = 0.0;
      for (int m = 0; m < kMaxQ; ++m) tree.nodes[cur.node_id].delta_u[m] = 0.0;

      RegimeNode ln, rn;
      int next_d = cur.depth + 1;
      double lam_l_d = eff_lam_l * (1.0 + 0.15 * next_d);
      double lam_s_d = eff_lam_s * (1.0 + 0.35 * next_d);
      bool will_expand = !cols.empty() && next_d < max_depth && (num_leaves + 1) < max_leaves &&
                         (static_cast<int>(left_rows.size()) >= 2 * min_cnt ||
                          static_cast<int>(right_rows.size()) >= 2 * min_cnt);
      if (will_expand) {
        PendingNode pl, pr;
        pl.node_id = l_id; pl.depth = next_d; pl.rows = std::move(left_rows);
        pr.node_id = r_id; pr.depth = next_d; pr.rows = std::move(right_rows);

        bool left_smaller = (pl.rows.size() <= pr.rows.size());
        std::vector<BinAcc>& small_h = left_smaller ? pl.hist : pr.hist;
        std::vector<BinAcc>& large_h = left_smaller ? pr.hist : pl.hist;
        const std::vector<int>& small_rows = left_smaller ? pl.rows : pr.rows;

        build_histograms(grid, small_rows, cols, layout, rdata, small_h, part_scratch, allow_inner_omp);
        large_h.resize(layout.total_slots);
        for (size_t s = 0; s < layout.total_slots; ++s) {
          large_h[s].sub_from(cur.hist[s], small_h[s], q_dim);
        }

        const int nb0 = layout.col_nb[0];
        NodeStats l_stats = node_stats_from_hist(pl.hist, nb0, l_g2);
        NodeStats r_stats = node_stats_from_hist(pr.hist, nb0, r_g2);
        NodePrior lp = compute_node_prior(l_stats, cur.prior,
                                          lam_l_d, lam_s_d, tau0, tau1, sigma2_root, true, ln, round_lr_scale);
        NodePrior rp = compute_node_prior(r_stats, cur.prior,
                                          lam_l_d, lam_s_d, tau0, tau1, sigma2_root, true, rn, round_lr_scale);
        tree.nodes.push_back(ln);
        tree.nodes.push_back(rn);
        num_leaves += 1;

        pl.prior = lp; pl.stats = l_stats;
        pr.prior = rp; pr.stats = r_stats;

        if (static_cast<int>(pl.rows.size()) >= 2 * min_cnt) {
          pl.split = find_best_split(feature_grid, cols, layout, pl.hist, pl.stats, pl.depth, h_bar, h_ref, sigma2_root,
                                     min_cnt, allow_inner_omp);
          if (pl.split.valid) pool.push_back(std::move(pl));
        }
        if (static_cast<int>(pr.rows.size()) >= 2 * min_cnt) {
          pr.split = find_best_split(feature_grid, cols, layout, pr.hist, pr.stats, pr.depth, h_bar, h_ref, sigma2_root,
                                     min_cnt, allow_inner_omp);
          if (pr.split.valid) pool.push_back(std::move(pr));
        }
      } else {
        NodeStats l_stats = compute_node_stats(left_rows, rdata, allow_inner_omp);
        NodeStats r_stats = compute_node_stats(right_rows, rdata, allow_inner_omp);
        compute_node_prior(l_stats, cur.prior,
                           lam_l_d, lam_s_d, tau0, tau1, sigma2_root, true, ln, round_lr_scale);
        compute_node_prior(r_stats, cur.prior,
                           lam_l_d, lam_s_d, tau0, tau1, sigma2_root, true, rn, round_lr_scale);
        tree.nodes.push_back(ln);
        tree.nodes.push_back(rn);
        num_leaves += 1;
      }
    }
  }

  void fit_oblivious_tree(const DualFeatureGrid& feature_grid, const EncodedGrid& grid,
                          const std::vector<int>& sub_idx, const std::vector<int>& cols,
                          const double* g_sub, const double* h_sub, const Eigen::MatrixXd* psi_mat,
                          int max_depth, int min_cnt,
                          RegimeTree& tree, std::vector<SplitKnot>& out_knots,
                          double round_lr_scale = 1.0, bool allow_inner_omp = false) const {
    const int m_rows = static_cast<int>(sub_idx.size());
    tree.obv_feature.clear();
    tree.obv_bin_thr.clear();
    tree.obv_miss_left.clear();
    if (m_rows <= 0) {
      tree.depth = 0;
      tree.obv_leaf_b.assign(1, 0.0);
      tree.obv_leaf_u.assign(std::max(1, q_dim), 0.0);
      return;
    }

    std::vector<TreeRowData> rdata = build_tree_row_data(sub_idx, g_sub, h_sub, psi_mat, allow_inner_omp);
    std::vector<int> root_local(m_rows);
    std::iota(root_local.begin(), root_local.end(), 0);

    NodeStats root_stats = compute_node_stats(root_local, rdata, allow_inner_omp);
    double h_bar = std::max(1e-4, root_stats.H / std::max(1.0, static_cast<double>(m_rows)));
    double h_ref = (task == TaskType::Regression)
                       ? h_bar
                       : std::max(h_bar, root_stats.H2 / std::max(1e-12, root_stats.H));
    double sigma2_root = (task == TaskType::Regression)
                             ? std::max(1e-10, root_stats.g2_over_h / std::max(1.0, static_cast<double>(m_rows)))
                             : 1.0;
    if (task == TaskType::Regression) {
      const double g2_cap = 25.0 * sigma2_root;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) if (allow_inner_omp && m_rows >= 8192)
#endif
      for (int li = 0; li < m_rows; ++li) {
        if (rdata[li].g2_over_h > g2_cap) rdata[li].g2_over_h = g2_cap;
      }
    }
    double eff_min_hess = cfg.min_child_hess * std::max(h_bar, 0.25 * h_ref);
    double eff_lam_l = cfg.lambda_level * h_bar;
    double eff_lam_s = cfg.lambda_slope * h_ref;
    double tau0 = 2.0 * h_bar;
    double tau1 = 4.0 * h_ref;

    ColHistLayout layout;
    layout.build(feature_grid, cols);
    std::vector<BinAcc> part_scratch;

    int eff_d = std::clamp(max_depth, 1, 5);
    std::vector<int> leaf_of(m_rows, 0);
    int n_leaves = 1;
    std::vector<std::vector<BinAcc>> prev_leaf_hists;
    std::vector<std::vector<BinAcc>> leaf_hists;

    int n_c = static_cast<int>(cols.size());
    for (int d = 0; d < eff_d; ++d) {
      std::vector<int> leaf_cnt(n_leaves, 0);
      for (int k = 0; k < m_rows; ++k) leaf_cnt[leaf_of[k]]++;
      std::vector<std::vector<int>> leaf_rows(n_leaves);
      for (int l = 0; l < n_leaves; ++l) leaf_rows[l].reserve(leaf_cnt[l]);
      for (int k = 0; k < m_rows; ++k) leaf_rows[leaf_of[k]].push_back(k);

      leaf_hists.resize(n_leaves);
      if (d == 0) {
        build_histograms(grid, leaf_rows[0], cols, layout, rdata, leaf_hists[0], part_scratch, allow_inner_omp);
      } else {
        int prev_leaves = n_leaves >> 1;
        if (!allow_inner_omp || prev_leaves < 2 || m_rows < 8192) {
          for (int pl = 0; pl < prev_leaves; ++pl) {
            int l_ch = 2 * pl;
            int r_ch = 2 * pl + 1;
            bool left_smaller = (leaf_rows[l_ch].size() <= leaf_rows[r_ch].size());
            int small_ch = left_smaller ? l_ch : r_ch;
            int large_ch = left_smaller ? r_ch : l_ch;
            build_histograms(grid, leaf_rows[small_ch], cols, layout, rdata, leaf_hists[small_ch], part_scratch,
                             allow_inner_omp);
            leaf_hists[large_ch].resize(layout.total_slots);
            const auto& parent_h = prev_leaf_hists[pl];
            const auto& small_h = leaf_hists[small_ch];
            auto& large_h = leaf_hists[large_ch];
            for (size_t s = 0; s < layout.total_slots; ++s) {
              large_h[s].sub_from(parent_h[s], small_h[s], q_dim);
            }
          }
        } else {
          // Parallelize across child leaves at d >= 2
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1)
#endif
          for (int pl = 0; pl < prev_leaves; ++pl) {
            int l_ch = 2 * pl;
            int r_ch = 2 * pl + 1;
            bool left_smaller = (leaf_rows[l_ch].size() <= leaf_rows[r_ch].size());
            int small_ch = left_smaller ? l_ch : r_ch;
            int large_ch = left_smaller ? r_ch : l_ch;
            std::vector<BinAcc> local_scratch;
            build_histograms(grid, leaf_rows[small_ch], cols, layout, rdata, leaf_hists[small_ch], local_scratch, false);
            leaf_hists[large_ch].resize(layout.total_slots);
            const auto& parent_h = prev_leaf_hists[pl];
            const auto& small_h = leaf_hists[small_ch];
            auto& large_h = leaf_hists[large_ch];
            for (size_t s = 0; s < layout.total_slots; ++s) {
              large_h[s].sub_from(parent_h[s], small_h[s], q_dim);
            }
          }
        }
      }

      double lam_l_d = eff_lam_l * (1.0 + 0.15 * d);
      double lam_s_d = eff_lam_s * (1.0 + 0.35 * d);
      double gamma_pen = cfg.min_split_t2 * sigma2_root;

      std::vector<BinAcc> parents(n_leaves);
      std::vector<double> p_mu(static_cast<size_t>(n_leaves) * kMaxQ, 0.0);
      std::vector<double> parent_scores(n_leaves, -1e18);
      for (int l = 0; l < n_leaves; ++l) {
        parents[l].reset(q_dim);
        if (n_c > 0) {
          int nb0 = layout.col_nb[0];
          for (int s = 0; s <= nb0; ++s) parents[l].add_from(leaf_hists[l][s], q_dim);
        }
        double inv_Hp = 1.0 / std::max(1e-12, parents[l].H);
        double* mu_l = p_mu.data() + static_cast<size_t>(l) * kMaxQ;
        for (int m = 0; m < q_dim; ++m) mu_l[m] = parents[l].W[m] * inv_Hp;
        parent_scores[l] = eval_side_score(parents[l], mu_l, lam_l_d, lam_s_d, eff_min_hess, min_cnt);
      }

      struct ObvSplitCand {
        bool valid = false;
        int feature = -1;
        uint8_t thr = 0;
        bool miss_left = true;
        double gain = 0.0;
      };
      std::vector<ObvSplitCand> col_best(n_c);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) if (allow_inner_omp && n_c >= 4 && m_rows >= 1024)
#endif
      for (int ci = 0; ci < n_c; ++ci) {
        int j = cols[ci];
        if (feature_grid.cols[j].is_constant && !feature_grid.cols[j].has_missing) continue;
        int nb = layout.col_nb[ci];
        size_t col_miss_idx = layout.col_off[ci] + static_cast<size_t>(nb);
        bool has_miss = false;
        for (int l = 0; l < n_leaves; ++l) {
          if (leaf_hists[l][col_miss_idx].count > 0) {
            has_miss = true;
            break;
          }
        }
        if (nb <= 1 && !has_miss) continue;

        ObvSplitCand& cb = col_best[ci];
        int max_dir = has_miss ? 2 : 1;
        int max_b_split = has_miss ? (nb - 1) : (nb - 2);
        std::vector<BinAcc> lefts(n_leaves);
        for (int dir = 0; dir < max_dir; ++dir) {
          bool miss_left = (dir == 0);
          for (int l = 0; l < n_leaves; ++l) {
            lefts[l].reset(q_dim);
            if (miss_left) lefts[l].add_from(leaf_hists[l][col_miss_idx], q_dim);
          }

          for (int b = 0; b <= max_b_split; ++b) {
            double raw_gain = 0.0;
            int n_split = 0;
            for (int l = 0; l < n_leaves; ++l) {
              const BinAcc* col_h = leaf_hists[l].data() + layout.col_off[ci];
              if (col_h[b].count > 0) lefts[l].add_from(col_h[b], q_dim);
              int r_cnt = parents[l].count - lefts[l].count;
              double r_H = parents[l].H - lefts[l].H;
              if (lefts[l].count < min_cnt || r_cnt < min_cnt ||
                  lefts[l].H < eff_min_hess || r_H < eff_min_hess) continue;
              BinAcc right;
              right.sub_from(parents[l], lefts[l], q_dim);
              const double* mu_l = p_mu.data() + static_cast<size_t>(l) * kMaxQ;
              double sl = eval_side_score(lefts[l], mu_l, lam_l_d, lam_s_d, eff_min_hess, min_cnt);
              double sr = eval_side_score(right, mu_l, lam_l_d, lam_s_d, eff_min_hess, min_cnt);
              raw_gain += (sl + sr - parent_scores[l]);
              n_split++;
            }
            double level_pen = gamma_pen * (0.65 * static_cast<double>(n_split) + 0.35);
            double total_gain = raw_gain - level_pen;
            if (n_split > 0 && total_gain > cb.gain) {
              cb.valid = true;
              cb.feature = j;
              cb.thr = static_cast<uint8_t>(b);
              cb.miss_left = miss_left;
              cb.gain = total_gain;
            }
          }
        }
      }

      int best_f = -1;
      uint8_t best_b = 0;
      bool best_ml = true;
      double best_gain = 0.0;
      for (int ci = 0; ci < n_c; ++ci) {
        if (col_best[ci].valid && col_best[ci].gain > best_gain) {
          best_gain = col_best[ci].gain;
          best_f = col_best[ci].feature;
          best_b = col_best[ci].thr;
          best_ml = col_best[ci].miss_left;
        }
      }

      if (best_f < 0) break;
      out_knots.push_back(SplitKnot{best_f, best_b, 0.0f, best_gain, false});
      tree.obv_feature.push_back(best_f);
      tree.obv_bin_thr.push_back(best_b);
      tree.obv_miss_left.push_back(best_ml);

      const uint8_t* bcol = grid.bin_col(best_f);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) if (allow_inner_omp && m_rows >= 16384)
#endif
      for (int k = 0; k < m_rows; ++k) {
        uint8_t b = bcol[rdata[k].row_idx];
        bool go_left = (b == kMissingBin) ? best_ml : (b <= best_b);
        leaf_of[k] = (leaf_of[k] << 1) | (go_left ? 0 : 1);
      }
      prev_leaf_hists.swap(leaf_hists);
      n_leaves <<= 1;
    }

    tree.depth = static_cast<int>(tree.obv_feature.size());
    int final_leaves = 1 << tree.depth;
    tree.obv_leaf_b.assign(final_leaves, 0.0);
    tree.obv_leaf_u.assign(static_cast<size_t>(final_leaves) * std::max(1, q_dim), 0.0);

    std::vector<int> final_cnt(final_leaves, 0);
    for (int k = 0; k < m_rows; ++k) final_cnt[leaf_of[k]]++;
    std::vector<std::vector<int>> final_rows(final_leaves);
    for (int l = 0; l < final_leaves; ++l) final_rows[l].reserve(final_cnt[l]);
    for (int k = 0; k < m_rows; ++k) final_rows[leaf_of[k]].push_back(k);

    RegimeNode dummy_root;
    NodePrior zero_prior;
    NodePrior root_prior = compute_node_prior(root_stats, zero_prior,
                                              eff_lam_l, eff_lam_s, tau0, tau1, sigma2_root, false, dummy_root);

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) if (allow_inner_omp && final_leaves >= 4 && m_rows >= 4096)
#endif
    for (int l = 0; l < final_leaves; ++l) {
      if (final_rows[l].empty()) continue;
      RegimeNode leaf_nd;
      NodeStats leaf_st = compute_node_stats(final_rows[l], rdata, false);
      compute_node_prior(leaf_st, root_prior,
                         eff_lam_l * (1.0 + 0.15 * tree.depth),
                         eff_lam_s * (1.0 + 0.35 * tree.depth),
                         tau0, tau1, sigma2_root, true, leaf_nd, round_lr_scale);
      tree.obv_leaf_b[l] = leaf_nd.delta_b;
      for (int m = 0; m < q_dim; ++m) tree.obv_leaf_u[static_cast<size_t>(l) * q_dim + m] = leaf_nd.delta_u[m];
    }
  }
};

} // namespace tabweave

#endif // TABWEAVE_REGIME_TREES_HPP
