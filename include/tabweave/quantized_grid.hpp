#ifndef TABWEAVE_QUANTIZED_GRID_HPP
#define TABWEAVE_QUANTIZED_GRID_HPP

#include "math_primitives.hpp"
#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace tabweave {

constexpr uint8_t kMissingBin = 255;

struct ColumnSummary {
  double finite_mean = 0.0;
  double finite_sd = 1.0;
  double median = 0.0;
  double iqr_scale = 1.0;
  double center = 0.0;
  double inv_scale = 1.0;
  double missing_frac = 0.0;
  bool has_missing = false;
  bool is_constant = false;
  int n_bins = 1;
  int n_unique = 0;
  bool is_discrete = false;
  bool is_hi_card_int = false;
  int hi_card_idx = -1;
  std::vector<int64_t> hi_card_keys;
  std::vector<double> edges; // length n_bins + 1, strictly increasing
};

struct SplitKnot {
  int col = 0;
  uint8_t bin = 0;
  float threshold_z = 0.0f;
  double gain_score = 0.0;
  bool is_cat = false;
};

struct EncodedGrid {
  int n_rows = 0;
  int n_cols = 0;
  int n_miss_cols = 0;
  int n_hi_card_cols = 0;

  // Column-major (n_rows x n_cols)
  std::vector<uint8_t> bins;
  Eigen::MatrixXf fracs;    // intra-bin fraction in [0, 1]
  Eigen::MatrixXf z_soft;   // smoothly clipped standardized values, 0.0f for NaN
  Eigen::MatrixXf miss_ind; // (n_rows x n_miss_cols), 1.0f if missing else 0.0f
  std::vector<int16_t> hi_card_slots; // column-major (n_rows x n_hi_card_cols), -1 if unseen/missing

  const uint8_t* bin_col(int j) const noexcept {
    return bins.data() + static_cast<size_t>(j) * static_cast<size_t>(n_rows);
  }
  uint8_t* bin_col(int j) noexcept {
    return bins.data() + static_cast<size_t>(j) * static_cast<size_t>(n_rows);
  }
  const int16_t* hi_card_col(int hi_idx) const noexcept {
    return hi_card_slots.data() + static_cast<size_t>(hi_idx) * static_cast<size_t>(n_rows);
  }
  int16_t* hi_card_col(int hi_idx) noexcept {
    return hi_card_slots.data() + static_cast<size_t>(hi_idx) * static_cast<size_t>(n_rows);
  }
};

class DualFeatureGrid {
public:
  int n_cols = 0;
  int max_bins = 254;
  double soft_clip_bound = 8.0;
  std::vector<ColumnSummary> cols;
  std::vector<int> missing_cols; // raw column indices that have missingness in train
  std::vector<int> hi_card_cols; // raw column indices with high-cardinality integer categories
  std::vector<SplitKnot> discovered_knots;
  std::vector<double> feat_gain_totals;

  void fit(const double* X_col_major, int N, int D, int max_b = 254, int max_sample = 0) {
    cols.clear();
    missing_cols.clear();
    hi_card_cols.clear();
    discovered_knots.clear();
    feat_gain_totals.clear();
    if (N <= 0 || D <= 0) {
      n_cols = 0;
      return;
    }
    n_cols = D;
    max_bins = std::clamp(std::min(max_b, std::max(32, N / 4)), 4, 254);
    cols.assign(D, ColumnSummary{});
    feat_gain_totals.assign(D, 0.0);
    const int n_scan = (max_sample > 0 && N > max_sample) ? max_sample : N;

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) if (D >= 2 && n_scan >= 256)
#endif
    for (int j = 0; j < D; ++j) {
      std::vector<double> vals;
      vals.reserve(n_scan);
      const double* col_ptr = X_col_major + static_cast<size_t>(j) * static_cast<size_t>(N);
      int n_miss = 0;
      double sum = 0.0;
      bool all_int = true;
      for (int si = 0; si < n_scan; ++si) {
        int i = (n_scan == N) ? si : static_cast<int>((static_cast<int64_t>(si) * N) / n_scan);
        double v = col_ptr[i];
        if (std::isfinite(v)) {
          vals.push_back(v);
          sum += v;
          if (all_int && (std::abs(v - std::round(v)) > 1e-9 || std::abs(v) > 9e15)) {
            all_int = false;
          }
        } else {
          ++n_miss;
        }
      }

      ColumnSummary& cs = cols[j];
      cs.missing_frac = static_cast<double>(n_miss) / static_cast<double>(n_scan);
      cs.has_missing = (n_miss > 0);

      int nf = static_cast<int>(vals.size());
      if (nf == 0) {
        cs.is_constant = true;
        cs.n_bins = 1;
        cs.edges = {-1.0, 1.0};
        continue;
      }

      std::sort(vals.begin(), vals.end());
      double q25 = vals[static_cast<size_t>(0.25 * (nf - 1))];
      double med = vals[static_cast<size_t>(0.50 * (nf - 1))];
      double q75 = vals[static_cast<size_t>(0.75 * (nf - 1))];
      double iqr_s = (q75 - q25) / 1.3489795003921634;
      if (!std::isfinite(iqr_s) || iqr_s < 0.0) iqr_s = 0.0;

      double mean = sum / static_cast<double>(nf);
      if (!std::isfinite(mean)) mean = med;
      double max_abs_dev = std::max(std::abs(vals.front() - mean), std::abs(vals.back() - mean));
      double sd = 1.0;
      if (nf > 1 && std::isfinite(max_abs_dev) && max_abs_dev > 0.0) {
        double inv_m = 1.0 / max_abs_dev;
        double ss_norm = 0.0;
        for (int i = 0; i < nf; ++i) {
          double d = (vals[i] - mean) * inv_m;
          ss_norm += d * d;
        }
        sd = max_abs_dev * std::sqrt(ss_norm / static_cast<double>(nf - 1));
      }
      if (!std::isfinite(sd) || sd < 1e-12) {
        sd = (std::isfinite(iqr_s) && iqr_s > 1e-12) ? iqr_s : 1.0;
      }

      cs.finite_mean = mean;
      cs.finite_sd = sd;
      cs.median = med;
      cs.iqr_scale = iqr_s;

      // Blend robust center/scale when heavy tails exist; preserve exact z-score for binary/sparse cols
      bool heavy_tail = (iqr_s > 1e-8) && ((sd / iqr_s) > 3.5);
      cs.center = (heavy_tail && std::abs(mean - med) > 1.5 * iqr_s) ? med : mean;
      double use_scale = heavy_tail ? std::max(iqr_s, sd * 0.15) : sd;
      cs.is_constant = (vals.back() - vals.front()) < 1e-12;
      cs.inv_scale = cs.is_constant ? 1.0 : (1.0 / std::max(1e-8, use_scale));

      // Build quantile / unique-value bin edges
      if (cs.is_constant) {
        cs.n_bins = 1;
        cs.edges = {vals.front() - 0.5, vals.front() + 0.5};
      } else {
        std::vector<double> uniq;
        uniq.reserve(std::min(nf, max_bins + 2));
        double last_u = vals[0];
        uniq.push_back(last_u);
        for (int i = 1; i < nf; ++i) {
          if (vals[i] - last_u > 1e-11) {
            last_u = vals[i];
            uniq.push_back(last_u);
            if (static_cast<int>(uniq.size()) > max_bins + 1) break;
          }
        }

        if (static_cast<int>(uniq.size()) <= max_bins) {
          cs.n_unique = static_cast<int>(uniq.size());
          cs.is_discrete = (cs.n_unique >= 3 && cs.n_unique <= 32) ||
                           (all_int && cs.n_unique >= 33 && cs.n_unique <= max_bins &&
                            nf >= 5 * cs.n_unique && N >= 300);
          cs.edges.reserve(uniq.size() + 1);
          cs.edges.push_back(uniq.front() - 1.0);
          for (size_t k = 0; k + 1 < uniq.size(); ++k) {
            cs.edges.push_back(uniq[k] + 0.5 * (uniq[k + 1] - uniq[k]));
          }
          cs.edges.push_back(uniq.back() + 1.0);
        } else {
          cs.n_unique = static_cast<int>(uniq.size());
          cs.is_discrete = false;
          if (all_int && N >= 1000) {
            std::vector<int64_t> hi_keys;
            hi_keys.reserve(2050);
            int64_t prev_k = static_cast<int64_t>(std::llround(vals[0]));
            hi_keys.push_back(prev_k);
            for (int i = 1; i < nf; ++i) {
              int64_t kv = static_cast<int64_t>(std::llround(vals[i]));
              if (kv != prev_k) {
                hi_keys.push_back(kv);
                prev_k = kv;
                if (hi_keys.size() > 2048u) break;
              }
            }
            int n_hk = static_cast<int>(hi_keys.size());
            if (n_hk > max_bins && n_hk <= 2048 && nf >= 5 * n_hk) {
              cs.is_hi_card_int = true;
              cs.n_unique = n_hk;
              cs.hi_card_keys = std::move(hi_keys);
            }
          }
          cs.edges.reserve(max_bins + 1);
          cs.edges.push_back(vals.front());
          for (int b = 1; b < max_bins; ++b) {
            double pos = static_cast<double>(b) * static_cast<double>(nf - 1) / static_cast<double>(max_bins);
            size_t idx = static_cast<size_t>(pos);
            double frac = pos - static_cast<double>(idx);
            double qv = (idx + 1 < static_cast<size_t>(nf))
                            ? (vals[idx] * (1.0 - frac) + vals[idx + 1] * frac)
                            : vals[idx];
            if (qv - cs.edges.back() > 1e-10) {
              cs.edges.push_back(qv);
            }
          }
          if (vals.back() - cs.edges.back() > 1e-10) {
            cs.edges.push_back(vals.back());
          } else if (cs.edges.size() == 1u) {
            cs.edges.push_back(vals.back() + 1e-9);
          } else {
            cs.edges.back() = vals.back() + 1e-9;
          }
          // Recover tail/bulk quantiles if a heavy boundary mode collapsed quantile binning to 1 bin
          if (cs.edges.size() == 2u && !cs.is_constant && max_bins >= 3) {
            std::vector<double> extra_edges;
            extra_edges.push_back(cs.edges.front());
            if (vals.front() == q25) {
              auto it_tail = std::upper_bound(vals.begin(), vals.end(), vals.front() + 1e-10);
              if (it_tail != vals.end()) {
                size_t k_tail = static_cast<size_t>(it_tail - vals.begin());
                size_t n_tail = static_cast<size_t>(nf) - k_tail;
                extra_edges.push_back(vals.front() + 0.5 * (*it_tail - vals.front()));
                int n_sub = std::min(max_bins - 2, std::max(1, static_cast<int>(n_tail / 16)));
                for (int b = 1; b < n_sub; ++b) {
                  double pos = static_cast<double>(k_tail) +
                               static_cast<double>(b) * static_cast<double>(n_tail - 1) / static_cast<double>(n_sub);
                  size_t idx = static_cast<size_t>(pos);
                  double frac = pos - static_cast<double>(idx);
                  double qv = (idx + 1 < static_cast<size_t>(nf))
                                  ? (vals[idx] * (1.0 - frac) + vals[idx + 1] * frac)
                                  : vals[idx];
                  if (qv - extra_edges.back() > 1e-10) extra_edges.push_back(qv);
                }
              }
            } else if (vals.back() == q75) {
              auto it_head_end = std::lower_bound(vals.begin(), vals.end(), vals.back() - 1e-10);
              if (it_head_end != vals.begin()) {
                size_t n_head = static_cast<size_t>(it_head_end - vals.begin());
                int n_sub = std::min(max_bins - 2, std::max(1, static_cast<int>(n_head / 16)));
                for (int b = 1; b < n_sub; ++b) {
                  double pos = static_cast<double>(b) * static_cast<double>(n_head - 1) / static_cast<double>(n_sub);
                  size_t idx = static_cast<size_t>(pos);
                  double frac = pos - static_cast<double>(idx);
                  double qv = (idx + 1 < n_head) ? (vals[idx] * (1.0 - frac) + vals[idx + 1] * frac) : vals[idx];
                  if (qv - extra_edges.back() > 1e-10) extra_edges.push_back(qv);
                }
                double bulk_split = vals[n_head - 1] + 0.5 * (vals.back() - vals[n_head - 1]);
                if (bulk_split - extra_edges.back() > 1e-10) extra_edges.push_back(bulk_split);
              }
            }
            if (vals.back() - extra_edges.back() > 1e-10) {
              extra_edges.push_back(vals.back());
            } else if (extra_edges.size() == 1u) {
              extra_edges.push_back(vals.back() + 1e-9);
            } else {
              extra_edges.back() = vals.back() + 1e-9;
            }
            if (extra_edges.size() > cs.edges.size()) cs.edges = std::move(extra_edges);
          }
        }
        cs.n_bins = std::max(1, static_cast<int>(cs.edges.size()) - 1);
      }
    }

    for (int j = 0; j < D; ++j) {
      if (cols[j].has_missing) {
        missing_cols.push_back(j);
      }
      if (cols[j].is_hi_card_int) {
        cols[j].hi_card_idx = static_cast<int>(hi_card_cols.size());
        hi_card_cols.push_back(j);
      }
    }
  }

  void fit_subsampled(const double* X_col_major, int N, int D, int max_b = 128, int max_sample = 65536) {
    fit(X_col_major, N, D, max_b, max_sample);
  }

  EncodedGrid encode(const double* X_col_major, int N, int D, bool bins_only = false) const {
    EncodedGrid out;
    out.n_rows = N;
    out.n_cols = n_cols;
    out.n_miss_cols = bins_only ? 0 : static_cast<int>(missing_cols.size());
    out.n_hi_card_cols = bins_only ? 0 : static_cast<int>(hi_card_cols.size());
    if (N <= 0 || n_cols <= 0) return out;

    out.bins.assign(static_cast<size_t>(N) * static_cast<size_t>(n_cols), 0);
    if (!bins_only) {
      out.fracs.resize(N, n_cols);
      out.z_soft.resize(N, n_cols);
      if (out.n_miss_cols > 0) {
        out.miss_ind.resize(N, out.n_miss_cols);
      }
      if (out.n_hi_card_cols > 0) {
        out.hi_card_slots.assign(static_cast<size_t>(N) * static_cast<size_t>(out.n_hi_card_cols), -1);
      }
    }

    int d_use = std::min(D, n_cols);

    std::vector<int> col_to_miss_idx;
    if (!bins_only) {
      col_to_miss_idx.assign(n_cols, -1);
      for (int m = 0; m < out.n_miss_cols; ++m) {
        col_to_miss_idx[missing_cols[m]] = m;
      }
    }

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) if (n_cols >= 2 && static_cast<size_t>(N) * n_cols >= 4096u)
#endif
    for (int j = 0; j < n_cols; ++j) {
      const ColumnSummary& cs = cols[j];
      uint8_t* dst_bin = out.bin_col(j);
      float* dst_frac = bins_only ? nullptr : out.fracs.col(j).data();
      float* dst_z = bins_only ? nullptr : out.z_soft.col(j).data();
      int miss_idx = bins_only ? -1 : col_to_miss_idx[j];
      float* dst_miss = (miss_idx >= 0) ? out.miss_ind.col(miss_idx).data() : nullptr;
      int16_t* dst_hi = (!bins_only && cs.is_hi_card_int && cs.hi_card_idx >= 0) ? out.hi_card_col(cs.hi_card_idx) : nullptr;

      if (j >= d_use) {
        std::fill(dst_bin, dst_bin + N, kMissingBin);
        if (dst_frac) std::fill(dst_frac, dst_frac + N, 0.0f);
        if (dst_z) std::fill(dst_z, dst_z + N, 0.0f);
        if (dst_miss) std::fill(dst_miss, dst_miss + N, 1.0f);
        if (dst_hi) std::fill(dst_hi, dst_hi + N, static_cast<int16_t>(-1));
        continue;
      }

      const double* src = X_col_major + static_cast<size_t>(j) * static_cast<size_t>(N);
      int nb = cs.n_bins;
      const double* ed = cs.edges.data();

      for (int i = 0; i < N; ++i) {
        double v = src[i];
        if (!std::isfinite(v)) {
          dst_bin[i] = kMissingBin;
          if (dst_frac) dst_frac[i] = 0.0f;
          if (dst_z) dst_z[i] = 0.0f;
          if (dst_miss) dst_miss[i] = 1.0f;
          if (dst_hi) dst_hi[i] = -1;
          continue;
        }
        if (dst_miss) dst_miss[i] = 0.0f;
        if (dst_hi) {
          double vr = std::round(v);
          if (std::abs(v - vr) < 1e-6 && std::abs(vr) <= 9e15) {
            int64_t kv = static_cast<int64_t>(std::llround(vr));
            auto it_k = std::lower_bound(cs.hi_card_keys.begin(), cs.hi_card_keys.end(), kv);
            dst_hi[i] = (it_k != cs.hi_card_keys.end() && *it_k == kv)
                            ? static_cast<int16_t>(it_k - cs.hi_card_keys.begin())
                            : static_cast<int16_t>(-2);
          } else {
            dst_hi[i] = -2;
          }
        }

        if (dst_z) {
          double z_raw = (v - cs.center) * cs.inv_scale;
          dst_z[i] = static_cast<float>(math::soft_clip(z_raw, soft_clip_bound));
        }

        if (nb <= 1) {
          dst_bin[i] = 0;
          if (dst_frac) dst_frac[i] = 0.5f;
        } else if (v <= ed[0]) {
          dst_bin[i] = 0;
          if (dst_frac) dst_frac[i] = 0.0f;
        } else if (v >= ed[nb]) {
          dst_bin[i] = static_cast<uint8_t>(nb - 1);
          if (dst_frac) dst_frac[i] = 1.0f;
        } else {
          const double* it = std::upper_bound(ed + 1, ed + nb, v);
          int b = static_cast<int>(it - ed) - 1;
          b = std::clamp(b, 0, nb - 1);
          dst_bin[i] = static_cast<uint8_t>(b);
          if (dst_frac) {
            double width = ed[b + 1] - ed[b];
            double f = (width > 1e-12) ? ((v - ed[b]) / width) : 0.5;
            dst_frac[i] = static_cast<float>(std::clamp(f, 0.0, 1.0));
          }
        }
      }
    }
    return out;
  }

  void mark_feature_gain(int col, double gain) {
    if (col < 0 || col >= n_cols || !std::isfinite(gain) || gain <= 0.0) return;
    if (static_cast<int>(feat_gain_totals.size()) != n_cols) feat_gain_totals.assign(n_cols, 0.0);
    feat_gain_totals[col] += gain;
  }

  // Record high-gain discrete tree split threshold as a continuous hinge knot candidate
  void mark_split_knot(int col, uint8_t bin, double gain) {
    if (col < 0 || col >= n_cols || !std::isfinite(gain) || gain <= 0.0) return;
    mark_feature_gain(col, gain);
    const ColumnSummary& cs = cols[col];
    if (cs.n_bins <= 1 || static_cast<int>(bin) >= cs.n_bins - 1) return;
    int b = static_cast<int>(bin);
    double thr_raw = cs.edges[b + 1];
    float thr_z = static_cast<float>(math::soft_clip((thr_raw - cs.center) * cs.inv_scale, soft_clip_bound));

    for (auto& kn : discovered_knots) {
      if (kn.col == col && kn.bin == static_cast<uint8_t>(b)) {
        kn.gain_score += gain;
        return;
      }
    }
    discovered_knots.push_back(SplitKnot{col, static_cast<uint8_t>(b), thr_z, gain, false});
  }

  std::vector<SplitKnot> top_knots(int max_knots) const {
    if (max_knots <= 0) return {};
    std::vector<SplitKnot> sorted = discovered_knots;
    std::sort(sorted.begin(), sorted.end(), [](const SplitKnot& a, const SplitKnot& b) {
      if (a.gain_score != b.gain_score) return a.gain_score > b.gain_score;
      return (a.col != b.col) ? (a.col < b.col) : (a.bin < b.bin);
    });
    if (static_cast<int>(sorted.size()) > max_knots) {
      sorted.resize(max_knots);
    }
    return sorted;
  }
};

// Strictly out-of-fold Empirical-Bayes target statistics for low, medium, and high-cardinality discrete columns
struct DiscreteTargetEncoder {
  int n_te_cols = 0;
  int n_channels = 1;
  std::vector<int> source_cols;
  std::vector<int> hi_card_slot_idx; // -1 for bin_col-backed columns, else index in EncodedGrid::hi_card_slots
  std::vector<int> num_slots;
  std::vector<std::vector<double>> slot_lookup;
  Eigen::VectorXd te_mean;
  Eigen::VectorXd te_inv_std;
  Eigen::MatrixXf train_oof_te;

  void fit(const DualFeatureGrid& grid_spec, const EncodedGrid& grid,
           const std::vector<double>& y_work, TaskType task, int out_dim,
           const std::vector<int>* shared_fold = nullptr, int shared_k = 0) {
    n_te_cols = 0;
    source_cols.clear();
    hi_card_slot_idx.clear();
    num_slots.clear();
    slot_lookup.clear();
    te_mean.resize(0);
    te_inv_std.resize(0);
    train_oof_te.resize(0, 0);

    const int N = grid.n_rows;
    const int D = grid.n_cols;
    if (N < 60 || D <= 0) return;

    n_channels = (task == TaskType::Multiclass) ? std::min(std::max(2, out_dim), 6) : 1;
    Eigen::MatrixXd Y_ch(N, n_channels);
    if (task == TaskType::Multiclass) {
      Y_ch.setZero();
      for (int i = 0; i < N; ++i) {
        int cls = static_cast<int>(std::llround(y_work[i]));
        if (cls >= 0 && cls < n_channels) Y_ch(i, cls) = 1.0;
      }
    } else {
      for (int i = 0; i < N; ++i) Y_ch(i, 0) = y_work[i];
    }

    int k_cv_use = 5;
    std::vector<int> row_fold(N);
    if (shared_fold != nullptr && static_cast<int>(shared_fold->size()) == N && shared_k >= 2 && shared_k <= 5) {
      k_cv_use = shared_k;
      for (int i = 0; i < N; ++i) {
        row_fold[i] = std::clamp((*shared_fold)[i], 0, k_cv_use - 1);
      }
    } else {
      for (int i = 0; i < N; ++i) {
        uint64_t h = static_cast<uint64_t>(i + 1) * 0x9e3779b97f4a7c15ULL;
        row_fold[i] = static_cast<int>((h >> 32) % static_cast<uint64_t>(k_cv_use));
      }
    }
    double tot_y_sum[6] = {0.0};
    double fold_y_sum[5][6] = {};
    int fold_n[5] = {};
    double y_var[6] = {0.0};
    double y_mean_ch[6] = {0.0};

    for (int i = 0; i < N; ++i) {
      int f = row_fold[i];
      fold_n[f]++;
      for (int ch = 0; ch < n_channels; ++ch) {
        double v = Y_ch(i, ch);
        tot_y_sum[ch] += v;
        fold_y_sum[f][ch] += v;
      }
    }
    for (int ch = 0; ch < n_channels; ++ch) {
      double ym = tot_y_sum[ch] / static_cast<double>(N);
      y_mean_ch[ch] = ym;
      double s = 0.0;
      for (int i = 0; i < N; ++i) {
        double d = Y_ch(i, ch) - ym;
        s += d * d;
      }
      y_var[ch] = s;
    }

    struct Candidate {
      int col = 0;
      int hi_idx = -1;
      int ch = 0;
      int n_slots = 1;
      double r2_oof = 0.0;
      std::vector<double> oof_vals;
      std::vector<double> lookup;
    };
    std::vector<Candidate> cands;
    auto cand_better = [](const Candidate& a, const Candidate& b) {
      if (a.r2_oof != b.r2_oof) return a.r2_oof > b.r2_oof;
      return (a.col != b.col) ? (a.col < b.col) : (a.ch < b.ch);
    };
    std::vector<double> oof_buf(N, 0.0);
    const double r2_thresh = 2.5 / static_cast<double>(N);

    for (int j = 0; j < D && j < static_cast<int>(grid_spec.cols.size()); ++j) {
      const ColumnSummary& cs = grid_spec.cols[j];
      const bool use_bin = (cs.is_discrete && cs.n_bins >= 3);
      const bool use_hi = (cs.is_hi_card_int && cs.hi_card_idx >= 0 && !cs.hi_card_keys.empty());
      if (!use_bin && !use_hi) continue;

      int nb = use_hi ? static_cast<int>(cs.hi_card_keys.size()) : std::min(cs.n_bins, 254);
      int ns = nb + 1;
      int hi_idx = use_hi ? cs.hi_card_idx : -1;

      std::vector<int> slots(N);
      std::vector<int> tot_cnt(ns, 0);
      std::vector<std::vector<int>> fold_cnt(k_cv_use, std::vector<int>(ns, 0));
      if (use_hi) {
        const int16_t* hcol = grid.hi_card_col(hi_idx);
        for (int i = 0; i < N; ++i) {
          int16_t hv = hcol[i];
          int s = (hv >= 0 && hv < nb) ? static_cast<int>(hv) : nb;
          slots[i] = s;
          tot_cnt[s]++;
          fold_cnt[row_fold[i]][s]++;
        }
      } else {
        const uint8_t* bcol = grid.bin_col(j);
        for (int i = 0; i < N; ++i) {
          uint8_t b = bcol[i];
          int s = (b == kMissingBin) ? nb : std::min(static_cast<int>(b), nb - 1);
          slots[i] = s;
          tot_cnt[s]++;
          fold_cnt[row_fold[i]][s]++;
        }
      }

      const double prior_w = (nb > 32) ? 20.0 : 12.0;
      const double col_r2_thresh = (nb > 32) ? std::max(r2_thresh, 0.002) : r2_thresh;

      for (int ch = 0; ch < n_channels; ++ch) {
        if (y_var[ch] < 1e-12) continue;
        std::vector<double> tot_sum(ns, 0.0);
        std::vector<std::vector<double>> fold_sum(k_cv_use, std::vector<double>(ns, 0.0));
        const double* yc = Y_ch.col(ch).data();
        for (int i = 0; i < N; ++i) {
          int s = slots[i];
          double v = yc[i];
          tot_sum[s] += v;
          fold_sum[row_fold[i]][s] += v;
        }

        double sum_o = 0.0;
        for (int i = 0; i < N; ++i) {
          int f = row_fold[i];
          int s = slots[i];
          int tr_n = N - fold_n[f];
          double prior = (tr_n > 0) ? ((tot_y_sum[ch] - fold_y_sum[f][ch]) / static_cast<double>(tr_n)) : y_mean_ch[ch];
          int tr_c = 0;
          double tr_s = 0.0;
          for (int gf = 0; gf < k_cv_use; ++gf) {
            if (gf != f) {
              tr_c += fold_cnt[gf][s];
              tr_s += fold_sum[gf][s];
            }
          }
          double ev = (tr_s + prior_w * prior) / (static_cast<double>(tr_c) + prior_w) - prior;
          oof_buf[i] = ev;
          sum_o += ev;
        }

        double mean_o = sum_o / static_cast<double>(N);
        double var_o = 0.0, cov = 0.0;
        double ym = y_mean_ch[ch];
        for (int i = 0; i < N; ++i) {
          double do_i = oof_buf[i] - mean_o;
          var_o += do_i * do_i;
          cov += do_i * (yc[i] - ym);
        }
        if (cov <= 0.0 || var_o <= 1e-12) continue;
        double r2 = (cov * cov) / (var_o * y_var[ch]);
        if (!std::isfinite(r2) || r2 <= col_r2_thresh) continue;
        if (cands.size() >= 12) {
          const Candidate& worst = cands.back();
          bool beats_worst = (r2 != worst.r2_oof) ? (r2 > worst.r2_oof)
                                                  : ((j != worst.col) ? (j < worst.col) : (ch < worst.ch));
          if (!beats_worst) continue;
        }

        Candidate cd;
        cd.col = j;
        cd.hi_idx = hi_idx;
        cd.ch = ch;
        cd.n_slots = ns;
        cd.r2_oof = r2;
        cd.oof_vals = oof_buf;
        cd.lookup.resize(ns, 0.0);

        double full_prior = y_mean_ch[ch];
        for (int s = 0; s < ns; ++s) {
          if (tot_cnt[s] > 0) {
            cd.lookup[s] = (tot_sum[s] + prior_w * full_prior) / (static_cast<double>(tot_cnt[s]) + prior_w) - full_prior;
          } else {
            cd.lookup[s] = 0.0;
          }
        }
        auto pos = std::upper_bound(cands.begin(), cands.end(), cd, cand_better);
        cands.insert(pos, std::move(cd));
        if (cands.size() > 12) cands.pop_back();
      }
    }

    if (cands.empty()) return;

    const int keep = std::min(12, static_cast<int>(cands.size()));
    n_te_cols = keep;
    source_cols.resize(keep);
    hi_card_slot_idx.resize(keep);
    num_slots.resize(keep);
    slot_lookup.resize(keep);
    te_mean = Eigen::VectorXd::Zero(keep);
    te_inv_std = Eigen::VectorXd::Ones(keep);
    train_oof_te.resize(N, keep);

    for (int u = 0; u < keep; ++u) {
      source_cols[u] = cands[u].col;
      hi_card_slot_idx[u] = cands[u].hi_idx;
      num_slots[u] = cands[u].n_slots;
      slot_lookup[u] = std::move(cands[u].lookup);

      const auto& ov = cands[u].oof_vals;
      double s = 0.0;
      for (int i = 0; i < N; ++i) s += ov[i];
      double mu = s / static_cast<double>(N);
      double ss = 0.0;
      for (int i = 0; i < N; ++i) {
        double d = ov[i] - mu;
        ss += d * d;
      }
      double sd = (N > 1) ? std::sqrt(ss / static_cast<double>(N - 1)) : 1.0;
      double inv_s = (sd > 1e-6 && std::isfinite(sd)) ? (1.0 / sd) : 1.0;
      te_mean(u) = mu;
      te_inv_std(u) = inv_s;

      float* dst = train_oof_te.col(u).data();
      for (int i = 0; i < N; ++i) {
        dst[i] = math::soft_clip_f(static_cast<float>((ov[i] - mu) * inv_s), 6.0f);
      }
    }
  }

  Eigen::MatrixXf encode(const EncodedGrid& grid, bool use_cached_train_oof = false) const {
    const int N = grid.n_rows;
    if (n_te_cols <= 0 || N <= 0) return Eigen::MatrixXf(N, 0);
    if (use_cached_train_oof && train_oof_te.rows() == N && train_oof_te.cols() == n_te_cols) {
      return train_oof_te;
    }

    Eigen::MatrixXf out(N, n_te_cols);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n_te_cols >= 2 && N >= 256)
#endif
    for (int u = 0; u < n_te_cols; ++u) {
      const int hi_idx = (u < static_cast<int>(hi_card_slot_idx.size())) ? hi_card_slot_idx[u] : -1;
      const int ns = num_slots[u];
      const double* lk = slot_lookup[u].data();
      const double mu = te_mean(u);
      const double inv_s = te_inv_std(u);
      float* dst = out.col(u).data();
      if (hi_idx >= 0 && hi_idx < grid.n_hi_card_cols) {
        const int16_t* hcol = grid.hi_card_col(hi_idx);
        for (int i = 0; i < N; ++i) {
          int16_t hv = hcol[i];
          double raw_v;
          if (hv == -2) {
            raw_v = 0.0;
          } else {
            int slot = (hv >= 0 && hv < ns - 1) ? static_cast<int>(hv) : (ns - 1);
            raw_v = lk[slot];
          }
          dst[i] = math::soft_clip_f(static_cast<float>((raw_v - mu) * inv_s), 6.0f);
        }
      } else {
        const uint8_t* bcol = grid.bin_col(source_cols[u]);
        for (int i = 0; i < N; ++i) {
          uint8_t b = bcol[i];
          int slot = (b == kMissingBin) ? (ns - 1) : std::min(static_cast<int>(b), ns - 2);
          dst[i] = math::soft_clip_f(static_cast<float>((lk[slot] - mu) * inv_s), 6.0f);
        }
      }
    }
    return out;
  }
};

} // namespace tabweave

#endif // TABWEAVE_QUANTIZED_GRID_HPP
