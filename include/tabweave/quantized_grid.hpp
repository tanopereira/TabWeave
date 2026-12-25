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
  bool is_categorical = false;
  bool is_hi_card_int = false;
  int hi_card_idx = -1;
  std::vector<int64_t> hi_card_keys;
  std::vector<double> edges; // length n_bins + 1, strictly increasing
  bool use_skew_warp = false;
  double warp_center = 0.0;
  double warp_inv_scale = 1.0;

  inline double transform_z(double v, double clip_bound) const noexcept {
    double z = (v - center) * inv_scale;
    if (use_skew_warp) {
      double w = (z >= 0.0) ? std::log1p(z) : -std::log1p(-z);
      z = (w - warp_center) * warp_inv_scale;
    }
    return math::soft_clip(z, clip_bound);
  }
};

struct SplitKnot {
  int col = 0;
  uint8_t bin = 0;
  float threshold_z = 0.0f;
  double gain_score = 0.0;
  bool is_cat = false;
  int n_hits = 1; // transient recurrence count for CLARIS cliff-audit prioritization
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
  std::vector<uint8_t> explicit_cat_mask; // 1 if explicitly marked nominal categorical
  std::vector<SplitKnot> discovered_knots;
  std::vector<double> feat_gain_totals;

  void fit(const double* X_col_major, int N, int D, int max_b = 254, int max_sample = 0,
           const std::vector<int>* explicit_cat_cols = nullptr) {
    cols.clear();
    missing_cols.clear();
    hi_card_cols.clear();
    explicit_cat_mask.clear();
    discovered_knots.clear();
    feat_gain_totals.clear();
    if (N <= 0 || D <= 0) {
      n_cols = 0;
      return;
    }
    n_cols = D;
    max_bins = std::clamp(std::min(max_b, std::max(64, N / 2)), 4, 254);
    cols.assign(D, ColumnSummary{});
    explicit_cat_mask.assign(D, 0u);
    if (explicit_cat_cols) {
      for (int cj : *explicit_cat_cols) {
        if (cj >= 0 && cj < D) explicit_cat_mask[cj] = 1u;
      }
    }
    feat_gain_totals.assign(D, 0.0);
    const bool has_explicit_cats = (explicit_cat_cols != nullptr && !explicit_cat_cols->empty());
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
      cs.is_categorical = (explicit_cat_mask[j] != 0u);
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

      // Blend robust center/scale when heavy tails exist; handle zero-IQR (e.g. >=75% zeros) via non-median spread
      const double rel_tol = 1e-11 * std::max(1.0, std::abs(med));
      bool heavy_tail = (iqr_s > rel_tol) && ((sd / iqr_s) > 3.5);
      bool zero_iqr_skew = false;
      if (iqr_s <= rel_tol && sd > rel_tol && !cs.is_categorical) {
        std::vector<double> nm_vals;
        nm_vals.reserve(nf / 2 + 1);
        for (int i = 0; i < nf; ++i) {
          if (std::abs(vals[i] - med) > rel_tol) nm_vals.push_back(vals[i]);
        }
        if (nm_vals.size() >= 8u) {
          double nm_q25 = nm_vals[static_cast<size_t>(0.25 * (nm_vals.size() - 1))];
          double nm_q75 = nm_vals[static_cast<size_t>(0.75 * (nm_vals.size() - 1))];
          double iqr_pos = (nm_q75 - nm_q25) / 1.3489795003921634;
          if (std::isfinite(iqr_pos) && iqr_pos > rel_tol && (sd / iqr_pos) > 4.0) {
            iqr_s = iqr_pos;
            cs.iqr_scale = iqr_pos;
            heavy_tail = true;
            zero_iqr_skew = true;
          }
        }
      }
      cs.center = (heavy_tail && std::abs(mean - med) > 1.5 * iqr_s) ? med : mean;
      double use_scale = heavy_tail ? std::max(iqr_s, sd * (zero_iqr_skew ? 0.20 : 0.15)) : sd;
      cs.is_constant = (vals.back() - vals.front()) < 1e-12 * std::max(1.0, std::abs(med));
      cs.inv_scale = cs.is_constant ? 1.0 : (1.0 / std::max(1e-8 * std::max(1.0, std::abs(med)), use_scale));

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
          if (vals[i] - last_u > rel_tol) {
            last_u = vals[i];
            uniq.push_back(last_u);
            if (static_cast<int>(uniq.size()) > max_bins + 1) break;
          }
        }

        if (static_cast<int>(uniq.size()) <= max_bins) {
          cs.n_unique = static_cast<int>(uniq.size());
          cs.is_discrete = cs.is_categorical
                               ? (cs.n_unique >= 2)
                               : ((cs.n_unique >= 3 && cs.n_unique <= 64) ||
                                  (all_int && cs.n_unique >= 65 && cs.n_unique <= max_bins &&
                                   nf >= 5 * cs.n_unique && N >= 300));
          cs.edges.reserve(uniq.size() + 1);
          cs.edges.push_back(uniq.front() - 1.0);
          for (size_t k = 0; k + 1 < uniq.size(); ++k) {
            cs.edges.push_back(uniq[k] + 0.5 * (uniq[k + 1] - uniq[k]));
          }
          cs.edges.push_back(uniq.back() + 1.0);
        } else {
          cs.n_unique = static_cast<int>(uniq.size());
          cs.is_discrete = false;
          // Skewness-triggered signed-log normalization for heavy-tailed continuous columns (F8)
          if (!cs.is_categorical && sd > 1e-12) {
            double m3 = 0.0;
            double inv_sd = 1.0 / sd;
            for (int i = 0; i < nf; ++i) {
              double z = (vals[i] - mean) * inv_sd;
              m3 += z * z * z;
            }
            double skew = m3 / static_cast<double>(nf);
            if (std::isfinite(skew) && std::abs(skew) > 1.5) {
              std::vector<double> wv(nf);
              double wsum = 0.0;
              for (int i = 0; i < nf; ++i) {
                double z = (vals[i] - cs.center) * cs.inv_scale;
                double w = (z >= 0.0) ? std::log1p(z) : -std::log1p(-z);
                wv[i] = w;
                wsum += w;
              }
              double wmean = wsum / static_cast<double>(nf);
              double wss = 0.0;
              for (int i = 0; i < nf; ++i) {
                double d = wv[i] - wmean;
                wss += d * d;
              }
              double wsd = (nf > 1) ? std::sqrt(wss / static_cast<double>(nf - 1)) : 1.0;
              if (std::isfinite(wmean) && std::isfinite(wsd) && wsd > 1e-8) {
                cs.use_skew_warp = true;
                cs.warp_center = wmean;
                cs.warp_inv_scale = 1.0 / wsd;
              }
            }
          }

          // RLE mode-isolating weighted quantiles (F8)
          struct RunItem { double v; int cnt; };
          std::vector<RunItem> runs;
          runs.reserve(std::min(nf, 4096));
          runs.push_back(RunItem{vals[0], 1});
          for (int i = 1; i < nf; ++i) {
            if (vals[i] - runs.back().v <= 1e-11) {
              runs.back().cnt++;
            } else {
              runs.push_back(RunItem{vals[i], 1});
            }
          }
          const int k_runs = static_cast<int>(runs.size());
          cs.n_unique = k_runs;
          constexpr int kMaxHiCardKeys = 30000;
          // Only infer high-cardinality integer IDs on non-categorical columns when no explicit
          // categorical schema was given AND values form a compact non-negative code range
          // (excludes timestamps, byte counts, bitrates, and explicitly numeric columns).
          const double int_span = vals.back() - vals.front();
          const bool compact_int_code = (!has_explicit_cats) && (N >= 1000) &&
                                        (k_runs <= 8192) && (nf >= 5 * k_runs) &&
                                        (vals.front() >= -1.0) &&
                                        (int_span <= 4.0 * static_cast<double>(k_runs));
          if (all_int && k_runs > max_bins && (cs.is_categorical || compact_int_code)) {
            cs.is_hi_card_int = true;
            if (k_runs <= kMaxHiCardKeys) {
              cs.hi_card_keys.reserve(k_runs);
              for (int r = 0; r < k_runs; ++r) {
                int64_t kv = static_cast<int64_t>(std::llround(runs[r].v));
                if (cs.hi_card_keys.empty() || kv != cs.hi_card_keys.back()) {
                  cs.hi_card_keys.push_back(kv);
                }
              }
            } else {
              std::vector<int> top_idx(k_runs);
              std::iota(top_idx.begin(), top_idx.end(), 0);
              std::partial_sort(top_idx.begin(), top_idx.begin() + kMaxHiCardKeys, top_idx.end(),
                                [&](int a, int b) {
                                  if (runs[a].cnt != runs[b].cnt) return runs[a].cnt > runs[b].cnt;
                                  return runs[a].v < runs[b].v;
                                });
              cs.hi_card_keys.reserve(kMaxHiCardKeys);
              for (int i = 0; i < kMaxHiCardKeys; ++i) {
                cs.hi_card_keys.push_back(static_cast<int64_t>(std::llround(runs[top_idx[i]].v)));
              }
              std::sort(cs.hi_card_keys.begin(), cs.hi_card_keys.end());
              cs.hi_card_keys.erase(std::unique(cs.hi_card_keys.begin(), cs.hi_card_keys.end()),
                                    cs.hi_card_keys.end());
            }
            cs.n_unique = static_cast<int>(cs.hi_card_keys.size());
          }

          const int mode_thresh = std::max(2, nf / max_bins);
          std::vector<uint8_t> is_heavy(k_runs, 0);
          std::vector<int> heavy_idx;
          for (int r = 0; r < k_runs; ++r) {
            if (runs[r].cnt >= mode_thresh) {
              is_heavy[r] = 1;
              heavy_idx.push_back(r);
            }
          }
          if (static_cast<int>(heavy_idx.size()) > max_bins - 2 && !heavy_idx.empty()) {
            std::sort(heavy_idx.begin(), heavy_idx.end(), [&](int a, int b) {
              return (runs[a].cnt != runs[b].cnt) ? (runs[a].cnt > runs[b].cnt) : (a < b);
            });
            std::fill(is_heavy.begin(), is_heavy.end(), 0);
            int keep_h = std::max(0, max_bins - 2);
            for (int i = 0; i < keep_h; ++i) is_heavy[heavy_idx[i]] = 1;
          }

          int n_heavy = 0;
          int total_cont_w = 0;
          int n_cont_segs = 0;
          for (int r = 0; r < k_runs; ) {
            if (is_heavy[r]) {
              n_heavy++;
              r++;
            } else {
              n_cont_segs++;
              while (r < k_runs && !is_heavy[r]) {
                total_cont_w += runs[r].cnt;
                r++;
              }
            }
          }

          cs.edges.reserve(max_bins + 1);
          auto push_edge = [&](double e) {
            if (cs.edges.empty()) {
              cs.edges.push_back(e);
            } else if (e - cs.edges.back() > 1e-10) {
              cs.edges.push_back(e);
            }
          };
          push_edge(vals.front());

          int rem_bins = std::max(n_cont_segs, max_bins - n_heavy);
          std::vector<double> seg_vals;
          for (int r = 0; r < k_runs; ) {
            if (is_heavy[r]) {
              if (r > 0) push_edge(0.5 * (runs[r - 1].v + runs[r].v));
              if (r + 1 < k_runs && !is_heavy[r + 1]) push_edge(0.5 * (runs[r].v + runs[r + 1].v));
              r++;
            } else {
              int r0 = r;
              int seg_w = 0;
              while (r < k_runs && !is_heavy[r]) {
                seg_w += runs[r].cnt;
                r++;
              }
              int r1 = r;
              int seg_bins = (total_cont_w > 0)
                                 ? static_cast<int>(std::llround(static_cast<double>(rem_bins) *
                                                                 static_cast<double>(seg_w) /
                                                                 static_cast<double>(total_cont_w)))
                                 : 1;
              seg_bins = std::max(1, seg_bins);
              if (seg_bins > 1 && seg_w > 1) {
                seg_vals.clear();
                seg_vals.reserve(seg_w);
                for (int k = r0; k < r1; ++k) {
                  for (int c = 0; c < runs[k].cnt; ++c) seg_vals.push_back(runs[k].v);
                }
                for (int b = 1; b < seg_bins; ++b) {
                  double pos = static_cast<double>(b) * static_cast<double>(seg_w - 1) / static_cast<double>(seg_bins);
                  size_t idx = static_cast<size_t>(pos);
                  double frac = pos - static_cast<double>(idx);
                  double qv = (idx + 1 < static_cast<size_t>(seg_w))
                                  ? (seg_vals[idx] * (1.0 - frac) + seg_vals[idx + 1] * frac)
                                  : seg_vals[idx];
                  push_edge(qv);
                }
              }
            }
          }
          if (vals.back() - cs.edges.back() > 1e-10) {
            cs.edges.push_back(vals.back());
          } else if (cs.edges.size() == 1u) {
            cs.edges.push_back(vals.back() + 1e-9);
          } else {
            cs.edges.back() = vals.back() + 1e-9;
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

  void neutralize_columns(const std::vector<int>& drop_cols) {
    if (drop_cols.empty() || cols.empty()) return;
    bool any = false;
    for (int j : drop_cols) {
      if (j < 0 || j >= n_cols || j >= static_cast<int>(cols.size())) continue;
      ColumnSummary& cs = cols[j];
      cs.is_constant = true;
      cs.has_missing = false;
      cs.missing_frac = 0.0;
      cs.inv_scale = 0.0;
      cs.use_skew_warp = false;
      cs.n_bins = 1;
      cs.n_unique = 1;
      cs.is_discrete = false;
      cs.is_categorical = false;
      cs.is_hi_card_int = false;
      cs.hi_card_idx = -1;
      cs.hi_card_keys.clear();
      cs.edges = {-1.0, 1.0};
      any = true;
    }
    if (!any) return;
    missing_cols.clear();
    hi_card_cols.clear();
    for (int j = 0; j < n_cols; ++j) {
      if (cols[j].has_missing) {
        missing_cols.push_back(j);
      }
      if (cols[j].is_hi_card_int) {
        cols[j].hi_card_idx = static_cast<int>(hi_card_cols.size());
        hi_card_cols.push_back(j);
      } else {
        cols[j].hi_card_idx = -1;
      }
    }
  }

  EncodedGrid encode(const double* X_col_major, int N, int D, bool bins_only = false) const {
    return encode_chunk(X_col_major, N, 0, N, D, bins_only);
  }

  EncodedGrid encode_chunk(const double* X_col_major, int total_rows, int row_offset, int chunk_rows, int D,
                           bool bins_only = false) const {
    EncodedGrid out;
    out.n_rows = chunk_rows;
    out.n_cols = n_cols;
    out.n_miss_cols = bins_only ? 0 : static_cast<int>(missing_cols.size());
    out.n_hi_card_cols = bins_only ? 0 : static_cast<int>(hi_card_cols.size());
    if (chunk_rows <= 0 || n_cols <= 0) return out;

    out.bins.assign(static_cast<size_t>(chunk_rows) * static_cast<size_t>(n_cols), 0);
    if (!bins_only) {
      out.fracs.resize(chunk_rows, n_cols);
      out.z_soft.resize(chunk_rows, n_cols);
      if (out.n_miss_cols > 0) {
        out.miss_ind.resize(chunk_rows, out.n_miss_cols);
      }
      if (out.n_hi_card_cols > 0) {
        out.hi_card_slots.assign(static_cast<size_t>(chunk_rows) * static_cast<size_t>(out.n_hi_card_cols), -1);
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
#pragma omp parallel for schedule(dynamic, 1) if (n_cols >= 2 && static_cast<size_t>(chunk_rows) * n_cols >= 4096u)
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
        std::fill(dst_bin, dst_bin + chunk_rows, kMissingBin);
        if (dst_frac) std::fill(dst_frac, dst_frac + chunk_rows, 0.0f);
        if (dst_z) std::fill(dst_z, dst_z + chunk_rows, 0.0f);
        if (dst_miss) std::fill(dst_miss, dst_miss + chunk_rows, 1.0f);
        if (dst_hi) std::fill(dst_hi, dst_hi + chunk_rows, static_cast<int16_t>(-1));
        continue;
      }

      if (cs.is_constant && !cs.has_missing) {
        std::fill(dst_bin, dst_bin + chunk_rows, static_cast<uint8_t>(0));
        if (dst_frac) std::fill(dst_frac, dst_frac + chunk_rows, 0.5f);
        if (dst_z) std::fill(dst_z, dst_z + chunk_rows, 0.0f);
        if (dst_miss) std::fill(dst_miss, dst_miss + chunk_rows, 0.0f);
        if (dst_hi) std::fill(dst_hi, dst_hi + chunk_rows, static_cast<int16_t>(-1));
        continue;
      }

      const double* src = X_col_major + static_cast<size_t>(j) * static_cast<size_t>(total_rows) +
                          static_cast<size_t>(row_offset);
      int nb = cs.n_bins;
      const double* ed = cs.edges.data();

      for (int i = 0; i < chunk_rows; ++i) {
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
          dst_z[i] = (cs.is_categorical && cs.n_unique >= 3)
                         ? 0.0f
                         : static_cast<float>(cs.transform_z(v, soft_clip_bound));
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
          int rem = nb - 1;
          const double* base = ed + 1;
          while (rem > 1) {
            int half = rem >> 1;
            base += (base[half - 1] <= v) ? half : 0;
            rem -= half;
          }
          int b = static_cast<int>((base + (*base <= v ? 1 : 0)) - (ed + 1));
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
    if (b + 1 >= static_cast<int>(cs.edges.size())) return;
    double thr_raw = cs.edges[b + 1];
    float thr_z = static_cast<float>(cs.transform_z(thr_raw, soft_clip_bound));

    for (auto& kn : discovered_knots) {
      if (kn.col == col && kn.bin == static_cast<uint8_t>(b)) {
        kn.gain_score += gain;
        kn.n_hits += 1;
        return;
      }
    }
    discovered_knots.push_back(SplitKnot{col, static_cast<uint8_t>(b), thr_z, gain, false, 1});
  }

  std::vector<SplitKnot> top_knots(int max_knots) const {
    if (max_knots <= 0) return {};
    auto cliff_priority = [](const SplitKnot& kn) noexcept -> double {
      return kn.gain_score * (1.0 + 0.35 * std::log1p(static_cast<double>(std::max(0, kn.n_hits - 1))));
    };
    std::vector<SplitKnot> sorted = discovered_knots;
    std::sort(sorted.begin(), sorted.end(), [&](const SplitKnot& a, const SplitKnot& b) {
      double pa = cliff_priority(a), pb = cliff_priority(b);
      if (pa != pb) return pa > pb;
      return (a.col != b.col) ? (a.col < b.col) : (a.bin < b.bin);
    });
    if (static_cast<int>(sorted.size()) > max_knots) {
      sorted.resize(max_knots);
    }
    return sorted;
  }
};

// Strictly out-of-fold Empirical-Bayes target statistics + log-frequency + pairwise categorical combinations
struct DiscreteTargetEncoder {
  int n_te_cols = 0;
  int n_channels = 1;
  int n_1d_cols = 0;
  int n_pair_cols = 0;

  std::vector<int> source_cols;
  std::vector<int> hi_card_slot_idx; // -1 for bin_col-backed columns, else index in EncodedGrid::hi_card_slots
  std::vector<int> num_slots;
  std::vector<uint8_t> is_freq_col;  // 1 for unsupervised log-frequency features, 0 for TE features
  std::vector<std::vector<double>> slot_lookup;

  std::vector<int> pair_col_a;
  std::vector<int> pair_col_b;
  std::vector<int> pair_hi_a;
  std::vector<int> pair_hi_b;
  std::vector<int> pair_nb_a;
  std::vector<int> pair_nb_b;
  std::vector<std::vector<uint64_t>> pair_keys;
  std::vector<std::vector<double>> pair_lookup;

  Eigen::VectorXd te_mean;
  Eigen::VectorXd te_inv_std;
  Eigen::MatrixXf train_oof_te;

  void clear_train_cache() {
    train_oof_te.resize(0, 0);
  }

  void fit(const DualFeatureGrid& grid_spec, const EncodedGrid& grid,
           const std::vector<double>& y_work, TaskType task, int out_dim,
           const std::vector<int>* shared_fold = nullptr, int shared_k = 0,
           const double* sample_weight = nullptr,
           const EncodedGrid* val_grid = nullptr) {
    n_te_cols = 0;
    n_1d_cols = 0;
    n_pair_cols = 0;
    source_cols.clear();
    hi_card_slot_idx.clear();
    num_slots.clear();
    is_freq_col.clear();
    slot_lookup.clear();
    pair_col_a.clear();
    pair_col_b.clear();
    pair_hi_a.clear();
    pair_hi_b.clear();
    pair_nb_a.clear();
    pair_nb_b.clear();
    pair_keys.clear();
    pair_lookup.clear();
    te_mean.resize(0);
    te_inv_std.resize(0);
    train_oof_te.resize(0, 0);

    const int N = grid.n_rows;
    const int D = grid.n_cols;
    bool any_nom_cat = false;
    for (const auto& cs : grid_spec.cols) {
      if (cs.is_categorical && cs.n_unique >= 3) {
        any_nom_cat = true;
        break;
      }
    }
    if ((any_nom_cat ? (N < 40) : (N < 60)) || D <= 0) return;

    constexpr int kMaxTECh = 12;
    n_channels = (task == TaskType::Multiclass) ? std::min(std::max(2, out_dim), kMaxTECh) : 1;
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
    std::vector<int> row_fold;
    if (shared_fold != nullptr && static_cast<int>(shared_fold->size()) == N && shared_k >= 2 && shared_k <= 5) {
      k_cv_use = shared_k;
      row_fold.resize(N);
      for (int i = 0; i < N; ++i) {
        row_fold[i] = std::clamp((*shared_fold)[i], 0, k_cv_use - 1);
      }
    } else {
      row_fold = math::make_stratified_folds(y_work.data(), task, N, k_cv_use, 137ULL);
    }
    double tot_y_sum[kMaxTECh] = {0.0};
    double fold_y_sum[5][kMaxTECh] = {};
    double fold_w_n[5] = {};
    double tot_w_n = 0.0;
    double y_var[kMaxTECh] = {0.0};
    double y_mean_ch[kMaxTECh] = {0.0};

    for (int i = 0; i < N; ++i) {
      int f = row_fold[i];
      double wi = sample_weight ? sample_weight[i] : 1.0;
      fold_w_n[f] += wi;
      tot_w_n += wi;
      for (int ch = 0; ch < n_channels; ++ch) {
        double v = wi * Y_ch(i, ch);
        tot_y_sum[ch] += v;
        fold_y_sum[f][ch] += v;
      }
    }
    if (tot_w_n <= 1e-12) return;
    for (int ch = 0; ch < n_channels; ++ch) {
      double ym = tot_y_sum[ch] / tot_w_n;
      y_mean_ch[ch] = ym;
      double s = 0.0;
      for (int i = 0; i < N; ++i) {
        double wi = sample_weight ? sample_weight[i] : 1.0;
        double d = Y_ch(i, ch) - ym;
        s += wi * d * d;
      }
      y_var[ch] = s;
    }

    struct Candidate {
      int col = 0;
      int hi_idx = -1;
      int ch = 0;
      int n_slots = 1;
      bool is_freq = false;
      double r2_oof = 0.0;
      std::vector<double> oof_vals;
      std::vector<double> lookup;
    };
    auto cand_better = [](const Candidate& a, const Candidate& b) {
      if (a.r2_oof != b.r2_oof) return a.r2_oof > b.r2_oof;
      return (a.col != b.col) ? (a.col < b.col) : (a.ch < b.ch);
    };
    const double r2_thresh = 2.5 / static_cast<double>(N);
    const bool bin_log_odds = (task == TaskType::Binary);
    const int n_scan_cols = std::min(D, static_cast<int>(grid_spec.cols.size()));
    std::vector<uint8_t> skip_unseen_val(n_scan_cols, 0u);
    if (val_grid != nullptr && val_grid->n_rows >= 16) {
      const int n_val = val_grid->n_rows;
      for (int j = 0; j < n_scan_cols; ++j) {
        const ColumnSummary& cs = grid_spec.cols[j];
        if (cs.is_hi_card_int && cs.hi_card_idx >= 0 && cs.hi_card_idx < val_grid->n_hi_card_cols) {
          const int16_t* vh = val_grid->hi_card_col(cs.hi_card_idx);
          int n_non_miss = 0, n_unseen = 0;
          for (int i = 0; i < n_val; ++i) {
            if (vh[i] == -1) continue;
            n_non_miss++;
            if (vh[i] == -2) n_unseen++;
          }
          if (n_non_miss >= 16 && static_cast<double>(n_unseen) > 0.50 * static_cast<double>(n_non_miss)) {
            skip_unseen_val[j] = 1u;
          }
        } else if (cs.is_categorical && cs.is_discrete && j < val_grid->n_cols) {
          const uint8_t* vb = val_grid->bin_col(j);
          int n_vmiss = 0;
          for (int i = 0; i < n_val; ++i) {
            if (vb[i] == kMissingBin) n_vmiss++;
          }
          double v_miss_frac = static_cast<double>(n_vmiss) / static_cast<double>(n_val);
          if (v_miss_frac - cs.missing_frac > 0.50) {
            skip_unseen_val[j] = 1u;
          }
        }
      }
    }
    std::vector<std::vector<Candidate>> col_cands(n_scan_cols);
    std::vector<std::vector<Candidate>> freq_cands(n_scan_cols);
    std::vector<double> col_best_r2(n_scan_cols, 0.0);

    auto map_te_val = [&](double tr_s, double tr_c, double prior, double pw_eff) noexcept -> double {
      if (bin_log_odds) {
        double clip_p = std::clamp(prior, 1e-4, 1.0 - 1e-4);
        double phat = std::clamp((tr_s + pw_eff * clip_p) / (tr_c + pw_eff), 1e-4, 1.0 - 1e-4);
        return std::log(phat / (1.0 - phat)) - std::log(clip_p / (1.0 - clip_p));
      }
      return (tr_s + pw_eff * prior) / (tr_c + pw_eff) - prior;
    };

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) if (n_scan_cols >= 2 && N >= 256)
#endif
    for (int j = 0; j < n_scan_cols; ++j) {
      if (skip_unseen_val[j]) continue;
      const ColumnSummary& cs = grid_spec.cols[j];
      const bool use_bin = (cs.is_discrete && cs.n_bins >= 3);
      const bool use_hi = (cs.is_hi_card_int && cs.hi_card_idx >= 0 && !cs.hi_card_keys.empty());
      if (!use_bin && !use_hi) continue;

      int nb = use_hi ? static_cast<int>(cs.hi_card_keys.size()) : std::min(cs.n_bins, 254);
      // Separate hi-card missing (-1 -> nb) from unseen/tail (-2 -> nb+1)
      int ns = use_hi ? (nb + 2) : (nb + 1);
      int hi_idx = use_hi ? cs.hi_card_idx : -1;

      std::vector<int> slots(N);
      std::vector<double> tot_cnt(ns, 0.0);
      std::vector<double> fold_cnt(static_cast<size_t>(k_cv_use) * ns, 0.0);
      if (use_hi) {
        const int16_t* hcol = grid.hi_card_col(hi_idx);
        for (int i = 0; i < N; ++i) {
          int16_t hv = hcol[i];
          int s = (hv >= 0 && hv < nb) ? static_cast<int>(hv) : ((hv == -2) ? (nb + 1) : nb);
          slots[i] = s;
          double wi = sample_weight ? sample_weight[i] : 1.0;
          tot_cnt[s] += wi;
          fold_cnt[static_cast<size_t>(row_fold[i]) * ns + s] += wi;
        }
      } else {
        const uint8_t* bcol = grid.bin_col(j);
        for (int i = 0; i < N; ++i) {
          uint8_t b = bcol[i];
          int s = (b == kMissingBin) ? nb : std::min(static_cast<int>(b), nb - 1);
          slots[i] = s;
          double wi = sample_weight ? sample_weight[i] : 1.0;
          tot_cnt[s] += wi;
          fold_cnt[static_cast<size_t>(row_fold[i]) * ns + s] += wi;
        }
      }

      const double prior_w = (nb > 32) ? 10.0 : 8.0;
      const bool is_nom_cat = (cs.is_categorical && cs.n_unique >= 3);
      const double col_r2_thresh = is_nom_cat
                                       ? (1.0 / static_cast<double>(N))
                                       : ((nb > 32) ? std::max(r2_thresh, 0.002) : r2_thresh);
      std::vector<double> tot_sum(ns, 0.0);
      std::vector<double> fold_sum(static_cast<size_t>(k_cv_use) * ns, 0.0);
      std::vector<double> val_fs(static_cast<size_t>(k_cv_use) * ns, 0.0);
      std::vector<double> oof_buf(N, 0.0);

      for (int ch = 0; ch < n_channels; ++ch) {
        if (y_var[ch] < 1e-12) continue;
        std::fill(tot_sum.begin(), tot_sum.end(), 0.0);
        std::fill(fold_sum.begin(), fold_sum.end(), 0.0);
        const double* yc = Y_ch.col(ch).data();
        for (int i = 0; i < N; ++i) {
          int s = slots[i];
          double wi = sample_weight ? sample_weight[i] : 1.0;
          double v = wi * yc[i];
          tot_sum[s] += v;
          fold_sum[static_cast<size_t>(row_fold[i]) * ns + s] += v;
        }

        // O(K * ns) analytical fold table computation
        for (int f = 0; f < k_cv_use; ++f) {
          double tr_n = tot_w_n - fold_w_n[f];
          double prior = (tr_n > 1e-12) ? ((tot_y_sum[ch] - fold_y_sum[f][ch]) / tr_n) : y_mean_ch[ch];
          double pw_eff = prior_w;
          if (bin_log_odds) {
            double cp = std::clamp(prior, 1e-4, 1.0 - 1e-4);
            double pvar = std::max(1e-4, cp * (1.0 - cp));
            pw_eff = prior_w * std::clamp(0.25 / pvar, 1.0, 6.0);
          }
          const size_t fbase = static_cast<size_t>(f) * ns;
          for (int s = 0; s < ns; ++s) {
            double tr_c = tot_cnt[s] - fold_cnt[fbase + s];
            double tr_s = tot_sum[s] - fold_sum[fbase + s];
            val_fs[fbase + s] = map_te_val(tr_s, tr_c, prior, pw_eff);
          }
        }

        double sum_o = 0.0;
        for (int i = 0; i < N; ++i) {
          double ev = val_fs[static_cast<size_t>(row_fold[i]) * ns + slots[i]];
          oof_buf[i] = ev;
          double wi = sample_weight ? sample_weight[i] : 1.0;
          sum_o += wi * ev;
        }

        double mean_o = sum_o / tot_w_n;
        double var_o = 0.0, cov = 0.0;
        double ym = y_mean_ch[ch];
        for (int i = 0; i < N; ++i) {
          double wi = sample_weight ? sample_weight[i] : 1.0;
          double do_i = oof_buf[i] - mean_o;
          var_o += wi * do_i * do_i;
          cov += wi * do_i * (yc[i] - ym);
        }
        if (cov <= 0.0 || var_o <= 1e-12) continue;
        double r2 = (cov * cov) / (var_o * y_var[ch]);
        if (!std::isfinite(r2) || r2 <= col_r2_thresh) continue;
        if (r2 > col_best_r2[j]) col_best_r2[j] = r2;

        Candidate cd;
        cd.col = j;
        cd.hi_idx = hi_idx;
        cd.ch = ch;
        cd.n_slots = ns;
        cd.is_freq = false;
        cd.r2_oof = r2;
        cd.oof_vals = oof_buf;
        cd.lookup.resize(ns, 0.0);

        double full_prior = y_mean_ch[ch];
        double pw_full = prior_w;
        if (bin_log_odds) {
          double cp = std::clamp(full_prior, 1e-4, 1.0 - 1e-4);
          double pvar = std::max(1e-4, cp * (1.0 - cp));
          pw_full = prior_w * std::clamp(0.25 / pvar, 1.0, 6.0);
        }
        for (int s = 0; s < ns; ++s) {
          if (tot_cnt[s] > 1e-12) {
            cd.lookup[s] = map_te_val(tot_sum[s], tot_cnt[s], full_prior, pw_full);
          }
        }
        col_cands[j].push_back(std::move(cd));
      }

      // Unsupervised OOF log-frequency encoding for medium/high-cardinality nominal or integer IDs
      if ((is_nom_cat && nb >= 6) || (use_hi && nb >= 6)) {
        Candidate fc;
        fc.col = j;
        fc.hi_idx = hi_idx;
        fc.ch = -1;
        fc.n_slots = ns;
        fc.is_freq = true;
        fc.r2_oof = (is_nom_cat ? 1e6 : 0.0) + static_cast<double>(nb);
        fc.oof_vals.resize(N, 0.0);
        fc.lookup.resize(ns, 0.0);
        for (int i = 0; i < N; ++i) {
          int f = row_fold[i];
          int s = slots[i];
          double tr_n = std::max(1.0, tot_w_n - fold_w_n[f]);
          double tr_c = std::max(0.0, tot_cnt[s] - fold_cnt[static_cast<size_t>(f) * ns + s]);
          fc.oof_vals[i] = std::log1p(tr_c * (tot_w_n / tr_n));
        }
        for (int s = 0; s < ns; ++s) {
          fc.lookup[s] = std::log1p(std::max(0.0, tot_cnt[s]));
        }
        freq_cands[j].push_back(std::move(fc));
      }
    }

    std::vector<Candidate> cands;
    for (int j = 0; j < n_scan_cols; ++j) {
      for (auto& cd : col_cands[j]) {
        cands.push_back(std::move(cd));
      }
    }
    if (!cands.empty()) {
      std::sort(cands.begin(), cands.end(), cand_better);
      const int max_te_keep = any_nom_cat ? 32 : 16;
      if (static_cast<int>(cands.size()) > max_te_keep) cands.resize(max_te_keep);
    }

    std::vector<Candidate> f_kept;
    for (int j = 0; j < n_scan_cols; ++j) {
      for (auto& fc : freq_cands[j]) {
        f_kept.push_back(std::move(fc));
      }
    }
    if (!f_kept.empty()) {
      std::sort(f_kept.begin(), f_kept.end(), cand_better);
      constexpr int kMaxFreqKeep = 12;
      if (static_cast<int>(f_kept.size()) > kMaxFreqKeep) f_kept.resize(kMaxFreqKeep);
      for (auto& fc : f_kept) cands.push_back(std::move(fc));
    }

    // Out-of-fold pairwise categorical target statistics (CatBoost-style 2nd-order combinations)
    struct PairCand {
      int col_a = 0;
      int col_b = 0;
      int hi_a = -1;
      int hi_b = -1;
      int nb_a = 1;
      int nb_b = 1;
      int ch = 0;
      double r2_oof = 0.0;
      std::vector<uint64_t> keys;
      std::vector<double> lookup;
      std::vector<double> oof_vals;
    };
    struct PairSrcInfo {
      int col;
      int hi_idx;
      int nb;
      bool is_cat;
      double r2;
    };
    std::vector<PairSrcInfo> pair_srcs;
    for (int j = 0; j < n_scan_cols; ++j) {
      if (skip_unseen_val[j]) continue;
      const ColumnSummary& cs = grid_spec.cols[j];
      const bool use_bin = (cs.is_discrete && cs.n_bins >= 3);
      const bool use_hi = (cs.is_hi_card_int && cs.hi_card_idx >= 0 && !cs.hi_card_keys.empty());
      if (!use_bin && !use_hi) continue;
      int nb = use_hi ? static_cast<int>(cs.hi_card_keys.size()) : std::min(cs.n_bins, 254);
      if ((cs.is_categorical && nb >= 3) || (use_hi && nb >= 4)) {
        pair_srcs.push_back({j, use_hi ? cs.hi_card_idx : -1, nb, cs.is_categorical, col_best_r2[j]});
      }
    }
    std::sort(pair_srcs.begin(), pair_srcs.end(), [](const PairSrcInfo& a, const PairSrcInfo& b) {
      if (a.is_cat != b.is_cat) return a.is_cat > b.is_cat;
      if (a.r2 != b.r2) return a.r2 > b.r2;
      if (a.nb != b.nb) return a.nb > b.nb;
      return a.col < b.col;
    });
    if (pair_srcs.size() > 8u) pair_srcs.resize(8u);

    std::vector<PairCand> p_kept;
    if (pair_srcs.size() >= 2u && N >= 100) {
      std::vector<std::vector<uint32_t>> src_slots(pair_srcs.size(), std::vector<uint32_t>(N));
      for (size_t s_i = 0; s_i < pair_srcs.size(); ++s_i) {
        const auto& ps = pair_srcs[s_i];
        uint32_t* dst_s = src_slots[s_i].data();
        if (ps.hi_idx >= 0) {
          const int16_t* hcol = grid.hi_card_col(ps.hi_idx);
          for (int i = 0; i < N; ++i) {
            int16_t hv = hcol[i];
            dst_s[i] = (hv >= 0 && hv < ps.nb) ? static_cast<uint32_t>(hv) : static_cast<uint32_t>(ps.nb);
          }
        } else {
          const uint8_t* bcol = grid.bin_col(ps.col);
          for (int i = 0; i < N; ++i) {
            uint8_t b = bcol[i];
            dst_s[i] = (b == kMissingBin) ? static_cast<uint32_t>(ps.nb)
                                          : static_cast<uint32_t>(std::min<int>(b, ps.nb - 1));
          }
        }
      }

      std::vector<std::pair<size_t, size_t>> pair_idx_list;
      for (size_t a = 0; a < pair_srcs.size(); ++a) {
        for (size_t b = a + 1; b < pair_srcs.size(); ++b) {
          pair_idx_list.emplace_back(a, b);
        }
      }
      const int n_pairs = static_cast<int>(pair_idx_list.size());
      std::vector<std::vector<PairCand>> pair_cands(n_pairs);
      const double pair_r2_thresh = std::max(1.5 / static_cast<double>(N), 0.0005);

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) if (n_pairs >= 2 && N >= 512)
#endif
      for (int pi = 0; pi < n_pairs; ++pi) {
        const size_t ia = pair_idx_list[pi].first;
        const size_t ib = pair_idx_list[pi].second;
        const PairSrcInfo& pa = pair_srcs[ia];
        const PairSrcInfo& pb = pair_srcs[ib];
        const uint32_t* sa = src_slots[ia].data();
        const uint32_t* sb = src_slots[ib].data();

        std::vector<std::pair<uint64_t, int>> items(N);
        for (int i = 0; i < N; ++i) {
          items[i].first = (static_cast<uint64_t>(sa[i]) << 32) | static_cast<uint64_t>(sb[i]);
          items[i].second = i;
        }
        std::sort(items.begin(), items.end());

        struct KeyRun {
          uint64_t key;
          int beg;
          int end;
          double tot_c;
        };
        std::vector<KeyRun> runs;
        runs.reserve(std::min(N / 2, 16384));
        for (int p = 0; p < N; ) {
          uint64_t k = items[p].first;
          int q = p + 1;
          while (q < N && items[q].first == k) ++q;
          if (q - p >= 2) {
            double tc = 0.0;
            for (int r = p; r < q; ++r) tc += sample_weight ? sample_weight[items[r].second] : 1.0;
            runs.push_back({k, p, q, tc});
          }
          p = q;
        }
        if (runs.empty()) continue;

        constexpr size_t kMaxPairKeys = 32768u;
        if (runs.size() > kMaxPairKeys) {
          std::partial_sort(runs.begin(), runs.begin() + kMaxPairKeys, runs.end(),
                            [](const KeyRun& u, const KeyRun& v) {
                              if (u.tot_c != v.tot_c) return u.tot_c > v.tot_c;
                              return u.key < v.key;
                            });
          runs.resize(kMaxPairKeys);
          std::sort(runs.begin(), runs.end(), [](const KeyRun& u, const KeyRun& v) { return u.key < v.key; });
        }

        const int n_runs = static_cast<int>(runs.size());
        std::vector<uint64_t> run_keys(n_runs);
        for (int r = 0; r < n_runs; ++r) run_keys[r] = runs[r].key;

        constexpr double pair_pw = 12.0;
        std::vector<double> oof_buf(N, 0.0);
        for (int ch = 0; ch < n_channels; ++ch) {
          if (y_var[ch] < 1e-12) continue;
          const double* yc = Y_ch.col(ch).data();
          std::fill(oof_buf.begin(), oof_buf.end(), 0.0);

          double fold_prior[5] = {};
          double fold_pw[5] = {};
          for (int f = 0; f < k_cv_use; ++f) {
            double tr_n = tot_w_n - fold_w_n[f];
            double pr = (tr_n > 1e-12) ? ((tot_y_sum[ch] - fold_y_sum[f][ch]) / tr_n) : y_mean_ch[ch];
            fold_prior[f] = pr;
            double pe = pair_pw;
            if (bin_log_odds) {
              double cp = std::clamp(pr, 1e-4, 1.0 - 1e-4);
              double pvar = std::max(1e-4, cp * (1.0 - cp));
              pe = pair_pw * std::clamp(0.25 / pvar, 1.0, 6.0);
            }
            fold_pw[f] = pe;
          }
          double full_prior = y_mean_ch[ch];
          double pw_full = pair_pw;
          if (bin_log_odds) {
            double cp = std::clamp(full_prior, 1e-4, 1.0 - 1e-4);
            double pvar = std::max(1e-4, cp * (1.0 - cp));
            pw_full = pair_pw * std::clamp(0.25 / pvar, 1.0, 6.0);
          }

          std::vector<double> p_lookup(n_runs, 0.0);
          for (int r = 0; r < n_runs; ++r) {
            double fc[5] = {}, fs[5] = {};
            double ts = 0.0;
            const double tc = runs[r].tot_c;
            for (int pos = runs[r].beg; pos < runs[r].end; ++pos) {
              int idx = items[pos].second;
              int f = row_fold[idx];
              double wi = sample_weight ? sample_weight[idx] : 1.0;
              double v = wi * yc[idx];
              ts += v;
              fc[f] += wi;
              fs[f] += v;
            }
            double fv[5] = {};
            for (int f = 0; f < k_cv_use; ++f) {
              double tr_c = tc - fc[f];
              if (tr_c > 1e-12) {
                fv[f] = map_te_val(ts - fs[f], tr_c, fold_prior[f], fold_pw[f]);
              }
            }
            for (int pos = runs[r].beg; pos < runs[r].end; ++pos) {
              int idx = items[pos].second;
              oof_buf[idx] = fv[row_fold[idx]];
            }
            p_lookup[r] = (tc > 1e-12) ? map_te_val(ts, tc, full_prior, pw_full) : 0.0;
          }

          double sum_o = 0.0;
          for (int i = 0; i < N; ++i) {
            double wi = sample_weight ? sample_weight[i] : 1.0;
            sum_o += wi * oof_buf[i];
          }
          double mean_o = sum_o / tot_w_n;
          double var_o = 0.0, cov = 0.0;
          double ym = y_mean_ch[ch];
          for (int i = 0; i < N; ++i) {
            double wi = sample_weight ? sample_weight[i] : 1.0;
            double do_i = oof_buf[i] - mean_o;
            var_o += wi * do_i * do_i;
            cov += wi * do_i * (yc[i] - ym);
          }
          if (cov <= 0.0 || var_o <= 1e-12) continue;
          double r2 = (cov * cov) / (var_o * y_var[ch]);
          if (!std::isfinite(r2) || r2 <= pair_r2_thresh) continue;

          PairCand pc;
          pc.col_a = pa.col;
          pc.col_b = pb.col;
          pc.hi_a = pa.hi_idx;
          pc.hi_b = pb.hi_idx;
          pc.nb_a = pa.nb;
          pc.nb_b = pb.nb;
          pc.ch = ch;
          pc.r2_oof = r2;
          pc.keys = run_keys;
          pc.lookup = std::move(p_lookup);
          pc.oof_vals = oof_buf;
          pair_cands[pi].push_back(std::move(pc));
        }
      }

      for (int pi = 0; pi < n_pairs; ++pi) {
        for (auto& pc : pair_cands[pi]) p_kept.push_back(std::move(pc));
      }
      if (!p_kept.empty()) {
        std::sort(p_kept.begin(), p_kept.end(), [](const PairCand& u, const PairCand& v) {
          if (u.r2_oof != v.r2_oof) return u.r2_oof > v.r2_oof;
          if (u.col_a != v.col_a) return u.col_a < v.col_a;
          if (u.col_b != v.col_b) return u.col_b < v.col_b;
          return u.ch < v.ch;
        });
        constexpr int kMaxPairKeep = 12;
        if (static_cast<int>(p_kept.size()) > kMaxPairKeep) p_kept.resize(kMaxPairKeep);
      }
    }

    if (cands.empty() && p_kept.empty()) return;

    n_1d_cols = static_cast<int>(cands.size());
    n_pair_cols = static_cast<int>(p_kept.size());
    n_te_cols = n_1d_cols + n_pair_cols;

    source_cols.resize(n_1d_cols);
    hi_card_slot_idx.resize(n_1d_cols);
    num_slots.resize(n_1d_cols);
    is_freq_col.resize(n_1d_cols);
    slot_lookup.resize(n_1d_cols);

    pair_col_a.resize(n_pair_cols);
    pair_col_b.resize(n_pair_cols);
    pair_hi_a.resize(n_pair_cols);
    pair_hi_b.resize(n_pair_cols);
    pair_nb_a.resize(n_pair_cols);
    pair_nb_b.resize(n_pair_cols);
    pair_keys.resize(n_pair_cols);
    pair_lookup.resize(n_pair_cols);

    te_mean = Eigen::VectorXd::Zero(n_te_cols);
    te_inv_std = Eigen::VectorXd::Ones(n_te_cols);
    train_oof_te.resize(N, n_te_cols);

    auto finalize_col = [&](int u, const std::vector<double>& ov) {
      double s = 0.0;
      for (int i = 0; i < N; ++i) {
        double wi = sample_weight ? sample_weight[i] : 1.0;
        s += wi * ov[i];
      }
      double mu = s / tot_w_n;
      double ss = 0.0;
      for (int i = 0; i < N; ++i) {
        double wi = sample_weight ? sample_weight[i] : 1.0;
        double d = ov[i] - mu;
        ss += wi * d * d;
      }
      double denom_sd = sample_weight ? std::max(1.0, tot_w_n - 1.0) : static_cast<double>(N - 1);
      double sd = (N > 1) ? std::sqrt(ss / denom_sd) : 1.0;
      double inv_s = (sd > 1e-6 && std::isfinite(sd)) ? (1.0 / sd) : 1.0;
      te_mean(u) = mu;
      te_inv_std(u) = inv_s;
      float* dst = train_oof_te.col(u).data();
      for (int i = 0; i < N; ++i) {
        dst[i] = math::soft_clip_f(static_cast<float>((ov[i] - mu) * inv_s), 6.0f);
      }
    };

    for (int u = 0; u < n_1d_cols; ++u) {
      source_cols[u] = cands[u].col;
      hi_card_slot_idx[u] = cands[u].hi_idx;
      num_slots[u] = cands[u].n_slots;
      is_freq_col[u] = cands[u].is_freq ? 1u : 0u;
      slot_lookup[u] = std::move(cands[u].lookup);
      finalize_col(u, cands[u].oof_vals);
    }
    for (int p = 0; p < n_pair_cols; ++p) {
      pair_col_a[p] = p_kept[p].col_a;
      pair_col_b[p] = p_kept[p].col_b;
      pair_hi_a[p] = p_kept[p].hi_a;
      pair_hi_b[p] = p_kept[p].hi_b;
      pair_nb_a[p] = p_kept[p].nb_a;
      pair_nb_b[p] = p_kept[p].nb_b;
      pair_keys[p] = std::move(p_kept[p].keys);
      pair_lookup[p] = std::move(p_kept[p].lookup);
      finalize_col(n_1d_cols + p, p_kept[p].oof_vals);
    }
  }

  Eigen::MatrixXf encode(const EncodedGrid& grid, bool use_cached_train_oof = false) const {
    const int N = grid.n_rows;
    if (n_te_cols <= 0 || N <= 0) return Eigen::MatrixXf(N, 0);
    if (use_cached_train_oof && train_oof_te.rows() == N && train_oof_te.cols() == n_te_cols) {
      return train_oof_te;
    }

    Eigen::MatrixXf out(N, n_te_cols);
    math::run_for_static(n_te_cols, n_te_cols >= 2 && N >= 256, [&](int u) {
      const double mu = te_mean(u);
      const double inv_s = te_inv_std(u);
      float* dst = out.col(u).data();
      if (u < n_1d_cols) {
        const int hi_idx = (u < static_cast<int>(hi_card_slot_idx.size())) ? hi_card_slot_idx[u] : -1;
        const int ns = num_slots[u];
        const double* lk = slot_lookup[u].data();
        if (hi_idx >= 0 && hi_idx < grid.n_hi_card_cols) {
          const int16_t* hcol = grid.hi_card_col(hi_idx);
          for (int i = 0; i < N; ++i) {
            int16_t hv = hcol[i];
            double raw_v;
            if (hv == -2) {
              raw_v = (ns >= 2) ? lk[ns - 1] : 0.0; // dedicated unseen/tail slot (nb + 1)
            } else {
              int miss_s = (ns >= 2) ? (ns - 2) : (ns - 1);
              int slot = (hv >= 0 && hv < miss_s) ? static_cast<int>(hv) : miss_s;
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
      } else {
        const int p = u - n_1d_cols;
        const int ha = pair_hi_a[p];
        const int hb = pair_hi_b[p];
        const int nba = pair_nb_a[p];
        const int nbb = pair_nb_b[p];
        const int16_t* hcol_a = (ha >= 0 && ha < grid.n_hi_card_cols) ? grid.hi_card_col(ha) : nullptr;
        const int16_t* hcol_b = (hb >= 0 && hb < grid.n_hi_card_cols) ? grid.hi_card_col(hb) : nullptr;
        const uint8_t* bcol_a = hcol_a ? nullptr : grid.bin_col(pair_col_a[p]);
        const uint8_t* bcol_b = hcol_b ? nullptr : grid.bin_col(pair_col_b[p]);
        const auto& keys = pair_keys[p];
        const auto& lk = pair_lookup[p];
        const size_t nk = keys.size();
        for (int i = 0; i < N; ++i) {
          bool ok = (nk > 0u);
          uint32_t sa = 0u, sb = 0u;
          if (hcol_a) {
            int16_t hv = hcol_a[i];
            if (hv == -2) {
              ok = false;
            } else {
              sa = (hv >= 0 && hv < nba) ? static_cast<uint32_t>(hv) : static_cast<uint32_t>(nba);
            }
          } else if (bcol_a) {
            uint8_t b = bcol_a[i];
            sa = (b == kMissingBin) ? static_cast<uint32_t>(nba) : static_cast<uint32_t>(std::min<int>(b, nba - 1));
          } else {
            ok = false;
          }
          if (ok) {
            if (hcol_b) {
              int16_t hv = hcol_b[i];
              if (hv == -2) {
                ok = false;
              } else {
                sb = (hv >= 0 && hv < nbb) ? static_cast<uint32_t>(hv) : static_cast<uint32_t>(nbb);
              }
            } else if (bcol_b) {
              uint8_t b = bcol_b[i];
              sb = (b == kMissingBin) ? static_cast<uint32_t>(nbb) : static_cast<uint32_t>(std::min<int>(b, nbb - 1));
            } else {
              ok = false;
            }
          }
          double raw_v = 0.0;
          if (ok) {
            uint64_t key = (static_cast<uint64_t>(sa) << 32) | static_cast<uint64_t>(sb);
            auto it = std::lower_bound(keys.begin(), keys.end(), key);
            if (it != keys.end() && *it == key) {
              raw_v = lk[static_cast<size_t>(it - keys.begin())];
            }
          }
          dst[i] = math::soft_clip_f(static_cast<float>((raw_v - mu) * inv_s), 6.0f);
        }
      }
    });
    return out;
  }
};

} // namespace tabweave

#endif // TABWEAVE_QUANTIZED_GRID_HPP
