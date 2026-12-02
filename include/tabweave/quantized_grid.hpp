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
    max_bins = std::clamp(std::min(max_b, std::max(32, N / 4)), 4, 254);
    cols.assign(D, ColumnSummary{});
    explicit_cat_mask.assign(D, 0u);
    if (explicit_cat_cols) {
      for (int cj : *explicit_cat_cols) {
        if (cj >= 0 && cj < D) explicit_cat_mask[cj] = 1u;
      }
    }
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
          if (all_int && (cs.is_categorical || N >= 1000) && k_runs > max_bins && k_runs <= 2048 &&
              (cs.is_categorical || nf >= 5 * k_runs)) {
            cs.is_hi_card_int = true;
            cs.hi_card_keys.reserve(k_runs);
            for (int r = 0; r < k_runs; ++r) {
              int64_t kv = static_cast<int64_t>(std::llround(runs[r].v));
              if (cs.hi_card_keys.empty() || kv != cs.hi_card_keys.back()) {
                cs.hi_card_keys.push_back(kv);
              }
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

  void clear_train_cache() {
    train_oof_te.resize(0, 0);
  }

  void fit(const DualFeatureGrid& grid_spec, const EncodedGrid& grid,
           const std::vector<double>& y_work, TaskType task, int out_dim,
           const std::vector<int>* shared_fold = nullptr, int shared_k = 0,
           const double* sample_weight = nullptr) {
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
    bool any_nom_cat = false;
    for (const auto& cs : grid_spec.cols) {
      if (cs.is_categorical && cs.n_unique >= 3) {
        any_nom_cat = true;
        break;
      }
    }
    if ((any_nom_cat ? (N < 40) : (N < 60)) || D <= 0) return;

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
    double tot_y_sum[6] = {0.0};
    double fold_y_sum[5][6] = {};
    double fold_w_n[5] = {};
    double tot_w_n = 0.0;
    double y_var[6] = {0.0};
    double y_mean_ch[6] = {0.0};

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
    std::vector<std::vector<Candidate>> col_cands(n_scan_cols);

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
      const ColumnSummary& cs = grid_spec.cols[j];
      const bool use_bin = (cs.is_discrete && cs.n_bins >= 3);
      const bool use_hi = (cs.is_hi_card_int && cs.hi_card_idx >= 0 && !cs.hi_card_keys.empty());
      if (!use_bin && !use_hi) continue;

      int nb = use_hi ? static_cast<int>(cs.hi_card_keys.size()) : std::min(cs.n_bins, 254);
      int ns = nb + 1;
      int hi_idx = use_hi ? cs.hi_card_idx : -1;

      std::vector<int> slots(N);
      std::vector<double> tot_cnt(ns, 0.0);
      std::vector<double> fold_cnt(static_cast<size_t>(k_cv_use) * ns, 0.0);
      if (use_hi) {
        const int16_t* hcol = grid.hi_card_col(hi_idx);
        for (int i = 0; i < N; ++i) {
          int16_t hv = hcol[i];
          int s = (hv >= 0 && hv < nb) ? static_cast<int>(hv) : nb;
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

      const double prior_w = (nb > 32) ? 20.0 : 12.0;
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
            pw_eff = prior_w * std::clamp(0.25 / pvar, 1.0, 20.0);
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

        Candidate cd;
        cd.col = j;
        cd.hi_idx = hi_idx;
        cd.ch = ch;
        cd.n_slots = ns;
        cd.r2_oof = r2;
        cd.oof_vals = oof_buf;
        cd.lookup.resize(ns, 0.0);

        double full_prior = y_mean_ch[ch];
        double pw_full = prior_w;
        if (bin_log_odds) {
          double cp = std::clamp(full_prior, 1e-4, 1.0 - 1e-4);
          double pvar = std::max(1e-4, cp * (1.0 - cp));
          pw_full = prior_w * std::clamp(0.25 / pvar, 1.0, 20.0);
        }
        for (int s = 0; s < ns; ++s) {
          if (tot_cnt[s] > 1e-12) {
            cd.lookup[s] = map_te_val(tot_sum[s], tot_cnt[s], full_prior, pw_full);
          }
        }
        col_cands[j].push_back(std::move(cd));
      }
    }

    std::vector<Candidate> cands;
    for (int j = 0; j < n_scan_cols; ++j) {
      for (auto& cd : col_cands[j]) {
        cands.push_back(std::move(cd));
      }
    }
    if (cands.empty()) return;
    std::sort(cands.begin(), cands.end(), cand_better);
    const int max_te_keep = any_nom_cat ? 24 : 12;
    if (static_cast<int>(cands.size()) > max_te_keep) cands.resize(max_te_keep);

    const int keep = std::min(max_te_keep, static_cast<int>(cands.size()));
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
