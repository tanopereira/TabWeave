#ifndef TABWEAVE_GEODESIC_TRANSPORT_HPP
#define TABWEAVE_GEODESIC_TRANSPORT_HPP

#include "manifold_graph.hpp"
#include "math_primitives.hpp"
#include "quantized_grid.hpp"
#include <Eigen/Cholesky>
#include <Eigen/Dense>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace tabweave {

struct GLTConfig {
  TaskType task = TaskType::Regression;
  int num_classes = 1;
  int n_threads = 4;
  int seed = 42;
  int verbose = 0;
  bool use_ts_refinement = true;
  math::LogFn log_fn = nullptr;

  int preset = 0;            // 0 = balanced, 1 = fast, 2 = best
  int k_folds = -1;          // <= 0 keeps preset/scale-adaptive default; > 0 clamped to [2, 10]
  int active_folds = -1;     // <= 0 runs all K_cv folds; > 0 clamped to [1, K_cv]
  double time_limit_sec = 0.0;
  bool surrogate_mode = false;

  // Optional tunable hyperparameter overrides (< 0 preserves scale-adaptive defaults)
  int n_landmarks = -1;
  int r_eval = -1;
  int top_k = -1;
  int tangent_dim = -1;
  int emb_dim = -1;
  int hidden_dim = -1;
  int max_steps = -1;
  double metric_lr = -1.0;
  double weight_decay = -1.0;
  double lambda_0 = -1.0;
  double bw_mult = -1.0;
  int max_cliffs = -1;
  int n_heads = -1;
  bool use_manifold_index = true;
  int manifold_max_support = 16384; // Max indexed support rows for ResManifold (subsampled above this)
  std::vector<int> cat_cols;
};

struct CliffSplit {
  int col = 0;
  uint8_t bin = 0;
  bool is_cat = false;
  bool miss_left = true;
  float threshold_z = 0.0f;
  uint64_t cat_mask = 0ULL;
  double oof_gain = 0.0;
};

struct NominalCatChannel {
  int col = 0;
  int hi_idx = -1;
  int n_slots = 1;
  std::vector<float> reliability; // length n_slots + 1 (last slot = unseen/missing -> 0.0f)
};

struct GLTHead {
  int head_id = 0;
  int r_tang = 0;
  int emb_dim = 8;
  int hid_dim = 32;
  int d_tot = 0;
  int top_k = 64;
  std::vector<int> tang_chan_idx;

  double base_lambda_0 = 0.25;
  double bw_mult = 1.0;
  double tau_gate = 0.12;
  double reg_p0 = 0.04;
  double reg_pt = 1.0;
  Eigen::VectorXd reg_p0_c;        // out_dim (optional per-class regularization; falls back to reg_p0)
  Eigen::VectorXd reg_pt_c;        // out_dim (optional per-class regularization; falls back to reg_pt)
  float tang_scale = 1.0f;
  float d_ref = 0.0f;

  inline double p0_at(int c) const noexcept {
    return (c >= 0 && c < reg_p0_c.size()) ? reg_p0_c(c) : reg_p0;
  }
  inline double pt_at(int c) const noexcept {
    return (c >= 0 && c < reg_pt_c.size()) ? reg_pt_c(c) : reg_pt;
  }

  // Metric parameters
  Eigen::MatrixXf W1;              // hid_dim x D_in
  Eigen::VectorXf b1;              // hid_dim
  Eigen::MatrixXf W2;              // emb_dim x hid_dim
  Eigen::MatrixXf V_lin;           // emb_dim x D_in
  Eigen::VectorXf log_s_cont;      // P_cont
  Eigen::VectorXf log_omega_cliff; // M_cliff
  Eigen::VectorXf log_gamma_te;    // D_te
  Eigen::VectorXf log_nu_nom;      // C_nom
  float log_lambda0 = 0.0f;        // scalar head shrinkage log-scale

  // Stored evaluation landmarks (R_eval)
  Eigen::MatrixXf Psi_lm;             // R_eval x d_tot
  Eigen::VectorXf psi_lm_sq;          // R_eval
  Eigen::MatrixXf tang_lm;            // R_eval x r_tang
  std::vector<uint16_t> lm_nom_slots; // R_eval * C_nom row-major
  std::vector<float> lm_nom_rho;      // R_eval * C_nom row-major
  Eigen::MatrixXd lm_h;               // R_eval x 1 (Reg/Bin) or R_eval x out_dim (Multiclass)
  Eigen::MatrixXd lm_g;               // R_eval x out_dim
  Eigen::MatrixXd lm_h_res;           // R_eval x curv_cols (optional residual transport)
  Eigen::MatrixXd lm_g_res;           // R_eval x out_dim (optional residual transport)
};

namespace glt_detail {

constexpr uint32_t kGLTSerVersion = 7u;
constexpr uint8_t kGLTSerMagic[4] = {'G', 'L', 'T', '1'};

inline uint64_t fnv1a_64(const uint8_t* data, size_t len) noexcept {
  uint64_t h = 14695981039346656037ULL;
  for (size_t i = 0; i < len; ++i) {
    h ^= static_cast<uint64_t>(data[i]);
    h *= 1099511628211ULL;
  }
  return h;
}

class BufWriter {
public:
  std::vector<uint8_t> buf;
  BufWriter() { buf.reserve(65536); }

  void write_bytes(const void* src, size_t n_bytes) {
    if (n_bytes == 0) return;
    size_t old_sz = buf.size();
    buf.resize(old_sz + n_bytes);
    std::memcpy(buf.data() + old_sz, src, n_bytes);
  }
  template <typename T>
  void write_val(const T& v) {
    static_assert(std::is_trivially_copyable_v<T>);
    write_bytes(&v, sizeof(T));
  }
  void write_bool(bool v) { write_val<uint8_t>(v ? 1u : 0u); }
  void write_i32(int32_t v) { write_val(v); }
  void write_u32(uint32_t v) { write_val(v); }
  void write_u64(uint64_t v) { write_val(v); }
  void write_i64(int64_t v) { write_val(v); }
  void write_f32(float v) { write_val(v); }
  void write_f64(double v) { write_val(v); }
  void write_u8(uint8_t v) { write_val(v); }

  template <typename T>
  void write_pod_vec(const std::vector<T>& v) {
    static_assert(std::is_trivially_copyable_v<T>);
    uint64_t n = static_cast<uint64_t>(v.size());
    write_u64(n);
    if (n > 0) write_bytes(v.data(), static_cast<size_t>(n) * sizeof(T));
  }
  void write_vec_xf(const Eigen::VectorXf& v) {
    int64_t n = static_cast<int64_t>(v.size());
    write_i64(n);
    if (n > 0) write_bytes(v.data(), static_cast<size_t>(n) * sizeof(float));
  }
  void write_vec_xd(const Eigen::VectorXd& v) {
    int64_t n = static_cast<int64_t>(v.size());
    write_i64(n);
    if (n > 0) write_bytes(v.data(), static_cast<size_t>(n) * sizeof(double));
  }
  void write_mat_xf(const Eigen::MatrixXf& m) {
    int64_t r = static_cast<int64_t>(m.rows());
    int64_t c = static_cast<int64_t>(m.cols());
    write_i64(r);
    write_i64(c);
    if (r > 0 && c > 0) write_bytes(m.data(), static_cast<size_t>(r) * static_cast<size_t>(c) * sizeof(float));
  }
  void write_mat_xd(const Eigen::MatrixXd& m) {
    int64_t r = static_cast<int64_t>(m.rows());
    int64_t c = static_cast<int64_t>(m.cols());
    write_i64(r);
    write_i64(c);
    if (r > 0 && c > 0) write_bytes(m.data(), static_cast<size_t>(r) * static_cast<size_t>(c) * sizeof(double));
  }
};

class BufReader {
public:
  BufReader(const uint8_t* data, size_t payload_end)
      : data_(data), pos_(0), end_(payload_end) {}

  size_t pos() const noexcept { return pos_; }
  size_t end() const noexcept { return end_; }

  void ensure_available(size_t n_bytes) const {
    if (pos_ > end_ || n_bytes > end_ - pos_) {
      throw std::runtime_error("GLT deserialization error: unexpected end of buffer");
    }
  }
  void read_bytes(void* dst, size_t n_bytes) {
    ensure_available(n_bytes);
    if (n_bytes > 0) {
      std::memcpy(dst, data_ + pos_, n_bytes);
      pos_ += n_bytes;
    }
  }
  template <typename T>
  T read_val() {
    static_assert(std::is_trivially_copyable_v<T>);
    T v{};
    read_bytes(&v, sizeof(T));
    return v;
  }
  bool read_bool() {
    uint8_t b = read_val<uint8_t>();
    if (b > 1u) throw std::runtime_error("GLT deserialization error: invalid boolean");
    return b != 0u;
  }
  int32_t read_i32() { return read_val<int32_t>(); }
  uint32_t read_u32() { return read_val<uint32_t>(); }
  uint64_t read_u64() { return read_val<uint64_t>(); }
  int64_t read_i64() { return read_val<int64_t>(); }
  float read_f32() { return read_val<float>(); }
  double read_f64() { return read_val<double>(); }
  uint8_t read_u8() { return read_val<uint8_t>(); }

  size_t read_checked_count(size_t elem_size) {
    uint64_t n = read_u64();
    if (elem_size > 0 && n > (end_ - pos_) / elem_size) {
      throw std::runtime_error("GLT deserialization error: corrupt vector count");
    }
    return static_cast<size_t>(n);
  }
  template <typename T>
  void read_pod_vec(std::vector<T>& out) {
    static_assert(std::is_trivially_copyable_v<T>);
    size_t n = read_checked_count(sizeof(T));
    out.resize(n);
    if (n > 0) read_bytes(out.data(), n * sizeof(T));
  }
  void read_vec_xf(Eigen::VectorXf& out) {
    int64_t n = read_i64();
    if (n < 0 || static_cast<uint64_t>(n) > (end_ - pos_) / sizeof(float)) {
      throw std::runtime_error("GLT deserialization error: invalid VectorXf length");
    }
    out.resize(static_cast<Eigen::Index>(n));
    if (n > 0) read_bytes(out.data(), static_cast<size_t>(n) * sizeof(float));
  }
  void read_vec_xd(Eigen::VectorXd& out) {
    int64_t n = read_i64();
    if (n < 0 || static_cast<uint64_t>(n) > (end_ - pos_) / sizeof(double)) {
      throw std::runtime_error("GLT deserialization error: invalid VectorXd length");
    }
    out.resize(static_cast<Eigen::Index>(n));
    if (n > 0) read_bytes(out.data(), static_cast<size_t>(n) * sizeof(double));
  }
  template <typename MatT, typename ElemT>
  void read_mat_impl(MatT& out) {
    int64_t r = read_i64();
    int64_t c = read_i64();
    if (r < 0 || c < 0) throw std::runtime_error("GLT deserialization error: negative dims");
    uint64_t ur = static_cast<uint64_t>(r), uc = static_cast<uint64_t>(c);
    if (ur > 0 && uc > 0) {
      uint64_t avail = (end_ - pos_) / sizeof(ElemT);
      if (ur > avail || uc > avail / ur) throw std::runtime_error("GLT deserialization error: corrupt dims");
    }
    out.resize(static_cast<Eigen::Index>(r), static_cast<Eigen::Index>(c));
    if (r > 0 && c > 0) read_bytes(out.data(), static_cast<size_t>(r) * static_cast<size_t>(c) * sizeof(ElemT));
  }
  void read_mat_xf(Eigen::MatrixXf& out) { read_mat_impl<Eigen::MatrixXf, float>(out); }
  void read_mat_xd(Eigen::MatrixXd& out) { read_mat_impl<Eigen::MatrixXd, double>(out); }

private:
  const uint8_t* data_ = nullptr;
  size_t pos_ = 0;
  size_t end_ = 0;
};

struct PackedAdamParam {
  Eigen::MatrixXf val;
  Eigen::MatrixXf m;
  Eigen::MatrixXf v;

  void init(int r, int c, float fill_v = 0.0f) {
    val = Eigen::MatrixXf::Constant(r, c, fill_v);
    m = Eigen::MatrixXf::Zero(r, c);
    v = Eigen::MatrixXf::Zero(r, c);
  }
  void step(const Eigen::MatrixXf& grad, double lr, double b1, double b2, double eps,
            double b1_corr, double b2_corr, double wd = 0.0, double clip_norm = 5.0) {
    double gn2 = 0.0;
    const float* gp_c = grad.data();
    const int n = static_cast<int>(val.size());
    for (int i = 0; i < n; ++i) {
      double g = static_cast<double>(gp_c[i]);
      if (std::isfinite(g)) gn2 += g * g;
    }
    double gn = std::sqrt(gn2);
    float g_scale = (clip_norm > 0.0 && gn > clip_norm) ? static_cast<float>(clip_norm / gn) : 1.0f;

    float alpha = static_cast<float>(lr * std::sqrt(b2_corr) / std::max(1e-12, b1_corr));
    float eps_s = static_cast<float>(eps * std::sqrt(b2_corr));
    float fb1 = static_cast<float>(b1), omb1 = static_cast<float>(1.0 - b1);
    float fb2 = static_cast<float>(b2), omb2 = static_cast<float>(1.0 - b2);
    float wd_s = std::min(0.4f, static_cast<float>(lr * wd));

    float* vp = val.data();
    float* mp = m.data();
    float* wp = v.data();
    for (int i = 0; i < n; ++i) {
      float g = std::isfinite(gp_c[i]) ? (gp_c[i] * g_scale) : 0.0f;
      mp[i] = fb1 * mp[i] + omb1 * g;
      wp[i] = fb2 * wp[i] + omb2 * g * g;
      float upd = alpha * mp[i] / (std::sqrt(std::max(0.0f, wp[i])) + eps_s);
      vp[i] = (wd_s > 0.0f) ? (vp[i] * (1.0f - wd_s) - upd) : (vp[i] - upd);
    }
  }
};

inline double oof_channel_r2(const float* x, int N, const Eigen::MatrixXd& Y_ch,
                             const std::vector<int>& fold_of, int K,
                             const double* sw) {
  const int C = static_cast<int>(Y_ch.cols());
  double best_r2 = 0.0;
  for (int ch = 0; ch < C; ++ch) {
    const double* yc = Y_ch.col(ch).data();
    double fold_sx[10] = {}, fold_sxx[10] = {}, fold_sy[10] = {}, fold_sxy[10] = {}, fold_w[10] = {};
    double tot_w = 0.0, tot_y = 0.0;
    for (int i = 0; i < N; ++i) {
      int f = fold_of[i];
      double wi = sw ? sw[i] : 1.0;
      double xi = static_cast<double>(x[i]);
      double yi = yc[i];
      fold_w[f] += wi;
      fold_sx[f] += wi * xi;
      fold_sxx[f] += wi * xi * xi;
      fold_sy[f] += wi * yi;
      fold_sxy[f] += wi * xi * yi;
      tot_w += wi;
      tot_y += wi * yi;
    }
    if (tot_w <= 1e-12) continue;
    double tot_sx = 0.0, tot_sxx = 0.0, tot_sxy = 0.0;
    for (int f = 0; f < K; ++f) {
      tot_sx += fold_sx[f];
      tot_sxx += fold_sxx[f];
      tot_sxy += fold_sxy[f];
    }
    double y_m = tot_y / tot_w;
    double tot_yy = 0.0;
    for (int i = 0; i < N; ++i) {
      double wi = sw ? sw[i] : 1.0;
      double dy = yc[i] - y_m;
      tot_yy += wi * dy * dy;
    }
    if (tot_yy <= 1e-12) continue;

    // 1. Cross-fitted linear R^2
    std::vector<double> yhat(N, y_m);
    for (int f = 0; f < K; ++f) {
      double tr_w = tot_w - fold_w[f];
      if (tr_w <= 1e-12) continue;
      double mx = (tot_sx - fold_sx[f]) / tr_w;
      double my = (tot_y - fold_sy[f]) / tr_w;
      double vxx = std::max(0.0, (tot_sxx - fold_sxx[f]) - tr_w * mx * mx);
      double vxy = (tot_sxy - fold_sxy[f]) - tr_w * mx * my;
      double slope = vxy / (vxx + 4.0);
      for (int i = 0; i < N; ++i) {
        if (fold_of[i] == f) yhat[i] = my + slope * (static_cast<double>(x[i]) - mx);
      }
    }
    double sse_lin = 0.0;
    for (int i = 0; i < N; ++i) {
      double wi = sw ? sw[i] : 1.0;
      double d = yc[i] - yhat[i];
      sse_lin += wi * d * d;
    }
    double r2_lin = std::max(0.0, 1.0 - sse_lin / tot_yy);
    if (r2_lin > best_r2) best_r2 = r2_lin;

    // 2. Cross-fitted 8-quantile binned non-linear R^2
    if (N >= 64) {
      double x_min = static_cast<double>(x[0]), x_max = x_min;
      for (int i = 1; i < N; ++i) {
        double xi = static_cast<double>(x[i]);
        if (xi < x_min) x_min = xi;
        if (xi > x_max) x_max = xi;
      }
      if (x_max - x_min > 1e-9) {
        constexpr int kB = 8;
        double bw_sum[kB] = {}, bw_w[kB] = {}, fbw_sum[10][kB] = {}, fbw_w[10][kB] = {};
        std::vector<int> qbin(N, 0);
        double inv_span = static_cast<double>(kB) / (x_max - x_min);
        for (int i = 0; i < N; ++i) {
          int b = std::clamp(static_cast<int>((static_cast<double>(x[i]) - x_min) * inv_span), 0, kB - 1);
          qbin[i] = b;
          int f = fold_of[i];
          double wi = sw ? sw[i] : 1.0;
          bw_sum[b] += wi * yc[i];
          bw_w[b] += wi;
          fbw_sum[f][b] += wi * yc[i];
          fbw_w[f][b] += wi;
        }
        double sse_bin = 0.0;
        for (int i = 0; i < N; ++i) {
          int f = fold_of[i];
          int b = qbin[i];
          double tr_w = tot_w - fold_w[f];
          double my = (tr_w > 1e-12) ? ((tot_y - fold_sy[f]) / tr_w) : y_m;
          double cw = bw_w[b] - fbw_w[f][b];
          double cs = bw_sum[b] - fbw_sum[f][b];
          double pred = (cs + 8.0 * my) / (cw + 8.0);
          double wi = sw ? sw[i] : 1.0;
          double d = yc[i] - pred;
          sse_bin += wi * d * d;
        }
        double r2_bin = std::max(0.0, 1.0 - sse_bin / tot_yy);
        if (r2_bin > best_r2) best_r2 = r2_bin;
      }
    }
  }
  return std::isfinite(best_r2) ? best_r2 : 0.0;
}

} // namespace glt_detail

struct GLTEmbeddedFitResult {
  bool active = false;
  int active_folds = 0;
  Eigen::MatrixXd train_oof_delta;     // n_train x out_dim (raw target units)
  Eigen::VectorXd train_oof_neff;      // n_train
  Eigen::MatrixXd val_delta;           // n_val x out_dim (raw target units, when val_grid passed)
  Eigen::VectorXd val_neff;            // n_val
  bool res_active = false;
  Eigen::MatrixXd train_oof_res_delta; // n_train x out_dim (raw target units)
  Eigen::MatrixXd val_res_delta;       // n_val x out_dim (raw target units)
  // Optional Stage-0 learned-space manifold handoff for TabWeave shared topology
  bool has_stage0_manifold = false;
  manifold::ConsensusGenieManifold stage0_manifold;
  GLTHead stage0_manifold_head;
};

class GeodesicTransport {
public:
  GLTConfig cfg;
  int n_features = 0;
  int out_dim = 1;
  bool is_fitted = false;
  bool stopped_early_by_time_limit = false;

  DualFeatureGrid grid_spec;
  DiscreteTargetEncoder disc_te;

  double y_mean = 0.0;
  double y_std = 1.0;
  std::vector<double> prior_logits;

  // Channel specification (continuous/qnorm/missingness)
  int P_cont = 0;
  int D_te = 0;
  int D_in = 0;
  std::vector<int> chan_source_col;
  std::vector<uint8_t> chan_is_qnorm;
  std::vector<uint8_t> chan_is_miss;
  std::vector<int> chan_miss_idx;
  std::vector<int> chan_nbins;
  Eigen::VectorXd chan_mean;
  Eigen::VectorXd chan_inv_std;
  Eigen::VectorXd eb_gate;

  // Cliff & nominal banks
  std::vector<CliffSplit> cliffs;
  std::vector<NominalCatChannel> nom_chans;

  // Macro additive hinge-spline & bilinear pair anchor ([U_all, hinges, pairs, 1] * W_macro)
  std::vector<int> macro_spline_cols;
  std::vector<int> macro_pair_a;
  std::vector<int> macro_pair_b;
  Eigen::MatrixXd W_macro; // macro_design_cols() x out_dim

  // Ensemble of Geodesic Transport Heads
  std::vector<GLTHead> heads;
  std::vector<double> head_weights; // length = 1 + heads.size()

  // Decoupled residual-transport parameters & head weights (optional)
  bool has_res_transport = false;
  double res_bw_scale = 1.0;
  double res_reg_mult = 1.0;
  int res_tang_dim = 0;
  Eigen::VectorXd res_p0_c;
  std::vector<double> res_head_weights; // length == heads.size() when active

  // Full-N / Genie-MST barrier manifold residual transport (optional, GLT1 v6)
  bool has_manifold_res = false;
  manifold::ConsensusGenieManifold manifold_res_index;
  GLTHead manifold_res_head;          // metric params only (no stored Psi_lm)
  Eigen::MatrixXd manifold_res_h;     // N_idx x curv_cols
  Eigen::MatrixXd manifold_res_g;     // N_idx x out_dim
  Eigen::MatrixXf manifold_res_tang;  // N_idx x manifold_res_tang_dim
  double manifold_res_bw_scale = 1.0;
  double manifold_res_reg_mult = 1.0;
  double manifold_res_barrier_gamma = 0.0;
  double manifold_res_weight = 0.0;
  int manifold_res_tang_dim = 0;
  int manifold_res_top_k = 32;
  Eigen::VectorXd manifold_res_p0_c;

  // Post-hoc calibration & uncertainty SE calibration
  double temp_scale = 1.0;
  bool use_beta_cal = false;
  double cal_beta_a = 1.0;
  double cal_beta_b = 1.0;
  std::vector<double> cal_bias;
  double se_c0 = 0.0;
  double se_c1 = 1.0;
  double min_se = 1e-6;
  double lm_density_scale = 1.0;

  std::vector<double> feat_importances;

  // In-memory training OOF (N x out_dim and N; omitted from serialized blob)
  Eigen::MatrixXd train_oof_preds;
  Eigen::MatrixXd train_oof_eta;
  Eigen::VectorXd train_oof_neff;

  void reset() {
    n_features = 0;
    out_dim = 1;
    is_fitted = false;
    stopped_early_by_time_limit = false;
    grid_spec = DualFeatureGrid{};
    disc_te = DiscreteTargetEncoder{};
    y_mean = 0.0;
    y_std = 1.0;
    prior_logits.clear();
    P_cont = 0;
    D_te = 0;
    D_in = 0;
    chan_source_col.clear();
    chan_is_qnorm.clear();
    chan_is_miss.clear();
    chan_miss_idx.clear();
    chan_nbins.clear();
    chan_mean.resize(0);
    chan_inv_std.resize(0);
    eb_gate.resize(0);
    cliffs.clear();
    nom_chans.clear();
    macro_spline_cols.clear();
    macro_pair_a.clear();
    macro_pair_b.clear();
    W_macro.resize(0, 0);
    heads.clear();
    head_weights.clear();
    has_res_transport = false;
    res_bw_scale = 1.0;
    res_reg_mult = 1.0;
    res_tang_dim = 0;
    res_p0_c.resize(0);
    res_head_weights.clear();
    has_manifold_res = false;
    manifold_res_index.reset();
    manifold_res_head = GLTHead{};
    manifold_res_h.resize(0, 0);
    manifold_res_g.resize(0, 0);
    manifold_res_tang.resize(0, 0);
    manifold_res_bw_scale = 1.0;
    manifold_res_reg_mult = 1.0;
    manifold_res_barrier_gamma = 0.0;
    manifold_res_weight = 0.0;
    manifold_res_tang_dim = 0;
    manifold_res_top_k = 32;
    manifold_res_p0_c.resize(0);
    temp_scale = 1.0;
    use_beta_cal = false;
    cal_beta_a = 1.0;
    cal_beta_b = 1.0;
    cal_bias.clear();
    se_c0 = 0.0;
    se_c1 = 1.0;
    min_se = 1e-6;
    lm_density_scale = 1.0;
    feat_importances.clear();
    train_oof_preds.resize(0, 0);
    train_oof_eta.resize(0, 0);
    train_oof_neff.resize(0);
  }

  // Computes exact analytical forward + backward pass for a single head on a query batch.
  // Exposed statically so Test 18a can verify exact < 1e-5 gradient parity against finite differences.
  static double eval_head_batch_fwd_bwd(
      TaskType task,
      int out_dim,
      int B,
      int R,
      int D_in,
      int P_cont,
      int M_cliff,
      int D_te,
      int C_nom,
      const GLTHead& head,
      const Eigen::MatrixXf& U_q,          // B x D_in
      const Eigen::MatrixXf& cliff_q,      // B x M_cliff (raw continuous z - thr, or cat ±1)
      const uint8_t* cliff_q_miss,         // B * M_cliff col-major or nullptr
      const uint16_t* q_nom_slots,         // B * C_nom row-major
      const float* q_nom_rho,              // B * C_nom row-major
      const Eigen::MatrixXf& T_q,          // B x r_tang
      const Eigen::MatrixXd& eta_macro_q,  // B x out_dim
      const double* y_q_norm,              // B
      const double* sw_q,                  // B or nullptr
      const Eigen::MatrixXf& U_lm,         // R x D_in
      const Eigen::MatrixXf& cliff_lm,     // R x M_cliff
      const uint8_t* cliff_lm_miss,        // R * M_cliff or nullptr
      const uint16_t* lm_nom_slots,        // R * C_nom row-major
      const float* lm_nom_rho,             // R * C_nom row-major
      const Eigen::MatrixXf& T_lm,         // R x r_tang
      const Eigen::MatrixXd& lm_h,         // R x 1 or R x out_dim
      const Eigen::MatrixXd& lm_g,         // R x out_dim
      const int* q_folds,                  // B or nullptr (if non-null & lm_folds non-null, masks same fold)
      const int* lm_folds,                 // R or nullptr
      const float* u_q_sq,                 // B or nullptr (for exact duplicate check on raw U_all)
      const float* u_lm_sq,                // R or nullptr
      const Eigen::MatrixXf* U_lm_for_dup, // if non-null along with u_q_sq/u_lm_sq, masks raw_d2 < 1e-8
      bool mask_duplicates,
      bool compute_grad,
      Eigen::MatrixXd* out_eta,            // B x out_dim (optional)
      Eigen::VectorXd* out_neff,           // B (optional)
      Eigen::VectorXd* out_lev,            // B (optional)
      Eigen::MatrixXf* g_W1 = nullptr,
      Eigen::VectorXf* g_b1 = nullptr,
      Eigen::MatrixXf* g_W2 = nullptr,
      Eigen::MatrixXf* g_V = nullptr,
      Eigen::VectorXf* g_log_s = nullptr,
      Eigen::VectorXf* g_log_w = nullptr,
      Eigen::VectorXf* g_log_g = nullptr,
      Eigen::VectorXf* g_log_nu = nullptr,
      float* g_log_lam0 = nullptr) {
    if (B <= 0 || R <= 0) return 0.0;
    const int d_tot = head.d_tot;
    const int r_t = head.r_tang;
    const int k_top = std::min(head.top_k, R);
    const float inv_tau = 1.0f / static_cast<float>(std::max(1e-3, head.tau_gate));
    const double lam0 = std::exp(static_cast<double>(head.log_lambda0));

    // Precompute scaled channel multipliers
    Eigen::VectorXf s_cont(P_cont);
    for (int p = 0; p < P_cont; ++p) s_cont(p) = std::exp(head.log_s_cont(p));
    Eigen::VectorXf sqrt_w_cliff(M_cliff);
    for (int m = 0; m < M_cliff; ++m) sqrt_w_cliff(m) = std::exp(0.5f * head.log_omega_cliff(m));
    Eigen::VectorXf g_te(D_te);
    for (int t = 0; t < D_te; ++t) g_te(t) = std::exp(head.log_gamma_te(t));
    Eigen::VectorXf nu_nom(C_nom);
    for (int c = 0; c < C_nom; ++c) nu_nom(c) = std::exp(head.log_nu_nom(c));

    auto encode_psi = [&](const Eigen::MatrixXf& U_rows,
                          const Eigen::MatrixXf& C_rows,
                          const uint8_t* c_miss,
                          Eigen::MatrixXf& H_pre,
                          Eigen::MatrixXf& H_act,
                          Eigen::MatrixXf& Psi_out) {
      const int nr = static_cast<int>(U_rows.rows());
      if (head.hid_dim > 0 && D_in > 0 && head.emb_dim > 0) {
        H_pre.resize(nr, head.hid_dim);
        math::gemm_f32(false, true, nr, head.hid_dim, D_in, U_rows, head.W1, H_pre, 1.0f, 0.0f);
        H_act.resize(nr, head.hid_dim);
        for (int j = 0; j < head.hid_dim; ++j) {
          const float bj = head.b1(j);
          const float* src = H_pre.col(j).data();
          float* dst = H_act.col(j).data();
          float* pre = H_pre.col(j).data();
          for (int i = 0; i < nr; ++i) {
            float z = src[i] + bj;
            pre[i] = z;
            float sig = 1.0f / (1.0f + std::exp(-std::clamp(z, -40.0f, 40.0f)));
            dst[i] = z * sig;
          }
        }
      }
      Psi_out.resize(nr, d_tot);
      int off = 0;
      if (M_cliff > 0) {
        for (int m = 0; m < M_cliff; ++m) {
          float swm = sqrt_w_cliff(m);
          const float* cm = C_rows.col(m).data();
          float* dst = Psi_out.col(off + m).data();
          const bool is_cat_c = (c_miss != nullptr && c_miss[static_cast<size_t>(m) * nr] != 0u);
          if (c_miss == nullptr) {
            for (int i = 0; i < nr; ++i) dst[i] = swm * std::tanh(cm[i] * inv_tau);
          } else {
            const uint8_t* ms = c_miss + static_cast<size_t>(m) * nr;
            for (int i = 0; i < nr; ++i) {
              dst[i] = ms[i] ? (swm * cm[i]) : (swm * std::tanh(cm[i] * inv_tau));
            }
          }
          (void)is_cat_c;
        }
        off += M_cliff;
      }
      if (P_cont > 0) {
        for (int p = 0; p < P_cont; ++p) {
          const float sp = s_cont(p);
          const float* up = U_rows.col(p).data();
          float* dst = Psi_out.col(off + p).data();
          for (int i = 0; i < nr; ++i) dst[i] = sp * up[i];
        }
        off += P_cont;
      }
      if (head.emb_dim > 0) {
        Eigen::Map<Eigen::MatrixXf, 0, Eigen::OuterStride<>> Phi_view(
            Psi_out.col(off).data(), nr, head.emb_dim, Eigen::OuterStride<>(nr));
        if (D_in > 0 && head.hid_dim > 0) {
          math::gemm_f32_raw(false, true, nr, head.emb_dim, head.hid_dim,
                             H_act.data(), nr, head.W2.data(), head.emb_dim,
                             Phi_view.data(), nr, 1.0f, 0.0f);
          math::gemm_f32_raw(false, true, nr, head.emb_dim, D_in,
                             U_rows.data(), nr, head.V_lin.data(), head.emb_dim,
                             Phi_view.data(), nr, 1.0f, 1.0f);
        } else if (D_in > 0) {
          math::gemm_f32_raw(false, true, nr, head.emb_dim, D_in,
                             U_rows.data(), nr, head.V_lin.data(), head.emb_dim,
                             Phi_view.data(), nr, 1.0f, 0.0f);
        } else {
          Phi_view.setZero();
        }
        off += head.emb_dim;
      }
      if (D_te > 0) {
        for (int t = 0; t < D_te; ++t) {
          const float gt = g_te(t);
          const float* ut = U_rows.col(P_cont + t).data();
          float* dst = Psi_out.col(off + t).data();
          for (int i = 0; i < nr; ++i) dst[i] = gt * ut[i];
        }
        off += D_te;
      }
    };

    Eigen::MatrixXf H_pre_q, H_act_q, Psi_q;
    Eigen::MatrixXf H_pre_lm, H_act_lm, Psi_lm;
    encode_psi(U_q, cliff_q, cliff_q_miss, H_pre_q, H_act_q, Psi_q);
    encode_psi(U_lm, cliff_lm, cliff_lm_miss, H_pre_lm, H_act_lm, Psi_lm);

    Eigen::VectorXf q_sq(B), lm_sq(R);
    for (int i = 0; i < B; ++i) q_sq(i) = 0.0f;
    for (int j = 0; j < R; ++j) lm_sq(j) = 0.0f;
    for (int d = 0; d < d_tot; ++d) {
      const float* qp = Psi_q.col(d).data();
      const float* rp = Psi_lm.col(d).data();
      for (int i = 0; i < B; ++i) q_sq(i) += qp[i] * qp[i];
      for (int j = 0; j < R; ++j) lm_sq(j) += rp[j] * rp[j];
    }

    // D_pack(B x R) = ||Psi_q||^2 + ||Psi_lm||^2 - 2 Psi_q * Psi_lm^T
    Eigen::MatrixXf D_pack(B, R);
    if (d_tot > 0) {
      math::gemm_f32(false, true, B, R, d_tot, Psi_q, Psi_lm, D_pack, -2.0f, 0.0f);
    } else {
      D_pack.setZero();
    }

    Eigen::MatrixXf raw_d2_mat;
    if (mask_duplicates && u_q_sq && u_lm_sq && U_lm_for_dup && D_in > 0) {
      raw_d2_mat.resize(B, R);
      math::gemm_f32(false, true, B, R, D_in, U_q, *U_lm_for_dup, raw_d2_mat, -2.0f, 0.0f);
    }

    Eigen::MatrixXf G_D_pack;
    if (compute_grad) G_D_pack = Eigen::MatrixXf::Zero(B, R);
    std::vector<double> grad_nu_accum(C_nom, 0.0);
    std::vector<Eigen::VectorXd> row_grad_nu(compute_grad ? B : 0, Eigen::VectorXd::Zero(C_nom));
    std::vector<double> row_losses(B, 0.0);
    std::vector<double> row_weights(B, 1.0);
    std::vector<double> row_grad_lam0(compute_grad ? B : 0, 0.0);

    if (out_eta) out_eta->resize(B, out_dim);
    if (out_neff) out_neff->resize(B);
    if (out_lev) out_lev->resize(B);

    const int m_dim = r_t + 1;
    const bool per_cls_h = (lm_h.cols() >= out_dim);
    auto lm_h_at = [&](int j, int co) noexcept -> double {
      return per_cls_h ? lm_h(j, co) : lm_h(j, 0);
    };
    const int h_cols = static_cast<int>(lm_h.cols());
    std::vector<uint8_t> lm_valid(R, 0u);
    for (int j = 0; j < R; ++j) {
      double mx = 0.0;
      for (int hc = 0; hc < h_cols; ++hc) mx = std::max(mx, lm_h(j, hc));
      lm_valid[j] = (mx > 1e-12) ? 1u : 0u;
    }

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (B >= 16)
#endif
    for (int b = 0; b < B; ++b) {
      const float qs_b = q_sq(b);
      const int qf = q_folds ? q_folds[b] : -1;
      const uint16_t* qns = (C_nom > 0 && q_nom_slots) ? (q_nom_slots + static_cast<size_t>(b) * C_nom) : nullptr;
      const float* qnr = (C_nom > 0 && q_nom_rho) ? (q_nom_rho + static_cast<size_t>(b) * C_nom) : nullptr;

      std::vector<std::pair<float, int>> cands;
      cands.reserve(R);
      std::vector<float> pack_dists(R, 0.0f);
      for (int j = 0; j < R; ++j) {
        if (!lm_valid[j]) continue;
        if (qf >= 0 && lm_folds && lm_folds[j] == qf) continue;
        if (raw_d2_mat.rows() == B) {
          float rd2 = u_q_sq[b] + u_lm_sq[j] + raw_d2_mat(b, j);
          bool dup_nom = true;
          if (C_nom > 0 && qns && lm_nom_slots) {
            const uint16_t* lns = lm_nom_slots + static_cast<size_t>(j) * C_nom;
            for (int c = 0; c < C_nom; ++c) {
              if (qns[c] != lns[c]) {
                dup_nom = false;
                break;
              }
            }
          }
          if (dup_nom && rd2 < 1e-7f) continue;
        }
        float raw_p = qs_b + lm_sq(j) + D_pack(b, j);
        float dp = (raw_p > 0.0f) ? raw_p : 0.0f;
        pack_dists[j] = raw_p;
        float dn = 0.0f;
        if (C_nom > 0 && qns && lm_nom_slots && qnr && lm_nom_rho) {
          const uint16_t* lns = lm_nom_slots + static_cast<size_t>(j) * C_nom;
          const float* lnr = lm_nom_rho + static_cast<size_t>(j) * C_nom;
          for (int c = 0; c < C_nom; ++c) {
            if (qns[c] != lns[c]) dn += nu_nom(c) * qnr[c] * lnr[c];
          }
        }
        cands.emplace_back(dp + dn, j);
      }

      if (cands.empty()) {
        Eigen::RowVectorXd em = eta_macro_q.row(b);
        if (out_eta) out_eta->row(b) = em;
        if (out_neff) (*out_neff)(b) = 0.0;
        if (out_lev) (*out_lev)(b) = 1.0;
        if (y_q_norm) {
          double wi = sw_q ? sw_q[b] : 1.0;
          row_weights[b] = wi;
          row_losses[b] = wi * math::compute_task_loss_from_eta(task, 1, out_dim, em.data(), y_q_norm + b);
        }
        continue;
      }

      const int K = std::min(k_top, static_cast<int>(cands.size()));
      if (K < static_cast<int>(cands.size())) {
        std::nth_element(cands.begin(), cands.begin() + K, cands.end(),
                         [](const auto& a, const auto& c) {
                           return (a.first != c.first) ? (a.first < c.first) : (a.second < c.second);
                         });
      }

      double d_min = static_cast<double>(cands[0].first);
      for (int k = 1; k < K; ++k) {
        if (static_cast<double>(cands[k].first) < d_min) d_min = static_cast<double>(cands[k].first);
      }

      double U1 = 0.0, U2 = 0.0;
      std::vector<double> u_vals(K, 0.0), w_tilde(K, 0.0);
      for (int k = 0; k < K; ++k) {
        double dk = static_cast<double>(cands[k].first) - d_min;
        double uk = (dk <= 50.0) ? std::exp(-dk) : 0.0;
        u_vals[k] = uk;
        U1 += uk;
        U2 += uk * uk;
      }
      if (U1 <= 1e-18) {
        u_vals[0] = 1.0;
        U1 = 1.0;
        U2 = 1.0;
      }
      const double inv_U1 = 1.0 / U1;
      for (int k = 0; k < K; ++k) w_tilde[k] = u_vals[k] * inv_U1;
      const double neff = (U2 > 1e-30) ? ((U1 * U1) / U2) : 1.0;
      const double sqrt_U2 = std::sqrt(std::max(1e-30, U2));

      const double d_ref_val = std::max(0.0, static_cast<double>(head.d_ref));
      const double d_eff = d_min - d_ref_val;
      const bool dmin_capped = (d_eff >= 16.0);
      const double dmin_cl = dmin_capped ? 16.0 : d_eff;
      const double lam_kish = lam0 * sqrt_U2 * inv_U1;
      const double lam_mass = 0.25 * lam0 * std::exp(dmin_cl) * inv_U1;
      const double lam_tot = lam_kish + lam_mass + 1e-4;

      std::vector<double> xi_buf;
      Eigen::MatrixXd Beta(m_dim, out_dim);
      Eigen::MatrixXd Q_mat(m_dim, out_dim);

      double trust_sum = 0.0;
      double lev_sum = 0.0;

      if (r_t == 0) {
        for (int co = 0; co < out_dim; ++co) {
          double P0 = head.p0_at(co);
          double num = 0.0, H0 = 0.0;
          for (int k = 0; k < K; ++k) {
            int j = cands[k].second;
            double wk = w_tilde[k];
            H0 += wk * lm_h_at(j, co);
            num += wk * lm_g(j, co);
          }
          double D0 = std::max(1e-12, H0 + lam_tot * P0);
          double b0 = num / D0;
          double q0 = 1.0 / D0;
          Beta(0, co) = b0;
          Q_mat(0, co) = q0;
          double tc = std::max(0.0, H0) / D0;
          double h_scale_c = std::max(1e-6, P0 / 0.04);
          trust_sum += tc;
          lev_sum += std::max(1.0 - tc, std::max(0.0, q0 * h_scale_c));
        }
      } else {
        xi_buf.resize(static_cast<size_t>(K) * m_dim);
        for (int k = 0; k < K; ++k) {
          int j = cands[k].second;
          double* xk = xi_buf.data() + static_cast<size_t>(k) * m_dim;
          xk[0] = 1.0;
          for (int t = 0; t < r_t; ++t) {
            xk[t + 1] = static_cast<double>(T_lm(j, t) - T_q(b, t));
          }
        }
        const bool same_h_all_c = (task != TaskType::Multiclass) ||
                                  (!per_cls_h && head.reg_p0_c.size() < out_dim && head.reg_pt_c.size() < out_dim);
        if (same_h_all_c) {
          Eigen::MatrixXd A = Eigen::MatrixXd::Zero(m_dim, m_dim);
          Eigen::MatrixXd R_rhs = Eigen::MatrixXd::Zero(m_dim, out_dim);
          double P0 = head.p0_at(0);
          double Pt = head.pt_at(0);
          A(0, 0) = lam_tot * P0;
          for (int t = 1; t < m_dim; ++t) A(t, t) = lam_tot * Pt;
          for (int k = 0; k < K; ++k) {
            int j = cands[k].second;
            double wk = w_tilde[k];
            double wh = wk * lm_h_at(j, 0);
            const double* xk = xi_buf.data() + static_cast<size_t>(k) * m_dim;
            for (int r = 0; r < m_dim; ++r) {
              double xr = wh * xk[r];
              for (int c = r; c < m_dim; ++c) A(r, c) += xr * xk[c];
              for (int co = 0; co < out_dim; ++co) R_rhs(r, co) += wk * xk[r] * lm_g(j, co);
            }
          }
          for (int r = 0; r < m_dim; ++r) {
            for (int c = r + 1; c < m_dim; ++c) A(c, r) = A(r, c);
          }
          Eigen::LLT<Eigen::MatrixXd> llt(A);
          if (llt.info() != Eigen::Success) {
            for (int r = 0; r < m_dim; ++r) A(r, r) += 1e-3;
            llt.compute(A);
          }
          Beta = llt.solve(R_rhs);
          Eigen::VectorXd q_vec = Eigen::VectorXd::Zero(m_dim);
          q_vec(0) = 1.0;
          llt.solveInPlace(q_vec);
          for (int co = 0; co < out_dim; ++co) Q_mat.col(co) = q_vec;
          double H0_mass = std::max(0.0, A(0, 0) - lam_tot * P0);
          double trust = H0_mass / std::max(1e-12, A(0, 0));
          double h_scale = std::max(1e-6, P0 / 0.04);
          trust_sum = static_cast<double>(out_dim) * trust;
          lev_sum = static_cast<double>(out_dim) * std::max(1.0 - trust, std::max(0.0, q_vec(0) * h_scale));
        } else {
          Eigen::MatrixXd A(m_dim, m_dim);
          Eigen::VectorXd r_vec(m_dim);
          Eigen::VectorXd q_vec(m_dim);
          for (int co = 0; co < out_dim; ++co) {
            double P0 = head.p0_at(co);
            double Pt = head.pt_at(co);
            A.setZero();
            r_vec.setZero();
            A(0, 0) = lam_tot * P0;
            for (int t = 1; t < m_dim; ++t) A(t, t) = lam_tot * Pt;
            for (int k = 0; k < K; ++k) {
              int j = cands[k].second;
              double wk = w_tilde[k];
              double wh = wk * lm_h_at(j, co);
              double wg = wk * lm_g(j, co);
              const double* xk = xi_buf.data() + static_cast<size_t>(k) * m_dim;
              for (int r = 0; r < m_dim; ++r) {
                double xr = wh * xk[r];
                for (int c = r; c < m_dim; ++c) A(r, c) += xr * xk[c];
                r_vec(r) += wg * xk[r];
              }
            }
            for (int r = 0; r < m_dim; ++r) {
              for (int c = r + 1; c < m_dim; ++c) A(c, r) = A(r, c);
            }
            Eigen::LLT<Eigen::MatrixXd> llt(A);
            if (llt.info() != Eigen::Success) {
              for (int r = 0; r < m_dim; ++r) A(r, r) += 1e-3;
              llt.compute(A);
            }
            Beta.col(co) = llt.solve(r_vec);
            q_vec.setZero();
            q_vec(0) = 1.0;
            llt.solveInPlace(q_vec);
            Q_mat.col(co) = q_vec;
            double H0_mass = std::max(0.0, A(0, 0) - lam_tot * P0);
            double tc = H0_mass / std::max(1e-12, A(0, 0));
            double h_scale_c = std::max(1e-6, P0 / 0.04);
            trust_sum += tc;
            lev_sum += std::max(1.0 - tc, std::max(0.0, q_vec(0) * h_scale_c));
          }
        }
      }

      Eigen::RowVectorXd eta_hat = eta_macro_q.row(b);
      if (task == TaskType::Multiclass && out_dim > 1) {
        double sum_d0 = 0.0;
        int cnt_d0 = 0;
        for (int co = 0; co < out_dim; ++co) {
          double d0 = Beta(0, co);
          if (std::isfinite(d0)) { sum_d0 += d0; ++cnt_d0; }
        }
        double mean_d0 = (cnt_d0 > 0) ? (sum_d0 / static_cast<double>(out_dim)) : 0.0;
        for (int co = 0; co < out_dim; ++co) {
          double d0 = Beta(0, co);
          if (std::isfinite(d0)) eta_hat(co) += (d0 - mean_d0);
        }
      } else {
        double d0 = Beta(0, 0);
        if (std::isfinite(d0)) eta_hat(0) += d0;
      }
      if (out_eta) out_eta->row(b) = eta_hat;
      if (out_neff || out_lev) {
        double inv_oc = 1.0 / static_cast<double>(std::max(1, out_dim));
        if (out_neff) (*out_neff)(b) = (trust_sum * inv_oc) * neff;
        if (out_lev) (*out_lev)(b) = lev_sum * inv_oc;
      }

      if (!y_q_norm) continue;
      double wi = sw_q ? sw_q[b] : 1.0;
      row_weights[b] = wi;

      // Task loss & logit gradient gamma_loss = d loss / d eta_hat
      double gl_s[32];
      std::vector<double> gl_d;
      double* gamma_loss = (out_dim <= 32) ? gl_s : (gl_d.resize(out_dim), gl_d.data());
      double l_b = 0.0;
      if (task == TaskType::Regression) {
        double d = eta_hat(0) - y_q_norm[b];
        l_b = 0.5 * d * d;
        gamma_loss[0] = wi * d;
      } else if (task == TaskType::Binary) {
        double e = std::clamp(eta_hat(0), -30.0, 30.0);
        double p = 1.0 / (1.0 + std::exp(-e));
        double yv = y_q_norm[b];
        l_b = -(yv * std::log(std::clamp(p, 1e-12, 1.0 - 1e-12)) +
                (1.0 - yv) * std::log(std::clamp(1.0 - p, 1e-12, 1.0 - 1e-12)));
        gamma_loss[0] = wi * (p - yv);
      } else {
        double max_e = eta_hat(0);
        for (int co = 1; co < out_dim; ++co) {
          if (eta_hat(co) > max_e) max_e = eta_hat(co);
        }
        double sum_exp = 0.0;
        double pr_s[32];
        std::vector<double> pr_d;
        double* probs = (out_dim <= 32) ? pr_s : (pr_d.resize(out_dim), pr_d.data());
        for (int co = 0; co < out_dim; ++co) {
          probs[co] = std::exp(std::clamp(eta_hat(co) - max_e, -60.0, 0.0));
          sum_exp += probs[co];
        }
        int cls = std::clamp(static_cast<int>(std::llround(y_q_norm[b])), 0, out_dim - 1);
        double inv_s = (sum_exp > 0.0) ? (1.0 / sum_exp) : (1.0 / out_dim);
        for (int co = 0; co < out_dim; ++co) {
          double pr = probs[co] * inv_s;
          if (co == cls) l_b = -std::log(std::clamp(pr, 1e-12, 1.0));
          gamma_loss[co] = wi * (pr - ((co == cls) ? 1.0 : 0.0));
        }
      }
      row_losses[b] = wi * l_b;

      if (!compute_grad) continue;

      double dL_dlam = 0.0;
      for (int co = 0; co < out_dim; ++co) {
        double gc = gamma_loss[co];
        double P0 = head.p0_at(co);
        dL_dlam -= gc * P0 * Q_mat(0, co) * Beta(0, co);
        if (m_dim > 1) {
          double Pt = head.pt_at(co);
          double s_pt = 0.0;
          for (int t = 1; t < m_dim; ++t) s_pt += Q_mat(t, co) * Beta(t, co);
          dL_dlam -= gc * Pt * s_pt;
        }
      }
      row_grad_lam0[b] = dL_dlam * (lam_kish + lam_mass);

      std::vector<double> gw(K, 0.0);
      double sum_w_gw = 0.0;
      if (r_t == 0) {
        for (int k = 0; k < K; ++k) {
          int j = cands[k].second;
          double gwk = 0.0;
          for (int co = 0; co < out_dim; ++co) {
            gwk += gamma_loss[co] * Q_mat(0, co) * (lm_g(j, co) - lm_h_at(j, co) * Beta(0, co));
          }
          gw[k] = gwk;
          sum_w_gw += w_tilde[k] * gwk;
        }
      } else {
        for (int k = 0; k < K; ++k) {
          int j = cands[k].second;
          const double* xk = xi_buf.data() + static_cast<size_t>(k) * m_dim;
          double gwk = 0.0;
          for (int co = 0; co < out_dim; ++co) {
            double qx = 0.0, bx = 0.0;
            for (int r = 0; r < m_dim; ++r) {
              qx += Q_mat(r, co) * xk[r];
              bx += Beta(r, co) * xk[r];
            }
            gwk += gamma_loss[co] * qx * (lm_g(j, co) - lm_h_at(j, co) * bx);
          }
          gw[k] = gwk;
          sum_w_gw += w_tilde[k] * gwk;
        }
      }

      const double inv_U2 = (U2 > 1e-30) ? (1.0 / U2) : 0.0;
      for (int k = 0; k < K; ++k) {
        int j = cands[k].second;
        double wk = w_tilde[k];
        double uk = u_vals[k];
        double dlam_ddk = lam_kish * (wk - uk * uk * inv_U2) +
                          (dmin_capped ? 0.0 : (lam_mass * wk));
        double gdk = -wk * (gw[k] - sum_w_gw) + dL_dlam * dlam_ddk;
        if (pack_dists[j] > 0.0f) {
          G_D_pack(b, j) = static_cast<float>(gdk);
        }
        if (C_nom > 0 && qns && lm_nom_slots && qnr && lm_nom_rho) {
          const uint16_t* lns = lm_nom_slots + static_cast<size_t>(j) * C_nom;
          const float* lnr = lm_nom_rho + static_cast<size_t>(j) * C_nom;
          for (int c = 0; c < C_nom; ++c) {
            if (qns[c] != lns[c]) {
              row_grad_nu[b](c) += gdk * static_cast<double>(nu_nom(c) * qnr[c] * lnr[c]);
            }
          }
        }
      }
    }

    double tot_w = 0.0, tot_l = 0.0;
    for (int b = 0; b < B; ++b) {
      tot_w += row_weights[b];
      tot_l += row_losses[b];
    }
    double avg_loss = (tot_w > 1e-12) ? (tot_l / tot_w) : 0.0;
    if (!compute_grad || tot_w <= 1e-12) return avg_loss;

    const float inv_w = static_cast<float>(1.0 / tot_w);
    G_D_pack *= inv_w;

    if (g_log_lam0) {
      double acc = 0.0;
      for (int b = 0; b < B; ++b) acc += row_grad_lam0[b];
      *g_log_lam0 = static_cast<float>(acc / tot_w);
    }
    if (g_log_nu && C_nom > 0) {
      g_log_nu->resize(C_nom);
      for (int c = 0; c < C_nom; ++c) {
        double acc = 0.0;
        for (int b = 0; b < B; ++b) acc += row_grad_nu[b](c);
        (*g_log_nu)(c) = static_cast<float>(acc / tot_w);
      }
    }

    // Backprop G_D_pack (B x R) -> dPsi_q (B x d_tot) and dPsi_lm (R x d_tot)
    Eigen::VectorXf row_sum_G(B), col_sum_G(R);
    for (int i = 0; i < B; ++i) row_sum_G(i) = 0.0f;
    for (int j = 0; j < R; ++j) col_sum_G(j) = 0.0f;
    for (int j = 0; j < R; ++j) {
      const float* gc = G_D_pack.col(j).data();
      float cs = 0.0f;
      for (int i = 0; i < B; ++i) {
        float gij = gc[i];
        row_sum_G(i) += gij;
        cs += gij;
      }
      col_sum_G(j) = cs;
    }

    Eigen::MatrixXf dPsi_q = Eigen::MatrixXf::Zero(B, d_tot);
    Eigen::MatrixXf dPsi_lm = Eigen::MatrixXf::Zero(R, d_tot);
    if (d_tot > 0) {
      math::gemm_f32(false, false, B, d_tot, R, G_D_pack, Psi_lm, dPsi_q, -2.0f, 0.0f);
      math::gemm_f32(true, false, R, d_tot, B, G_D_pack, Psi_q, dPsi_lm, -2.0f, 0.0f);
      for (int d = 0; d < d_tot; ++d) {
        float* dqp = dPsi_q.col(d).data();
        const float* pqp = Psi_q.col(d).data();
        for (int i = 0; i < B; ++i) dqp[i] += 2.0f * row_sum_G(i) * pqp[i];
        float* drp = dPsi_lm.col(d).data();
        const float* prp = Psi_lm.col(d).data();
        for (int j = 0; j < R; ++j) drp[j] += 2.0f * col_sum_G(j) * prp[j];
      }
    }

    int off = 0;
    if (M_cliff > 0) {
      if (g_log_w) {
        g_log_w->resize(M_cliff);
        for (int m = 0; m < M_cliff; ++m) {
          double acc = 0.0;
          const float* dqp = dPsi_q.col(off + m).data();
          const float* pqp = Psi_q.col(off + m).data();
          for (int i = 0; i < B; ++i) acc += 0.5 * static_cast<double>(dqp[i] * pqp[i]);
          const float* drp = dPsi_lm.col(off + m).data();
          const float* prp = Psi_lm.col(off + m).data();
          for (int j = 0; j < R; ++j) acc += 0.5 * static_cast<double>(drp[j] * prp[j]);
          (*g_log_w)(m) = static_cast<float>(acc);
        }
      }
      off += M_cliff;
    }
    if (P_cont > 0) {
      if (g_log_s) {
        g_log_s->resize(P_cont);
        for (int p = 0; p < P_cont; ++p) {
          double acc = 0.0;
          const float* dqp = dPsi_q.col(off + p).data();
          const float* pqp = Psi_q.col(off + p).data();
          for (int i = 0; i < B; ++i) acc += static_cast<double>(dqp[i] * pqp[i]);
          const float* drp = dPsi_lm.col(off + p).data();
          const float* prp = Psi_lm.col(off + p).data();
          for (int j = 0; j < R; ++j) acc += static_cast<double>(drp[j] * prp[j]);
          (*g_log_s)(p) = static_cast<float>(acc);
        }
      }
      off += P_cont;
    }
    if (head.emb_dim > 0) {
      const Eigen::MatrixXf dPhi_q = dPsi_q.middleCols(off, head.emb_dim);
      const Eigen::MatrixXf dPhi_lm = dPsi_lm.middleCols(off, head.emb_dim);
      if (g_V) {
        g_V->resize(head.emb_dim, D_in);
        if (D_in > 0) {
          math::gemm_f32(true, false, head.emb_dim, D_in, B, dPhi_q, U_q, *g_V, 1.0f, 0.0f);
          math::gemm_f32(true, false, head.emb_dim, D_in, R, dPhi_lm, U_lm, *g_V, 1.0f, 1.0f);
        } else {
          g_V->setZero();
        }
      }
      if (head.hid_dim > 0 && D_in > 0) {
        if (g_W2) {
          g_W2->resize(head.emb_dim, head.hid_dim);
          math::gemm_f32(true, false, head.emb_dim, head.hid_dim, B, dPhi_q, H_act_q, *g_W2, 1.0f, 0.0f);
          math::gemm_f32(true, false, head.emb_dim, head.hid_dim, R, dPhi_lm, H_act_lm, *g_W2, 1.0f, 1.0f);
        }
        auto backprop_mlp = [&](const Eigen::MatrixXf& dPhi, const Eigen::MatrixXf& H_pre,
                                const Eigen::MatrixXf& U_rows, bool accum) {
          const int nr = static_cast<int>(U_rows.rows());
          Eigen::MatrixXf dH(nr, head.hid_dim);
          math::gemm_f32(false, false, nr, head.hid_dim, head.emb_dim, dPhi, head.W2, dH, 1.0f, 0.0f);
          for (int j = 0; j < head.hid_dim; ++j) {
            float* dhp = dH.col(j).data();
            const float* zpp = H_pre.col(j).data();
            double bacc = 0.0;
            for (int i = 0; i < nr; ++i) {
              float z = zpp[i];
              float sig = 1.0f / (1.0f + std::exp(-std::clamp(z, -40.0f, 40.0f)));
              float d_silu = sig + z * sig * (1.0f - sig);
              float dz = dhp[i] * d_silu;
              dhp[i] = dz;
              bacc += static_cast<double>(dz);
            }
            if (g_b1) {
              if (accum) (*g_b1)(j) += static_cast<float>(bacc);
              else (*g_b1)(j) = static_cast<float>(bacc);
            }
          }
          if (g_W1) {
            math::gemm_f32(true, false, head.hid_dim, D_in, nr, dH, U_rows, *g_W1, 1.0f, accum ? 1.0f : 0.0f);
          }
        };
        if (g_b1) g_b1->setZero(head.hid_dim);
        if (g_W1) g_W1->setZero(head.hid_dim, D_in);
        backprop_mlp(dPhi_q, H_pre_q, U_q, false);
        backprop_mlp(dPhi_lm, H_pre_lm, U_lm, true);
      }
      off += head.emb_dim;
    }
    if (D_te > 0) {
      if (g_log_g) {
        g_log_g->resize(D_te);
        for (int t = 0; t < D_te; ++t) {
          double acc = 0.0;
          const float* dqp = dPsi_q.col(off + t).data();
          const float* pqp = Psi_q.col(off + t).data();
          for (int i = 0; i < B; ++i) acc += static_cast<double>(dqp[i] * pqp[i]);
          const float* drp = dPsi_lm.col(off + t).data();
          const float* prp = Psi_lm.col(off + t).data();
          for (int j = 0; j < R; ++j) acc += static_cast<double>(drp[j] * prp[j]);
          (*g_log_g)(t) = static_cast<float>(acc);
        }
      }
    }
    return avg_loss;
  }

  void fit(const double* X_train_col_major, const double* y_train, int n_train, int d_cols,
           const GLTConfig& model_cfg, const double* sample_weight = nullptr,
           const double* X_val_col_major = nullptr, const double* y_val = nullptr, int n_val = 0) {
    using Clock = std::chrono::steady_clock;
    const auto t_start = Clock::now();
    auto elapsed_s = [&](Clock::time_point now) { return std::chrono::duration<double>(now - t_start).count(); };

    reset();
    cfg = model_cfg;
    n_features = d_cols;
    out_dim = (cfg.task == TaskType::Multiclass) ? std::max(2, cfg.num_classes) : 1;
    if (!X_train_col_major || !y_train || n_train <= 0 || d_cols <= 0) {
      throw std::invalid_argument("Invalid training inputs to GeodesicTransport::fit");
    }

    std::vector<double> w_norm;
    const double* sw = nullptr;
    if (sample_weight) {
      double sum_w = 0.0;
      for (int i = 0; i < n_train; ++i) {
        double wi = sample_weight[i];
        if (!std::isfinite(wi) || wi < 0.0) throw std::invalid_argument("sample_weight must be finite non-negative");
        sum_w += wi;
      }
      if (!std::isfinite(sum_w) || sum_w <= 0.0) throw std::invalid_argument("sample_weight sum must be positive");
      double sc = static_cast<double>(n_train) / sum_w;
      w_norm.resize(n_train);
      bool all_one = true;
      for (int i = 0; i < n_train; ++i) {
        w_norm[i] = sample_weight[i] * sc;
        if (std::abs(w_norm[i] - 1.0) > 1e-12) all_one = false;
      }
      if (!all_one) sw = w_norm.data();
    }

    std::vector<double> y_clean(n_train, 0.0);
    for (int i = 0; i < n_train; ++i) {
      double yv = y_train[i];
      if (!std::isfinite(yv)) throw std::invalid_argument("y_train contains non-finite values");
      if (cfg.task == TaskType::Binary) {
        y_clean[i] = (yv > 0.5) ? 1.0 : 0.0;
      } else if (cfg.task == TaskType::Multiclass) {
        int cls = std::clamp(static_cast<int>(std::llround(yv)), 0, out_dim - 1);
        y_clean[i] = static_cast<double>(cls);
      } else {
        y_clean[i] = yv;
      }
    }

    bool has_ext_val = (X_val_col_major != nullptr && y_val != nullptr && n_val >= 16);
    std::vector<double> y_val_clean;
    if (has_ext_val) {
      y_val_clean.resize(n_val, 0.0);
      for (int i = 0; i < n_val; ++i) {
        double yv = y_val[i];
        if (!std::isfinite(yv)) {
          has_ext_val = false;
          break;
        }
        if (cfg.task == TaskType::Binary) {
          y_val_clean[i] = (yv > 0.5) ? 1.0 : 0.0;
        } else if (cfg.task == TaskType::Multiclass) {
          double yr = std::round(yv);
          if (yr < -0.5 || yr > static_cast<double>(out_dim) - 0.5) {
            has_ext_val = false;
            break;
          }
          y_val_clean[i] = static_cast<double>(std::clamp(static_cast<int>(yr), 0, out_dim - 1));
        } else {
          y_val_clean[i] = yv;
        }
      }
      if (!has_ext_val) y_val_clean.clear();
    }

    math::OmpThreadsGuard omp_guard(cfg.n_threads);
    const bool has_deadline = (std::isfinite(cfg.time_limit_sec) && cfg.time_limit_sec > 0.0);
    const double eff_budget = has_deadline
                                  ? std::max(0.5, cfg.time_limit_sec - std::min(0.06 * cfg.time_limit_sec, 10.0))
                                  : 0.0;
    auto time_expired = [&]() -> bool { return has_deadline && (elapsed_s(Clock::now()) >= eff_budget); };
    const int eff_preset = std::clamp(cfg.preset, 0, 2);
    const bool fast_mode = (eff_preset == 1 || cfg.surrogate_mode);
    const bool best_mode = (eff_preset == 2 && !cfg.surrogate_mode);

    // Compute target prior statistics
    double tot_w = 0.0, y_sum = 0.0;
    std::vector<double> cls_w(out_dim, 0.0);
    for (int i = 0; i < n_train; ++i) {
      double wi = sw ? sw[i] : 1.0;
      tot_w += wi;
      y_sum += wi * y_clean[i];
      if (cfg.task == TaskType::Multiclass) {
        int cls = std::clamp(static_cast<int>(std::llround(y_clean[i])), 0, out_dim - 1);
        cls_w[cls] += wi;
      }
    }
    y_mean = (cfg.task == TaskType::Regression && tot_w > 1e-12) ? (y_sum / tot_w) : 0.0;
    double y_var_ss = 0.0;
    if (cfg.task == TaskType::Regression) {
      for (int i = 0; i < n_train; ++i) {
        double wi = sw ? sw[i] : 1.0;
        double d = y_clean[i] - y_mean;
        y_var_ss += wi * d * d;
      }
      double sd = (n_train > 1 && tot_w > 1.0) ? std::sqrt(y_var_ss / std::max(1.0, tot_w - 1.0)) : 1.0;
      y_std = (std::isfinite(sd) && sd > 1e-12) ? sd : 1.0;
    } else {
      y_std = 1.0;
    }
    min_se = std::max(1e-6 * y_std, 1e-8);

    prior_logits.assign(out_dim, 0.0);
    if (cfg.task == TaskType::Regression) {
      prior_logits[0] = y_mean;
    } else if (cfg.task == TaskType::Binary) {
      double p = std::clamp((tot_w > 1e-12) ? (y_sum / tot_w) : 0.5, 1e-4, 1.0 - 1e-4);
      prior_logits[0] = std::log(p / (1.0 - p));
    } else {
      double lp_sum = 0.0;
      for (int c = 0; c < out_dim; ++c) {
        double pc = std::clamp((cls_w[c] + 0.5) / (tot_w + 0.5 * out_dim), 1e-5, 1.0 - 1e-5);
        prior_logits[c] = std::log(pc);
        lp_sum += prior_logits[c];
      }
      double lp_mean = lp_sum / static_cast<double>(out_dim);
      for (int c = 0; c < out_dim; ++c) prior_logits[c] -= lp_mean;
    }

    feat_importances.assign(n_features, 0.0);
    se_c0 = y_std * y_std;
    se_c1 = 0.0;

    // Fit DualFeatureGrid & handle degenerate datasets cleanly
    const int scan_max = (n_train > 250000) ? 200000 : 0;
    grid_spec.fit(X_train_col_major, n_train, d_cols, 254, scan_max, &cfg.cat_cols);
    EncodedGrid grid = grid_spec.encode(X_train_col_major, n_train, d_cols, false);

    bool target_const = (cfg.task == TaskType::Regression) ? (y_var_ss < 1e-12)
                      : (cfg.task == TaskType::Binary ? (y_sum < 1e-9 || tot_w - y_sum < 1e-9)
                                                      : false);
    if (cfg.task == TaskType::Multiclass) {
      int n_nonempty = 0;
      for (int c = 0; c < out_dim; ++c) if (cls_w[c] > 1e-9) ++n_nonempty;
      target_const = (n_nonempty <= 1);
    }
    bool any_nonconst_col = false;
    for (int j = 0; j < d_cols; ++j) {
      if (!grid_spec.cols[j].is_constant) { any_nonconst_col = true; break; }
    }

    auto set_degenerate_oof_and_return = [&]() {
      train_oof_preds.resize(n_train, out_dim);
      for (int c = 0; c < out_dim; ++c) train_oof_preds.col(c).setConstant(prior_logits[c]);
      train_oof_neff = Eigen::VectorXd::Constant(n_train, static_cast<double>(std::max(0, n_train - 1)));
      if (cfg.task == TaskType::Binary) {
        for (int i = 0; i < n_train; ++i) train_oof_preds(i, 0) = 1.0 / (1.0 + std::exp(-std::clamp(train_oof_preds(i, 0), -40.0, 40.0)));
      } else if (cfg.task == TaskType::Multiclass) {
        Eigen::MatrixXd probs = train_oof_preds;
        for (int i = 0; i < n_train; ++i) {
          double mx = probs(i, 0);
          for (int c = 1; c < out_dim; ++c) mx = std::max(mx, probs(i, c));
          double se = 0.0;
          for (int c = 0; c < out_dim; ++c) { probs(i, c) = std::exp(probs(i, c) - mx); se += probs(i, c); }
          for (int c = 0; c < out_dim; ++c) train_oof_preds(i, c) = probs(i, c) / std::max(1e-12, se);
        }
      }
      is_fitted = true;
    };

    if (n_train < 10 || target_const || !any_nonconst_col) {
      set_degenerate_oof_and_return();
      return;
    }

    // Cross-validation fold assignment shared identically across TE, Screening, Cliffs, Macro, and Transport
    int K_default = (fast_mode || n_train >= 25000) ? ((n_train >= 40000) ? 3 : 4) : 5;
    int K_cv = (cfg.k_folds > 0) ? std::clamp(cfg.k_folds, 2, 10) : K_default;
    K_cv = std::min(K_cv, std::max(2, n_train / 3));
    const int K_act = (cfg.active_folds > 0) ? std::clamp(cfg.active_folds, 1, K_cv) : K_cv;
    std::vector<int> fold_of = math::make_stratified_folds(
        y_clean.data(), cfg.task, n_train, K_cv, static_cast<uint64_t>(cfg.seed + 701));

    // Standardized working target channels for OOF screening & TE
    std::vector<double> y_norm(n_train, 0.0);
    for (int i = 0; i < n_train; ++i) {
      y_norm[i] = (cfg.task == TaskType::Regression) ? ((y_clean[i] - y_mean) / y_std) : y_clean[i];
    }

    // Automatic complete-linkage latent entity-cluster grouped CV folding when replicate entities exist
    if (cfg.k_folds <= 0 && n_train >= 30 && n_train <= 2500) {
      std::vector<int> cont_chk_cols;
      for (int j = 0; j < d_cols; ++j) {
        const ColumnSummary& cs = grid_spec.cols[j];
        if (!cs.is_constant && !cs.is_categorical && cs.n_bins >= 10) {
          cont_chk_cols.push_back(j);
        }
      }
      const int C_chk = static_cast<int>(cont_chk_cols.size());
      if (C_chk >= 10) {
        Eigen::MatrixXf Z_chk(n_train, C_chk);
        Eigen::VectorXf z_sq = Eigen::VectorXf::Zero(n_train);
        for (int ci = 0; ci < C_chk; ++ci) {
          int col = cont_chk_cols[ci];
          const float* src = grid.z_soft.col(col).data();
          double mu = 0.0;
          for (int i = 0; i < n_train; ++i) mu += static_cast<double>(src[i]);
          mu /= static_cast<double>(n_train);
          double ss = 0.0;
          for (int i = 0; i < n_train; ++i) {
            double d = static_cast<double>(src[i]) - mu;
            ss += d * d;
          }
          double sd = std::sqrt(ss / static_cast<double>(std::max(1, n_train - 1)));
          double inv_s = (std::isfinite(sd) && sd > 1e-6) ? (1.0 / sd) : 1.0;
          float* dst = Z_chk.col(ci).data();
          for (int i = 0; i < n_train; ++i) {
            float v = math::soft_clip_f(static_cast<float>((static_cast<double>(src[i]) - mu) * inv_s), 4.5f);
            dst[i] = v;
            z_sq(i) += v * v;
          }
        }
        Eigen::MatrixXf D2(n_train, n_train);
        math::gemm_f32(false, true, n_train, n_train, C_chk, Z_chk, Z_chk, D2, -2.0f, 0.0f);
        const float inv_C = 1.0f / static_cast<float>(C_chk);
        for (int j = 0; j < n_train; ++j) {
          float* col = D2.col(j).data();
          float sj = z_sq(j);
          for (int i = 0; i < n_train; ++i) {
            float d = (z_sq(i) + sj + col[i]) * inv_C;
            col[i] = (d > 0.0f) ? d : 0.0f;
          }
        }

        std::vector<float> pair_vals;
        const int step = (n_train > 256) ? (n_train / 256) : 1;
        pair_vals.reserve(32768);
        for (int i = 0; i < n_train; i += step) {
          for (int j = i + step; j < n_train; j += step) {
            pair_vals.push_back(D2(i, j));
          }
        }
        float med_pair = 0.0f;
        if (!pair_vals.empty()) {
          size_t mid = pair_vals.size() / 2;
          std::nth_element(pair_vals.begin(), pair_vals.begin() + mid, pair_vals.end());
          med_pair = pair_vals[mid];
        }
        if (med_pair > 1e-5f) {
          auto same_y = [&](int i, int j) -> bool {
            if (cfg.task == TaskType::Regression) return std::abs(y_norm[i] - y_norm[j]) < 0.35;
            return std::llround(y_clean[i]) == std::llround(y_clean[j]);
          };
          double base_agree = 0.28;
          if (cfg.task == TaskType::Binary) {
            double p = std::clamp((tot_w > 1e-12) ? (y_sum / tot_w) : 0.5, 0.0, 1.0);
            base_agree = p * p + (1.0 - p) * (1.0 - p);
          } else if (cfg.task == TaskType::Multiclass) {
            base_agree = 0.0;
            for (int c = 0; c < out_dim; ++c) {
              double pc = cls_w[c] / std::max(1e-12, tot_w);
              base_agree += pc * pc;
            }
          }
          const float thr_close = 0.32f * med_pair;
          const float thr_diam = 0.45f * med_pair;
          int n_close = 0, n_close_agree = 0;
          for (int i = 0; i < n_train; ++i) {
            float best_d = 1e30f;
            int best_j = -1;
            for (int j = 0; j < n_train; ++j) {
              if (j == i) continue;
              float d = D2(i, j);
              if (d < best_d) { best_d = d; best_j = j; }
            }
            if (best_j >= 0 && best_d < thr_close) {
              ++n_close;
              if (same_y(i, best_j)) ++n_close_agree;
            }
          }
          double frac_close = static_cast<double>(n_close) / static_cast<double>(n_train);
          double agree_close = (n_close > 0) ? (static_cast<double>(n_close_agree) / static_cast<double>(n_close)) : 0.0;
          if (frac_close >= 0.25 && agree_close >= std::max(0.80, base_agree + 0.12)) {
            struct PairDist { float d; int u; int v; };
            std::vector<PairDist> edges;
            for (int i = 0; i < n_train; ++i) {
              for (int j = i + 1; j < n_train; ++j) {
                float d = D2(i, j);
                if (d < thr_close && same_y(i, j)) edges.push_back({d, i, j});
              }
            }
            std::sort(edges.begin(), edges.end(), [](const PairDist& a, const PairDist& b) {
              if (a.d != b.d) return a.d < b.d;
              if (a.u != b.u) return a.u < b.u;
              return a.v < b.v;
            });
            const int max_gsz = std::max(8, n_train / (3 * K_cv));
            std::vector<int> parent(n_train);
            std::iota(parent.begin(), parent.end(), 0);
            std::vector<std::vector<int>> members(n_train);
            for (int i = 0; i < n_train; ++i) members[i].push_back(i);
            auto find_rt = [&](int x) {
              while (parent[x] != x) { parent[x] = parent[parent[x]]; x = parent[x]; }
              return x;
            };
            for (const auto& e : edges) {
              int ru = find_rt(e.u), rv = find_rt(e.v);
              if (ru == rv) continue;
              if (static_cast<int>(members[ru].size() + members[rv].size()) > max_gsz) continue;
              bool ok = true;
              for (int a : members[ru]) {
                for (int b : members[rv]) {
                  if (D2(a, b) >= thr_diam) { ok = false; break; }
                }
                if (!ok) break;
              }
              if (!ok) continue;
              if (members[ru].size() < members[rv].size()) std::swap(ru, rv);
              parent[rv] = ru;
              members[ru].insert(members[ru].end(), members[rv].begin(), members[rv].end());
              members[rv].clear();
            }
            struct GroupInfo {
              int root;
              int stratum;
              double weight;
              int min_row;
            };
            std::vector<GroupInfo> groups;
            int clustered_rows = 0;
            double ymin = y_clean[0], ymax = y_clean[0];
            for (int i = 1; i < n_train; ++i) { ymin = std::min(ymin, y_clean[i]); ymax = std::max(ymax, y_clean[i]); }
            double yspan = std::max(1e-9, ymax - ymin);
            for (int i = 0; i < n_train; ++i) {
              if (parent[i] != i || members[i].empty()) continue;
              if (members[i].size() >= 2u) clustered_rows += static_cast<int>(members[i].size());
              double gw = 0.0, gy = 0.0;
              int min_r = n_train;
              for (int r : members[i]) {
                gw += (sw ? sw[r] : 1.0);
                gy += y_clean[r];
                if (r < min_r) min_r = r;
              }
              gy /= static_cast<double>(members[i].size());
              int st = (cfg.task == TaskType::Regression)
                           ? std::clamp(static_cast<int>(4.0 * (gy - ymin) / yspan), 0, 3)
                           : static_cast<int>(std::llround(y_clean[members[i][0]]));
              groups.push_back({i, st, gw, min_r});
            }
            if (clustered_rows >= static_cast<int>(std::ceil(0.20 * n_train)) &&
                static_cast<int>(groups.size()) >= 2 * K_cv) {
              std::sort(groups.begin(), groups.end(), [](const GroupInfo& a, const GroupInfo& b) {
                if (a.stratum != b.stratum) return a.stratum < b.stratum;
                if (a.weight != b.weight) return a.weight > b.weight;
                return a.min_row < b.min_row;
              });
              std::vector<double> fold_tot_w(K_cv, 0.0);
              std::map<std::pair<int, int>, double> fold_strat_w;
              for (const auto& g : groups) {
                int best_f = 0;
                double best_sw = 1e30, best_tw = 1e30;
                for (int f = 0; f < K_cv; ++f) {
                  double fsw = fold_strat_w[{f, g.stratum}];
                  double ftw = fold_tot_w[f];
                  if (fsw < best_sw - 1e-12 || (std::abs(fsw - best_sw) <= 1e-12 && ftw < best_tw - 1e-12)) {
                    best_f = f; best_sw = fsw; best_tw = ftw;
                  }
                }
                fold_strat_w[{best_f, g.stratum}] += g.weight;
                fold_tot_w[best_f] += g.weight;
                for (int r : members[g.root]) fold_of[r] = best_f;
              }
              if (cfg.verbose >= 1) {
                math::log_line(cfg.log_fn,
                               "    [GLT CV] Detected latent entity clusters (%d/%d rows in %zu groups) -> using entity-grouped %d-fold CV\n",
                               clustered_rows, n_train, groups.size(), K_cv);
              }
            }
          }
        }
      }
    } else if (cfg.k_folds <= 0 && n_train > 2500 && (!fast_mode || n_train <= 12000)) {
      std::vector<int> all_chk_cols;
      for (int j = 0; j < d_cols; ++j) {
        const ColumnSummary& cs = grid_spec.cols[j];
        if (!cs.is_constant && !cs.is_categorical && cs.n_bins >= 10) {
          all_chk_cols.push_back(j);
        }
      }
      std::vector<int> cont_chk_cols;
      if (all_chk_cols.size() <= 32u) {
        cont_chk_cols = std::move(all_chk_cols);
      } else {
        cont_chk_cols.reserve(32);
        for (int k = 0; k < 32; ++k) {
          cont_chk_cols.push_back(all_chk_cols[static_cast<size_t>((static_cast<int64_t>(k) * all_chk_cols.size()) / 32)]);
        }
      }
      const int C_chk = static_cast<int>(cont_chk_cols.size());
      if (C_chk >= 6) {
        Eigen::MatrixXf Z_chk(n_train, C_chk);
        for (int ci = 0; ci < C_chk; ++ci) {
          int col = cont_chk_cols[ci];
          const float* src = grid.z_soft.col(col).data();
          double mu = 0.0;
          for (int i = 0; i < n_train; ++i) mu += static_cast<double>(src[i]);
          mu /= static_cast<double>(n_train);
          double ss = 0.0;
          for (int i = 0; i < n_train; ++i) {
            double d = static_cast<double>(src[i]) - mu;
            ss += d * d;
          }
          double sd = std::sqrt(ss / static_cast<double>(std::max(1, n_train - 1)));
          double inv_s = (std::isfinite(sd) && sd > 1e-6) ? (1.0 / sd) : 1.0;
          float* dst = Z_chk.col(ci).data();
          for (int i = 0; i < n_train; ++i) {
            dst[i] = math::soft_clip_f(static_cast<float>((static_cast<double>(src[i]) - mu) * inv_s), 4.5f);
          }
        }
        auto c_res = manifold::detect_entity_cluster_folds_scalable(
            Z_chk, y_clean.data(), cfg.task, out_dim, K_cv, static_cast<uint64_t>(cfg.seed + 701));
        if (c_res.clustered) {
          fold_of = std::move(c_res.fold_of);
          if (cfg.verbose >= 1) {
            math::log_line(cfg.log_fn,
                           "    [GLT CV] Detected latent entity clusters via NN-Descent (%d/%d rows in %d groups) -> using entity-grouped %d-fold CV\n",
                           c_res.clustered_rows, n_train, c_res.n_groups, K_cv);
          }
        }
      }
    }

    // 1 & 2. TE, Channel Screening (orthogonal sketch for C > 8), Normalized Coordinates & Nominal Banks
    Eigen::MatrixXd class_sketch, Y_ch;
    double orig_target_var = 0.0;
    Eigen::MatrixXf U_all;
    std::vector<int> orth_chan_order;
    std::vector<uint16_t> all_nom_slots;
    std::vector<float> all_nom_rho;
    prepare_channels_and_nom(grid_spec, grid, n_train, d_cols, y_clean.data(), y_norm.data(), sw,
                             tot_w, fold_of, K_cv, fast_mode, best_mode,
                             class_sketch, Y_ch, orig_target_var, U_all, orth_chan_order,
                             all_nom_slots, all_nom_rho);
    const int n_ch = static_cast<int>(Y_ch.cols());
    const int C_nom = static_cast<int>(nom_chans.size());

    // 3. Hermetically Cross-Fitted Macro Additive Spline + Pair Anchor & Working Newton Targets
    Eigen::MatrixXd macro_oof_eta(n_train, out_dim);
    Eigen::MatrixXd row_curv;
    Eigen::MatrixXd row_grad(n_train, out_dim);
    Eigen::VectorXd h_bar0;
    fit_macro_and_working_targets(U_all, orth_chan_order, y_clean.data(), y_norm.data(), fold_of, K_cv, sw,
                                  macro_oof_eta, row_curv, row_grad, h_bar0, K_act);

    // 4. Bonferroni & Fold-Consistent OOF Cliff Bank on Macro OOF Working Residuals
    const int M_cap = (cfg.max_cliffs >= 0) ? std::clamp(cfg.max_cliffs, 0, 48) : (fast_mode ? 16 : 24);
    if (M_cap > 0) {
      Eigen::MatrixXd R_ch(n_train, n_ch);
      if (cfg.task != TaskType::Multiclass) {
        for (int i = 0; i < n_train; ++i) {
          double inv_wi = sw ? (1.0 / std::max(1e-12, sw[i])) : 1.0;
          R_ch(i, 0) = row_grad(i, 0) * inv_wi;
        }
      } else {
        for (int i = 0; i < n_train; ++i) {
          double inv_wi = sw ? (1.0 / std::max(1e-12, sw[i])) : 1.0;
          R_ch.row(i).noalias() = (inv_wi * row_grad.row(i)) * class_sketch;
        }
      }
      discover_oof_cliffs(grid_spec, grid, R_ch, fold_of, K_cv, sw, M_cap, orig_target_var);
    }
    const int M_cliff = static_cast<int>(cliffs.size());

    auto mask_unevaluated_oof = [&]() {
      if (K_act < K_cv) {
        const double qnan = std::numeric_limits<double>::quiet_NaN();
        for (int i = 0; i < n_train; ++i) {
          if (fold_of[i] >= K_act) {
            train_oof_preds.row(i).setConstant(qnan);
            if (train_oof_eta.rows() == n_train) train_oof_eta.row(i).setConstant(qnan);
            if (train_oof_neff.size() == n_train) train_oof_neff(i) = qnan;
          }
        }
      }
    };

    if (D_in == 0 && M_cliff == 0 && C_nom == 0) {
      set_degenerate_oof_and_return();
      train_oof_eta.resize(n_train, out_dim);
      for (int c = 0; c < out_dim; ++c) train_oof_eta.col(c).setConstant(prior_logits[c]);
      mask_unevaluated_oof();
      return;
    }

    // Precompute cliff coordinates (N x M_cliff) and missing mask for all training rows
    Eigen::MatrixXf all_cliff_vals;
    std::vector<uint8_t> all_cliff_miss;
    extract_cliff_matrix(grid, n_train, all_cliff_vals, all_cliff_miss);

    Eigen::VectorXf u_all_sq = Eigen::VectorXf::Zero(n_train);
    for (int d = 0; d < D_in; ++d) {
      const float* uc = U_all.col(d).data();
      for (int i = 0; i < n_train; ++i) u_all_sq(i) += uc[i] * uc[i];
    }

    // 5. Hermetic K_cv-Fold Cross-Fitted Multi-Scale Geodesic Cascade
    std::vector<double> y_val_norm;
    const double* y_val_eval_ptr = nullptr;
    EncodedGrid val_grid;
    Eigen::MatrixXf U_val, val_cliffs;
    std::vector<uint8_t> val_cliff_miss;
    std::vector<uint16_t> val_nom_slots;
    std::vector<float> val_nom_rho;
    Eigen::MatrixXd cur_val_eta;
    bool non_iid_shift = false;

    const double* y_eval_ptr = (cfg.task == TaskType::Regression) ? y_norm.data() : y_clean.data();
    if (has_ext_val) {
      y_val_norm.resize(n_val);
      for (int i = 0; i < n_val; ++i) {
        y_val_norm[i] = (cfg.task == TaskType::Regression) ? ((y_val_clean[i] - y_mean) / y_std) : y_val_clean[i];
      }
      y_val_eval_ptr = (cfg.task == TaskType::Regression) ? y_val_norm.data() : y_val_clean.data();

      val_grid = grid_spec.encode(X_val_col_major, n_val, d_cols, false);
      U_val = build_test_U(val_grid, n_val);
      extract_cliff_matrix(val_grid, n_val, val_cliffs, val_cliff_miss);
      extract_nominal_arrays(val_grid, n_val, val_nom_slots, val_nom_rho);
      if (W_macro.rows() == macro_design_cols()) {
        cur_val_eta = build_macro_design(U_val) * W_macro;
      } else {
        cur_val_eta.resize(n_val, out_dim);
        for (int c = 0; c < out_dim; ++c) {
          cur_val_eta.col(c).setConstant((cfg.task == TaskType::Regression) ? 0.0 : prior_logits[c]);
        }
      }

      // Check covariate NN shift and macro OOF-vs-ExtVal loss shift
      const int n_chk_val = std::min(n_val, 256);
      const int n_chk_tr = std::min(n_train, 512);
      double med_d2_val = 0.0, med_d2_oof = 0.0;
      if (D_in > 0 && n_chk_val >= 8 && n_chk_tr >= 16) {
        std::vector<double> ch_w2(D_in, 1.0);
        for (int p = 0; p < P_cont; ++p) ch_w2[p] = eb_gate(p) * eb_gate(p);

        std::vector<int> tr_s(n_chk_tr), val_s(n_chk_val);
        for (int k = 0; k < n_chk_tr; ++k) tr_s[k] = (k * n_train) / n_chk_tr;
        for (int k = 0; k < n_chk_val; ++k) val_s[k] = (k * n_val) / n_chk_val;

        std::vector<double> vdmins;
        vdmins.reserve(n_chk_val);
        for (int vi : val_s) {
          double md = 1e30;
          for (int aj : tr_s) {
            double d2 = 0.0;
            for (int d = 0; d < D_in; ++d) {
              double df = static_cast<double>(U_val(vi, d) - U_all(aj, d));
              d2 += ch_w2[d] * df * df;
            }
            if (d2 < md) md = d2;
          }
          vdmins.push_back(md);
        }
        std::vector<double> odmins;
        const int n_chk_q = std::min(n_chk_tr, 256);
        odmins.reserve(n_chk_q);
        for (int qi = 0; qi < n_chk_q; ++qi) {
          int q = tr_s[(qi * n_chk_tr) / n_chk_q];
          int qf = fold_of[q];
          double md = 1e30;
          for (int aj : tr_s) {
            if (fold_of[aj] == qf) continue;
            double d2 = 0.0;
            for (int d = 0; d < D_in; ++d) {
              double df = static_cast<double>(U_all(q, d) - U_all(aj, d));
              d2 += ch_w2[d] * df * df;
            }
            if (d2 < md) md = d2;
          }
          if (md < 1e29) odmins.push_back(md);
        }
        if (!vdmins.empty() && !odmins.empty()) {
          std::nth_element(vdmins.begin(), vdmins.begin() + vdmins.size() / 2, vdmins.end());
          std::nth_element(odmins.begin(), odmins.begin() + odmins.size() / 2, odmins.end());
          med_d2_val = vdmins[vdmins.size() / 2];
          med_d2_oof = odmins[odmins.size() / 2];
        }
      }

      auto row_loss = [&](const Eigen::MatrixXd& eta, const double* y_ptr, int r) -> double {
        if (cfg.task == TaskType::Regression) {
          double d = eta(r, 0) - y_ptr[r];
          return 0.5 * d * d;
        } else if (cfg.task == TaskType::Binary) {
          double p = 1.0 / (1.0 + std::exp(-std::clamp(eta(r, 0), -30.0, 30.0)));
          double yv = y_ptr[r];
          return -(yv * std::log(std::clamp(p, 1e-12, 1.0)) +
                   (1.0 - yv) * std::log(std::clamp(1.0 - p, 1e-12, 1.0)));
        } else {
          double mx = eta(r, 0);
          for (int c = 1; c < out_dim; ++c) mx = std::max(mx, eta(r, c));
          double se = 0.0;
          for (int c = 0; c < out_dim; ++c) se += std::exp(std::clamp(eta(r, c) - mx, -60.0, 0.0));
          int cls = std::clamp(static_cast<int>(std::llround(y_ptr[r])), 0, out_dim - 1);
          double lc = std::clamp(eta(r, cls) - mx, -60.0, 0.0) - std::log(std::max(1e-12, se));
          return -lc;
        }
      };
      double sum_lo = 0.0, sum_lo2 = 0.0, w_lo = 0.0;
      for (int i = 0; i < n_train; ++i) {
        if (K_act < K_cv && fold_of[i] >= K_act) continue;
        double wi = sw ? sw[i] : 1.0;
        double lv = row_loss(macro_oof_eta, y_eval_ptr, i);
        sum_lo += wi * lv;
        sum_lo2 += wi * lv * lv;
        w_lo += wi;
      }
      double oof_macro_loss = sum_lo / std::max(1e-12, w_lo);
      double var_lo = std::max(0.0, sum_lo2 / std::max(1e-12, w_lo) - oof_macro_loss * oof_macro_loss);
      double sum_lv = 0.0, sum_lv2 = 0.0;
      for (int i = 0; i < n_val; ++i) {
        double lv = row_loss(cur_val_eta, y_val_eval_ptr, i);
        sum_lv += lv;
        sum_lv2 += lv * lv;
      }
      double val_macro_loss = sum_lv / static_cast<double>(n_val);
      double var_lv = std::max(0.0, sum_lv2 / static_cast<double>(n_val) - val_macro_loss * val_macro_loss);
      double se_diff = std::sqrt(var_lo / std::max(1.0, w_lo) +
                                 var_lv / static_cast<double>(std::max(1, n_val)) + 1e-8);
      double t_shift = (val_macro_loss - oof_macro_loss) / se_diff;

      non_iid_shift = (med_d2_val > 2.0 * std::max(1e-3, med_d2_oof)) ||
                      (t_shift > 3.5 && med_d2_val > 1.15 * std::max(1e-3, med_d2_oof));
      if (non_iid_shift && cfg.verbose >= 1) {
        math::log_line(cfg.log_fn,
                       "    [GLT ExtVal] Detected non-IID shift (d2_val=%.3f vs d2_oof=%.3f, loss_val=%.6f vs loss_oof=%.6f) -> enabling ExtVal guard\n",
                       med_d2_val, med_d2_oof, val_macro_loss, oof_macro_loss);
      }
    }

    Eigen::MatrixXd cur_oof_eta;
    Eigen::VectorXd combined_neff, combined_lev;
    double w_h_sum = 0.0;
    std::vector<double> accepted_head_weights;
    int R_eval = 0;
    std::vector<GLTHead> stage0_fallback_sa;
    run_transport_cascade(
        U_all, all_cliff_vals, all_cliff_miss, all_nom_slots, all_nom_rho, u_all_sq,
        orth_chan_order, y_clean.data(), y_norm.data(), sw, fold_of, K_cv, K_act,
        macro_oof_eta, row_curv, row_grad, h_bar0, fast_mode, best_mode, false,
        has_ext_val, has_ext_val ? &U_val : nullptr, has_ext_val ? &val_cliffs : nullptr,
        has_ext_val ? &val_cliff_miss : nullptr, has_ext_val ? &val_nom_slots : nullptr,
        has_ext_val ? &val_nom_rho : nullptr, y_val_eval_ptr, n_val, cur_val_eta, non_iid_shift,
        time_expired, cur_oof_eta, combined_neff, combined_lev, w_h_sum, accepted_head_weights, R_eval,
        nullptr, nullptr, nullptr, nullptr, &stage0_fallback_sa);

    // Optional Stage 3.5: Subsampled/Full-N Genie-MST Barrier Manifold Residual Refinement (standalone GLT)
    if (cfg.use_manifold_index && !non_iid_shift && !time_expired() && n_train >= 300 &&
        (static_cast<int>(heads.size()) >= K_act || static_cast<int>(stage0_fallback_sa.size()) >= K_act)) {
      const std::vector<GLTHead>& mf_heads = (static_cast<int>(heads.size()) >= K_act) ? heads : stage0_fallback_sa;
      Eigen::MatrixXd m_oof_delta;
      double best_m_loss = std::numeric_limits<double>::infinity();
      if (fit_manifold_res_stage(
              mf_heads, U_all, all_cliff_vals, all_cliff_miss, all_nom_slots, all_nom_rho,
              cur_oof_eta, y_clean.data(), y_norm.data(), sw, fold_of, K_cv, K_act,
              0.95, best_m_loss, m_oof_delta, nullptr, time_expired)) {
        cur_oof_eta.noalias() += m_oof_delta;
      }
    }

    // 6. Finalize Additive Macro + Cross-Fitted Stage Weights
    head_weights.assign(1 + heads.size(), 0.0);
    head_weights[0] = 1.0;
    for (size_t hi = 0; hi < accepted_head_weights.size(); ++hi) {
      head_weights[hi + 1] = accepted_head_weights[hi];
    }

    Eigen::MatrixXd cons_eta = (cfg.task == TaskType::Regression)
                                   ? (cur_oof_eta.array() * y_std + y_mean).matrix()
                                   : cur_oof_eta;

    if (w_h_sum > 1e-9) {
      combined_neff /= w_h_sum;
      combined_lev /= w_h_sum;
    } else if (combined_neff.maxCoeff() <= 1e-12) {
      combined_neff.setConstant(1.0);
      combined_lev.setConstant(1.0);
    }
    lm_density_scale = (R_eval > 0) ? (static_cast<double>(n_train) / static_cast<double>(R_eval)) : 1.0;
    train_oof_neff = combined_neff * lm_density_scale;

    // 7. Calibration (Classification) + SE Calibration on Compacted Evaluated Rows
    std::vector<int> eval_rows;
    eval_rows.reserve(n_train);
    for (int i = 0; i < n_train; ++i) {
      if (K_act == K_cv || fold_of[i] < K_act) eval_rows.push_back(i);
    }
    const int N_ev = static_cast<int>(eval_rows.size());
    if (non_iid_shift && has_ext_val && n_val >= 24) {
      Eigen::MatrixXd cons_val = (cfg.task == TaskType::Regression)
                                     ? (cur_val_eta.array() * y_std + y_mean).matrix()
                                     : cur_val_eta;
      fit_calibration(cons_val, y_val_clean.data(), nullptr, true);
    } else if (K_act == K_cv) {
      fit_calibration(cons_eta, y_clean.data(), sw, false);
    } else {
      Eigen::MatrixXd cons_ev(N_ev, out_dim);
      std::vector<double> y_ev(N_ev), sw_ev;
      if (sw) sw_ev.resize(N_ev);
      for (int k = 0; k < N_ev; ++k) {
        int r = eval_rows[k];
        cons_ev.row(k) = cons_eta.row(r);
        y_ev[k] = y_clean[r];
        if (sw) sw_ev[k] = sw[r];
      }
      fit_calibration(cons_ev, y_ev.data(), sw ? sw_ev.data() : nullptr, false);
    }

    if (K_act == K_cv) {
      fit_se_calibration(cons_eta, combined_neff, combined_lev, y_clean.data(), sw);
    } else {
      Eigen::MatrixXd cons_ev(N_ev, out_dim);
      Eigen::VectorXd neff_ev(N_ev), lev_ev(N_ev);
      std::vector<double> y_ev(N_ev), sw_ev;
      if (sw) sw_ev.resize(N_ev);
      for (int k = 0; k < N_ev; ++k) {
        int r = eval_rows[k];
        cons_ev.row(k) = cons_eta.row(r);
        neff_ev(k) = combined_neff(r);
        lev_ev(k) = combined_lev(r);
        y_ev[k] = y_clean[r];
        if (sw) sw_ev[k] = sw[r];
      }
      fit_se_calibration(cons_ev, neff_ev, lev_ev, y_ev.data(), sw ? sw_ev.data() : nullptr);
    }

    // Store calibrated in-memory OOF probabilities/predictions + raw logits
    train_oof_eta = cons_eta;
    train_oof_preds = logits_to_predictions(apply_calibration_to_logits(cons_eta));
    mask_unevaluated_oof();

    compute_feature_importances();
    is_fitted = true;

    if (cfg.verbose >= 1) {
      double final_m = 0.0;
      if (K_act == K_cv) {
        final_m = math::compute_eval_metric(
            cfg.task, n_train, out_dim, cons_eta.data(), y_clean.data(),
            cfg.use_ts_refinement && cfg.task != TaskType::Regression, sw);
      } else {
        Eigen::MatrixXd cons_ev(N_ev, out_dim);
        std::vector<double> y_ev(N_ev), sw_ev;
        if (sw) sw_ev.resize(N_ev);
        for (int k = 0; k < N_ev; ++k) {
          int r = eval_rows[k];
          cons_ev.row(k) = cons_eta.row(r);
          y_ev[k] = y_clean[r];
          if (sw) sw_ev[k] = sw[r];
        }
        final_m = math::compute_eval_metric(
            cfg.task, N_ev, out_dim, cons_ev.data(), y_ev.data(),
            cfg.use_ts_refinement && cfg.task != TaskType::Regression, sw ? sw_ev.data() : nullptr);
      }
      const char* tname = math::task_name(cfg.task);
      const char* mname = math::loss_metric_name(cfg.task, cfg.use_ts_refinement && cfg.task != TaskType::Regression);
      std::string w_str = "[macro=" + fmt2(head_weights[0]);
      for (size_t h = 0; h < heads.size(); ++h) w_str += ", h" + std::to_string(h) + "=" + fmt2(head_weights[h + 1]);
      w_str += "]";
      math::log_line(cfg.log_fn,
                     "    [GLT C++ %s] Fit %d rows x %d cols (P=%d, TE=%d, cliffs=%d, nom=%d, folds=%d/%d, R_eval=%d) | weights=%s | OOF %s: %.6f (%.2fs)\n",
                     tname, n_train, d_cols, P_cont, D_te, M_cliff, C_nom, K_act, K_cv, R_eval, w_str.c_str(),
                     mname, final_m, elapsed_s(Clock::now()));
    }
  }

  GLTEmbeddedFitResult fit_embedded(TaskType task_in, int num_classes_in, int n_threads_in,
                                    int seed_in, int preset_in,
                                    const DualFeatureGrid& shared_grid_spec,
                                    const EncodedGrid& shared_train_grid,
                                    const double* y_clean_ptr, int n_train,
                                    const std::vector<int>& shared_fold_of,
                                    int K_cv, int active_folds_in,
                                    const Eigen::MatrixXd& anchor_oof_eta,
                                    const double* sample_weight = nullptr,
                                    const EncodedGrid* val_grid_ptr = nullptr,
                                    double time_budget_sec = 0.0,
                                    int verbose = 0, math::LogFn log_fn = nullptr,
                                    const Eigen::MatrixXd* val_anchor_eta_ptr = nullptr,
                                    double step3_ref_metric = -1.0,
                                    const Eigen::MatrixXd* step3_oof_eta_ptr = nullptr,
                                    const GLTConfig* overrides = nullptr) {
    using Clock = std::chrono::steady_clock;
    const auto t_start = Clock::now();
    auto elapsed_s = [&](Clock::time_point now) { return std::chrono::duration<double>(now - t_start).count(); };

    reset();
    GLTEmbeddedFitResult res;
    if (!y_clean_ptr || n_train <= 0 || shared_grid_spec.n_cols <= 0 ||
        static_cast<int>(shared_fold_of.size()) != n_train ||
        anchor_oof_eta.rows() != n_train) {
      return res;
    }

    cfg.task = task_in;
    cfg.num_classes = num_classes_in;
    cfg.n_threads = n_threads_in;
    cfg.seed = seed_in;
    cfg.preset = std::clamp(preset_in, 0, 2);
    cfg.k_folds = K_cv;
    cfg.active_folds = active_folds_in;
    cfg.time_limit_sec = time_budget_sec;
    cfg.surrogate_mode = true;
    cfg.verbose = verbose;
    cfg.log_fn = log_fn;
    cfg.use_ts_refinement = true;
    if (overrides) {
      cfg.n_landmarks = overrides->n_landmarks;
      cfg.r_eval = overrides->r_eval;
      cfg.top_k = overrides->top_k;
      cfg.tangent_dim = overrides->tangent_dim;
      cfg.emb_dim = overrides->emb_dim;
      cfg.hidden_dim = overrides->hidden_dim;
      cfg.max_steps = overrides->max_steps;
      cfg.metric_lr = overrides->metric_lr;
      cfg.weight_decay = overrides->weight_decay;
      cfg.lambda_0 = overrides->lambda_0;
      cfg.bw_mult = overrides->bw_mult;
      cfg.max_cliffs = overrides->max_cliffs;
      cfg.n_heads = overrides->n_heads;
      cfg.use_manifold_index = overrides->use_manifold_index;
      cfg.manifold_max_support = overrides->manifold_max_support;
    }

    n_features = shared_grid_spec.n_cols;
    out_dim = (cfg.task == TaskType::Multiclass) ? std::max(2, cfg.num_classes) : 1;
    if (anchor_oof_eta.cols() != out_dim) return res;

    const int K_eff = std::clamp(K_cv, 2, 10);
    const int K_act = (cfg.active_folds > 0) ? std::clamp(cfg.active_folds, 1, K_eff) : K_eff;
    res.active_folds = K_act;

    std::vector<double> w_norm;
    const double* sw = nullptr;
    if (sample_weight) {
      double sum_w = 0.0;
      for (int i = 0; i < n_train; ++i) sum_w += std::max(0.0, sample_weight[i]);
      if (sum_w > 0.0) {
        double sc = static_cast<double>(n_train) / sum_w;
        w_norm.resize(n_train);
        bool all_one = true;
        for (int i = 0; i < n_train; ++i) {
          w_norm[i] = std::max(0.0, sample_weight[i]) * sc;
          if (std::abs(w_norm[i] - 1.0) > 1e-12) all_one = false;
        }
        if (!all_one) sw = w_norm.data();
      }
    }

    std::vector<double> y_clean(n_train, 0.0);
    double tot_w = 0.0, y_sum = 0.0;
    std::vector<double> cls_w(out_dim, 0.0);
    for (int i = 0; i < n_train; ++i) {
      double wi = sw ? sw[i] : 1.0;
      double yv = y_clean_ptr[i];
      if (cfg.task == TaskType::Binary) y_clean[i] = (yv > 0.5) ? 1.0 : 0.0;
      else if (cfg.task == TaskType::Multiclass) y_clean[i] = static_cast<double>(std::clamp(static_cast<int>(std::llround(yv)), 0, out_dim - 1));
      else y_clean[i] = yv;
      tot_w += wi;
      y_sum += wi * y_clean[i];
      if (cfg.task == TaskType::Multiclass) cls_w[static_cast<int>(y_clean[i])] += wi;
    }

    y_mean = (cfg.task == TaskType::Regression && tot_w > 1e-12) ? (y_sum / tot_w) : 0.0;
    if (cfg.task == TaskType::Regression) {
      double y_var_ss = 0.0;
      for (int i = 0; i < n_train; ++i) {
        double wi = sw ? sw[i] : 1.0;
        double d = y_clean[i] - y_mean;
        y_var_ss += wi * d * d;
      }
      double sd = (n_train > 1 && tot_w > 1.0) ? std::sqrt(y_var_ss / std::max(1.0, tot_w - 1.0)) : 1.0;
      y_std = (std::isfinite(sd) && sd > 1e-12) ? sd : 1.0;
    } else {
      y_std = 1.0;
    }
    min_se = std::max(1e-6 * y_std, 1e-8);

    prior_logits.assign(out_dim, 0.0);
    if (cfg.task == TaskType::Regression) {
      prior_logits[0] = y_mean;
    } else if (cfg.task == TaskType::Binary) {
      double p = std::clamp((tot_w > 1e-12) ? (y_sum / tot_w) : 0.5, 1e-4, 1.0 - 1e-4);
      prior_logits[0] = std::log(p / (1.0 - p));
    } else {
      double lp_sum = 0.0;
      for (int c = 0; c < out_dim; ++c) {
        double pc = std::clamp((cls_w[c] + 0.5) / (tot_w + 0.5 * out_dim), 1e-5, 1.0 - 1e-5);
        prior_logits[c] = std::log(pc);
        lp_sum += prior_logits[c];
      }
      double lp_mean = lp_sum / static_cast<double>(out_dim);
      for (int c = 0; c < out_dim; ++c) prior_logits[c] -= lp_mean;
    }

    feat_importances.assign(n_features, 0.0);
    if (n_train < 24) return res;

    math::OmpThreadsGuard omp_guard(cfg.n_threads);
    const bool has_deadline = (std::isfinite(cfg.time_limit_sec) && cfg.time_limit_sec > 0.0);
    const double eff_budget = has_deadline
                                  ? std::max(0.1, cfg.time_limit_sec - std::min(0.08 * cfg.time_limit_sec, 5.0))
                                  : 0.0;
    auto time_expired = [&]() -> bool { return has_deadline && (elapsed_s(Clock::now()) >= eff_budget); };
    const bool fast_mode = (cfg.preset == 1);
    const bool best_mode = (cfg.preset == 2);

    std::vector<double> y_norm(n_train, 0.0);
    for (int i = 0; i < n_train; ++i) {
      y_norm[i] = (cfg.task == TaskType::Regression) ? ((y_clean[i] - y_mean) / y_std) : y_clean[i];
    }

    Eigen::MatrixXd class_sketch, Y_ch;
    double orig_target_var = 0.0;
    Eigen::MatrixXf U_all;
    std::vector<int> orth_chan_order;
    std::vector<uint16_t> all_nom_slots;
    std::vector<float> all_nom_rho;
    prepare_channels_and_nom(shared_grid_spec, shared_train_grid, n_train, n_features,
                             y_clean.data(), y_norm.data(), sw, tot_w, shared_fold_of, K_eff,
                             fast_mode, best_mode, class_sketch, Y_ch, orig_target_var, U_all,
                             orth_chan_order, all_nom_slots, all_nom_rho, val_grid_ptr);
    const int n_ch = static_cast<int>(Y_ch.cols());
    const int C_nom = static_cast<int>(nom_chans.size());

    // Fit GLT's own cross-fitted macro spline + pair IRLS anchor so GLT keeps its global-to-local bias
    Eigen::MatrixXd macro_oof_eta(n_train, out_dim);
    Eigen::MatrixXd row_curv;
    Eigen::MatrixXd row_grad(n_train, out_dim);
    Eigen::VectorXd h_bar0;
    fit_macro_and_working_targets(U_all, orth_chan_order, y_clean.data(), y_norm.data(),
                                  shared_fold_of, K_eff, sw,
                                  macro_oof_eta, row_curv, row_grad, h_bar0, K_act);
    const bool has_own_macro = (W_macro.rows() == macro_design_cols());
    double macro_w0 = 1.0;
    if (!has_own_macro) {
      macro_w0 = 0.0;
      macro_oof_eta = anchor_oof_eta;
      if (cfg.task == TaskType::Regression) {
        macro_oof_eta = ((anchor_oof_eta.array() - y_mean) / y_std).matrix();
      }
      compute_working_targets(macro_oof_eta, y_clean.data(), y_norm.data(), sw, row_curv, row_grad, h_bar0);
    }

    // Early bailout on large datasets if GLT's own macro OOF is far behind Step 3
    if (has_own_macro && step3_ref_metric > 1e-6 && n_train >= 4000) {
      const bool use_ts_chk = (cfg.use_ts_refinement && cfg.task != TaskType::Regression);
      double macro_m = std::numeric_limits<double>::infinity();
      if (K_act < K_eff) {
        std::vector<int> ev_idx;
        ev_idx.reserve(n_train);
        for (int i = 0; i < n_train; ++i) {
          if (shared_fold_of[i] < K_act) ev_idx.push_back(i);
        }
        if (!ev_idx.empty()) {
          const int nev = static_cast<int>(ev_idx.size());
          Eigen::MatrixXd m_ev(nev, out_dim);
          std::vector<double> y_ev(nev), sw_ev;
          for (int k = 0; k < nev; ++k) {
            int r = ev_idx[k];
            if (cfg.task == TaskType::Regression) {
              m_ev(k, 0) = macro_oof_eta(r, 0) * y_std + y_mean;
            } else {
              m_ev.row(k) = macro_oof_eta.row(r);
            }
            y_ev[k] = y_clean[r];
          }
          if (sw) {
            sw_ev.resize(nev);
            for (int k = 0; k < nev; ++k) sw_ev[k] = sw[ev_idx[k]];
          }
          macro_m = math::compute_eval_metric(cfg.task, nev, out_dim, m_ev.data(), y_ev.data(),
                                              use_ts_chk, sw ? sw_ev.data() : nullptr);
        }
      } else {
        Eigen::MatrixXd m_raw = (cfg.task == TaskType::Regression)
                                    ? (macro_oof_eta.array() * y_std + y_mean).matrix().eval()
                                    : macro_oof_eta;
        macro_m = math::compute_eval_metric(cfg.task, n_train, out_dim, m_raw.data(), y_clean.data(),
                                            use_ts_chk, sw);
      }
      const double max_ratio = (cfg.task == TaskType::Regression) ? 2.00 : 1.90;
      if (std::isfinite(macro_m) && macro_m > max_ratio * step3_ref_metric) {
        if (cfg.verbose >= 2) {
          math::log_line(cfg.log_fn,
                         "    [GLT Specialist] Macro OOF %.6f > %.2fx Step3 %.6f -> skipping transport cascade (%.2fs)\n",
                         macro_m, max_ratio, step3_ref_metric, elapsed_s(Clock::now()));
        }
        reset();
        return res;
      }
    }

    const int M_cap = fast_mode ? 12 : (best_mode ? 24 : 16);
    if (M_cap > 0) {
      Eigen::MatrixXd R_ch(n_train, n_ch);
      if (cfg.task != TaskType::Multiclass) {
        for (int i = 0; i < n_train; ++i) {
          double inv_wi = sw ? (1.0 / std::max(1e-12, sw[i])) : 1.0;
          R_ch(i, 0) = row_grad(i, 0) * inv_wi;
        }
      } else {
        for (int i = 0; i < n_train; ++i) {
          double inv_wi = sw ? (1.0 / std::max(1e-12, sw[i])) : 1.0;
          R_ch.row(i).noalias() = (inv_wi * row_grad.row(i)) * class_sketch;
        }
      }
      discover_oof_cliffs(shared_grid_spec, shared_train_grid, R_ch, shared_fold_of, K_eff, sw, M_cap, orig_target_var);
    }
    const int M_cliff = static_cast<int>(cliffs.size());
    if (D_in == 0 && M_cliff == 0 && C_nom == 0) return res;

    Eigen::MatrixXf all_cliff_vals;
    std::vector<uint8_t> all_cliff_miss;
    extract_cliff_matrix(shared_train_grid, n_train, all_cliff_vals, all_cliff_miss);

    Eigen::VectorXf u_all_sq = Eigen::VectorXf::Zero(n_train);
    for (int d = 0; d < D_in; ++d) {
      const float* uc = U_all.col(d).data();
      for (int i = 0; i < n_train; ++i) u_all_sq(i) += uc[i] * uc[i];
    }

    Eigen::MatrixXd cur_oof_eta, cur_val_eta_unused;
    Eigen::VectorXd combined_neff, combined_lev;
    double w_h_sum = 0.0;
    std::vector<double> accepted_head_weights;
    int R_eval = 0;
    std::vector<int> lm_eval_idx_rc;
    std::vector<std::vector<int>> va_rows_rc, ev_lm_not_f_rc;
    int stage0_n_heads_rc = 0;
    std::vector<GLTHead> stage0_fallback_rc;
    run_transport_cascade(
        U_all, all_cliff_vals, all_cliff_miss, all_nom_slots, all_nom_rho, u_all_sq,
        orth_chan_order, y_clean.data(), y_norm.data(), sw, shared_fold_of, K_eff, K_act,
        macro_oof_eta, row_curv, row_grad, h_bar0, fast_mode, best_mode, true,
        false, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0, cur_val_eta_unused, false,
        time_expired, cur_oof_eta, combined_neff, combined_lev, w_h_sum, accepted_head_weights, R_eval,
        &lm_eval_idx_rc, &va_rows_rc, &ev_lm_not_f_rc, &stage0_n_heads_rc, &stage0_fallback_rc);

    const bool ind_active = (!heads.empty() && w_h_sum > 1e-9);
    if (ind_active) {
      head_weights.assign(1 + heads.size(), 0.0);
      head_weights[0] = macro_w0;
      for (size_t hi = 0; hi < accepted_head_weights.size(); ++hi) {
        head_weights[hi + 1] = accepted_head_weights[hi];
      }
      if (w_h_sum > 1e-9) {
        combined_neff /= w_h_sum;
        lm_density_scale = (R_eval > 0) ? (static_cast<double>(n_train) / static_cast<double>(R_eval)) : 1.0;
      } else {
        cur_oof_eta = macro_oof_eta;
        combined_neff = Eigen::VectorXd::Constant(n_train, std::min<double>(n_train, 32.0));
        lm_density_scale = 1.0;
      }

      Eigen::MatrixXd cur_oof_raw = (cfg.task == TaskType::Regression)
                                        ? (cur_oof_eta.array() * y_std + y_mean).matrix().eval()
                                        : cur_oof_eta;
      Eigen::MatrixXd delta_oof_raw = has_own_macro
                                          ? Eigen::MatrixXd(cur_oof_raw - anchor_oof_eta)
                                          : Eigen::MatrixXd((cur_oof_eta - macro_oof_eta) *
                                                            ((cfg.task == TaskType::Regression) ? y_std : 1.0));
      Eigen::VectorXd neff_scaled = combined_neff * lm_density_scale;
      if (K_act < K_eff) {
        const double qnan = std::numeric_limits<double>::quiet_NaN();
        for (int i = 0; i < n_train; ++i) {
          if (shared_fold_of[i] >= K_act) {
            delta_oof_raw.row(i).setConstant(qnan);
            neff_scaled(i) = qnan;
          }
        }
      }
      res.active = true;
      res.train_oof_delta = std::move(delta_oof_raw);
      res.train_oof_neff = std::move(neff_scaled);
    } else {
      W_macro.resize(0, 0);
      head_weights.assign(1 + heads.size(), 0.0);
      lm_density_scale = (R_eval > 0) ? (static_cast<double>(n_train) / static_cast<double>(R_eval)) : 1.0;
    }

    // Decoupled Residual-Transport GLT (Option 3): reuse Stage-0 geodesic geometry to transport Step-3 OOF residuals
    const bool use_existing_s0 = (stage0_n_heads_rc == K_act && static_cast<int>(heads.size()) >= K_act);
    const bool use_fallback_s0 = (!use_existing_s0 && static_cast<int>(stage0_fallback_rc.size()) == K_act);
    if (step3_oof_eta_ptr && step3_oof_eta_ptr->rows() == n_train && step3_oof_eta_ptr->cols() == out_dim &&
        K_act >= 2 && !time_expired() && !lm_eval_idx_rc.empty() && (use_existing_s0 || use_fallback_s0)) {
      Eigen::MatrixXd s3_eta_work(n_train, out_dim);
      for (int i = 0; i < n_train; ++i) {
        for (int c = 0; c < out_dim; ++c) {
          double v = (*step3_oof_eta_ptr)(i, c);
          if (std::isfinite(v)) {
            s3_eta_work(i, c) = (cfg.task == TaskType::Regression) ? ((v - y_mean) / y_std) : v;
          } else {
            s3_eta_work(i, c) = macro_oof_eta(i, c);
          }
        }
      }
      Eigen::MatrixXd s3_curv, s3_grad;
      Eigen::VectorXd s3_h_bar;
      compute_working_targets(s3_eta_work, y_clean.data(), y_norm.data(), sw, s3_curv, s3_grad, s3_h_bar);
      if (K_act < K_eff) {
        for (int i = 0; i < n_train; ++i) {
          if (shared_fold_of[i] >= K_act) {
            s3_curv.row(i).setZero();
            s3_grad.row(i).setZero();
          }
        }
      }

      const int R_ev_r = static_cast<int>(lm_eval_idx_rc.size());
      const int s3_curv_cols = static_cast<int>(s3_curv.cols());
      Eigen::MatrixXd s3_curv_lm(R_ev_r, s3_curv_cols), s3_grad_lm(R_ev_r, out_dim);
      for (int j = 0; j < R_ev_r; ++j) {
        int r = lm_eval_idx_rc[j];
        s3_curv_lm.row(j) = s3_curv.row(r);
        s3_grad_lm.row(j) = s3_grad.row(r);
      }

      const double s3_hbar_mean = s3_h_bar.mean();
      Eigen::VectorXd res_p0_vec(out_dim);
      if (cfg.task == TaskType::Multiclass && s3_h_bar.size() == out_dim) {
        res_p0_vec = (0.03 * s3_h_bar.cwiseMax(0.35 * s3_hbar_mean)).cwiseMax(1e-5);
      } else {
        res_p0_vec.setConstant(std::max(1e-5, 0.03 * s3_hbar_mean));
      }

      std::vector<int> ev_rows_r;
      ev_rows_r.reserve(n_train);
      for (int i = 0; i < n_train; ++i) {
        if (shared_fold_of[i] < K_act) ev_rows_r.push_back(i);
      }
      const int n_ev_r = static_cast<int>(ev_rows_r.size());
      if (n_ev_r >= 16 && !time_expired()) {
        const GLTHead& H0_ref = use_existing_s0 ? heads[0] : stage0_fallback_rc[0];
        const bool small_res_n = (n_ev_r < 350);
        const int rt_max = (!small_res_n && H0_ref.r_tang > 0 && out_dim <= 8) ? std::min(H0_ref.r_tang, 4) : 0;
        std::vector<double> bw_cands, reg_cands;
        std::vector<int> tang_cands;
        if (small_res_n) {
          for (double bw_v : {1.0, 0.45}) {
            for (double rg_v : {6.0, 24.0}) {
              bw_cands.push_back(bw_v);
              reg_cands.push_back(rg_v);
              tang_cands.push_back(0);
            }
          }
        } else {
          for (double bw_v : {1.0, 0.45}) {
            for (double rg_v : {1.5, 6.0, 24.0}) {
              bw_cands.push_back(bw_v);
              reg_cands.push_back(rg_v);
              tang_cands.push_back(0);
            }
          }
        }
        if (rt_max > 0) {
          for (double bw_v : {1.0, 0.45}) {
            for (double rg_v : {2.0, 8.0}) {
              bw_cands.push_back(bw_v);
              reg_cands.push_back(rg_v);
              tang_cands.push_back(rt_max);
            }
          }
        }
        const int n_res_cands = static_cast<int>(bw_cands.size());
        std::vector<Eigen::MatrixXd> cands_delta(n_res_cands, Eigen::MatrixXd::Zero(n_train, out_dim));
        for (int f = 0; f < K_act; ++f) {
          if (time_expired()) break;
          const GLTHead& H_f = use_existing_s0 ? heads[static_cast<size_t>(f)] : stage0_fallback_rc[static_cast<size_t>(f)];
          if (va_rows_rc[f].empty() || H_f.Psi_lm.rows() != R_ev_r) continue;
          eval_res_grid_for_fold(
              H_f, U_all, all_cliff_vals, all_cliff_miss, all_nom_slots, all_nom_rho,
              va_rows_rc[f], lm_eval_idx_rc, shared_fold_of, s3_curv_lm, s3_grad_lm,
              bw_cands.data(), reg_cands.data(), tang_cands.data(), n_res_cands, res_p0_vec, cands_delta);
        }
        if (!time_expired()) {
          const bool use_ts_res = (cfg.use_ts_refinement && cfg.task != TaskType::Regression);
          Eigen::MatrixXd base_ev(n_ev_r, out_dim);
          std::vector<double> y_ev_r(n_ev_r), sw_ev_r;
          if (sw) sw_ev_r.resize(n_ev_r);
          for (int k = 0; k < n_ev_r; ++k) {
            int r = ev_rows_r[k];
            base_ev.row(k) = s3_eta_work.row(r);
            y_ev_r[k] = (cfg.task == TaskType::Regression) ? y_norm[r] : y_clean[r];
            if (sw) sw_ev_r[k] = sw[r];
          }
          const double* sw_ev_rp = sw ? sw_ev_r.data() : nullptr;
          math::TSRefContext ts_ctx_r;
          if (use_ts_res) ts_ctx_r.init(cfg.task, n_ev_r, out_dim, y_ev_r.data(), 1.0, sw_ev_rp);
          auto eval_r_loss = [&](const Eigen::MatrixXd& eta_ev, double& beta_o) -> double {
            beta_o = 1.0;
            if (use_ts_res) {
              return math::compute_ts_refinement(cfg.task, n_ev_r, out_dim, eta_ev.data(), y_ev_r.data(), 1.0, &beta_o, &ts_ctx_r, nullptr, nullptr, sw_ev_rp);
            }
            return math::compute_task_loss_from_eta(cfg.task, n_ev_r, out_dim, eta_ev.data(), y_ev_r.data(), sw_ev_rp);
          };
          double base_beta_r = 1.0;
          double base_loss_r = eval_r_loss(base_ev, base_beta_r);
          double best_loss_r = base_loss_r;
          int best_ci = -1;
          double best_alpha_r = 1.0;
          const double min_r_imp = std::max(1e-12, 1e-6 * std::abs(base_loss_r));
          const double res_t_min = (n_ev_r < 400) ? 1.65 : ((n_ev_r < 1200) ? 1.25 : 0.95);
          Eigen::MatrixXd delta_ev(n_ev_r, out_dim);
          constexpr double a_r_grid[3] = {0.30, 0.60, 1.00};
          for (int ci = 0; ci < n_res_cands; ++ci) {
            for (int k = 0; k < n_ev_r; ++k) {
              delta_ev.row(k) = cands_delta[ci].row(ev_rows_r[k]);
            }
            for (double a_r : a_r_grid) {
              Eigen::MatrixXd cand_ev = base_ev + a_r * delta_ev;
              double cb = 1.0;
              double lc = eval_r_loss(cand_ev, cb);
              if (!std::isfinite(lc) || lc >= best_loss_r - min_r_imp) continue;
              math::PairedOOFResult pr = math::eval_paired_oof_improvement(
                  cfg.task, n_ev_r, out_dim, base_ev.data(), cand_ev.data(), y_ev_r.data(),
                  base_beta_r, cb, sw_ev_rp);
              if (pr.mean_d > 0.0 && pr.t_stat > res_t_min) {
                best_loss_r = lc;
                best_ci = ci;
                best_alpha_r = a_r;
              }
            }
          }
          if (best_ci >= 0) {
            if (use_existing_s0) {
              for (int f = 0; f < K_act; ++f) {
                heads[static_cast<size_t>(f)].lm_h_res = s3_curv_lm;
                heads[static_cast<size_t>(f)].lm_g_res = s3_grad_lm;
              }
              res_head_weights.assign(heads.size(), 0.0);
              for (int f = 0; f < K_act; ++f) {
                res_head_weights[static_cast<size_t>(f)] = best_alpha_r / static_cast<double>(K_act);
              }
            }
            has_res_transport = true;
            res_bw_scale = bw_cands[best_ci];
            res_reg_mult = reg_cands[best_ci];
            res_tang_dim = tang_cands[best_ci];
            res_p0_c = res_p0_vec;
            res.res_active = true;
            res.train_oof_res_delta = (cfg.task == TaskType::Regression)
                                          ? (cands_delta[best_ci] * (best_alpha_r * y_std)).eval()
                                          : (cands_delta[best_ci] * best_alpha_r).eval();
            if (K_act < K_eff) {
              const double qnan = std::numeric_limits<double>::quiet_NaN();
              for (int i = 0; i < n_train; ++i) {
                if (shared_fold_of[i] >= K_act) res.train_oof_res_delta.row(i).setConstant(qnan);
              }
            }
          }

          // Compete Subsampled/Full-N Genie-MST Barrier Manifold Residual Transport against landmark ResTransport
          if (cfg.use_manifold_index && n_train >= 300 && !time_expired()) {
            const std::vector<GLTHead>& mf_heads = use_existing_s0 ? heads : stage0_fallback_rc;
            manifold::ConsensusGenieManifold built_mf;
            Eigen::MatrixXd m_oof_delta;
            double comp_loss = best_loss_r;
            bool m_won = (static_cast<int>(mf_heads.size()) >= K_act) &&
                         fit_manifold_res_stage(
                             mf_heads, U_all, all_cliff_vals, all_cliff_miss, all_nom_slots, all_nom_rho,
                             s3_eta_work, y_clean.data(), y_norm.data(), sw, shared_fold_of, K_eff, K_act,
                             res_t_min, comp_loss, m_oof_delta, &built_mf, time_expired);
            if (built_mf.active) {
              res.has_stage0_manifold = true;
              res.stage0_manifold = std::move(built_mf);
              res.stage0_manifold_head = mf_heads[0];
              strip_head_landmarks(res.stage0_manifold_head);
            }
            if (m_won) {
              has_res_transport = false;
              res_head_weights.clear();
              for (auto& H : heads) {
                H.lm_h_res.resize(0, 0);
                H.lm_g_res.resize(0, 0);
              }
              res.res_active = true;
              res.train_oof_res_delta = (cfg.task == TaskType::Regression)
                                            ? (m_oof_delta * y_std).eval()
                                            : m_oof_delta;
              if (K_act < K_eff) {
                const double qnan = std::numeric_limits<double>::quiet_NaN();
                for (int i = 0; i < n_train; ++i) {
                  if (shared_fold_of[i] >= K_act) res.train_oof_res_delta.row(i).setConstant(qnan);
                }
              }
            }
          }
          // Defer moving fallback Stage-0 heads until manifold competition finishes reading them.
          if (has_res_transport && !use_existing_s0) {
            const size_t s0_start = heads.size();
            for (int f = 0; f < K_act; ++f) {
              heads.push_back(std::move(stage0_fallback_rc[static_cast<size_t>(f)]));
              heads.back().lm_h_res = s3_curv_lm;
              heads.back().lm_g_res = s3_grad_lm;
              head_weights.push_back(0.0);
            }
            res_head_weights.assign(heads.size(), 0.0);
            for (int f = 0; f < K_act; ++f) {
              res_head_weights[s0_start + static_cast<size_t>(f)] = best_alpha_r / static_cast<double>(K_act);
            }
          }
        }
      }
    }

    if (!res.active && !res.res_active) return res;

    is_fitted = true;
    if (val_grid_ptr && val_grid_ptr->n_rows > 0) {
      Eigen::MatrixXd vd = predict_delta_grid(
          *val_grid_ptr, val_grid_ptr->n_rows,
          res.active ? &res.val_neff : nullptr,
          res.active ? val_anchor_eta_ptr : nullptr,
          res.res_active ? &res.val_res_delta : nullptr);
      if (res.active) res.val_delta = std::move(vd);
    }
    if (cfg.verbose >= 1) {
      math::log_line(cfg.log_fn,
                     "    [GLT Specialist] Fit embedded %d heads (P=%d, TE=%d, cliffs=%d, nom=%d, folds=%d/%d, R_eval=%d, ind=%d, res=%d) (%.2fs)\n",
                     static_cast<int>(heads.size()), P_cont, D_te, M_cliff, C_nom, K_act, K_eff, R_eval,
                     res.active ? 1 : 0, res.res_active ? 1 : 0, elapsed_s(Clock::now()));
    }
    return res;
  }

  Eigen::MatrixXd predict_raw_logits(const double* X_test_col_major, int n_test, int d_cols,
                                     Eigen::VectorXd* out_se = nullptr,
                                     Eigen::VectorXd* out_neff = nullptr) const {
    if (!is_fitted) throw std::runtime_error("GeodesicTransport is not fitted");
    if (d_cols != n_features) throw std::invalid_argument("Feature count mismatch in GeodesicTransport::predict");
    if (n_test == 0) {
      if (out_se) out_se->resize(0);
      if (out_neff) out_neff->resize(0);
      return Eigen::MatrixXd(0, out_dim);
    }
    if (!X_test_col_major || n_test < 0) throw std::invalid_argument("Invalid X_test in GeodesicTransport::predict");

    math::OmpThreadsGuard omp_guard(cfg.n_threads);
    EncodedGrid test_grid = grid_spec.encode(X_test_col_major, n_test, d_cols, false);
    Eigen::MatrixXf U_test = build_test_U(test_grid, n_test);

    if (W_macro.rows() != macro_design_cols()) {
      Eigen::MatrixXd eta(n_test, out_dim);
      for (int c = 0; c < out_dim; ++c) eta.col(c).setConstant(prior_logits[c]);
      if (out_se) out_se->setConstant(n_test, std::sqrt(std::max(min_se * min_se, se_c0)));
      if (out_neff) out_neff->setZero(n_test);
      return eta;
    }

    Eigen::MatrixXd eta_macro = build_macro_design(U_test) * W_macro;

    Eigen::MatrixXf test_cliffs;
    std::vector<uint8_t> test_cliff_miss;
    extract_cliff_matrix(test_grid, n_test, test_cliffs, test_cliff_miss);

    std::vector<uint16_t> test_nom_slots;
    std::vector<float> test_nom_rho;
    extract_nominal_arrays(test_grid, n_test, test_nom_slots, test_nom_rho);

    double w0 = head_weights.empty() ? 1.0 : head_weights[0];
    Eigen::MatrixXd eta_macro_raw = (cfg.task == TaskType::Regression)
                                        ? (eta_macro.array() * y_std + y_mean).matrix()
                                        : eta_macro;
    Eigen::MatrixXd eta_out = w0 * eta_macro_raw;
    Eigen::MatrixXd zero_base = Eigen::MatrixXd::Zero(n_test, out_dim);
    Eigen::VectorXd neff_acc = Eigen::VectorXd::Zero(n_test);
    Eigen::VectorXd lev_acc = Eigen::VectorXd::Zero(n_test);
    double w_h_sum = 0.0;

    for (size_t hi = 0; hi < heads.size(); ++hi) {
      const GLTHead& H = heads[hi];
      double wh = (head_weights.size() == 1 + heads.size()) ? head_weights[hi + 1] : 0.0;
      bool need_for_se = (out_se != nullptr || out_neff != nullptr) && (wh > 1e-9 || hi == 0);
      if (wh <= 1e-9 && !need_for_se) continue;

      Eigen::MatrixXd h_delta;
      Eigen::VectorXd h_neff, h_lev;
      predict_head_with_stored_landmarks(H, U_test, test_cliffs, test_cliff_miss,
                                         test_nom_slots, test_nom_rho, zero_base,
                                         h_delta, h_neff, h_lev);
      if (cfg.task == TaskType::Regression) h_delta *= y_std;
      if (wh > 1e-9) {
        eta_out.noalias() += wh * h_delta;
        neff_acc.noalias() += wh * h_neff;
        lev_acc.noalias() += wh * h_lev;
        w_h_sum += wh;
      } else if (need_for_se && w_h_sum <= 1e-9) {
        neff_acc = h_neff;
        lev_acc = h_lev;
      }
    }
    if (has_manifold_res && manifold_res_weight > 1e-9 && manifold_res_index.active) {
      Eigen::MatrixXd m_delta = predict_manifold_res_delta_from_u(
          U_test, test_cliffs, test_cliff_miss, test_nom_slots, test_nom_rho);
      if (cfg.task == TaskType::Regression) m_delta *= y_std;
      eta_out.noalias() += manifold_res_weight * m_delta;
    }
    if (w_h_sum > 1e-9) {
      neff_acc /= w_h_sum;
      lev_acc /= w_h_sum;
    }
    if (out_neff) *out_neff = neff_acc * lm_density_scale;
    if (out_se) {
      out_se->resize(n_test);
      for (int i = 0; i < n_test; ++i) {
        double inv_neff = 1.0 / std::max(0.1, neff_acc(i));
        double feat = std::min(10.0, std::max(inv_neff, lev_acc(i)));
        double var = std::max(min_se * min_se, se_c0 + se_c1 * feat);
        (*out_se)(i) = std::sqrt(var);
      }
    }
    return eta_out;
  }

  Eigen::MatrixXd predict(const double* X_test_col_major, int n_test, int d_cols) const {
    Eigen::MatrixXd eta = predict_raw_logits(X_test_col_major, n_test, d_cols);
    return logits_to_predictions(apply_calibration_to_logits(eta));
  }

  void predict_with_se(const double* X_test_col_major, int n_test, int d_cols,
                       Eigen::MatrixXd& preds_out, Eigen::VectorXd& se_out,
                       Eigen::VectorXd* neff_out = nullptr) const {
    Eigen::MatrixXd eta = predict_raw_logits(X_test_col_major, n_test, d_cols, &se_out, neff_out);
    preds_out = logits_to_predictions(apply_calibration_to_logits(eta));
  }

  Eigen::MatrixXd predict_delta_grid(const EncodedGrid& test_grid, int n_test,
                                     Eigen::VectorXd* out_neff = nullptr,
                                     const Eigen::MatrixXd* ref_anchor_eta = nullptr,
                                     Eigen::MatrixXd* out_res_delta = nullptr) const {
    const double w0 = head_weights.empty() ? 0.0 : head_weights[0];
    const bool has_macro = (w0 > 1e-9 && W_macro.rows() == macro_design_cols());
    const bool has_res = (out_res_delta != nullptr && has_res_transport && !res_head_weights.empty());
    const bool has_mres = (out_res_delta != nullptr && has_manifold_res &&
                           manifold_res_weight > 1e-9 && manifold_res_index.active);
    if (out_res_delta) out_res_delta->setZero(std::max(0, n_test), out_dim);
    if (!is_fitted || n_test <= 0 || (heads.empty() && !has_macro && !has_res && !has_mres)) {
      if (out_neff) out_neff->setZero(std::max(0, n_test));
      return Eigen::MatrixXd::Zero(std::max(0, n_test), out_dim);
    }
    Eigen::MatrixXf U_test = build_test_U(test_grid, n_test);
    Eigen::MatrixXd delta_out = Eigen::MatrixXd::Zero(n_test, out_dim);
    if (has_macro) {
      Eigen::MatrixXd eta_macro = build_macro_design(U_test) * W_macro;
      if (cfg.task == TaskType::Regression) {
        eta_macro = (eta_macro.array() * y_std + y_mean).matrix();
      }
      delta_out = w0 * eta_macro;
      if (ref_anchor_eta && ref_anchor_eta->rows() == n_test && ref_anchor_eta->cols() == out_dim) {
        delta_out.noalias() -= *ref_anchor_eta;
      }
    }
    Eigen::MatrixXd zero_base = Eigen::MatrixXd::Zero(n_test, out_dim);
    Eigen::VectorXd neff_acc = Eigen::VectorXd::Zero(n_test);
    double w_h_sum = 0.0;

    if (!heads.empty() || has_mres) {
      Eigen::MatrixXf test_cliffs;
      std::vector<uint8_t> test_cliff_miss;
      extract_cliff_matrix(test_grid, n_test, test_cliffs, test_cliff_miss);

      std::vector<uint16_t> test_nom_slots;
      std::vector<float> test_nom_rho;
      extract_nominal_arrays(test_grid, n_test, test_nom_slots, test_nom_rho);

      for (size_t hi = 0; hi < heads.size(); ++hi) {
        const GLTHead& H = heads[hi];
        double wh = (head_weights.size() == 1 + heads.size()) ? head_weights[hi + 1] : 0.0;
        double wr = (has_res && hi < res_head_weights.size()) ? res_head_weights[hi] : 0.0;
        if (wh <= 1e-9 && wr <= 1e-9) continue;

        Eigen::MatrixXd h_delta, h_res_delta;
        Eigen::VectorXd h_neff, h_lev;
        predict_head_with_stored_landmarks(H, U_test, test_cliffs, test_cliff_miss,
                                           test_nom_slots, test_nom_rho, zero_base,
                                           h_delta, h_neff, h_lev,
                                           (wr > 1e-9) ? &h_res_delta : nullptr,
                                           res_bw_scale, res_reg_mult, &res_p0_c, res_tang_dim);
        if (wh > 1e-9) {
          if (cfg.task == TaskType::Regression) h_delta *= y_std;
          delta_out.noalias() += wh * h_delta;
          neff_acc.noalias() += wh * h_neff;
          w_h_sum += wh;
        }
        if (wr > 1e-9) {
          if (cfg.task == TaskType::Regression) h_res_delta *= y_std;
          out_res_delta->noalias() += wr * h_res_delta;
        }
      }
      if (has_mres) {
        Eigen::MatrixXd m_delta = predict_manifold_res_delta_from_u(
            U_test, test_cliffs, test_cliff_miss, test_nom_slots, test_nom_rho);
        if (cfg.task == TaskType::Regression) m_delta *= y_std;
        out_res_delta->noalias() += manifold_res_weight * m_delta;
      }
    }
    if (w_h_sum > 1e-9) {
      neff_acc /= w_h_sum;
      if (out_neff) *out_neff = neff_acc * lm_density_scale;
    } else if (out_neff) {
      out_neff->setConstant(n_test, 32.0);
    }
    return delta_out;
  }

  void clear_res_transport() {
    has_res_transport = false;
    res_bw_scale = 1.0;
    res_reg_mult = 1.0;
    res_tang_dim = 0;
    res_p0_c.resize(0);
    res_head_weights.clear();
    has_manifold_res = false;
    manifold_res_index.reset();
    manifold_res_head = GLTHead{};
    manifold_res_h.resize(0, 0);
    manifold_res_g.resize(0, 0);
    manifold_res_tang.resize(0, 0);
    manifold_res_bw_scale = 1.0;
    manifold_res_reg_mult = 1.0;
    manifold_res_barrier_gamma = 0.0;
    manifold_res_weight = 0.0;
    manifold_res_tang_dim = 0;
    manifold_res_top_k = 32;
    manifold_res_p0_c.resize(0);
    if (!heads.empty() && head_weights.size() == 1 + heads.size()) {
      std::vector<GLTHead> kept;
      std::vector<double> kept_w;
      kept.reserve(heads.size());
      kept_w.reserve(head_weights.size());
      kept_w.push_back(head_weights[0]);
      for (size_t hi = 0; hi < heads.size(); ++hi) {
        if (head_weights[hi + 1] > 1e-9) {
          heads[hi].lm_h_res.resize(0, 0);
          heads[hi].lm_g_res.resize(0, 0);
          kept.push_back(std::move(heads[hi]));
          kept_w.push_back(head_weights[hi + 1]);
        }
      }
      heads = std::move(kept);
      head_weights = std::move(kept_w);
    }
  }

  void prune_to_residual_only() {
    W_macro.resize(0, 0);
    const bool keep_std = (has_res_transport && res_head_weights.size() == heads.size());
    const bool keep_mf = (has_manifold_res && manifold_res_weight > 1e-9 && manifold_res_index.active);
    if (!keep_std && !keep_mf) {
      reset();
      return;
    }
    if (keep_std) {
      std::vector<GLTHead> kept;
      std::vector<double> kept_rw;
      kept.reserve(heads.size());
      kept_rw.reserve(heads.size());
      for (size_t hi = 0; hi < heads.size(); ++hi) {
        if (res_head_weights[hi] > 1e-9) {
          kept.push_back(std::move(heads[hi]));
          kept_rw.push_back(res_head_weights[hi]);
        }
      }
      heads = std::move(kept);
      res_head_weights = std::move(kept_rw);
      head_weights.assign(1 + heads.size(), 0.0);
    } else {
      heads.clear();
      res_head_weights.clear();
      head_weights.assign(1, 0.0);
    }
  }

  static void strip_head_landmarks(GLTHead& H) {
    H.Psi_lm.resize(0, 0);
    H.psi_lm_sq.resize(0);
    H.tang_lm.resize(0, 0);
    H.lm_nom_slots.clear();
    H.lm_nom_rho.clear();
    H.lm_h.resize(0, 0);
    H.lm_g.resize(0, 0);
    H.lm_h_res.resize(0, 0);
    H.lm_g_res.resize(0, 0);
  }

  // Project an EncodedGrid into the learned Psi space of a reference GLTHead
  bool encode_manifold_query_grid(const EncodedGrid& test_grid,
                                  int n_test,
                                  const GLTHead& H_ref,
                                  Eigen::MatrixXf& out_psi,
                                  std::vector<uint16_t>& out_nom_s,
                                  std::vector<float>& out_nom_r) const {
    if (n_test <= 0 || H_ref.d_tot <= 0) return false;
    Eigen::MatrixXf U_test = build_test_U(test_grid, n_test);
    Eigen::MatrixXf test_cliffs;
    std::vector<uint8_t> test_cliff_miss;
    extract_cliff_matrix(test_grid, n_test, test_cliffs, test_cliff_miss);
    extract_nominal_arrays(test_grid, n_test, out_nom_s, out_nom_r);
    Eigen::VectorXf psi_sq_unused;
    compute_psi_for_head(H_ref, U_test, test_cliffs, test_cliff_miss, out_psi, psi_sq_unused);
    return (out_psi.rows() == n_test && out_psi.cols() == H_ref.d_tot);
  }

  const std::vector<double>& feature_importances() const noexcept { return feat_importances; }

  std::vector<uint8_t> serialize() const {
    if (!is_fitted) throw std::runtime_error("Cannot serialize unfitted GeodesicTransport");
    glt_detail::BufWriter w;
    w.write_bytes(glt_detail::kGLTSerMagic, 4);
    w.write_u32(glt_detail::kGLTSerVersion);

    w.write_u8(static_cast<uint8_t>(cfg.task));
    w.write_i32(cfg.num_classes);
    w.write_i32(cfg.n_threads);
    w.write_i32(cfg.seed);
    w.write_bool(cfg.use_ts_refinement);
    w.write_i32(cfg.preset);
    w.write_i32(cfg.k_folds);
    w.write_f64(cfg.time_limit_sec);
    w.write_bool(cfg.surrogate_mode);
    w.write_i32(cfg.n_landmarks);
    w.write_i32(cfg.top_k);
    w.write_i32(cfg.tangent_dim);
    w.write_i32(cfg.emb_dim);
    w.write_i32(cfg.hidden_dim);
    w.write_i32(cfg.max_steps);
    w.write_f64(cfg.metric_lr);
    w.write_f64(cfg.weight_decay);
    w.write_f64(cfg.lambda_0);
    w.write_f64(cfg.bw_mult);
    w.write_i32(cfg.max_cliffs);
    w.write_i32(cfg.n_heads);
    w.write_pod_vec(cfg.cat_cols);

    w.write_i32(n_features);
    w.write_i32(out_dim);
    w.write_bool(stopped_early_by_time_limit);

    // DualFeatureGrid
    w.write_i32(grid_spec.n_cols);
    w.write_i32(grid_spec.max_bins);
    w.write_f64(grid_spec.soft_clip_bound);
    w.write_u64(static_cast<uint64_t>(grid_spec.cols.size()));
    for (const auto& cs : grid_spec.cols) {
      w.write_f64(cs.finite_mean); w.write_f64(cs.finite_sd);
      w.write_f64(cs.median); w.write_f64(cs.iqr_scale);
      w.write_f64(cs.center); w.write_f64(cs.inv_scale);
      w.write_f64(cs.missing_frac); w.write_bool(cs.has_missing); w.write_bool(cs.is_constant);
      w.write_i32(cs.n_bins); w.write_i32(cs.n_unique);
      w.write_bool(cs.is_discrete); w.write_bool(cs.is_categorical); w.write_bool(cs.is_hi_card_int);
      w.write_i32(cs.hi_card_idx); w.write_pod_vec(cs.hi_card_keys); w.write_pod_vec(cs.edges);
      w.write_bool(cs.use_skew_warp); w.write_f64(cs.warp_center); w.write_f64(cs.warp_inv_scale);
    }
    w.write_pod_vec(grid_spec.missing_cols);
    w.write_pod_vec(grid_spec.hi_card_cols);
    w.write_pod_vec(grid_spec.explicit_cat_mask);

    // DiscreteTargetEncoder
    w.write_i32(disc_te.n_te_cols); w.write_i32(disc_te.n_channels);
    w.write_pod_vec(disc_te.source_cols); w.write_pod_vec(disc_te.hi_card_slot_idx);
    w.write_pod_vec(disc_te.num_slots);
    w.write_u64(static_cast<uint64_t>(disc_te.slot_lookup.size()));
    for (const auto& lv : disc_te.slot_lookup) w.write_pod_vec(lv);
    w.write_vec_xd(disc_te.te_mean); w.write_vec_xd(disc_te.te_inv_std);
    w.write_i32(disc_te.n_1d_cols); w.write_i32(disc_te.n_pair_cols);
    w.write_pod_vec(disc_te.is_freq_col);
    w.write_pod_vec(disc_te.pair_col_a); w.write_pod_vec(disc_te.pair_col_b);
    w.write_pod_vec(disc_te.pair_hi_a); w.write_pod_vec(disc_te.pair_hi_b);
    w.write_pod_vec(disc_te.pair_nb_a); w.write_pod_vec(disc_te.pair_nb_b);
    w.write_u64(static_cast<uint64_t>(disc_te.pair_keys.size()));
    for (const auto& kv : disc_te.pair_keys) w.write_pod_vec(kv);
    w.write_u64(static_cast<uint64_t>(disc_te.pair_lookup.size()));
    for (const auto& lv : disc_te.pair_lookup) w.write_pod_vec(lv);

    w.write_f64(y_mean); w.write_f64(y_std);
    w.write_pod_vec(prior_logits);

    w.write_i32(P_cont); w.write_i32(D_te); w.write_i32(D_in);
    w.write_pod_vec(chan_source_col);
    w.write_pod_vec(chan_is_qnorm);
    w.write_pod_vec(chan_is_miss);
    w.write_pod_vec(chan_miss_idx);
    w.write_pod_vec(chan_nbins);
    w.write_vec_xd(chan_mean);
    w.write_vec_xd(chan_inv_std);
    w.write_vec_xd(eb_gate);

    w.write_u64(static_cast<uint64_t>(cliffs.size()));
    for (const auto& c : cliffs) {
      w.write_i32(c.col); w.write_u8(c.bin); w.write_bool(c.is_cat);
      w.write_bool(c.miss_left); w.write_f32(c.threshold_z);
      w.write_u64(c.cat_mask); w.write_f64(c.oof_gain);
    }
    w.write_u64(static_cast<uint64_t>(nom_chans.size()));
    for (const auto& nc : nom_chans) {
      w.write_i32(nc.col); w.write_i32(nc.hi_idx); w.write_i32(nc.n_slots);
      w.write_pod_vec(nc.reliability);
    }

    w.write_pod_vec(macro_spline_cols);
    w.write_pod_vec(macro_pair_a);
    w.write_pod_vec(macro_pair_b);
    w.write_mat_xd(W_macro);

    w.write_u64(static_cast<uint64_t>(heads.size()));
    for (const auto& H : heads) {
      w.write_i32(H.head_id); w.write_i32(H.r_tang); w.write_i32(H.emb_dim);
      w.write_i32(H.hid_dim); w.write_i32(H.d_tot); w.write_i32(H.top_k);
      w.write_pod_vec(H.tang_chan_idx);
      w.write_f64(H.base_lambda_0); w.write_f64(H.bw_mult);
      w.write_f64(H.tau_gate); w.write_f64(H.reg_p0);
      w.write_f64(H.reg_pt);
      w.write_vec_xd(H.reg_p0_c); w.write_vec_xd(H.reg_pt_c);
      w.write_f32(H.tang_scale); w.write_f32(H.d_ref);
      w.write_mat_xf(H.W1); w.write_vec_xf(H.b1); w.write_mat_xf(H.W2); w.write_mat_xf(H.V_lin);
      w.write_vec_xf(H.log_s_cont); w.write_vec_xf(H.log_omega_cliff);
      w.write_vec_xf(H.log_gamma_te); w.write_vec_xf(H.log_nu_nom);
      w.write_f32(H.log_lambda0);
      w.write_mat_xf(H.Psi_lm); w.write_vec_xf(H.psi_lm_sq); w.write_mat_xf(H.tang_lm);
      w.write_pod_vec(H.lm_nom_slots); w.write_pod_vec(H.lm_nom_rho);
      w.write_mat_xd(H.lm_h); w.write_mat_xd(H.lm_g);
      w.write_mat_xd(H.lm_h_res); w.write_mat_xd(H.lm_g_res);
    }
    w.write_pod_vec(head_weights);
    w.write_bool(has_res_transport);
    w.write_f64(res_bw_scale);
    w.write_f64(res_reg_mult);
    w.write_i32(res_tang_dim);
    w.write_vec_xd(res_p0_c);
    w.write_pod_vec(res_head_weights);

    w.write_f64(temp_scale);
    w.write_bool(use_beta_cal);
    w.write_f64(cal_beta_a);
    w.write_f64(cal_beta_b);
    w.write_pod_vec(cal_bias);
    w.write_f64(se_c0);
    w.write_f64(se_c1);
    w.write_f64(min_se);
    w.write_f64(lm_density_scale);
    w.write_pod_vec(feat_importances);

    // GLT1 v6: Manifold residual transport & Genie-MST index
    w.write_bool(cfg.use_manifold_index);
    w.write_bool(has_manifold_res);
    if (has_manifold_res) {
      w.write_f64(manifold_res_bw_scale);
      w.write_f64(manifold_res_reg_mult);
      w.write_f64(manifold_res_barrier_gamma);
      w.write_f64(manifold_res_weight);
      w.write_i32(manifold_res_tang_dim);
      w.write_i32(manifold_res_top_k);
      w.write_vec_xd(manifold_res_p0_c);
      w.write_mat_xd(manifold_res_h);
      w.write_mat_xd(manifold_res_g);
      w.write_mat_xf(manifold_res_tang);
      const GLTHead& MH = manifold_res_head;
      w.write_i32(MH.head_id); w.write_i32(MH.r_tang); w.write_i32(MH.emb_dim);
      w.write_i32(MH.hid_dim); w.write_i32(MH.d_tot); w.write_i32(MH.top_k);
      w.write_pod_vec(MH.tang_chan_idx);
      w.write_f64(MH.base_lambda_0); w.write_f64(MH.bw_mult);
      w.write_f64(MH.tau_gate); w.write_f64(MH.reg_p0);
      w.write_f64(MH.reg_pt);
      w.write_vec_xd(MH.reg_p0_c); w.write_vec_xd(MH.reg_pt_c);
      w.write_f32(MH.tang_scale); w.write_f32(MH.d_ref);
      w.write_mat_xf(MH.W1); w.write_vec_xf(MH.b1); w.write_mat_xf(MH.W2); w.write_mat_xf(MH.V_lin);
      w.write_vec_xf(MH.log_s_cont); w.write_vec_xf(MH.log_omega_cliff);
      w.write_vec_xf(MH.log_gamma_te); w.write_vec_xf(MH.log_nu_nom);
      w.write_f32(MH.log_lambda0);
      manifold_res_index.serialize_to(w);
    }

    // GLT1 v7: complete GLTConfig round-trip fields
    w.write_i32(cfg.r_eval);
    w.write_i32(cfg.manifold_max_support);

    uint64_t sum64 = glt_detail::fnv1a_64(w.buf.data(), w.buf.size());
    w.write_u64(sum64);
    return w.buf;
  }

  static GeodesicTransport deserialize(const uint8_t* data, size_t len) {
    if (!data || len < 16u) throw std::runtime_error("GLT deserialization error: buffer too short");
    if (std::memcmp(data, glt_detail::kGLTSerMagic, 4) != 0) {
      throw std::runtime_error("GLT deserialization error: invalid magic header");
    }
    uint64_t expected_sum = 0;
    std::memcpy(&expected_sum, data + (len - sizeof(uint64_t)), sizeof(uint64_t));
    uint64_t actual_sum = glt_detail::fnv1a_64(data, len - sizeof(uint64_t));
    if (actual_sum != expected_sum) throw std::runtime_error("GLT deserialization error: checksum mismatch");

    glt_detail::BufReader r(data, len - sizeof(uint64_t));
    uint8_t magic[4];
    r.read_bytes(magic, 4);
    uint32_t ver = r.read_u32();
    if (ver != 3u && ver != 4u && ver != 5u && ver != 6u && ver != glt_detail::kGLTSerVersion) {
      throw std::runtime_error("GLT deserialization error: unsupported version");
    }

    GeodesicTransport m;
    uint8_t tcode = r.read_u8();
    if (tcode > 2u) throw std::runtime_error("GLT deserialization error: invalid TaskType");
    m.cfg.task = static_cast<TaskType>(tcode);
    m.cfg.num_classes = r.read_i32();
    m.cfg.n_threads = r.read_i32();
    m.cfg.seed = r.read_i32();
    m.cfg.use_ts_refinement = r.read_bool();
    m.cfg.preset = r.read_i32();
    m.cfg.k_folds = r.read_i32();
    m.cfg.time_limit_sec = r.read_f64();
    m.cfg.surrogate_mode = r.read_bool();
    m.cfg.n_landmarks = r.read_i32();
    m.cfg.top_k = r.read_i32();
    m.cfg.tangent_dim = r.read_i32();
    m.cfg.emb_dim = r.read_i32();
    m.cfg.hidden_dim = r.read_i32();
    m.cfg.max_steps = r.read_i32();
    m.cfg.metric_lr = r.read_f64();
    m.cfg.weight_decay = r.read_f64();
    m.cfg.lambda_0 = r.read_f64();
    m.cfg.bw_mult = r.read_f64();
    m.cfg.max_cliffs = r.read_i32();
    m.cfg.n_heads = r.read_i32();
    r.read_pod_vec(m.cfg.cat_cols);

    m.n_features = r.read_i32();
    m.out_dim = r.read_i32();
    m.stopped_early_by_time_limit = r.read_bool();

    m.grid_spec.n_cols = r.read_i32();
    m.grid_spec.max_bins = r.read_i32();
    m.grid_spec.soft_clip_bound = r.read_f64();
    size_t n_gcols = r.read_checked_count(sizeof(double) * 4);
    m.grid_spec.cols.resize(n_gcols);
    for (size_t j = 0; j < n_gcols; ++j) {
      ColumnSummary& cs = m.grid_spec.cols[j];
      cs.finite_mean = r.read_f64(); cs.finite_sd = r.read_f64();
      cs.median = r.read_f64(); cs.iqr_scale = r.read_f64();
      cs.center = r.read_f64(); cs.inv_scale = r.read_f64();
      cs.missing_frac = r.read_f64(); cs.has_missing = r.read_bool(); cs.is_constant = r.read_bool();
      cs.n_bins = r.read_i32(); cs.n_unique = r.read_i32();
      cs.is_discrete = r.read_bool(); cs.is_categorical = r.read_bool(); cs.is_hi_card_int = r.read_bool();
      cs.hi_card_idx = r.read_i32(); r.read_pod_vec(cs.hi_card_keys); r.read_pod_vec(cs.edges);
      cs.use_skew_warp = r.read_bool(); cs.warp_center = r.read_f64(); cs.warp_inv_scale = r.read_f64();
    }
    r.read_pod_vec(m.grid_spec.missing_cols);
    r.read_pod_vec(m.grid_spec.hi_card_cols);
    r.read_pod_vec(m.grid_spec.explicit_cat_mask);

    m.disc_te.n_te_cols = r.read_i32(); m.disc_te.n_channels = r.read_i32();
    r.read_pod_vec(m.disc_te.source_cols); r.read_pod_vec(m.disc_te.hi_card_slot_idx);
    r.read_pod_vec(m.disc_te.num_slots);
    size_t n_sl = r.read_checked_count(sizeof(uint64_t));
    m.disc_te.slot_lookup.resize(n_sl);
    for (size_t i = 0; i < n_sl; ++i) r.read_pod_vec(m.disc_te.slot_lookup[i]);
    r.read_vec_xd(m.disc_te.te_mean); r.read_vec_xd(m.disc_te.te_inv_std);
    m.disc_te.n_1d_cols = r.read_i32(); m.disc_te.n_pair_cols = r.read_i32();
    r.read_pod_vec(m.disc_te.is_freq_col);
    r.read_pod_vec(m.disc_te.pair_col_a); r.read_pod_vec(m.disc_te.pair_col_b);
    r.read_pod_vec(m.disc_te.pair_hi_a); r.read_pod_vec(m.disc_te.pair_hi_b);
    r.read_pod_vec(m.disc_te.pair_nb_a); r.read_pod_vec(m.disc_te.pair_nb_b);
    size_t n_pk = r.read_checked_count(sizeof(uint64_t));
    m.disc_te.pair_keys.resize(n_pk);
    for (size_t i = 0; i < n_pk; ++i) r.read_pod_vec(m.disc_te.pair_keys[i]);
    size_t n_pl = r.read_checked_count(sizeof(uint64_t));
    m.disc_te.pair_lookup.resize(n_pl);
    for (size_t i = 0; i < n_pl; ++i) r.read_pod_vec(m.disc_te.pair_lookup[i]);
    m.disc_te.clear_train_cache();

    m.y_mean = r.read_f64(); m.y_std = r.read_f64();
    r.read_pod_vec(m.prior_logits);

    m.P_cont = r.read_i32(); m.D_te = r.read_i32(); m.D_in = r.read_i32();
    r.read_pod_vec(m.chan_source_col);
    r.read_pod_vec(m.chan_is_qnorm);
    r.read_pod_vec(m.chan_is_miss);
    r.read_pod_vec(m.chan_miss_idx);
    r.read_pod_vec(m.chan_nbins);
    r.read_vec_xd(m.chan_mean);
    r.read_vec_xd(m.chan_inv_std);
    r.read_vec_xd(m.eb_gate);

    size_t n_cl = r.read_checked_count(sizeof(int32_t) * 2);
    m.cliffs.resize(n_cl);
    for (size_t i = 0; i < n_cl; ++i) {
      CliffSplit& c = m.cliffs[i];
      c.col = r.read_i32(); c.bin = r.read_u8(); c.is_cat = r.read_bool();
      c.miss_left = r.read_bool(); c.threshold_z = r.read_f32();
      c.cat_mask = r.read_u64(); c.oof_gain = r.read_f64();
    }
    size_t n_nom = r.read_checked_count(sizeof(int32_t) * 3);
    m.nom_chans.resize(n_nom);
    for (size_t i = 0; i < n_nom; ++i) {
      NominalCatChannel& nc = m.nom_chans[i];
      nc.col = r.read_i32(); nc.hi_idx = r.read_i32(); nc.n_slots = r.read_i32();
      r.read_pod_vec(nc.reliability);
    }

    r.read_pod_vec(m.macro_spline_cols);
    r.read_pod_vec(m.macro_pair_a);
    r.read_pod_vec(m.macro_pair_b);
    r.read_mat_xd(m.W_macro);

    size_t n_hd = r.read_checked_count(sizeof(int32_t) * 6);
    m.heads.resize(n_hd);
    for (size_t hi = 0; hi < n_hd; ++hi) {
      GLTHead& H = m.heads[hi];
      H.head_id = r.read_i32(); H.r_tang = r.read_i32(); H.emb_dim = r.read_i32();
      H.hid_dim = r.read_i32(); H.d_tot = r.read_i32(); H.top_k = r.read_i32();
      r.read_pod_vec(H.tang_chan_idx);
      H.base_lambda_0 = r.read_f64(); H.bw_mult = r.read_f64();
      H.tau_gate = r.read_f64(); H.reg_p0 = r.read_f64();
      H.reg_pt = r.read_f64();
      if (ver >= 4u) {
        r.read_vec_xd(H.reg_p0_c);
        r.read_vec_xd(H.reg_pt_c);
      }
      H.tang_scale = r.read_f32(); H.d_ref = r.read_f32();
      r.read_mat_xf(H.W1); r.read_vec_xf(H.b1); r.read_mat_xf(H.W2); r.read_mat_xf(H.V_lin);
      r.read_vec_xf(H.log_s_cont); r.read_vec_xf(H.log_omega_cliff);
      r.read_vec_xf(H.log_gamma_te); r.read_vec_xf(H.log_nu_nom);
      H.log_lambda0 = r.read_f32();
      r.read_mat_xf(H.Psi_lm); r.read_vec_xf(H.psi_lm_sq); r.read_mat_xf(H.tang_lm);
      r.read_pod_vec(H.lm_nom_slots); r.read_pod_vec(H.lm_nom_rho);
      if (ver >= 4u) {
        r.read_mat_xd(H.lm_h);
      } else {
        Eigen::VectorXd vh;
        r.read_vec_xd(vh);
        H.lm_h = vh;
      }
      r.read_mat_xd(H.lm_g);
      if (ver >= 5u) {
        r.read_mat_xd(H.lm_h_res);
        r.read_mat_xd(H.lm_g_res);
      }
    }
    r.read_pod_vec(m.head_weights);
    if (ver >= 5u) {
      m.has_res_transport = r.read_bool();
      m.res_bw_scale = r.read_f64();
      m.res_reg_mult = r.read_f64();
      m.res_tang_dim = r.read_i32();
      r.read_vec_xd(m.res_p0_c);
      r.read_pod_vec(m.res_head_weights);
    }

    m.temp_scale = r.read_f64();
    m.use_beta_cal = r.read_bool();
    m.cal_beta_a = r.read_f64();
    m.cal_beta_b = r.read_f64();
    r.read_pod_vec(m.cal_bias);
    m.se_c0 = r.read_f64();
    m.se_c1 = r.read_f64();
    m.min_se = r.read_f64();
    m.lm_density_scale = r.read_f64();
    r.read_pod_vec(m.feat_importances);

    if (ver >= 6u) {
      m.cfg.use_manifold_index = r.read_bool();
      m.has_manifold_res = r.read_bool();
      if (m.has_manifold_res) {
        m.manifold_res_bw_scale = r.read_f64();
        m.manifold_res_reg_mult = r.read_f64();
        m.manifold_res_barrier_gamma = r.read_f64();
        m.manifold_res_weight = r.read_f64();
        m.manifold_res_tang_dim = r.read_i32();
        m.manifold_res_top_k = r.read_i32();
        r.read_vec_xd(m.manifold_res_p0_c);
        r.read_mat_xd(m.manifold_res_h);
        r.read_mat_xd(m.manifold_res_g);
        r.read_mat_xf(m.manifold_res_tang);
        GLTHead& MH = m.manifold_res_head;
        MH.head_id = r.read_i32(); MH.r_tang = r.read_i32(); MH.emb_dim = r.read_i32();
        MH.hid_dim = r.read_i32(); MH.d_tot = r.read_i32(); MH.top_k = r.read_i32();
        r.read_pod_vec(MH.tang_chan_idx);
        MH.base_lambda_0 = r.read_f64(); MH.bw_mult = r.read_f64();
        MH.tau_gate = r.read_f64(); MH.reg_p0 = r.read_f64();
        MH.reg_pt = r.read_f64();
        r.read_vec_xd(MH.reg_p0_c); r.read_vec_xd(MH.reg_pt_c);
        MH.tang_scale = r.read_f32(); MH.d_ref = r.read_f32();
        r.read_mat_xf(MH.W1); r.read_vec_xf(MH.b1); r.read_mat_xf(MH.W2); r.read_mat_xf(MH.V_lin);
        r.read_vec_xf(MH.log_s_cont); r.read_vec_xf(MH.log_omega_cliff);
        r.read_vec_xf(MH.log_gamma_te); r.read_vec_xf(MH.log_nu_nom);
        MH.log_lambda0 = r.read_f32();
        m.manifold_res_index.deserialize_from(r);
      }
    } else {
      m.cfg.use_manifold_index = false;
      m.has_manifold_res = false;
    }
    if (ver >= 7u) {
      m.cfg.r_eval = r.read_i32();
      m.cfg.manifold_max_support = r.read_i32();
    }

    if (r.pos() != r.end()) throw std::runtime_error("GLT deserialization error: trailing bytes");
    m.is_fitted = true;
    return m;
  }

private:
  static std::string fmt2(double v) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.2f", v);
    return std::string(buf);
  }

  static double median_vec(const Eigen::VectorXd& v) {
    if (v.size() == 0) return 0.0;
    std::vector<double> tmp(v.data(), v.data() + v.size());
    size_t mid = tmp.size() / 2;
    std::nth_element(tmp.begin(), tmp.begin() + mid, tmp.end());
    return tmp[mid];
  }

  Eigen::MatrixXd predict_manifold_res_delta_from_u(
      const Eigen::MatrixXf& U_test,
      const Eigen::MatrixXf& test_cliffs,
      const std::vector<uint8_t>& test_cliff_miss,
      const std::vector<uint16_t>& test_nom_s,
      const std::vector<float>& test_nom_r) const {
    const int n_q = static_cast<int>(U_test.rows());
    Eigen::MatrixXd out = Eigen::MatrixXd::Zero(n_q, out_dim);
    if (!has_manifold_res || !manifold_res_index.active || n_q <= 0 || manifold_res_index.n_rows <= 0) {
      return out;
    }
    Eigen::MatrixXf Psi_q;
    Eigen::VectorXf psi_q_sq;
    compute_psi_for_head(manifold_res_head, U_test, test_cliffs, test_cliff_miss, Psi_q, psi_q_sq);

    Eigen::MatrixXf T_q;
    const bool use_t = (manifold_res_tang_dim > 0 && manifold_res_tang.rows() == manifold_res_index.n_rows &&
                        manifold_res_tang.cols() >= manifold_res_tang_dim &&
                        static_cast<int>(manifold_res_head.tang_chan_idx.size()) >= manifold_res_tang_dim);
    if (use_t) {
      T_q.resize(n_q, manifold_res_tang_dim);
      for (int t = 0; t < manifold_res_tang_dim; ++t) {
        const float* sp = U_test.col(manifold_res_head.tang_chan_idx[t]).data();
        float* dp = T_q.col(t).data();
        for (int i = 0; i < n_q; ++i) dp[i] = manifold_res_head.tang_scale * math::soft_clip_f(sp[i], 4.5f);
      }
    }

    const int d = manifold_res_index.space.d_cont;
    const int c_nom = manifold_res_index.space.c_nom;
    const int k_top = std::clamp(manifold_res_top_k, 4, manifold_res_index.n_rows);
    const int ef = std::max(48, k_top * 2);
    const double lam0 = std::exp(static_cast<double>(manifold_res_head.log_lambda0));
    const double d_ref_val = std::max(0.0, static_cast<double>(manifold_res_head.d_ref));
    const manifold::GenieMST* mst_ptr = (manifold_res_barrier_gamma > 1e-9 &&
                                         manifold_res_index.consensus_mst.lca_log > 0)
                                            ? &manifold_res_index.consensus_mst
                                            : nullptr;

#ifdef _OPENMP
#pragma omp parallel if (!math::is_omp_disabled() && n_q >= 32)
#endif
    {
      manifold::DeterministicNNDescent::QueryScratch sc;
      std::vector<float> qrow(d, 0.0f);
      std::vector<manifold::DistId> nbrs;
      std::vector<std::pair<float, int>> top_heap;
      std::vector<double> wk_buf(k_top, 0.0);
      std::vector<double> delta_row(out_dim, 0.0);

#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
      for (int i = 0; i < n_q; ++i) {
        for (int j = 0; j < d; ++j) qrow[j] = (j < Psi_q.cols()) ? Psi_q(i, j) : 0.0f;
        const uint16_t* qs = (c_nom > 0 && test_nom_s.size() >= static_cast<size_t>(n_q) * c_nom)
                                 ? (test_nom_s.data() + static_cast<size_t>(i) * c_nom)
                                 : nullptr;
        const float* qr = (c_nom > 0 && test_nom_r.size() >= static_cast<size_t>(n_q) * c_nom)
                              ? (test_nom_r.data() + static_cast<size_t>(i) * c_nom)
                              : nullptr;
        manifold_res_index.nn.query_knn(manifold_res_index.space, qrow.data(), qs, qr,
                                        k_top, ef, sc, nbrs, -1, nullptr, nullptr, -1);
        const int K = static_cast<int>(nbrs.size());
        if (K <= 0) continue;
        top_heap.resize(K);
        for (int k = 0; k < K; ++k) top_heap[k] = {nbrs[k].dist, nbrs[k].id};
        compute_res_delta_from_top_heap(
            cfg.task, out_dim, lam0, d_ref_val,
            top_heap, K, manifold_res_h, manifold_res_g,
            manifold_res_bw_scale, manifold_res_reg_mult,
            &manifold_res_p0_c, manifold_res_head,
            use_t ? &manifold_res_tang : nullptr, use_t ? &T_q : nullptr, i,
            use_t ? manifold_res_tang_dim : 0,
            wk_buf.data(), delta_row.data(),
            manifold_res_barrier_gamma, mst_ptr, manifold_res_index.median_barrier);
        for (int co = 0; co < out_dim; ++co) out(i, co) = delta_row[co];
      }
    }
    return out;
  }

  template <typename TimeFn>
  bool fit_manifold_res_stage(const std::vector<GLTHead>& fold_heads,
                              const Eigen::MatrixXf& U_all,
                              const Eigen::MatrixXf& all_cliff_vals,
                              const std::vector<uint8_t>& all_cliff_miss,
                              const std::vector<uint16_t>& all_nom_slots,
                              const std::vector<float>& all_nom_rho,
                              const Eigen::MatrixXd& base_eta_work,
                              const double* y_clean_ptr,
                              const double* y_norm_ptr,
                              const double* sw,
                              const std::vector<int>& fold_of,
                              int K_cv,
                              int K_act,
                              double t_min,
                              double& best_loss_inout,
                              Eigen::MatrixXd& out_oof_delta,
                              manifold::ConsensusGenieManifold* out_built_manifold,
                              TimeFn&& time_expired) {
    const int n_train = static_cast<int>(U_all.rows());
    const int C_nom = static_cast<int>(nom_chans.size());
    if (n_train < 200 || K_act < 2 ||
        static_cast<int>(fold_heads.size()) < K_act || fold_heads[0].d_tot <= 0 || time_expired()) {
      return false;
    }

    Eigen::MatrixXd m_curv, m_grad;
    Eigen::VectorXd m_h_bar;
    compute_working_targets(base_eta_work, y_clean_ptr, y_norm_ptr, sw, m_curv, m_grad, m_h_bar);
    if (K_act < K_cv) {
      for (int i = 0; i < n_train; ++i) {
        if (fold_of[i] >= K_act) {
          m_curv.row(i).setZero();
          m_grad.row(i).setZero();
        }
      }
    }

    std::vector<int> ev_rows;
    ev_rows.reserve(n_train);
    std::vector<int> row_to_ev(n_train, -1);
    for (int i = 0; i < n_train; ++i) {
      if (fold_of[i] < K_act) {
        row_to_ev[i] = static_cast<int>(ev_rows.size());
        ev_rows.push_back(i);
      }
    }
    const int n_ev = static_cast<int>(ev_rows.size());
    if (n_ev < 32) return false;

    const int curv_cols = static_cast<int>(m_curv.cols());
    std::vector<uint8_t> valid_mask(n_train, 0u);
    for (int j = 0; j < n_train; ++j) {
      double mx = (curv_cols == 1) ? m_curv(j, 0) : m_curv.row(j).maxCoeff();
      valid_mask[j] = (mx > 1e-12) ? 1u : 0u;
    }

    // Deterministic fold- & target-stratified support subsampling when n_train > max_sup
    const int max_sup = (cfg.manifold_max_support > 0) ? std::max(64, cfg.manifold_max_support) : 16384;
    const bool subsampled = (n_train > max_sup);
    std::vector<int> sub_idx;
    std::vector<int> sub_folds;
    std::vector<uint8_t> sub_valid_mask;
    Eigen::MatrixXd m_curv_sub, m_grad_sub;
    std::vector<uint16_t> sub_nom_slots;
    std::vector<float> sub_nom_rho;
    int n_sup = n_train;
    if (subsampled) {
      sub_idx = manifold::make_stratified_support_indices(
          n_train, max_sup, fold_of, K_cv, y_clean_ptr, cfg.task, out_dim,
          static_cast<uint64_t>(cfg.seed + 6131));
      n_sup = static_cast<int>(sub_idx.size());
      sub_folds.resize(n_sup);
      sub_valid_mask.resize(n_sup);
      m_curv_sub.resize(n_sup, curv_cols);
      m_grad_sub.resize(n_sup, out_dim);
      for (int si = 0; si < n_sup; ++si) {
        int r = sub_idx[si];
        sub_folds[si] = fold_of[r];
        sub_valid_mask[si] = valid_mask[r];
        m_curv_sub.row(si) = m_curv.row(r);
        m_grad_sub.row(si) = m_grad.row(r);
      }
      if (C_nom > 0 && !all_nom_slots.empty() && !all_nom_rho.empty()) {
        sub_nom_slots.resize(static_cast<size_t>(n_sup) * C_nom);
        sub_nom_rho.resize(static_cast<size_t>(n_sup) * C_nom);
        for (int si = 0; si < n_sup; ++si) {
          int r = sub_idx[si];
          std::memcpy(sub_nom_slots.data() + static_cast<size_t>(si) * C_nom,
                      all_nom_slots.data() + static_cast<size_t>(r) * C_nom,
                      static_cast<size_t>(C_nom) * sizeof(uint16_t));
          std::memcpy(sub_nom_rho.data() + static_cast<size_t>(si) * C_nom,
                      all_nom_rho.data() + static_cast<size_t>(r) * C_nom,
                      static_cast<size_t>(C_nom) * sizeof(float));
        }
      }
    }
    const std::vector<int>* sup_folds_ptr = subsampled ? &sub_folds : &fold_of;
    const std::vector<uint8_t>* sup_valid_ptr = subsampled ? &sub_valid_mask : &valid_mask;
    const Eigen::MatrixXd& sup_curv = subsampled ? m_curv_sub : m_curv;
    const Eigen::MatrixXd& sup_grad = subsampled ? m_grad_sub : m_grad;
    const uint16_t* sup_nom_s_ptr = (C_nom > 0 && !all_nom_slots.empty())
                                        ? (subsampled ? sub_nom_slots.data() : all_nom_slots.data())
                                        : nullptr;
    const float* sup_nom_r_ptr = (C_nom > 0 && !all_nom_rho.empty())
                                     ? (subsampled ? sub_nom_rho.data() : all_nom_rho.data())
                                     : nullptr;

    const GLTHead& H_ref0 = fold_heads[0];
    const int k_top = std::clamp(H_ref0.top_k, 16, std::min(48, std::max(16, n_sup / 4)));
    const int ef = std::max(48, k_top * 2);
    const int k_graph = (n_sup >= 4000) ? 16 : 14;

    const double hbar_mean = m_h_bar.mean();
    Eigen::VectorXd p0_vec(out_dim);
    if (cfg.task == TaskType::Multiclass && m_h_bar.size() == out_dim) {
      p0_vec = (0.03 * m_h_bar.cwiseMax(0.35 * hbar_mean)).cwiseMax(1e-5);
    } else {
      p0_vec.setConstant(std::max(1e-5, 0.03 * hbar_mean));
    }

    int min_r_tang = H_ref0.r_tang;
    int min_tchan = static_cast<int>(H_ref0.tang_chan_idx.size());
    for (int f = 1; f < K_act; ++f) {
      min_r_tang = std::min(min_r_tang, fold_heads[f].r_tang);
      min_tchan = std::min(min_tchan, static_cast<int>(fold_heads[f].tang_chan_idx.size()));
    }
    const int rt_use = (n_ev >= 400 && min_r_tang > 0 && out_dim <= 8)
                           ? std::min({min_r_tang, min_tchan, 3})
                           : 0;

    struct CandSpec { double bw; double reg; double bar_g; int rt; };
    std::vector<CandSpec> cands;
    for (double bw : {1.0, 0.45}) {
      for (double rg : {2.0, 8.0}) {
        for (double bg : {0.0, 0.50, 1.25}) {
          cands.push_back(CandSpec{bw, rg, bg, 0});
        }
      }
    }
    if (rt_use > 0) {
      for (double bg : {0.0, 0.60}) {
        cands.push_back(CandSpec{0.75, 4.0, bg, rt_use});
      }
    }
    const int n_cands = static_cast<int>(cands.size());
    std::vector<Eigen::MatrixXd> cand_deltas(n_cands, Eigen::MatrixXd::Zero(n_ev, out_dim));

    // Strictly leak-free per-fold OOF evaluation: each fold f uses fold_heads[f] (trained ONLY on fold != f)
    manifold::ConsensusGenieManifold mf_fold0;
    for (int f = 0; f < K_act; ++f) {
      if (time_expired()) return false;
      std::vector<int> f_ev_rows;
      for (int qi = 0; qi < n_ev; ++qi) {
        if (fold_of[ev_rows[qi]] == f) f_ev_rows.push_back(ev_rows[qi]);
      }
      if (f_ev_rows.empty()) continue;

      const GLTHead& H_f = fold_heads[f];
      if (H_f.d_tot <= 0) return false;

      Eigen::MatrixXf Psi_f;
      Eigen::VectorXf psi_f_sq;
      compute_psi_for_head(H_f, U_all, all_cliff_vals, all_cliff_miss, Psi_f, psi_f_sq);

      Eigen::MatrixXf Psi_f_sub;
      const Eigen::MatrixXf* Psi_idx_ptr = &Psi_f;
      if (subsampled) {
        const int d_psi = static_cast<int>(Psi_f.cols());
        Psi_f_sub.resize(n_sup, d_psi);
        for (int j = 0; j < d_psi; ++j) {
          const float* src_col = Psi_f.col(j).data();
          float* dst_col = Psi_f_sub.col(j).data();
          for (int si = 0; si < n_sup; ++si) dst_col[si] = src_col[sub_idx[si]];
        }
        Psi_idx_ptr = &Psi_f_sub;
      }

      std::vector<float> nu_nom_v(C_nom, 0.0f);
      for (int c = 0; c < C_nom; ++c) {
        nu_nom_v[c] = (c < H_f.log_nu_nom.size()) ? std::exp(H_f.log_nu_nom(c)) : 0.0f;
      }

      manifold::ConsensusGenieManifold mf_f;
      mf_f.build(*Psi_idx_ptr, k_graph, static_cast<uint64_t>(cfg.seed + 6131 + f * 97),
                 sup_folds_ptr, std::min(5, K_cv), 0.45f,
                 C_nom,
                 sup_nom_s_ptr,
                 sup_nom_r_ptr,
                 (C_nom > 0) ? nu_nom_v.data() : nullptr,
                 true);
      if (!mf_f.active || time_expired()) return false;

      Eigen::MatrixXf T_f, T_f_sub;
      if (rt_use > 0) {
        T_f.resize(n_train, rt_use);
        for (int t = 0; t < rt_use; ++t) {
          const float* sp = U_all.col(H_f.tang_chan_idx[t]).data();
          float* dp = T_f.col(t).data();
          for (int i = 0; i < n_train; ++i) dp[i] = H_f.tang_scale * math::soft_clip_f(sp[i], 4.5f);
        }
        if (subsampled) {
          T_f_sub.resize(n_sup, rt_use);
          for (int t = 0; t < rt_use; ++t) {
            const float* sp = T_f.col(t).data();
            float* dp = T_f_sub.col(t).data();
            for (int si = 0; si < n_sup; ++si) dp[si] = sp[sub_idx[si]];
          }
        }
      }
      const Eigen::MatrixXf* T_sup_ptr = (rt_use > 0) ? (subsampled ? &T_f_sub : &T_f) : nullptr;

      const int nf_ev = static_cast<int>(f_ev_rows.size());
      const int d_psi_f = mf_f.space.d_cont;
      const double lam0 = std::exp(static_cast<double>(H_f.log_lambda0));
      const double d_ref_val = std::max(0.0, static_cast<double>(H_f.d_ref));
      const manifold::GenieMST* mst_ptr = (mf_f.consensus_mst.lca_log > 0) ? &mf_f.consensus_mst : nullptr;

#ifdef _OPENMP
#pragma omp parallel if (!math::is_omp_disabled() && nf_ev >= 32)
#endif
      {
        manifold::DeterministicNNDescent::QueryScratch sc;
        std::vector<float> qrow(subsampled ? d_psi_f : 0, 0.0f);
        std::vector<manifold::DistId> nbrs;
        std::vector<std::pair<float, int>> heap;
        std::vector<double> wk_buf(k_top, 0.0);
        std::vector<double> d_row(out_dim, 0.0);
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (int fi = 0; fi < nf_ev; ++fi) {
          const int r = f_ev_rows[fi];
          const int qi = row_to_ev[r];
          const float* qx = nullptr;
          const uint16_t* qs = nullptr;
          const float* qr = nullptr;
          if (!subsampled) {
            qx = mf_f.space.row_ptr(r);
            qs = mf_f.space.nom_slot_ptr(r);
            qr = mf_f.space.nom_rho_ptr(r);
          } else {
            for (int j = 0; j < d_psi_f; ++j) {
              float v = (j < Psi_f.cols()) ? Psi_f(r, j) : 0.0f;
              qrow[j] = std::isfinite(v) ? v : 0.0f;
            }
            qx = qrow.data();
            qs = (C_nom > 0 && !all_nom_slots.empty()) ? (all_nom_slots.data() + static_cast<size_t>(r) * C_nom) : nullptr;
            qr = (C_nom > 0 && !all_nom_rho.empty()) ? (all_nom_rho.data() + static_cast<size_t>(r) * C_nom) : nullptr;
          }
          mf_f.nn.query_knn(mf_f.space, qx, qs, qr, k_top, ef, sc, nbrs,
                            f, sup_folds_ptr->data(), sup_valid_ptr->data(), subsampled ? -1 : r);
          const int K = static_cast<int>(nbrs.size());
          if (K <= 0) continue;
          heap.resize(K);
          for (int t = 0; t < K; ++t) heap[t] = {nbrs[t].dist, nbrs[t].id};
          for (int ci = 0; ci < n_cands; ++ci) {
            const auto& cs = cands[ci];
            compute_res_delta_from_top_heap(
                cfg.task, out_dim, lam0, d_ref_val,
                heap, K, sup_curv, sup_grad,
                cs.bw, cs.reg, &p0_vec, H_f,
                (cs.rt > 0) ? T_sup_ptr : nullptr, (cs.rt > 0) ? &T_f : nullptr, r, cs.rt,
                wk_buf.data(), d_row.data(),
                cs.bar_g, (cs.bar_g > 1e-9) ? mst_ptr : nullptr, mf_f.median_barrier);
            for (int co = 0; co < out_dim; ++co) cand_deltas[ci](qi, co) = d_row[co];
          }
        }
      }

      if (f == 0) {
        mf_fold0 = std::move(mf_f);
        // Fast Fold-0 UCB short-circuit on subsampled large tables to skip folds 1..4 when unpromising
        if (subsampled && nf_ev >= 64 && K_act > 1) {
          Eigen::MatrixXd base_f0(nf_ev, out_dim);
          std::vector<double> y_f0(nf_ev), sw_f0;
          if (sw) sw_f0.resize(nf_ev);
          for (int fi = 0; fi < nf_ev; ++fi) {
            int r = f_ev_rows[fi];
            base_f0.row(fi) = base_eta_work.row(r);
            y_f0[fi] = (cfg.task == TaskType::Regression) ? y_norm_ptr[r] : y_clean_ptr[r];
            if (sw) sw_f0[fi] = sw[r];
          }
          const double* sw_f0p = sw ? sw_f0.data() : nullptr;
          const bool use_ts_f0 = (cfg.use_ts_refinement && cfg.task != TaskType::Regression);
          math::TSRefContext ts_ctx_f0;
          double base_beta_f0 = 1.0;
          if (use_ts_f0) {
            ts_ctx_f0.init(cfg.task, nf_ev, out_dim, y_f0.data(), 1.0, sw_f0p);
            math::compute_ts_refinement(cfg.task, nf_ev, out_dim, base_f0.data(), y_f0.data(),
                                        1.0, &base_beta_f0, &ts_ctx_f0, nullptr, nullptr, sw_f0p);
          }
          double best_ucb_f0 = -std::numeric_limits<double>::infinity();
          Eigen::MatrixXd cand_f0(nf_ev, out_dim);
          constexpr double f0_alphas[3] = {0.30, 0.60, 1.00};
          for (int ci = 0; ci < n_cands; ++ci) {
            for (double a : f0_alphas) {
              for (int fi = 0; fi < nf_ev; ++fi) {
                int qi = row_to_ev[f_ev_rows[fi]];
                cand_f0.row(fi) = base_f0.row(fi) + a * cand_deltas[ci].row(qi);
              }
              double cand_beta_f0 = 1.0;
              if (use_ts_f0) {
                math::compute_ts_refinement(cfg.task, nf_ev, out_dim, cand_f0.data(), y_f0.data(),
                                            1.0, &cand_beta_f0, &ts_ctx_f0, nullptr, nullptr, sw_f0p);
              }
              math::PairedOOFResult pr0 = math::eval_paired_oof_improvement(
                  cfg.task, nf_ev, out_dim, base_f0.data(), cand_f0.data(), y_f0.data(),
                  base_beta_f0, cand_beta_f0, sw_f0p);
              if (std::isfinite(pr0.mean_d) && std::isfinite(pr0.se)) {
                best_ucb_f0 = std::max(best_ucb_f0, pr0.mean_d + 1.50 * pr0.se);
              }
            }
          }
          if (std::isfinite(best_ucb_f0) && best_ucb_f0 <= 0.0) {
            if (out_built_manifold && mf_fold0.active) *out_built_manifold = std::move(mf_fold0);
            if (cfg.verbose >= 2) {
              math::log_line(cfg.log_fn,
                             "      [GLT ManifoldRes] Fold-0 UCB=%.2e <= 0 (N=%d, idx=%d) -> skipping remaining folds\n",
                             best_ucb_f0, n_train, n_sup);
            }
            return false;
          }
        }
      }
    }

    const bool use_ts_m = (cfg.use_ts_refinement && cfg.task != TaskType::Regression);
    Eigen::MatrixXd base_ev(n_ev, out_dim);
    std::vector<double> y_ev(n_ev), sw_ev;
    if (sw) sw_ev.resize(n_ev);
    for (int qi = 0; qi < n_ev; ++qi) {
      int r = ev_rows[qi];
      base_ev.row(qi) = base_eta_work.row(r);
      y_ev[qi] = (cfg.task == TaskType::Regression) ? y_norm_ptr[r] : y_clean_ptr[r];
      if (sw) sw_ev[qi] = sw[r];
    }
    const double* sw_evp = sw ? sw_ev.data() : nullptr;
    math::TSRefContext ts_ctx;
    if (use_ts_m) ts_ctx.init(cfg.task, n_ev, out_dim, y_ev.data(), 1.0, sw_evp);
    auto eval_loss = [&](const Eigen::MatrixXd& eta_ev, double& beta_o) -> double {
      beta_o = 1.0;
      if (use_ts_m) {
        return math::compute_ts_refinement(cfg.task, n_ev, out_dim, eta_ev.data(), y_ev.data(),
                                           1.0, &beta_o, &ts_ctx, nullptr, nullptr, sw_evp);
      }
      return math::compute_task_loss_from_eta(cfg.task, n_ev, out_dim, eta_ev.data(), y_ev.data(), sw_evp);
    };

    double base_beta = 1.0;
    double base_loss = eval_loss(base_ev, base_beta);
    double ref_best = std::min(base_loss, best_loss_inout);
    const double min_imp = std::max(1e-12, 1e-6 * std::abs(base_loss));

    int best_ci = -1;
    double best_alpha = 0.0;
    double best_l = ref_best;
    constexpr double a_grid[3] = {0.30, 0.60, 1.00};
    for (int ci = 0; ci < n_cands; ++ci) {
      for (double a : a_grid) {
        Eigen::MatrixXd cand_ev = base_ev + a * cand_deltas[ci];
        double cb = 1.0;
        double lc = eval_loss(cand_ev, cb);
        if (!std::isfinite(lc) || lc >= best_l - min_imp) continue;
        math::PairedOOFResult pr = math::eval_paired_oof_improvement(
            cfg.task, n_ev, out_dim, base_ev.data(), cand_ev.data(), y_ev.data(),
            base_beta, cb, sw_evp);
        if (pr.mean_d > 0.0 && pr.t_stat > t_min) {
          best_l = lc;
          best_ci = ci;
          best_alpha = a;
        }
      }
    }

    if (best_ci < 0) {
      if (out_built_manifold && mf_fold0.active) *out_built_manifold = std::move(mf_fold0);
      return false;
    }

    best_loss_inout = best_l;
    has_manifold_res = true;
    manifold_res_bw_scale = cands[best_ci].bw;
    manifold_res_reg_mult = cands[best_ci].reg;
    manifold_res_barrier_gamma = cands[best_ci].bar_g;
    manifold_res_weight = best_alpha;
    manifold_res_tang_dim = cands[best_ci].rt;
    manifold_res_top_k = k_top;
    manifold_res_p0_c = p0_vec;
    manifold_res_h = subsampled ? std::move(m_curv_sub) : std::move(m_curv);
    manifold_res_g = subsampled ? std::move(m_grad_sub) : std::move(m_grad);
    if (manifold_res_tang_dim > 0) {
      manifold_res_tang.resize(n_sup, manifold_res_tang_dim);
      for (int t = 0; t < manifold_res_tang_dim; ++t) {
        const float* sp = U_all.col(H_ref0.tang_chan_idx[t]).data();
        float* dp = manifold_res_tang.col(t).data();
        if (subsampled) {
          for (int si = 0; si < n_sup; ++si) dp[si] = H_ref0.tang_scale * math::soft_clip_f(sp[sub_idx[si]], 4.5f);
        } else {
          for (int i = 0; i < n_train; ++i) dp[i] = H_ref0.tang_scale * math::soft_clip_f(sp[i], 4.5f);
        }
      }
    } else {
      manifold_res_tang.resize(0, 0);
    }
    manifold_res_head = H_ref0;
    strip_head_landmarks(manifold_res_head);

    if (out_built_manifold && mf_fold0.active) {
      *out_built_manifold = mf_fold0;
    }
    manifold_res_index = std::move(mf_fold0);

    out_oof_delta = Eigen::MatrixXd::Zero(n_train, out_dim);
    for (int qi = 0; qi < n_ev; ++qi) {
      out_oof_delta.row(ev_rows[qi]) = best_alpha * cand_deltas[best_ci].row(qi);
    }
    if (cfg.verbose >= 1) {
      math::log_line(cfg.log_fn,
                     "      [GLT ManifoldRes] Accepted N=%d (idx=%d, k=%d, bw=%.2f, reg=%.1f, bar=%.2f, rt=%d, alpha=%.2f)\n",
                     n_train, n_sup, k_top, manifold_res_bw_scale, manifold_res_reg_mult,
                     manifold_res_barrier_gamma, manifold_res_tang_dim, best_alpha);
    }
    return true;
  }

  Eigen::MatrixXd build_class_sketch(int n_cls) const {
    if (cfg.task != TaskType::Multiclass) return Eigen::MatrixXd::Identity(1, 1);
    const int n_ch = std::min(std::max(2, n_cls), 8);
    if (n_cls <= 8) return Eigen::MatrixXd::Identity(n_cls, n_ch);
    Eigen::MatrixXd P(n_cls, n_ch);
    for (int c = 0; c < n_cls; ++c) {
      for (int k = 0; k < n_ch; ++k) {
        uint64_t h = math::splitmix64((static_cast<uint64_t>(c) * 1315423911ULL) ^
                                      (static_cast<uint64_t>(k) * 2654435761ULL) ^
                                      static_cast<uint64_t>(cfg.seed + 4241));
        double u = (static_cast<double>(h & 0xFFFFFFULL) + 0.5) / 16777216.0;
        P(c, k) = math::norm_inv_cdf(std::clamp(u, 1e-5, 1.0 - 1e-5));
      }
    }
    for (int k = 0; k < n_ch; ++k) {
      P.col(k).array() -= P.col(k).mean();
      for (int j = 0; j < k; ++j) {
        double dot = P.col(j).dot(P.col(k));
        P.col(k).noalias() -= dot * P.col(j);
      }
      double nrm = P.col(k).norm();
      if (nrm > 1e-12) P.col(k) /= nrm;
    }
    return P;
  }

  void prepare_channels_and_nom(const DualFeatureGrid& gspec,
                                const EncodedGrid& grid,
                                int n_train, int d_cols,
                                const double* y_clean, const double* y_norm, const double* sw,
                                double tot_w, const std::vector<int>& fold_of, int K_cv,
                                bool fast_mode, bool best_mode,
                                Eigen::MatrixXd& class_sketch_out,
                                Eigen::MatrixXd& Y_ch_out,
                                double& orig_target_var_out,
                                Eigen::MatrixXf& U_all_out,
                                std::vector<int>& orth_chan_order_out,
                                std::vector<uint16_t>& all_nom_slots_out,
                                std::vector<float>& all_nom_rho_out,
                                const EncodedGrid* val_grid_ptr = nullptr) {
    disc_te.fit(gspec, grid, std::vector<double>(y_clean, y_clean + n_train),
                cfg.task, out_dim, &fold_of, std::min(K_cv, 5), sw, val_grid_ptr);
    D_te = disc_te.n_te_cols;
    Eigen::MatrixXf te_oof = disc_te.encode(grid, true);

    class_sketch_out = build_class_sketch(out_dim);
    const int n_ch = static_cast<int>(class_sketch_out.cols());
    Y_ch_out.resize(n_train, n_ch);
    if (cfg.task == TaskType::Multiclass) {
      for (int i = 0; i < n_train; ++i) {
        int cls = std::clamp(static_cast<int>(std::llround(y_clean[i])), 0, out_dim - 1);
        Y_ch_out.row(i) = class_sketch_out.row(cls);
      }
    } else {
      for (int i = 0; i < n_train; ++i) Y_ch_out(i, 0) = y_norm[i];
    }
    orig_target_var_out = 0.0;
    for (int ch = 0; ch < n_ch; ++ch) {
      double ch_m = 0.0;
      for (int i = 0; i < n_train; ++i) ch_m += (sw ? sw[i] : 1.0) * Y_ch_out(i, ch);
      ch_m /= std::max(1e-12, tot_w);
      for (int i = 0; i < n_train; ++i) {
        double d = Y_ch_out(i, ch) - ch_m;
        orig_target_var_out += (sw ? sw[i] : 1.0) * d * d;
      }
    }

    struct ChanCand {
      int src_col = 0;
      bool is_qnorm = false;
      bool is_miss = false;
      int miss_idx = -1;
      int n_bins = 1;
      double oof_r2 = 0.0;
      bool valid = false;
    };
    auto fill_qnorm_col = [&](int j, int n_bins, float* dst) {
      const uint8_t* bc = grid.bin_col(j);
      const float* fc = grid.fracs.col(j).data();
      const double inv_nb = 1.0 / (static_cast<double>(n_bins) + 1.0);
      for (int i = 0; i < n_train; ++i) {
        uint8_t b = bc[i];
        if (b == kMissingBin) {
          dst[i] = 0.0f;
        } else {
          double u = std::clamp((static_cast<double>(b) + static_cast<double>(fc[i]) + 0.5) * inv_nb, 1e-5, 1.0 - 1e-5);
          dst[i] = static_cast<float>(math::norm_inv_cdf(u));
        }
      }
    };

    std::vector<ChanCand> z_cands(d_cols), q_cands(d_cols);
    const bool par_ch = !math::is_omp_disabled() && (d_cols >= 4) && (n_train >= 256);
#ifdef _OPENMP
#pragma omp parallel if (par_ch)
#endif
    {
      std::vector<float> q_buf;
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
      for (int j = 0; j < d_cols; ++j) {
        const ColumnSummary& cs = gspec.cols[j];
        if (cs.is_constant) continue;
        if (cs.is_categorical && cs.n_unique >= 3) continue;

        const float* zc = grid.z_soft.col(j).data();
        double r2_z = glt_detail::oof_channel_r2(zc, n_train, Y_ch_out, fold_of, K_cv, sw);
        ChanCand cz;
        cz.src_col = j;
        cz.n_bins = cs.n_bins;
        cz.oof_r2 = r2_z;
        cz.valid = true;
        z_cands[j] = cz;

        if (!cs.is_categorical && cs.n_bins >= 12) {
          if (static_cast<int>(q_buf.size()) < n_train) q_buf.resize(n_train);
          fill_qnorm_col(j, cs.n_bins, q_buf.data());
          double r2_q = glt_detail::oof_channel_r2(q_buf.data(), n_train, Y_ch_out, fold_of, K_cv, sw);
          if (r2_q > 0.98 * r2_z + 0.5 / static_cast<double>(n_train)) {
            ChanCand cq;
            cq.src_col = j;
            cq.is_qnorm = true;
            cq.n_bins = cs.n_bins;
            cq.oof_r2 = r2_q;
            cq.valid = true;
            q_cands[j] = cq;
          }
        }
      }
    }

    const int n_miss_cand = std::min(grid.n_miss_cols, static_cast<int>(gspec.missing_cols.size()));
    std::vector<ChanCand> m_cands(n_miss_cand);
    const bool par_mc = !math::is_omp_disabled() && (n_miss_cand >= 4) && (n_train >= 256);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) if (par_mc)
#endif
    for (int m = 0; m < n_miss_cand; ++m) {
      const float* mc = grid.miss_ind.col(m).data();
      ChanCand cm;
      cm.src_col = gspec.missing_cols[m];
      cm.is_miss = true;
      cm.miss_idx = m;
      cm.oof_r2 = glt_detail::oof_channel_r2(mc, n_train, Y_ch_out, fold_of, K_cv, sw);
      cm.valid = true;
      m_cands[m] = cm;
    }

    std::vector<ChanCand> cands;
    cands.reserve(static_cast<size_t>(d_cols) * 2 + static_cast<size_t>(n_miss_cand));
    for (int j = 0; j < d_cols; ++j) {
      if (z_cands[j].valid) cands.push_back(z_cands[j]);
      if (q_cands[j].valid) cands.push_back(q_cands[j]);
    }
    for (int m = 0; m < n_miss_cand; ++m) {
      if (m_cands[m].valid) cands.push_back(m_cands[m]);
    }

    const int P_max = fast_mode ? 32 : (best_mode ? 64 : 48);
    if (static_cast<int>(cands.size()) > P_max) {
      std::sort(cands.begin(), cands.end(), [](const ChanCand& a, const ChanCand& b) {
        if (a.oof_r2 != b.oof_r2) return a.oof_r2 > b.oof_r2;
        if (a.src_col != b.src_col) return a.src_col < b.src_col;
        return a.is_qnorm < b.is_qnorm;
      });
      cands.resize(P_max);
    }

    P_cont = static_cast<int>(cands.size());
    D_in = P_cont + D_te;
    chan_source_col.resize(P_cont);
    chan_is_qnorm.resize(P_cont);
    chan_is_miss.resize(P_cont);
    chan_miss_idx.resize(P_cont);
    chan_nbins.resize(P_cont);
    chan_mean = Eigen::VectorXd::Zero(P_cont);
    chan_inv_std = Eigen::VectorXd::Ones(P_cont);
    eb_gate = Eigen::VectorXd::Ones(P_cont);

    U_all_out.resize(n_train, std::max(1, D_in));
    std::vector<double> chan_scores(D_in, 0.0);
    std::vector<float> tmp_col;
    for (int p = 0; p < P_cont; ++p) {
      const auto& c = cands[p];
      chan_source_col[p] = c.src_col;
      chan_is_qnorm[p] = c.is_qnorm ? 1u : 0u;
      chan_is_miss[p] = c.is_miss ? 1u : 0u;
      chan_miss_idx[p] = c.miss_idx;
      chan_nbins[p] = c.n_bins;

      const float* vals_ptr = nullptr;
      if (c.is_miss) {
        vals_ptr = grid.miss_ind.col(c.miss_idx).data();
      } else if (c.is_qnorm) {
        if (static_cast<int>(tmp_col.size()) < n_train) tmp_col.resize(n_train);
        fill_qnorm_col(c.src_col, c.n_bins, tmp_col.data());
        vals_ptr = tmp_col.data();
      } else {
        vals_ptr = grid.z_soft.col(c.src_col).data();
      }

      double s = 0.0;
      for (int i = 0; i < n_train; ++i) s += (sw ? sw[i] : 1.0) * static_cast<double>(vals_ptr[i]);
      double mu = s / std::max(1e-12, tot_w);
      double ss = 0.0;
      for (int i = 0; i < n_train; ++i) {
        double wi = sw ? sw[i] : 1.0;
        double d = static_cast<double>(vals_ptr[i]) - mu;
        ss += wi * d * d;
      }
      double sd = (n_train > 1 && tot_w > 1.0) ? std::sqrt(ss / std::max(1.0, tot_w - 1.0)) : 1.0;
      double inv_s = (std::isfinite(sd) && sd > 1e-6) ? (1.0 / sd) : 1.0;
      chan_mean(p) = mu;
      chan_inv_std(p) = inv_s;
      double n_r2 = std::max(0.0, static_cast<double>(n_train) * c.oof_r2 - 1.0);
      eb_gate(p) = std::sqrt(std::clamp(n_r2 / (static_cast<double>(n_train) * c.oof_r2 + 4.0), 0.12, 1.0));
      chan_scores[p] = c.oof_r2;

      float* dst = U_all_out.col(p).data();
      for (int i = 0; i < n_train; ++i) {
        dst[i] = math::soft_clip_f(static_cast<float>((static_cast<double>(vals_ptr[i]) - mu) * inv_s), 6.0f);
      }
    }
    if (D_te > 0 && te_oof.rows() == n_train && te_oof.cols() == D_te) {
      U_all_out.middleCols(P_cont, D_te) = te_oof;
      for (int t = 0; t < D_te; ++t) {
        chan_scores[P_cont + t] = glt_detail::oof_channel_r2(
            te_oof.col(t).data(), n_train, Y_ch_out, fold_of, K_cv, sw);
      }
    }

    struct NomCand { int col; int hi_idx; int n_slots; double score; std::vector<float> rel; };
    std::vector<NomCand> nom_cands;
    for (int j = 0; j < d_cols; ++j) {
      const ColumnSummary& cs = gspec.cols[j];
      if (cs.is_constant || !(cs.is_categorical && cs.n_unique >= 3)) continue;
      bool use_hi = (cs.is_hi_card_int && cs.hi_card_idx >= 0 && !cs.hi_card_keys.empty());
      int nb = use_hi ? static_cast<int>(cs.hi_card_keys.size()) : std::min(cs.n_bins, 254);
      int ns = nb + 1;
      std::vector<double> slot_cnt(ns, 0.0);
      if (use_hi) {
        const int16_t* hc = grid.hi_card_col(cs.hi_card_idx);
        for (int i = 0; i < n_train; ++i) {
          int16_t hv = hc[i];
          int sl = (hv >= 0 && hv < nb) ? static_cast<int>(hv) : nb;
          slot_cnt[sl] += (sw ? sw[i] : 1.0);
        }
      } else {
        const uint8_t* bc = grid.bin_col(j);
        for (int i = 0; i < n_train; ++i) {
          uint8_t b = bc[i];
          int sl = (b == kMissingBin) ? nb : std::min<int>(b, nb - 1);
          slot_cnt[sl] += (sw ? sw[i] : 1.0);
        }
      }
      std::vector<float> rel(ns + 1, 0.0f);
      for (int s = 0; s < nb; ++s) {
        rel[s] = static_cast<float>(std::sqrt(slot_cnt[s] / (slot_cnt[s] + 10.0)));
      }
      rel[nb] = 0.0f;
      rel[ns] = 0.0f;
      double sc = 0.05;
      for (int t = 0; t < disc_te.n_1d_cols; ++t) {
        if (disc_te.source_cols[t] == j && !disc_te.is_freq_col[t]) {
          sc = std::max(sc, chan_scores[P_cont + t] + 0.1);
        }
      }
      nom_cands.push_back({j, use_hi ? cs.hi_card_idx : -1, ns, sc, std::move(rel)});
    }
    std::sort(nom_cands.begin(), nom_cands.end(), [](const NomCand& a, const NomCand& b) {
      return (a.score != b.score) ? (a.score > b.score) : (a.col < b.col);
    });
    if (nom_cands.size() > 12u) nom_cands.resize(12u);
    nom_chans.resize(nom_cands.size());
    for (size_t c = 0; c < nom_cands.size(); ++c) {
      nom_chans[c] = {nom_cands[c].col, nom_cands[c].hi_idx, nom_cands[c].n_slots, std::move(nom_cands[c].rel)};
    }
    extract_nominal_arrays(grid, n_train, all_nom_slots_out, all_nom_rho_out);

    std::vector<int> chan_order(D_in);
    std::iota(chan_order.begin(), chan_order.end(), 0);
    std::sort(chan_order.begin(), chan_order.end(), [&](int a, int b) {
      if (chan_scores[a] != chan_scores[b]) return chan_scores[a] > chan_scores[b];
      return a < b;
    });
    std::vector<uint8_t> used_src(static_cast<size_t>(d_cols), 0u);
    orth_chan_order_out.clear();
    orth_chan_order_out.reserve(D_in);
    for (int c : chan_order) {
      if (c < P_cont && !chan_is_miss[c]) {
        int sc = chan_source_col[c];
        if (sc >= 0 && sc < d_cols && !used_src[sc]) {
          used_src[sc] = 1u;
          orth_chan_order_out.push_back(c);
        }
      }
    }
    for (int c : chan_order) {
      if (c >= P_cont) {
        int t = c - P_cont;
        if (t < disc_te.n_1d_cols && t < static_cast<int>(disc_te.is_freq_col.size()) &&
            !disc_te.is_freq_col[t] && t < static_cast<int>(disc_te.source_cols.size())) {
          int sc = disc_te.source_cols[t];
          if (sc >= 0 && sc < d_cols && !used_src[sc]) {
            used_src[sc] = 1u;
            orth_chan_order_out.push_back(c);
          }
        }
      }
    }
    if (orth_chan_order_out.empty()) orth_chan_order_out = std::move(chan_order);
  }

  template <typename TimeFn>
  void run_transport_cascade(const Eigen::MatrixXf& U_all,
                             const Eigen::MatrixXf& all_cliff_vals,
                             const std::vector<uint8_t>& all_cliff_miss,
                             const std::vector<uint16_t>& all_nom_slots,
                             const std::vector<float>& all_nom_rho,
                             const Eigen::VectorXf& u_all_sq,
                             const std::vector<int>& orth_chan_order,
                             const double* y_clean_ptr,
                             const double* y_norm_ptr,
                             const double* sw,
                             const std::vector<int>& fold_of,
                             int K_cv, int K_act,
                             const Eigen::MatrixXd& macro_oof_eta,
                             const Eigen::MatrixXd& init_curv,
                             const Eigen::MatrixXd& init_grad,
                             const Eigen::VectorXd& init_h_bar,
                             bool fast_mode, bool best_mode, bool is_embedded,
                             bool has_ext_val,
                             const Eigen::MatrixXf* U_val_ptr,
                             const Eigen::MatrixXf* val_cliffs_ptr,
                             const std::vector<uint8_t>* val_cliff_miss_ptr,
                             const std::vector<uint16_t>* val_nom_slots_ptr,
                             const std::vector<float>* val_nom_rho_ptr,
                             const double* y_val_eval_ptr, int n_val,
                             Eigen::MatrixXd& cur_val_eta, bool non_iid_shift,
                             TimeFn&& time_expired,
                             Eigen::MatrixXd& cur_oof_eta,
                             Eigen::VectorXd& combined_neff,
                             Eigen::VectorXd& combined_lev,
                             double& w_h_sum,
                             std::vector<double>& accepted_head_weights,
                             int& R_eval_out,
                             std::vector<int>* lm_eval_idx_out = nullptr,
                             std::vector<std::vector<int>>* va_rows_out = nullptr,
                             std::vector<std::vector<int>>* ev_lm_not_f_out = nullptr,
                             int* stage0_n_heads_out = nullptr,
                             std::vector<GLTHead>* stage0_fallback_heads_out = nullptr) {
    const int n_train = static_cast<int>(U_all.rows());
    const int M_cliff = static_cast<int>(cliffs.size());
    const int C_nom = static_cast<int>(nom_chans.size());
    const double* y_eval_ptr = (cfg.task == TaskType::Regression) ? y_norm_ptr : y_clean_ptr;
    const int curv_cols = static_cast<int>(init_curv.cols());

    std::vector<int> eval_rows, rest_rows;
    eval_rows.reserve(n_train);
    for (int i = 0; i < n_train; ++i) {
      if (fold_of[i] < K_act) eval_rows.push_back(i);
      else rest_rows.push_back(i);
    }
    const int N_ev = static_cast<int>(eval_rows.size());
    std::vector<double> y_ev(N_ev), sw_ev;
    if (sw) sw_ev.resize(N_ev);
    for (int k = 0; k < N_ev; ++k) {
      int r = eval_rows[k];
      y_ev[k] = y_eval_ptr[r];
      if (sw) sw_ev[k] = sw[r];
    }
    const double* sw_ev_ptr = sw ? sw_ev.data() : nullptr;

    auto compact_eval = [&](const Eigen::MatrixXd& mat) -> Eigen::MatrixXd {
      if (K_act == K_cv) return mat;
      Eigen::MatrixXd out(N_ev, out_dim);
      for (int k = 0; k < N_ev; ++k) out.row(k) = mat.row(eval_rows[k]);
      return out;
    };

    auto select_landmarks = [&](int target_R) -> std::vector<int> {
      const int R_use = std::min(n_train, target_R);
      if (R_use >= n_train) {
        std::vector<int> idx(n_train);
        std::iota(idx.begin(), idx.end(), 0);
        return idx;
      }
      struct LmKey { int fold; int ybin; int cpar; uint64_t h; int row; };
      std::vector<LmKey> keys(n_train);
      double ymin = y_clean_ptr[0], ymax = y_clean_ptr[0];
      for (int i = 1; i < n_train; ++i) { ymin = std::min(ymin, y_clean_ptr[i]); ymax = std::max(ymax, y_clean_ptr[i]); }
      double yspan = std::max(1e-9, ymax - ymin);
      for (int i = 0; i < n_train; ++i) {
        int yb = (cfg.task == TaskType::Regression)
                     ? std::clamp(static_cast<int>(8.0 * (y_clean_ptr[i] - ymin) / yspan), 0, 7)
                     : static_cast<int>(std::llround(y_clean_ptr[i]));
        int cp = 0;
        for (int m = 0; m < std::min(M_cliff, 3); ++m) {
          if (all_cliff_vals(i, m) > 0.0f) cp |= (1 << m);
        }
        keys[i] = {fold_of[i], yb, cp, math::splitmix64(static_cast<uint64_t>(i) ^ static_cast<uint64_t>(cfg.seed + 901)), i};
      }
      std::sort(keys.begin(), keys.end(), [](const LmKey& a, const LmKey& b) {
        if (a.fold != b.fold) return a.fold < b.fold;
        if (a.ybin != b.ybin) return a.ybin < b.ybin;
        if (a.cpar != b.cpar) return a.cpar < b.cpar;
        return a.h < b.h;
      });
      std::vector<int> out;
      out.reserve(R_use);
      for (int m = 0; m < R_use; ++m) {
        int pos = static_cast<int>((static_cast<int64_t>(m) * n_train) / R_use);
        out.push_back(keys[pos].row);
      }
      std::sort(out.begin(), out.end());
      return out;
    };

    const int def_R_tr = is_embedded ? (fast_mode ? 256 : (best_mode ? 512 : 384))
                                     : (fast_mode ? 384 : (best_mode ? 1024 : 768));
    const int def_R_ev = is_embedded ? (fast_mode ? 2048 : (best_mode ? 6144 : 4096))
                                     : (fast_mode ? 2048 : (best_mode ? 12288 : 12288));
    int R_eval = std::min(n_train, (cfg.r_eval > 0) ? std::max(64, cfg.r_eval) : def_R_ev);
    int R_train = std::min(n_train, (cfg.n_landmarks > 0) ? std::max(32, cfg.n_landmarks) : def_R_tr);
    if (R_train > R_eval) {
      if (cfg.r_eval > 0 && cfg.n_landmarks <= 0) R_train = R_eval;
      else R_eval = R_train;
    }
    R_eval_out = R_eval;
    std::vector<int> lm_train_idx = select_landmarks(R_train);
    std::vector<int> lm_eval_idx = select_landmarks(R_eval);

    std::vector<std::vector<int>> va_rows(K_act), tr_rows(K_act);
    std::vector<std::vector<int>> ev_lm_not_f(K_act), tr_lm_local(K_act), chk_lm_local(K_act);
    for (int i = 0; i < n_train; ++i) {
      int fi = fold_of[i];
      if (fi < K_act) va_rows[fi].push_back(i);
      for (int f = 0; f < K_act; ++f) if (f != fi) tr_rows[f].push_back(i);
    }
    for (int f = 0; f < K_act; ++f) {
      for (int r : lm_eval_idx) {
        if (fold_of[r] != f) ev_lm_not_f[f].push_back(r);
      }
      for (int r : lm_train_idx) {
        if (fold_of[r] != f) {
          auto it = std::lower_bound(tr_rows[f].begin(), tr_rows[f].end(), r);
          if (it != tr_rows[f].end() && *it == r) {
            tr_lm_local[f].push_back(static_cast<int>(it - tr_rows[f].begin()));
          }
        }
      }
      const int n_ev_f = static_cast<int>(ev_lm_not_f[f].size());
      const int chk_cap = std::min(n_ev_f, 1536);
      for (int k = 0; k < chk_cap; ++k) {
        int g_r = ev_lm_not_f[f][static_cast<size_t>((static_cast<int64_t>(k) * n_ev_f) / std::max(1, chk_cap))];
        auto it = std::lower_bound(tr_rows[f].begin(), tr_rows[f].end(), g_r);
        if (it != tr_rows[f].end() && *it == g_r) {
          chk_lm_local[f].push_back(static_cast<int>(it - tr_rows[f].begin()));
        }
      }
      if (chk_lm_local[f].empty()) chk_lm_local[f] = tr_lm_local[f];
    }

    const int max_r_avail = std::min(static_cast<int>(orth_chan_order.size()), 12);
    const int emb_base = (cfg.emb_dim >= 0) ? std::clamp(cfg.emb_dim, 0, 32) : (fast_mode ? 8 : (best_mode ? 16 : 12));
    const int hid_base = (cfg.hidden_dim >= 0) ? std::clamp(cfg.hidden_dim, 0, 128) : (fast_mode ? 24 : (best_mode ? 48 : 32));
    const double lr_base = (cfg.metric_lr > 0.0) ? cfg.metric_lr : (fast_mode ? 0.036 : 0.030);
    const double wd_base = (cfg.weight_decay >= 0.0) ? cfg.weight_decay : 1e-4;
    const double lam_base = (cfg.lambda_0 > 0.0) ? cfg.lambda_0 : 0.25;
    const double bw_base = (cfg.bw_mult > 0.0) ? cfg.bw_mult : 1.0;

    cur_oof_eta = macro_oof_eta;
    Eigen::MatrixXd stage_curv = init_curv;
    Eigen::MatrixXd stage_grad = init_grad;
    Eigen::VectorXd stage_h_bar = init_h_bar;

    combined_neff = Eigen::VectorXd::Zero(n_train);
    combined_lev = Eigen::VectorXd::Zero(n_train);
    w_h_sum = 0.0;
    accepted_head_weights.clear();
    std::vector<GLTHead> finest_stage_heads;

    auto find_optimal_alpha = [&](const Eigen::MatrixXd& base_eta,
                                  const Eigen::MatrixXd& delta_eta,
                                  double t_min, double& alpha_out, double& t_stat_out) {
      Eigen::MatrixXd base_ev = compact_eval(base_eta);
      Eigen::MatrixXd delta_ev = compact_eval(delta_eta);
      double base_loss = math::compute_task_loss_from_eta(cfg.task, N_ev, out_dim, base_ev.data(), y_ev.data(), sw_ev_ptr);
      double best_a = 0.0;
      double best_l = base_loss;
      for (int g = 1; g <= 20; ++g) {
        double a = 0.05 * static_cast<double>(g);
        Eigen::MatrixXd cand = base_ev + a * delta_ev;
        double lc = math::compute_task_loss_from_eta(cfg.task, N_ev, out_dim, cand.data(), y_ev.data(), sw_ev_ptr);
        if (std::isfinite(lc) && lc < best_l) { best_l = lc; best_a = a; }
      }
      double lo = std::max(0.0, best_a - 0.05);
      double hi = std::min(1.0, best_a + 0.05);
      constexpr double inv_phi = 0.6180339887498949;
      double c1 = hi - inv_phi * (hi - lo);
      double c2 = lo + inv_phi * (hi - lo);
      auto eval_a = [&](double a) -> double {
        Eigen::MatrixXd cand = base_ev + a * delta_ev;
        double lc = math::compute_task_loss_from_eta(cfg.task, N_ev, out_dim, cand.data(), y_ev.data(), sw_ev_ptr);
        return std::isfinite(lc) ? lc : 1e30;
      };
      double f1 = eval_a(c1), f2 = eval_a(c2);
      for (int it = 0; it < 12; ++it) {
        if (f1 < f2) {
          hi = c2; c2 = c1; f2 = f1;
          c1 = hi - inv_phi * (hi - lo); f1 = eval_a(c1);
        } else {
          lo = c1; c1 = c2; f1 = f2;
          c2 = lo + inv_phi * (hi - lo); f2 = eval_a(c2);
        }
      }
      double a_opt = (f1 < f2) ? c1 : c2;
      double l_opt = std::min(f1, f2);
      if (best_l < l_opt) { a_opt = best_a; l_opt = best_l; }

      t_stat_out = 0.0;
      alpha_out = 0.0;
      if (a_opt <= 1e-6 || l_opt >= base_loss) return;

      Eigen::MatrixXd opt_ev = base_ev + a_opt * delta_ev;
      math::PairedOOFResult pr = math::eval_paired_oof_improvement(
          cfg.task, N_ev, out_dim, base_ev.data(), opt_ev.data(), y_ev.data(), 1.0, 1.0, sw_ev_ptr);
      t_stat_out = pr.t_stat;
      const double f_scale = std::sqrt(static_cast<double>(K_act) / static_cast<double>(K_cv));
      const double req_t = (K_act < K_cv) ? (t_min * f_scale) : t_min;
      const double t_eff = (K_act < K_cv) ? (pr.t_stat / std::max(1e-6, f_scale)) : pr.t_stat;
      if (pr.mean_d > 0.0 && pr.t_stat > req_t) {
        double shrink = (t_eff * t_eff - t_min * t_min) / (t_eff * t_eff + 1.25);
        double a_sh = a_opt * std::clamp(shrink, 0.0, 1.0);
        if (a_sh > 1e-6) {
          double l_sh = eval_a(a_sh);
          if (l_sh < base_loss) {
            alpha_out = a_sh;
          } else if (t_eff > 1.5) {
            alpha_out = a_opt;
          }
        }
      }
    };

    auto apply_rest_forward_consistency = [&](const std::vector<GLTHead>& stage_heads, double alpha_s) {
      if (rest_rows.empty() || stage_heads.empty() || alpha_s <= 1e-6) return;
      const int n_rest = static_cast<int>(rest_rows.size());
      Eigen::MatrixXd zero_rest = Eigen::MatrixXd::Zero(n_rest, out_dim);
      Eigen::MatrixXd delta_rest = Eigen::MatrixXd::Zero(n_rest, out_dim);
      Eigen::VectorXd neff_rest = Eigen::VectorXd::Zero(n_rest);
      Eigen::VectorXd lev_rest = Eigen::VectorXd::Zero(n_rest);
      const double inv_k = 1.0 / static_cast<double>(stage_heads.size());
      for (const GLTHead& H_f : stage_heads) {
        Eigen::MatrixXd df;
        Eigen::VectorXd nf, lf;
        eval_head_subset_against_landmarks(H_f, U_all, all_cliff_vals, all_cliff_miss,
                                           all_nom_slots, all_nom_rho, fold_of,
                                           rest_rows, lm_eval_idx, zero_rest,
                                           stage_curv, stage_grad, df, nf, lf);
        delta_rest.noalias() += inv_k * df;
        neff_rest.noalias() += inv_k * nf;
        lev_rest.noalias() += inv_k * lf;
      }
      for (int qi = 0; qi < n_rest; ++qi) {
        int r = rest_rows[qi];
        cur_oof_eta.row(r).noalias() += alpha_s * delta_rest.row(qi);
        combined_neff(r) += alpha_s * neff_rest(qi);
        combined_lev(r) += alpha_s * lev_rest(qi);
      }
    };

    auto run_cross_fitted_stage = [&](int stage_id, int k_eff_s, int top_k_s, int r_tang_s,
                                      int emb_s, int hid_s, int steps_s, double lr_s, double wd_s,
                                      double lam0_s, double bw_s, double tau_start_s, double tau_end_s,
                                      double t_min, float max_log_s_boost) -> bool {
      if (time_expired()) {
        stopped_early_by_time_limit = true;
        return false;
      }
      const double s_init_stage = estimate_initial_scale(
          U_all, C_nom, all_nom_slots, all_nom_rho, fold_of, lm_train_idx,
          std::clamp(k_eff_s, 2, std::max(2, R_train - 1)), bw_s);

      std::vector<GLTHead> fold_heads(K_act);
      Eigen::MatrixXd delta_oof = Eigen::MatrixXd::Zero(n_train, out_dim);
      Eigen::VectorXd neff_oof = Eigen::VectorXd::Zero(n_train);
      Eigen::VectorXd lev_oof = Eigen::VectorXd::Zero(n_train);
      const double h_bar_mean = stage_h_bar.mean();

      for (int f = 0; f < K_act; ++f) {
        if (time_expired()) {
          stopped_early_by_time_limit = true;
          return false;
        }
        const int n_ftr = static_cast<int>(tr_rows[f].size());
        if (n_ftr < 8 || tr_lm_local[f].size() < 4 || ev_lm_not_f[f].empty()) return false;

        int hid_use = hid_s;
        int emb_use = emb_s;
        if (hid_s > 0 && emb_s > 0 && D_in > 0) {
          if (n_ftr < 4 * D_in) {
            hid_use = 0;
            emb_use = std::min(emb_s, std::max(2, n_ftr / 16));
          } else {
            hid_use = std::min(hid_s, std::max(8, n_ftr / 8));
            emb_use = std::min(emb_s, std::max(4, n_ftr / 20));
          }
        } else if (emb_s > 0 && D_in > 0) {
          emb_use = std::min(emb_s, std::max(2, n_ftr / 16));
        }
        const double wd_eff = std::max(wd_s, 2e-3 * static_cast<double>(std::max(1, D_in)) /
                                                 static_cast<double>(std::max(16, n_ftr)));

        GLTHead H_f;
        H_f.head_id = stage_id * 100 + f;
        H_f.r_tang = r_tang_s;
        H_f.tang_chan_idx.assign(orth_chan_order.begin(), orth_chan_order.begin() + r_tang_s);
        H_f.emb_dim = emb_use;
        H_f.hid_dim = (D_in > 0 && emb_use > 0) ? hid_use : 0;
        H_f.d_tot = M_cliff + P_cont + H_f.emb_dim + D_te;
        H_f.top_k = std::min(top_k_s, std::max(2, static_cast<int>(ev_lm_not_f[f].size())));
        H_f.bw_mult = bw_s;
        H_f.base_lambda_0 = lam0_s;
        H_f.tau_gate = tau_start_s;
        H_f.tang_scale = 1.0f;
        const double p0_mult = 0.03;
        const double pt_mult = (stage_id == 0) ? 0.05 : 0.08;
        H_f.reg_p0 = p0_mult * h_bar_mean;
        H_f.reg_pt = pt_mult * h_bar_mean;
        if (cfg.task == TaskType::Multiclass && stage_h_bar.size() == out_dim) {
          Eigen::VectorXd h_bar_reg = stage_h_bar.cwiseMax(0.35 * h_bar_mean);
          H_f.reg_p0_c = p0_mult * h_bar_reg;
          H_f.reg_pt_c = pt_mult * h_bar_reg;
        }

        init_head_params(H_f, P_cont, M_cliff, D_te, C_nom, n_ftr, s_init_stage,
                         cfg.seed + 1301 * stage_id + 137 * f);

        Eigen::MatrixXf U_ftr, cliff_ftr;
        std::vector<uint8_t> cmiss_ftr;
        std::vector<uint16_t> nom_s_ftr;
        std::vector<float> nom_r_ftr;
        gather_rows_subset(U_all, tr_rows[f], U_ftr);
        gather_rows_subset(all_cliff_vals, tr_rows[f], cliff_ftr);
        gather_cliff_miss_subset(all_cliff_miss, n_train, M_cliff, tr_rows[f], cmiss_ftr);
        gather_nom_subset(all_nom_slots, all_nom_rho, C_nom, tr_rows[f], nom_s_ftr, nom_r_ftr);

        Eigen::MatrixXd base_ftr(n_ftr, out_dim), curv_ftr(n_ftr, curv_cols), grad_ftr(n_ftr, out_dim);
        std::vector<double> y_norm_ftr(n_ftr), sw_ftr;
        std::vector<int> fold_ftr(n_ftr);
        Eigen::VectorXf u_sq_ftr(n_ftr);
        if (sw) sw_ftr.resize(n_ftr);
        for (int li = 0; li < n_ftr; ++li) {
          int r = tr_rows[f][li];
          base_ftr.row(li) = cur_oof_eta.row(r);
          y_norm_ftr[li] = y_norm_ptr[r];
          curv_ftr.row(li) = stage_curv.row(r);
          grad_ftr.row(li) = stage_grad.row(r);
          fold_ftr[li] = fold_of[r];
          u_sq_ftr(li) = u_all_sq(r);
          if (sw) sw_ftr[li] = sw[r];
        }

        if (stage_id == 0 || stage_id == 1) {
          calibrate_initial_neff_floor(H_f, U_ftr, cliff_ftr, cmiss_ftr, nom_s_ftr, nom_r_ftr,
                                       fold_ftr, tr_lm_local[f], k_eff_s);
        }

        train_single_head(H_f, U_ftr, cliff_ftr, cmiss_ftr, nom_s_ftr, nom_r_ftr,
                          base_ftr, y_norm_ftr, curv_ftr, grad_ftr, fold_ftr, u_sq_ftr,
                          tr_lm_local[f], chk_lm_local[f], sw ? sw_ftr.data() : nullptr,
                          steps_s, lr_s, wd_eff, tau_start_s, tau_end_s, time_expired, max_log_s_boost);

        calibrate_head_d_ref(H_f, U_all, all_cliff_vals, all_cliff_miss,
                             all_nom_slots, all_nom_rho, fold_of, ev_lm_not_f[f]);
        Eigen::MatrixXd zero_va = Eigen::MatrixXd::Zero(static_cast<int>(va_rows[f].size()), out_dim);
        Eigen::MatrixXd d_va;
        Eigen::VectorXd n_va, l_va;
        eval_head_subset_against_landmarks(H_f, U_all, all_cliff_vals, all_cliff_miss,
                                           all_nom_slots, all_nom_rho, fold_of,
                                           va_rows[f], ev_lm_not_f[f], zero_va,
                                           stage_curv, stage_grad, d_va, n_va, l_va);
        for (size_t qi = 0; qi < va_rows[f].size(); ++qi) {
          int r = va_rows[f][qi];
          delta_oof.row(r) = d_va.row(static_cast<int>(qi));
          neff_oof(r) = n_va(static_cast<int>(qi));
          lev_oof(r) = l_va(static_cast<int>(qi));
        }

        calibrate_head_d_ref(H_f, U_all, all_cliff_vals, all_cliff_miss,
                             all_nom_slots, all_nom_rho, fold_of, lm_eval_idx);
        populate_head_stored_landmarks(H_f, U_all, all_cliff_vals, all_cliff_miss,
                                       all_nom_slots, all_nom_rho, lm_eval_idx,
                                       stage_curv, stage_grad);
        fold_heads[f] = std::move(H_f);
      }

      double alpha_final = 0.0, t_stat = 0.0;
      find_optimal_alpha(cur_oof_eta, delta_oof, t_min, alpha_final, t_stat);
      Eigen::MatrixXd delta_val;
      if (non_iid_shift && has_ext_val && alpha_final > 1e-6 &&
          U_val_ptr && val_cliffs_ptr && val_cliff_miss_ptr && val_nom_slots_ptr && val_nom_rho_ptr && y_val_eval_ptr) {
        delta_val = Eigen::MatrixXd::Zero(n_val, out_dim);
        Eigen::MatrixXd zero_val = Eigen::MatrixXd::Zero(n_val, out_dim);
        for (int f = 0; f < K_act; ++f) {
          Eigen::MatrixXd dv_f;
          Eigen::VectorXd nv_tmp, lv_tmp;
          predict_head_with_stored_landmarks(fold_heads[f], *U_val_ptr, *val_cliffs_ptr, *val_cliff_miss_ptr,
                                             *val_nom_slots_ptr, *val_nom_rho_ptr, zero_val,
                                             dv_f, nv_tmp, lv_tmp);
          delta_val.noalias() += dv_f / static_cast<double>(K_act);
        }
        double cur_vl = math::compute_task_loss_from_eta(cfg.task, n_val, out_dim, cur_val_eta.data(), y_val_eval_ptr, nullptr);
        double best_vl = cur_vl, best_av = 0.0;
        for (int g = 1; g <= 20; ++g) {
          double av = (alpha_final * static_cast<double>(g)) / 20.0;
          Eigen::MatrixXd cv = cur_val_eta + av * delta_val;
          double lcv = math::compute_task_loss_from_eta(cfg.task, n_val, out_dim, cv.data(), y_val_eval_ptr, nullptr);
          if (std::isfinite(lcv) && lcv < best_vl) { best_vl = lcv; best_av = av; }
        }
        alpha_final = std::min(alpha_final, best_av);
      }

      if (cfg.verbose >= 2) {
        Eigen::MatrixXd cand = compact_eval(cur_oof_eta + alpha_final * delta_oof);
        Eigen::MatrixXd cand_raw = (cfg.task == TaskType::Regression) ? (cand.array() * y_std + y_mean).matrix() : cand;
        std::vector<double> yc_ev(N_ev);
        for (int k = 0; k < N_ev; ++k) yc_ev[k] = y_clean_ptr[eval_rows[k]];
        double hm = math::compute_eval_metric(cfg.task, N_ev, out_dim, cand_raw.data(), yc_ev.data(),
                                              cfg.use_ts_refinement && cfg.task != TaskType::Regression, sw_ev_ptr);
        Eigen::VectorXd neff_ev(N_ev);
        for (int k = 0; k < N_ev; ++k) neff_ev(k) = neff_oof(eval_rows[k]);
        math::log_line(cfg.log_fn, "      [GLT Stage %d] r_tang=%d, R_ev=%d, k=%d, s0=%.2f | alpha=%.3f (t=%.2f) | OOF=%.6f | med_Neff=%.1f\n",
                       stage_id, r_tang_s, R_eval, top_k_s, s_init_stage, alpha_final, t_stat, hm, median_vec(neff_ev));
      }

      const double min_stage_alpha = (stage_id == 0) ? 1e-6 : 0.01;
      if (alpha_final < min_stage_alpha) {
        if (stage_id == 0 && heads.empty()) {
          combined_neff = neff_oof;
          combined_lev = lev_oof;
        }
        if (stage_id == 0 && stage0_fallback_heads_out && static_cast<int>(fold_heads.size()) == K_act) {
          *stage0_fallback_heads_out = std::move(fold_heads);
        }
        return false;
      }

      for (int k = 0; k < N_ev; ++k) {
        int r = eval_rows[k];
        cur_oof_eta.row(r).noalias() += alpha_final * delta_oof.row(r);
        combined_neff(r) += alpha_final * neff_oof(r);
        combined_lev(r) += alpha_final * lev_oof(r);
      }
      if (non_iid_shift && has_ext_val && delta_val.rows() == n_val) {
        cur_val_eta.noalias() += alpha_final * delta_val;
      }
      apply_rest_forward_consistency(fold_heads, alpha_final);
      w_h_sum += alpha_final;

      const double per_head_w = alpha_final / static_cast<double>(K_act);
      finest_stage_heads.clear();
      finest_stage_heads.reserve(K_act);
      for (int f = 0; f < K_act; ++f) {
        finest_stage_heads.push_back(fold_heads[f]);
        heads.push_back(std::move(fold_heads[f]));
        accepted_head_weights.push_back(per_head_w);
      }
      if (stage_id == 0 && stage0_n_heads_out) {
        *stage0_n_heads_out = K_act;
      }
      return true;
    };

    // Stage 1: Meso Geodesic Transport
    {
      int k_eff_1 = std::clamp(static_cast<int>(std::round(0.85 * std::sqrt(static_cast<double>(n_train)))), 8, 32);
      int top_k_1 = (cfg.top_k > 0)
                        ? std::clamp(cfg.top_k, 8, std::max(8, R_eval - 1))
                        : std::clamp(3 * k_eff_1, 24, std::min(96, std::max(24, R_eval / 2)));
      int r_tang_1 = (cfg.tangent_dim >= 0)
                         ? std::min(max_r_avail, cfg.tangent_dim)
                         : std::min(max_r_avail, std::min(10, std::max(1, std::min(n_train / 22, k_eff_1 / 2))));
      int steps_1 = (cfg.max_steps > 0) ? std::clamp(cfg.max_steps, 4, 200)
                                        : (is_embedded ? (fast_mode ? 18 : (best_mode ? 40 : 28))
                                                       : (fast_mode ? 24 : (best_mode ? 64 : (n_train <= 2500 ? 52 : 40))));
      run_cross_fitted_stage(0, k_eff_1, top_k_1, r_tang_1, emb_base, hid_base,
                             steps_1, lr_base, wd_base, lam_base * 0.85, bw_base,
                             0.20, 0.004, 0.50, 1.15f);
    }

    // Stage 2: Fine Geodesic Residual De-Biasing
    if (!fast_mode && n_train >= 120 && !time_expired() && (cfg.n_heads < 0 || cfg.n_heads >= 2)) {
      compute_working_targets(cur_oof_eta, y_clean_ptr, y_norm_ptr, sw, stage_curv, stage_grad, stage_h_bar);
      int k_eff_2 = std::clamp(static_cast<int>(std::round(0.28 * std::sqrt(static_cast<double>(n_train)))), 3, 11);
      int top_k_2 = std::clamp(4 * k_eff_2, 14, std::min(56, std::max(14, R_eval / 2)));
      int r_tang_2 = (cfg.tangent_dim >= 0)
                         ? std::min(max_r_avail, std::max(0, cfg.tangent_dim / 2))
                         : std::min(max_r_avail, std::min(6, std::max(1, std::min(n_train / 36, (k_eff_2 + 1) / 2))));
      int steps_2 = (cfg.max_steps > 0) ? std::max(4, (2 * cfg.max_steps) / 3)
                                        : (is_embedded ? (best_mode ? 32 : 22)
                                                       : (best_mode ? 52 : (n_train <= 2500 ? 44 : 32)));
      run_cross_fitted_stage(1, k_eff_2, top_k_2, r_tang_2, emb_base, hid_base,
                             steps_2, lr_base * 0.9, wd_base, lam_base * 1.15, bw_base * 0.85,
                             0.14, 0.003, 0.60, 2.75f);
    }

    // Stage 3: Ultra-Fine Zero-Cost Geodesic Pocket Refinement
    if (n_train >= 200 && !time_expired() && !finest_stage_heads.empty() &&
        (cfg.n_heads < 0 || cfg.n_heads >= 3 || fast_mode)) {
      compute_working_targets(cur_oof_eta, y_clean_ptr, y_norm_ptr, sw, stage_curv, stage_grad, stage_h_bar);
      std::vector<GLTHead> pocket_heads = finest_stage_heads;
      Eigen::MatrixXd delta_oof = Eigen::MatrixXd::Zero(n_train, out_dim);
      Eigen::VectorXd neff_oof = Eigen::VectorXd::Zero(n_train);
      Eigen::VectorXd lev_oof = Eigen::VectorXd::Zero(n_train);
      const double h_bar_mean = stage_h_bar.mean();

      for (int f = 0; f < K_act; ++f) {
        GLTHead& H_p = pocket_heads[f];
        H_p.head_id = 200 + f;
        H_p.r_tang = 0;
        H_p.tang_chan_idx.clear();
        H_p.top_k = std::min(16, std::max(6, R_eval / 8));
        H_p.reg_p0 = 0.12 * h_bar_mean;
        H_p.reg_pt = 1.0;
        if (cfg.task == TaskType::Multiclass && stage_h_bar.size() == out_dim) {
          Eigen::VectorXd h_bar_reg = stage_h_bar.cwiseMax(0.35 * h_bar_mean);
          H_p.reg_p0_c = 0.12 * h_bar_reg;
          H_p.reg_pt_c = Eigen::VectorXd::Ones(out_dim);
        }
        H_p.tang_scale = 1.0f;
        for (int p = 0; p < H_p.log_s_cont.size(); ++p) H_p.log_s_cont(p) += std::log(2.0f);
        for (int t = 0; t < H_p.log_gamma_te.size(); ++t) H_p.log_gamma_te(t) += std::log(2.0f);
        for (int m = 0; m < H_p.log_omega_cliff.size(); ++m) H_p.log_omega_cliff(m) += std::log(4.0f);
        for (int c = 0; c < H_p.log_nu_nom.size(); ++c) H_p.log_nu_nom(c) += std::log(4.0f);
        if (H_p.W2.size() > 0) H_p.W2 *= 2.0f;
        if (H_p.V_lin.size() > 0) H_p.V_lin *= 2.0f;

        // Re-calibrate d_ref after 2x coordinate scaling so exp(d - d_ref) does not explode
        calibrate_head_d_ref(H_p, U_all, all_cliff_vals, all_cliff_miss,
                             all_nom_slots, all_nom_rho, fold_of, lm_eval_idx);

        Eigen::MatrixXd zero_va = Eigen::MatrixXd::Zero(static_cast<int>(va_rows[f].size()), out_dim);
        Eigen::MatrixXd d_va;
        Eigen::VectorXd n_va, l_va;
        eval_head_subset_against_landmarks(H_p, U_all, all_cliff_vals, all_cliff_miss,
                                           all_nom_slots, all_nom_rho, fold_of,
                                           va_rows[f], ev_lm_not_f[f], zero_va,
                                           stage_curv, stage_grad, d_va, n_va, l_va);
        for (size_t qi = 0; qi < va_rows[f].size(); ++qi) {
          int r = va_rows[f][qi];
          delta_oof.row(r) = d_va.row(static_cast<int>(qi));
          neff_oof(r) = n_va(static_cast<int>(qi));
          lev_oof(r) = l_va(static_cast<int>(qi));
        }
        populate_head_stored_landmarks(H_p, U_all, all_cliff_vals, all_cliff_miss,
                                       all_nom_slots, all_nom_rho, lm_eval_idx,
                                       stage_curv, stage_grad);
      }

      double alpha3 = 0.0, t3 = 0.0;
      find_optimal_alpha(cur_oof_eta, delta_oof, 0.85, alpha3, t3);
      Eigen::MatrixXd delta_val3;
      if (non_iid_shift && has_ext_val && alpha3 > 1e-6 &&
          U_val_ptr && val_cliffs_ptr && val_cliff_miss_ptr && val_nom_slots_ptr && val_nom_rho_ptr && y_val_eval_ptr) {
        delta_val3 = Eigen::MatrixXd::Zero(n_val, out_dim);
        Eigen::MatrixXd zero_val = Eigen::MatrixXd::Zero(n_val, out_dim);
        for (int f = 0; f < K_act; ++f) {
          Eigen::MatrixXd dv_f;
          Eigen::VectorXd nv_tmp, lv_tmp;
          predict_head_with_stored_landmarks(pocket_heads[f], *U_val_ptr, *val_cliffs_ptr, *val_cliff_miss_ptr,
                                             *val_nom_slots_ptr, *val_nom_rho_ptr, zero_val,
                                             dv_f, nv_tmp, lv_tmp);
          delta_val3.noalias() += dv_f / static_cast<double>(K_act);
        }
        double cur_vl = math::compute_task_loss_from_eta(cfg.task, n_val, out_dim, cur_val_eta.data(), y_val_eval_ptr, nullptr);
        double best_vl = cur_vl, best_av = 0.0;
        for (int g = 1; g <= 20; ++g) {
          double av = (alpha3 * static_cast<double>(g)) / 20.0;
          Eigen::MatrixXd cv = cur_val_eta + av * delta_val3;
          double lcv = math::compute_task_loss_from_eta(cfg.task, n_val, out_dim, cv.data(), y_val_eval_ptr, nullptr);
          if (std::isfinite(lcv) && lcv < best_vl) { best_vl = lcv; best_av = av; }
        }
        alpha3 = std::min(alpha3, best_av);
      }
      if (cfg.verbose >= 2) {
        Eigen::MatrixXd cand = compact_eval(cur_oof_eta + alpha3 * delta_oof);
        Eigen::MatrixXd cand_raw = (cfg.task == TaskType::Regression) ? (cand.array() * y_std + y_mean).matrix() : cand;
        std::vector<double> yc_ev(N_ev);
        for (int k = 0; k < N_ev; ++k) yc_ev[k] = y_clean_ptr[eval_rows[k]];
        double hm = math::compute_eval_metric(cfg.task, N_ev, out_dim, cand_raw.data(), yc_ev.data(),
                                              cfg.use_ts_refinement && cfg.task != TaskType::Regression, sw_ev_ptr);
        Eigen::VectorXd neff_ev(N_ev);
        for (int k = 0; k < N_ev; ++k) neff_ev(k) = neff_oof(eval_rows[k]);
        math::log_line(cfg.log_fn, "      [GLT Stage 2] pocket r_tang=0, k=%d | alpha=%.3f (t=%.2f) | OOF=%.6f | med_Neff=%.1f\n",
                       std::min(16, std::max(6, R_eval / 8)), alpha3, t3, hm, median_vec(neff_ev));
      }
      if (alpha3 >= 0.01) {
        for (int k = 0; k < N_ev; ++k) {
          int r = eval_rows[k];
          cur_oof_eta.row(r).noalias() += alpha3 * delta_oof.row(r);
          combined_neff(r) += alpha3 * neff_oof(r);
          combined_lev(r) += alpha3 * lev_oof(r);
        }
        if (non_iid_shift && has_ext_val && delta_val3.rows() == n_val) {
          cur_val_eta.noalias() += alpha3 * delta_val3;
        }
        apply_rest_forward_consistency(pocket_heads, alpha3);
        w_h_sum += alpha3;
        const double per_head_w = alpha3 / static_cast<double>(K_act);
        for (int f = 0; f < K_act; ++f) {
          heads.push_back(std::move(pocket_heads[f]));
          accepted_head_weights.push_back(per_head_w);
        }
      }
    }

    if (lm_eval_idx_out) *lm_eval_idx_out = std::move(lm_eval_idx);
    if (va_rows_out) *va_rows_out = std::move(va_rows);
    if (ev_lm_not_f_out) *ev_lm_not_f_out = std::move(ev_lm_not_f);
  }

  void extract_nominal_arrays(const EncodedGrid& grid, int N,
                              std::vector<uint16_t>& slots_out,
                              std::vector<float>& rho_out) const {
    const int C_nom = static_cast<int>(nom_chans.size());
    slots_out.assign(static_cast<size_t>(N) * std::max(0, C_nom), 0u);
    rho_out.assign(static_cast<size_t>(N) * std::max(0, C_nom), 0.0f);
    if (C_nom == 0 || N <= 0) return;

    for (int c = 0; c < C_nom; ++c) {
      const NominalCatChannel& nc = nom_chans[c];
      const int ns = nc.n_slots;
      const int nb = ns - 1;
      if (nc.hi_idx >= 0 && nc.hi_idx < grid.n_hi_card_cols) {
        const int16_t* hc = grid.hi_card_col(nc.hi_idx);
        for (int i = 0; i < N; ++i) {
          int16_t hv = hc[i];
          int sl = (hv == -2) ? ns : ((hv >= 0 && hv < nb) ? static_cast<int>(hv) : nb);
          slots_out[static_cast<size_t>(i) * C_nom + c] = static_cast<uint16_t>(sl);
          rho_out[static_cast<size_t>(i) * C_nom + c] = nc.reliability[sl];
        }
      } else {
        const uint8_t* bc = grid.bin_col(nc.col);
        for (int i = 0; i < N; ++i) {
          uint8_t b = bc[i];
          int sl = (b == kMissingBin) ? nb : std::min<int>(b, nb - 1);
          slots_out[static_cast<size_t>(i) * C_nom + c] = static_cast<uint16_t>(sl);
          rho_out[static_cast<size_t>(i) * C_nom + c] = nc.reliability[sl];
        }
      }
    }
  }

  void discover_oof_cliffs(const DualFeatureGrid& gspec,
                           const EncodedGrid& grid, const Eigen::MatrixXd& Y_ch,
                           const std::vector<int>& fold_of, int K_cv,
                           const double* sw, int M_cap, double orig_target_var = -1.0) {
    cliffs.clear();
    const int N = grid.n_rows;
    const int D = grid.n_cols;
    const int C_ch = std::min<int>(8, static_cast<int>(Y_ch.cols()));
    int density_cap = std::max(2, static_cast<int>(std::floor(1.15 * std::log2(std::max(4.0, static_cast<double>(N) / 12.0)))));
    M_cap = std::min({M_cap, density_cap, std::max(2, N / 25)});
    const int min_side = std::max(8, N / 50);
    const double min_gain = 4.0 + 1.8 * std::log(static_cast<double>(std::max(2, D)));
    const int min_pos_folds = std::max(2, K_cv - 1);

    std::vector<double> tot_w(K_cv, 0.0);
    std::vector<std::vector<double>> tot_sum(C_ch, std::vector<double>(K_cv, 0.0));
    double all_w = 0.0;
    std::vector<double> all_sum(C_ch, 0.0);
    for (int i = 0; i < N; ++i) {
      int f = fold_of[i];
      double wi = sw ? sw[i] : 1.0;
      all_w += wi;
      tot_w[f] += wi;
      for (int ch = 0; ch < C_ch; ++ch) {
        double v = wi * Y_ch(i, ch);
        all_sum[ch] += v;
        tot_sum[ch][f] += v;
      }
    }
    if (all_w < 2.0 * min_side) return;
    double y_var = 0.0;
    for (int ch = 0; ch < C_ch; ++ch) {
      double ym = all_sum[ch] / all_w;
      for (int i = 0; i < N; ++i) {
        double wi = sw ? sw[i] : 1.0;
        double d = Y_ch(i, ch) - ym;
        y_var += wi * d * d;
      }
    }
    const double denom_var = (orig_target_var > 0.0) ? std::max(y_var, 0.35 * orig_target_var) : y_var;
    const double y_inv_scale = (denom_var > 1e-12) ? (all_w / denom_var) : 1.0;

    std::vector<std::vector<CliffSplit>> col_splits(D);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) if (D >= 2 && N >= 256)
#endif
    for (int j = 0; j < D; ++j) {
      const ColumnSummary& cs = gspec.cols[j];
      if (cs.is_constant) continue;
      if (cs.is_categorical && (cs.is_hi_card_int || cs.n_bins > 64)) continue;

      const int nb = std::min(cs.n_bins, 254);
      if (nb < 2) continue;
      const uint8_t* bcol = grid.bin_col(j);

      std::vector<double> bin_w(256, 0.0);
      std::vector<double> bin_sum(256 * C_ch, 0.0);
      std::vector<double> f_bw(static_cast<size_t>(K_cv) * 256, 0.0);
      std::vector<double> f_bs(static_cast<size_t>(K_cv) * 256 * C_ch, 0.0);
      for (int i = 0; i < N; ++i) {
        int b = (bcol[i] == kMissingBin) ? 255 : std::min<int>(bcol[i], nb - 1);
        int f = fold_of[i];
        double wi = sw ? sw[i] : 1.0;
        bin_w[b] += wi;
        f_bw[static_cast<size_t>(f) * 256 + b] += wi;
        for (int ch = 0; ch < C_ch; ++ch) {
          double v = wi * Y_ch(i, ch);
          bin_sum[static_cast<size_t>(b) * C_ch + ch] += v;
          f_bs[(static_cast<size_t>(f) * 256 + b) * C_ch + ch] += v;
        }
      }

      if (cs.is_categorical && cs.n_unique >= 3 && nb <= 64) {
        // Fisher-ordered OOF subset cliff
        std::vector<int> cats(nb);
        std::iota(cats.begin(), cats.end(), 0);
        int dom_ch = 0;
        std::sort(cats.begin(), cats.end(), [&](int a, int b) {
          double ma = bin_sum[static_cast<size_t>(a) * C_ch + dom_ch] / std::max(1.0, bin_w[a]);
          double mb = bin_sum[static_cast<size_t>(b) * C_ch + dom_ch] / std::max(1.0, bin_w[b]);
          return (ma != mb) ? (ma < mb) : (a < b);
        });
        double best_g = min_gain;
        uint64_t best_mask = 0ULL;
        bool best_ml = true;
        uint64_t prefix_mask = 0ULL;
        for (int pos = 0; pos < nb - 1; ++pos) {
          prefix_mask |= (1ULL << cats[pos]);
          for (int ml = 0; ml <= 1; ++ml) {
            double oof_gain_sum = 0.0;
            int pos_folds = 0;
            bool ok = true;
            for (int f = 0; f < K_cv; ++f) {
              double lw = 0.0, rw = 0.0;
              double l_s[8] = {}, r_s[8] = {};
              double flw = 0.0, frw = 0.0;
              double fl_s[8] = {}, fr_s[8] = {};
              const size_t fb = static_cast<size_t>(f) * 256;
              for (int b = 0; b < nb; ++b) {
                bool go_l = ((prefix_mask >> b) & 1ULL) != 0ULL;
                double tw = bin_w[b] - f_bw[fb + b];
                double fw = f_bw[fb + b];
                if (go_l) {
                  lw += tw; flw += fw;
                  for (int ch = 0; ch < C_ch; ++ch) {
                    l_s[ch] += bin_sum[static_cast<size_t>(b) * C_ch + ch] - f_bs[(fb + b) * C_ch + ch];
                    fl_s[ch] += f_bs[(fb + b) * C_ch + ch];
                  }
                } else {
                  rw += tw; frw += fw;
                  for (int ch = 0; ch < C_ch; ++ch) {
                    r_s[ch] += bin_sum[static_cast<size_t>(b) * C_ch + ch] - f_bs[(fb + b) * C_ch + ch];
                    fr_s[ch] += f_bs[(fb + b) * C_ch + ch];
                  }
                }
              }
              if (bin_w[255] > 0.0) {
                double tw = bin_w[255] - f_bw[fb + 255];
                double fw = f_bw[fb + 255];
                if (ml) {
                  lw += tw; flw += fw;
                  for (int ch = 0; ch < C_ch; ++ch) {
                    l_s[ch] += bin_sum[255 * C_ch + ch] - f_bs[(fb + 255) * C_ch + ch];
                    fl_s[ch] += f_bs[(fb + 255) * C_ch + ch];
                  }
                } else {
                  rw += tw; frw += fw;
                  for (int ch = 0; ch < C_ch; ++ch) {
                    r_s[ch] += bin_sum[255 * C_ch + ch] - f_bs[(fb + 255) * C_ch + ch];
                    fr_s[ch] += f_bs[(fb + 255) * C_ch + ch];
                  }
                }
              }
              if (lw < min_side || rw < min_side) { ok = false; break; }
              double fold_gain_f = 0.0;
              for (int ch = 0; ch < C_ch; ++ch) {
                double ml_tr = l_s[ch] / lw, mr_tr = r_s[ch] / rw, m0_tr = (l_s[ch] + r_s[ch]) / (lw + rw);
                double f_imp = (2.0 * (fl_s[ch] * ml_tr + fr_s[ch] * mr_tr - (fl_s[ch] + fr_s[ch]) * m0_tr) -
                                (flw * ml_tr * ml_tr + frw * mr_tr * mr_tr - (flw + frw) * m0_tr * m0_tr));
                fold_gain_f += f_imp * y_inv_scale;
              }
              if (fold_gain_f > 0.0) ++pos_folds;
              oof_gain_sum += fold_gain_f;
            }
            if (ok && pos_folds >= min_pos_folds && oof_gain_sum > best_g) {
              best_g = oof_gain_sum;
              best_mask = prefix_mask;
              best_ml = (ml == 1);
            }
          }
        }
        if (best_mask != 0ULL) {
          CliffSplit cs_new;
          cs_new.col = j;
          cs_new.is_cat = true;
          cs_new.miss_left = best_ml;
          cs_new.cat_mask = best_mask;
          cs_new.oof_gain = best_g;
          col_splits[j].push_back(cs_new);
        }
      } else {
        // Continuous quantile cut scan with local boundary discontinuity validation
        const double obs_w = all_w - bin_w[255];
        const double loc_target = std::max(static_cast<double>(min_side), 0.15 * obs_w);
        struct BinCut { int b; bool ml; double g; double raw_glob_g; };
        std::vector<BinCut> cuts;
        for (int b = 0; b < nb - 1; ++b) {
          for (int ml = 0; ml <= 1; ++ml) {
            if (ml == 0 && bin_w[255] < 1.0) continue;
            double oof_gain_sum = 0.0;
            int pos_folds = 0;
            bool ok = true;
            for (int f = 0; f < K_cv; ++f) {
              double lw = 0.0, flw = 0.0, l_s[8] = {}, fl_s[8] = {};
              const size_t fb = static_cast<size_t>(f) * 256;
              for (int k = 0; k <= b; ++k) {
                lw += bin_w[k] - f_bw[fb + k];
                flw += f_bw[fb + k];
                for (int ch = 0; ch < C_ch; ++ch) {
                  l_s[ch] += bin_sum[static_cast<size_t>(k) * C_ch + ch] - f_bs[(fb + k) * C_ch + ch];
                  fl_s[ch] += f_bs[(fb + k) * C_ch + ch];
                }
              }
              if (ml == 1 && bin_w[255] > 0.0) {
                lw += bin_w[255] - f_bw[fb + 255];
                flw += f_bw[fb + 255];
                for (int ch = 0; ch < C_ch; ++ch) {
                  l_s[ch] += bin_sum[255 * C_ch + ch] - f_bs[(fb + 255) * C_ch + ch];
                  fl_s[ch] += f_bs[(fb + 255) * C_ch + ch];
                }
              }
              double tr_w = all_w - tot_w[f];
              double rw = tr_w - lw;
              double frw = tot_w[f] - flw;
              if (lw < min_side || rw < min_side) { ok = false; break; }
              double fold_gain_f = 0.0;
              for (int ch = 0; ch < C_ch; ++ch) {
                double tr_s = all_sum[ch] - tot_sum[ch][f];
                double r_s = tr_s - l_s[ch];
                double fr_s = tot_sum[ch][f] - fl_s[ch];
                double ml_tr = l_s[ch] / lw, mr_tr = r_s / rw, m0_tr = tr_s / tr_w;
                double f_imp = (2.0 * (fl_s[ch] * ml_tr + fr_s * mr_tr - (fl_s[ch] + fr_s) * m0_tr) -
                                (flw * ml_tr * ml_tr + frw * mr_tr * mr_tr - (flw + frw) * m0_tr * m0_tr));
                fold_gain_f += f_imp * y_inv_scale;
              }
              if (fold_gain_f > 0.0) ++pos_folds;
              oof_gain_sum += fold_gain_f;
            }
            if (!ok || pos_folds < min_pos_folds || oof_gain_sum <= min_gain) continue;

            // Local adjacent boundary discontinuity check around cut b
            int b_L = b;
            double loc_lw_all = 0.0;
            while (b_L >= 0) {
              loc_lw_all += bin_w[b_L];
              if (loc_lw_all >= loc_target || b_L == 0) break;
              --b_L;
            }
            int b_R = b + 1;
            double loc_rw_all = 0.0;
            while (b_R < nb) {
              loc_rw_all += bin_w[b_R];
              if (loc_rw_all >= loc_target || b_R == nb - 1) break;
              ++b_R;
            }
            if (loc_lw_all < min_side || loc_rw_all < min_side) continue;

            double glob_lw_all = (ml == 1) ? bin_w[255] : 0.0;
            double glob_ls_all[8] = {};
            if (ml == 1) for (int ch = 0; ch < C_ch; ++ch) glob_ls_all[ch] += bin_sum[255 * C_ch + ch];
            for (int k = 0; k <= b; ++k) {
              glob_lw_all += bin_w[k];
              for (int ch = 0; ch < C_ch; ++ch) glob_ls_all[ch] += bin_sum[static_cast<size_t>(k) * C_ch + ch];
            }
            double glob_rw_all = all_w - glob_lw_all;
            if (glob_lw_all < 1.0 || glob_rw_all < 1.0) continue;
            double glob_jump_sq = 0.0;
            for (int ch = 0; ch < C_ch; ++ch) {
              double gl_m = glob_ls_all[ch] / glob_lw_all;
              double gr_m = (all_sum[ch] - glob_ls_all[ch]) / glob_rw_all;
              double d = gr_m - gl_m;
              glob_jump_sq += d * d;
            }

            double loc_ls_all[8] = {}, loc_rs_all[8] = {};
            for (int k = b_L; k <= b; ++k) {
              for (int ch = 0; ch < C_ch; ++ch) loc_ls_all[ch] += bin_sum[static_cast<size_t>(k) * C_ch + ch];
            }
            for (int k = b + 1; k <= b_R; ++k) {
              for (int ch = 0; ch < C_ch; ++ch) loc_rs_all[ch] += bin_sum[static_cast<size_t>(k) * C_ch + ch];
            }
            double loc_jump_sq = 0.0;
            for (int ch = 0; ch < C_ch; ++ch) {
              double d = (loc_rs_all[ch] / loc_rw_all) - (loc_ls_all[ch] / loc_lw_all);
              loc_jump_sq += d * d;
            }
            if (loc_jump_sq < 0.32 * glob_jump_sq) continue;

            double loc_oof_gain = 0.0;
            int loc_pos_folds = 0;
            bool loc_ok = true;
            for (int f = 0; f < K_cv; ++f) {
              double lw = 0.0, rw = 0.0, flw = 0.0, frw = 0.0;
              double l_s[8] = {}, r_s[8] = {}, fl_s[8] = {}, fr_s[8] = {};
              const size_t fb = static_cast<size_t>(f) * 256;
              for (int k = b_L; k <= b; ++k) {
                lw += bin_w[k] - f_bw[fb + k];
                flw += f_bw[fb + k];
                for (int ch = 0; ch < C_ch; ++ch) {
                  l_s[ch] += bin_sum[static_cast<size_t>(k) * C_ch + ch] - f_bs[(fb + k) * C_ch + ch];
                  fl_s[ch] += f_bs[(fb + k) * C_ch + ch];
                }
              }
              for (int k = b + 1; k <= b_R; ++k) {
                rw += bin_w[k] - f_bw[fb + k];
                frw += f_bw[fb + k];
                for (int ch = 0; ch < C_ch; ++ch) {
                  r_s[ch] += bin_sum[static_cast<size_t>(k) * C_ch + ch] - f_bs[(fb + k) * C_ch + ch];
                  fr_s[ch] += f_bs[(fb + k) * C_ch + ch];
                }
              }
              if (lw < 4.0 || rw < 4.0 || (flw + frw) < 1e-9) { loc_ok = false; break; }
              double fg = 0.0;
              double lr_tr_w = lw + rw;
              for (int ch = 0; ch < C_ch; ++ch) {
                double ml_tr = l_s[ch] / lw, mr_tr = r_s[ch] / rw, m0_tr = (l_s[ch] + r_s[ch]) / lr_tr_w;
                double f_imp = (2.0 * (fl_s[ch] * ml_tr + fr_s[ch] * mr_tr - (fl_s[ch] + fr_s[ch]) * m0_tr) -
                                (flw * ml_tr * ml_tr + frw * mr_tr * mr_tr - (flw + frw) * m0_tr * m0_tr));
                fg += f_imp * y_inv_scale;
              }
              if (fg > 0.0) ++loc_pos_folds;
              loc_oof_gain += fg;
            }
            if (loc_ok && loc_pos_folds >= min_pos_folds && loc_oof_gain > 0.35 * min_gain) {
              cuts.push_back({b, ml == 1, 0.5 * (oof_gain_sum + loc_oof_gain), oof_gain_sum});
            }
          }
        }
        std::sort(cuts.begin(), cuts.end(), [](const BinCut& a, const BinCut& c) {
          if (a.g != c.g) return a.g > c.g;
          return a.b < c.b;
        });
        int chosen_b = -1;
        for (const auto& c : cuts) {
          if (chosen_b >= 0) {
            if (nb < 16 || c.raw_glob_g <= 3.0 * min_gain || std::abs(c.b - chosen_b) < std::max(2, nb / 8)) continue;
          }
          double edge_raw = (c.b + 1 < static_cast<int>(cs.edges.size())) ? cs.edges[c.b + 1] : cs.median;
          float thr_z = static_cast<float>(cs.transform_z(edge_raw, gspec.soft_clip_bound));
          CliffSplit cs_new;
          cs_new.col = j;
          cs_new.bin = static_cast<uint8_t>(c.b);
          cs_new.is_cat = false;
          cs_new.miss_left = c.ml;
          cs_new.threshold_z = thr_z;
          cs_new.oof_gain = c.g;
          col_splits[j].push_back(cs_new);
          if (chosen_b < 0) chosen_b = c.b;
          else break;
        }
      }
    }

    std::vector<CliffSplit> flat;
    for (int j = 0; j < D; ++j) {
      for (auto& cs_sp : col_splits[j]) flat.push_back(cs_sp);
    }
    std::sort(flat.begin(), flat.end(), [](const CliffSplit& a, const CliffSplit& b) {
      if (a.oof_gain != b.oof_gain) return a.oof_gain > b.oof_gain;
      if (a.col != b.col) return a.col < b.col;
      return a.bin < b.bin;
    });
    if (static_cast<int>(flat.size()) > M_cap) flat.resize(M_cap);
    cliffs = std::move(flat);
  }

  void extract_cliff_matrix(const EncodedGrid& grid, int N,
                            Eigen::MatrixXf& vals_out,
                            std::vector<uint8_t>& miss_out) const {
    const int M = static_cast<int>(cliffs.size());
    vals_out.resize(N, M);
    miss_out.assign(static_cast<size_t>(N) * M, 0u);
    if (M == 0 || N <= 0) return;

    for (int m = 0; m < M; ++m) {
      const CliffSplit& cf = cliffs[m];
      float* dst = vals_out.col(m).data();
      uint8_t* mdst = miss_out.data() + static_cast<size_t>(m) * N;
      const uint8_t* bc = grid.bin_col(cf.col);
      if (cf.is_cat) {
        for (int i = 0; i < N; ++i) {
          uint8_t b = bc[i];
          bool go_l = (b == kMissingBin) ? cf.miss_left : (b < 64 && (((cf.cat_mask >> b) & 1ULL) != 0ULL));
          dst[i] = go_l ? -1.0f : 1.0f;
          mdst[i] = 1u; // categorical split is already exact hard indicator
        }
      } else {
        const float* zc = grid.z_soft.col(cf.col).data();
        for (int i = 0; i < N; ++i) {
          if (bc[i] == kMissingBin) {
            dst[i] = cf.miss_left ? -1.0f : 1.0f;
            mdst[i] = 1u;
          } else {
            dst[i] = zc[i] - cf.threshold_z;
            mdst[i] = 0u;
          }
        }
      }
    }
  }

  Eigen::MatrixXf build_test_U(const EncodedGrid& grid, int N) const {
    Eigen::MatrixXf U(N, std::max(1, D_in));
    for (int p = 0; p < P_cont; ++p) {
      int j = chan_source_col[p];
      double mu = chan_mean(p), inv_s = chan_inv_std(p);
      float* dst = U.col(p).data();
      if (chan_is_miss[p]) {
        int midx = chan_miss_idx[p];
        const float* mc = (midx >= 0 && midx < grid.n_miss_cols) ? grid.miss_ind.col(midx).data() : nullptr;
        for (int i = 0; i < N; ++i) {
          double v = mc ? static_cast<double>(mc[i]) : 0.0;
          dst[i] = math::soft_clip_f(static_cast<float>((v - mu) * inv_s), 6.0f);
        }
      } else if (chan_is_qnorm[p]) {
        const uint8_t* bc = grid.bin_col(j);
        const float* fc = grid.fracs.col(j).data();
        const double inv_nb = 1.0 / (static_cast<double>(chan_nbins[p]) + 1.0);
        for (int i = 0; i < N; ++i) {
          uint8_t b = bc[i];
          double v = 0.0;
          if (b != kMissingBin) {
            double u = std::clamp((static_cast<double>(b) + static_cast<double>(fc[i]) + 0.5) * inv_nb, 1e-5, 1.0 - 1e-5);
            v = math::norm_inv_cdf(u);
          }
          dst[i] = math::soft_clip_f(static_cast<float>((v - mu) * inv_s), 6.0f);
        }
      } else {
        const float* zc = grid.z_soft.col(j).data();
        for (int i = 0; i < N; ++i) {
          dst[i] = math::soft_clip_f(static_cast<float>((static_cast<double>(zc[i]) - mu) * inv_s), 6.0f);
        }
      }
    }
    if (D_te > 0) {
      Eigen::MatrixXf te_enc = disc_te.encode(grid, false);
      if (te_enc.rows() == N && te_enc.cols() == D_te) {
        U.middleCols(P_cont, D_te) = te_enc;
      } else {
        U.middleCols(P_cont, D_te).setZero();
      }
    }
    return U;
  }

  int macro_design_cols() const noexcept {
    return D_in + 5 * static_cast<int>(macro_spline_cols.size()) + static_cast<int>(macro_pair_a.size()) + 1;
  }

  static Eigen::MatrixXd build_macro_design_with(const Eigen::MatrixXf& U_mat, int d_in,
                                                 const std::vector<int>& sp_cols,
                                                 const std::vector<int>& pa,
                                                 const std::vector<int>& pb) {
    const int N = static_cast<int>(U_mat.rows());
    const int n_sp = static_cast<int>(sp_cols.size());
    const int n_pr = static_cast<int>(pa.size());
    const int M_tot = d_in + 5 * n_sp + n_pr + 1;
    Eigen::MatrixXd Phi(N, M_tot);
    for (int p = 0; p < d_in; ++p) {
      const float* src = U_mat.col(p).data();
      double* dst = Phi.col(p).data();
      for (int i = 0; i < N; ++i) dst[i] = static_cast<double>(src[i]);
    }
    int col_off = d_in;
    constexpr double kKnots[5] = {-1.25, -0.50, 0.0, 0.50, 1.25};
    for (int s = 0; s < n_sp; ++s) {
      const float* src = U_mat.col(sp_cols[s]).data();
      for (int k = 0; k < 5; ++k) {
        const double kn = kKnots[k];
        double* dst = Phi.col(col_off++).data();
        for (int i = 0; i < N; ++i) {
          double v = static_cast<double>(src[i]) - kn;
          dst[i] = (v > 0.0) ? v : 0.0;
        }
      }
    }
    for (int pr = 0; pr < n_pr; ++pr) {
      const float* sa = U_mat.col(pa[pr]).data();
      const float* sb = U_mat.col(pb[pr]).data();
      double* dst = Phi.col(col_off++).data();
      for (int i = 0; i < N; ++i) {
        dst[i] = static_cast<double>(math::soft_clip_f(sa[i] * sb[i], 6.0f));
      }
    }
    Phi.col(col_off).setOnes();
    return Phi;
  }

  Eigen::MatrixXd build_macro_design(const Eigen::MatrixXf& U_mat) const {
    return build_macro_design_with(U_mat, D_in, macro_spline_cols, macro_pair_a, macro_pair_b);
  }

  void compute_working_targets(const Eigen::MatrixXd& eta_mat,
                               const double* y_clean,
                               const double* y_norm,
                               const double* sw,
                               Eigen::MatrixXd& row_curv,
                               Eigen::MatrixXd& row_grad,
                               Eigen::VectorXd& h_bar_out) const {
    const int N = static_cast<int>(eta_mat.rows());
    const bool mc_shared_curv = (cfg.task == TaskType::Multiclass && N > 8000 && out_dim >= 5);
    const int curv_cols = (cfg.task == TaskType::Multiclass && !mc_shared_curv) ? out_dim : 1;
    row_curv.resize(N, curv_cols);
    row_grad.resize(N, out_dim);
    h_bar_out = Eigen::VectorXd::Ones(curv_cols);
    if (N <= 0) return;

    double sum_w = 0.0;
    std::vector<double> sum_h(curv_cols, 0.0);
    std::vector<double> h_floor_mc;
    if (cfg.task == TaskType::Multiclass && !mc_shared_curv) {
      std::vector<double> cls_w(out_dim, 0.0);
      double tot_w = 0.0;
      for (int i = 0; i < N; ++i) {
        double wi = sw ? sw[i] : 1.0;
        int cls = std::clamp(static_cast<int>(std::llround(y_clean[i])), 0, out_dim - 1);
        cls_w[cls] += wi;
        tot_w += wi;
      }
      h_floor_mc.resize(out_dim, 0.01);
      for (int c = 0; c < out_dim; ++c) {
        double pi_c = (cls_w[c] + 0.5) / (tot_w + 0.5 * static_cast<double>(out_dim));
        h_floor_mc[c] = std::clamp(0.25 * pi_c * (1.0 - pi_c), 0.002, 0.04);
      }
    }

    double probs_stack[32];
    std::vector<double> probs_heap;
    double* probs = probs_stack;
    if (cfg.task == TaskType::Multiclass && out_dim > 32) {
      probs_heap.resize(out_dim);
      probs = probs_heap.data();
    }

    for (int i = 0; i < N; ++i) {
      double wi = sw ? sw[i] : 1.0;
      sum_w += wi;
      if (cfg.task == TaskType::Regression) {
        row_curv(i, 0) = wi;
        row_grad(i, 0) = wi * (y_norm[i] - eta_mat(i, 0));
        sum_h[0] += wi;
      } else if (cfg.task == TaskType::Binary) {
        double e = std::clamp(eta_mat(i, 0), -25.0, 25.0);
        double p = 1.0 / (1.0 + std::exp(-e));
        double c_i = std::max(0.025, p * (1.0 - p));
        double h_out = wi * c_i;
        row_curv(i, 0) = h_out;
        row_grad(i, 0) = wi * std::clamp(y_norm[i] - p, -6.0 * c_i, 6.0 * c_i);
        sum_h[0] += h_out;
      } else if (mc_shared_curv) {
        double mx = eta_mat(i, 0);
        for (int c = 1; c < out_dim; ++c) mx = std::max(mx, eta_mat(i, c));
        double sum_e = 0.0;
        for (int c = 0; c < out_dim; ++c) {
          probs[c] = std::exp(std::clamp(eta_mat(i, c) - mx, -60.0, 0.0));
          sum_e += probs[c];
        }
        double inv_s = (sum_e > 0.0) ? (1.0 / sum_e) : (1.0 / static_cast<double>(out_dim));
        double h_tot = 0.0;
        for (int c = 0; c < out_dim; ++c) {
          double p = probs[c] * inv_s;
          probs[c] = p;
          h_tot += p * (1.0 - p);
        }
        double c_i = std::max(0.05, 0.5 * h_tot);
        double h_out = wi * c_i;
        row_curv(i, 0) = h_out;
        int cls = std::clamp(static_cast<int>(std::llround(y_clean[i])), 0, out_dim - 1);
        for (int c = 0; c < out_dim; ++c) {
          double g_ic = ((c == cls) ? 1.0 : 0.0) - probs[c];
          row_grad(i, c) = wi * std::clamp(g_ic, -4.0 * c_i, 4.0 * c_i);
        }
        sum_h[0] += h_out;
      } else {
        double mx = eta_mat(i, 0);
        for (int c = 1; c < out_dim; ++c) mx = std::max(mx, eta_mat(i, c));
        double sum_e = 0.0;
        for (int c = 0; c < out_dim; ++c) {
          probs[c] = std::exp(std::clamp(eta_mat(i, c) - mx, -60.0, 0.0));
          sum_e += probs[c];
        }
        double inv_s = (sum_e > 0.0) ? (1.0 / sum_e) : (1.0 / static_cast<double>(out_dim));
        int cls = std::clamp(static_cast<int>(std::llround(y_clean[i])), 0, out_dim - 1);
        for (int c = 0; c < out_dim; ++c) {
          double p = probs[c] * inv_s;
          double c_ic = std::max(h_floor_mc[c], p * (1.0 - p));
          double h_ic = wi * c_ic;
          row_curv(i, c) = h_ic;
          double g_ic = ((c == cls) ? 1.0 : 0.0) - p;
          row_grad(i, c) = wi * std::clamp(g_ic, -6.0 * c_ic, 6.0 * c_ic);
          sum_h[c] += h_ic;
        }
      }
    }
    for (int c = 0; c < curv_cols; ++c) {
      h_bar_out(c) = std::max(1e-3, (sum_w > 1e-12) ? (sum_h[c] / sum_w) : 1.0);
    }
  }

  void fit_macro_and_working_targets(const Eigen::MatrixXf& U_all,
                                     const std::vector<int>& chan_order,
                                     const double* y_clean,
                                     const double* y_norm,
                                     const std::vector<int>& fold_of,
                                     int K_cv,
                                     const double* sw,
                                     Eigen::MatrixXd& macro_oof_eta,
                                     Eigen::MatrixXd& row_curv,
                                     Eigen::MatrixXd& row_grad,
                                     Eigen::VectorXd& h_bar_out,
                                     int K_act_in = -1) {
    const int N = static_cast<int>(U_all.rows());
    const int K_act = (K_act_in > 0) ? std::clamp(K_act_in, 1, K_cv) : K_cv;
    macro_spline_cols.clear();
    macro_pair_a.clear();
    macro_pair_b.clear();
    W_macro = Eigen::MatrixXd::Zero(D_in + 1, out_dim);
    for (int c = 0; c < out_dim; ++c) {
      W_macro(D_in, c) = (cfg.task == TaskType::Regression) ? 0.0 : prior_logits[c];
    }

    macro_oof_eta.resize(N, out_dim);
    for (int c = 0; c < out_dim; ++c) {
      macro_oof_eta.col(c).setConstant((cfg.task == TaskType::Regression) ? 0.0 : prior_logits[c]);
    }
    if (D_in == 0) {
      compute_working_targets(macro_oof_eta, y_clean, y_norm, sw, row_curv, row_grad, h_bar_out);
      return;
    }

    std::vector<std::vector<int>> tr_r(K_act), va_r(K_act);
    std::vector<int> eval_rows, rest_rows;
    eval_rows.reserve(N);
    for (int i = 0; i < N; ++i) {
      int fi = fold_of[i];
      if (fi < K_act) {
        eval_rows.push_back(i);
        va_r[fi].push_back(i);
      } else {
        rest_rows.push_back(i);
      }
      for (int f = 0; f < K_act; ++f) {
        if (f != fi) tr_r[f].push_back(i);
      }
    }

    auto solve_macro_blocks = [&](const std::vector<Eigen::MatrixXd>& Phi_blks,
                                  const std::vector<std::vector<double>>& y_blks,
                                  const std::vector<std::vector<double>>& sw_blks,
                                  int skip_blk,
                                  const std::vector<double>& pen_mult,
                                  double lam) -> Eigen::MatrixXd {
      const int n_blks = static_cast<int>(Phi_blks.size());
      const int M_c = (n_blks > 0) ? static_cast<int>(Phi_blks[0].cols()) : (D_in + 1);
      const bool has_sw = !sw_blks.empty();
      Eigen::MatrixXd W = Eigen::MatrixXd::Zero(M_c, out_dim);
      constexpr int kChunk = 4096;

      if (cfg.task == TaskType::Regression) {
        Eigen::MatrixXd A = Eigen::MatrixXd::Zero(M_c, M_c);
        Eigen::VectorXd b = Eigen::VectorXd::Zero(M_c);
        Eigen::MatrixXd Xw_ch(kChunk, M_c);
        Eigen::VectorXd yw_ch(kChunk);
        bool first_ch = true;
        for (int bi = 0; bi < n_blks; ++bi) {
          if (bi == skip_blk) continue;
          const Eigen::MatrixXd& Pb = Phi_blks[bi];
          const int nb_tot = static_cast<int>(Pb.rows());
          if (nb_tot <= 0) continue;
          const double* yb = y_blks[bi].data();
          const double* swb = has_sw ? sw_blks[bi].data() : nullptr;
          for (int r0 = 0; r0 < nb_tot; r0 += kChunk) {
            const int nc = std::min(kChunk, nb_tot - r0);
            if (swb) {
              double sqw_buf[kChunk];
              for (int r = 0; r < nc; ++r) {
                double sqw = std::sqrt(swb[r0 + r]);
                sqw_buf[r] = sqw;
                yw_ch(r) = sqw * yb[r0 + r];
              }
              for (int m = 0; m < M_c; ++m) {
                const double* src = Pb.col(m).data() + r0;
                double* dst = Xw_ch.data() + static_cast<size_t>(m) * nc;
                for (int r = 0; r < nc; ++r) dst[r] = sqw_buf[r] * src[r];
              }
              math::syrk_f64_lower(true, M_c, nc, Xw_ch.data(), nc, A.data(), M_c, 1.0, first_ch ? 0.0 : 1.0);
              math::gemv_f64_raw(true, nc, M_c, Xw_ch.data(), nc, yw_ch.data(), b.data(), 1.0, first_ch ? 0.0 : 1.0);
            } else {
              math::syrk_f64_lower(true, M_c, nc, Pb.data() + r0, nb_tot, A.data(), M_c, 1.0, first_ch ? 0.0 : 1.0);
              math::gemv_f64_raw(true, nc, M_c, Pb.data() + r0, nb_tot, yb + r0, b.data(), 1.0, first_ch ? 0.0 : 1.0);
            }
            first_ch = false;
          }
        }
        math::mirror_lower_to_upper(M_c, A.data(), M_c);
        for (int m = 0; m < M_c - 1; ++m) A(m, m) += lam * pen_mult[m];
        A(M_c - 1, M_c - 1) += 1e-4;
        W.col(0) = A.llt().solve(b);
        return W;
      }

      for (int c = 0; c < out_dim; ++c) W(M_c - 1, c) = prior_logits[c];
      if (cfg.task == TaskType::Binary) {
        Eigen::MatrixXd A(M_c, M_c);
        Eigen::VectorXd rhs(M_c);
        Eigen::MatrixXd Xw_ch(kChunk, M_c);
        double eta_ch[kChunk], arg_buf[kChunk], exp_buf[kChunk], sqh_buf[kChunk], z_ch[kChunk];
        for (int it = 0; it < 4; ++it) {
          A.setZero();
          rhs.setZero();
          bool first_ch = true;
          for (int bi = 0; bi < n_blks; ++bi) {
            if (bi == skip_blk) continue;
            const Eigen::MatrixXd& Pb = Phi_blks[bi];
            const int nb_tot = static_cast<int>(Pb.rows());
            if (nb_tot <= 0) continue;
            const double* yb = y_blks[bi].data();
            const double* swb = has_sw ? sw_blks[bi].data() : nullptr;
            for (int r0 = 0; r0 < nb_tot; r0 += kChunk) {
              const int nc = std::min(kChunk, nb_tot - r0);
              math::gemv_f64_raw(false, nc, M_c, Pb.data() + r0, nb_tot, W.col(0).data(), eta_ch, 1.0, 0.0);
              for (int r = 0; r < nc; ++r) arg_buf[r] = -std::clamp(eta_ch[r], -25.0, 25.0);
              math::vexp_f64(nc, arg_buf, exp_buf);
              for (int r = 0; r < nc; ++r) {
                double wi = swb ? swb[r0 + r] : 1.0;
                double p = 1.0 / (1.0 + exp_buf[r]);
                double h = wi * std::max(1e-4, p * (1.0 - p));
                double sqh = std::sqrt(h);
                sqh_buf[r] = sqh;
                z_ch[r] = (wi * (yb[r0 + r] - p) + h * eta_ch[r]) / sqh;
              }
              for (int m = 0; m < M_c; ++m) {
                const double* src = Pb.col(m).data() + r0;
                double* dst = Xw_ch.data() + static_cast<size_t>(m) * nc;
                for (int r = 0; r < nc; ++r) dst[r] = sqh_buf[r] * src[r];
              }
              math::syrk_f64_lower(true, M_c, nc, Xw_ch.data(), nc, A.data(), M_c, 1.0, first_ch ? 0.0 : 1.0);
              math::gemv_f64_raw(true, nc, M_c, Xw_ch.data(), nc, z_ch, rhs.data(), 1.0, first_ch ? 0.0 : 1.0);
              first_ch = false;
            }
          }
          math::mirror_lower_to_upper(M_c, A.data(), M_c);
          for (int m = 0; m < M_c - 1; ++m) A(m, m) += lam * pen_mult[m];
          A(M_c - 1, M_c - 1) += 1e-4;
          W.col(0) = A.llt().solve(rhs);
        }
        return W;
      }

      // Multiclass IRLS with cblas_dsyrk + chunked vectorized softmax
      const int C = out_dim;
      std::vector<Eigen::MatrixXd> eta_blks(n_blks), probs_blks(n_blks);
      std::vector<std::vector<int>> cls_blks(n_blks);
      for (int bi = 0; bi < n_blks; ++bi) {
        if (bi == skip_blk) continue;
        const int nb_tot = static_cast<int>(Phi_blks[bi].rows());
        eta_blks[bi].resize(nb_tot, C);
        probs_blks[bi].resize(nb_tot, C);
        cls_blks[bi].resize(nb_tot);
        const double* yb = y_blks[bi].data();
        for (int r = 0; r < nb_tot; ++r) {
          cls_blks[bi][r] = std::clamp(static_cast<int>(std::llround(yb[r])), 0, C - 1);
        }
      }
      auto mc_pen_obj = [&](const Eigen::MatrixXd& W_cand, const std::vector<double>& lam_c_vec) -> double {
        double obj = 0.0;
        constexpr int kVec = 512;
        double max_e[kVec], se_b[kVec], arg_b[kVec], exp_b[kVec], lse_b[kVec];
        Eigen::MatrixXd eta_ch(kVec, C);
        for (int bi = 0; bi < n_blks; ++bi) {
          if (bi == skip_blk) continue;
          const Eigen::MatrixXd& Pb = Phi_blks[bi];
          const int nb_tot = static_cast<int>(Pb.rows());
          if (nb_tot <= 0) continue;
          const double* swb = has_sw ? sw_blks[bi].data() : nullptr;
          const int* cb = cls_blks[bi].data();
          for (int r0 = 0; r0 < nb_tot; r0 += kVec) {
            const int cn = std::min(kVec, nb_tot - r0);
            math::gemm_f64_raw(false, false, cn, C, M_c, Pb.data() + r0, nb_tot,
                               W_cand.data(), M_c, eta_ch.data(), kVec, 1.0, 0.0);
            for (int r = 0; r < cn; ++r) max_e[r] = eta_ch(r, 0);
            for (int c = 1; c < C; ++c) {
              const double* ec = eta_ch.col(c).data();
              for (int r = 0; r < cn; ++r) if (ec[r] > max_e[r]) max_e[r] = ec[r];
            }
            for (int r = 0; r < cn; ++r) se_b[r] = 0.0;
            for (int c = 0; c < C; ++c) {
              const double* ec = eta_ch.col(c).data();
              for (int r = 0; r < cn; ++r) arg_b[r] = std::clamp(ec[r] - max_e[r], -60.0, 0.0);
              math::vexp_f64(cn, arg_b, exp_b);
              for (int r = 0; r < cn; ++r) se_b[r] += exp_b[r];
            }
            for (int r = 0; r < cn; ++r) arg_b[r] = std::max(1e-30, se_b[r]);
            math::vlog_f64(cn, arg_b, lse_b);
            for (int r = 0; r < cn; ++r) {
              double wi = swb ? swb[r0 + r] : 1.0;
              int cls = cb[r0 + r];
              obj += wi * (lse_b[r] - (eta_ch(r, cls) - max_e[r]));
            }
          }
        }
        for (int c = 0; c < C; ++c) {
          double lc = lam_c_vec[c];
          for (int m = 0; m < M_c - 1; ++m) obj += 0.5 * lc * pen_mult[m] * W_cand(m, c) * W_cand(m, c);
        }
        return obj;
      };

      Eigen::MatrixXd Xw_ch(kChunk, M_c);
      Eigen::MatrixXd A_c(M_c, M_c);
      Eigen::VectorXd rhs_c(M_c);
      double sqh_buf[kChunk], z_ch[kChunk];
      const double h_floor_c = std::max(0.025, 0.45 / static_cast<double>(C));
      for (int it = 0; it < 4; ++it) {
        for (int bi = 0; bi < n_blks; ++bi) {
          if (bi == skip_blk) continue;
          const Eigen::MatrixXd& Pb = Phi_blks[bi];
          const int nb_tot = static_cast<int>(Pb.rows());
          if (nb_tot <= 0) continue;
          math::gemm_f64_raw(false, false, nb_tot, C, M_c, Pb.data(), nb_tot,
                             W.data(), M_c, eta_blks[bi].data(), nb_tot, 1.0, 0.0);
          constexpr int kVec = 512;
          double max_e[kVec], se_b[kVec], arg_b[kVec];
          for (int r0 = 0; r0 < nb_tot; r0 += kVec) {
            const int cn = std::min(kVec, nb_tot - r0);
            const double* e0 = eta_blks[bi].col(0).data() + r0;
            for (int r = 0; r < cn; ++r) max_e[r] = e0[r];
            for (int c = 1; c < C; ++c) {
              const double* ec = eta_blks[bi].col(c).data() + r0;
              for (int r = 0; r < cn; ++r) if (ec[r] > max_e[r]) max_e[r] = ec[r];
            }
            for (int r = 0; r < cn; ++r) se_b[r] = 0.0;
            for (int c = 0; c < C; ++c) {
              const double* ec = eta_blks[bi].col(c).data() + r0;
              double* pc = probs_blks[bi].col(c).data() + r0;
              for (int r = 0; r < cn; ++r) arg_b[r] = std::clamp(ec[r] - max_e[r], -60.0, 0.0);
              math::vexp_f64(cn, arg_b, pc);
              for (int r = 0; r < cn; ++r) se_b[r] += pc[r];
            }
            for (int r = 0; r < cn; ++r) se_b[r] = (se_b[r] > 0.0) ? (1.0 / se_b[r]) : (1.0 / static_cast<double>(C));
            for (int c = 0; c < C; ++c) {
              double* pc = probs_blks[bi].col(c).data() + r0;
              for (int r = 0; r < cn; ++r) pc[r] *= se_b[r];
            }
          }
        }

        Eigen::MatrixXd W_prev = W;
        Eigen::MatrixXd W_new(M_c, C);
        std::vector<double> lam_c_vec(C, lam);
        for (int c = 0; c < C; ++c) {
          A_c.setZero();
          rhs_c.setZero();
          double sum_hc = 0.0, sum_w = 0.0;
          bool first_ch = true;
          for (int bi = 0; bi < n_blks; ++bi) {
            if (bi == skip_blk) continue;
            const Eigen::MatrixXd& Pb = Phi_blks[bi];
            const int nb_tot = static_cast<int>(Pb.rows());
            if (nb_tot <= 0) continue;
            const double* swb = has_sw ? sw_blks[bi].data() : nullptr;
            const double* pc = probs_blks[bi].col(c).data();
            const double* ec = eta_blks[bi].col(c).data();
            const int* cb = cls_blks[bi].data();
            for (int r0 = 0; r0 < nb_tot; r0 += kChunk) {
              const int nc = std::min(kChunk, nb_tot - r0);
              for (int r = 0; r < nc; ++r) {
                int idx = r0 + r;
                double wi = swb ? swb[idx] : 1.0;
                double p = pc[idx];
                double c_ic = std::max(h_floor_c, p * (1.0 - p));
                double h_ic = wi * c_ic;
                double sqh = std::sqrt(h_ic);
                double g_ic = ((c == cb[idx]) ? 1.0 : 0.0) - p;
                double step = std::clamp(g_ic / c_ic, -4.0, 4.0);
                sqh_buf[r] = sqh;
                z_ch[r] = sqh * (ec[idx] + step);
                sum_hc += h_ic;
                sum_w += wi;
              }
              for (int m = 0; m < M_c; ++m) {
                const double* src = Pb.col(m).data() + r0;
                double* dst = Xw_ch.data() + static_cast<size_t>(m) * nc;
                for (int r = 0; r < nc; ++r) dst[r] = sqh_buf[r] * src[r];
              }
              math::syrk_f64_lower(true, M_c, nc, Xw_ch.data(), nc, A_c.data(), M_c, 1.0, first_ch ? 0.0 : 1.0);
              math::gemv_f64_raw(true, nc, M_c, Xw_ch.data(), nc, z_ch, rhs_c.data(), 1.0, first_ch ? 0.0 : 1.0);
              first_ch = false;
            }
          }
          math::mirror_lower_to_upper(M_c, A_c.data(), M_c);
          double mean_hc = (sum_w > 1e-12) ? (sum_hc / sum_w) : 0.25;
          double lam_c = lam * std::clamp(4.0 * mean_hc, 0.05, 1.0);
          lam_c_vec[c] = lam_c;
          for (int m = 0; m < M_c - 1; ++m) A_c(m, m) += lam_c * pen_mult[m];
          A_c(M_c - 1, M_c - 1) += 1e-4;
          W_new.col(c) = A_c.llt().solve(rhs_c);
        }
        for (int m = 0; m < M_c; ++m) W_new.row(m).array() -= W_new.row(m).mean();
        double obj_prev = mc_pen_obj(W_prev, lam_c_vec);
        double obj_new = mc_pen_obj(W_new, lam_c_vec);
        if (std::isfinite(obj_new) && obj_new <= obj_prev + 1e-9) {
          W = std::move(W_new);
        } else {
          bool accepted_bt = false;
          Eigen::MatrixXd W_bt = W_new;
          for (int bt = 0; bt < 2; ++bt) {
            W_bt = 0.5 * W_prev + 0.5 * W_bt;
            double obj_bt = mc_pen_obj(W_bt, lam_c_vec);
            if (std::isfinite(obj_bt) && obj_bt <= obj_prev + 1e-9) {
              W = std::move(W_bt);
              accepted_bt = true;
              break;
            }
          }
          if (!accepted_bt) {
            W = W_prev;
            break;
          }
        }
      }
      return W;
    };

    const double* y_eval_ptr = (cfg.task == TaskType::Regression) ? y_norm : y_clean;
    const int N_ev = static_cast<int>(eval_rows.size());
    std::vector<double> y_ev(N_ev), sw_ev;
    if (sw) sw_ev.resize(N_ev);
    for (int k = 0; k < N_ev; ++k) {
      int r = eval_rows[k];
      y_ev[k] = y_eval_ptr[r];
      if (sw) sw_ev[k] = sw[r];
    }
    const double* sw_ev_ptr = sw ? sw_ev.data() : nullptr;

    const int n_blks_cv = rest_rows.empty() ? K_act : (K_act + 1);
    std::vector<const std::vector<int>*> blk_row_ptrs(n_blks_cv);
    for (int f = 0; f < K_act; ++f) blk_row_ptrs[f] = &va_r[f];
    if (!rest_rows.empty()) blk_row_ptrs[K_act] = &rest_rows;
    std::vector<std::vector<double>> y_blks_cv(n_blks_cv);
    std::vector<std::vector<double>> sw_blks_cv;
    if (sw) sw_blks_cv.resize(n_blks_cv);
    for (int bi = 0; bi < n_blks_cv; ++bi) {
      const auto& br = *blk_row_ptrs[bi];
      const int nb = static_cast<int>(br.size());
      y_blks_cv[bi].resize(nb);
      if (sw) sw_blks_cv[bi].resize(nb);
      for (int k = 0; k < nb; ++k) {
        y_blks_cv[bi][k] = y_eval_ptr[br[k]];
        if (sw) sw_blks_cv[bi][k] = sw[br[k]];
      }
    }

    auto gather_ev_eta = [&](const Eigen::MatrixXd& full_eta) -> Eigen::MatrixXd {
      if (K_act == K_cv) return full_eta;
      Eigen::MatrixXd out(N_ev, out_dim);
      for (int k = 0; k < N_ev; ++k) out.row(k) = full_eta.row(eval_rows[k]);
      return out;
    };

    Eigen::MatrixXd const_oof = macro_oof_eta;
    Eigen::MatrixXd best_oof_ev = gather_ev_eta(macro_oof_eta);
    double best_loss = math::compute_task_loss_from_eta(cfg.task, N_ev, out_dim, best_oof_ev.data(), y_ev.data(), sw_ev_ptr);
    Eigen::MatrixXd best_oof = macro_oof_eta;
    double best_lam = -1.0;
    std::vector<int> best_sp, best_pa, best_pb;
    bool found_any = false;

    auto search_basis = [&](const std::vector<int>& sp, const std::vector<int>& pa,
                            const std::vector<int>& pb, const std::vector<double>& lams) {
      Eigen::MatrixXd Phi = build_macro_design_with(U_all, D_in, sp, pa, pb);
      const int M_c = static_cast<int>(Phi.cols());
      std::vector<double> pen_mult(M_c, 1.0);
      int sp_end = D_in + 5 * static_cast<int>(sp.size());
      for (int m = D_in; m < sp_end; ++m) pen_mult[m] = 3.0;
      for (int m = sp_end; m < M_c - 1; ++m) pen_mult[m] = 6.0;
      pen_mult[M_c - 1] = 0.0;

      // Partition Phi once per basis into fold-contiguous blocks (stride-1 column gather)
      std::vector<Eigen::MatrixXd> Phi_blks(n_blks_cv);
      for (int bi = 0; bi < n_blks_cv; ++bi) {
        Phi_blks[bi].resize(static_cast<int>(blk_row_ptrs[bi]->size()), M_c);
      }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (M_c >= 8 && N >= 256)
#endif
      for (int m = 0; m < M_c; ++m) {
        const double* src = Phi.col(m).data();
        for (int bi = 0; bi < n_blks_cv; ++bi) {
          const auto& br = *blk_row_ptrs[bi];
          const int nb = static_cast<int>(br.size());
          double* dst = Phi_blks[bi].col(m).data();
          for (int k = 0; k < nb; ++k) dst[k] = src[br[k]];
        }
      }

      const int n_lams = static_cast<int>(lams.size());
      std::vector<Eigen::MatrixXd> cand_oofs(n_lams, Eigen::MatrixXd(N, out_dim));

      if (cfg.task == TaskType::Regression) {
        // Precompute G_va[bi] and b_va[bi] ONCE per basis via parallel cblas_dsyrk, then reuse G_all - G_va[f] across all lambdas!
        std::vector<Eigen::MatrixXd> G_blk(n_blks_cv, Eigen::MatrixXd::Zero(M_c, M_c));
        std::vector<Eigen::VectorXd> b_blk(n_blks_cv, Eigen::VectorXd::Zero(M_c));
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n_blks_cv >= 2 && N >= 256)
#endif
        for (int bi = 0; bi < n_blks_cv; ++bi) {
          const Eigen::MatrixXd& Pb = Phi_blks[bi];
          const int nb = static_cast<int>(Pb.rows());
          if (nb <= 0) continue;
          const double* yb = y_blks_cv[bi].data();
          if (sw) {
            constexpr int kChunk = 4096;
            Eigen::MatrixXd Xw_ch(std::min(kChunk, nb), M_c);
            Eigen::VectorXd yw_ch(std::min(kChunk, nb));
            const double* swb = sw_blks_cv[bi].data();
            bool first_ch = true;
            for (int r0 = 0; r0 < nb; r0 += kChunk) {
              const int nc = std::min(kChunk, nb - r0);
              double sqw_buf[kChunk];
              for (int r = 0; r < nc; ++r) {
                double sqw = std::sqrt(swb[r0 + r]);
                sqw_buf[r] = sqw;
                yw_ch(r) = sqw * yb[r0 + r];
              }
              for (int m = 0; m < M_c; ++m) {
                const double* src = Pb.col(m).data() + r0;
                double* dst = Xw_ch.data() + static_cast<size_t>(m) * nc;
                for (int r = 0; r < nc; ++r) dst[r] = sqw_buf[r] * src[r];
              }
              math::syrk_f64_lower(true, M_c, nc, Xw_ch.data(), nc, G_blk[bi].data(), M_c, 1.0, first_ch ? 0.0 : 1.0);
              math::gemv_f64_raw(true, nc, M_c, Xw_ch.data(), nc, yw_ch.data(), b_blk[bi].data(), 1.0, first_ch ? 0.0 : 1.0);
              first_ch = false;
            }
          } else {
            math::syrk_f64_lower(true, M_c, nb, Pb.data(), nb, G_blk[bi].data(), M_c, 1.0, 0.0);
            math::gemv_f64_raw(true, nb, M_c, Pb.data(), nb, yb, b_blk[bi].data(), 1.0, 0.0);
          }
          math::mirror_lower_to_upper(M_c, G_blk[bi].data(), M_c);
        }
        Eigen::MatrixXd G_all = Eigen::MatrixXd::Zero(M_c, M_c);
        Eigen::VectorXd b_all = Eigen::VectorXd::Zero(M_c);
        for (int bi = 0; bi < n_blks_cv; ++bi) {
          G_all.noalias() += G_blk[bi];
          b_all.noalias() += b_blk[bi];
        }
        std::vector<Eigen::MatrixXd> G_tr(K_act);
        std::vector<Eigen::VectorXd> b_tr(K_act);
        for (int f = 0; f < K_act; ++f) {
          G_tr[f] = G_all - G_blk[f];
          b_tr[f] = b_all - b_blk[f];
        }

        // Solve all (lambda, fold) Cholesky systems in parallel and batch-predict OOF via GEMM
        std::vector<Eigen::MatrixXd> W_fold_all(K_act, Eigen::MatrixXd::Zero(M_c, n_lams));
        const int n_jobs = n_lams * K_act;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n_jobs >= 2 && M_c >= 16)
#endif
        for (int job = 0; job < n_jobs; ++job) {
          int li = job / K_act;
          int f = job % K_act;
          double lam = lams[li];
          Eigen::MatrixXd A = G_tr[f];
          for (int m = 0; m < M_c - 1; ++m) A(m, m) += lam * pen_mult[m];
          A(M_c - 1, M_c - 1) += 1e-4;
          W_fold_all[f].col(li) = A.llt().solve(b_tr[f]);
        }

        std::vector<Eigen::MatrixXd> pred_va(K_act);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (K_act >= 2 && N >= 256)
#endif
        for (int f = 0; f < K_act; ++f) {
          int nf = static_cast<int>(Phi_blks[f].rows());
          pred_va[f].resize(nf, n_lams);
          if (nf > 0) {
            math::gemm_f64_raw(false, false, nf, n_lams, M_c, Phi_blks[f].data(), nf,
                               W_fold_all[f].data(), M_c, pred_va[f].data(), nf, 1.0, 0.0);
          }
        }
        Eigen::MatrixXd pred_rest;
        if (!rest_rows.empty()) {
          Eigen::MatrixXd W_mean_all = Eigen::MatrixXd::Zero(M_c, n_lams);
          for (int f = 0; f < K_act; ++f) W_mean_all.noalias() += W_fold_all[f];
          W_mean_all /= static_cast<double>(K_act);
          int nr = static_cast<int>(Phi_blks[K_act].rows());
          pred_rest.resize(nr, n_lams);
          math::gemm_f64_raw(false, false, nr, n_lams, M_c, Phi_blks[K_act].data(), nr,
                             W_mean_all.data(), M_c, pred_rest.data(), nr, 1.0, 0.0);
        }
        for (int li = 0; li < n_lams; ++li) {
          double* dst = cand_oofs[li].col(0).data();
          for (int f = 0; f < K_act; ++f) {
            const auto& vr = va_r[f];
            const double* src = pred_va[f].col(li).data();
            for (size_t k = 0; k < vr.size(); ++k) dst[vr[k]] = src[k];
          }
          if (!rest_rows.empty()) {
            const double* src = pred_rest.col(li).data();
            for (size_t k = 0; k < rest_rows.size(); ++k) dst[rest_rows[k]] = src[k];
          }
        }
      } else {
        // Binary / Multiclass: parallelize across all (lambda, fold) solves with OpenMP
        const int n_jobs = n_lams * K_act;
        std::vector<Eigen::MatrixXd> W_jobs(n_jobs);
        std::vector<Eigen::MatrixXd> pred_jobs(n_jobs);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) if (n_jobs >= 2 && N >= 128)
#endif
        for (int job = 0; job < n_jobs; ++job) {
          int li = job / K_act;
          int f = job % K_act;
          Eigen::MatrixXd Wf = solve_macro_blocks(Phi_blks, y_blks_cv, sw_blks_cv, f, pen_mult, lams[li]);
          int nf = static_cast<int>(Phi_blks[f].rows());
          pred_jobs[job].resize(nf, out_dim);
          if (nf > 0) {
            math::gemm_f64_raw(false, false, nf, out_dim, M_c, Phi_blks[f].data(), nf,
                               Wf.data(), M_c, pred_jobs[job].data(), nf, 1.0, 0.0);
          }
          W_jobs[job] = std::move(Wf);
        }
        for (int li = 0; li < n_lams; ++li) {
          Eigen::MatrixXd W_sum = Eigen::MatrixXd::Zero(M_c, out_dim);
          for (int f = 0; f < K_act; ++f) {
            int job = li * K_act + f;
            W_sum.noalias() += W_jobs[job];
            const auto& vr = va_r[f];
            const Eigen::MatrixXd& pj = pred_jobs[job];
            for (int c = 0; c < out_dim; ++c) {
              double* dst = cand_oofs[li].col(c).data();
              const double* src = pj.col(c).data();
              for (size_t k = 0; k < vr.size(); ++k) dst[vr[k]] = src[k];
            }
          }
          if (!rest_rows.empty()) {
            Eigen::MatrixXd W_mean = W_sum / static_cast<double>(K_act);
            int nr = static_cast<int>(Phi_blks[K_act].rows());
            Eigen::MatrixXd pr(nr, out_dim);
            math::gemm_f64_raw(false, false, nr, out_dim, M_c, Phi_blks[K_act].data(), nr,
                               W_mean.data(), M_c, pr.data(), nr, 1.0, 0.0);
            for (int c = 0; c < out_dim; ++c) {
              double* dst = cand_oofs[li].col(c).data();
              const double* src = pr.col(c).data();
              for (size_t k = 0; k < rest_rows.size(); ++k) dst[rest_rows[k]] = src[k];
            }
          }
        }
      }

      // Strictly preserve original sequential lambda selection order
      for (int li = 0; li < n_lams; ++li) {
        Eigen::MatrixXd cand_ev = gather_ev_eta(cand_oofs[li]);
        double lc = math::compute_task_loss_from_eta(cfg.task, N_ev, out_dim, cand_ev.data(), y_ev.data(), sw_ev_ptr);
        if (std::isfinite(lc) && lc < best_loss) {
          math::PairedOOFResult pr = math::eval_paired_oof_improvement(
              cfg.task, N_ev, out_dim, best_oof_ev.data(), cand_ev.data(), y_ev.data(), 1.0, 1.0, sw_ev_ptr);
          double req_t = found_any ? 1.00 : 0.80;
          if (pr.mean_d > 0.0 && pr.t_stat > req_t) {
            best_loss = lc;
            best_oof = std::move(cand_oofs[li]);
            best_oof_ev = std::move(cand_ev);
            best_lam = lams[li];
            best_sp = sp;
            best_pa = pa;
            best_pb = pb;
            found_any = true;
          }
        }
      }
    };

    // Basis 0: Pure linear/logistic macro
    search_basis({}, {}, {}, {0.5, 2.0, 8.0, 32.0, 128.0, 512.0, 2048.0});

    // Basis 1: 1D quantile-hinge splines only; Basis 2: splines + distinct-source bilinear pairs
    if (N >= 70 && D_in > 0) {
      std::vector<int> sp_cols;
      const int sp_cap = std::min(16, N / 25);
      for (int p : chan_order) {
        if (static_cast<int>(sp_cols.size()) >= sp_cap) break;
        if (p < P_cont && !chan_is_miss[p] && chan_nbins[p] >= 8) {
          sp_cols.push_back(p);
        }
      }
      if (!sp_cols.empty()) {
        search_basis(sp_cols, {}, {}, {2.0, 8.0, 32.0, 128.0, 512.0, 2048.0});
      }
      std::vector<int> pa, pb;
      const int K_int = (N >= 140) ? std::min(static_cast<int>(chan_order.size()), (N >= 450 ? 8 : 5)) : 0;
      for (int a = 0; a < K_int; ++a) {
        for (int b = a + 1; b < K_int; ++b) {
          pa.push_back(chan_order[a]);
          pb.push_back(chan_order[b]);
        }
      }
      if (!pa.empty()) {
        search_basis(sp_cols, pa, pb, {4.0, 16.0, 64.0, 256.0, 1024.0, 4096.0});
      }
    }

    if (best_lam > 0.0) {
      macro_spline_cols = std::move(best_sp);
      macro_pair_a = std::move(best_pa);
      macro_pair_b = std::move(best_pb);
      macro_oof_eta = std::move(best_oof);

      Eigen::MatrixXd Phi_all = build_macro_design(U_all);
      const int M_c = static_cast<int>(Phi_all.cols());
      std::vector<double> pen_mult(M_c, 1.0);
      int sp_end = D_in + 5 * static_cast<int>(macro_spline_cols.size());
      for (int m = D_in; m < sp_end; ++m) pen_mult[m] = 3.0;
      for (int m = sp_end; m < M_c - 1; ++m) pen_mult[m] = 6.0;
      pen_mult[M_c - 1] = 0.0;

      std::vector<Eigen::MatrixXd> all_phi_blk(1);
      all_phi_blk[0] = std::move(Phi_all);
      std::vector<std::vector<double>> all_y_blk(1, std::vector<double>(y_eval_ptr, y_eval_ptr + N));
      std::vector<std::vector<double>> all_sw_blk;
      if (sw) all_sw_blk.emplace_back(sw, sw + N);
      W_macro = solve_macro_blocks(all_phi_blk, all_y_blk, all_sw_blk, -1, pen_mult, best_lam);
    }

    compute_working_targets(macro_oof_eta, y_clean, y_norm, sw, row_curv, row_grad, h_bar_out);
  }

  double estimate_initial_scale(const Eigen::MatrixXf& U_all, int C_nom,
                                const std::vector<uint16_t>& all_nom_slots,
                                const std::vector<float>& all_nom_rho,
                                const std::vector<int>& fold_of,
                                const std::vector<int>& lm_idx, int k_target, double bw_mult) const {
    const int R = static_cast<int>(lm_idx.size());
    const int Q = std::min(R, 160);
    if (Q <= 2 || D_in == 0) return 1.0 / std::max(0.25, bw_mult);
    std::vector<double> gap_d2;
    gap_d2.reserve(Q);

    for (int qi = 0; qi < Q; ++qi) {
      int q = lm_idx[static_cast<size_t>((qi * R) / Q)];
      int qf = fold_of[q];
      std::vector<double> dists;
      dists.reserve(R);
      for (int j = 0; j < R; ++j) {
        int a = lm_idx[j];
        if (fold_of[a] == qf) continue;
        double d2 = 0.0;
        for (int p = 0; p < P_cont; ++p) {
          double w = eb_gate(p);
          double diff = static_cast<double>(U_all(q, p) - U_all(a, p));
          d2 += w * w * diff * diff;
        }
        for (int t = 0; t < D_te; ++t) {
          double diff = static_cast<double>(U_all(q, P_cont + t) - U_all(a, P_cont + t));
          d2 += diff * diff;
        }
        if (d2 > 1e-8) dists.push_back(d2);
      }
      if (static_cast<int>(dists.size()) > 1) {
        double d_min = *std::min_element(dists.begin(), dists.end());
        int pos = std::clamp(k_target, 1, static_cast<int>(dists.size()) - 1);
        std::nth_element(dists.begin(), dists.begin() + pos, dists.end());
        double gap = dists[pos] - d_min;
        if (gap > 1e-6) gap_d2.push_back(gap);
      }
    }
    if (gap_d2.empty()) return 1.0 / std::max(0.25, bw_mult);
    std::nth_element(gap_d2.begin(), gap_d2.begin() + gap_d2.size() / 2, gap_d2.end());
    double med_gap = gap_d2[gap_d2.size() / 2];
    double target_gap = 2.2 / std::max(0.2, bw_mult * bw_mult);
    (void)C_nom; (void)all_nom_slots; (void)all_nom_rho;
    return std::clamp(std::sqrt(target_gap / std::max(1e-4, med_gap)), 0.05, 8.0);
  }

  void calibrate_head_d_ref(GLTHead& H,
                            const Eigen::MatrixXf& U_pool,
                            const Eigen::MatrixXf& cliff_pool,
                            const std::vector<uint8_t>& cmiss_pool,
                            const std::vector<uint16_t>& nom_s_pool,
                            const std::vector<float>& nom_r_pool,
                            const std::vector<int>& fold_pool,
                            const std::vector<int>& lm_idx) const {
    const int R_sub = static_cast<int>(lm_idx.size());
    if (D_in < 20 || R_sub <= 1 || U_pool.rows() <= 1) {
      H.d_ref = 0.0f;
      return;
    }
    const int N_pool = static_cast<int>(U_pool.rows());
    const int M_cliff = static_cast<int>(cliffs.size());
    const int C_nom = static_cast<int>(nom_chans.size());
    Eigen::MatrixXf U_sub, cliff_sub, Psi_sub;
    std::vector<uint8_t> cmiss_sub;
    std::vector<uint16_t> nom_s_sub;
    std::vector<float> nom_r_sub;
    Eigen::VectorXf sq_sub;
    gather_rows_subset(U_pool, lm_idx, U_sub);
    gather_rows_subset(cliff_pool, lm_idx, cliff_sub);
    gather_cliff_miss_subset(cmiss_pool, N_pool, M_cliff, lm_idx, cmiss_sub);
    gather_nom_subset(nom_s_pool, nom_r_pool, C_nom, lm_idx, nom_s_sub, nom_r_sub);
    compute_psi_for_head(H, U_sub, cliff_sub, cmiss_sub, Psi_sub, sq_sub);

    const int Q = std::min(R_sub, 128);
    std::vector<int> q_loc(Q);
    for (int qi = 0; qi < Q; ++qi) q_loc[qi] = (qi * R_sub) / Q;
    Eigen::MatrixXf Psi_q;
    gather_rows_subset(Psi_sub, q_loc, Psi_q);
    Eigen::MatrixXf D_qsub(Q, R_sub);
    if (H.d_tot > 0) {
      math::gemm_f32(false, true, Q, R_sub, H.d_tot, Psi_q, Psi_sub, D_qsub, -2.0f, 0.0f);
    } else {
      D_qsub.setZero();
    }

    Eigen::VectorXf nu_nom(C_nom);
    for (int c = 0; c < C_nom; ++c) nu_nom(c) = std::exp(H.log_nu_nom(c));

    std::vector<float> dmins;
    dmins.reserve(Q);
    for (int qi = 0; qi < Q; ++qi) {
      int aq = q_loc[qi];
      int qf = fold_pool[lm_idx[aq]];
      float sq_a = sq_sub(aq);
      const uint16_t* qns = (C_nom > 0) ? (nom_s_sub.data() + static_cast<size_t>(aq) * C_nom) : nullptr;
      const float* qnr = (C_nom > 0) ? (nom_r_sub.data() + static_cast<size_t>(aq) * C_nom) : nullptr;

      float best_fold_d = 1e30f;
      float best_any_d = 1e30f;
      for (int j = 0; j < R_sub; ++j) {
        if (j == aq) continue;
        float dp = std::max(0.0f, sq_a + sq_sub(j) + D_qsub(qi, j));
        float dn = 0.0f;
        if (C_nom > 0 && qns && qnr) {
          const uint16_t* lns = nom_s_sub.data() + static_cast<size_t>(j) * C_nom;
          const float* lnr = nom_r_sub.data() + static_cast<size_t>(j) * C_nom;
          for (int c = 0; c < C_nom; ++c) {
            if (qns[c] != lns[c]) dn += nu_nom(c) * qnr[c] * lnr[c];
          }
        }
        float d = dp + dn;
        if (d > 1e-7f) {
          if (d < best_any_d) best_any_d = d;
          if (fold_pool[lm_idx[j]] != qf && d < best_fold_d) best_fold_d = d;
        }
      }
      float d_pick = (best_fold_d < 1e29f) ? best_fold_d : best_any_d;
      if (d_pick < 1e29f) dmins.push_back(d_pick);
    }
    if (dmins.empty()) {
      H.d_ref = 0.0f;
      return;
    }
    size_t pos15 = std::min(dmins.size() / 7u, dmins.size() - 1u);
    std::nth_element(dmins.begin(), dmins.begin() + pos15, dmins.end());
    H.d_ref = static_cast<float>(std::clamp(0.40 * static_cast<double>(dmins[pos15]), 0.0, 200.0));
  }

  static void scale_head_distance(GLTHead& H, double c) {
    if (!std::isfinite(c) || c <= 0.0 || std::abs(c - 1.0) < 1e-9) return;
    const float sqrt_c = static_cast<float>(std::sqrt(c));
    const float log_c = static_cast<float>(std::log(c));
    const float half_log_c = 0.5f * log_c;
    H.log_s_cont.array() += half_log_c;
    H.log_gamma_te.array() += half_log_c;
    H.log_omega_cliff.array() += log_c;
    H.log_nu_nom.array() += log_c;
    if (H.W2.size() > 0) H.W2 *= sqrt_c;
    if (H.V_lin.size() > 0) H.V_lin *= sqrt_c;
  }

  static void scale_head_smooth_distance(GLTHead& H, double c) {
    if (!std::isfinite(c) || c <= 0.0 || std::abs(c - 1.0) < 1e-9) return;
    const float sqrt_c = static_cast<float>(std::sqrt(c));
    const float half_log_c = 0.5f * static_cast<float>(std::log(c));
    H.log_s_cont.array() += half_log_c;
    H.log_gamma_te.array() += half_log_c;
    if (H.W2.size() > 0) H.W2 *= sqrt_c;
    if (H.V_lin.size() > 0) H.V_lin *= sqrt_c;
  }

  void calibrate_initial_neff_floor(GLTHead& H,
                                    const Eigen::MatrixXf& U_pool,
                                    const Eigen::MatrixXf& cliff_pool,
                                    const std::vector<uint8_t>& cmiss_pool,
                                    const std::vector<uint16_t>& nom_s_pool,
                                    const std::vector<float>& nom_r_pool,
                                    const std::vector<int>& fold_pool,
                                    const std::vector<int>& lm_idx,
                                    int k_eff_target) const {
    (void)nom_s_pool;
    (void)nom_r_pool;
    const int R_sub = static_cast<int>(lm_idx.size());
    const int M_cliff = static_cast<int>(cliffs.size());
    const int d_smooth = H.d_tot - M_cliff;
    if (R_sub <= 1 || U_pool.rows() <= 1 || H.top_k <= 1 || d_smooth <= 0) return;
    const int N_pool = static_cast<int>(U_pool.rows());
    Eigen::MatrixXf U_sub, cliff_sub, Psi_sub;
    std::vector<uint8_t> cmiss_sub;
    Eigen::VectorXf sq_sub;
    gather_rows_subset(U_pool, lm_idx, U_sub);
    gather_rows_subset(cliff_pool, lm_idx, cliff_sub);
    gather_cliff_miss_subset(cmiss_pool, N_pool, M_cliff, lm_idx, cmiss_sub);
    compute_psi_for_head(H, U_sub, cliff_sub, cmiss_sub, Psi_sub, sq_sub);

    Eigen::VectorXf sq_sm = Eigen::VectorXf::Zero(R_sub);
    for (int d = M_cliff; d < H.d_tot; ++d) {
      const float* pp = Psi_sub.col(d).data();
      for (int i = 0; i < R_sub; ++i) sq_sm(i) += pp[i] * pp[i];
    }

    const int Q = std::min(R_sub, 128);
    std::vector<int> q_loc(Q);
    for (int qi = 0; qi < Q; ++qi) q_loc[qi] = (qi * R_sub) / Q;
    Eigen::MatrixXf Psi_q;
    gather_rows_subset(Psi_sub, q_loc, Psi_q);
    Eigen::MatrixXf D_qsub(Q, R_sub);
    math::gemm_f32_raw(false, true, Q, R_sub, d_smooth,
                       Psi_q.col(M_cliff).data(), Q,
                       Psi_sub.col(M_cliff).data(), R_sub,
                       D_qsub.data(), Q, -2.0f, 0.0f);

    std::vector<std::vector<float>> q_gaps;
    q_gaps.reserve(Q);
    std::vector<float> dists_fold, dists_any;
    dists_fold.reserve(R_sub);
    dists_any.reserve(R_sub);
    for (int qi = 0; qi < Q; ++qi) {
      int aq = q_loc[qi];
      int qf = fold_pool[lm_idx[aq]];
      float sq_a = sq_sm(aq);

      dists_fold.clear();
      dists_any.clear();
      for (int j = 0; j < R_sub; ++j) {
        if (j == aq) continue;
        float d = std::max(0.0f, sq_a + sq_sm(j) + D_qsub(qi, j));
        if (d > 1e-7f) {
          dists_any.push_back(d);
          if (fold_pool[lm_idx[j]] != qf) dists_fold.push_back(d);
        }
      }
      std::vector<float>& dists = !dists_fold.empty() ? dists_fold : dists_any;
      if (dists.size() <= 1u) continue;
      int k_chk = std::min(H.top_k, static_cast<int>(dists.size()));
      if (k_chk < static_cast<int>(dists.size())) {
        std::nth_element(dists.begin(), dists.begin() + k_chk, dists.end());
      }
      std::sort(dists.begin(), dists.begin() + k_chk);
      float d0 = dists[0];
      std::vector<float> gaps(k_chk);
      for (int k = 0; k < k_chk; ++k) gaps[k] = dists[k] - d0;
      q_gaps.push_back(std::move(gaps));
    }
    if (q_gaps.empty()) return;

    auto eval_med_neff = [&](double c) -> double {
      std::vector<double> neffs;
      neffs.reserve(q_gaps.size());
      for (const auto& gaps : q_gaps) {
        double U1 = 0.0, U2 = 0.0;
        for (float g : gaps) {
          double dk = c * static_cast<double>(g);
          double uk = (dk <= 50.0) ? std::exp(-dk) : 0.0;
          U1 += uk;
          U2 += uk * uk;
        }
        neffs.push_back((U2 > 1e-30) ? ((U1 * U1) / U2) : 1.0);
      }
      size_t mid = neffs.size() / 2;
      std::nth_element(neffs.begin(), neffs.begin() + mid, neffs.end());
      return neffs[mid];
    };

    const double target_neff = std::min(10.0, std::max(3.5, 0.35 * static_cast<double>(k_eff_target)));
    if (eval_med_neff(1.0) >= target_neff) return;

    double lo = 0.20, hi = 1.0;
    if (eval_med_neff(lo) < target_neff) {
      scale_head_smooth_distance(H, lo);
      return;
    }
    for (int it = 0; it < 14; ++it) {
      double mid = 0.5 * (lo + hi);
      if (eval_med_neff(mid) >= target_neff) lo = mid;
      else hi = mid;
    }
    scale_head_smooth_distance(H, lo);
  }

  void init_head_params(GLTHead& H, int p_c, int m_cl, int d_te, int c_nom,
                        int n_rows, double s_init, int seed) const {
    std::mt19937_64 rng(static_cast<uint64_t>(seed));
    std::normal_distribution<float> nd(0.0f, 1.0f);

    float log_s0 = static_cast<float>(std::log(std::clamp(s_init, 0.05, 6.0)));
    H.log_s_cont.resize(p_c);
    for (int p = 0; p < p_c; ++p) {
      H.log_s_cont(p) = log_s0 + static_cast<float>(std::log(std::clamp(eb_gate(p), 0.15, 1.0)));
    }
    H.log_omega_cliff.resize(m_cl);
    for (int m = 0; m < m_cl; ++m) {
      double g = (m < static_cast<int>(cliffs.size())) ? std::max(0.0, cliffs[m].oof_gain) : 2.0;
      double w_init = std::clamp(0.20 + 2.2 * (g / (g + 0.12 * static_cast<double>(std::max(20, n_rows)))), 0.20, 1.50);
      H.log_omega_cliff(m) = static_cast<float>(std::log(w_init));
    }
    H.log_gamma_te = Eigen::VectorXf::Constant(d_te, log_s0);
    H.log_nu_nom = Eigen::VectorXf::Constant(c_nom, static_cast<float>(std::log(0.85)));
    H.log_lambda0 = static_cast<float>(std::log(std::max(1e-3, H.base_lambda_0)));

    float cap_mult = (n_rows < 4 * std::max(1, D_in)) ? 0.35f : 1.0f;
    float s_scale = static_cast<float>(std::clamp(s_init, 0.25, 1.75));
    float s_w1 = (D_in > 0) ? static_cast<float>(std::sqrt(2.0 / D_in)) : 0.0f;
    float s_w2 = (H.hid_dim > 0)
                     ? static_cast<float>(0.08 * cap_mult * s_scale * std::sqrt(1.0 / H.hid_dim))
                     : 0.0f;
    float s_v = (D_in > 0 && H.emb_dim > 0)
                    ? static_cast<float>(0.08 * cap_mult * s_scale * std::sqrt(1.0 / D_in))
                    : 0.0f;
    H.b1.resize(H.hid_dim);
    H.W1.resize(H.hid_dim, D_in);
    H.W2.resize(H.emb_dim, H.hid_dim);
    H.V_lin.resize(H.emb_dim, D_in);
    for (int r = 0; r < H.hid_dim; ++r) {
      H.b1(r) = 0.15f * nd(rng);
      for (int c = 0; c < D_in; ++c) H.W1(r, c) = s_w1 * nd(rng);
    }
    for (int r = 0; r < H.emb_dim; ++r) {
      for (int c = 0; c < H.hid_dim; ++c) H.W2(r, c) = s_w2 * nd(rng);
      for (int c = 0; c < D_in; ++c) H.V_lin(r, c) = s_v * nd(rng);
    }
  }

  static void gather_rows_subset(const Eigen::MatrixXf& src, const std::vector<int>& rows,
                                 Eigen::MatrixXf& dst) {
    const int nr = static_cast<int>(rows.size());
    const int nc = static_cast<int>(src.cols());
    dst.resize(nr, nc);
    for (int c = 0; c < nc; ++c) {
      const float* sp = src.col(c).data();
      float* dp = dst.col(c).data();
      for (int i = 0; i < nr; ++i) dp[i] = sp[rows[i]];
    }
  }

  static void gather_cliff_miss_subset(const std::vector<uint8_t>& src, int n_src_rows, int m_cliff,
                                       const std::vector<int>& rows, std::vector<uint8_t>& dst) {
    const int nr = static_cast<int>(rows.size());
    dst.assign(static_cast<size_t>(nr) * m_cliff, 0u);
    for (int m = 0; m < m_cliff; ++m) {
      const uint8_t* sp = src.data() + static_cast<size_t>(m) * n_src_rows;
      uint8_t* dp = dst.data() + static_cast<size_t>(m) * nr;
      for (int i = 0; i < nr; ++i) dp[i] = sp[rows[i]];
    }
  }

  static void gather_nom_subset(const std::vector<uint16_t>& src_s, const std::vector<float>& src_r,
                                int c_nom, const std::vector<int>& rows,
                                std::vector<uint16_t>& dst_s, std::vector<float>& dst_r) {
    const int nr = static_cast<int>(rows.size());
    dst_s.assign(static_cast<size_t>(nr) * c_nom, 0u);
    dst_r.assign(static_cast<size_t>(nr) * c_nom, 0.0f);
    for (int i = 0; i < nr; ++i) {
      int r = rows[i];
      for (int c = 0; c < c_nom; ++c) {
        dst_s[static_cast<size_t>(i) * c_nom + c] = src_s[static_cast<size_t>(r) * c_nom + c];
        dst_r[static_cast<size_t>(i) * c_nom + c] = src_r[static_cast<size_t>(r) * c_nom + c];
      }
    }
  }

  static void gather_tang_subset(const Eigen::MatrixXf& U_src, const std::vector<int>& rows,
                                 const std::vector<int>& tang_cols, Eigen::MatrixXf& dst,
                                 float tang_scale = 1.0f) {
    const int nr = static_cast<int>(rows.size());
    const int rt = static_cast<int>(tang_cols.size());
    dst.resize(nr, rt);
    for (int t = 0; t < rt; ++t) {
      const float* sp = U_src.col(tang_cols[t]).data();
      float* dp = dst.col(t).data();
      for (int i = 0; i < nr; ++i) dp[i] = tang_scale * math::soft_clip_f(sp[rows[i]], 4.5f);
    }
  }

  template <typename TimeFn>
  void train_single_head(GLTHead& H,
                         const Eigen::MatrixXf& U_all,
                         const Eigen::MatrixXf& all_cliffs,
                         const std::vector<uint8_t>& all_cliff_miss,
                         const std::vector<uint16_t>& all_nom_slots,
                         const std::vector<float>& all_nom_rho,
                         const Eigen::MatrixXd& macro_oof_eta,
                         const std::vector<double>& y_norm,
                         const Eigen::MatrixXd& row_curv,
                         const Eigen::MatrixXd& row_grad,
                         const std::vector<int>& fold_of,
                         const Eigen::VectorXf& u_all_sq,
                         const std::vector<int>& lm_train_idx,
                         const std::vector<int>& lm_eval_idx,
                         const double* sw,
                         int max_steps, double base_lr, double wd,
                         double tau_start, double tau_end,
                         TimeFn&& time_expired, float max_log_s_boost = 4.0f) {
    const int N = static_cast<int>(U_all.rows());
    const int R_tr = static_cast<int>(lm_train_idx.size());
    const int M_cliff = static_cast<int>(cliffs.size());
    const int C_nom = static_cast<int>(nom_chans.size());
    if (N < 16 || R_tr < 4) return;

    // Ensure at least 2 distinct folds exist internally (e.g. if outer K_cv == 2)
    std::vector<int> fold_tr = fold_of;
    {
      int first_f = (N > 0) ? fold_tr[0] : 0;
      bool has_diff = false;
      for (int i = 1; i < N; ++i) {
        if (fold_tr[i] != first_f) { has_diff = true; break; }
      }
      if (!has_diff) {
        for (int i = 0; i < N; ++i) fold_tr[i] = i & 1;
      }
    }

    // Pre-gather landmark arrays
    Eigen::MatrixXf U_lm, cliff_lm, T_lm;
    gather_rows_subset(U_all, lm_train_idx, U_lm);
    gather_rows_subset(all_cliffs, lm_train_idx, cliff_lm);
    gather_tang_subset(U_all, lm_train_idx, H.tang_chan_idx, T_lm, H.tang_scale);

    std::vector<uint8_t> cliff_lm_miss;
    gather_cliff_miss_subset(all_cliff_miss, N, M_cliff, lm_train_idx, cliff_lm_miss);
    std::vector<uint16_t> lm_nom_s;
    std::vector<float> lm_nom_r;
    gather_nom_subset(all_nom_slots, all_nom_rho, C_nom, lm_train_idx, lm_nom_s, lm_nom_r);
    const int curv_cols = static_cast<int>(row_curv.cols());
    Eigen::MatrixXd lm_h(R_tr, curv_cols);
    Eigen::MatrixXd lm_g(R_tr, out_dim);
    std::vector<int> lm_folds(R_tr);
    for (int j = 0; j < R_tr; ++j) {
      int r = lm_train_idx[j];
      lm_h.row(j) = row_curv.row(r);
      lm_g.row(j) = row_grad.row(r);
      lm_folds[j] = fold_tr[r];
    }

    // Initialize Adam states & SWA accumulators
    struct HeadSnapshot {
      Eigen::MatrixXf W1, W2, V_lin;
      Eigen::VectorXf b1, log_s, log_w, log_g, log_nu;
      float log_lam0 = 0.0f;
      float d_ref = 0.0f;
      double tau = 0.12;
      double loss = 1e30;
      double med_neff = 0.0;
    };
    auto save_snap = [&](const GLTHead& src, double loss, double med_neff = 0.0) {
      return HeadSnapshot{src.W1, src.W2, src.V_lin, src.b1, src.log_s_cont,
                          src.log_omega_cliff, src.log_gamma_te, src.log_nu_nom,
                          src.log_lambda0, src.d_ref, src.tau_gate, loss, med_neff};
    };
    auto load_snap = [&](GLTHead& dst, const HeadSnapshot& s) {
      dst.W1 = s.W1; dst.W2 = s.W2; dst.V_lin = s.V_lin; dst.b1 = s.b1;
      dst.log_s_cont = s.log_s; dst.log_omega_cliff = s.log_w;
      dst.log_gamma_te = s.log_g; dst.log_nu_nom = s.log_nu;
      dst.log_lambda0 = s.log_lam0; dst.d_ref = s.d_ref; dst.tau_gate = s.tau;
    };

    // Baseline OOF evaluation at step 0
    auto eval_full_oof = [&](const GLTHead& head_cand, double* out_med_neff = nullptr) -> double {
      Eigen::MatrixXd e_out;
      Eigen::VectorXd n_out, l_out;
      GLTHead tmp = head_cand;
      eval_head_on_rows(tmp, U_all, all_cliffs, all_cliff_miss, all_nom_slots, all_nom_rho,
                        macro_oof_eta, fold_tr, u_all_sq, lm_eval_idx, &y_norm, sw,
                        e_out, n_out, l_out, false, row_curv, row_grad);
      if (out_med_neff) *out_med_neff = median_vec(n_out);
      return math::compute_task_loss_from_eta(cfg.task, N, out_dim, e_out.data(), y_norm.data(), sw);
    };

    calibrate_head_d_ref(H, U_all, all_cliffs, all_cliff_miss, all_nom_slots, all_nom_rho, fold_tr, lm_eval_idx);
    double init_med_neff = 0.0;
    double init_loss = eval_full_oof(H, &init_med_neff);
    HeadSnapshot best_snap = save_snap(H, init_loss, init_med_neff);
    HeadSnapshot swa_snap = save_snap(H, 1e30);
    int swa_count = 0;

    glt_detail::PackedAdamParam p_W1{H.W1, Eigen::MatrixXf::Zero(H.hid_dim, D_in), Eigen::MatrixXf::Zero(H.hid_dim, D_in)};
    glt_detail::PackedAdamParam p_b1{H.b1, Eigen::MatrixXf::Zero(H.hid_dim, 1), Eigen::MatrixXf::Zero(H.hid_dim, 1)};
    glt_detail::PackedAdamParam p_W2{H.W2, Eigen::MatrixXf::Zero(H.emb_dim, H.hid_dim), Eigen::MatrixXf::Zero(H.emb_dim, H.hid_dim)};
    glt_detail::PackedAdamParam p_V{H.V_lin, Eigen::MatrixXf::Zero(H.emb_dim, D_in), Eigen::MatrixXf::Zero(H.emb_dim, D_in)};
    glt_detail::PackedAdamParam p_s{H.log_s_cont, Eigen::MatrixXf::Zero(P_cont, 1), Eigen::MatrixXf::Zero(P_cont, 1)};
    glt_detail::PackedAdamParam p_w{H.log_omega_cliff, Eigen::MatrixXf::Zero(M_cliff, 1), Eigen::MatrixXf::Zero(M_cliff, 1)};
    glt_detail::PackedAdamParam p_g{H.log_gamma_te, Eigen::MatrixXf::Zero(D_te, 1), Eigen::MatrixXf::Zero(D_te, 1)};
    glt_detail::PackedAdamParam p_nu{H.log_nu_nom, Eigen::MatrixXf::Zero(C_nom, 1), Eigen::MatrixXf::Zero(C_nom, 1)};
    Eigen::MatrixXf lam_m(1, 1); lam_m(0, 0) = H.log_lambda0;
    glt_detail::PackedAdamParam p_lam{lam_m, Eigen::MatrixXf::Zero(1, 1), Eigen::MatrixXf::Zero(1, 1)};

    const float log_s_max = (P_cont > 0 && H.log_s_cont.size() > 0)
                                ? std::min(4.0f, H.log_s_cont.maxCoeff() + max_log_s_boost)
                                : std::min(4.0f, max_log_s_boost);
    const float log_g_max = (D_te > 0 && H.log_gamma_te.size() > 0)
                                ? std::min(4.0f, H.log_gamma_te.maxCoeff() + max_log_s_boost)
                                : std::min(4.0f, max_log_s_boost);
    const int B = std::min(N, (cfg.preset == 1) ? 384 : 512);
    const int warmup_steps = std::max(2, static_cast<int>(std::round(0.15 * max_steps)));
    const int swa_start = std::max(warmup_steps + 1, static_cast<int>(std::floor(0.75 * max_steps)));
    const int eval_every = std::max(4, max_steps / 4);

    std::vector<int> perm(N);
    std::iota(perm.begin(), perm.end(), 0);
    std::mt19937_64 rng(static_cast<uint64_t>(cfg.seed + 3001 + H.head_id * 97));
    int cursor = N;

    for (int st = 0; st < max_steps; ++st) {
      if (st > 0 && (st % 8 == 0) && time_expired()) {
        stopped_early_by_time_limit = true;
        break;
      }

      double cos_frac = 0.5 * (1.0 + std::cos(3.14159265358979323846 *
                                              static_cast<double>(std::max(0, st - warmup_steps)) /
                                              static_cast<double>(std::max(1, max_steps - warmup_steps))));
      double lr = (st < warmup_steps)
                      ? base_lr * static_cast<double>(st + 1) / static_cast<double>(warmup_steps)
                      : base_lr * (0.05 + 0.95 * cos_frac);
      double anneal_t = static_cast<double>(st) / static_cast<double>(std::max(1, max_steps - 1));
      H.tau_gate = tau_start + (tau_end - tau_start) * 0.5 * (1.0 - std::cos(3.14159265358979323846 * anneal_t));

      if (cursor + B > N) {
        std::shuffle(perm.begin(), perm.end(), rng);
        cursor = 0;
      }
      std::vector<int> batch_idx(perm.begin() + cursor, perm.begin() + cursor + B);
      cursor += B;

      Eigen::MatrixXf U_b, cliff_b, T_b;
      gather_rows_subset(U_all, batch_idx, U_b);
      gather_rows_subset(all_cliffs, batch_idx, cliff_b);
      gather_tang_subset(U_all, batch_idx, H.tang_chan_idx, T_b, H.tang_scale);

      std::vector<uint8_t> cliff_b_miss;
      gather_cliff_miss_subset(all_cliff_miss, N, M_cliff, batch_idx, cliff_b_miss);
      std::vector<uint16_t> q_nom_s;
      std::vector<float> q_nom_r;
      gather_nom_subset(all_nom_slots, all_nom_rho, C_nom, batch_idx, q_nom_s, q_nom_r);
      Eigen::MatrixXd eta_macro_b(B, out_dim);
      Eigen::VectorXd y_b(B), sw_b(B);
      std::vector<int> q_folds(B);
      for (int i = 0; i < B; ++i) {
        int r = batch_idx[i];
        eta_macro_b.row(i) = macro_oof_eta.row(r);
        y_b(i) = y_norm[r];
        sw_b(i) = sw ? sw[r] : 1.0;
        q_folds[i] = fold_tr[r];
      }

      // Sync H params from Adam containers
      H.W1 = p_W1.val;
      if (H.hid_dim > 0) H.b1 = p_b1.val.col(0);
      H.W2 = p_W2.val;
      H.V_lin = p_V.val;
      if (P_cont > 0) H.log_s_cont = p_s.val.col(0);
      if (M_cliff > 0) H.log_omega_cliff = p_w.val.col(0);
      if (D_te > 0) H.log_gamma_te = p_g.val.col(0);
      if (C_nom > 0) H.log_nu_nom = p_nu.val.col(0);
      H.log_lambda0 = p_lam.val(0, 0);

      Eigen::MatrixXf gW1, gW2, gV;
      Eigen::VectorXf gb1, gs, gw, gg, gnu;
      float glam0 = 0.0f;

      eval_head_batch_fwd_bwd(
          cfg.task, out_dim, B, R_tr, D_in, P_cont, M_cliff, D_te, C_nom, H,
          U_b, cliff_b, cliff_b_miss.data(), q_nom_s.data(), q_nom_r.data(), T_b,
          eta_macro_b, y_b.data(), sw ? sw_b.data() : nullptr,
          U_lm, cliff_lm, cliff_lm_miss.data(), lm_nom_s.data(), lm_nom_r.data(), T_lm,
          lm_h, lm_g, q_folds.data(), lm_folds.data(), nullptr, nullptr, nullptr,
          false, true, nullptr, nullptr, nullptr,
          &gW1, &gb1, &gW2, &gV, &gs, &gw, &gg, &gnu, &glam0);

      constexpr double b1 = 0.9, b2 = 0.999, eps = 1e-8;
      double b1_c = 1.0 - std::pow(b1, st + 1);
      double b2_c = 1.0 - std::pow(b2, st + 1);
      if (H.hid_dim > 0 && D_in > 0) {
        p_W1.step(gW1, lr, b1, b2, eps, b1_c, b2_c, wd);
        p_b1.step(gb1, lr, b1, b2, eps, b1_c, b2_c, 0.0);
        p_W2.step(gW2, lr, b1, b2, eps, b1_c, b2_c, wd);
      }
      if (H.emb_dim > 0 && D_in > 0) p_V.step(gV, lr, b1, b2, eps, b1_c, b2_c, wd);
      if (P_cont > 0) p_s.step(gs, lr, b1, b2, eps, b1_c, b2_c, 0.0);
      if (M_cliff > 0) p_w.step(gw, lr, b1, b2, eps, b1_c, b2_c, 0.0);
      if (D_te > 0) p_g.step(gg, lr, b1, b2, eps, b1_c, b2_c, 0.0);
      if (C_nom > 0) p_nu.step(gnu, lr, b1, b2, eps, b1_c, b2_c, 0.0);
      Eigen::MatrixXf g_lm(1, 1); g_lm(0, 0) = glam0;
      p_lam.step(g_lm, 0.5 * lr, b1, b2, eps, b1_c, b2_c, 0.0);

      // Clamp log-parameters within safe geometric bounds
      for (int p = 0; p < P_cont; ++p) p_s.val(p, 0) = std::clamp(p_s.val(p, 0), -5.0f, log_s_max);
      for (int m = 0; m < M_cliff; ++m) p_w.val(m, 0) = std::clamp(p_w.val(m, 0), -6.0f, 3.5f);
      for (int t = 0; t < D_te; ++t) p_g.val(t, 0) = std::clamp(p_g.val(t, 0), -5.0f, log_g_max);
      for (int c = 0; c < C_nom; ++c) p_nu.val(c, 0) = std::clamp(p_nu.val(c, 0), -6.0f, 3.5f);
      p_lam.val(0, 0) = std::clamp(p_lam.val(0, 0), -4.5f, 3.5f);

      H.W1 = p_W1.val;
      if (H.hid_dim > 0) H.b1 = p_b1.val.col(0);
      H.W2 = p_W2.val;
      H.V_lin = p_V.val;
      if (P_cont > 0) H.log_s_cont = p_s.val.col(0);
      if (M_cliff > 0) H.log_omega_cliff = p_w.val.col(0);
      if (D_te > 0) H.log_gamma_te = p_g.val.col(0);
      if (C_nom > 0) H.log_nu_nom = p_nu.val.col(0);
      H.log_lambda0 = p_lam.val(0, 0);

      if (st >= swa_start) {
        if (swa_count == 0) {
          swa_snap = save_snap(H, 1e30);
          swa_count = 1;
        } else {
          float w_new = 1.0f / static_cast<float>(swa_count + 1);
          float w_old = 1.0f - w_new;
          swa_snap.W1 = w_old * swa_snap.W1 + w_new * H.W1;
          swa_snap.b1 = w_old * swa_snap.b1 + w_new * H.b1;
          swa_snap.W2 = w_old * swa_snap.W2 + w_new * H.W2;
          swa_snap.V_lin = w_old * swa_snap.V_lin + w_new * H.V_lin;
          swa_snap.log_s = w_old * swa_snap.log_s + w_new * H.log_s_cont;
          swa_snap.log_w = w_old * swa_snap.log_w + w_new * H.log_omega_cliff;
          swa_snap.log_g = w_old * swa_snap.log_g + w_new * H.log_gamma_te;
          swa_snap.log_nu = w_old * swa_snap.log_nu + w_new * H.log_nu_nom;
          swa_snap.log_lam0 = w_old * swa_snap.log_lam0 + w_new * H.log_lambda0;
          swa_snap.tau = tau_end;
          ++swa_count;
        }
      }

      if ((st + 1) % eval_every == 0 || st == max_steps - 1) {
        calibrate_head_d_ref(H, U_all, all_cliffs, all_cliff_miss, all_nom_slots, all_nom_rho, fold_tr, lm_eval_idx);
        double step_med_neff = 0.0;
        double lo = eval_full_oof(H, &step_med_neff);
        if (std::isfinite(lo) && lo < best_snap.loss) {
          best_snap = save_snap(H, lo, step_med_neff);
        }
      }
    }

    double cur_med_neff = best_snap.med_neff;
    double cur_best_loss = best_snap.loss;
    bool used_swa = false;
    if (swa_count >= 2) {
      load_snap(H, swa_snap);
      calibrate_head_d_ref(H, U_all, all_cliffs, all_cliff_miss, all_nom_slots, all_nom_rho, fold_tr, lm_eval_idx);
      double swa_neff = 0.0;
      double l_swa = eval_full_oof(H, &swa_neff);
      if (std::isfinite(l_swa) && l_swa <= best_snap.loss) {
        cur_best_loss = l_swa;
        cur_med_neff = swa_neff;
        used_swa = true;
      }
    }
    if (!used_swa) {
      load_snap(H, best_snap);
    }

    const double neff_post_floor = std::min(10.0, std::max(3.5, std::max(0.12 * static_cast<double>(H.top_k),
                                                                       0.85 * static_cast<double>(H.r_tang))));
    if (H.r_tang > 0 && cur_med_neff < neff_post_floor && !time_expired()) {
      struct RescueCand { bool smooth_only; double c; };
      const RescueCand c_grid[5] = {
          {true, 0.55}, {true, 0.25}, {false, 0.60}, {false, 0.30}, {false, 0.15}};
      GLTHead best_c = H;
      double best_c_loss = cur_best_loss;
      bool improved = false;
      for (int ci = 0; ci < 5; ++ci) {
        if (time_expired()) break;
        GLTHead cand = H;
        if (c_grid[ci].smooth_only) scale_head_smooth_distance(cand, c_grid[ci].c);
        else scale_head_distance(cand, c_grid[ci].c);
        calibrate_head_d_ref(cand, U_all, all_cliffs, all_cliff_miss, all_nom_slots, all_nom_rho, fold_tr, lm_eval_idx);
        double l_cand = eval_full_oof(cand);
        if (std::isfinite(l_cand) && l_cand < best_c_loss - 1e-6 * std::abs(best_c_loss)) {
          best_c_loss = l_cand;
          best_c = std::move(cand);
          improved = true;
        }
      }
      if (improved) H = std::move(best_c);
    }
  }

  void compute_psi_for_head(const GLTHead& H, const Eigen::MatrixXf& U_rows,
                            const Eigen::MatrixXf& cliff_rows, const std::vector<uint8_t>& cliff_miss,
                            Eigen::MatrixXf& Psi_out, Eigen::VectorXf& psi_sq_out) const {
    const int N = static_cast<int>(U_rows.rows());
    const int M_cliff = static_cast<int>(cliffs.size());
    const int C_nom = static_cast<int>(nom_chans.size());
    const float inv_tau = 1.0f / static_cast<float>(std::max(1e-3, H.tau_gate));
#ifdef _OPENMP
    const bool allow_par = (omp_in_parallel() == 0);
#else
    const bool allow_par = false;
#endif

    Psi_out.resize(N, H.d_tot);
    int off = 0;
    if (M_cliff > 0) {
      constexpr int kVec = 1024;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (allow_par && M_cliff >= 2 && static_cast<int64_t>(M_cliff) * N >= 16384)
#endif
      for (int m = 0; m < M_cliff; ++m) {
        const float swm = std::exp(0.5f * H.log_omega_cliff(m));
        const float* cm = cliff_rows.col(m).data();
        const uint8_t* ms = cliff_miss.data() + static_cast<size_t>(m) * N;
        float* dst = Psi_out.col(off + m).data();
        float arg_buf[kVec], tanh_buf[kVec];
        for (int i0 = 0; i0 < N; i0 += kVec) {
          const int cn = std::min(kVec, N - i0);
          for (int k = 0; k < cn; ++k) arg_buf[k] = cm[i0 + k] * inv_tau;
          math::vtanh_f32(cn, arg_buf, tanh_buf);
          for (int k = 0; k < cn; ++k) {
            dst[i0 + k] = ms[i0 + k] ? (swm * cm[i0 + k]) : (swm * tanh_buf[k]);
          }
        }
      }
      off += M_cliff;
    }
    if (P_cont > 0) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (allow_par && P_cont >= 2 && static_cast<int64_t>(P_cont) * N >= 32768)
#endif
      for (int p = 0; p < P_cont; ++p) {
        const float sp = std::exp(H.log_s_cont(p));
        const float* up = U_rows.col(p).data();
        float* dst = Psi_out.col(off + p).data();
        for (int i = 0; i < N; ++i) dst[i] = sp * up[i];
      }
      off += P_cont;
    }
    if (H.emb_dim > 0) {
      float* phi_base = Psi_out.col(off).data();
      if (D_in > 0 && H.hid_dim > 0) {
        constexpr int kBlk = 2048;
        const int n_blks = (N + kBlk - 1) / kBlk;
        const bool par_emb = allow_par && (n_blks >= 2) && (N >= 4096);
#ifdef _OPENMP
#pragma omp parallel if (par_emb)
#endif
        {
          const int max_nb = std::min(kBlk, std::max(1, N));
          Eigen::MatrixXf H_blk(max_nb, H.hid_dim);
          std::vector<float> arg_buf(max_nb), exp_buf(max_nb);
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
          for (int bi = 0; bi < n_blks; ++bi) {
            const int r0 = bi * kBlk;
            const int nb = std::min(kBlk, N - r0);
            math::gemm_f32_raw(false, true, nb, H.hid_dim, D_in,
                               U_rows.data() + r0, N,
                               H.W1.data(), H.hid_dim,
                               H_blk.data(), nb, 1.0f, 0.0f);
            for (int j = 0; j < H.hid_dim; ++j) {
              const float bj = H.b1(j);
              float* col = H_blk.data() + static_cast<size_t>(j) * nb;
              for (int i = 0; i < nb; ++i) {
                float z = col[i] + bj;
                col[i] = z;
                arg_buf[i] = -std::clamp(z, -40.0f, 40.0f);
              }
              math::vexp_f32(nb, arg_buf.data(), exp_buf.data());
              for (int i = 0; i < nb; ++i) {
                col[i] = col[i] / (1.0f + exp_buf[i]);
              }
            }
            math::gemm_f32_raw(false, true, nb, H.emb_dim, H.hid_dim,
                               H_blk.data(), nb,
                               H.W2.data(), H.emb_dim,
                               phi_base + r0, N, 1.0f, 0.0f);
            math::gemm_f32_raw(false, true, nb, H.emb_dim, D_in,
                               U_rows.data() + r0, N,
                               H.V_lin.data(), H.emb_dim,
                               phi_base + r0, N, 1.0f, 1.0f);
          }
        }
      } else if (D_in > 0) {
        constexpr int kBlk = 4096;
        const int n_blks = (N + kBlk - 1) / kBlk;
        const bool par_lin = allow_par && (n_blks >= 2) && (N >= 8192);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (par_lin)
#endif
        for (int bi = 0; bi < n_blks; ++bi) {
          const int r0 = bi * kBlk;
          const int nb = std::min(kBlk, N - r0);
          math::gemm_f32_raw(false, true, nb, H.emb_dim, D_in,
                             U_rows.data() + r0, N,
                             H.V_lin.data(), H.emb_dim,
                             phi_base + r0, N, 1.0f, 0.0f);
        }
      } else {
        Eigen::Map<Eigen::MatrixXf, 0, Eigen::OuterStride<>> Phi_view(
            phi_base, N, H.emb_dim, Eigen::OuterStride<>(N));
        Phi_view.setZero();
      }
      off += H.emb_dim;
    }
    if (D_te > 0) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (allow_par && D_te >= 2 && static_cast<int64_t>(D_te) * N >= 32768)
#endif
      for (int t = 0; t < D_te; ++t) {
        const float gt = std::exp(H.log_gamma_te(t));
        const float* ut = U_rows.col(P_cont + t).data();
        float* dst = Psi_out.col(off + t).data();
        for (int i = 0; i < N; ++i) dst[i] = gt * ut[i];
      }
      off += D_te;
    }

    psi_sq_out.resize(N);
    constexpr int kSqBlk = 4096;
    const int n_sq_blks = (N + kSqBlk - 1) / kSqBlk;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (allow_par && n_sq_blks >= 2 && static_cast<int64_t>(H.d_tot) * N >= 32768)
#endif
    for (int bi = 0; bi < n_sq_blks; ++bi) {
      const int r0 = bi * kSqBlk;
      const int nb = std::min(kSqBlk, N - r0);
      float* sq_dst = psi_sq_out.data() + r0;
      std::fill(sq_dst, sq_dst + nb, 0.0f);
      for (int d = 0; d < H.d_tot; ++d) {
        const float* pp = Psi_out.col(d).data() + r0;
        for (int i = 0; i < nb; ++i) sq_dst[i] += pp[i] * pp[i];
      }
    }
    (void)C_nom;
  }

  static void solve_small_spd_stack(int m, int stride_rhs,
                                    const double* A_in, double* rhs_inout, int nrhs,
                                    double& out_inv00) {
    double A[16 * 16];
    for (int attempt = 0; attempt < 2; ++attempt) {
      const double add_jit = (attempt == 0) ? 0.0 : 1e-3;
      bool ok = true;
      for (int r = 0; r < m; ++r) {
        for (int c = 0; c <= r; ++c) {
          double v = A_in[r * m + c];
          if (r == c) v += add_jit;
          for (int k = 0; k < c; ++k) v -= A[r * 16 + k] * A[c * 16 + k];
          if (r == c) {
            if (!(v > 1e-18)) {
              ok = false;
              break;
            }
            A[r * 16 + r] = std::sqrt(v);
          } else {
            A[r * 16 + c] = v / A[c * 16 + c];
          }
        }
        if (!ok) break;
      }
      if (!ok) continue;

      for (int co = 0; co < nrhs; ++co) {
        double* col = rhs_inout + static_cast<size_t>(co) * stride_rhs;
        for (int r = 0; r < m; ++r) {
          double s = col[r];
          for (int k = 0; k < r; ++k) s -= A[r * 16 + k] * col[k];
          col[r] = s / A[r * 16 + r];
        }
        for (int r = m - 1; r >= 0; --r) {
          double s = col[r];
          for (int k = r + 1; k < m; ++k) s -= A[k * 16 + r] * col[k];
          col[r] = s / A[r * 16 + r];
        }
      }
      double z[16];
      double inv00 = 0.0;
      for (int r = 0; r < m; ++r) {
        double s = (r == 0) ? 1.0 : 0.0;
        for (int k = 0; k < r; ++k) s -= A[r * 16 + k] * z[k];
        z[r] = s / A[r * 16 + r];
        inv00 += z[r] * z[r];
      }
      out_inv00 = inv00;
      return;
    }
    out_inv00 = 1.0;
    for (int co = 0; co < nrhs; ++co) {
      double* col = rhs_inout + static_cast<size_t>(co) * stride_rhs;
      for (int r = 0; r < m; ++r) col[r] = 0.0;
    }
  }

  struct ScopedSingleThreadBLAS {
#if defined(TABWEAVE_HAS_ACCELERATE_THREAD_API)
    enum BLAS_THREADING prev = BLAS_THREADING_MULTI_THREADED;
    bool active = false;
    explicit ScopedSingleThreadBLAS(bool enable) {
      if (enable) {
        if (__builtin_available(macOS 15.0, *)) {
          prev = BLASGetThreading();
          BLASSetThreading(BLAS_THREADING_SINGLE_THREADED);
          active = true;
        }
      }
    }
    ~ScopedSingleThreadBLAS() {
      if (active) {
        if (__builtin_available(macOS 15.0, *)) {
          BLASSetThreading(prev);
        }
      }
    }
#else
    explicit ScopedSingleThreadBLAS(bool) {}
#endif
  };

  static void compute_res_delta_from_top_heap(
      TaskType task, int out_dim, double lam0, double d_ref_val,
      const std::vector<std::pair<float, int>>& top_heap, int K,
      const Eigen::MatrixXd& lm_h_res, const Eigen::MatrixXd& lm_g_res,
      double res_bw_scale_in, double res_reg_mult_in,
      const Eigen::VectorXd* res_p0_ptr, const GLTHead& H,
      const Eigen::MatrixXf* T_lm_ptr, const Eigen::MatrixXf* T_q_ptr, int q_row,
      int res_tang_dim_in,
      double* wk_buf, double* delta_out,
      double barrier_gamma = 0.0,
      const manifold::GenieMST* barrier_mst = nullptr,
      float median_barrier = 1.0f) {
    const int r_curv_cols = static_cast<int>(lm_h_res.cols());
    const bool res_mc_pc = (task == TaskType::Multiclass && r_curv_cols >= out_dim);
    int first_valid_k = -1;
    double res_d_min = 0.0;
    for (int k = 0; k < K; ++k) {
      int j = top_heap[k].second;
      double mx_h = (r_curv_cols == 1) ? lm_h_res(j, 0) : lm_h_res.row(j).maxCoeff();
      if (mx_h > 1e-12) {
        first_valid_k = k;
        res_d_min = static_cast<double>(top_heap[k].first);
        break;
      }
    }
    if (first_valid_k < 0) {
      for (int co = 0; co < out_dim; ++co) delta_out[co] = 0.0;
      return;
    }

    const int nn0_id = top_heap[first_valid_k].second;
    const bool use_barrier = (barrier_gamma > 1e-9 && barrier_mst != nullptr && barrier_mst->lca_log > 0);
    const double inv_med_bar = use_barrier ? (1.0 / static_cast<double>(std::max(1e-5f, median_barrier))) : 0.0;

    double U1_r = 0.0, U2_r = 0.0;
    for (int k = 0; k < K; ++k) {
      int j = top_heap[k].second;
      double mx_h = (r_curv_cols == 1) ? lm_h_res(j, 0) : lm_h_res.row(j).maxCoeff();
      if (mx_h <= 1e-12) {
        wk_buf[k] = 0.0;
        continue;
      }
      double dk = res_bw_scale_in * std::max(0.0, static_cast<double>(top_heap[k].first) - res_d_min);
      if (use_barrier && j != nn0_id) {
        dk += barrier_gamma * static_cast<double>(barrier_mst->barrier_height(nn0_id, j)) * inv_med_bar;
      }
      double uk = (dk <= 50.0) ? std::exp(-dk) : 0.0;
      wk_buf[k] = uk;
      U1_r += uk;
      U2_r += uk * uk;
    }
    if (U1_r <= 1e-18) {
      wk_buf[first_valid_k] = 1.0;
      U1_r = 1.0;
      U2_r = 1.0;
    }
    const double inv_U1_r = 1.0 / U1_r;
    for (int k = 0; k < K; ++k) wk_buf[k] *= inv_U1_r;
    const double dmin_r = std::min(16.0, res_bw_scale_in * (res_d_min - d_ref_val));
    const double lam_r = res_reg_mult_in * (lam0 * std::sqrt(std::max(1e-30, U2_r)) * inv_U1_r +
                                            0.25 * lam0 * std::exp(dmin_r) * inv_U1_r + 1e-4);

    const int r_t_res = (res_tang_dim_in > 0 && T_lm_ptr && T_q_ptr &&
                         T_lm_ptr->cols() > 0 && T_q_ptr->cols() > 0 &&
                         q_row >= 0 && q_row < T_q_ptr->rows())
                            ? std::min({res_tang_dim_in, H.r_tang,
                                        static_cast<int>(T_lm_ptr->cols()),
                                        static_cast<int>(T_q_ptr->cols()), 4})
                            : 0;

    if (r_t_res == 0) {
      double G0_st[32], H0_st[32];
      std::vector<double> G0_heap, H0_heap;
      double* G0_v = (out_dim <= 32) ? G0_st : (G0_heap.resize(out_dim), G0_heap.data());
      double* H0_v = (out_dim <= 32) ? H0_st : (H0_heap.resize(out_dim), H0_heap.data());
      for (int co = 0; co < out_dim; ++co) {
        G0_v[co] = 0.0;
        H0_v[co] = 0.0;
      }
      double H0_shared = 0.0;
      for (int k = 0; k < K; ++k) {
        double wk = wk_buf[k];
        if (wk <= 0.0) continue;
        int j = top_heap[k].second;
        if (res_mc_pc) {
          for (int co = 0; co < out_dim; ++co) {
            H0_v[co] += wk * lm_h_res(j, co);
            G0_v[co] += wk * lm_g_res(j, co);
          }
        } else {
          H0_shared += wk * lm_h_res(j, 0);
          for (int co = 0; co < out_dim; ++co) G0_v[co] += wk * lm_g_res(j, co);
        }
      }
      for (int co = 0; co < out_dim; ++co) {
        double p0_c = (res_p0_ptr && co < res_p0_ptr->size()) ? (*res_p0_ptr)(co) : H.p0_at(co);
        double H0_c = res_mc_pc ? H0_v[co] : H0_shared;
        double denom = lam_r * p0_c + H0_c;
        double dc = (denom > 1e-18) ? (G0_v[co] / denom) : 0.0;
        delta_out[co] = std::isfinite(dc) ? dc : 0.0;
      }
    } else {
      const int m_r = r_t_res + 1; // <= 5
      double A_r[25];
      double xk[5];
      xk[0] = 1.0;
      if (!res_mc_pc) {
        double rhs_st[5 * 32];
        std::vector<double> rhs_heap;
        double* rhs_buf = (out_dim <= 32) ? rhs_st : (rhs_heap.resize(static_cast<size_t>(m_r) * out_dim), rhs_heap.data());
        for (int r = 0; r < m_r; ++r) {
          for (int c = 0; c <= r; ++c) A_r[r * m_r + c] = 0.0;
        }
        for (int co = 0; co < out_dim; ++co) {
          for (int r = 0; r < m_r; ++r) rhs_buf[static_cast<size_t>(co) * m_r + r] = 0.0;
        }
        double p0_base = (res_p0_ptr && res_p0_ptr->size() > 0) ? (*res_p0_ptr)(0) : H.p0_at(0);
        A_r[0] = lam_r * p0_base;
        for (int t = 1; t < m_r; ++t) A_r[t * m_r + t] = lam_r * (2.5 * p0_base);
        for (int k = 0; k < K; ++k) {
          double wk = wk_buf[k];
          if (wk <= 0.0) continue;
          int j = top_heap[k].second;
          double wh = wk * lm_h_res(j, 0);
          for (int t = 0; t < r_t_res; ++t) xk[t + 1] = static_cast<double>((*T_lm_ptr)(j, t) - (*T_q_ptr)(q_row, t));
          for (int r = 0; r < m_r; ++r) {
            double xr = wh * xk[r];
            for (int c = 0; c <= r; ++c) A_r[r * m_r + c] += xr * xk[c];
            double wr = wk * xk[r];
            for (int co = 0; co < out_dim; ++co) rhs_buf[static_cast<size_t>(co) * m_r + r] += wr * lm_g_res(j, co);
          }
        }
        double inv00 = 1.0;
        solve_small_spd_stack(m_r, m_r, A_r, rhs_buf, out_dim, inv00);
        for (int co = 0; co < out_dim; ++co) {
          double dc = rhs_buf[static_cast<size_t>(co) * m_r];
          delta_out[co] = std::isfinite(dc) ? dc : 0.0;
        }
      } else {
        double rhs_c[5];
        for (int co = 0; co < out_dim; ++co) {
          double p0_c = (res_p0_ptr && co < res_p0_ptr->size()) ? (*res_p0_ptr)(co) : H.p0_at(co);
          for (int r = 0; r < m_r; ++r) {
            rhs_c[r] = 0.0;
            for (int c = 0; c <= r; ++c) A_r[r * m_r + c] = 0.0;
          }
          A_r[0] = lam_r * p0_c;
          for (int t = 1; t < m_r; ++t) A_r[t * m_r + t] = lam_r * (2.5 * p0_c);
          for (int k = 0; k < K; ++k) {
            double wk = wk_buf[k];
            if (wk <= 0.0) continue;
            int j = top_heap[k].second;
            double wh = wk * lm_h_res(j, co);
            for (int t = 0; t < r_t_res; ++t) xk[t + 1] = static_cast<double>((*T_lm_ptr)(j, t) - (*T_q_ptr)(q_row, t));
            for (int r = 0; r < m_r; ++r) {
              double xr = wh * xk[r];
              for (int c = 0; c <= r; ++c) A_r[r * m_r + c] += xr * xk[c];
              rhs_c[r] += wk * xk[r] * lm_g_res(j, co);
            }
          }
          double inv00 = 1.0;
          solve_small_spd_stack(m_r, m_r, A_r, rhs_c, 1, inv00);
          delta_out[co] = std::isfinite(rhs_c[0]) ? rhs_c[0] : 0.0;
        }
      }
    }
    if (task == TaskType::Multiclass && out_dim > 1) {
      double d_mean = 0.0;
      for (int co = 0; co < out_dim; ++co) d_mean += delta_out[co];
      d_mean /= static_cast<double>(out_dim);
      for (int co = 0; co < out_dim; ++co) delta_out[co] -= d_mean;
    }
  }

  void solve_transport_chunked(const GLTHead& H,
                               const Eigen::MatrixXf& Psi_q,
                               const Eigen::VectorXf& q_sq,
                               const Eigen::MatrixXf& T_q,
                               const std::vector<uint16_t>& q_nom_s,
                               const std::vector<float>& q_nom_r,
                               const Eigen::MatrixXd& eta_macro_q,
                               const std::vector<int>* q_folds,
                               const Eigen::VectorXf* u_q_sq,
                               const Eigen::MatrixXf* U_q,
                               const Eigen::MatrixXf& Psi_lm,
                               const Eigen::VectorXf& lm_sq,
                               const Eigen::MatrixXf& T_lm,
                               const std::vector<uint16_t>& lm_nom_s,
                               const std::vector<float>& lm_nom_r,
                               const Eigen::MatrixXd& lm_h,
                               const Eigen::MatrixXd& lm_g,
                               const std::vector<int>* lm_folds,
                               const Eigen::VectorXf* u_lm_sq,
                               const Eigen::MatrixXf* U_lm,
                               bool mask_duplicates,
                               Eigen::MatrixXd& out_eta,
                               Eigen::VectorXd& out_neff,
                               Eigen::VectorXd& out_lev,
                               const Eigen::MatrixXd* lm_h_res_ptr = nullptr,
                               const Eigen::MatrixXd* lm_g_res_ptr = nullptr,
                               double res_bw_scale_in = 1.0,
                               double res_reg_mult_in = 1.0,
                               const Eigen::VectorXd* res_p0_ptr = nullptr,
                               Eigen::MatrixXd* out_res_delta = nullptr,
                               int res_tang_dim_in = 0) const {
    const int N = static_cast<int>(Psi_q.rows());
    const int R = static_cast<int>(Psi_lm.rows());
    const int C_nom = static_cast<int>(nom_chans.size());
    const int r_t = H.r_tang;
    const int m_dim = std::min(16, r_t + 1);
    const int k_top = std::min(H.top_k, R);
    const double lam0 = std::exp(static_cast<double>(H.log_lambda0));
    const bool mc_per_class = (cfg.task == TaskType::Multiclass && lm_h.cols() >= out_dim);
    const bool do_res = (lm_h_res_ptr && lm_g_res_ptr && out_res_delta &&
                         lm_h_res_ptr->rows() == R && lm_g_res_ptr->rows() == R &&
                         lm_g_res_ptr->cols() == out_dim);

    Eigen::VectorXf nu_nom(C_nom);
    for (int c = 0; c < C_nom; ++c) nu_nom(c) = std::exp(H.log_nu_nom(c));

    // Precompute landmark validity mask once (avoids R * C scans inside per-query loop)
    bool all_lm_valid = true;
    std::vector<uint8_t> lm_valid(R, 0u);
    if (lm_h.cols() == 1) {
      for (int j = 0; j < R; ++j) {
        uint8_t ok = (lm_h(j, 0) > 1e-12) ? 1u : 0u;
        lm_valid[j] = ok;
        if (!ok) all_lm_valid = false;
      }
    } else {
      for (int j = 0; j < R; ++j) {
        uint8_t ok = (lm_h.row(j).maxCoeff() > 1e-12) ? 1u : 0u;
        lm_valid[j] = ok;
        if (!ok) all_lm_valid = false;
      }
    }

    // Precompute BLAS sgemm matrices for nominal categorical mismatch distances
    std::vector<int> blas_nom, scalar_nom;
    std::vector<int> blas_oh_off, blas_oh_w;
    std::vector<float> blas_sqrt_nu;
    int W_oh = 0;
    const bool have_nom_arrays = (C_nom > 0) &&
                                 (q_nom_s.size() >= static_cast<size_t>(N) * C_nom) &&
                                 (q_nom_r.size() >= static_cast<size_t>(N) * C_nom) &&
                                 (lm_nom_s.size() >= static_cast<size_t>(R) * C_nom) &&
                                 (lm_nom_r.size() >= static_cast<size_t>(R) * C_nom);
    if (have_nom_arrays) {
      for (int c = 0; c < C_nom; ++c) {
        if (nu_nom(c) <= 0.0f) continue;
        int w_c = std::max(1, nom_chans[c].n_slots + 1);
        if (w_c <= 64) {
          blas_nom.push_back(c);
          blas_oh_off.push_back(W_oh);
          blas_oh_w.push_back(w_c);
          blas_sqrt_nu.push_back(std::sqrt(nu_nom(c)));
          W_oh += w_c;
        } else {
          scalar_nom.push_back(c);
        }
      }
    }
    const int B_nom = static_cast<int>(blas_nom.size());
    const bool has_blas_nom = (B_nom > 0 && W_oh > 0 && N > 0 && R > 0);
    Eigen::MatrixXf M_lm;
    if (has_blas_nom) {
      M_lm.resize(R, W_oh);
      for (int j = 0; j < R; ++j) {
        const uint16_t* lns = lm_nom_s.data() + static_cast<size_t>(j) * C_nom;
        const float* lnr = lm_nom_r.data() + static_cast<size_t>(j) * C_nom;
        for (int b = 0; b < B_nom; ++b) {
          int c = blas_nom[b];
          int w_b = blas_oh_w[b];
          int off_b = blas_oh_off[b];
          float val = blas_sqrt_nu[b] * lnr[c];
          int sl_lm = std::clamp(static_cast<int>(lns[c]), 0, w_b - 1);
          for (int s = 0; s < w_b; ++s) {
            M_lm(j, off_b + s) = (s == sl_lm) ? 0.0f : val;
          }
        }
      }
    }

    out_eta.resize(N, out_dim);
    out_neff.resize(N);
    out_lev.resize(N);
    if (out_res_delta) out_res_delta->setZero(N, out_dim);

    constexpr int kBlk = 64;
    const int n_blks = (N + kBlk - 1) / kBlk;
    const int blk_cap = std::min(kBlk, std::max(1, N));
    const bool use_dup_mask = (mask_duplicates && u_q_sq && u_lm_sq && U_q && U_lm && D_in > 0 && N > 0 && R > 0);

    auto cand_less = [](const std::pair<float, int>& a, const std::pair<float, int>& b) -> bool {
      return (a.first != b.first) ? (a.first < b.first) : (a.second < b.second);
    };

#ifdef _OPENMP
#pragma omp parallel if (N >= 16)
#endif
    {
#ifdef _OPENMP
      ScopedSingleThreadBLAS blas_guard(omp_in_parallel() != 0);
#else
      ScopedSingleThreadBLAS blas_guard(false);
#endif
      Eigen::MatrixXf D_T;
      if (N > 0 && R > 0) D_T.resize(R, blk_cap);
      Eigen::MatrixXf Oh_q, Nom_T;
      if (has_blas_nom) {
        Oh_q.resize(W_oh, blk_cap);
        Nom_T.resize(R, blk_cap);
      }
      Eigen::MatrixXf raw_d2_T;
      if (use_dup_mask) raw_d2_T.resize(R, blk_cap);
      std::vector<std::pair<float, int>> top_heap(std::max(1, k_top));
      std::vector<double> wk_v(std::max(1, k_top), 0.0);
      std::vector<double> wk_res(do_res ? std::max(1, k_top) : 0, 0.0);
      double delta_res_st[32];
      std::vector<double> delta_res_heap;
      if (do_res && out_dim > 32) delta_res_heap.resize(out_dim);
      std::vector<double> heap_rhs, heap_delta;
      if (out_dim > 32) {
        heap_rhs.resize(static_cast<size_t>(m_dim) * out_dim);
        heap_delta.resize(out_dim);
      }

#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
      for (int b_idx = 0; b_idx < n_blks; ++b_idx) {
        const int r0 = b_idx * kBlk;
        const int nb = std::min(kBlk, N - r0);
        if (R > 0) {
          if (H.d_tot > 0) {
            math::gemm_f32_raw(false, true, R, nb, H.d_tot,
                               Psi_lm.data(), R, Psi_q.data() + r0, N,
                               D_T.data(), R, -2.0f, 0.0f);
          } else {
            std::fill(D_T.data(), D_T.data() + static_cast<size_t>(R) * nb, 0.0f);
          }
        }
        if (has_blas_nom) {
          std::memset(Oh_q.data(), 0, static_cast<size_t>(W_oh) * nb * sizeof(float));
          for (int lb = 0; lb < nb; ++lb) {
            int row = r0 + lb;
            const uint16_t* qns = q_nom_s.data() + static_cast<size_t>(row) * C_nom;
            const float* qnr = q_nom_r.data() + static_cast<size_t>(row) * C_nom;
            float* oh_col = Oh_q.data() + static_cast<size_t>(lb) * W_oh;
            for (int b = 0; b < B_nom; ++b) {
              int c = blas_nom[b];
              float val = blas_sqrt_nu[b] * qnr[c];
              int sl = std::clamp(static_cast<int>(qns[c]), 0, blas_oh_w[b] - 1);
              oh_col[blas_oh_off[b] + sl] = val;
            }
          }
          math::gemm_f32_raw(false, false, R, nb, W_oh,
                             M_lm.data(), R, Oh_q.data(), W_oh,
                             Nom_T.data(), R, 1.0f, 0.0f);
        }
        if (use_dup_mask) {
          math::gemm_f32_raw(false, true, R, nb, D_in,
                             U_lm->data(), R, U_q->data() + r0, N,
                             raw_d2_T.data(), R, -2.0f, 0.0f);
        }

        for (int lb = 0; lb < nb; ++lb) {
          const int row = r0 + lb;
          const float qs = q_sq(row);
          const int qf = q_folds ? (*q_folds)[row] : -1;
          const uint16_t* qns = have_nom_arrays ? (q_nom_s.data() + static_cast<size_t>(row) * C_nom) : nullptr;
          const float* qnr = have_nom_arrays ? (q_nom_r.data() + static_cast<size_t>(row) * C_nom) : nullptr;
          const float* d_col = D_T.data() + static_cast<size_t>(lb) * R;
          const float* n_col = has_blas_nom ? (Nom_T.data() + static_cast<size_t>(lb) * R) : nullptr;
          const float* lm_sq_ptr = lm_sq.data();

          int heap_sz = 0;
          float worst_d = std::numeric_limits<float>::infinity();
          if (all_lm_valid && qf < 0 && !use_dup_mask && scalar_nom.empty() && R >= k_top && k_top > 0) {
            if (has_blas_nom) {
              for (int j = 0; j < k_top; ++j) {
                float dp = qs + lm_sq_ptr[j] + d_col[j];
                float dn = n_col[j];
                float dist = (dp > 0.0f ? dp : 0.0f) + (dn > 0.0f ? dn : 0.0f);
                top_heap[j] = {dist, j};
              }
              std::make_heap(top_heap.begin(), top_heap.begin() + k_top, cand_less);
              worst_d = top_heap[0].first;
              heap_sz = k_top;
              for (int j = k_top; j < R; ++j) {
                float dp = qs + lm_sq_ptr[j] + d_col[j];
                float dn = n_col[j];
                float dist = (dp > 0.0f ? dp : 0.0f) + (dn > 0.0f ? dn : 0.0f);
                if (dist < worst_d) {
                  std::pop_heap(top_heap.begin(), top_heap.begin() + k_top, cand_less);
                  top_heap[k_top - 1] = {dist, j};
                  std::push_heap(top_heap.begin(), top_heap.begin() + k_top, cand_less);
                  worst_d = top_heap[0].first;
                }
              }
            } else {
              for (int j = 0; j < k_top; ++j) {
                float dp = qs + lm_sq_ptr[j] + d_col[j];
                top_heap[j] = {(dp > 0.0f ? dp : 0.0f), j};
              }
              std::make_heap(top_heap.begin(), top_heap.begin() + k_top, cand_less);
              worst_d = top_heap[0].first;
              heap_sz = k_top;
              for (int j = k_top; j < R; ++j) {
                float dp = qs + lm_sq_ptr[j] + d_col[j];
                float dist = (dp > 0.0f ? dp : 0.0f);
                if (dist < worst_d) {
                  std::pop_heap(top_heap.begin(), top_heap.begin() + k_top, cand_less);
                  top_heap[k_top - 1] = {dist, j};
                  std::push_heap(top_heap.begin(), top_heap.begin() + k_top, cand_less);
                  worst_d = top_heap[0].first;
                }
              }
            }
          } else {
            const float* raw_col = use_dup_mask ? (raw_d2_T.data() + static_cast<size_t>(lb) * R) : nullptr;
            for (int j = 0; j < R; ++j) {
              if (!lm_valid[j]) continue;
              if (qf >= 0 && lm_folds && (*lm_folds)[j] == qf) continue;
              if (raw_col) {
                float rd2 = (*u_q_sq)(row) + (*u_lm_sq)(j) + raw_col[j];
                bool dup_nom = true;
                if (have_nom_arrays && qns) {
                  const uint16_t* lns = lm_nom_s.data() + static_cast<size_t>(j) * C_nom;
                  for (int c = 0; c < C_nom; ++c) {
                    if (qns[c] != lns[c]) { dup_nom = false; break; }
                  }
                }
                if (dup_nom && rd2 < 1e-7f) continue;
              }
              float dp = std::max(0.0f, qs + lm_sq_ptr[j] + d_col[j]);
              float dn = has_blas_nom ? std::max(0.0f, n_col[j]) : 0.0f;
              if (!scalar_nom.empty() && qns && qnr) {
                const uint16_t* lns = lm_nom_s.data() + static_cast<size_t>(j) * C_nom;
                const float* lnr = lm_nom_r.data() + static_cast<size_t>(j) * C_nom;
                for (int c : scalar_nom) {
                  if (qns[c] != lns[c]) dn += nu_nom(c) * qnr[c] * lnr[c];
                }
              }
              float dist = dp + dn;
              if (heap_sz < k_top) {
                top_heap[heap_sz++] = {dist, j};
                if (heap_sz == k_top) {
                  std::make_heap(top_heap.begin(), top_heap.begin() + k_top, cand_less);
                  worst_d = top_heap[0].first;
                }
              } else if (dist < worst_d) {
                std::pop_heap(top_heap.begin(), top_heap.begin() + k_top, cand_less);
                top_heap[k_top - 1] = {dist, j};
                std::push_heap(top_heap.begin(), top_heap.begin() + k_top, cand_less);
                worst_d = top_heap[0].first;
              }
            }
          }

          if (heap_sz == 0) {
            out_eta.row(row) = eta_macro_q.row(row);
            out_neff(row) = 0.0;
            out_lev(row) = 1.0;
            continue;
          }
          if (heap_sz == k_top) {
            std::sort_heap(top_heap.begin(), top_heap.begin() + heap_sz, cand_less);
          } else {
            std::sort(top_heap.begin(), top_heap.begin() + heap_sz, cand_less);
          }
          const int K = heap_sz;
          const double d_min = static_cast<double>(top_heap[0].first);
          double d_ref_val = std::max(0.0, static_cast<double>(H.d_ref));
          if (do_res) {
            double* dr_buf = (out_dim <= 32) ? delta_res_st : delta_res_heap.data();
            compute_res_delta_from_top_heap(
                cfg.task, out_dim, lam0, d_ref_val,
                top_heap, K, *lm_h_res_ptr, *lm_g_res_ptr,
                res_bw_scale_in, res_reg_mult_in, res_p0_ptr, H,
                &T_lm, &T_q, row, res_tang_dim_in,
                wk_res.data(), dr_buf);
            for (int co = 0; co < out_dim; ++co) (*out_res_delta)(row, co) = dr_buf[co];
          }
          double U1 = 0.0, U2 = 0.0;
          for (int k = 0; k < K; ++k) {
            double dk = static_cast<double>(top_heap[k].first) - d_min;
            double uk = (dk <= 50.0) ? std::exp(-dk) : 0.0;
            wk_v[k] = uk;
            U1 += uk;
            U2 += uk * uk;
          }
          if (U1 <= 1e-18) { wk_v[0] = 1.0; U1 = 1.0; U2 = 1.0; }
          double inv_U1 = 1.0 / U1;
          for (int k = 0; k < K; ++k) wk_v[k] *= inv_U1;
          double neff = (U2 > 1e-30) ? ((U1 * U1) / U2) : 1.0;
          double dmin_cl = std::min(16.0, d_min - d_ref_val);
          double lam_tot = lam0 * std::sqrt(std::max(1e-30, U2)) * inv_U1 +
                           0.25 * lam0 * std::exp(dmin_cl) * inv_U1 + 1e-4;

          if (!mc_per_class) {
            double A_st[16 * 16];
            double rhs_st[16 * 32];
            double* rhs_buf = (out_dim <= 32) ? rhs_st : heap_rhs.data();
            for (int r = 0; r < m_dim; ++r) {
              for (int c = 0; c <= r; ++c) A_st[r * m_dim + c] = 0.0;
            }
            for (int co = 0; co < out_dim; ++co) {
              double* col = rhs_buf + static_cast<size_t>(co) * m_dim;
              for (int r = 0; r < m_dim; ++r) col[r] = 0.0;
            }
            A_st[0] = lam_tot * H.reg_p0;
            for (int t = 1; t < m_dim; ++t) A_st[t * m_dim + t] = lam_tot * H.reg_pt;

            double xk[16] = {};
            xk[0] = 1.0;
            for (int k = 0; k < K; ++k) {
              int j = top_heap[k].second;
              double wk = wk_v[k];
              double wh = wk * lm_h(j, 0);
              for (int t = 0; t < r_t; ++t) xk[t + 1] = static_cast<double>(T_lm(j, t) - T_q(row, t));
              for (int r = 0; r < m_dim; ++r) {
                double xr = wh * xk[r];
                for (int c = 0; c <= r; ++c) A_st[r * m_dim + c] += xr * xk[c];
                double wr = wk * xk[r];
                for (int co = 0; co < out_dim; ++co) rhs_buf[static_cast<size_t>(co) * m_dim + r] += wr * lm_g(j, co);
              }
            }
            const double A00_val = A_st[0];
            double inv00 = 1.0;
            solve_small_spd_stack(m_dim, m_dim, A_st, rhs_buf, out_dim, inv00);

            if (cfg.task == TaskType::Multiclass && out_dim > 1) {
              double d_mean = 0.0;
              for (int co = 0; co < out_dim; ++co) {
                double d0 = rhs_buf[static_cast<size_t>(co) * m_dim];
                if (std::isfinite(d0)) d_mean += d0;
              }
              d_mean /= static_cast<double>(out_dim);
              for (int co = 0; co < out_dim; ++co) {
                double d0 = rhs_buf[static_cast<size_t>(co) * m_dim];
                out_eta(row, co) = eta_macro_q(row, co) + (std::isfinite(d0) ? (d0 - d_mean) : 0.0);
              }
            } else {
              for (int co = 0; co < out_dim; ++co) {
                double d0 = rhs_buf[static_cast<size_t>(co) * m_dim];
                out_eta(row, co) = eta_macro_q(row, co) + (std::isfinite(d0) ? d0 : 0.0);
              }
            }
            double H0_mass = std::max(0.0, A00_val - lam_tot * H.reg_p0);
            double trust = H0_mass / std::max(1e-12, A00_val);
            double h_scale = std::max(1e-6, H.reg_p0 / 0.04);
            out_neff(row) = trust * neff;
            out_lev(row) = std::max(1.0 - trust, std::max(0.0, inv00 * h_scale));
          } else {
            double delta_st[32];
            double* delta_mc = (out_dim <= 32) ? delta_st : heap_delta.data();
            double trust_sum = 0.0, lev_sum = 0.0;
            if (m_dim == 1) {
              for (int co = 0; co < out_dim; ++co) {
                double p0_c = H.p0_at(co);
                double H0_mass_c = 0.0, rhs_c = 0.0;
                for (int k = 0; k < K; ++k) {
                  int j = top_heap[k].second;
                  double wk = wk_v[k];
                  H0_mass_c += wk * lm_h(j, co);
                  rhs_c += wk * lm_g(j, co);
                }
                double A00_c = lam_tot * p0_c + H0_mass_c;
                double d_c = (A00_c > 1e-18) ? (rhs_c / A00_c) : 0.0;
                delta_mc[co] = std::isfinite(d_c) ? d_c : 0.0;
                double tr_c = H0_mass_c / std::max(1e-12, A00_c);
                double hs_c = std::max(1e-6, p0_c / 0.04);
                trust_sum += tr_c;
                lev_sum += std::max(1.0 - tr_c, std::max(0.0, (1.0 / std::max(1e-12, A00_c)) * hs_c));
              }
            } else {
              double A_st[16 * 16];
              double rhs_c_st[16];
              double xk[16] = {};
              xk[0] = 1.0;
              for (int co = 0; co < out_dim; ++co) {
                double p0_c = H.p0_at(co);
                double pt_c = H.pt_at(co);
                for (int r = 0; r < m_dim; ++r) {
                  rhs_c_st[r] = 0.0;
                  for (int c = 0; c <= r; ++c) A_st[r * m_dim + c] = 0.0;
                }
                A_st[0] = lam_tot * p0_c;
                for (int t = 1; t < m_dim; ++t) A_st[t * m_dim + t] = lam_tot * pt_c;
                for (int k = 0; k < K; ++k) {
                  int j = top_heap[k].second;
                  double wk = wk_v[k];
                  double wh = wk * lm_h(j, co);
                  for (int t = 0; t < r_t; ++t) xk[t + 1] = static_cast<double>(T_lm(j, t) - T_q(row, t));
                  for (int r = 0; r < m_dim; ++r) {
                    double xr = wh * xk[r];
                    for (int c = 0; c <= r; ++c) A_st[r * m_dim + c] += xr * xk[c];
                    rhs_c_st[r] += wk * xk[r] * lm_g(j, co);
                  }
                }
                const double A00_val = A_st[0];
                double inv00_c = 1.0;
                solve_small_spd_stack(m_dim, m_dim, A_st, rhs_c_st, 1, inv00_c);
                delta_mc[co] = std::isfinite(rhs_c_st[0]) ? rhs_c_st[0] : 0.0;
                double H0_mass_c = std::max(0.0, A00_val - lam_tot * p0_c);
                double tr_c = H0_mass_c / std::max(1e-12, A00_val);
                double hs_c = std::max(1e-6, p0_c / 0.04);
                trust_sum += tr_c;
                lev_sum += std::max(1.0 - tr_c, std::max(0.0, inv00_c * hs_c));
              }
            }
            double d_mean = 0.0;
            for (int co = 0; co < out_dim; ++co) d_mean += delta_mc[co];
            d_mean /= static_cast<double>(out_dim);
            for (int co = 0; co < out_dim; ++co) {
              out_eta(row, co) = eta_macro_q(row, co) + (delta_mc[co] - d_mean);
            }
            out_neff(row) = (trust_sum / static_cast<double>(out_dim)) * neff;
            out_lev(row) = lev_sum / static_cast<double>(out_dim);
          }
        }
      }
    }
  }

  void eval_head_on_rows(GLTHead& H,
                         const Eigen::MatrixXf& U_all,
                         const Eigen::MatrixXf& all_cliffs,
                         const std::vector<uint8_t>& all_cliff_miss,
                         const std::vector<uint16_t>& all_nom_slots,
                         const std::vector<float>& all_nom_rho,
                         const Eigen::MatrixXd& macro_oof_eta,
                         const std::vector<int>& fold_of,
                         const Eigen::VectorXf& u_all_sq,
                         const std::vector<int>& lm_eval_idx,
                         const std::vector<double>* y_norm,
                         const double* sw,
                         Eigen::MatrixXd& out_eta,
                         Eigen::VectorXd& out_neff,
                         Eigen::VectorXd& out_lev,
                         bool store_landmarks,
                         const Eigen::MatrixXd& row_curv,
                         const Eigen::MatrixXd& row_grad) const {
    (void)y_norm;
    (void)sw;
    const int N = static_cast<int>(U_all.rows());
    const int R_ev = static_cast<int>(lm_eval_idx.size());
    const int M_cliff = static_cast<int>(cliffs.size());
    const int C_nom = static_cast<int>(nom_chans.size());
    const int curv_cols = static_cast<int>(row_curv.cols());

    Eigen::MatrixXf Psi_all, T_all;
    Eigen::VectorXf all_sq;
    compute_psi_for_head(H, U_all, all_cliffs, all_cliff_miss, Psi_all, all_sq);
    std::vector<int> all_rows(N);
    std::iota(all_rows.begin(), all_rows.end(), 0);
    gather_tang_subset(U_all, all_rows, H.tang_chan_idx, T_all, H.tang_scale);

    Eigen::MatrixXf Psi_lm, T_lm;
    gather_rows_subset(Psi_all, lm_eval_idx, Psi_lm);
    gather_rows_subset(T_all, lm_eval_idx, T_lm);
    Eigen::VectorXf lm_sq(R_ev);
    std::vector<int> lm_folds(R_ev);
    std::vector<uint16_t> lm_nom_s;
    std::vector<float> lm_nom_r;
    gather_nom_subset(all_nom_slots, all_nom_rho, C_nom, lm_eval_idx, lm_nom_s, lm_nom_r);
    Eigen::MatrixXd lm_h(R_ev, curv_cols);
    Eigen::MatrixXd lm_g(R_ev, out_dim);
    for (int j = 0; j < R_ev; ++j) {
      int r = lm_eval_idx[j];
      lm_sq(j) = all_sq(r);
      lm_folds[j] = fold_of[r];
      lm_h.row(j) = row_curv.row(r);
      lm_g.row(j) = row_grad.row(r);
    }

    solve_transport_chunked(H, Psi_all, all_sq, T_all, all_nom_slots, all_nom_rho,
                            macro_oof_eta, &fold_of, nullptr, nullptr,
                            Psi_lm, lm_sq, T_lm, lm_nom_s, lm_nom_r, lm_h, lm_g,
                            &lm_folds, nullptr, nullptr, false,
                            out_eta, out_neff, out_lev);

    if (store_landmarks) {
      H.Psi_lm = std::move(Psi_lm);
      H.psi_lm_sq = std::move(lm_sq);
      H.tang_lm = std::move(T_lm);
      H.lm_nom_slots = std::move(lm_nom_s);
      H.lm_nom_rho = std::move(lm_nom_r);
      H.lm_h = std::move(lm_h);
      H.lm_g = std::move(lm_g);
    }
    (void)u_all_sq;
    (void)M_cliff;
  }

  void eval_head_subset_against_landmarks(const GLTHead& H,
                                          const Eigen::MatrixXf& U_all,
                                          const Eigen::MatrixXf& all_cliffs,
                                          const std::vector<uint8_t>& all_cliff_miss,
                                          const std::vector<uint16_t>& all_nom_slots,
                                          const std::vector<float>& all_nom_rho,
                                          const std::vector<int>& fold_of,
                                          const std::vector<int>& query_idx,
                                          const std::vector<int>& lm_idx,
                                          const Eigen::MatrixXd& base_eta_query,
                                          const Eigen::MatrixXd& lm_row_curv,
                                          const Eigen::MatrixXd& lm_row_grad,
                                          Eigen::MatrixXd& out_eta,
                                          Eigen::VectorXd& out_neff,
                                          Eigen::VectorXd& out_lev) const {
    const int N_all = static_cast<int>(U_all.rows());
    const int n_q = static_cast<int>(query_idx.size());
    const int r_lm = static_cast<int>(lm_idx.size());
    const int M_cliff = static_cast<int>(cliffs.size());
    const int C_nom = static_cast<int>(nom_chans.size());
    const int curv_cols = static_cast<int>(lm_row_curv.cols());

    Eigen::MatrixXf U_q, cliff_q, Psi_q, T_q;
    std::vector<uint8_t> cmiss_q;
    std::vector<uint16_t> q_nom_s;
    std::vector<float> q_nom_r;
    Eigen::VectorXf q_sq;
    gather_rows_subset(U_all, query_idx, U_q);
    gather_rows_subset(all_cliffs, query_idx, cliff_q);
    gather_cliff_miss_subset(all_cliff_miss, N_all, M_cliff, query_idx, cmiss_q);
    gather_nom_subset(all_nom_slots, all_nom_rho, C_nom, query_idx, q_nom_s, q_nom_r);
    compute_psi_for_head(H, U_q, cliff_q, cmiss_q, Psi_q, q_sq);
    std::vector<int> seq_q(n_q);
    std::iota(seq_q.begin(), seq_q.end(), 0);
    gather_tang_subset(U_q, seq_q, H.tang_chan_idx, T_q, H.tang_scale);

    Eigen::MatrixXf U_lm, cliff_lm, Psi_lm, T_lm;
    std::vector<uint8_t> cmiss_lm;
    std::vector<uint16_t> lm_nom_s;
    std::vector<float> lm_nom_r;
    Eigen::VectorXf lm_sq;
    gather_rows_subset(U_all, lm_idx, U_lm);
    gather_rows_subset(all_cliffs, lm_idx, cliff_lm);
    gather_cliff_miss_subset(all_cliff_miss, N_all, M_cliff, lm_idx, cmiss_lm);
    gather_nom_subset(all_nom_slots, all_nom_rho, C_nom, lm_idx, lm_nom_s, lm_nom_r);
    compute_psi_for_head(H, U_lm, cliff_lm, cmiss_lm, Psi_lm, lm_sq);
    std::vector<int> seq_lm(r_lm);
    std::iota(seq_lm.begin(), seq_lm.end(), 0);
    gather_tang_subset(U_lm, seq_lm, H.tang_chan_idx, T_lm, H.tang_scale);

    std::vector<int> q_folds(n_q), lm_folds(r_lm);
    Eigen::MatrixXd lm_h(r_lm, curv_cols);
    Eigen::MatrixXd lm_g(r_lm, out_dim);
    for (int i = 0; i < n_q; ++i) q_folds[i] = fold_of[query_idx[i]];
    for (int j = 0; j < r_lm; ++j) {
      int r = lm_idx[j];
      lm_folds[j] = fold_of[r];
      lm_h.row(j) = lm_row_curv.row(r);
      lm_g.row(j) = lm_row_grad.row(r);
    }

    solve_transport_chunked(H, Psi_q, q_sq, T_q, q_nom_s, q_nom_r,
                            base_eta_query, &q_folds, nullptr, nullptr,
                            Psi_lm, lm_sq, T_lm, lm_nom_s, lm_nom_r, lm_h, lm_g,
                            &lm_folds, nullptr, nullptr, false,
                            out_eta, out_neff, out_lev);
  }

  void populate_head_stored_landmarks(GLTHead& H,
                                      const Eigen::MatrixXf& U_all,
                                      const Eigen::MatrixXf& all_cliffs,
                                      const std::vector<uint8_t>& all_cliff_miss,
                                      const std::vector<uint16_t>& all_nom_slots,
                                      const std::vector<float>& all_nom_rho,
                                      const std::vector<int>& lm_idx,
                                      const Eigen::MatrixXd& lm_row_curv,
                                      const Eigen::MatrixXd& lm_row_grad) const {
    const int N_all = static_cast<int>(U_all.rows());
    const int r_lm = static_cast<int>(lm_idx.size());
    const int M_cliff = static_cast<int>(cliffs.size());
    const int C_nom = static_cast<int>(nom_chans.size());
    const int curv_cols = static_cast<int>(lm_row_curv.cols());
    Eigen::MatrixXf U_lm, cliff_lm;
    std::vector<uint8_t> cmiss_lm;
    gather_rows_subset(U_all, lm_idx, U_lm);
    gather_rows_subset(all_cliffs, lm_idx, cliff_lm);
    gather_cliff_miss_subset(all_cliff_miss, N_all, M_cliff, lm_idx, cmiss_lm);
    compute_psi_for_head(H, U_lm, cliff_lm, cmiss_lm, H.Psi_lm, H.psi_lm_sq);
    gather_tang_subset(U_all, lm_idx, H.tang_chan_idx, H.tang_lm, H.tang_scale);
    gather_nom_subset(all_nom_slots, all_nom_rho, C_nom, lm_idx, H.lm_nom_slots, H.lm_nom_rho);
    H.lm_h.resize(r_lm, curv_cols);
    H.lm_g.resize(r_lm, out_dim);
    for (int j = 0; j < r_lm; ++j) {
      int r = lm_idx[j];
      H.lm_h.row(j) = lm_row_curv.row(r);
      H.lm_g.row(j) = lm_row_grad.row(r);
    }
  }

  void predict_head_with_stored_landmarks(const GLTHead& H,
                                          const Eigen::MatrixXf& U_test,
                                          const Eigen::MatrixXf& test_cliffs,
                                          const std::vector<uint8_t>& test_cliff_miss,
                                          const std::vector<uint16_t>& test_nom_s,
                                          const std::vector<float>& test_nom_r,
                                          const Eigen::MatrixXd& eta_macro_test,
                                          Eigen::MatrixXd& out_eta,
                                          Eigen::VectorXd& out_neff,
                                          Eigen::VectorXd& out_lev,
                                          Eigen::MatrixXd* out_res_delta = nullptr,
                                          double res_bw_scale_in = 1.0,
                                          double res_reg_mult_in = 1.0,
                                          const Eigen::VectorXd* res_p0_ptr = nullptr,
                                          int res_tang_dim_in = 0) const {
    const int N = static_cast<int>(U_test.rows());
    Eigen::MatrixXf Psi_q, T_q;
    Eigen::VectorXf q_sq;
    compute_psi_for_head(H, U_test, test_cliffs, test_cliff_miss, Psi_q, q_sq);
    std::vector<int> rows(N);
    std::iota(rows.begin(), rows.end(), 0);
    gather_tang_subset(U_test, rows, H.tang_chan_idx, T_q, H.tang_scale);

    solve_transport_chunked(H, Psi_q, q_sq, T_q, test_nom_s, test_nom_r,
                            eta_macro_test, nullptr, nullptr, nullptr,
                            H.Psi_lm, H.psi_lm_sq, H.tang_lm, H.lm_nom_slots, H.lm_nom_rho,
                            H.lm_h, H.lm_g, nullptr, nullptr, nullptr, false,
                            out_eta, out_neff, out_lev,
                            out_res_delta ? &H.lm_h_res : nullptr,
                            out_res_delta ? &H.lm_g_res : nullptr,
                            res_bw_scale_in, res_reg_mult_in, res_p0_ptr, out_res_delta, res_tang_dim_in);
  }

  void eval_res_grid_for_fold(const GLTHead& H,
                              const Eigen::MatrixXf& U_all,
                              const Eigen::MatrixXf& all_cliffs,
                              const std::vector<uint8_t>& all_cliff_miss,
                              const std::vector<uint16_t>& all_nom_slots,
                              const std::vector<float>& all_nom_rho,
                              const std::vector<int>& query_idx,
                              const std::vector<int>& lm_eval_idx,
                              const std::vector<int>& fold_of,
                              const Eigen::MatrixXd& s3_curv_lm,
                              const Eigen::MatrixXd& s3_grad_lm,
                              const double* bw_cands,
                              const double* reg_cands,
                              const int* tang_cands,
                              int n_cands,
                              const Eigen::VectorXd& res_p0_vec,
                              std::vector<Eigen::MatrixXd>& cands_delta_oof) const {
    const int N_all = static_cast<int>(U_all.rows());
    const int N = static_cast<int>(query_idx.size());
    const int R = static_cast<int>(H.Psi_lm.rows());
    const int M_cliff = static_cast<int>(cliffs.size());
    const int C_nom = static_cast<int>(nom_chans.size());
    if (N <= 0 || R <= 0 || n_cands <= 0 || H.lm_h.rows() != R ||
        s3_curv_lm.rows() != R || s3_grad_lm.rows() != R) {
      return;
    }

    Eigen::MatrixXf U_q, cliff_q, Psi_q, T_q;
    std::vector<uint8_t> cmiss_q;
    std::vector<uint16_t> q_nom_s;
    std::vector<float> q_nom_r;
    Eigen::VectorXf q_sq;
    gather_rows_subset(U_all, query_idx, U_q);
    gather_rows_subset(all_cliffs, query_idx, cliff_q);
    gather_cliff_miss_subset(all_cliff_miss, N_all, M_cliff, query_idx, cmiss_q);
    gather_nom_subset(all_nom_slots, all_nom_rho, C_nom, query_idx, q_nom_s, q_nom_r);
    compute_psi_for_head(H, U_q, cliff_q, cmiss_q, Psi_q, q_sq);
    if (H.r_tang > 0 && H.tang_lm.rows() == R && H.tang_lm.cols() > 0) {
      std::vector<int> seq_q(N);
      std::iota(seq_q.begin(), seq_q.end(), 0);
      gather_tang_subset(U_q, seq_q, H.tang_chan_idx, T_q, H.tang_scale);
    }

    std::vector<int> q_folds(N), lm_folds(R);
    for (int i = 0; i < N; ++i) q_folds[i] = fold_of[query_idx[i]];
    for (int j = 0; j < R; ++j) lm_folds[j] = fold_of[lm_eval_idx[j]];

    std::vector<uint8_t> lm_valid(R, 0u);
    if (H.lm_h.cols() == 1) {
      for (int j = 0; j < R; ++j) lm_valid[j] = (H.lm_h(j, 0) > 1e-12) ? 1u : 0u;
    } else {
      for (int j = 0; j < R; ++j) lm_valid[j] = (H.lm_h.row(j).maxCoeff() > 1e-12) ? 1u : 0u;
    }

    Eigen::VectorXf nu_nom(C_nom);
    for (int c = 0; c < C_nom; ++c) nu_nom(c) = std::exp(H.log_nu_nom(c));
    std::vector<int> blas_nom, scalar_nom, blas_oh_off, blas_oh_w;
    std::vector<float> blas_sqrt_nu;
    int W_oh = 0;
    const bool have_nom_arrays = (C_nom > 0) &&
                                 (q_nom_s.size() >= static_cast<size_t>(N) * C_nom) &&
                                 (q_nom_r.size() >= static_cast<size_t>(N) * C_nom) &&
                                 (H.lm_nom_slots.size() >= static_cast<size_t>(R) * C_nom) &&
                                 (H.lm_nom_rho.size() >= static_cast<size_t>(R) * C_nom);
    if (have_nom_arrays) {
      for (int c = 0; c < C_nom; ++c) {
        if (nu_nom(c) <= 0.0f) continue;
        int w_c = std::max(1, nom_chans[c].n_slots + 1);
        if (w_c <= 64) {
          blas_nom.push_back(c);
          blas_oh_off.push_back(W_oh);
          blas_oh_w.push_back(w_c);
          blas_sqrt_nu.push_back(std::sqrt(nu_nom(c)));
          W_oh += w_c;
        } else {
          scalar_nom.push_back(c);
        }
      }
    }
    const int B_nom = static_cast<int>(blas_nom.size());
    const bool has_blas_nom = (B_nom > 0 && W_oh > 0);
    Eigen::MatrixXf M_lm;
    if (has_blas_nom) {
      M_lm.resize(R, W_oh);
      for (int j = 0; j < R; ++j) {
        const uint16_t* lns = H.lm_nom_slots.data() + static_cast<size_t>(j) * C_nom;
        const float* lnr = H.lm_nom_rho.data() + static_cast<size_t>(j) * C_nom;
        for (int b = 0; b < B_nom; ++b) {
          int c = blas_nom[b];
          int w_b = blas_oh_w[b];
          int off_b = blas_oh_off[b];
          float val = blas_sqrt_nu[b] * lnr[c];
          int sl_lm = std::clamp(static_cast<int>(lns[c]), 0, w_b - 1);
          for (int s = 0; s < w_b; ++s) M_lm(j, off_b + s) = (s == sl_lm) ? 0.0f : val;
        }
      }
    }

    const int k_top = std::min(H.top_k, R);
    const double lam0 = std::exp(static_cast<double>(H.log_lambda0));
    const double d_ref_val = std::max(0.0, static_cast<double>(H.d_ref));
    constexpr int kBlk = 64;
    const int n_blks = (N + kBlk - 1) / kBlk;
    const int blk_cap = std::min(kBlk, std::max(1, N));
    auto cand_less = [](const std::pair<float, int>& a, const std::pair<float, int>& b) -> bool {
      return (a.first != b.first) ? (a.first < b.first) : (a.second < b.second);
    };

#ifdef _OPENMP
#pragma omp parallel if (N >= 16)
#endif
    {
#ifdef _OPENMP
      ScopedSingleThreadBLAS blas_guard(omp_in_parallel() != 0);
#else
      ScopedSingleThreadBLAS blas_guard(false);
#endif
      Eigen::MatrixXf D_T(R, blk_cap);
      Eigen::MatrixXf Oh_q, Nom_T;
      if (has_blas_nom) {
        Oh_q.resize(W_oh, blk_cap);
        Nom_T.resize(R, blk_cap);
      }
      std::vector<std::pair<float, int>> top_heap(std::max(1, k_top));
      std::vector<double> wk_res(std::max(1, k_top), 0.0);
      double delta_st[32];
      std::vector<double> delta_heap;
      if (out_dim > 32) delta_heap.resize(out_dim);
      double* delta_buf = (out_dim <= 32) ? delta_st : delta_heap.data();

#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
      for (int b_idx = 0; b_idx < n_blks; ++b_idx) {
        const int r0 = b_idx * kBlk;
        const int nb = std::min(kBlk, N - r0);
        if (H.d_tot > 0) {
          math::gemm_f32_raw(false, true, R, nb, H.d_tot,
                             H.Psi_lm.data(), R, Psi_q.data() + r0, N,
                             D_T.data(), R, -2.0f, 0.0f);
        } else {
          std::fill(D_T.data(), D_T.data() + static_cast<size_t>(R) * nb, 0.0f);
        }
        if (has_blas_nom) {
          std::memset(Oh_q.data(), 0, static_cast<size_t>(W_oh) * nb * sizeof(float));
          for (int lb = 0; lb < nb; ++lb) {
            int row = r0 + lb;
            const uint16_t* qns = q_nom_s.data() + static_cast<size_t>(row) * C_nom;
            const float* qnr = q_nom_r.data() + static_cast<size_t>(row) * C_nom;
            float* oh_col = Oh_q.data() + static_cast<size_t>(lb) * W_oh;
            for (int b = 0; b < B_nom; ++b) {
              int c = blas_nom[b];
              float val = blas_sqrt_nu[b] * qnr[c];
              int sl = std::clamp(static_cast<int>(qns[c]), 0, blas_oh_w[b] - 1);
              oh_col[blas_oh_off[b] + sl] = val;
            }
          }
          math::gemm_f32_raw(false, false, R, nb, W_oh,
                             M_lm.data(), R, Oh_q.data(), W_oh,
                             Nom_T.data(), R, 1.0f, 0.0f);
        }

        for (int lb = 0; lb < nb; ++lb) {
          const int row = r0 + lb;
          const int orig_row = query_idx[row];
          const float qs = q_sq(row);
          const int qf = q_folds[row];
          const uint16_t* qns = have_nom_arrays ? (q_nom_s.data() + static_cast<size_t>(row) * C_nom) : nullptr;
          const float* qnr = have_nom_arrays ? (q_nom_r.data() + static_cast<size_t>(row) * C_nom) : nullptr;
          const float* d_col = D_T.data() + static_cast<size_t>(lb) * R;
          const float* n_col = has_blas_nom ? (Nom_T.data() + static_cast<size_t>(lb) * R) : nullptr;
          const float* lm_sq_ptr = H.psi_lm_sq.data();

          int heap_sz = 0;
          float worst_d = std::numeric_limits<float>::infinity();
          for (int j = 0; j < R; ++j) {
            if (!lm_valid[j] || lm_folds[j] == qf) continue;
            float dp = std::max(0.0f, qs + lm_sq_ptr[j] + d_col[j]);
            float dn = has_blas_nom ? std::max(0.0f, n_col[j]) : 0.0f;
            if (!scalar_nom.empty() && qns && qnr) {
              const uint16_t* lns = H.lm_nom_slots.data() + static_cast<size_t>(j) * C_nom;
              const float* lnr = H.lm_nom_rho.data() + static_cast<size_t>(j) * C_nom;
              for (int c : scalar_nom) {
                if (qns[c] != lns[c]) dn += nu_nom(c) * qnr[c] * lnr[c];
              }
            }
            float dist = dp + dn;
            if (heap_sz < k_top) {
              top_heap[heap_sz++] = {dist, j};
              if (heap_sz == k_top) {
                std::make_heap(top_heap.begin(), top_heap.begin() + k_top, cand_less);
                worst_d = top_heap[0].first;
              }
            } else if (dist < worst_d) {
              std::pop_heap(top_heap.begin(), top_heap.begin() + k_top, cand_less);
              top_heap[k_top - 1] = {dist, j};
              std::push_heap(top_heap.begin(), top_heap.begin() + k_top, cand_less);
              worst_d = top_heap[0].first;
            }
          }
          if (heap_sz == 0) continue;
          if (heap_sz == k_top) {
            std::sort_heap(top_heap.begin(), top_heap.begin() + heap_sz, cand_less);
          } else {
            std::sort(top_heap.begin(), top_heap.begin() + heap_sz, cand_less);
          }
          for (int ci = 0; ci < n_cands; ++ci) {
            compute_res_delta_from_top_heap(
                cfg.task, out_dim, lam0, d_ref_val,
                top_heap, heap_sz, s3_curv_lm, s3_grad_lm,
                bw_cands[ci], reg_cands[ci], &res_p0_vec, H,
                &H.tang_lm, (T_q.rows() == N ? &T_q : nullptr), row, tang_cands[ci],
                wk_res.data(), delta_buf);
            for (int co = 0; co < out_dim; ++co) cands_delta_oof[ci](orig_row, co) = delta_buf[co];
          }
        }
      }
    }
  }

  void consolidate_heads(const Eigen::MatrixXd& macro_oof_eta,
                         const std::vector<Eigen::MatrixXd>& head_oof_etas,
                         const double* y_raw, const double* sw,
                         Eigen::MatrixXd& out_eta) {
    const int N = static_cast<int>(macro_oof_eta.rows());
    const int n_h = static_cast<int>(head_oof_etas.size());
    head_weights.assign(1 + n_h, 0.0);
    if (n_h == 0) {
      head_weights[0] = 1.0;
      out_eta = macro_oof_eta;
      return;
    }

    const bool use_ts = (cfg.use_ts_refinement && cfg.task != TaskType::Regression);
    math::TSRefContext ts_ctx;
    if (use_ts) ts_ctx.init(cfg.task, N, out_dim, y_raw, 1.0, sw);
    auto eval_l = [&](const Eigen::MatrixXd& eta, double* b_out = nullptr) -> double {
      if (use_ts) {
        return math::compute_ts_refinement(cfg.task, N, out_dim, eta.data(), y_raw, 1.0, b_out,
                                           &ts_ctx, nullptr, nullptr, sw);
      }
      if (b_out) *b_out = 1.0;
      return math::compute_task_loss_from_eta(cfg.task, N, out_dim, eta.data(), y_raw, sw);
    };

    // Start from best single head (default: Head 0), then check paired-t convexity against macro and sibling heads
    std::vector<double> cur_w(1 + n_h, 0.0);
    cur_w[1] = 1.0;
    Eigen::MatrixXd best_eta = head_oof_etas[0];
    double best_b = 1.0;
    double best_l = eval_l(best_eta, &best_b);

    // Check if Macro beats Head 0 or if sibling single heads beat Head 0 clearly
    double macro_b = 1.0;
    double macro_l = eval_l(macro_oof_eta, &macro_b);
    const double t_gate = (N < 600) ? 1.50 : 1.28;

    auto try_weights = [&](const std::vector<double>& cw) {
      Eigen::MatrixXd cand = cw[0] * macro_oof_eta;
      for (int h = 0; h < n_h; ++h) {
        if (cw[h + 1] > 0.0) cand.noalias() += cw[h + 1] * head_oof_etas[h];
      }
      double cb = 1.0;
      double lc = eval_l(cand, &cb);
      if (!std::isfinite(lc) || lc >= best_l - std::max(1e-12, 1e-5 * std::abs(best_l))) return;
      math::PairedOOFResult pr = math::eval_paired_oof_improvement(
          cfg.task, N, out_dim, best_eta.data(), cand.data(), y_raw, best_b, cb, sw);
      if (pr.mean_d > 0.0 && pr.t_stat > t_gate) {
        best_l = lc;
        best_b = cb;
        best_eta = std::move(cand);
        cur_w = cw;
      }
    };

    for (int h = 1; h < n_h; ++h) {
      std::vector<double> cw(1 + n_h, 0.0);
      cw[h + 1] = 1.0;
      try_weights(cw);
    }
    if (macro_l < best_l) {
      std::vector<double> cw(1 + n_h, 0.0);
      cw[0] = 1.0;
      try_weights(cw);
    }

    // Coarse simplex search over [macro, head_0, head_1, (head_2)]
    const double wm_grid[4] = {0.0, 0.15, 0.35, 0.65};
    if (n_h == 1) {
      for (double wm : wm_grid) {
        std::vector<double> cw = {wm, 1.0 - wm};
        try_weights(cw);
      }
    } else if (n_h == 2) {
      const double w0_grid[5] = {0.0, 0.25, 0.50, 0.75, 1.0};
      for (double wm : wm_grid) {
        for (double alpha : w0_grid) {
          std::vector<double> cw = {wm, (1.0 - wm) * alpha, (1.0 - wm) * (1.0 - alpha)};
          try_weights(cw);
        }
      }
    } else {
      const double steps[5] = {0.0, 0.25, 0.50, 0.75, 1.0};
      for (double wm : wm_grid) {
        double rem = 1.0 - wm;
        for (double a0 : steps) {
          for (double a1 : steps) {
            if (a0 + a1 > 1.001) continue;
            double a2 = std::max(0.0, 1.0 - a0 - a1);
            std::vector<double> cw(1 + n_h, 0.0);
            cw[0] = wm; cw[1] = rem * a0; cw[2] = rem * a1; cw[3] = rem * a2;
            try_weights(cw);
          }
        }
      }
    }

    // Prune negligible-weight head weights (< 0.01) cleanly and renormalize
    bool pruned_any = false;
    double w_tot = cur_w[0];
    for (int h = 0; h < n_h; ++h) {
      if (cur_w[h + 1] > 0.0 && cur_w[h + 1] < 0.01) {
        cur_w[h + 1] = 0.0;
        pruned_any = true;
      }
      w_tot += cur_w[h + 1];
    }
    if (pruned_any && w_tot > 1e-12) {
      for (double& wv : cur_w) wv /= w_tot;
      best_eta = cur_w[0] * macro_oof_eta;
      for (int h = 0; h < n_h; ++h) {
        if (cur_w[h + 1] > 0.0) best_eta.noalias() += cur_w[h + 1] * head_oof_etas[h];
      }
    }

    head_weights = std::move(cur_w);
    out_eta = std::move(best_eta);
  }

  void fit_calibration(const Eigen::MatrixXd& oof_eta, const double* y_raw, const double* sw,
                       bool use_ext_val_cal = false) {
    temp_scale = 1.0;
    use_beta_cal = false;
    cal_beta_a = 1.0;
    cal_beta_b = 1.0;
    cal_bias.assign(out_dim, 0.0);
    if (cfg.task == TaskType::Regression || !cfg.use_ts_refinement) return;

    const int N = static_cast<int>(oof_eta.rows());
    if (use_ext_val_cal && N >= 24 && N < 40) {
      std::vector<int> all_rows(N);
      std::iota(all_rows.begin(), all_rows.end(), 0);
      double sb = 1.0;
      std::vector<double> sbias;
      math::fit_affine_calibration_on_rows(cfg.task, N, out_dim, oof_eta.data(), y_raw,
                                           all_rows, false, sb, sbias, sw);
      if (std::isfinite(sb) && sb > 0.1 && sb <= 1.0) {
        double l0 = math::compute_task_loss_from_eta(cfg.task, N, out_dim, oof_eta.data(), y_raw, sw);
        Eigen::MatrixXd sc_eta = sb * oof_eta;
        double l1 = math::compute_task_loss_from_eta(cfg.task, N, out_dim, sc_eta.data(), y_raw, sw);
        if (std::isfinite(l1) && l1 < l0) temp_scale = sb;
      }
      return;
    }
    if (N < 40) return;
    math::AffineCalibrationResult cal = math::fit_cv_affine_calibration(
        cfg.task, N, out_dim, oof_eta.data(), y_raw, cfg.seed + 551, sw);
    if (cal.accepted) {
      temp_scale = cal.beta;
      use_beta_cal = cal.beta_cal_used && (cfg.task == TaskType::Binary);
      cal_beta_a = use_beta_cal ? cal.beta_a : 1.0;
      cal_beta_b = use_beta_cal ? cal.beta_b : 1.0;
      if (static_cast<int>(cal.bias.size()) == out_dim) cal_bias = cal.bias;
    }
  }

  void fit_se_calibration(const Eigen::MatrixXd& oof_eta, const Eigen::VectorXd& neff,
                          const Eigen::VectorXd& lev, const double* y_raw, const double* sw) {
    const int N = static_cast<int>(oof_eta.rows());
    min_se = std::max(1e-6 * y_std, 1e-8);
    if (N <= 1) { se_c0 = y_std * y_std; se_c1 = 0.0; return; }

    Eigen::MatrixXd probs;
    if (cfg.task != TaskType::Regression) probs = logits_to_predictions(apply_calibration_to_logits(oof_eta));

    double w_sum = 0.0, sx = 0.0, sy = 0.0;
    std::vector<double> x_vec(N, 0.0), y_sq_err(N, 0.0);
    for (int i = 0; i < N; ++i) {
      double e = 0.0;
      if (cfg.task == TaskType::Regression) {
        e = y_raw[i] - oof_eta(i, 0);
      } else if (cfg.task == TaskType::Binary) {
        e = y_raw[i] - probs(i, 0);
      } else {
        int cls = std::clamp(static_cast<int>(std::llround(y_raw[i])), 0, out_dim - 1);
        e = 1.0 - probs(i, cls);
      }
      double wi = sw ? sw[i] : 1.0;
      double xi = std::min(10.0, std::max(1.0 / std::max(0.1, neff(i)), lev(i)));
      x_vec[i] = xi;
      y_sq_err[i] = e * e;
      w_sum += wi;
      sx += wi * xi;
      sy += wi * y_sq_err[i];
    }
    if (w_sum <= 1e-12) { se_c0 = y_std * y_std; se_c1 = 0.0; return; }
    double mx = sx / w_sum, my = sy / w_sum;
    double vxx = 0.0, vxy = 0.0;
    for (int i = 0; i < N; ++i) {
      double wi = sw ? sw[i] : 1.0;
      double dx = x_vec[i] - mx;
      vxx += wi * dx * dx;
      vxy += wi * dx * (y_sq_err[i] - my);
    }
    double slope_ols = (vxx > 1e-12) ? std::max(0.0, vxy / vxx) : 0.0;
    se_c1 = std::max(0.10 * my, slope_ols);
    se_c0 = std::max(min_se * min_se, my - se_c1 * mx);
  }

  Eigen::MatrixXd apply_calibration_to_logits(const Eigen::MatrixXd& raw_eta) const {
    if (cfg.task == TaskType::Regression) return raw_eta;
    Eigen::MatrixXd out = raw_eta;
    const int N = static_cast<int>(out.rows());
    if (use_beta_cal && cfg.task == TaskType::Binary) {
      double cb = cal_bias.empty() ? 0.0 : cal_bias[0];
      for (int i = 0; i < N; ++i) out(i, 0) = math::apply_beta_cal_logit(out(i, 0), cal_beta_a, cal_beta_b, cb);
      return out;
    }
    if (std::abs(temp_scale - 1.0) > 1e-9) out *= temp_scale;
    for (int c = 0; c < out_dim && c < static_cast<int>(cal_bias.size()); ++c) {
      if (std::abs(cal_bias[c]) > 1e-12) out.col(c).array() += cal_bias[c];
    }
    return out;
  }

  Eigen::MatrixXd logits_to_predictions(const Eigen::MatrixXd& eta) const {
    if (cfg.task == TaskType::Regression) return eta;
    const int N = static_cast<int>(eta.rows());
    Eigen::MatrixXd out(N, out_dim);
    if (cfg.task == TaskType::Binary) {
      for (int i = 0; i < N; ++i) out(i, 0) = 1.0 / (1.0 + std::exp(-std::clamp(eta(i, 0), -40.0, 40.0)));
      return out;
    }
    for (int i = 0; i < N; ++i) {
      double mx = eta(i, 0);
      for (int c = 1; c < out_dim; ++c) mx = std::max(mx, eta(i, c));
      double se = 0.0;
      for (int c = 0; c < out_dim; ++c) {
        double ev = std::exp(std::clamp(eta(i, c) - mx, -60.0, 0.0));
        out(i, c) = ev;
        se += ev;
      }
      double inv_s = (se > 0.0) ? (1.0 / se) : (1.0 / out_dim);
      for (int c = 0; c < out_dim; ++c) out(i, c) *= inv_s;
    }
    return out;
  }

  void compute_feature_importances() {
    feat_importances.assign(n_features, 0.0);
    if (n_features <= 0) return;

    auto add_te_imp = [&](int t, double val) {
      if (t < disc_te.n_1d_cols && t < static_cast<int>(disc_te.source_cols.size())) {
        int col = disc_te.source_cols[t];
        if (col >= 0 && col < n_features) feat_importances[col] += val;
      } else {
        int p = t - disc_te.n_1d_cols;
        if (p >= 0 && p < static_cast<int>(disc_te.pair_col_a.size())) {
          int ca = disc_te.pair_col_a[p], cb = disc_te.pair_col_b[p];
          if (ca >= 0 && ca < n_features) feat_importances[ca] += 0.5 * val;
          if (cb >= 0 && cb < n_features) feat_importances[cb] += 0.5 * val;
        }
      }
    };

    auto add_chan_imp = [&](int ch_idx, double val) {
      if (ch_idx >= 0 && ch_idx < P_cont) {
        int col = chan_source_col[ch_idx];
        if (col >= 0 && col < n_features) feat_importances[col] += val;
      } else if (ch_idx >= P_cont && ch_idx < D_in) {
        add_te_imp(ch_idx - P_cont, val);
      }
    };

    double wm = head_weights.empty() ? 0.0 : head_weights[0];
    if (wm > 1e-6 && W_macro.rows() == macro_design_cols()) {
      for (int p = 0; p < P_cont; ++p) {
        add_chan_imp(p, wm * W_macro.row(p).squaredNorm());
      }
      for (int t = 0; t < D_te; ++t) {
        add_te_imp(t, wm * W_macro.row(P_cont + t).squaredNorm());
      }
      int col_off = D_in;
      for (size_t s = 0; s < macro_spline_cols.size(); ++s) {
        double sp_norm = 0.0;
        for (int k = 0; k < 5; ++k) sp_norm += W_macro.row(col_off++).squaredNorm();
        add_chan_imp(macro_spline_cols[s], wm * sp_norm);
      }
      for (size_t pr = 0; pr < macro_pair_a.size(); ++pr) {
        double e = wm * W_macro.row(col_off++).squaredNorm();
        add_chan_imp(macro_pair_a[pr], 0.5 * e);
        add_chan_imp(macro_pair_b[pr], 0.5 * e);
      }
    }

    for (size_t hi = 0; hi < heads.size(); ++hi) {
      double wh = (hi + 1 < head_weights.size()) ? head_weights[hi + 1] : 0.0;
      if (wh <= 1e-6) continue;
      const GLTHead& H = heads[hi];
      for (int p = 0; p < P_cont; ++p) {
        double e = std::exp(2.0 * H.log_s_cont(p));
        int col = chan_source_col[p];
        if (col >= 0 && col < n_features) feat_importances[col] += wh * e;
      }
      for (size_t m = 0; m < cliffs.size() && m < static_cast<size_t>(H.log_omega_cliff.size()); ++m) {
        int col = cliffs[m].col;
        if (col >= 0 && col < n_features) feat_importances[col] += wh * std::exp(static_cast<double>(H.log_omega_cliff(m)));
      }
      for (size_t c = 0; c < nom_chans.size() && c < static_cast<size_t>(H.log_nu_nom.size()); ++c) {
        int col = nom_chans[c].col;
        if (col >= 0 && col < n_features) feat_importances[col] += wh * std::exp(static_cast<double>(H.log_nu_nom(c)));
      }
      for (int t = 0; t < D_te; ++t) {
        add_te_imp(t, wh * std::exp(2.0 * static_cast<double>(H.log_gamma_te(t))));
      }
      if (H.emb_dim > 0 && D_in > 0) {
        Eigen::MatrixXf M_eff = H.V_lin;
        if (H.hid_dim > 0) M_eff.noalias() += H.W2 * H.W1;
        for (int p = 0; p < P_cont; ++p) {
          int col = chan_source_col[p];
          if (col >= 0 && col < n_features) feat_importances[col] += wh * static_cast<double>(M_eff.col(p).squaredNorm());
        }
        for (int t = 0; t < D_te; ++t) {
          add_te_imp(t, wh * static_cast<double>(M_eff.col(P_cont + t).squaredNorm()));
        }
      }
    }

    double sum_imp = 0.0;
    for (double& v : feat_importances) {
      if (!std::isfinite(v) || v < 0.0) v = 0.0;
      sum_imp += v;
    }
    if (sum_imp > 1e-18) {
      for (double& v : feat_importances) v /= sum_imp;
    }
  }
};

} // namespace tabweave

#endif // TABWEAVE_GEODESIC_TRANSPORT_HPP
