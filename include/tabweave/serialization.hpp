#ifndef TABWEAVE_SERIALIZATION_HPP
#define TABWEAVE_SERIALIZATION_HPP

#include "geodesic_transport.hpp"
#include "math_primitives.hpp"
#include "modulated_trunk.hpp"
#include "quantized_grid.hpp"
#include "regime_trees.hpp"
#include "spectral_anchor.hpp"
#include "uncertainty_head.hpp"
#include "weave_icl.hpp"
#include <Eigen/Dense>
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace tabweave {

class TabWeaveModel;

namespace detail {

constexpr uint32_t kSerializationVersion = 15u;
constexpr uint8_t kSerializationMagic[4] = {'T', 'W', 'V', '1'};

inline uint64_t fnv1a_64(const uint8_t* data, size_t len) noexcept {
  uint64_t h = 14695981039346656037ULL;
  for (size_t i = 0; i < len; ++i) {
    h ^= static_cast<uint64_t>(data[i]);
    h *= 1099511628211ULL;
  }
  return h;
}

class BinWriter {
public:
  std::vector<uint8_t> buf;

  explicit BinWriter(size_t reserve_bytes = 2u * 1024u * 1024u) {
    buf.reserve(reserve_bytes);
  }

  void write_bytes(const void* src, size_t n_bytes) {
    if (n_bytes == 0) return;
    const size_t old_sz = buf.size();
    buf.resize(old_sz + n_bytes);
    std::memcpy(buf.data() + old_sz, src, n_bytes);
  }

  template <typename T>
  void write_val(const T& v) {
    static_assert(std::is_trivially_copyable_v<T>);
    write_bytes(&v, sizeof(T));
  }

  void write_bool(bool v) {
    uint8_t b = v ? 1u : 0u;
    write_val(b);
  }

  void write_i32(int32_t v) { write_val(v); }
  void write_u32(uint32_t v) { write_val(v); }
  void write_i64(int64_t v) { write_val(v); }
  void write_u64(uint64_t v) { write_val(v); }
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

  void write_bool_vec(const std::vector<bool>& v) {
    uint64_t n = static_cast<uint64_t>(v.size());
    write_u64(n);
    if (n == 0) return;
    const size_t old_sz = buf.size();
    buf.resize(old_sz + static_cast<size_t>(n));
    uint8_t* dst = buf.data() + old_sz;
    for (size_t i = 0; i < v.size(); ++i) {
      dst[i] = v[i] ? 1u : 0u;
    }
  }

  void write_vec_xd(const Eigen::VectorXd& v) {
    int64_t n = static_cast<int64_t>(v.size());
    write_i64(n);
    if (n > 0) write_bytes(v.data(), static_cast<size_t>(n) * sizeof(double));
  }

  void write_vec_xf(const Eigen::VectorXf& v) {
    int64_t n = static_cast<int64_t>(v.size());
    write_i64(n);
    if (n > 0) write_bytes(v.data(), static_cast<size_t>(n) * sizeof(float));
  }

  void write_mat_xd(const Eigen::MatrixXd& m) {
    int64_t r = static_cast<int64_t>(m.rows());
    int64_t c = static_cast<int64_t>(m.cols());
    write_i64(r);
    write_i64(c);
    if (r > 0 && c > 0) {
      write_bytes(m.data(), static_cast<size_t>(r) * static_cast<size_t>(c) * sizeof(double));
    }
  }

  void write_mat_xf(const Eigen::MatrixXf& m) {
    int64_t r = static_cast<int64_t>(m.rows());
    int64_t c = static_cast<int64_t>(m.cols());
    write_i64(r);
    write_i64(c);
    if (r > 0 && c > 0) {
      write_bytes(m.data(), static_cast<size_t>(r) * static_cast<size_t>(c) * sizeof(float));
    }
  }
};

class BinReader {
public:
  BinReader(const uint8_t* data, size_t payload_end)
      : data_(data), pos_(0), end_(payload_end) {}

  size_t pos() const noexcept { return pos_; }
  size_t end() const noexcept { return end_; }
  const uint8_t* cur_ptr() const noexcept { return data_ + pos_; }
  void advance(size_t n_bytes) {
    ensure_available(n_bytes);
    pos_ += n_bytes;
  }

  void ensure_available(size_t n_bytes) const {
    if (pos_ > end_ || n_bytes > end_ - pos_) {
      throw std::runtime_error("TabWeave deserialization error: unexpected end of buffer");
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
    if (b > 1u) {
      throw std::runtime_error("TabWeave deserialization error: invalid boolean byte");
    }
    return b != 0u;
  }

  int32_t read_i32() { return read_val<int32_t>(); }
  uint32_t read_u32() { return read_val<uint32_t>(); }
  int64_t read_i64() { return read_val<int64_t>(); }
  uint64_t read_u64() { return read_val<uint64_t>(); }
  float read_f32() { return read_val<float>(); }
  double read_f64() { return read_val<double>(); }
  uint8_t read_u8() { return read_val<uint8_t>(); }

  size_t read_checked_count(size_t elem_size) {
    uint64_t n = read_u64();
    if (elem_size > 0 && n > (end_ - pos_) / elem_size) {
      throw std::runtime_error("TabWeave deserialization error: corrupt vector count");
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

  void read_bool_vec(std::vector<bool>& out) {
    size_t n = read_checked_count(sizeof(uint8_t));
    out.resize(n);
    if (n == 0) return;
    ensure_available(n);
    const uint8_t* src = data_ + pos_;
    for (size_t i = 0; i < n; ++i) {
      if (src[i] > 1u) {
        throw std::runtime_error("TabWeave deserialization error: invalid boolean byte");
      }
      out[i] = (src[i] != 0u);
    }
    pos_ += n;
  }

  void read_vec_xd(Eigen::VectorXd& out) {
    int64_t n = read_i64();
    if (n < 0 || static_cast<uint64_t>(n) > (end_ - pos_) / sizeof(double)) {
      throw std::runtime_error("TabWeave deserialization error: invalid VectorXd length");
    }
    out.resize(static_cast<Eigen::Index>(n));
    if (n > 0) read_bytes(out.data(), static_cast<size_t>(n) * sizeof(double));
  }

  void read_vec_xf(Eigen::VectorXf& out) {
    int64_t n = read_i64();
    if (n < 0 || static_cast<uint64_t>(n) > (end_ - pos_) / sizeof(float)) {
      throw std::runtime_error("TabWeave deserialization error: invalid VectorXf length");
    }
    out.resize(static_cast<Eigen::Index>(n));
    if (n > 0) read_bytes(out.data(), static_cast<size_t>(n) * sizeof(float));
  }

  template <typename MatT, typename ElemT>
  void read_mat_impl(MatT& out, const char* label) {
    int64_t r = read_i64();
    int64_t c = read_i64();
    if (r < 0 || c < 0) {
      throw std::runtime_error(std::string("TabWeave deserialization error: negative dims in ") + label);
    }
    uint64_t ur = static_cast<uint64_t>(r);
    uint64_t uc = static_cast<uint64_t>(c);
    if (ur > 0 && uc > 0) {
      uint64_t avail_elems = (end_ - pos_) / sizeof(ElemT);
      if (ur > avail_elems || uc > avail_elems / ur) {
        throw std::runtime_error(std::string("TabWeave deserialization error: corrupt dims in ") + label);
      }
    }
    out.resize(static_cast<Eigen::Index>(r), static_cast<Eigen::Index>(c));
    if (r > 0 && c > 0) {
      read_bytes(out.data(), static_cast<size_t>(r) * static_cast<size_t>(c) * sizeof(ElemT));
    }
  }

  void read_mat_xd(Eigen::MatrixXd& out) { read_mat_impl<Eigen::MatrixXd, double>(out, "MatrixXd"); }
  void read_mat_xf(Eigen::MatrixXf& out) { read_mat_impl<Eigen::MatrixXf, float>(out, "MatrixXf"); }

private:
  const uint8_t* data_ = nullptr;
  size_t pos_ = 0;
  size_t end_ = 0;
};

inline void write_task(BinWriter& w, TaskType t) { w.write_u8(static_cast<uint8_t>(t)); }
inline TaskType read_task(BinReader& r) {
  uint8_t v = r.read_u8();
  if (v > 2u) throw std::runtime_error("TabWeave deserialization error: invalid TaskType");
  return static_cast<TaskType>(v);
}

inline void write_stage(BinWriter& w, AblationStage s) { w.write_u8(static_cast<uint8_t>(s)); }
inline AblationStage read_stage(BinReader& r) {
  uint8_t v = r.read_u8();
  if (v < 1u || v > 5u) throw std::runtime_error("TabWeave deserialization error: invalid AblationStage");
  return static_cast<AblationStage>(v);
}

inline void write_column_summary(BinWriter& w, const ColumnSummary& cs) {
  w.write_f64(cs.finite_mean);
  w.write_f64(cs.finite_sd);
  w.write_f64(cs.median);
  w.write_f64(cs.iqr_scale);
  w.write_f64(cs.center);
  w.write_f64(cs.inv_scale);
  w.write_f64(cs.missing_frac);
  w.write_bool(cs.has_missing);
  w.write_bool(cs.is_constant);
  w.write_i32(cs.n_bins);
  w.write_i32(cs.n_unique);
  w.write_bool(cs.is_discrete);
  w.write_bool(cs.is_categorical);
  w.write_bool(cs.is_hi_card_int);
  w.write_i32(cs.hi_card_idx);
  w.write_pod_vec(cs.hi_card_keys);
  w.write_pod_vec(cs.edges);
  w.write_bool(cs.use_skew_warp);
  w.write_f64(cs.warp_center);
  w.write_f64(cs.warp_inv_scale);
}

inline void read_column_summary(BinReader& r, ColumnSummary& cs, uint32_t ver) {
  cs.finite_mean = r.read_f64();
  cs.finite_sd = r.read_f64();
  cs.median = r.read_f64();
  cs.iqr_scale = r.read_f64();
  cs.center = r.read_f64();
  cs.inv_scale = r.read_f64();
  cs.missing_frac = r.read_f64();
  cs.has_missing = r.read_bool();
  cs.is_constant = r.read_bool();
  cs.n_bins = r.read_i32();
  cs.n_unique = r.read_i32();
  cs.is_discrete = r.read_bool();
  cs.is_categorical = (ver >= 2u) ? r.read_bool() : false;
  cs.is_hi_card_int = r.read_bool();
  cs.hi_card_idx = r.read_i32();
  r.read_pod_vec(cs.hi_card_keys);
  r.read_pod_vec(cs.edges);
  cs.use_skew_warp = r.read_bool();
  cs.warp_center = r.read_f64();
  cs.warp_inv_scale = r.read_f64();
}

inline void write_split_knot(BinWriter& w, const SplitKnot& kn) {
  w.write_i32(kn.col);
  w.write_u8(kn.bin);
  w.write_f32(kn.threshold_z);
  w.write_f64(kn.gain_score);
  w.write_bool(kn.is_cat);
}

inline void read_split_knot(BinReader& r, SplitKnot& kn) {
  kn.col = r.read_i32();
  kn.bin = r.read_u8();
  kn.threshold_z = r.read_f32();
  kn.gain_score = r.read_f64();
  kn.is_cat = r.read_bool();
}

inline void write_dual_grid(BinWriter& w, const DualFeatureGrid& g) {
  w.write_i32(g.n_cols);
  w.write_i32(g.max_bins);
  w.write_f64(g.soft_clip_bound);
  w.write_u64(static_cast<uint64_t>(g.cols.size()));
  for (const auto& cs : g.cols) write_column_summary(w, cs);
  w.write_pod_vec(g.missing_cols);
  w.write_pod_vec(g.hi_card_cols);
  w.write_pod_vec(g.explicit_cat_mask);
  w.write_u64(static_cast<uint64_t>(g.discovered_knots.size()));
  for (const auto& kn : g.discovered_knots) write_split_knot(w, kn);
  w.write_pod_vec(g.feat_gain_totals);
}

inline void read_dual_grid(BinReader& r, DualFeatureGrid& g, uint32_t ver) {
  g.n_cols = r.read_i32();
  g.max_bins = r.read_i32();
  g.soft_clip_bound = r.read_f64();
  size_t nc = r.read_checked_count(sizeof(int32_t) * 2);
  g.cols.resize(nc);
  for (size_t i = 0; i < nc; ++i) read_column_summary(r, g.cols[i], ver);
  r.read_pod_vec(g.missing_cols);
  r.read_pod_vec(g.hi_card_cols);
  if (ver >= 2u) {
    r.read_pod_vec(g.explicit_cat_mask);
  } else {
    g.explicit_cat_mask.clear();
  }
  size_t nk = r.read_checked_count(sizeof(int32_t));
  g.discovered_knots.resize(nk);
  for (size_t i = 0; i < nk; ++i) read_split_knot(r, g.discovered_knots[i]);
  r.read_pod_vec(g.feat_gain_totals);
}

inline void write_disc_te(BinWriter& w, const DiscreteTargetEncoder& te) {
  w.write_i32(te.n_te_cols);
  w.write_i32(te.n_channels);
  w.write_pod_vec(te.source_cols);
  w.write_pod_vec(te.hi_card_slot_idx);
  w.write_pod_vec(te.num_slots);
  w.write_u64(static_cast<uint64_t>(te.slot_lookup.size()));
  for (const auto& lv : te.slot_lookup) w.write_pod_vec(lv);
  w.write_vec_xd(te.te_mean);
  w.write_vec_xd(te.te_inv_std);
  w.write_i32(te.n_1d_cols);
  w.write_i32(te.n_pair_cols);
  w.write_pod_vec(te.is_freq_col);
  w.write_pod_vec(te.pair_col_a);
  w.write_pod_vec(te.pair_col_b);
  w.write_pod_vec(te.pair_hi_a);
  w.write_pod_vec(te.pair_hi_b);
  w.write_pod_vec(te.pair_nb_a);
  w.write_pod_vec(te.pair_nb_b);
  w.write_u64(static_cast<uint64_t>(te.pair_keys.size()));
  for (const auto& kv : te.pair_keys) w.write_pod_vec(kv);
  w.write_u64(static_cast<uint64_t>(te.pair_lookup.size()));
  for (const auto& lv : te.pair_lookup) w.write_pod_vec(lv);
}

inline void read_disc_te(BinReader& r, DiscreteTargetEncoder& te, uint32_t ver) {
  te.n_te_cols = r.read_i32();
  te.n_channels = r.read_i32();
  r.read_pod_vec(te.source_cols);
  r.read_pod_vec(te.hi_card_slot_idx);
  r.read_pod_vec(te.num_slots);
  size_t nl = r.read_checked_count(sizeof(uint64_t));
  te.slot_lookup.resize(nl);
  for (size_t i = 0; i < nl; ++i) r.read_pod_vec(te.slot_lookup[i]);
  r.read_vec_xd(te.te_mean);
  r.read_vec_xd(te.te_inv_std);
  if (ver >= 4u) {
    te.n_1d_cols = r.read_i32();
    te.n_pair_cols = r.read_i32();
    r.read_pod_vec(te.is_freq_col);
    r.read_pod_vec(te.pair_col_a);
    r.read_pod_vec(te.pair_col_b);
    r.read_pod_vec(te.pair_hi_a);
    r.read_pod_vec(te.pair_hi_b);
    r.read_pod_vec(te.pair_nb_a);
    r.read_pod_vec(te.pair_nb_b);
    size_t npk = r.read_checked_count(sizeof(uint64_t));
    te.pair_keys.resize(npk);
    for (size_t i = 0; i < npk; ++i) r.read_pod_vec(te.pair_keys[i]);
    size_t npl = r.read_checked_count(sizeof(uint64_t));
    te.pair_lookup.resize(npl);
    for (size_t i = 0; i < npl; ++i) r.read_pod_vec(te.pair_lookup[i]);
  } else {
    te.n_1d_cols = te.n_te_cols;
    te.n_pair_cols = 0;
    te.is_freq_col.assign(std::max(0, te.n_1d_cols), 0u);
    te.pair_col_a.clear();
    te.pair_col_b.clear();
    te.pair_hi_a.clear();
    te.pair_hi_b.clear();
    te.pair_nb_a.clear();
    te.pair_nb_b.clear();
    te.pair_keys.clear();
    te.pair_lookup.clear();
  }
  te.clear_train_cache();
}

inline void write_spectral_anchor(BinWriter& w, const SpectralAnchor& a) {
  write_task(w, a.task);
  w.write_i32(a.n_cols);
  w.write_i32(a.n_miss_cols);
  w.write_i32(a.out_dim);
  w.write_i32(a.n_poly);
  w.write_i32(a.n_kernel_cols);
  w.write_i32(a.p_total);
  w.write_i32(a.latent_dim);
  w.write_bool(a.use_f32_nystrom);

  w.write_f64(a.y_mean);
  w.write_f64(a.y_std);
  w.write_pod_vec(a.base_logits);

  w.write_pod_vec(a.feat_scores);
  w.write_pod_vec(a.feat_bin_scores);
  w.write_pod_vec(a.feat_spec_scores);
  w.write_pod_vec(a.z_col_sd);
  w.write_vec_xd(a.eb_gate);
  w.write_f64(a.eb_g_min);
  write_disc_te(w, a.disc_te);

  w.write_pod_vec(a.poly_cols);
  w.write_f64(a.sigma_bw);
  w.write_u64(static_cast<uint64_t>(a.nystrom_blocks.size()));
  for (const auto& blk : a.nystrom_blocks) {
    w.write_pod_vec(blk.cols);
    w.write_vec_xf(blk.col_scales);
    w.write_i32(blk.kernel_type);
    w.write_mat_xf(blk.landmarks);
    w.write_vec_xf(blk.lm_sq_norms);
    w.write_mat_xd(blk.inv_sqrt_K);
    w.write_mat_xf(blk.inv_sqrt_K_f32);
  }
  w.write_u64(static_cast<uint64_t>(a.hinges.size()));
  for (const auto& hg : a.hinges) {
    w.write_i32(hg.col);
    w.write_f32(hg.threshold);
    w.write_f32(hg.sign);
    w.write_f64(hg.scale);
  }
  w.write_u64(static_cast<uint64_t>(a.pairs.size()));
  for (const auto& pr : a.pairs) {
    w.write_i32(pr.j1);
    w.write_i32(pr.j2);
    w.write_f64(pr.score);
  }

  w.write_vec_xd(a.phi_mean);
  w.write_vec_xd(a.phi_inv_std);
  w.write_vec_xd(a.col_penalty_mult);
  w.write_mat_xd(a.W_anchor);
  w.write_f64(a.selected_lambda);
  w.write_f64(a.selected_lam_rel);

  w.write_bool(a.use_anchor_in_latent);
  w.write_pod_vec(a.latent_source_cols);
  w.write_mat_xd(a.P_psi_gs);
  w.write_vec_xd(a.psi_mean);
  w.write_vec_xd(a.psi_inv_std);
}

inline void read_spectral_anchor(BinReader& r, SpectralAnchor& a, uint32_t ver) {
  a.task = read_task(r);
  a.n_cols = r.read_i32();
  a.n_miss_cols = r.read_i32();
  a.out_dim = r.read_i32();
  a.n_poly = r.read_i32();
  a.n_kernel_cols = r.read_i32();
  a.p_total = r.read_i32();
  a.latent_dim = r.read_i32();
  a.use_f32_nystrom = r.read_bool();

  a.y_mean = r.read_f64();
  a.y_std = r.read_f64();
  r.read_pod_vec(a.base_logits);

  r.read_pod_vec(a.feat_scores);
  r.read_pod_vec(a.feat_bin_scores);
  r.read_pod_vec(a.feat_spec_scores);
  r.read_pod_vec(a.z_col_sd);
  r.read_vec_xd(a.eb_gate);
  a.eb_g_min = r.read_f64();
  read_disc_te(r, a.disc_te, ver);

  r.read_pod_vec(a.poly_cols);
  a.sigma_bw = r.read_f64();
  size_t nb = r.read_checked_count(sizeof(uint64_t));
  a.nystrom_blocks.resize(nb);
  for (size_t i = 0; i < nb; ++i) {
    auto& blk = a.nystrom_blocks[i];
    r.read_pod_vec(blk.cols);
    r.read_vec_xf(blk.col_scales);
    blk.kernel_type = r.read_i32();
    r.read_mat_xf(blk.landmarks);
    r.read_vec_xf(blk.lm_sq_norms);
    r.read_mat_xd(blk.inv_sqrt_K);
    r.read_mat_xf(blk.inv_sqrt_K_f32);
  }
  size_t nh = r.read_checked_count(sizeof(int32_t) + sizeof(float) * 2 + sizeof(double));
  a.hinges.resize(nh);
  for (size_t i = 0; i < nh; ++i) {
    a.hinges[i].col = r.read_i32();
    a.hinges[i].threshold = r.read_f32();
    a.hinges[i].sign = r.read_f32();
    a.hinges[i].scale = r.read_f64();
  }
  size_t np = r.read_checked_count(sizeof(int32_t) * 2 + sizeof(double));
  a.pairs.resize(np);
  for (size_t i = 0; i < np; ++i) {
    a.pairs[i].j1 = r.read_i32();
    a.pairs[i].j2 = r.read_i32();
    a.pairs[i].score = r.read_f64();
  }

  r.read_vec_xd(a.phi_mean);
  r.read_vec_xd(a.phi_inv_std);
  r.read_vec_xd(a.col_penalty_mult);
  r.read_mat_xd(a.W_anchor);
  a.selected_lambda = r.read_f64();
  a.selected_lam_rel = r.read_f64();

  a.use_anchor_in_latent = r.read_bool();
  r.read_pod_vec(a.latent_source_cols);
  r.read_mat_xd(a.P_psi_gs);
  r.read_vec_xd(a.psi_mean);
  r.read_vec_xd(a.psi_inv_std);

  a.clear_train_cache();
}

inline void write_regime_tree_config(BinWriter& w, const RegimeTreeConfig& c) {
  w.write_i32(c.max_depth);
  w.write_i32(c.max_leaves);
  w.write_i32(c.n_rounds);
  w.write_i32(c.k_oob_folds);
  w.write_f64(c.learning_rate);
  w.write_f64(c.slope_lr);
  w.write_f64(c.lambda_level);
  w.write_f64(c.lambda_l1);
  w.write_f64(c.lambda_slope);
  w.write_f64(c.min_child_hess);
  w.write_f64(c.min_split_t2);
  w.write_f64(c.regime_alpha);
  w.write_f64(c.colsample);
  w.write_f64(c.subsample);
  w.write_i32(c.max_subsample_rows);
  w.write_bool(c.enable_cat_splits);
  w.write_bool(c.enable_regime_gain);
  w.write_bool(c.oblivious);
  w.write_bool(c.allow_dual_stream);
  w.write_bool(c.use_ts_refinement);
  w.write_f64(c.lr_decay_floor);
  w.write_bool(c.enable_cooldown);
  w.write_i32(c.fold_perm_seed);
  w.write_i32(c.min_child_cnt);
  w.write_bool(c.compute_u_oob);
  w.write_bool(c.compute_tree_std);
  w.write_i32(c.patience);
  w.write_i32(c.verbose);
}

inline void read_regime_tree_config(BinReader& r, RegimeTreeConfig& c) {
  c.max_depth = r.read_i32();
  c.max_leaves = r.read_i32();
  c.n_rounds = r.read_i32();
  c.k_oob_folds = r.read_i32();
  c.learning_rate = r.read_f64();
  c.slope_lr = r.read_f64();
  c.lambda_level = r.read_f64();
  c.lambda_l1 = r.read_f64();
  c.lambda_slope = r.read_f64();
  c.min_child_hess = r.read_f64();
  c.min_split_t2 = r.read_f64();
  c.regime_alpha = r.read_f64();
  c.colsample = r.read_f64();
  c.subsample = r.read_f64();
  c.max_subsample_rows = r.read_i32();
  c.enable_cat_splits = r.read_bool();
  c.enable_regime_gain = r.read_bool();
  c.oblivious = r.read_bool();
  c.allow_dual_stream = r.read_bool();
  c.use_ts_refinement = r.read_bool();
  c.lr_decay_floor = r.read_f64();
  c.enable_cooldown = r.read_bool();
  c.fold_perm_seed = r.read_i32();
  c.min_child_cnt = r.read_i32();
  c.compute_u_oob = r.read_bool();
  c.compute_tree_std = r.read_bool();
  c.patience = r.read_i32();
  c.verbose = r.read_i32();
  c.log_fn = nullptr;
  c.log_label = "SlopeTrees";
}

constexpr size_t kRegimeNodeWireBytes =
    sizeof(uint64_t) + sizeof(int32_t) * 3 + sizeof(float) * 13 + 2u;

constexpr bool kRegimeNodePackedPrefix =
    std::is_standard_layout_v<RegimeNode> &&
    std::is_trivially_copyable_v<RegimeNode> &&
    offsetof(RegimeNode, cat_left_mask) == 0 &&
    offsetof(RegimeNode, feature) == 8 &&
    offsetof(RegimeNode, left_child) == 12 &&
    offsetof(RegimeNode, right_child) == 16 &&
    offsetof(RegimeNode, delta_b) == 20 &&
    offsetof(RegimeNode, delta_u) == 24 &&
    offsetof(RegimeNode, psi_mu) == 40 &&
    offsetof(RegimeNode, psi_rad) == 56 &&
    offsetof(RegimeNode, bin_thr) == 72 &&
    offsetof(RegimeNode, flags) == 73 &&
    sizeof(RegimeNode) >= kRegimeNodeWireBytes;

inline void write_regime_node(BinWriter& w, const RegimeNode& nd) {
  if constexpr (kRegimeNodePackedPrefix) {
    w.write_bytes(&nd, kRegimeNodeWireBytes);
  } else {
    w.write_u64(nd.cat_left_mask);
    w.write_i32(nd.feature);
    w.write_i32(nd.left_child);
    w.write_i32(nd.right_child);
    w.write_f32(nd.delta_b);
    for (int i = 0; i < 4; ++i) w.write_f32(nd.delta_u[i]);
    for (int i = 0; i < 4; ++i) w.write_f32(nd.psi_mu[i]);
    for (int i = 0; i < 4; ++i) w.write_f32(nd.psi_rad[i]);
    w.write_u8(nd.bin_thr);
    w.write_u8(nd.flags);
  }
}

inline void read_regime_node(BinReader& r, RegimeNode& nd) {
  if constexpr (kRegimeNodePackedPrefix) {
    r.read_bytes(&nd, kRegimeNodeWireBytes);
  } else {
    nd.cat_left_mask = r.read_u64();
    nd.feature = r.read_i32();
    nd.left_child = r.read_i32();
    nd.right_child = r.read_i32();
    nd.delta_b = r.read_f32();
    for (int i = 0; i < 4; ++i) nd.delta_u[i] = r.read_f32();
    for (int i = 0; i < 4; ++i) nd.psi_mu[i] = r.read_f32();
    for (int i = 0; i < 4; ++i) nd.psi_rad[i] = r.read_f32();
    nd.bin_thr = r.read_u8();
    nd.flags = r.read_u8();
  }
}

inline void write_regime_tree(BinWriter& w, const RegimeTree& tr) {
  w.write_bool(tr.oblivious);
  w.write_i32(tr.depth);
  w.write_i32(tr.q_dim);
  w.write_i32(tr.fold_id);
  w.write_i32(tr.target_col);

  const size_t nn = tr.nodes.size();
  w.write_u64(static_cast<uint64_t>(nn));
  if (nn > 0) {
    if constexpr (kRegimeNodePackedPrefix) {
      const size_t old_sz = w.buf.size();
      w.buf.resize(old_sz + nn * kRegimeNodeWireBytes);
      uint8_t* dst = w.buf.data() + old_sz;
      const RegimeNode* src = tr.nodes.data();
      for (size_t i = 0; i < nn; ++i) {
        std::memcpy(dst + i * kRegimeNodeWireBytes, src + i, kRegimeNodeWireBytes);
      }
    } else {
      for (const auto& nd : tr.nodes) write_regime_node(w, nd);
    }
  }

  const size_t nhm = tr.hi_cat_masks.size();
  w.write_u64(static_cast<uint64_t>(nhm));
  if (nhm > 0) {
    if constexpr (sizeof(std::array<uint64_t, 4>) == sizeof(uint64_t) * 4) {
      w.write_bytes(tr.hi_cat_masks.data(), nhm * sizeof(uint64_t) * 4);
    } else {
      for (const auto& hm : tr.hi_cat_masks) {
        for (int k = 0; k < 4; ++k) w.write_u64(hm[k]);
      }
    }
  }

  w.write_pod_vec(tr.obv_feature);
  w.write_pod_vec(tr.obv_bin_thr);
  w.write_bool_vec(tr.obv_miss_left);
  w.write_pod_vec(tr.obv_cat_mask);
  w.write_pod_vec(tr.obv_is_cat);
  w.write_pod_vec(tr.obv_leaf_b);
  w.write_pod_vec(tr.obv_leaf_u);
  w.write_pod_vec(tr.obv_leaf_mu);
  w.write_pod_vec(tr.obv_leaf_rad);
}

inline void read_regime_tree(BinReader& r, RegimeTree& tr) {
  tr.oblivious = r.read_bool();
  tr.depth = r.read_i32();
  tr.q_dim = r.read_i32();
  tr.fold_id = r.read_i32();
  tr.target_col = r.read_i32();

  size_t nn = r.read_checked_count(kRegimeNodeWireBytes);
  tr.nodes.resize(nn);
  if (nn > 0) {
    if constexpr (kRegimeNodePackedPrefix) {
      const size_t total_bytes = nn * kRegimeNodeWireBytes;
      r.ensure_available(total_bytes);
      const uint8_t* src = r.cur_ptr();
      RegimeNode* dst = tr.nodes.data();
      for (size_t i = 0; i < nn; ++i) {
        std::memcpy(dst + i, src + i * kRegimeNodeWireBytes, kRegimeNodeWireBytes);
      }
      r.advance(total_bytes);
    } else {
      for (size_t i = 0; i < nn; ++i) read_regime_node(r, tr.nodes[i]);
    }
  }

  size_t nhm = r.read_checked_count(sizeof(uint64_t) * 4);
  tr.hi_cat_masks.resize(nhm);
  if (nhm > 0) {
    if constexpr (sizeof(std::array<uint64_t, 4>) == sizeof(uint64_t) * 4) {
      r.read_bytes(tr.hi_cat_masks.data(), nhm * sizeof(uint64_t) * 4);
    } else {
      for (size_t i = 0; i < nhm; ++i) {
        for (int k = 0; k < 4; ++k) tr.hi_cat_masks[i][k] = r.read_u64();
      }
    }
  }

  r.read_pod_vec(tr.obv_feature);
  r.read_pod_vec(tr.obv_bin_thr);
  r.read_bool_vec(tr.obv_miss_left);
  r.read_pod_vec(tr.obv_cat_mask);
  r.read_pod_vec(tr.obv_is_cat);
  r.read_pod_vec(tr.obv_leaf_b);
  r.read_pod_vec(tr.obv_leaf_u);
  r.read_pod_vec(tr.obv_leaf_mu);
  r.read_pod_vec(tr.obv_leaf_rad);
}

inline void write_regime_forest(BinWriter& w, const RegimeForest& f) {
  write_task(w, f.task);
  w.write_i32(f.out_dim);
  w.write_i32(f.q_dim);
  w.write_i32(f.k_folds);
  w.write_f64(f.y_mean);
  w.write_f64(f.y_std);
  w.write_pod_vec(f.prior_logits);
  write_regime_tree_config(w, f.cfg);

  w.write_u64(static_cast<uint64_t>(f.trees_A.size()));
  for (const auto& tr : f.trees_A) write_regime_tree(w, tr);
  w.write_u64(static_cast<uint64_t>(f.trees_B.size()));
  for (const auto& tr : f.trees_B) write_regime_tree(w, tr);

  w.write_bool(f.dual_stream_active);
  w.write_f64(f.w_base);
  w.write_f64(f.w_A);
  w.write_f64(f.w_B);
  w.write_f64(f.w_bias);
}

inline void read_regime_forest(BinReader& r, RegimeForest& f) {
  f.task = read_task(r);
  f.out_dim = r.read_i32();
  f.q_dim = r.read_i32();
  f.k_folds = r.read_i32();
  f.y_mean = r.read_f64();
  f.y_std = r.read_f64();
  r.read_pod_vec(f.prior_logits);
  read_regime_tree_config(r, f.cfg);

  size_t na = r.read_checked_count(sizeof(uint8_t) + sizeof(int32_t) * 4);
  f.trees_A.resize(na);
  for (size_t i = 0; i < na; ++i) read_regime_tree(r, f.trees_A[i]);

  size_t nb = r.read_checked_count(sizeof(uint8_t) + sizeof(int32_t) * 4);
  f.trees_B.resize(nb);
  for (size_t i = 0; i < nb; ++i) read_regime_tree(r, f.trees_B[i]);

  f.dual_stream_active = r.read_bool();
  f.w_base = r.read_f64();
  f.w_A = r.read_f64();
  f.w_B = r.read_f64();
  f.w_bias = r.read_f64();
}

inline void write_sub_trunk(BinWriter& w, const SubTrunk& st) {
  w.write_i32(st.K);
  w.write_i32(st.H);
  w.write_i32(st.d_static);
  w.write_i32(st.d_train);
  w.write_i32(st.d_in);
  w.write_i32(st.d_ctx);
  w.write_i32(st.out_dim);
  w.write_i32(st.n_ple);
  w.write_i32(st.ple_bins);
  w.write_i32(st.n_per);
  w.write_i32(st.k_freq);
  w.write_i32(st.d_proj);
  w.write_i32(st.n_cat);
  w.write_i32(st.d_cat_emb);
  w.write_pod_vec(st.cat_card);
  w.write_pod_vec(st.cat_dims);
  w.write_bool(st.use_film);
  w.write_bool(st.active);
  w.write_i32(st.best_epoch);
  w.write_f64(st.best_alpha);
  w.write_f64(st.fold_base_val_loss);
  w.write_f64(st.fold_best_val_loss);

  w.write_u64(static_cast<uint64_t>(st.ple_W.size()));
  for (const auto& p : st.ple_W) w.write_mat_xf(p.val);
  w.write_mat_xf(st.ple_bias.val);

  w.write_mat_xf(st.per_omega.val);
  w.write_u64(static_cast<uint64_t>(st.per_W.size()));
  for (const auto& p : st.per_W) w.write_mat_xf(p.val);
  w.write_mat_xf(st.per_bias.val);

  w.write_u64(static_cast<uint64_t>(st.cat_E.size()));
  for (const auto& p : st.cat_E) w.write_mat_xf(p.val);

  w.write_mat_xf(st.R_in.val);
  w.write_mat_xf(st.W1.val);
  w.write_mat_xf(st.B1.val);
  w.write_mat_xf(st.R2.val);
  w.write_mat_xf(st.W2.val);
  w.write_mat_xf(st.B2.val);
  w.write_i32(st.n_layers);
  if (st.n_layers >= 3) {
    w.write_mat_xf(st.R3.val);
    w.write_mat_xf(st.W3.val);
    w.write_mat_xf(st.B3.val);
  }
  w.write_mat_xf(st.Gamma_film.val);
  w.write_mat_xf(st.Beta_film.val);
  w.write_u64(static_cast<uint64_t>(st.W_out.size()));
  for (const auto& p : st.W_out) w.write_mat_xf(p.val);
  w.write_mat_xf(st.b_out.val);
  w.write_bool(st.use_input_scaling);
  w.write_mat_xf(st.s_in.val);
  w.write_bool(st.use_param_act);
  w.write_mat_xf(st.act_alpha1.val);
  w.write_mat_xf(st.act_alpha2.val);
  if (st.n_layers >= 3) {
    w.write_mat_xf(st.act_alpha3.val);
  }
  w.write_f64(st.ts_beta);
  w.write_bool(st.use_bma);
  w.write_pod_vec(st.bma_prior);
  w.write_bool(st.use_glu);
  if (st.use_glu) {
    w.write_mat_xf(st.W2_g.val);
    w.write_mat_xf(st.B2_g.val);
    w.write_mat_xf(st.glu_beta2.val);
    if (st.n_layers >= 3) {
      w.write_mat_xf(st.W3_g.val);
      w.write_mat_xf(st.B3_g.val);
      w.write_mat_xf(st.glu_beta3.val);
    }
  }
}

inline void read_adam_val_only(BinReader& r, math::AdamParam& p) {
  r.read_mat_xf(p.val);
  p.m.resize(0, 0);
  p.v.resize(0, 0);
}

inline void read_sub_trunk(BinReader& r, SubTrunk& st, uint32_t ver) {
  st.K = r.read_i32();
  st.H = r.read_i32();
  st.d_static = r.read_i32();
  st.d_train = r.read_i32();
  st.d_in = r.read_i32();
  st.d_ctx = r.read_i32();
  st.out_dim = r.read_i32();
  st.n_ple = r.read_i32();
  st.ple_bins = r.read_i32();
  st.n_per = r.read_i32();
  st.k_freq = r.read_i32();
  st.d_proj = r.read_i32();
  if (ver >= 2u) {
    st.n_cat = r.read_i32();
    st.d_cat_emb = r.read_i32();
    r.read_pod_vec(st.cat_card);
    r.read_pod_vec(st.cat_dims);
  } else {
    st.n_cat = 0;
    st.d_cat_emb = 0;
    st.cat_card.clear();
    st.cat_dims.clear();
  }
  st.use_film = r.read_bool();
  st.active = r.read_bool();
  st.best_epoch = r.read_i32();
  st.best_alpha = r.read_f64();
  st.fold_base_val_loss = r.read_f64();
  st.fold_best_val_loss = r.read_f64();
  st.epoch_logs.clear();

  size_t n_ple_w = r.read_checked_count(sizeof(int64_t) * 2);
  st.ple_W.resize(n_ple_w);
  for (size_t i = 0; i < n_ple_w; ++i) read_adam_val_only(r, st.ple_W[i]);
  read_adam_val_only(r, st.ple_bias);

  read_adam_val_only(r, st.per_omega);
  size_t n_per_w = r.read_checked_count(sizeof(int64_t) * 2);
  st.per_W.resize(n_per_w);
  for (size_t i = 0; i < n_per_w; ++i) read_adam_val_only(r, st.per_W[i]);
  read_adam_val_only(r, st.per_bias);

  if (ver >= 2u) {
    size_t n_ce = r.read_checked_count(sizeof(int64_t) * 2);
    st.cat_E.resize(n_ce);
    for (size_t i = 0; i < n_ce; ++i) read_adam_val_only(r, st.cat_E[i]);
  } else {
    st.cat_E.clear();
  }

  read_adam_val_only(r, st.R_in);
  read_adam_val_only(r, st.W1);
  read_adam_val_only(r, st.B1);
  read_adam_val_only(r, st.R2);
  read_adam_val_only(r, st.W2);
  read_adam_val_only(r, st.B2);
  if (ver >= 4u) {
    st.n_layers = r.read_i32();
    if (st.n_layers >= 3) {
      read_adam_val_only(r, st.R3);
      read_adam_val_only(r, st.W3);
      read_adam_val_only(r, st.B3);
    }
  } else {
    st.n_layers = 2;
  }
  read_adam_val_only(r, st.Gamma_film);
  read_adam_val_only(r, st.Beta_film);

  size_t n_wo = r.read_checked_count(sizeof(int64_t) * 2);
  st.W_out.resize(n_wo);
  for (size_t i = 0; i < n_wo; ++i) read_adam_val_only(r, st.W_out[i]);
  read_adam_val_only(r, st.b_out);
  if (ver >= 9u) {
    st.use_input_scaling = r.read_bool();
    read_adam_val_only(r, st.s_in);
  } else {
    st.use_input_scaling = false;
    st.s_in.val = Eigen::MatrixXf::Ones(std::max(1, st.d_in), 1);
    st.s_in.m.resize(0, 0);
    st.s_in.v.resize(0, 0);
  }
  if (ver >= 10u) {
    st.use_param_act = r.read_bool();
    read_adam_val_only(r, st.act_alpha1);
    read_adam_val_only(r, st.act_alpha2);
    if (st.n_layers >= 3) {
      read_adam_val_only(r, st.act_alpha3);
    } else {
      st.act_alpha3.val = Eigen::MatrixXf::Ones(std::max(1, st.H), 1);
      st.act_alpha3.m.resize(0, 0);
      st.act_alpha3.v.resize(0, 0);
    }
  } else {
    st.use_param_act = false;
    st.act_alpha1.val = Eigen::MatrixXf::Ones(std::max(1, st.H), 1);
    st.act_alpha1.m.resize(0, 0);
    st.act_alpha1.v.resize(0, 0);
    st.act_alpha2.val = Eigen::MatrixXf::Ones(std::max(1, st.H), 1);
    st.act_alpha2.m.resize(0, 0);
    st.act_alpha2.v.resize(0, 0);
    st.act_alpha3.val = Eigen::MatrixXf::Ones(std::max(1, st.H), 1);
    st.act_alpha3.m.resize(0, 0);
    st.act_alpha3.v.resize(0, 0);
  }
  if (ver >= 13u) {
    st.ts_beta = r.read_f64();
    st.use_bma = r.read_bool();
    r.read_pod_vec(st.bma_prior);
  } else {
    st.ts_beta = 1.0;
    st.use_bma = false;
    st.bma_prior.clear();
  }
  if (ver >= 15u) {
    st.use_glu = r.read_bool();
    if (st.use_glu) {
      read_adam_val_only(r, st.W2_g);
      read_adam_val_only(r, st.B2_g);
      read_adam_val_only(r, st.glu_beta2);
      if (st.n_layers >= 3) {
        read_adam_val_only(r, st.W3_g);
        read_adam_val_only(r, st.B3_g);
        read_adam_val_only(r, st.glu_beta3);
      }
    }
  } else {
    st.use_glu = false;
  }
}

inline void write_modulated_trunk(BinWriter& w, const ModulatedTrunk& mt) {
  write_task(w, mt.task);
  w.write_i32(mt.n_cols);
  w.write_i32(mt.n_miss_cols);
  w.write_i32(mt.n_te_cols);
  w.write_i32(mt.out_dim);
  w.write_i32(mt.k_folds);
  w.write_i32(mt.K);
  w.write_i32(mt.H);
  w.write_i32(mt.d_ctx);
  w.write_i32(mt.d_static);
  w.write_i32(mt.d_train);
  w.write_i32(mt.d_in);
  w.write_i32(mt.q_nn);

  w.write_f64(mt.y_mean);
  w.write_f64(mt.y_std);

  w.write_vec_xd(mt.eb_gate);
  write_disc_te(w, mt.disc_te);
  w.write_u64(static_cast<uint64_t>(mt.knots.size()));
  for (const auto& kn : mt.knots) write_split_knot(w, kn);
  w.write_vec_xd(mt.knot_mean);
  w.write_vec_xd(mt.knot_inv_std);

  w.write_pod_vec(mt.ple_cols);
  w.write_pod_vec(mt.ple_col_nbins);
  w.write_i32(mt.ple_bins);
  w.write_pod_vec(mt.ple_mean);
  w.write_pod_vec(mt.ple_mult);

  w.write_pod_vec(mt.per_cols);
  w.write_i32(mt.k_freq);
  w.write_i32(mt.d_proj);

  w.write_pod_vec(mt.cat_cols);
  w.write_pod_vec(mt.cat_card);
  w.write_pod_vec(mt.cat_dims);
  w.write_i32(mt.d_cat_emb);
  w.write_pod_vec(mt.qnorm_col_nbins);
  w.write_vec_xd(mt.qnorm_mean);
  w.write_vec_xd(mt.qnorm_inv_std);

  w.write_vec_xd(mt.ctx_mean);
  w.write_vec_xd(mt.ctx_inv_std);

  w.write_u64(static_cast<uint64_t>(mt.fold_trunks.size()));
  for (const auto& ft : mt.fold_trunks) write_sub_trunk(w, ft);

  w.write_u64(static_cast<uint64_t>(mt.fold_P_nn.size()));
  for (const auto& p : mt.fold_P_nn) w.write_mat_xd(p);
  w.write_u64(static_cast<uint64_t>(mt.fold_h_mean.size()));
  for (const auto& hm : mt.fold_h_mean) w.write_vec_xd(hm);
  w.write_vec_xd(mt.psi_nn_mean);
  w.write_vec_xd(mt.psi_nn_inv_std);

  w.write_bool(mt.active_model);
  w.write_bool(mt.use_film_cfg);
  w.write_i32(mt.n_layers);
  w.write_pod_vec(mt.raw_cols);
  w.write_pod_vec(mt.oh_cols);
  w.write_pod_vec(mt.oh_nbins);
  w.write_pod_vec(mt.oh_has_miss);
  w.write_pod_vec(mt.cat_hi_idx);
  w.write_pod_vec(mt.bma_prior);
  // TWV1 v14: TabGLU gated bilinear feature spec
  w.write_pod_vec(mt.tabglu_a);
  w.write_pod_vec(mt.tabglu_b);
  w.write_vec_xd(mt.tabglu_mean);
  w.write_vec_xd(mt.tabglu_inv_std);
}

inline void read_modulated_trunk(BinReader& r, ModulatedTrunk& mt, uint32_t ver) {
  mt.task = read_task(r);
  mt.n_cols = r.read_i32();
  mt.n_miss_cols = r.read_i32();
  mt.n_te_cols = r.read_i32();
  mt.out_dim = r.read_i32();
  mt.k_folds = r.read_i32();
  mt.K = r.read_i32();
  mt.H = r.read_i32();
  mt.d_ctx = r.read_i32();
  mt.d_static = r.read_i32();
  mt.d_train = r.read_i32();
  mt.d_in = r.read_i32();
  mt.q_nn = r.read_i32();

  mt.y_mean = r.read_f64();
  mt.y_std = r.read_f64();

  r.read_vec_xd(mt.eb_gate);
  read_disc_te(r, mt.disc_te, ver);
  size_t nk = r.read_checked_count(sizeof(int32_t));
  mt.knots.resize(nk);
  for (size_t i = 0; i < nk; ++i) read_split_knot(r, mt.knots[i]);
  r.read_vec_xd(mt.knot_mean);
  r.read_vec_xd(mt.knot_inv_std);

  r.read_pod_vec(mt.ple_cols);
  r.read_pod_vec(mt.ple_col_nbins);
  mt.ple_bins = r.read_i32();
  r.read_pod_vec(mt.ple_mean);
  r.read_pod_vec(mt.ple_mult);

  r.read_pod_vec(mt.per_cols);
  mt.k_freq = r.read_i32();
  mt.d_proj = r.read_i32();

  if (ver >= 2u) {
    r.read_pod_vec(mt.cat_cols);
    r.read_pod_vec(mt.cat_card);
    r.read_pod_vec(mt.cat_dims);
    mt.d_cat_emb = r.read_i32();
    r.read_pod_vec(mt.qnorm_col_nbins);
    r.read_vec_xd(mt.qnorm_mean);
    r.read_vec_xd(mt.qnorm_inv_std);
  } else {
    mt.cat_cols.clear();
    mt.cat_card.clear();
    mt.cat_dims.clear();
    mt.d_cat_emb = 0;
    mt.qnorm_col_nbins.clear();
    mt.qnorm_mean.resize(0);
    mt.qnorm_inv_std.resize(0);
  }

  r.read_vec_xd(mt.ctx_mean);
  r.read_vec_xd(mt.ctx_inv_std);

  size_t nf = r.read_checked_count(sizeof(int32_t) * 12);
  mt.fold_trunks.resize(nf);
  for (size_t i = 0; i < nf; ++i) read_sub_trunk(r, mt.fold_trunks[i], ver);

  size_t np = r.read_checked_count(sizeof(int64_t) * 2);
  mt.fold_P_nn.resize(np);
  for (size_t i = 0; i < np; ++i) r.read_mat_xd(mt.fold_P_nn[i]);
  size_t nhm = r.read_checked_count(sizeof(int64_t));
  mt.fold_h_mean.resize(nhm);
  for (size_t i = 0; i < nhm; ++i) r.read_vec_xd(mt.fold_h_mean[i]);
  r.read_vec_xd(mt.psi_nn_mean);
  r.read_vec_xd(mt.psi_nn_inv_std);

  mt.active_model = r.read_bool();
  mt.use_film_cfg = r.read_bool();
  mt.n_layers = (ver >= 4u) ? r.read_i32() : 2;
  if (ver >= 5u) r.read_pod_vec(mt.raw_cols);
  else mt.raw_cols.clear();
  if (ver >= 13u) {
    r.read_pod_vec(mt.oh_cols);
    r.read_pod_vec(mt.oh_nbins);
    r.read_pod_vec(mt.oh_has_miss);
    r.read_pod_vec(mt.cat_hi_idx);
    r.read_pod_vec(mt.bma_prior);
  } else {
    mt.oh_cols.clear();
    mt.oh_nbins.clear();
    mt.oh_has_miss.clear();
    mt.cat_hi_idx.clear();
    mt.bma_prior.clear();
  }
  if (ver >= 14u) {
    r.read_pod_vec(mt.tabglu_a);
    r.read_pod_vec(mt.tabglu_b);
    r.read_vec_xd(mt.tabglu_mean);
    r.read_vec_xd(mt.tabglu_inv_std);
  } else {
    mt.tabglu_a.clear();
    mt.tabglu_b.clear();
    mt.tabglu_mean.resize(0);
    mt.tabglu_inv_std.resize(0);
  }
}

inline void write_uncertainty_head(BinWriter& w, const CalibratedUncertaintyHead& uh) {
  w.write_bool(uh.active);
  w.write_f64(uh.y_std);
  w.write_f64(uh.inv_bw);
  w.write_f64(uh.tau_nugget);
  w.write_f64(uh.c0);
  w.write_f64(uh.c_gp);
  w.write_f64(uh.c_ens);
  w.write_f64(uh.c_mf);
  w.write_f64(uh.min_se);
  w.write_pod_vec(uh.cont_cols);
  w.write_pod_vec(uh.cat_cols);
  w.write_vec_xd(uh.cont_weights);
  w.write_vec_xd(uh.cat_weights);
  w.write_mat_xd(uh.lm_cont);
  w.write_pod_vec(uh.lm_cat);
  w.write_mat_xd(uh.L_chol);
}

inline void read_uncertainty_head(BinReader& r, CalibratedUncertaintyHead& uh, uint32_t ver = kSerializationVersion) {
  uh.reset();
  uh.active = r.read_bool();
  uh.y_std = r.read_f64();
  uh.inv_bw = r.read_f64();
  uh.tau_nugget = r.read_f64();
  uh.c0 = r.read_f64();
  uh.c_gp = r.read_f64();
  uh.c_ens = r.read_f64();
  uh.c_mf = (ver >= 8u) ? r.read_f64() : 0.0;
  uh.min_se = r.read_f64();
  r.read_pod_vec(uh.cont_cols);
  r.read_pod_vec(uh.cat_cols);
  r.read_vec_xd(uh.cont_weights);
  r.read_vec_xd(uh.cat_weights);
  r.read_mat_xd(uh.lm_cont);
  r.read_pod_vec(uh.lm_cat);
  r.read_mat_xd(uh.L_chol);
}

inline size_t estimate_regime_forest_bytes(const RegimeForest& f) noexcept {
  size_t est = 512u;
  auto add_trees = [&](const std::vector<RegimeTree>& ts) {
    for (const auto& tr : ts) {
      est += 128u + tr.nodes.size() * kRegimeNodeWireBytes +
             tr.hi_cat_masks.size() * 32u +
             tr.obv_feature.size() * sizeof(int) +
             tr.obv_bin_thr.size() + tr.obv_miss_left.size() +
             tr.obv_cat_mask.size() * sizeof(uint64_t) + tr.obv_is_cat.size() +
             (tr.obv_leaf_b.size() + tr.obv_leaf_u.size() +
              tr.obv_leaf_mu.size() + tr.obv_leaf_rad.size()) * sizeof(float);
    }
  };
  add_trees(f.trees_A);
  add_trees(f.trees_B);
  return est;
}

} // namespace detail

template <typename ModelT>
inline std::vector<uint8_t> serialize_model(const ModelT& m) {
  if (!m.is_fitted) {
    throw std::runtime_error("TabWeaveModel must be fitted before serialize()");
  }
  const size_t est_bytes =
      512u * 1024u +
      detail::estimate_regime_forest_bytes(m.wave1_obv) +
      detail::estimate_regime_forest_bytes(m.wave1_leaf) +
      detail::estimate_regime_forest_bytes(m.wave2_latent);
  detail::BinWriter w(std::max<size_t>(2u * 1024u * 1024u, est_bytes));
  w.write_bytes(detail::kSerializationMagic, 4);
  w.write_u32(detail::kSerializationVersion);

  // ModelConfig (excluding log_fn)
  detail::write_task(w, m.cfg.task);
  detail::write_stage(w, m.cfg.stage);
  w.write_i32(m.cfg.num_classes);
  w.write_i32(m.cfg.n_threads);
  w.write_i32(m.cfg.seed);
  w.write_i32(m.cfg.verbose);
  w.write_bool(m.cfg.use_ts_refinement);
  w.write_i32(m.cfg.max_depth);
  w.write_i32(m.cfg.max_leaves);
  w.write_i32(m.cfg.n_rounds);
  w.write_f64(m.cfg.tree_lr);
  w.write_f64(m.cfg.lambda_level);
  w.write_f64(m.cfg.subsample);
  w.write_f64(m.cfg.colsample);
  w.write_i32(m.cfg.hidden_dim);
  w.write_f64(m.cfg.trunk_lr);
  w.write_f64(m.cfg.weight_decay);
  w.write_i32(m.cfg.min_child_cnt);
  w.write_i32(m.cfg.enable_regime_gain);
  w.write_f64(m.cfg.regime_alpha);

  w.write_f64(m.cfg.lambda_l1);
  w.write_f64(m.cfg.min_split_t2);
  w.write_f64(m.cfg.colsample_bynode);
  w.write_f64(m.cfg.nystrom_bw_mult);
  w.write_i32(m.cfg.direct_hidden_dim);
  w.write_i32(m.cfg.k_pathways);
  w.write_f64(m.cfg.nn_wd_mult);
  w.write_f64(m.cfg.nn_dropout_mult);
  w.write_i32(m.cfg.obv_depth);
  w.write_i32(m.cfg.obv_rounds);
  w.write_pod_vec(m.cfg.cat_cols);
  w.write_i32(m.cfg.preset);
  w.write_i32(m.cfg.k_folds);
  w.write_f64(m.cfg.time_limit_sec);
  w.write_bool(m.cfg.surrogate_mode);
  // TWV1 v12: complete ModelConfig round-trip (all 47 Wave 7-12 knobs)
  w.write_i32(m.cfg.active_folds);
  w.write_i32(m.cfg.manifold_max_support);
  w.write_f64(m.cfg.smooth_nystrom_mult);
  w.write_i32(m.cfg.smooth_force_kernel);
  w.write_f64(m.cfg.smooth_lambda_mult);
  w.write_i32(m.cfg.smooth_max_pairs);
  w.write_f64(m.cfg.slope_lr);
  w.write_f64(m.cfg.lambda_slope);
  w.write_f64(m.cfg.min_child_hess);
  w.write_i32(m.cfg.tree_patience);
  w.write_i32(m.cfg.allow_dual_stream);
  w.write_i32(m.cfg.nn_n_layers);
  w.write_i32(m.cfg.nn_max_epochs);
  w.write_i32(m.cfg.nn_patience);
  w.write_i32(m.cfg.nn_batch_size);
  w.write_i32(m.cfg.nn_ple_bins);
  w.write_i32(m.cfg.nn_periodic_k_freq);
  w.write_f64(m.cfg.nn_label_smoothing);
  w.write_f64(m.cfg.nn_adam_beta2);
  w.write_i32(m.cfg.nn_allow_cycle2);
  w.write_i32(m.cfg.nn_use_qnorm);
  w.write_i32(m.cfg.glt_mode);
  w.write_i32(m.cfg.glt_n_landmarks);
  w.write_i32(m.cfg.glt_r_eval);
  w.write_i32(m.cfg.glt_top_k);
  w.write_i32(m.cfg.glt_tangent_dim);
  w.write_i32(m.cfg.glt_emb_dim);
  w.write_i32(m.cfg.glt_hidden_dim);
  w.write_i32(m.cfg.glt_max_steps);
  w.write_f64(m.cfg.glt_metric_lr);
  w.write_f64(m.cfg.glt_weight_decay);
  w.write_f64(m.cfg.glt_lambda_0);
  w.write_f64(m.cfg.glt_bw_mult);
  w.write_i32(m.cfg.glt_max_cliffs);
  w.write_i32(m.cfg.glt_n_heads);
  w.write_i32(m.cfg.glt_use_manifold_index);
  w.write_i32(m.cfg.glt_manifold_max_support);
  w.write_i32(m.cfg.refine_n_rounds);
  w.write_f64(m.cfg.refine_lr_mult);
  w.write_f64(m.cfg.blend_t_mult);
  w.write_f64(m.cfg.blend_pen_mult);
  w.write_i32(m.cfg.blend_prior_mode);
  w.write_f64(m.cfg.blend_gate_max);
  w.write_f64(m.cfg.blend_w_max);
  w.write_i32(m.cfg.cal_mode);
  w.write_i32(m.cfg.eval_metric_code);
  w.write_f64(m.cfg.nn_plr_sigma);
  // TWV1 v14: Wave 4 ModelConfig fields
  w.write_i32(m.cfg.target_transform_mode);
  w.write_i32(m.cfg.nn_arch_mode);

  w.write_i32(m.n_features);
  w.write_i32(m.out_dim);

  detail::write_dual_grid(w, m.grid_spec);
  detail::write_spectral_anchor(w, m.anchor);
  detail::write_regime_forest(w, m.wave1_obv);
  detail::write_regime_forest(w, m.wave1_leaf);
  detail::write_modulated_trunk(w, m.trunk);
  detail::write_modulated_trunk(w, m.direct_trunk);
  detail::write_dual_grid(w, m.refine_grid_spec);
  detail::write_dual_grid(w, m.refine_lat_spec);

  w.write_pod_vec(m.refine_raw_cols);
  w.write_i32(m.refine_n_cols);
  w.write_i32(m.refine_lat_cols);
  w.write_bool(m.refine_uses_psi_nn);
  w.write_i32(m.refine_psi_nn_src);
  w.write_bool(m.refine_uses_sigma_res);
  w.write_bool(m.refine_uses_sigma_dir);
  detail::write_regime_forest(w, m.wave2_latent);

  w.write_f64(m.s2_align_scale);
  w.write_f64(m.s3_dir_blend);

  w.write_f64(m.cons_bias);
  for (int i = 0; i < 6; ++i) w.write_f64(m.cons_w[i]);
  w.write_f64(m.cons_w_gate);
  w.write_i32(m.cons_gate_src);
  w.write_f64(m.tree_std_mean);
  w.write_f64(m.tree_std_inv_sd);
  w.write_bool(m.use_consolidation);
  w.write_f64(m.temp_scale);
  w.write_bool(m.use_beta_cal);
  w.write_f64(m.cal_beta_a);
  w.write_f64(m.cal_beta_b);
  w.write_pod_vec(m.cal_bias);
  w.write_bool(m.is_fitted);

  w.write_i32(m.wave1_obv_rounds);
  w.write_i32(m.wave1_leaf_rounds);
  w.write_i32(m.trunk_best_epoch);
  w.write_i32(m.direct_trunk_best_epoch);
  w.write_i32(m.wave2_rounds);
  w.write_bool(m.stopped_early_by_time_limit);
  detail::write_uncertainty_head(w, m.uncertainty_head);

  w.write_bool(m.glt_specialist_active);
  w.write_bool(m.glt_res_active);
  w.write_bool(m.refine_uses_glt);
  w.write_f64(m.cons_w_glt);
  w.write_f64(m.cons_w_glt_res);
  w.write_f64(m.cons_w_neff_gate);
  w.write_f64(m.glt_neff_mean);
  w.write_f64(m.glt_neff_inv_sd);
  if (m.glt_specialist_active || m.glt_res_active) {
    std::vector<uint8_t> glt_blob = m.glt_specialist.serialize();
    w.write_pod_vec(glt_blob);
  }

  // TWV1 v8 + v11: Shared ConsensusGenieManifold topology index + per-row LOO margin
  w.write_bool(m.refine_uses_manifold);
  w.write_bool(m.manifold_uses_psi_nn);
  w.write_i32(m.manifold_psi_nn_src);
  w.write_i32(m.manifold_psi_cols);
  w.write_f32(m.manifold_psi_scale);
  w.write_pod_vec(m.manifold_raw_cols);
  w.write_pod_vec(m.manifold_col_weights);
  w.write_pod_vec(m.manifold_basin_res);
  m.manifold_index.serialize_to(w, true);
  w.write_bool(m.refine_uses_manifold_margin);

  // TWV1 v14/v15: YeoJohnsonTransform, Real Learned WeaveICL + cons_w_icl & InductiveMCA
  w.write_bool(m.yj_transform.active);
  if (m.yj_transform.active) {
    w.write_bool(m.yj_transform.use_mae);
    w.write_bool(m.yj_transform.use_boxcox);
    w.write_f64(m.yj_transform.lambda);
    w.write_f64(m.yj_transform.y_med);
    w.write_f64(m.yj_transform.y_iqr);
    w.write_f64(m.yj_transform.y_shift);
    w.write_f64(m.yj_transform.y_lo_clamp);
    w.write_f64(m.yj_transform.y_hi_clamp);
    w.write_f64(m.yj_transform.sigma_z_def);
  }
  w.write_f64(m.cons_w_icl);
  w.write_bool(m.weave_icl.active);
  if (m.weave_icl.active) {
    w.write_bool(m.weave_icl.legacy_residual_mode);
    if (m.weave_icl.legacy_residual_mode) {
      w.write_i32(m.weave_icl.out_dim);
      w.write_i32(m.weave_icl.d_desc);
      w.write_i32(m.weave_icl.n_support);
      w.write_i32(m.weave_icl.psi_nn_src);
      w.write_bool(m.weave_icl.uses_u_oob);
      w.write_bool(m.weave_icl.uses_psi0);
      w.write_f32(m.weave_icl.neff_tau);
      for (int i = 0; i < 3; ++i) w.write_f32(m.weave_icl.temp_w[i]);
      w.write_f32(m.weave_icl.alpha_scale);
      for (int i = 0; i < 3; ++i) w.write_f64(m.weave_icl.v_w[i]);
      w.write_i32(m.weave_icl.n_raw_cols);
      w.write_pod_vec(m.weave_icl.raw_cols);
      w.write_pod_vec(m.weave_icl.raw_weights);
      w.write_mat_xf(m.weave_icl.K_sup);
      w.write_vec_xf(m.weave_icl.sigma_sup);
      w.write_mat_xf(m.weave_icl.R_sup);
    } else {
      detail::write_task(w, m.weave_icl.task);
      w.write_i32(m.weave_icl.out_dim);
      w.write_i32(m.weave_icl.d_in);
      w.write_i32(m.weave_icl.d_h);
      w.write_i32(m.weave_icl.d_k);
      w.write_i32(m.weave_icl.n_heads);
      w.write_i32(m.weave_icl.d_k_head);
      w.write_i32(m.weave_icl.n_support);
      w.write_i32(m.weave_icl.psi_nn_src);
      w.write_i32(m.weave_icl.n_psi_nn_cols);
      w.write_i32(m.weave_icl.n_u_oob_cols);
      w.write_i32(m.weave_icl.n_psi0_cols);
      w.write_i32(m.weave_icl.n_te_cols);
      w.write_bool(m.weave_icl.uses_u_oob);
      w.write_bool(m.weave_icl.uses_psi0);
      w.write_pod_vec(m.weave_icl.raw_cols);
      w.write_bool(m.weave_icl.icl_mca.active);
      if (m.weave_icl.icl_mca.active) {
        w.write_i32(m.weave_icl.icl_mca.out_dim);
        w.write_i32(m.weave_icl.icl_mca.tot_bins);
        w.write_pod_vec(m.weave_icl.icl_mca.cat_cols);
        w.write_pod_vec(m.weave_icl.icl_mca.col_nbins);
        w.write_pod_vec(m.weave_icl.icl_mca.col_offsets);
        w.write_pod_vec(m.weave_icl.icl_mca.bin_weight);
        w.write_pod_vec(m.weave_icl.icl_mca.bin_mean);
        w.write_mat_xf(m.weave_icl.icl_mca.proj);
      }
      w.write_vec_xf(m.weave_icl.feat_mean);
      w.write_vec_xf(m.weave_icl.feat_inv_std);
      w.write_mat_xf(m.weave_icl.X_sup);
      w.write_vec_xf(m.weave_icl.y_sup);
      w.write_i32(static_cast<int32_t>(m.weave_icl.heads.size()));
      for (const auto& fh : m.weave_icl.heads) {
        w.write_bool(fh.active);
        if (fh.active) {
          w.write_f64(fh.y_mean);
          w.write_f64(fh.y_std);
          w.write_pod_vec(fh.log_prior);
          w.write_mat_xf(fh.W1);
          w.write_vec_xf(fh.b1);
          w.write_mat_xf(fh.W2);
          w.write_vec_xf(fh.b2);
          w.write_mat_xf(fh.W_skip);
          w.write_vec_xf(fh.g_k);
          w.write_vec_xf(fh.log_tau);
          w.write_vec_xf(fh.gamma);
          w.write_mat_xf(fh.W_v);
          w.write_vec_xf(fh.b0);
          w.write_vec_xf(fh.u_cls);
        }
      }
    }
  }
  w.write_bool(m.manifold_mca.active);
  if (m.manifold_mca.active) {
    w.write_i32(m.manifold_mca.out_dim);
    w.write_i32(m.manifold_mca.tot_bins);
    w.write_pod_vec(m.manifold_mca.cat_cols);
    w.write_pod_vec(m.manifold_mca.col_nbins);
    w.write_pod_vec(m.manifold_mca.col_offsets);
    w.write_pod_vec(m.manifold_mca.bin_weight);
    w.write_pod_vec(m.manifold_mca.bin_mean);
    w.write_mat_xf(m.manifold_mca.proj);
  }

  uint64_t crc = detail::fnv1a_64(w.buf.data(), w.buf.size());
  w.write_u64(crc);
  return w.buf;
}

template <typename ModelT>
inline ModelT deserialize_model(const uint8_t* data, size_t len) {
  if (!data || len < 16) {
    throw std::runtime_error("TabWeave deserialization error: buffer too small or null");
  }
  if (std::memcmp(data, detail::kSerializationMagic, 4) != 0) {
    throw std::runtime_error("TabWeave deserialization error: invalid magic header");
  }
  const size_t payload_end = len - sizeof(uint64_t);
  uint64_t stored_crc = 0;
  std::memcpy(&stored_crc, data + payload_end, sizeof(uint64_t));
  uint64_t actual_crc = detail::fnv1a_64(data, payload_end);
  if (stored_crc != actual_crc) {
    throw std::runtime_error("TabWeave deserialization error: checksum mismatch");
  }

  detail::BinReader r(data, payload_end);
  uint8_t magic_skip[4];
  r.read_bytes(magic_skip, 4);
  uint32_t ver = r.read_u32();
  if (ver < 1u || ver > detail::kSerializationVersion) {
    throw std::runtime_error("TabWeave deserialization error: unsupported format version");
  }

  ModelT m;
  m.cfg.task = detail::read_task(r);
  m.cfg.stage = detail::read_stage(r);
  m.cfg.num_classes = r.read_i32();
  m.cfg.n_threads = r.read_i32();
  m.cfg.seed = r.read_i32();
  m.cfg.verbose = r.read_i32();
  m.cfg.use_ts_refinement = r.read_bool();
  m.cfg.log_fn = nullptr;
  m.cfg.max_depth = r.read_i32();
  m.cfg.max_leaves = r.read_i32();
  m.cfg.n_rounds = r.read_i32();
  m.cfg.tree_lr = r.read_f64();
  m.cfg.lambda_level = r.read_f64();
  m.cfg.subsample = r.read_f64();
  m.cfg.colsample = r.read_f64();
  m.cfg.hidden_dim = r.read_i32();
  m.cfg.trunk_lr = r.read_f64();
  m.cfg.weight_decay = r.read_f64();
  m.cfg.min_child_cnt = r.read_i32();
  m.cfg.enable_regime_gain = r.read_i32();
  m.cfg.regime_alpha = r.read_f64();

  if (ver >= 2u) {
    m.cfg.lambda_l1 = r.read_f64();
    m.cfg.min_split_t2 = r.read_f64();
    m.cfg.colsample_bynode = r.read_f64();
    m.cfg.nystrom_bw_mult = r.read_f64();
    m.cfg.direct_hidden_dim = r.read_i32();
    m.cfg.k_pathways = r.read_i32();
    m.cfg.nn_wd_mult = r.read_f64();
    m.cfg.nn_dropout_mult = r.read_f64();
    m.cfg.obv_depth = r.read_i32();
    m.cfg.obv_rounds = r.read_i32();
    r.read_pod_vec(m.cfg.cat_cols);
  }
  if (ver >= 3u) {
    m.cfg.preset = r.read_i32();
    m.cfg.k_folds = r.read_i32();
    m.cfg.time_limit_sec = r.read_f64();
    m.cfg.surrogate_mode = r.read_bool();
  }
  if (ver >= 12u) {
    m.cfg.active_folds = r.read_i32();
    m.cfg.manifold_max_support = r.read_i32();
    m.cfg.smooth_nystrom_mult = r.read_f64();
    m.cfg.smooth_force_kernel = r.read_i32();
    m.cfg.smooth_lambda_mult = r.read_f64();
    m.cfg.smooth_max_pairs = r.read_i32();
    m.cfg.slope_lr = r.read_f64();
    m.cfg.lambda_slope = r.read_f64();
    m.cfg.min_child_hess = r.read_f64();
    m.cfg.tree_patience = r.read_i32();
    m.cfg.allow_dual_stream = r.read_i32();
    m.cfg.nn_n_layers = r.read_i32();
    m.cfg.nn_max_epochs = r.read_i32();
    m.cfg.nn_patience = r.read_i32();
    m.cfg.nn_batch_size = r.read_i32();
    m.cfg.nn_ple_bins = r.read_i32();
    m.cfg.nn_periodic_k_freq = r.read_i32();
    m.cfg.nn_label_smoothing = r.read_f64();
    m.cfg.nn_adam_beta2 = r.read_f64();
    m.cfg.nn_allow_cycle2 = r.read_i32();
    m.cfg.nn_use_qnorm = r.read_i32();
    m.cfg.glt_mode = r.read_i32();
    m.cfg.glt_n_landmarks = r.read_i32();
    m.cfg.glt_r_eval = r.read_i32();
    m.cfg.glt_top_k = r.read_i32();
    m.cfg.glt_tangent_dim = r.read_i32();
    m.cfg.glt_emb_dim = r.read_i32();
    m.cfg.glt_hidden_dim = r.read_i32();
    m.cfg.glt_max_steps = r.read_i32();
    m.cfg.glt_metric_lr = r.read_f64();
    m.cfg.glt_weight_decay = r.read_f64();
    m.cfg.glt_lambda_0 = r.read_f64();
    m.cfg.glt_bw_mult = r.read_f64();
    m.cfg.glt_max_cliffs = r.read_i32();
    m.cfg.glt_n_heads = r.read_i32();
    m.cfg.glt_use_manifold_index = r.read_i32();
    m.cfg.glt_manifold_max_support = r.read_i32();
    m.cfg.refine_n_rounds = r.read_i32();
    m.cfg.refine_lr_mult = r.read_f64();
    m.cfg.blend_t_mult = r.read_f64();
    m.cfg.blend_pen_mult = r.read_f64();
    m.cfg.blend_prior_mode = r.read_i32();
    m.cfg.blend_gate_max = r.read_f64();
    m.cfg.blend_w_max = r.read_f64();
    m.cfg.cal_mode = r.read_i32();
    m.cfg.eval_metric_code = r.read_i32();
    m.cfg.nn_plr_sigma = r.read_f64();
  }
  if (ver >= 14u) {
    m.cfg.target_transform_mode = r.read_i32();
    m.cfg.nn_arch_mode = r.read_i32();
  } else {
    m.cfg.target_transform_mode = -1;
    m.cfg.nn_arch_mode = 0;
  }

  m.n_features = r.read_i32();
  m.out_dim = r.read_i32();

  detail::read_dual_grid(r, m.grid_spec, ver);
  detail::read_spectral_anchor(r, m.anchor, ver);
  detail::read_regime_forest(r, m.wave1_obv);
  detail::read_regime_forest(r, m.wave1_leaf);
  detail::read_modulated_trunk(r, m.trunk, ver);
  detail::read_modulated_trunk(r, m.direct_trunk, ver);
  detail::read_dual_grid(r, m.refine_grid_spec, ver);
  detail::read_dual_grid(r, m.refine_lat_spec, ver);

  r.read_pod_vec(m.refine_raw_cols);
  m.refine_n_cols = r.read_i32();
  m.refine_lat_cols = r.read_i32();
  m.refine_uses_psi_nn = r.read_bool();
  m.refine_psi_nn_src = r.read_i32();
  m.refine_uses_sigma_res = r.read_bool();
  m.refine_uses_sigma_dir = r.read_bool();
  detail::read_regime_forest(r, m.wave2_latent);

  m.s2_align_scale = r.read_f64();
  m.s3_dir_blend = r.read_f64();

  m.cons_bias = r.read_f64();
  for (int i = 0; i < 6; ++i) m.cons_w[i] = r.read_f64();
  m.cons_w_gate = r.read_f64();
  m.cons_gate_src = r.read_i32();
  m.tree_std_mean = r.read_f64();
  m.tree_std_inv_sd = r.read_f64();
  m.use_consolidation = r.read_bool();
  m.temp_scale = r.read_f64();
  m.use_beta_cal = r.read_bool();
  m.cal_beta_a = r.read_f64();
  m.cal_beta_b = r.read_f64();
  r.read_pod_vec(m.cal_bias);
  m.is_fitted = r.read_bool();

  m.wave1_obv_rounds = r.read_i32();
  m.wave1_leaf_rounds = r.read_i32();
  m.trunk_best_epoch = r.read_i32();
  m.direct_trunk_best_epoch = r.read_i32();
  m.wave2_rounds = r.read_i32();
  if (ver >= 3u) {
    m.stopped_early_by_time_limit = r.read_bool();
    detail::read_uncertainty_head(r, m.uncertainty_head, ver);
  } else {
    m.stopped_early_by_time_limit = false;
    m.uncertainty_head.reset();
  }
  if (ver >= 6u) {
    m.glt_specialist_active = r.read_bool();
    m.glt_res_active = (ver >= 7u) ? r.read_bool() : false;
    m.refine_uses_glt = r.read_bool();
    m.cons_w_glt = r.read_f64();
    m.cons_w_glt_res = (ver >= 7u) ? r.read_f64() : 0.0;
    m.cons_w_neff_gate = r.read_f64();
    m.glt_neff_mean = r.read_f64();
    m.glt_neff_inv_sd = r.read_f64();
    if (m.glt_specialist_active || m.glt_res_active) {
      std::vector<uint8_t> glt_blob;
      r.read_pod_vec(glt_blob);
      m.glt_specialist = GeodesicTransport::deserialize(glt_blob.data(), glt_blob.size());
    } else {
      m.glt_specialist.reset();
    }
  } else {
    m.glt_specialist.reset();
    m.glt_specialist_active = false;
    m.glt_res_active = false;
    m.refine_uses_glt = false;
    m.cons_w_glt = 0.0;
    m.cons_w_glt_res = 0.0;
    m.cons_w_neff_gate = 0.0;
    m.glt_neff_mean = 0.0;
    m.glt_neff_inv_sd = 1.0;
  }
  if (ver >= 8u) {
    m.refine_uses_manifold = r.read_bool();
    m.manifold_uses_psi_nn = r.read_bool();
    m.manifold_psi_nn_src = r.read_i32();
    m.manifold_psi_cols = r.read_i32();
    m.manifold_psi_scale = r.read_f32();
    r.read_pod_vec(m.manifold_raw_cols);
    r.read_pod_vec(m.manifold_col_weights);
    r.read_pod_vec(m.manifold_basin_res);
    m.manifold_index.deserialize_from(r, ver >= 11u);
    m.refine_uses_manifold_margin = (ver >= 11u) ? r.read_bool() : false;
  } else {
    m.refine_uses_manifold = false;
    m.manifold_uses_psi_nn = false;
    m.manifold_psi_nn_src = 0;
    m.manifold_psi_cols = 0;
    m.manifold_psi_scale = 0.75f;
    m.manifold_raw_cols.clear();
    m.manifold_col_weights.clear();
    m.manifold_basin_res.clear();
    m.manifold_index.reset();
    m.refine_uses_manifold_margin = false;
  }
  if (ver >= 14u) {
    m.yj_transform.reset();
    m.yj_transform.active = r.read_bool();
    if (m.yj_transform.active) {
      m.yj_transform.use_mae = r.read_bool();
      m.yj_transform.use_boxcox = r.read_bool();
      m.yj_transform.lambda = r.read_f64();
      m.yj_transform.y_med = r.read_f64();
      m.yj_transform.y_iqr = r.read_f64();
      m.yj_transform.y_shift = r.read_f64();
      m.yj_transform.y_lo_clamp = r.read_f64();
      m.yj_transform.y_hi_clamp = r.read_f64();
      m.yj_transform.sigma_z_def = r.read_f64();
    }
    m.cons_w_icl = (ver >= 15u) ? r.read_f64() : 0.0;
    m.weave_icl.reset();
    m.weave_icl.active = r.read_bool();
    if (m.weave_icl.active) {
      bool is_leg = (ver == 14u) ? true : r.read_bool();
      m.weave_icl.legacy_residual_mode = is_leg;
      if (is_leg) {
        m.weave_icl.out_dim = r.read_i32();
        m.weave_icl.d_desc = r.read_i32();
        m.weave_icl.n_support = r.read_i32();
        m.weave_icl.psi_nn_src = r.read_i32();
        m.weave_icl.uses_u_oob = r.read_bool();
        m.weave_icl.uses_psi0 = r.read_bool();
        m.weave_icl.neff_tau = r.read_f32();
        for (int i = 0; i < 3; ++i) m.weave_icl.temp_w[i] = r.read_f32();
        m.weave_icl.alpha_scale = r.read_f32();
        for (int i = 0; i < 3; ++i) m.weave_icl.v_w[i] = r.read_f64();
        m.weave_icl.n_raw_cols = r.read_i32();
        r.read_pod_vec(m.weave_icl.raw_cols);
        r.read_pod_vec(m.weave_icl.raw_weights);
        r.read_mat_xf(m.weave_icl.K_sup);
        r.read_vec_xf(m.weave_icl.sigma_sup);
        r.read_mat_xf(m.weave_icl.R_sup);
      } else {
        m.weave_icl.task = detail::read_task(r);
        m.weave_icl.out_dim = r.read_i32();
        m.weave_icl.d_in = r.read_i32();
        m.weave_icl.d_h = r.read_i32();
        m.weave_icl.d_k = r.read_i32();
        m.weave_icl.n_heads = r.read_i32();
        m.weave_icl.d_k_head = r.read_i32();
        m.weave_icl.n_support = r.read_i32();
        m.weave_icl.psi_nn_src = r.read_i32();
        m.weave_icl.n_psi_nn_cols = r.read_i32();
        m.weave_icl.n_u_oob_cols = r.read_i32();
        m.weave_icl.n_psi0_cols = r.read_i32();
        m.weave_icl.n_te_cols = r.read_i32();
        m.weave_icl.uses_u_oob = r.read_bool();
        m.weave_icl.uses_psi0 = r.read_bool();
        r.read_pod_vec(m.weave_icl.raw_cols);
        m.weave_icl.icl_mca.reset();
        m.weave_icl.icl_mca.active = r.read_bool();
        if (m.weave_icl.icl_mca.active) {
          m.weave_icl.icl_mca.out_dim = r.read_i32();
          m.weave_icl.icl_mca.tot_bins = r.read_i32();
          r.read_pod_vec(m.weave_icl.icl_mca.cat_cols);
          r.read_pod_vec(m.weave_icl.icl_mca.col_nbins);
          r.read_pod_vec(m.weave_icl.icl_mca.col_offsets);
          r.read_pod_vec(m.weave_icl.icl_mca.bin_weight);
          r.read_pod_vec(m.weave_icl.icl_mca.bin_mean);
          r.read_mat_xf(m.weave_icl.icl_mca.proj);
        }
        r.read_vec_xf(m.weave_icl.feat_mean);
        r.read_vec_xf(m.weave_icl.feat_inv_std);
        r.read_mat_xf(m.weave_icl.X_sup);
        r.read_vec_xf(m.weave_icl.y_sup);
        int n_hd = r.read_i32();
        if (n_hd < 0 || n_hd > 64) {
          throw std::runtime_error("TabWeave deserialization error: invalid WeaveICL head count");
        }
        m.weave_icl.heads.resize(static_cast<size_t>(n_hd));
        for (int hi = 0; hi < n_hd; ++hi) {
          auto& fh = m.weave_icl.heads[static_cast<size_t>(hi)];
          fh.active = r.read_bool();
          if (fh.active) {
            fh.y_mean = r.read_f64();
            fh.y_std = r.read_f64();
            r.read_pod_vec(fh.log_prior);
            r.read_mat_xf(fh.W1);
            r.read_vec_xf(fh.b1);
            r.read_mat_xf(fh.W2);
            r.read_vec_xf(fh.b2);
            r.read_mat_xf(fh.W_skip);
            r.read_vec_xf(fh.g_k);
            r.read_vec_xf(fh.log_tau);
            r.read_vec_xf(fh.gamma);
            r.read_mat_xf(fh.W_v);
            r.read_vec_xf(fh.b0);
            r.read_vec_xf(fh.u_cls);
          }
        }
      }
    }
    m.manifold_mca.reset();
    m.manifold_mca.active = r.read_bool();
    if (m.manifold_mca.active) {
      m.manifold_mca.out_dim = r.read_i32();
      m.manifold_mca.tot_bins = r.read_i32();
      r.read_pod_vec(m.manifold_mca.cat_cols);
      r.read_pod_vec(m.manifold_mca.col_nbins);
      r.read_pod_vec(m.manifold_mca.col_offsets);
      r.read_pod_vec(m.manifold_mca.bin_weight);
      r.read_pod_vec(m.manifold_mca.bin_mean);
      r.read_mat_xf(m.manifold_mca.proj);
    }
  } else {
    m.yj_transform.reset();
    m.cons_w_icl = 0.0;
    m.weave_icl.reset();
    m.manifold_mca.reset();
  }

  if (r.pos() != r.end()) {
    throw std::runtime_error("TabWeave deserialization error: trailing bytes after payload");
  }
  return m;
}

} // namespace tabweave

#endif // TABWEAVE_SERIALIZATION_HPP
