#ifndef TABWEAVE_METAL_BACKEND_HPP
#define TABWEAVE_METAL_BACKEND_HPP

#include "math_primitives.hpp"
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#if defined(_WIN32)
#  define TABWEAVE_METAL_API
#else
#  define TABWEAVE_METAL_API __attribute__((visibility("default")))
#endif

namespace tabweave {
namespace metal_backend {

// 0 = disabled (TABWEAVE_METAL=0/off/false), 1 = auto, 2 = forced (TABWEAVE_METAL=1/on/true/force)
TABWEAVE_METAL_API int metal_env_mode();

TABWEAVE_METAL_API bool metal_is_available();

TABWEAVE_METAL_API const char* metal_device_name();

TABWEAVE_METAL_API bool metal_should_use_trunk(int n_tr, int K, int H, int d_in, int n_layers = 2);

struct MetalCatColSpec {
  int card = 2;
  int dim = 2;
  int emb_col_offset = 0; // column offset inside d_train
  int grad_offset = 0;    // element offset inside cat_E flat block
};

struct MetalTrunkSpec {
  int K = 4;
  int H = 48;
  int n_layers = 2;
  int d_static = 1;
  int d_train = 0;
  int d_in = 1;
  int d_ctx = 1;
  int out_dim = 1;
  int n_ple = 0;
  int ple_bins = 12;
  int k_ple_emb = 3;
  int n_per = 0;
  int k_freq = 8;
  int d_proj = 2;
  int n_cat = 0;
  int d_cat_emb = 0;
  bool use_film = true;
  bool use_input_scaling = true;
  bool use_param_act = true;
  bool use_glu = false;
  TaskType task = TaskType::Regression;
  int n_rows_total = 0;
  int max_batch = 128;
  int max_eval_chunk = 512;
  bool eval_only = false;
  bool dedicated_queue = false;
  std::vector<MetalCatColSpec> cat_cols;
};

// Contiguous row-major flat parameter layout inside unified Metal parameter buffers.
struct MetalParamLayout {
  size_t off_W1 = 0;         // d_in x H
  size_t off_R_in = 0;       // d_in x K
  size_t off_s_in = 0;       // use_input_scaling ? d_in : 0
  size_t off_B1 = 0;         // K x H
  size_t off_R2 = 0;         // K x H
  size_t off_W2 = 0;         // H x H
  size_t off_B2 = 0;         // K x H
  size_t off_R3 = 0;         // (n_layers >= 3) ? (K x H) : 0
  size_t off_W3 = 0;         // (n_layers >= 3) ? (H x H) : 0
  size_t off_B3 = 0;         // (n_layers >= 3) ? (K x H) : 0
  size_t off_W_out = 0;      // K x (H x out_dim)
  size_t off_b_out = 0;      // K x out_dim
  size_t off_W_ctx_pack = 0; // use_film ? (d_ctx x 2*H) : 0
  size_t off_ple_bias = 0;   // n_ple x k_ple_emb
  size_t off_ple_W = 0;      // n_ple x ple_bins x k_ple_emb
  size_t off_per_bias = 0;   // n_per x d_proj
  size_t off_per_omega = 0;  // n_per x k_freq
  size_t off_per_W = 0;      // n_per x (2*k_freq) x d_proj
  size_t off_cat_E = 0;      // sum_c cat_card[c] * cat_dims[c]
  size_t off_alpha1 = 0;     // use_param_act ? H : 0
  size_t off_alpha2 = 0;     // use_param_act ? H : 0
  size_t off_alpha3 = 0;     // (use_param_act && n_layers >= 3) ? H : 0
  size_t off_alpha_end = 0;  // end of contiguous act_alpha block
  size_t off_W2_g = 0;       // use_glu ? (H x H) : 0
  size_t off_B2_g = 0;       // use_glu ? (K x H) : 0
  size_t off_W3_g = 0;       // (use_glu && n_layers >= 3) ? (H x H) : 0
  size_t off_B3_g = 0;       // (use_glu && n_layers >= 3) ? (K x H) : 0
  size_t off_glu_beta2 = 0;  // use_glu ? H : 0
  size_t off_glu_beta3 = 0;  // (use_glu && n_layers >= 3) ? H : 0
  size_t off_glu_beta_end = 0; // end of contiguous glu_beta block
  size_t total_params = 0;

  std::vector<float> lr_mult_per_param;
  std::vector<float> wd_mult_per_param;

  static MetalParamLayout build(const MetalTrunkSpec& spec, double out_lr_scale) {
    MetalParamLayout l;
    size_t pos = 0;
    auto push_block = [&](size_t count, float lrm, float wdm) -> size_t {
      size_t st = pos;
      pos += count;
      l.lr_mult_per_param.resize(pos, lrm);
      l.wd_mult_per_param.resize(pos, wdm);
      return st;
    };

    const size_t K = static_cast<size_t>(spec.K);
    const size_t H = static_cast<size_t>(spec.H);
    const size_t d_in = static_cast<size_t>(spec.d_in);
    const size_t d_ctx = static_cast<size_t>(spec.d_ctx);
    const size_t O = static_cast<size_t>(spec.out_dim);

    l.off_W1 = push_block(d_in * H, 1.0f, 1.0f);
    l.off_R_in = push_block(d_in * K, spec.use_film ? 0.5f : 1.0f, spec.use_film ? 0.5f : 0.0f);
    l.off_B1 = push_block(K * H, 1.0f, 0.0f);
    l.off_R2 = push_block(K * H, 1.0f, spec.use_film ? 0.15f : 0.0f);
    l.off_W2 = push_block(H * H, 1.0f, 1.0f);
    l.off_B2 = push_block(K * H, 1.0f, 0.0f);
    if (spec.n_layers >= 3) {
      l.off_R3 = push_block(K * H, 1.0f, spec.use_film ? 0.15f : 0.0f);
      l.off_W3 = push_block(H * H, 1.0f, 1.0f);
      l.off_B3 = push_block(K * H, 1.0f, 0.0f);
    } else {
      l.off_R3 = pos;
      l.off_W3 = pos;
      l.off_B3 = pos;
    }
    l.off_W_out = push_block(K * H * O,
                             spec.use_film ? static_cast<float>(0.65 * out_lr_scale) : 1.0f,
                             spec.use_film ? 1.5f : 0.5f);
    l.off_b_out = push_block(K * O,
                             spec.use_film ? static_cast<float>(0.40 * out_lr_scale) : 1.0f,
                             0.0f);
    l.off_W_ctx_pack = spec.use_film ? push_block(d_ctx * 2 * H, 0.5f, 1.0f) : pos;

    if (spec.n_ple > 0) {
      size_t np = static_cast<size_t>(spec.n_ple);
      size_t pb = static_cast<size_t>(spec.ple_bins);
      size_t ke = static_cast<size_t>(spec.k_ple_emb);
      l.off_ple_bias = push_block(np * ke, 1.0f, 0.0f);
      l.off_ple_W = push_block(np * pb * ke, 1.0f, 1.0f);
    } else {
      l.off_ple_bias = pos;
      l.off_ple_W = pos;
    }

    if (spec.n_per > 0) {
      size_t nper = static_cast<size_t>(spec.n_per);
      size_t kf = static_cast<size_t>(spec.k_freq);
      size_t dp = static_cast<size_t>(spec.d_proj);
      l.off_per_bias = push_block(nper * dp, 1.0f, 0.0f);
      l.off_per_omega = push_block(nper * kf, spec.use_film ? 0.5f : 0.75f, spec.use_film ? 1.0f : 0.0f);
      l.off_per_W = push_block(nper * 2 * kf * dp, 1.0f, 1.0f);
    } else {
      l.off_per_bias = pos;
      l.off_per_omega = pos;
      l.off_per_W = pos;
    }

    l.off_cat_E = pos;
    if (spec.n_cat > 0) {
      size_t cat_tot = 0;
      for (const auto& cs : spec.cat_cols) {
        cat_tot += static_cast<size_t>(cs.card) * static_cast<size_t>(cs.dim);
      }
      push_block(cat_tot, 1.0f, 0.5f);
    }
    l.off_s_in = spec.use_input_scaling ? push_block(d_in, spec.use_film ? 3.0f : 6.0f, 0.0f) : pos;
    l.off_alpha1 = pos;
    if (spec.use_param_act) {
      l.off_alpha1 = push_block(H, 2.0f, 0.0f);
      l.off_alpha2 = push_block(H, 2.0f, 0.0f);
      l.off_alpha3 = (spec.n_layers >= 3) ? push_block(H, 2.0f, 0.0f) : pos;
    } else {
      l.off_alpha2 = pos;
      l.off_alpha3 = pos;
    }
    l.off_alpha_end = pos;
    if (spec.use_glu) {
      l.off_W2_g = push_block(H * H, 1.0f, 1.0f);
      l.off_B2_g = push_block(K * H, 1.0f, 0.0f);
      if (spec.n_layers >= 3) {
        l.off_W3_g = push_block(H * H, 1.0f, 1.0f);
        l.off_B3_g = push_block(K * H, 1.0f, 0.0f);
      } else {
        l.off_W3_g = pos;
        l.off_B3_g = pos;
      }
      l.off_glu_beta2 = push_block(H, 2.0f, 0.0f);
      l.off_glu_beta3 = (spec.n_layers >= 3) ? push_block(H, 2.0f, 0.0f) : pos;
    } else {
      l.off_W2_g = pos;
      l.off_B2_g = pos;
      l.off_W3_g = pos;
      l.off_B3_g = pos;
      l.off_glu_beta2 = pos;
      l.off_glu_beta3 = pos;
    }
    l.off_glu_beta_end = pos;
    l.total_params = pos;
    return l;
  }
};

struct MetalEpochBatchSchedule {
  int st = 0;
  int B = 0;
  float inv_b = 1.0f;
  uint64_t batch_salt = 0;
  double cur_lr = 0.0;
  double b1c = 1.0;
  double b2c = 1.0;
  float ema_decay = 0.96f;
};

struct MetalDatasetHostView {
  const float* X_st_rm = nullptr;   // n_rows x d_static
  const uint8_t* ple_m_rm = nullptr;// n_rows x n_ple
  const float* ple_f_rm = nullptr;  // n_rows x n_ple
  const float* X_per_rm = nullptr;  // n_rows x n_per
  const uint16_t* cat_b_rm = nullptr;// n_rows x n_cat
  const float* C_ctx_rm = nullptr;  // n_rows x d_ctx (when use_film)
  const float* ple_mean = nullptr;  // n_ple * ple_bins
  const float* ple_mult = nullptr;  // n_ple * ple_bins
  const double* y_work = nullptr;   // n_rows
  const double* base_work_cm = nullptr; // n_rows x out_dim column-major (ld = n_rows)
  const double* sample_weight = nullptr; // nullptr or n_rows
};

class TABWEAVE_METAL_API MetalDatasetHandle {
public:
  struct Impl;

  MetalDatasetHandle() = default;
  MetalDatasetHandle(const MetalTrunkSpec& spec, const MetalDatasetHostView& data);
  ~MetalDatasetHandle();

  MetalDatasetHandle(const MetalDatasetHandle&) = delete;
  MetalDatasetHandle& operator=(const MetalDatasetHandle&) = delete;
  MetalDatasetHandle(MetalDatasetHandle&& other) noexcept;
  MetalDatasetHandle& operator=(MetalDatasetHandle&& other) noexcept;

  bool is_valid() const noexcept;
  int n_rows_total() const noexcept;

private:
  friend class MetalTrunkRunner;
  std::shared_ptr<Impl> impl_;
};

class TABWEAVE_METAL_API MetalTrunkRunner {
public:
  struct Impl;

  MetalTrunkRunner(const MetalTrunkSpec& spec,
                   const MetalParamLayout& layout,
                   const MetalDatasetHostView& data);
  MetalTrunkRunner(const MetalTrunkSpec& spec,
                   const MetalParamLayout& layout,
                   const MetalDatasetHandle& shared_data);
  ~MetalTrunkRunner();

  MetalTrunkRunner(const MetalTrunkRunner&) = delete;
  MetalTrunkRunner& operator=(const MetalTrunkRunner&) = delete;

  bool is_valid() const noexcept;

  void set_theta_and_init_ema(const float* flat_theta);
  void set_theta(const float* flat_theta);
  void set_bma(bool active, double beta, const std::vector<float>& prior);
  void get_theta(float* flat_theta) const;
  void get_ema(float* flat_ema) const;
  void reset_first_moments();

  void run_epoch(const int* perm_rows, int n_tr,
                 const std::vector<MetalEpochBatchSchedule>& batches,
                 double eff_wd, double huber_delta,
                 uint32_t in_thresh_u24, float inv_keep_in,
                 uint32_t hid_thresh_u24, float inv_keep_hid,
                 double beta1, double beta2, double eps,
                 double label_smooth = 0.0);

  // Evaluates rows using theta (use_ema=false) or ema (use_ema=true).
  // Writes out_delta_cm in column-major order with leading dimension out_delta_ld.
  void eval_rows(const int* rows, int n_eval, bool use_ema,
                 double* out_delta_cm, int out_delta_ld) const;

  // Extended evaluation supporting contiguous rows (rows == nullptr -> [0..n_eval)),
  // ensemble spread out_sigma_nn, mean hidden state out_h_raw_cm, and chunk-wise
  // latent projection out_z_nn_cm = (H_mean - h_mean) * P_nn without allocating N x H.
  void eval_rows_ext(const int* rows, int n_eval, bool use_ema,
                     double* out_delta_cm, int out_delta_ld,
                     double* out_sigma_nn = nullptr,
                     double* out_h_raw_cm = nullptr, int out_h_raw_ld = 0,
                     const double* P_nn_cm = nullptr, const double* h_mean = nullptr,
                     double* out_z_nn_cm = nullptr, int out_z_nn_ld = 0, int q_nn = 0) const;

private:
  Impl* impl_ = nullptr;
};

} // namespace metal_backend
} // namespace tabweave

#endif // TABWEAVE_METAL_BACKEND_HPP
