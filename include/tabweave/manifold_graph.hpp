#ifndef TABWEAVE_MANIFOLD_GRAPH_HPP
#define TABWEAVE_MANIFOLD_GRAPH_HPP

#include "math_primitives.hpp"
#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <queue>
#include <stdexcept>
#include <utility>
#include <vector>

namespace tabweave {

namespace claris {
#ifndef TABWEAVE_CLARIS_SWS_DEFINED
#define TABWEAVE_CLARIS_SWS_DEFINED
inline int select_k_sws_auto(const Eigen::MatrixXf& X_sub,
                               const std::vector<std::vector<int32_t>>& cand_labels,
                               const std::vector<int>& cand_ks) {
  const int N = static_cast<int>(X_sub.rows());
  if (N < 16 || cand_labels.empty() || cand_labels.size() != cand_ks.size()) return 2;
  const int min_c = std::max(3, static_cast<int>(std::ceil(N * std::max(0.01, std::min(0.05, 30.0 / N)))));
  const int D = static_cast<int>(X_sub.cols());
  double best_sws = -1.0;
  int best_k = cand_ks[0];

  for (size_t ci = 0; ci < cand_labels.size(); ++ci) {
    const auto& lab = cand_labels[ci];
    const int K = cand_ks[ci];
    if (K < 2 || static_cast<int>(lab.size()) != N) continue;
    std::vector<int> cnt(K, 0);
    for (int i = 0; i < N; ++i) {
      if (lab[i] >= 0 && lab[i] < K) ++cnt[lab[i]];
    }
    bool size_ok = true;
    for (int k = 0; k < K; ++k) {
      if (cnt[k] < min_c) { size_ok = false; break; }
    }
    if (!size_ok) continue;

    Eigen::MatrixXf cen = Eigen::MatrixXf::Zero(K, D);
    for (int i = 0; i < N; ++i) cen.row(lab[i]) += X_sub.row(i);
    for (int k = 0; k < K; ++k) cen.row(k) /= static_cast<float>(cnt[k]);

    double sil_sum = 0.0, marg_sum = 0.0;
    for (int i = 0; i < N; ++i) {
      const int lk = lab[i];
      float a_d = (X_sub.row(i) - cen.row(lk)).norm();
      float b_d = std::numeric_limits<float>::max();
      for (int k = 0; k < K; ++k) {
        if (k == lk) continue;
        float dk = (X_sub.row(i) - cen.row(k)).norm();
        if (dk < b_d) b_d = dk;
      }
      float denom = std::max(a_d, b_d);
      if (denom > 1e-6f) {
        double sil_i = static_cast<double>(b_d - a_d) / static_cast<double>(denom);
        sil_sum += sil_i;
        marg_sum += std::max(0.0, sil_i);
      }
    }
    double sil_bar = std::max(0.0, sil_sum / N);
    double marg_bar = std::max(0.0, marg_sum / N);
    double sws = sil_bar * marg_bar;
    if (sws > best_sws) {
      best_sws = sws;
      best_k = K;
    }
  }
  return best_k;
}
#endif // TABWEAVE_CLARIS_SWS_DEFINED
} // namespace claris

namespace manifold {

// Row-major feature space supporting continuous coordinates plus optional weighted nominal mismatch.
struct ManifoldSpace {
  int n_rows = 0;
  int d_cont = 0;
  int c_nom = 0;
  std::vector<float> coords;         // n_rows * d_cont row-major
  std::vector<uint16_t> nom_slots;   // n_rows * c_nom row-major (optional)
  std::vector<float> nom_rho;        // n_rows * c_nom row-major (optional)
  std::vector<float> nu_nom;         // c_nom (optional)

  void reset() {
    n_rows = 0;
    d_cont = 0;
    c_nom = 0;
    coords.clear();
    nom_slots.clear();
    nom_rho.clear();
    nu_nom.clear();
  }

  // Build from column-major Eigen::MatrixXf (N x d) plus optional row-major nominal arrays.
  void init_from_col_major(const Eigen::MatrixXf& X,
                           int c_nom_in = 0,
                           const uint16_t* nom_slots_in = nullptr,
                           const float* nom_rho_in = nullptr,
                           const float* nu_nom_in = nullptr) {
    reset();
    n_rows = static_cast<int>(X.rows());
    d_cont = static_cast<int>(X.cols());
    if (n_rows <= 0) return;
    coords.assign(static_cast<size_t>(n_rows) * static_cast<size_t>(d_cont), 0.0f);
    for (int j = 0; j < d_cont; ++j) {
      const float* col = X.col(j).data();
      for (int i = 0; i < n_rows; ++i) {
        float v = col[i];
        coords[static_cast<size_t>(i) * static_cast<size_t>(d_cont) + static_cast<size_t>(j)] =
            std::isfinite(v) ? v : 0.0f;
      }
    }
    if (c_nom_in > 0 && nom_slots_in && nom_rho_in && nu_nom_in) {
      c_nom = c_nom_in;
      const size_t tot = static_cast<size_t>(n_rows) * static_cast<size_t>(c_nom);
      nom_slots.assign(nom_slots_in, nom_slots_in + tot);
      nom_rho.assign(nom_rho_in, nom_rho_in + tot);
      nu_nom.assign(nu_nom_in, nu_nom_in + c_nom);
    }
  }

  inline const float* row_ptr(int i) const noexcept {
    return coords.data() + static_cast<size_t>(i) * static_cast<size_t>(d_cont);
  }
  inline const uint16_t* nom_slot_ptr(int i) const noexcept {
    return (c_nom > 0) ? (nom_slots.data() + static_cast<size_t>(i) * static_cast<size_t>(c_nom)) : nullptr;
  }
  inline const float* nom_rho_ptr(int i) const noexcept {
    return (c_nom > 0) ? (nom_rho.data() + static_cast<size_t>(i) * static_cast<size_t>(c_nom)) : nullptr;
  }

  inline float dist_sq_raw(const float* xi, const uint16_t* si, const float* ri,
                           const float* xj, const uint16_t* sj, const float* rj) const noexcept {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    int m = 0;
    for (; m + 3 < d_cont; m += 4) {
      float d0 = xi[m] - xj[m];
      float d1 = xi[m + 1] - xj[m + 1];
      float d2 = xi[m + 2] - xj[m + 2];
      float d3 = xi[m + 3] - xj[m + 3];
      s0 += d0 * d0;
      s1 += d1 * d1;
      s2 += d2 * d2;
      s3 += d3 * d3;
    }
    float dp = (s0 + s1) + (s2 + s3);
    for (; m < d_cont; ++m) {
      float dm = xi[m] - xj[m];
      dp += dm * dm;
    }
    float dn = 0.0f;
    if (c_nom > 0 && si && sj && ri && rj) {
      for (int c = 0; c < c_nom; ++c) {
        if (si[c] != sj[c]) dn += nu_nom[c] * ri[c] * rj[c];
      }
    }
    float tot = dp + dn;
    return (tot > 0.0f) ? tot : 0.0f;
  }

  inline float dist_sq(int i, int j) const noexcept {
    return dist_sq_raw(row_ptr(i), nom_slot_ptr(i), nom_rho_ptr(i),
                       row_ptr(j), nom_slot_ptr(j), nom_rho_ptr(j));
  }

  inline float dist_sq_to_query(int j, const float* qx, const uint16_t* qs, const float* qr) const noexcept {
    return dist_sq_raw(qx, qs, qr, row_ptr(j), nom_slot_ptr(j), nom_rho_ptr(j));
  }
};

struct NbrEntry {
  float dist = std::numeric_limits<float>::infinity();
  int32_t id = -1;
  uint8_t is_new = 0u;
};

struct DistId {
  float dist = std::numeric_limits<float>::infinity();
  int32_t id = -1;
};

inline bool dist_id_less(const DistId& a, const DistId& b) noexcept {
  return (a.dist != b.dist) ? (a.dist < b.dist) : (a.id < b.id);
}

inline bool nbr_less(const NbrEntry& a, const NbrEntry& b) noexcept {
  return (a.dist != b.dist) ? (a.dist < b.dist) : (a.id < b.id);
}

struct SparseEdge {
  int32_t u = 0;
  int32_t v = 0;
  float raw_dist = 0.0f;     // Euclidean / hybrid sqrt distance
  float mr_dist = 0.0f;      // Mutual-reachability distance
  float fuzzy_dist = 0.0f;   // UMAP -log(fuzzy_weight)
  float fuzzy_w = 0.0f;      // UMAP symmetrized fuzzy weight in (0, 1]
};

// Bitwise thread-count-deterministic NN-Descent k-NN graph + greedy beam search index.
class DeterministicNNDescent {
public:
  int n_rows = 0;
  int k_nbrs = 0;
  // Directed sorted k-NN table: n_rows * k_nbrs row-major (stores squared distances)
  std::vector<int32_t> knn_ids;
  std::vector<float> knn_d2;

  // Compact undirected search graph (CSR) for fast inductive test-time beam search
  std::vector<int32_t> adj_offsets;
  std::vector<int32_t> adj_ids;
  std::vector<int32_t> entry_seeds;

  void reset() {
    n_rows = 0;
    k_nbrs = 0;
    knn_ids.clear();
    knn_d2.clear();
    adj_offsets.clear();
    adj_ids.clear();
    entry_seeds.clear();
  }

  void build(const ManifoldSpace& space,
             int k_req = 16,
             uint64_t seed = 42ULL,
             int max_iters = 10,
             double delta = 0.002,
             int max_cand_cap = 16,
             bool build_search_graph = true) {
    reset();
    n_rows = space.n_rows;
    if (n_rows <= 1) return;
    k_nbrs = std::clamp(k_req, 1, n_rows - 1);

    knn_ids.assign(static_cast<size_t>(n_rows) * static_cast<size_t>(k_nbrs), -1);
    knn_d2.assign(static_cast<size_t>(n_rows) * static_cast<size_t>(k_nbrs), std::numeric_limits<float>::infinity());

    // Exact parallel brute-force for small N (guarantees 100% recall & avoids degenerate sampling)
    constexpr int kExactThresh = 512;
    if (n_rows <= kExactThresh || n_rows <= 3 * k_nbrs) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (!math::is_omp_disabled() && n_rows >= 32)
#endif
      for (int i = 0; i < n_rows; ++i) {
        std::vector<DistId> heap;
        heap.reserve(k_nbrs);
        auto max_cmp = [](const DistId& a, const DistId& b) noexcept { return dist_id_less(a, b); };
        for (int j = 0; j < n_rows; ++j) {
          if (j == i) continue;
          float d2 = space.dist_sq(i, j);
          DistId cand{d2, j};
          if (static_cast<int>(heap.size()) < k_nbrs) {
            heap.push_back(cand);
            if (static_cast<int>(heap.size()) == k_nbrs) {
              std::make_heap(heap.begin(), heap.end(), max_cmp);
            }
          } else if (dist_id_less(cand, heap[0])) {
            std::pop_heap(heap.begin(), heap.end(), max_cmp);
            heap.back() = cand;
            std::push_heap(heap.begin(), heap.end(), max_cmp);
          }
        }
        std::sort(heap.begin(), heap.end(), dist_id_less);
        const size_t base = static_cast<size_t>(i) * static_cast<size_t>(k_nbrs);
        for (int t = 0; t < k_nbrs; ++t) {
          knn_ids[base + static_cast<size_t>(t)] = heap[t].id;
          knn_d2[base + static_cast<size_t>(t)] = heap[t].dist;
        }
      }
      if (build_search_graph) finalize_search_graph(space, seed);
      return;
    }

    // Synchronous double-buffered NN-Descent: bitwise identical for any OpenMP thread count.
    std::vector<NbrEntry> graph(static_cast<size_t>(n_rows) * static_cast<size_t>(k_nbrs));

    // Deterministic per-node random initialization via splitmix64
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (!math::is_omp_disabled() && n_rows >= 256)
#endif
    for (int i = 0; i < n_rows; ++i) {
      std::vector<int32_t> picked;
      picked.reserve(k_nbrs);
      uint64_t st = seed ^ (static_cast<uint64_t>(i + 1) * 0x9E3779B97F4A7C15ULL);
      for (int t = 0; t < k_nbrs; ++t) {
        int32_t j = -1;
        for (int tries = 0; tries < 64; ++tries) {
          st = math::splitmix64(st + static_cast<uint64_t>(tries) * 0xBF58476D1CE4E5B9ULL + 1ULL);
          int32_t cand = static_cast<int32_t>(st % static_cast<uint64_t>(n_rows));
          if (cand == i) continue;
          bool dup = false;
          for (int32_t p : picked) {
            if (p == cand) { dup = true; break; }
          }
          if (!dup) { j = cand; break; }
        }
        if (j < 0) {
          j = (i + t + 1) % n_rows;
          while (j == i || std::find(picked.begin(), picked.end(), j) != picked.end()) {
            j = (j + 1) % n_rows;
          }
        }
        picked.push_back(j);
      }
      NbrEntry* row = graph.data() + static_cast<size_t>(i) * static_cast<size_t>(k_nbrs);
      for (int t = 0; t < k_nbrs; ++t) {
        row[t] = NbrEntry{space.dist_sq(i, picked[t]), picked[t], 1u};
      }
      std::sort(row, row + k_nbrs, nbr_less);
    }

    const int rho_cap = std::clamp(max_cand_cap, 4, std::max(4, k_nbrs));
    const int kChunk = 2048;

    struct CandProposal {
      int32_t target;
      int32_t nbr;
      float dist;
    };

    std::vector<std::vector<int32_t>> new_fwd(n_rows), old_fwd(n_rows);
    std::vector<std::vector<int32_t>> new_rev(n_rows), old_rev(n_rows);
    std::vector<float> worst_d(n_rows, std::numeric_limits<float>::infinity());
    std::vector<int32_t> worst_id(n_rows, std::numeric_limits<int32_t>::max());

    auto cap_list_det = [](std::vector<int32_t>& vec, int cap, uint64_t hseed) {
      if (static_cast<int>(vec.size()) <= cap) return;
      std::vector<std::pair<uint64_t, int32_t>> keyed;
      keyed.reserve(vec.size());
      for (int32_t id : vec) {
        keyed.emplace_back(math::splitmix64(hseed ^ static_cast<uint64_t>(id + 1)), id);
      }
      std::nth_element(keyed.begin(), keyed.begin() + cap, keyed.end(),
                       [](const auto& a, const auto& b) {
                         return (a.first != b.first) ? (a.first < b.first) : (a.second < b.second);
                       });
      vec.resize(cap);
      for (int t = 0; t < cap; ++t) vec[t] = keyed[t].second;
      std::sort(vec.begin(), vec.end());
    };

    // Helper: deterministically insert (dist, nbr) into sorted top-k row (returns true if updated).
    auto insert_sorted = [&](NbrEntry* row, float d, int32_t nbr) -> bool {
      const NbrEntry& last = row[k_nbrs - 1];
      if (d > last.dist || (d == last.dist && nbr >= last.id)) return false;
      for (int t = 0; t < k_nbrs; ++t) {
        if (row[t].id == nbr) return false;
      }
      int pos = k_nbrs - 1;
      while (pos > 0 && (d < row[pos - 1].dist || (d == row[pos - 1].dist && nbr < row[pos - 1].id))) {
        row[pos] = row[pos - 1];
        --pos;
      }
      row[pos] = NbrEntry{d, nbr, 1u};
      return true;
    };

    for (int it = 0; it < max_iters; ++it) {
      const uint64_t it_seed = math::splitmix64(seed + static_cast<uint64_t>(it + 1) * 0xD1B54A32D192ED03ULL);

      // 1. Snapshot read-only worst bounds and select forward new/old lists deterministically.
      for (int i = 0; i < n_rows; ++i) {
        new_fwd[i].clear();
        old_fwd[i].clear();
        new_rev[i].clear();
        old_rev[i].clear();
        NbrEntry* row = graph.data() + static_cast<size_t>(i) * static_cast<size_t>(k_nbrs);
        worst_d[i] = row[k_nbrs - 1].dist;
        worst_id[i] = row[k_nbrs - 1].id;
        for (int t = 0; t < k_nbrs; ++t) {
          if (row[t].id < 0) continue;
          if (row[t].is_new) new_fwd[i].push_back(row[t].id);
          else old_fwd[i].push_back(row[t].id);
        }
        if (static_cast<int>(new_fwd[i].size()) > rho_cap) {
          cap_list_det(new_fwd[i], rho_cap, it_seed ^ (static_cast<uint64_t>(i) << 32) ^ 11ULL);
          // Mark only selected new entries as old
          for (int t = 0; t < k_nbrs; ++t) {
            if (row[t].is_new && std::binary_search(new_fwd[i].begin(), new_fwd[i].end(), row[t].id)) {
              row[t].is_new = 0u;
            }
          }
        } else {
          std::sort(new_fwd[i].begin(), new_fwd[i].end());
          for (int t = 0; t < k_nbrs; ++t) row[t].is_new = 0u;
        }
        std::sort(old_fwd[i].begin(), old_fwd[i].end());
        cap_list_det(old_fwd[i], rho_cap, it_seed ^ (static_cast<uint64_t>(i) << 32) ^ 23ULL);
      }

      // 2. Build deterministic reverse lists (ascending hub ID order).
      for (int i = 0; i < n_rows; ++i) {
        for (int32_t j : new_fwd[i]) new_rev[j].push_back(i);
        for (int32_t j : old_fwd[i]) old_rev[j].push_back(i);
      }

      // 3. Evaluate local joins in parallel over deterministic chunks; apply updates to graph_next.
      std::vector<NbrEntry> graph_next = graph;
      int64_t total_updates = 0;

      for (int h0 = 0; h0 < n_rows; h0 += kChunk) {
        const int h1 = std::min(n_rows, h0 + kChunk);
        const int ch_len = h1 - h0;
        std::vector<std::vector<CandProposal>> chunk_props(ch_len);

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 32) if (!math::is_omp_disabled() && ch_len >= 64)
#endif
        for (int ci = 0; ci < ch_len; ++ci) {
          const int hub = h0 + ci;
          std::vector<int32_t> n_list = new_fwd[hub];
          std::vector<int32_t> nr = new_rev[hub];
          cap_list_det(nr, rho_cap, it_seed ^ (static_cast<uint64_t>(hub) << 32) ^ 37ULL);
          n_list.insert(n_list.end(), nr.begin(), nr.end());
          std::sort(n_list.begin(), n_list.end());
          n_list.erase(std::unique(n_list.begin(), n_list.end()), n_list.end());
          if (n_list.empty()) continue;

          std::vector<int32_t> o_list = old_fwd[hub];
          std::vector<int32_t> orv = old_rev[hub];
          cap_list_det(orv, rho_cap, it_seed ^ (static_cast<uint64_t>(hub) << 32) ^ 53ULL);
          o_list.insert(o_list.end(), orv.begin(), orv.end());
          std::sort(o_list.begin(), o_list.end());
          o_list.erase(std::unique(o_list.begin(), o_list.end()), o_list.end());

          auto& out_vec = chunk_props[ci];
          const int ns = static_cast<int>(n_list.size());
          const int os = static_cast<int>(o_list.size());

          // (new, new) pairs
          for (int a = 0; a < ns; ++a) {
            const int32_t u = n_list[a];
            const float wu = worst_d[u];
            const int32_t wiu = worst_id[u];
            for (int b = a + 1; b < ns; ++b) {
              const int32_t v = n_list[b];
              const float d2 = space.dist_sq(u, v);
              if (d2 < wu || (d2 == wu && v < wiu)) {
                out_vec.push_back(CandProposal{u, v, d2});
              }
              if (d2 < worst_d[v] || (d2 == worst_d[v] && u < worst_id[v])) {
                out_vec.push_back(CandProposal{v, u, d2});
              }
            }
          }
          // (new, old) pairs
          for (int a = 0; a < ns; ++a) {
            const int32_t u = n_list[a];
            const float wu = worst_d[u];
            const int32_t wiu = worst_id[u];
            for (int b = 0; b < os; ++b) {
              const int32_t v = o_list[b];
              if (u == v) continue;
              const float d2 = space.dist_sq(u, v);
              if (d2 < wu || (d2 == wu && v < wiu)) {
                out_vec.push_back(CandProposal{u, v, d2});
              }
              if (d2 < worst_d[v] || (d2 == worst_d[v] && u < worst_id[v])) {
                out_vec.push_back(CandProposal{v, u, d2});
              }
            }
          }
        }

        // Apply chunk proposals into graph_next (order-independent set-union of top-k!)
        for (int ci = 0; ci < ch_len; ++ci) {
          for (const auto& p : chunk_props[ci]) {
            NbrEntry* dst = graph_next.data() + static_cast<size_t>(p.target) * static_cast<size_t>(k_nbrs);
            if (insert_sorted(dst, p.dist, p.nbr)) {
              ++total_updates;
            }
          }
        }
      }

      graph.swap(graph_next);
      const double upd_rate = static_cast<double>(total_updates) /
                              static_cast<double>(std::max<int64_t>(1, static_cast<int64_t>(n_rows) * k_nbrs));
      if (upd_rate < delta) break;
    }

    for (int i = 0; i < n_rows; ++i) {
      const NbrEntry* row = graph.data() + static_cast<size_t>(i) * static_cast<size_t>(k_nbrs);
      const size_t base = static_cast<size_t>(i) * static_cast<size_t>(k_nbrs);
      for (int t = 0; t < k_nbrs; ++t) {
        knn_ids[base + static_cast<size_t>(t)] = row[t].id;
        knn_d2[base + static_cast<size_t>(t)] = row[t].dist;
      }
    }

    if (build_search_graph) finalize_search_graph(space, seed);
  }

  void finalize_search_graph(const ManifoldSpace& space, uint64_t seed) {
    adj_offsets.clear();
    adj_ids.clear();
    entry_seeds.clear();
    if (n_rows <= 0 || k_nbrs <= 0) return;

    // Build symmetrized adjacency list with bounded degree (<= 2 * k_nbrs)
    const int deg_cap = std::min(n_rows - 1, std::max(16, 2 * k_nbrs));
    std::vector<std::vector<DistId>> rev_lists(n_rows);
    for (int i = 0; i < n_rows; ++i) {
      const size_t base = static_cast<size_t>(i) * static_cast<size_t>(k_nbrs);
      for (int t = 0; t < k_nbrs; ++t) {
        int32_t j = knn_ids[base + static_cast<size_t>(t)];
        if (j >= 0 && j < n_rows && j != i) {
          rev_lists[j].push_back(DistId{knn_d2[base + static_cast<size_t>(t)], i});
        }
      }
    }

    adj_offsets.assign(static_cast<size_t>(n_rows) + 1u, 0);
    std::vector<std::vector<int32_t>> merged_adj(n_rows);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (!math::is_omp_disabled() && n_rows >= 256)
#endif
    for (int i = 0; i < n_rows; ++i) {
      std::vector<DistId> all;
      all.reserve(static_cast<size_t>(k_nbrs) + rev_lists[i].size());
      const size_t base = static_cast<size_t>(i) * static_cast<size_t>(k_nbrs);
      for (int t = 0; t < k_nbrs; ++t) {
        int32_t j = knn_ids[base + static_cast<size_t>(t)];
        if (j >= 0 && j < n_rows && j != i) {
          all.push_back(DistId{knn_d2[base + static_cast<size_t>(t)], j});
        }
      }
      all.insert(all.end(), rev_lists[i].begin(), rev_lists[i].end());
      std::sort(all.begin(), all.end(), dist_id_less);
      auto& dst = merged_adj[i];
      dst.reserve(std::min(static_cast<int>(all.size()), deg_cap));
      for (const auto& e : all) {
        bool dup = false;
        for (int32_t prev : dst) {
          if (prev == e.id) { dup = true; break; }
        }
        if (!dup) {
          dst.push_back(e.id);
          if (static_cast<int>(dst.size()) >= deg_cap) break;
        }
      }
    }

    int32_t tot_e = 0;
    for (int i = 0; i < n_rows; ++i) {
      adj_offsets[i] = tot_e;
      tot_e += static_cast<int32_t>(merged_adj[i].size());
    }
    adj_offsets[n_rows] = tot_e;
    adj_ids.resize(static_cast<size_t>(tot_e));
    for (int i = 0; i < n_rows; ++i) {
      if (!merged_adj[i].empty()) {
        std::memcpy(adj_ids.data() + adj_offsets[i], merged_adj[i].data(),
                    merged_adj[i].size() * sizeof(int32_t));
      }
    }

    // Deterministic spread entry seeds (1 deterministic start + farthest-point over 256 candidates)
    const int n_seeds = std::min(n_rows, 32);
    const int n_pool = std::min(n_rows, 256);
    std::vector<int32_t> pool(n_pool);
    for (int p = 0; p < n_pool; ++p) {
      pool[p] = static_cast<int32_t>((static_cast<int64_t>(p) * n_rows) / n_pool);
    }
    entry_seeds.reserve(n_seeds);
    int32_t first = pool[static_cast<size_t>(math::splitmix64(seed + 777ULL) % static_cast<uint64_t>(n_pool))];
    entry_seeds.push_back(first);
    std::vector<float> min_d(n_pool, std::numeric_limits<float>::infinity());
    for (int s = 1; s < n_seeds; ++s) {
      int32_t prev = entry_seeds.back();
      float best_d = -1.0f;
      int32_t best_id = -1;
      for (int p = 0; p < n_pool; ++p) {
        int32_t cand = pool[p];
        float d = space.dist_sq(cand, prev);
        if (d < min_d[p]) min_d[p] = d;
        if (min_d[p] > best_d || (min_d[p] == best_d && cand < best_id)) {
          best_d = min_d[p];
          best_id = cand;
        }
      }
      if (best_id < 0 || best_d <= 0.0f) break;
      entry_seeds.push_back(best_id);
    }
    std::sort(entry_seeds.begin(), entry_seeds.end());
    entry_seeds.erase(std::unique(entry_seeds.begin(), entry_seeds.end()), entry_seeds.end());
  }

  // Reusable per-thread scratch to avoid per-query allocations during beam search.
  struct QueryScratch {
    std::vector<uint32_t> vis_stamp;
    uint32_t cur_stamp = 0u;
    std::vector<DistId> cand_heap; // min-heap via greater cmp
    std::vector<DistId> ef_heap;   // max-heap bounded by ef_search
    std::vector<DistId> out_heap;  // max-heap bounded by k_out (post-filter)

    void prepare(int n) {
      if (static_cast<int>(vis_stamp.size()) < n) {
        vis_stamp.assign(static_cast<size_t>(n), 0u);
        cur_stamp = 1u;
      } else {
        ++cur_stamp;
        if (cur_stamp == 0u) {
          std::fill(vis_stamp.begin(), vis_stamp.end(), 0u);
          cur_stamp = 1u;
        }
      }
      cand_heap.clear();
      ef_heap.clear();
      out_heap.clear();
    }
  };

  // Query top-k_out nearest neighbors (sorted ascending by (dist_sq, id)).
  // Optional exclude_fold + fold_of excludes same-fold points while keeping graph traversal connected.
  // Optional valid_mask (length n_rows, 0/1) skips invalid targets in output while keeping graph traversal connected.
  void query_knn(const ManifoldSpace& space,
                 const float* qx,
                 const uint16_t* qs,
                 const float* qr,
                 int k_out,
                 int ef_search,
                 QueryScratch& sc,
                 std::vector<DistId>& out,
                 int exclude_fold = -1,
                 const int* fold_of = nullptr,
                 const uint8_t* valid_mask = nullptr,
                 int exclude_row = -1) const {
    out.clear();
    if (n_rows <= 0 || k_out <= 0) return;
    const int k_use = std::min(k_out, n_rows);
    auto max_cmp = [](const DistId& a, const DistId& b) noexcept { return dist_id_less(a, b); };
    auto min_cmp = [](const DistId& a, const DistId& b) noexcept { return dist_id_less(b, a); };

    auto allowed = [&](int32_t id) noexcept -> bool {
      if (id == exclude_row) return false;
      if (valid_mask && !valid_mask[id]) return false;
      if (exclude_fold >= 0 && fold_of && fold_of[id] == exclude_fold) return false;
      return true;
    };

    // Exact scan for small N or when search graph is unavailable
    if (n_rows <= 1024 || adj_offsets.size() != static_cast<size_t>(n_rows) + 1u || entry_seeds.empty()) {
      sc.out_heap.clear();
      sc.out_heap.reserve(k_use);
      for (int32_t j = 0; j < n_rows; ++j) {
        if (!allowed(j)) continue;
        float d2 = space.dist_sq_to_query(j, qx, qs, qr);
        DistId c{d2, j};
        if (static_cast<int>(sc.out_heap.size()) < k_use) {
          sc.out_heap.push_back(c);
          if (static_cast<int>(sc.out_heap.size()) == k_use) {
            std::make_heap(sc.out_heap.begin(), sc.out_heap.end(), max_cmp);
          }
        } else if (dist_id_less(c, sc.out_heap[0])) {
          std::pop_heap(sc.out_heap.begin(), sc.out_heap.end(), max_cmp);
          sc.out_heap.back() = c;
          std::push_heap(sc.out_heap.begin(), sc.out_heap.end(), max_cmp);
        }
      }
      std::sort(sc.out_heap.begin(), sc.out_heap.end(), dist_id_less);
      out = sc.out_heap;
      return;
    }

    const int ef = std::clamp(std::max(ef_search, k_use * 2), std::max(16, k_use), n_rows);
    sc.prepare(n_rows);
    sc.cand_heap.reserve(ef * 2);
    sc.ef_heap.reserve(ef);
    sc.out_heap.reserve(k_use);

    auto push_node = [&](int32_t id) {
      if (sc.vis_stamp[id] == sc.cur_stamp) return;
      sc.vis_stamp[id] = sc.cur_stamp;
      float d2 = space.dist_sq_to_query(id, qx, qs, qr);
      DistId c{d2, id};

      bool add_to_ef = false;
      if (static_cast<int>(sc.ef_heap.size()) < ef) {
        sc.ef_heap.push_back(c);
        if (static_cast<int>(sc.ef_heap.size()) == ef) {
          std::make_heap(sc.ef_heap.begin(), sc.ef_heap.end(), max_cmp);
        }
        add_to_ef = true;
      } else if (dist_id_less(c, sc.ef_heap[0])) {
        std::pop_heap(sc.ef_heap.begin(), sc.ef_heap.end(), max_cmp);
        sc.ef_heap.back() = c;
        std::push_heap(sc.ef_heap.begin(), sc.ef_heap.end(), max_cmp);
        add_to_ef = true;
      }

      bool add_to_out = false;
      if (allowed(id)) {
        if (static_cast<int>(sc.out_heap.size()) < k_use) {
          sc.out_heap.push_back(c);
          if (static_cast<int>(sc.out_heap.size()) == k_use) {
            std::make_heap(sc.out_heap.begin(), sc.out_heap.end(), max_cmp);
          }
          add_to_out = true;
        } else if (dist_id_less(c, sc.out_heap[0])) {
          std::pop_heap(sc.out_heap.begin(), sc.out_heap.end(), max_cmp);
          sc.out_heap.back() = c;
          std::push_heap(sc.out_heap.begin(), sc.out_heap.end(), max_cmp);
          add_to_out = true;
        }
      }

      if (add_to_ef || add_to_out) {
        sc.cand_heap.push_back(c);
        std::push_heap(sc.cand_heap.begin(), sc.cand_heap.end(), min_cmp);
      }
    };

    for (int32_t s : entry_seeds) push_node(s);

    const int max_expansions = std::min(n_rows, std::max(ef * 6, 256));
    int expansions = 0;
    while (!sc.cand_heap.empty() && expansions < max_expansions) {
      std::pop_heap(sc.cand_heap.begin(), sc.cand_heap.end(), min_cmp);
      DistId cur = sc.cand_heap.back();
      sc.cand_heap.pop_back();

      const bool ef_full = (static_cast<int>(sc.ef_heap.size()) >= ef);
      const bool out_full = (static_cast<int>(sc.out_heap.size()) >= k_use);
      if (ef_full && out_full) {
        float stop_d = std::max(sc.ef_heap[0].dist, sc.out_heap[0].dist);
        if (cur.dist > stop_d) break;
      }

      ++expansions;
      const int32_t beg = adj_offsets[cur.id];
      const int32_t end = adj_offsets[cur.id + 1];
      for (int32_t p = beg; p < end; ++p) {
        push_node(adj_ids[p]);
      }
    }

    std::sort(sc.out_heap.begin(), sc.out_heap.end(), dist_id_less);
    out = sc.out_heap;
  }
};

// UMAP-style local connectivity (rho_i, sigma_i), core distances, and symmetrized fuzzy / mutual-reachability edges.
struct FuzzyManifoldMetrics {
  int n_rows = 0;
  int core_k = 6;
  std::vector<float> rho;         // n_rows: distance to nearest distinct neighbor
  std::vector<float> sigma;       // n_rows: local UMAP bandwidth
  std::vector<float> core_dist;   // n_rows: m-th neighbor distance
  float median_core = 1.0f;
  float median_mr = 1.0f;
  std::vector<SparseEdge> edges;  // undirected (u < v) sparse edges

  void reset() {
    n_rows = 0;
    rho.clear();
    sigma.clear();
    core_dist.clear();
    median_core = 1.0f;
    median_mr = 1.0f;
    edges.clear();
  }

  void compute(const DeterministicNNDescent& nn, int core_k_req = 6) {
    reset();
    n_rows = nn.n_rows;
    const int k = nn.k_nbrs;
    if (n_rows <= 1 || k <= 0) return;

    core_k = std::clamp(core_k_req, 2, k);
    rho.assign(n_rows, 0.0f);
    sigma.assign(n_rows, 1.0f);
    core_dist.assign(n_rows, 0.0f);

    const double target = std::log2(static_cast<double>(std::max(2, k)));
    std::vector<float> dir_p(static_cast<size_t>(n_rows) * static_cast<size_t>(k), 0.0f);

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (!math::is_omp_disabled() && n_rows >= 256)
#endif
    for (int i = 0; i < n_rows; ++i) {
      const size_t base = static_cast<size_t>(i) * static_cast<size_t>(k);
      float r_min_pos = 0.0f;
      for (int t = 0; t < k; ++t) {
        float rt = std::sqrt(std::max(0.0f, nn.knn_d2[base + static_cast<size_t>(t)]));
        if (rt > 1e-7f) {
          r_min_pos = rt;
          break;
        }
      }
      rho[i] = r_min_pos;
      core_dist[i] = std::sqrt(std::max(0.0f, nn.knn_d2[base + static_cast<size_t>(core_k - 1)]));
      float r_max = std::sqrt(std::max(0.0f, nn.knn_d2[base + static_cast<size_t>(k - 1)]));

      // Deterministic 20-step bisection for UMAP smooth kNN bandwidth sigma[i]
      double lo = 1e-5, hi = std::max(1.0, static_cast<double>(r_max - r_min_pos) * 4.0);
      double sig = 1.0;
      if (r_max <= r_min_pos + 1e-7f) {
        sig = 1.0;
      } else {
        for (int iter = 0; iter < 20; ++iter) {
          double mid = 0.5 * (lo + hi);
          double s = 0.0;
          for (int t = 0; t < k; ++t) {
            double rt = std::sqrt(std::max(0.0, static_cast<double>(nn.knn_d2[base + static_cast<size_t>(t)])));
            double d = std::max(0.0, rt - static_cast<double>(r_min_pos));
            s += (d <= 0.0) ? 1.0 : std::exp(-d / mid);
          }
          if (s > target) hi = mid;
          else lo = mid;
        }
        sig = std::max(1e-5, 0.5 * (lo + hi));
      }
      sigma[i] = static_cast<float>(sig);
      for (int t = 0; t < k; ++t) {
        double rt = std::sqrt(std::max(0.0, static_cast<double>(nn.knn_d2[base + static_cast<size_t>(t)])));
        double d = std::max(0.0, rt - static_cast<double>(r_min_pos));
        dir_p[base + static_cast<size_t>(t)] = static_cast<float>((d <= 0.0) ? 1.0 : std::exp(-d / sig));
      }
    }

    // Median core distance (for dimensionless normalization)
    {
      std::vector<float> ctmp = core_dist;
      std::nth_element(ctmp.begin(), ctmp.begin() + ctmp.size() / 2, ctmp.end());
      median_core = std::max(1e-5f, ctmp[ctmp.size() / 2]);
    }

    // Symmetrize directed edges into undirected canonical (u < v) SparseEdge list
    struct DirEdge {
      int32_t u;
      int32_t v;
      float raw_d;
      float p_val;
    };
    std::vector<DirEdge> raw_e;
    raw_e.reserve(static_cast<size_t>(n_rows) * static_cast<size_t>(k));
    for (int i = 0; i < n_rows; ++i) {
      const size_t base = static_cast<size_t>(i) * static_cast<size_t>(k);
      for (int t = 0; t < k; ++t) {
        int32_t j = nn.knn_ids[base + static_cast<size_t>(t)];
        if (j < 0 || j >= n_rows || j == i) continue;
        float r_ij = std::sqrt(std::max(0.0f, nn.knn_d2[base + static_cast<size_t>(t)]));
        int32_t a = std::min<int32_t>(i, j);
        int32_t b = std::max<int32_t>(i, j);
        raw_e.push_back(DirEdge{a, b, r_ij, dir_p[base + static_cast<size_t>(t)]});
      }
    }
    std::sort(raw_e.begin(), raw_e.end(), [](const DirEdge& a, const DirEdge& b) noexcept {
      if (a.u != b.u) return a.u < b.u;
      return a.v < b.v;
    });

    edges.reserve(raw_e.size());
    size_t idx = 0;
    while (idx < raw_e.size()) {
      int32_t u = raw_e[idx].u;
      int32_t v = raw_e[idx].v;
      float r_uv = raw_e[idx].raw_d;
      float p1 = raw_e[idx].p_val;
      float p2 = 0.0f;
      ++idx;
      while (idx < raw_e.size() && raw_e[idx].u == u && raw_e[idx].v == v) {
        p2 = std::max(p2, raw_e[idx].p_val);
        r_uv = std::min(r_uv, raw_e[idx].raw_d);
        ++idx;
      }
      float fw = std::clamp(p1 + p2 - p1 * p2, 1e-6f, 1.0f);
      float fd = -std::log(fw);
      float mr = std::max({core_dist[u], core_dist[v], r_uv});
      edges.push_back(SparseEdge{u, v, r_uv, mr, fd, fw});
    }

    if (!edges.empty()) {
      std::vector<float> mtmp;
      mtmp.reserve(edges.size());
      for (const auto& e : edges) mtmp.push_back(e.mr_dist);
      std::nth_element(mtmp.begin(), mtmp.begin() + mtmp.size() / 2, mtmp.end());
      median_mr = std::max(1e-5f, mtmp[mtmp.size() / 2]);
    }
  }
};

// Exact Kruskal MST + Gagolewski Genie (Gini-constrained single-linkage) + binary-lifting LCA barrier tree.
class GenieMST {
public:
  struct MSTEdge {
    int32_t u = 0;
    int32_t v = 0;
    float w = 0.0f;
  };

  struct MergeStep {
    int32_t left = -1;
    int32_t right = -1;
    float weight = 0.0f;
    int32_t size = 0;
  };

  int n_nodes = 0;
  float gini_threshold = 0.45f;
  float median_mst_edge = 1.0f;
  std::vector<MSTEdge> mst_edges;     // length <= n_nodes - 1
  std::vector<MergeStep> merges;      // length = n_nodes - 1 (Genie merge sequence)

  // Compact binary-lifting LCA over 2*n_nodes - 1 dendrogram nodes (built on demand)
  int lca_log = 0;
  std::vector<int32_t> tree_depth;    // 2*n_nodes - 1
  std::vector<float> node_height;     // 2*n_nodes - 1 (0 for leaves, merge weight for internal nodes)
  std::vector<int32_t> up_table;      // lca_log * (2*n_nodes - 1)

  void reset() {
    n_nodes = 0;
    median_mst_edge = 1.0f;
    mst_edges.clear();
    merges.clear();
    lca_log = 0;
    tree_depth.clear();
    node_height.clear();
    up_table.clear();
  }

  // Exact O(log N) Fenwick tree for incremental Gini index of active cluster sizes.
  struct GiniFenwick {
    int max_sz = 0;
    int64_t m_active = 0;
    int64_t n_total = 0;
    int64_t pair_abs_sum = 0; // sum_{a < b} |s_a - s_b|
    std::vector<int64_t> bit_cnt;
    std::vector<int64_t> bit_sum;

    void init(int n) {
      max_sz = std::max(1, n);
      m_active = 0;
      n_total = 0;
      pair_abs_sum = 0;
      bit_cnt.assign(static_cast<size_t>(max_sz) + 1u, 0);
      bit_sum.assign(static_cast<size_t>(max_sz) + 1u, 0);
    }

    inline void bit_add(int idx, int64_t dc, int64_t ds) noexcept {
      for (; idx <= max_sz; idx += idx & -idx) {
        bit_cnt[idx] += dc;
        bit_sum[idx] += ds;
      }
    }

    inline std::pair<int64_t, int64_t> bit_prefix(int idx) const noexcept {
      int64_t c = 0, s = 0;
      for (; idx > 0; idx -= idx & -idx) {
        c += bit_cnt[idx];
        s += bit_sum[idx];
      }
      return {c, s};
    }

    inline void add_cluster(int sz) noexcept {
      auto [c_less, s_less] = bit_prefix(sz - 1);
      int64_t c_ge = m_active - c_less;
      int64_t s_ge = n_total - s_less;
      pair_abs_sum += (c_less * static_cast<int64_t>(sz) - s_less) +
                      (s_ge - c_ge * static_cast<int64_t>(sz));
      bit_add(sz, 1, static_cast<int64_t>(sz));
      ++m_active;
      n_total += static_cast<int64_t>(sz);
    }

    inline void remove_cluster(int sz) noexcept {
      bit_add(sz, -1, -static_cast<int64_t>(sz));
      --m_active;
      n_total -= static_cast<int64_t>(sz);
      auto [c_less, s_less] = bit_prefix(sz - 1);
      int64_t c_ge = m_active - c_less;
      int64_t s_ge = n_total - s_less;
      pair_abs_sum -= (c_less * static_cast<int64_t>(sz) - s_less) +
                      (s_ge - c_ge * static_cast<int64_t>(sz));
    }

    inline double gini() const noexcept {
      if (m_active <= 1 || n_total <= 0) return 0.0;
      return static_cast<double>(pair_abs_sum) /
             (static_cast<double>(m_active - 1) * static_cast<double>(n_total));
    }
  };

  // Build exact MST from weighted undirected edges, bridge any disconnected components deterministically,
  // then run Genie hierarchical clustering.
  void build_from_edges(int n,
                        std::vector<MSTEdge> cand_edges,
                        float g_thr = 0.45f,
                        const ManifoldSpace* space_for_bridge = nullptr,
                        const int* local_to_global = nullptr,
                        bool build_lca = false) {
    reset();
    n_nodes = n;
    gini_threshold = std::clamp(g_thr, 0.0f, 1.0f);
    if (n <= 1) return;

    // Canonicalize edge orientation & sort deterministically
    for (auto& e : cand_edges) {
      if (e.u > e.v) std::swap(e.u, e.v);
      if (!std::isfinite(e.w) || e.w < 0.0f) e.w = 0.0f;
    }
    std::sort(cand_edges.begin(), cand_edges.end(), [](const MSTEdge& a, const MSTEdge& b) noexcept {
      if (a.w != b.w) return a.w < b.w;
      if (a.u != b.u) return a.u < b.u;
      return a.v < b.v;
    });

    // Kruskal MST
    std::vector<int32_t> dsu(n);
    std::vector<int32_t> dsu_sz(n, 1);
    std::iota(dsu.begin(), dsu.end(), 0);
    auto find_rt = [&](int32_t x) {
      while (dsu[x] != x) {
        dsu[x] = dsu[dsu[x]];
        x = dsu[x];
      }
      return x;
    };

    mst_edges.reserve(n - 1);
    float max_w = 0.0f;
    for (const auto& e : cand_edges) {
      if (e.u < 0 || e.v < 0 || e.u >= n || e.v >= n || e.u == e.v) continue;
      int32_t ru = find_rt(e.u), rv = find_rt(e.v);
      if (ru == rv) continue;
      if (dsu_sz[ru] < dsu_sz[rv]) std::swap(ru, rv);
      dsu[rv] = ru;
      dsu_sz[ru] += dsu_sz[rv];
      mst_edges.push_back(e);
      if (e.w > max_w) max_w = e.w;
      if (static_cast<int>(mst_edges.size()) == n - 1) break;
    }

    // Deterministically bridge disconnected components (if k-NN graph had >1 component)
    if (static_cast<int>(mst_edges.size()) < n - 1) {
      std::vector<int32_t> comp_rep;
      int32_t main_comp = -1;
      int32_t main_sz = -1;
      for (int32_t i = 0; i < n; ++i) {
        if (find_rt(i) == i) {
          comp_rep.push_back(i);
          if (dsu_sz[i] > main_sz || (dsu_sz[i] == main_sz && i < main_comp)) {
            main_sz = dsu_sz[i];
            main_comp = i;
          }
        }
      }
      const float bridge_floor = (max_w > 1e-6f) ? (max_w * 1.25f) : 1.0f;
      for (int32_t rep : comp_rep) {
        if (rep == main_comp) continue;
        float bw = bridge_floor;
        if (space_for_bridge) {
          int32_t ga = local_to_global ? local_to_global[rep] : rep;
          int32_t gb = local_to_global ? local_to_global[main_comp] : main_comp;
          float d = std::sqrt(std::max(0.0f, space_for_bridge->dist_sq(ga, gb)));
          bw = std::max(bridge_floor, d);
        }
        int32_t a = std::min(rep, main_comp);
        int32_t b = std::max(rep, main_comp);
        mst_edges.push_back(MSTEdge{a, b, bw});
      }
    }

    // Sort final MST edges canonically
    std::sort(mst_edges.begin(), mst_edges.end(), [](const MSTEdge& a, const MSTEdge& b) noexcept {
      if (a.w != b.w) return a.w < b.w;
      if (a.u != b.u) return a.u < b.u;
      return a.v < b.v;
    });

    if (!mst_edges.empty()) {
      median_mst_edge = std::max(1e-6f, mst_edges[mst_edges.size() / 2].w);
    }

    // Exact Genie hierarchical merging on the N - 1 MST edges
    run_genie_on_mst();

    if (build_lca) build_lca_table();
  }

  // Extract flat cluster labels (0..k_clusters-1) by cutting the Genie merge tree at k_clusters.
  std::vector<int32_t> cut_clusters(int k_clusters) const {
    std::vector<int32_t> labels(n_nodes, 0);
    if (n_nodes <= 1) return labels;
    const int k_use = std::clamp(k_clusters, 1, n_nodes);
    const int n_apply = std::min(static_cast<int>(merges.size()), n_nodes - k_use);

    const int tot_nodes = 2 * n_nodes - 1;
    std::vector<int32_t> parent(tot_nodes);
    std::iota(parent.begin(), parent.end(), 0);
    for (int t = 0; t < n_apply; ++t) {
      int32_t nid = n_nodes + t;
      parent[merges[t].left] = nid;
      parent[merges[t].right] = nid;
    }
    auto find_rt = [&](int32_t x) {
      while (parent[x] != x) {
        parent[x] = parent[parent[x]];
        x = parent[x];
      }
      return x;
    };

    // Deterministic cluster ID numbering: descending cluster size, then ascending min_node_id
    std::vector<int32_t> root_of(n_nodes);
    std::vector<int32_t> unique_roots;
    unique_roots.reserve(k_use);
    for (int32_t i = 0; i < n_nodes; ++i) {
      root_of[i] = find_rt(i);
      unique_roots.push_back(root_of[i]);
    }
    std::sort(unique_roots.begin(), unique_roots.end());
    unique_roots.erase(std::unique(unique_roots.begin(), unique_roots.end()), unique_roots.end());

    const int nc = static_cast<int>(unique_roots.size());
    std::vector<int32_t> c_sz(nc, 0);
    std::vector<int32_t> c_min(nc, n_nodes);
    for (int32_t i = 0; i < n_nodes; ++i) {
      int idx = static_cast<int>(std::lower_bound(unique_roots.begin(), unique_roots.end(), root_of[i]) -
                                 unique_roots.begin());
      c_sz[idx]++;
      if (i < c_min[idx]) c_min[idx] = i;
    }
    std::vector<int> order(nc);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) noexcept {
      if (c_sz[a] != c_sz[b]) return c_sz[a] > c_sz[b];
      return c_min[a] < c_min[b];
    });
    std::vector<int32_t> remap(nc, 0);
    for (int r = 0; r < nc; ++r) remap[order[r]] = r;

    for (int32_t i = 0; i < n_nodes; ++i) {
      int idx = static_cast<int>(std::lower_bound(unique_roots.begin(), unique_roots.end(), root_of[i]) -
                                 unique_roots.begin());
      labels[i] = remap[idx];
    }
    return labels;
  }

  void build_lca_table() {
    tree_depth.clear();
    node_height.clear();
    up_table.clear();
    lca_log = 0;
    if (n_nodes <= 1 || static_cast<int>(merges.size()) != n_nodes - 1) return;

    const int tot = 2 * n_nodes - 1;
    lca_log = 1;
    while ((1 << lca_log) <= tot) ++lca_log;

    tree_depth.assign(tot, 0);
    node_height.assign(tot, 0.0f);
    up_table.assign(static_cast<size_t>(lca_log) * static_cast<size_t>(tot), tot - 1);

    // Parent pointers (root is tot - 1); enforce bottom-up ultrametric monotonicity under Gini-forced merges
    up_table[tot - 1] = tot - 1;
    for (int t = 0; t < n_nodes - 1; ++t) {
      int32_t nid = n_nodes + t;
      int32_t l_ch = merges[t].left;
      int32_t r_ch = merges[t].right;
      float hl = (l_ch >= 0 && l_ch < tot) ? node_height[l_ch] : 0.0f;
      float hr = (r_ch >= 0 && r_ch < tot) ? node_height[r_ch] : 0.0f;
      node_height[nid] = std::max(merges[t].weight, std::max(hl, hr));
      up_table[l_ch] = nid;
      up_table[r_ch] = nid;
    }
    // Internal nodes are topologically ordered (children < parent), so reverse pass computes exact depths
    tree_depth[tot - 1] = 0;
    for (int v = tot - 2; v >= 0; --v) {
      tree_depth[v] = tree_depth[up_table[v]] + 1;
    }
    for (int k = 1; k < lca_log; ++k) {
      const size_t prev_off = static_cast<size_t>(k - 1) * static_cast<size_t>(tot);
      const size_t cur_off = static_cast<size_t>(k) * static_cast<size_t>(tot);
      for (int v = 0; v < tot; ++v) {
        up_table[cur_off + static_cast<size_t>(v)] =
            up_table[prev_off + static_cast<size_t>(up_table[prev_off + static_cast<size_t>(v)])];
      }
    }
  }

  // O(log N) Genie / minimax barrier height between two leaf nodes u and v.
  inline float barrier_height(int32_t u, int32_t v) const noexcept {
    if (u == v || lca_log <= 0 || u < 0 || v < 0 || u >= n_nodes || v >= n_nodes) return 0.0f;
    const int tot = 2 * n_nodes - 1;
    int32_t a = u, b = v;
    if (tree_depth[a] < tree_depth[b]) std::swap(a, b);
    int diff = tree_depth[a] - tree_depth[b];
    for (int k = 0; k < lca_log && diff > 0; ++k) {
      if (diff & 1) a = up_table[static_cast<size_t>(k) * static_cast<size_t>(tot) + static_cast<size_t>(a)];
      diff >>= 1;
    }
    if (a == b) return node_height[a];
    for (int k = lca_log - 1; k >= 0; --k) {
      int32_t pa = up_table[static_cast<size_t>(k) * static_cast<size_t>(tot) + static_cast<size_t>(a)];
      int32_t pb = up_table[static_cast<size_t>(k) * static_cast<size_t>(tot) + static_cast<size_t>(b)];
      if (pa != pb) {
        a = pa;
        b = pb;
      }
    }
    return node_height[up_table[a]];
  }

private:
  void run_genie_on_mst() {
    merges.clear();
    if (n_nodes <= 1 || static_cast<int>(mst_edges.size()) != n_nodes - 1) return;
    merges.reserve(n_nodes - 1);

    const int n_e = static_cast<int>(mst_edges.size());
    std::vector<int32_t> parent(n_nodes);
    std::vector<int32_t> c_sz(n_nodes, 1);
    std::vector<int32_t> c_min_id(n_nodes);
    std::vector<int32_t> dend_node(n_nodes);
    std::iota(parent.begin(), parent.end(), 0);
    std::iota(c_min_id.begin(), c_min_id.end(), 0);
    std::iota(dend_node.begin(), dend_node.end(), 0);

    auto find_rt = [&](int32_t x) {
      while (parent[x] != x) {
        parent[x] = parent[parent[x]];
        x = parent[x];
      }
      return x;
    };

    // Fast path: standard single-linkage when gini_threshold >= 1.0
    if (gini_threshold >= 0.999999f) {
      for (int t = 0; t < n_e; ++t) {
        int32_t ru = find_rt(mst_edges[t].u);
        int32_t rv = find_rt(mst_edges[t].v);
        if (ru == rv) continue;
        int32_t nid = n_nodes + static_cast<int32_t>(merges.size());
        merges.push_back(MergeStep{dend_node[ru], dend_node[rv], mst_edges[t].w, c_sz[ru] + c_sz[rv]});
        if (c_sz[ru] < c_sz[rv]) std::swap(ru, rv);
        parent[rv] = ru;
        c_sz[ru] += c_sz[rv];
        dend_node[ru] = nid;
      }
      return;
    }

    // Per-cluster min-heap of incident MST edge indices (small-to-large merging)
    struct IncEdge {
      float w;
      int32_t eid;
    };
    struct IncGreater {
      bool operator()(const IncEdge& a, const IncEdge& b) const noexcept {
        return (a.w != b.w) ? (a.w > b.w) : (a.eid > b.eid);
      }
    };
    using EdgeHeap = std::priority_queue<IncEdge, std::vector<IncEdge>, IncGreater>;
    std::vector<EdgeHeap> c_edges(n_nodes);
    for (int32_t eid = 0; eid < n_e; ++eid) {
      c_edges[mst_edges[eid].u].push(IncEdge{mst_edges[eid].w, eid});
      c_edges[mst_edges[eid].v].push(IncEdge{mst_edges[eid].w, eid});
    }

    auto peek_best_edge = [&](int32_t r) -> IncEdge {
      auto& pq = c_edges[r];
      while (!pq.empty()) {
        IncEdge top = pq.top();
        int32_t ru = find_rt(mst_edges[top.eid].u);
        int32_t rv = find_rt(mst_edges[top.eid].v);
        if (ru != rv) return top;
        pq.pop();
      }
      return IncEdge{std::numeric_limits<float>::infinity(), -1};
    };

    // Global min-heap of active clusters ordered by (size, min_incident_w, min_node_id)
    struct ClusterKey {
      int32_t sz;
      float min_w;
      int32_t min_id;
      int32_t root;
    };
    struct ClusterGreater {
      bool operator()(const ClusterKey& a, const ClusterKey& b) const noexcept {
        if (a.sz != b.sz) return a.sz > b.sz;
        if (a.min_w != b.min_w) return a.min_w > b.min_w;
        return a.min_id > b.min_id;
      }
    };
    std::priority_queue<ClusterKey, std::vector<ClusterKey>, ClusterGreater> small_pq;

    GiniFenwick fenw;
    fenw.init(n_nodes);
    for (int32_t i = 0; i < n_nodes; ++i) {
      fenw.add_cluster(1);
      IncEdge be = peek_best_edge(i);
      small_pq.push(ClusterKey{1, be.w, i, i});
    }

    int next_mst = 0;
    for (int step = 0; step < n_e; ++step) {
      int32_t chosen_eid = -1;
      const double g_cur = fenw.gini();
      if (g_cur <= static_cast<double>(gini_threshold)) {
        while (next_mst < n_e) {
          int32_t ru = find_rt(mst_edges[next_mst].u);
          int32_t rv = find_rt(mst_edges[next_mst].v);
          if (ru != rv) {
            chosen_eid = next_mst++;
            break;
          }
          ++next_mst;
        }
      } else {
        while (!small_pq.empty()) {
          ClusterKey ck = small_pq.top();
          small_pq.pop();
          if (parent[ck.root] != ck.root || c_sz[ck.root] != ck.sz) continue;
          IncEdge be = peek_best_edge(ck.root);
          if (be.eid < 0) continue;
          if (be.w != ck.min_w) {
            small_pq.push(ClusterKey{c_sz[ck.root], be.w, c_min_id[ck.root], ck.root});
            continue;
          }
          chosen_eid = be.eid;
          break;
        }
        // Fallback to next valid MST edge if queue exhausted
        if (chosen_eid < 0) {
          while (next_mst < n_e) {
            if (find_rt(mst_edges[next_mst].u) != find_rt(mst_edges[next_mst].v)) {
              chosen_eid = next_mst++;
              break;
            }
            ++next_mst;
          }
        }
      }
      if (chosen_eid < 0) break;

      int32_t ru = find_rt(mst_edges[chosen_eid].u);
      int32_t rv = find_rt(mst_edges[chosen_eid].v);
      if (ru == rv) continue;

      const int32_t su = c_sz[ru];
      const int32_t sv = c_sz[rv];
      fenw.remove_cluster(su);
      fenw.remove_cluster(sv);
      fenw.add_cluster(su + sv);

      int32_t nid = n_nodes + static_cast<int32_t>(merges.size());
      merges.push_back(MergeStep{dend_node[ru], dend_node[rv], mst_edges[chosen_eid].w, su + sv});

      // Small-to-large merge of incident edge heaps
      if (c_edges[ru].size() < c_edges[rv].size()) std::swap(ru, rv);
      parent[rv] = ru;
      c_sz[ru] = su + sv;
      c_min_id[ru] = std::min(c_min_id[ru], c_min_id[rv]);
      dend_node[ru] = nid;
      while (!c_edges[rv].empty()) {
        c_edges[ru].push(c_edges[rv].top());
        c_edges[rv].pop();
      }
      IncEdge be_new = peek_best_edge(ru);
      if (be_new.eid >= 0) {
        small_pq.push(ClusterKey{c_sz[ru], be_new.w, c_min_id[ru], ru});
      }
    }
  }
};

// Shared learned-space ManifoldIndex:
// Deterministic NN-Descent + UMAP Fuzzy Metrics + Fold-Bootstrapped Consensus Genie-MST.
class ConsensusGenieManifold {
public:
  bool active = false;
  int n_rows = 0;
  int k_coarse = 0;
  int k_fine = 0;
  float gini_threshold = 0.45f;
  float median_core = 1.0f;
  float median_mst_edge = 1.0f;
  float median_barrier = 1.0f;

  ManifoldSpace space;
  DeterministicNNDescent nn;
  std::vector<float> rho;            // n_rows
  std::vector<float> sigma;          // n_rows
  std::vector<float> core_dist;      // n_rows
  std::vector<uint8_t> regime_coarse; // n_rows in [0, k_coarse)
  std::vector<uint8_t> regime_fine;   // n_rows in [0, k_fine)
  std::vector<float> train_log_core;  // n_rows
  std::vector<float> train_bridge;    // n_rows
  std::vector<float> train_margin;          // n_rows in [-1, 1]
  std::vector<uint8_t> train_rival_fine;    // n_rows in [0, k_fine)

  // Optional compact LCA tree for O(log N) Genie barrier queries inside GLT transport
  GenieMST consensus_mst;

  inline bool has_margin_stats() const noexcept {
    return active &&
           static_cast<int>(train_margin.size()) == n_rows &&
           static_cast<int>(train_rival_fine.size()) == n_rows;
  }

  void reset() {
    active = false;
    n_rows = 0;
    k_coarse = 0;
    k_fine = 0;
    median_core = 1.0f;
    median_mst_edge = 1.0f;
    median_barrier = 1.0f;
    space.reset();
    nn.reset();
    rho.clear();
    sigma.clear();
    core_dist.clear();
    regime_coarse.clear();
    regime_fine.clear();
    train_log_core.clear();
    train_bridge.clear();
    train_margin.clear();
    train_rival_fine.clear();
    consensus_mst.reset();
  }

  void build(const Eigen::MatrixXf& X_col_major,
             int k_nbrs = 16,
             uint64_t seed = 42ULL,
             const std::vector<int>* fold_of = nullptr,
             int n_boot = 5,
             float g_thr = 0.45f,
             int c_nom = 0,
             const uint16_t* nom_slots = nullptr,
             const float* nom_rho = nullptr,
             const float* nu_nom = nullptr,
             bool keep_lca = true,
             bool use_sws_auto_k = false) {
    reset();
    n_rows = static_cast<int>(X_col_major.rows());
    if (n_rows < 16 || X_col_major.cols() <= 0) return;

    gini_threshold = std::clamp(g_thr, 0.1f, 0.95f);
    space.init_from_col_major(X_col_major, c_nom, nom_slots, nom_rho, nu_nom);
    const int k_use = std::clamp(k_nbrs, 4, std::min(24, n_rows - 1));
    nn.build(space, k_use, seed, 10, 0.002, std::min(k_use, 16), true);

    FuzzyManifoldMetrics fuzzy;
    fuzzy.compute(nn, std::clamp(k_use / 2, 4, 8));
    rho = fuzzy.rho;
    sigma = fuzzy.sigma;
    core_dist = fuzzy.core_dist;
    median_core = fuzzy.median_core;

    const int n_edges = static_cast<int>(fuzzy.edges.size());
    if (n_edges == 0) return;

    k_coarse = std::clamp(n_rows / 40, 4, 16);
    k_fine = std::clamp(n_rows / 16, std::max(8, k_coarse), 48);

    // CLARIS parameter-free SWS Auto-K selection over initial Genie dendrogram
    if (use_sws_auto_k && n_rows >= 96) {
      std::vector<GenieMST::MSTEdge> init_edges;
      init_edges.reserve(n_edges);
      for (int e = 0; e < n_edges; ++e) {
        float w_e = (fuzzy.edges[e].mr_dist / fuzzy.median_mr) + 0.35f * fuzzy.edges[e].fuzzy_dist;
        init_edges.push_back(GenieMST::MSTEdge{fuzzy.edges[e].u, fuzzy.edges[e].v, w_e});
      }
      GenieMST init_mst;
      init_mst.build_from_edges(n_rows, std::move(init_edges), gini_threshold, &space, nullptr, false);
      const int k_max = std::clamp(n_rows / 16, 3, 16);
      static constexpr int kGrid[8] = {3, 4, 5, 6, 8, 10, 12, 16};
      const int n_sub = std::min(n_rows, 1024);
      const int d_x = static_cast<int>(X_col_major.cols());
      std::vector<int> sub_idx(n_sub);
      for (int si = 0; si < n_sub; ++si) {
        sub_idx[si] = (n_sub == n_rows) ? si : static_cast<int>((static_cast<int64_t>(si) * n_rows) / n_sub);
      }
      Eigen::MatrixXf X_sub(n_sub, d_x);
      for (int j = 0; j < d_x; ++j) {
        const float* src = X_col_major.col(j).data();
        float* dst = X_sub.col(j).data();
        for (int si = 0; si < n_sub; ++si) dst[si] = src[sub_idx[si]];
      }
      std::vector<int> cand_ks;
      std::vector<std::vector<int32_t>> cand_labs;
      for (int kc : kGrid) {
        if (kc > k_max) continue;
        std::vector<int32_t> full_lab = init_mst.cut_clusters(kc);
        if (static_cast<int>(full_lab.size()) != n_rows) continue;
        std::vector<int32_t> sub_lab(n_sub);
        for (int si = 0; si < n_sub; ++si) sub_lab[si] = full_lab[sub_idx[si]];
        cand_ks.push_back(kc);
        cand_labs.push_back(std::move(sub_lab));
      }
      if (!cand_ks.empty()) {
        k_coarse = claris::select_k_sws_auto(X_sub, cand_labs, cand_ks);
        k_fine = std::clamp(std::max(2 * k_coarse, n_rows / 20), std::max(6, k_coarse + 2), 48);
      }
    }

    // Determine bootstrap/fold-jackknife replicates (deterministic, kills MST single-linkage chaining)
    int n_folds_found = 0;
    if (fold_of && static_cast<int>(fold_of->size()) == n_rows) {
      for (int f : *fold_of) n_folds_found = std::max(n_folds_found, f + 1);
    }
    const bool use_folds = (n_folds_found >= 3 && n_folds_found <= 6);
    const int B = use_folds ? n_folds_found : std::clamp(n_boot, 3, 5);

    std::vector<int32_t> edge_both(n_edges, 0);
    std::vector<int32_t> edge_same(n_edges, 0);

    // Run B replicate Genie-MSTs (parallelizable across replicates cleanly since each writes its own vector)
    std::vector<std::vector<uint8_t>> rep_both(B);
    std::vector<std::vector<uint8_t>> rep_same(B);
    std::vector<std::vector<int32_t>> rep_global_lab(B);
    std::vector<int> rep_k_sub(B, 0);
    std::vector<std::vector<int32_t>> rep_global_lab_c(B);
    std::vector<int> rep_k_sub_c(B, 0);

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (!math::is_omp_disabled() && B >= 2 && n_rows >= 256)
#endif
    for (int b = 0; b < B; ++b) {
      std::vector<int32_t> g2l(n_rows, -1);
      std::vector<int32_t> l2g;
      l2g.reserve(n_rows);
      for (int i = 0; i < n_rows; ++i) {
        bool keep = use_folds
                        ? ((*fold_of)[i] != b)
                        : ((math::splitmix64(seed + static_cast<uint64_t>(b + 1) * 0x9E3779B97F4A7C15ULL ^
                                             static_cast<uint64_t>(i + 1)) %
                            10ULL) < 8ULL);
        if (keep) {
          g2l[i] = static_cast<int32_t>(l2g.size());
          l2g.push_back(i);
        }
      }
      const int n_sub = static_cast<int>(l2g.size());
      if (n_sub < 8) continue;

      std::vector<GenieMST::MSTEdge> sub_edges;
      sub_edges.reserve(n_edges);
      for (int e = 0; e < n_edges; ++e) {
        int32_t lu = g2l[fuzzy.edges[e].u];
        int32_t lv = g2l[fuzzy.edges[e].v];
        if (lu >= 0 && lv >= 0) {
          // Combine mutual-reachability + UMAP fuzzy distance for density-balanced manifold edges
          float w_e = (fuzzy.edges[e].mr_dist / fuzzy.median_mr) + 0.35f * fuzzy.edges[e].fuzzy_dist;
          sub_edges.push_back(GenieMST::MSTEdge{lu, lv, w_e});
        }
      }
      GenieMST sub_mst;
      sub_mst.build_from_edges(n_sub, std::move(sub_edges), gini_threshold, &space, l2g.data(), false);
      const int k_sub = std::clamp(k_fine, 4, std::max(4, n_sub / 4));
      std::vector<int32_t> sub_lab = sub_mst.cut_clusters(k_sub);

      rep_k_sub[b] = k_sub;
      rep_global_lab[b].assign(n_rows, -1);
      for (int li = 0; li < n_sub; ++li) {
        rep_global_lab[b][l2g[li]] = sub_lab[li];
      }

      const int k_sub_c = std::clamp(k_coarse, 2, std::max(2, n_sub / 8));
      std::vector<int32_t> sub_lab_c = sub_mst.cut_clusters(k_sub_c);
      rep_k_sub_c[b] = k_sub_c;
      rep_global_lab_c[b].assign(n_rows, -1);
      for (int li = 0; li < n_sub; ++li) {
        rep_global_lab_c[b][l2g[li]] = sub_lab_c[li];
      }

      rep_both[b].assign(n_edges, 0u);
      rep_same[b].assign(n_edges, 0u);
      for (int e = 0; e < n_edges; ++e) {
        int32_t lu = g2l[fuzzy.edges[e].u];
        int32_t lv = g2l[fuzzy.edges[e].v];
        if (lu >= 0 && lv >= 0) {
          rep_both[b][e] = 1u;
          if (sub_lab[lu] == sub_lab[lv]) rep_same[b][e] = 1u;
        }
      }
    }

    // Deterministic ascending reduction across replicates
    for (int b = 0; b < B; ++b) {
      if (rep_both[b].empty()) continue;
      for (int e = 0; e < n_edges; ++e) {
        edge_both[e] += rep_both[b][e];
        edge_same[e] += rep_same[b][e];
      }
    }

    // Final consensus Genie-MST weighted by (1 - co-association) + normalized mutual-reachability
    std::vector<GenieMST::MSTEdge> cons_edges;
    cons_edges.reserve(n_edges);
    for (int e = 0; e < n_edges; ++e) {
      float coassoc = static_cast<float>(edge_same[e] + 0.5) / static_cast<float>(edge_both[e] + 1.0);
      float mr_norm = fuzzy.edges[e].mr_dist / fuzzy.median_mr;
      float w_cons = (1.0f - coassoc) + 0.20f * mr_norm;
      cons_edges.push_back(GenieMST::MSTEdge{fuzzy.edges[e].u, fuzzy.edges[e].v, w_cons});
    }

    consensus_mst.build_from_edges(n_rows, std::move(cons_edges), gini_threshold, &space, nullptr, keep_lca);
    median_mst_edge = consensus_mst.median_mst_edge;
    median_barrier = median_mst_edge;

    std::vector<int32_t> lab_c = consensus_mst.cut_clusters(k_coarse);
    std::vector<int32_t> lab_f = consensus_mst.cut_clusters(k_fine);
    regime_coarse.resize(n_rows);
    regime_fine.resize(n_rows);
    for (int i = 0; i < n_rows; ++i) {
      regime_coarse[i] = static_cast<uint8_t>(std::clamp(lab_c[i], 0, 250));
      regime_fine[i] = static_cast<uint8_t>(std::clamp(lab_f[i], 0, 250));
    }

    // Row-local replicate co-association + coarse-regime k-NN stability margin,
    // and local/LOO fine top rival regime.
    {
      const int kc_use = std::min(std::max(1, k_coarse), 64);
      const int kf_use = std::min(std::max(1, k_fine), 64);

      std::vector<std::vector<int32_t>> cnt_br_fine(B);
      std::vector<std::vector<int32_t>> tot_b_fine(B);
      for (int b = 0; b < B; ++b) {
        if (rep_global_lab[b].empty() || rep_k_sub[b] <= 0) continue;
        cnt_br_fine[b].assign(static_cast<size_t>(rep_k_sub[b]) * static_cast<size_t>(kf_use), 0);
        tot_b_fine[b].assign(static_cast<size_t>(kf_use), 0);
        for (int i = 0; i < n_rows; ++i) {
          const int r = rep_global_lab[b][i];
          const int c = static_cast<int>(regime_fine[i]);
          if (r >= 0 && r < rep_k_sub[b] && c >= 0 && c < kf_use) {
            cnt_br_fine[b][static_cast<size_t>(r) * static_cast<size_t>(kf_use) + static_cast<size_t>(c)]++;
            tot_b_fine[b][static_cast<size_t>(c)]++;
          }
        }
      }

      train_margin.assign(n_rows, 1.0f);
      train_rival_fine.assign(n_rows, 0u);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (!math::is_omp_disabled() && n_rows >= 256)
#endif
      for (int i = 0; i < n_rows; ++i) {
        // 1. Row-local replicate co-association + local coarse-regime k-NN margin
        const size_t base = static_cast<size_t>(i) * static_cast<size_t>(nn.k_nbrs);
        float d0 = std::numeric_limits<float>::infinity();
        for (int t = 0; t < nn.k_nbrs; ++t) {
          const int32_t j = nn.knn_ids[base + static_cast<size_t>(t)];
          if (j < 0 || j >= n_rows || j == i) continue;
          const float dt = std::sqrt(std::max(0.0f, nn.knn_d2[base + static_cast<size_t>(t)]));
          if (dt < d0) d0 = dt;
        }
        if (!std::isfinite(d0)) d0 = 0.0f;
        const float local_scale = std::max({1e-5f, core_dist[i], 0.25f * median_core});

        double w_tot = 0.0;
        double w_co_tot = 0.0;
        double w_co_same = 0.0;
        double reg_w_c[64] = {0.0};
        double reg_w_f[64] = {0.0};
        for (int t = 0; t < nn.k_nbrs; ++t) {
          const int32_t j = nn.knn_ids[base + static_cast<size_t>(t)];
          if (j < 0 || j >= n_rows || j == i) continue;
          const float dt = std::sqrt(std::max(0.0f, nn.knn_d2[base + static_cast<size_t>(t)]));
          const double wt = std::exp(-static_cast<double>(std::max(0.0f, dt - d0)) /
                                     static_cast<double>(local_scale));
          w_tot += wt;
          const int rc_j = static_cast<int>(regime_coarse[j]);
          if (rc_j >= 0 && rc_j < kc_use) reg_w_c[rc_j] += wt;
          const int rf_j = static_cast<int>(regime_fine[j]);
          if (rf_j >= 0 && rf_j < kf_use) reg_w_f[rf_j] += wt;

          int both = 0;
          int same = 0;
          for (int b = 0; b < B; ++b) {
            if (rep_global_lab_c[b].empty()) continue;
            const int ri = rep_global_lab_c[b][i];
            const int rj = rep_global_lab_c[b][j];
            if (ri >= 0 && rj >= 0) {
              ++both;
              if (ri == rj) ++same;
            }
          }
          if (both > 0) {
            w_co_tot += wt;
            w_co_same += wt * (static_cast<double>(same) / static_cast<double>(both));
          }
        }

        const int ci = static_cast<int>(regime_coarse[i]);
        const double w_own_c = (ci >= 0 && ci < kc_use) ? reg_w_c[ci] : w_tot;
        double w_riv_c = 0.0;
        for (int c = 0; c < kc_use; ++c) {
          if (c != ci && reg_w_c[c] > w_riv_c) w_riv_c = reg_w_c[c];
        }
        const double knn_margin = (w_tot > 1e-12) ? std::clamp((w_own_c - w_riv_c) / w_tot, -1.0, 1.0) : 1.0;
        const double boot_local_margin =
            (w_co_tot > 1e-12) ? std::clamp(2.0 * (w_co_same / w_co_tot) - 1.0, -1.0, 1.0) : knn_margin;
        train_margin[i] = static_cast<float>(std::clamp(0.5 * boot_local_margin + 0.5 * knn_margin, -1.0, 1.0));

        // 2. Top rival fine regime: geometrically adjacent neighbor weight first, then LOO fine fallback
        const int fi = static_cast<int>(regime_fine[i]);
        int best_rf = -1;
        double w_riv_f = 0.0;
        for (int c = 0; c < kf_use; ++c) {
          if (c != fi && reg_w_f[c] > w_riv_f) {
            w_riv_f = reg_w_f[c];
            best_rf = c;
          }
        }
        if (best_rf < 0) {
          double aff_sum_f[64] = {0.0};
          int aff_cnt_f[64] = {0};
          for (int b = 0; b < B; ++b) {
            if (rep_global_lab[b].empty() || rep_k_sub[b] <= 0) continue;
            const int r = rep_global_lab[b][i];
            if (r < 0 || r >= rep_k_sub[b]) continue;
            const size_t row_off = static_cast<size_t>(r) * static_cast<size_t>(kf_use);
            for (int c = 0; c < kf_use; ++c) {
              int same = cnt_br_fine[b][row_off + static_cast<size_t>(c)];
              int denom = tot_b_fine[b][static_cast<size_t>(c)];
              if (c == fi) {
                --same;
                --denom;
              }
              if (denom > 0) {
                aff_sum_f[c] += static_cast<double>(same) / static_cast<double>(denom);
                aff_cnt_f[c]++;
              }
            }
          }
          double best_raf = 0.0;
          for (int c = 0; c < kf_use; ++c) {
            if (c == fi) continue;
            const double ac = (aff_cnt_f[c] > 0) ? (aff_sum_f[c] / static_cast<double>(aff_cnt_f[c])) : 0.0;
            if (ac > best_raf) {
              best_rf = c;
              best_raf = ac;
            }
          }
        }
        if (best_rf < 0) {
          best_rf = (kf_use >= 2) ? ((fi == 0) ? 1 : 0) : fi;
        }
        train_rival_fine[i] = static_cast<uint8_t>(std::clamp(best_rf, 0, 250));
      }
    }

    // Precompute OOF-safe continuous manifold scalars for training rows
    train_log_core.assign(n_rows, 0.0f);
    train_bridge.assign(n_rows, 0.0f);
    for (int i = 0; i < n_rows; ++i) {
      train_log_core[i] = std::log1p(core_dist[i] / median_core);
      const size_t base = static_cast<size_t>(i) * static_cast<size_t>(nn.k_nbrs);
      float d1 = std::sqrt(std::max(0.0f, nn.knn_d2[base]));
      train_bridge[i] = std::log1p(d1 / std::max(1e-5f, median_core));
    }

    active = true;
  }

  // Topology-preserving landmark selection: allocates target_R landmarks across Genie micro-regimes
  // while preserving fold stratification so sparse pockets and curved sub-manifolds are never starved.
  std::vector<int> select_stratified_landmarks(int target_R,
                                               const std::vector<int>& fold_of,
                                               uint64_t seed) const {
    const int R_use = std::min(n_rows, target_R);
    if (!active || R_use >= n_rows || R_use <= 0) {
      std::vector<int> idx(std::max(0, R_use));
      std::iota(idx.begin(), idx.end(), 0);
      return idx;
    }
    struct Key {
      int reg;
      int fold;
      uint64_t h;
      int row;
    };
    std::vector<Key> keys(n_rows);
    for (int i = 0; i < n_rows; ++i) {
      int f = (i < static_cast<int>(fold_of.size())) ? fold_of[i] : 0;
      keys[i] = Key{static_cast<int>(regime_fine[i]), f,
                    math::splitmix64(static_cast<uint64_t>(i + 1) ^ (seed + 901ULL)), i};
    }
    std::sort(keys.begin(), keys.end(), [](const Key& a, const Key& b) noexcept {
      if (a.reg != b.reg) return a.reg < b.reg;
      if (a.fold != b.fold) return a.fold < b.fold;
      if (a.h != b.h) return a.h < b.h;
      return a.row < b.row;
    });
    std::vector<int> out;
    out.reserve(R_use);
    for (int m = 0; m < R_use; ++m) {
      int pos = static_cast<int>((static_cast<int64_t>(m) * n_rows) / R_use);
      out.push_back(keys[pos].row);
    }
    std::sort(out.begin(), out.end());
    return out;
  }

  // Per-query manifold projection output (strictly fold-masked during OOF, inductive at test time).
  struct QueryTopology {
    uint8_t reg_coarse = 0u;
    uint8_t reg_fine = 0u;
    float log_core_dist = 0.0f;
    float bridge_score = 0.0f;
    int32_t nearest_id = -1;
    float nearest_d2 = 0.0f;
    uint8_t reg_rival_fine = 0u;
    float margin = 1.0f;
  };

  void query_topology_batch(const Eigen::MatrixXf& Xq_col_major,
                            int k_probe,
                            std::vector<QueryTopology>& out_topo,
                            const std::vector<int>* q_folds = nullptr,
                            const std::vector<int>* train_folds = nullptr,
                            const uint16_t* q_nom_s = nullptr,
                            const float* q_nom_r = nullptr,
                            std::vector<std::vector<DistId>>* out_nbrs = nullptr) const {
    const int n_q = static_cast<int>(Xq_col_major.rows());
    out_topo.assign(n_q, QueryTopology{});
    if (out_nbrs) out_nbrs->assign(n_q, std::vector<DistId>{});
    if (!active || n_q <= 0 || n_rows <= 0) return;

    const int d = space.d_cont;
    const int k_use = std::clamp(k_probe, 1, std::min(32, n_rows));
    const int ef = std::max(32, k_use * 3);
    const int* tr_f_ptr = (train_folds && static_cast<int>(train_folds->size()) == n_rows) ? train_folds->data() : nullptr;

#ifdef _OPENMP
#pragma omp parallel if (!math::is_omp_disabled() && n_q >= 64)
#endif
    {
      DeterministicNNDescent::QueryScratch sc;
      std::vector<float> qrow(d, 0.0f);
      std::vector<DistId> nbrs;

#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
      for (int i = 0; i < n_q; ++i) {
        for (int j = 0; j < d; ++j) {
          float v = (j < Xq_col_major.cols()) ? Xq_col_major(i, j) : 0.0f;
          qrow[j] = std::isfinite(v) ? v : 0.0f;
        }
        const uint16_t* qs = (space.c_nom > 0 && q_nom_s) ? (q_nom_s + static_cast<size_t>(i) * space.c_nom) : nullptr;
        const float* qr = (space.c_nom > 0 && q_nom_r) ? (q_nom_r + static_cast<size_t>(i) * space.c_nom) : nullptr;
        const int ex_f = (q_folds && i < static_cast<int>(q_folds->size())) ? (*q_folds)[i] : -1;

        nn.query_knn(space, qrow.data(), qs, qr, k_use, ef, sc, nbrs, ex_f, tr_f_ptr, nullptr, -1);
        if (nbrs.empty()) continue;

        const int32_t nn0 = nbrs[0].id;
        const float d0 = std::sqrt(std::max(0.0f, nbrs[0].dist));
        const int m_idx = std::min(static_cast<int>(nbrs.size()) - 1, std::max(0, std::min(5, k_use - 1)));
        const float dm = std::sqrt(std::max(0.0f, nbrs[m_idx].dist));

        QueryTopology qt;
        qt.nearest_id = nn0;
        qt.nearest_d2 = nbrs[0].dist;
        qt.reg_coarse = regime_coarse[nn0];
        qt.reg_fine = regime_fine[nn0];
        // Local manifold density (core distance) & OOD attachment bridge ratio
        qt.log_core_dist = std::log1p(dm / std::max(1e-5f, median_core));
        const float local_scale = std::max({1e-5f, core_dist[nn0], 0.25f * median_core});
        qt.bridge_score = std::log1p(d0 / local_scale);

        // Strictly fold-masked neighbor-aggregated bootstrap stability margin (macro coarse)
        // & top rival regime (micro fine)
        const bool has_tm = (static_cast<int>(train_margin.size()) == n_rows);
        const bool has_tr = (static_cast<int>(train_rival_fine.size()) == n_rows);
        double w_tot = 0.0;
        double w_boot_m = 0.0;
        double reg_w_c[64] = {0.0};
        double reg_w_f[64] = {0.0};
        const int kc_cap = std::min(std::max(1, k_coarse), 64);
        const int kf_cap = std::min(std::max(1, k_fine), 64);
        for (size_t t = 0; t < nbrs.size(); ++t) {
          const int32_t nid = nbrs[t].id;
          const float dt = std::sqrt(std::max(0.0f, nbrs[t].dist));
          const double wt = std::exp(-static_cast<double>(std::max(0.0f, dt - d0)) /
                                     static_cast<double>(local_scale));
          w_tot += wt;
          if (has_tm) w_boot_m += wt * static_cast<double>(train_margin[nid]);
          const int rc = static_cast<int>(regime_coarse[nid]);
          if (rc >= 0 && rc < kc_cap) reg_w_c[rc] += wt;
          const int rf = static_cast<int>(regime_fine[nid]);
          if (rf >= 0 && rf < kf_cap) reg_w_f[rf] += wt;
        }
        const int rc0 = static_cast<int>(qt.reg_coarse);
        const double w_own_c = (rc0 >= 0 && rc0 < kc_cap) ? reg_w_c[rc0] : w_tot;
        double w_riv_c = 0.0;
        for (int c = 0; c < kc_cap; ++c) {
          if (c == rc0) continue;
          if (reg_w_c[c] > w_riv_c) w_riv_c = reg_w_c[c];
        }
        const double knn_margin = (w_tot > 1e-12) ? std::clamp((w_own_c - w_riv_c) / w_tot, -1.0, 1.0) : 1.0;
        const double boot_margin = (has_tm && w_tot > 1e-12) ? std::clamp(w_boot_m / w_tot, -1.0, 1.0) : knn_margin;
        qt.margin = static_cast<float>(std::clamp(0.5 * boot_margin + 0.5 * knn_margin, -1.0, 1.0));

        const int rf0 = static_cast<int>(qt.reg_fine);
        double w_riv_f = 0.0;
        int best_riv_f = -1;
        for (int c = 0; c < kf_cap; ++c) {
          if (c == rf0) continue;
          if (reg_w_f[c] > w_riv_f) {
            w_riv_f = reg_w_f[c];
            best_riv_f = c;
          }
        }
        if (best_riv_f >= 0) {
          qt.reg_rival_fine = static_cast<uint8_t>(best_riv_f);
        } else if (has_tr) {
          qt.reg_rival_fine = train_rival_fine[nn0];
        } else {
          qt.reg_rival_fine = qt.reg_fine;
        }

        out_topo[i] = qt;
        if (out_nbrs) (*out_nbrs)[i] = std::move(nbrs);
      }
    }
  }

  // Binary serialization helpers (templated on WriterT / ReaderT matching BinWriter / BufWriter)
  template <typename WriterT>
  void serialize_to(WriterT& w, bool include_margin = false) const {
    w.write_bool(active);
    if (!active) return;
    w.write_i32(n_rows);
    w.write_i32(k_coarse);
    w.write_i32(k_fine);
    w.write_f32(gini_threshold);
    w.write_f32(median_core);
    w.write_f32(median_mst_edge);
    w.write_f32(median_barrier);

    w.write_i32(space.d_cont);
    w.write_i32(space.c_nom);
    w.write_pod_vec(space.coords);
    w.write_pod_vec(space.nom_slots);
    w.write_pod_vec(space.nom_rho);
    w.write_pod_vec(space.nu_nom);

    w.write_i32(nn.k_nbrs);
    w.write_pod_vec(nn.adj_offsets);
    w.write_pod_vec(nn.adj_ids);
    w.write_pod_vec(nn.entry_seeds);

    w.write_pod_vec(rho);
    w.write_pod_vec(sigma);
    w.write_pod_vec(core_dist);
    w.write_pod_vec(regime_coarse);
    w.write_pod_vec(regime_fine);

    const bool has_lca = (consensus_mst.lca_log > 0 && !consensus_mst.merges.empty());
    w.write_bool(has_lca);
    if (has_lca) {
      const int n_m = static_cast<int>(consensus_mst.merges.size());
      w.write_i32(n_m);
      std::vector<int32_t> ml(n_m), mr(n_m), ms(n_m);
      std::vector<float> mw(n_m);
      for (int i = 0; i < n_m; ++i) {
        ml[i] = consensus_mst.merges[i].left;
        mr[i] = consensus_mst.merges[i].right;
        mw[i] = consensus_mst.merges[i].weight;
        ms[i] = consensus_mst.merges[i].size;
      }
      w.write_pod_vec(ml);
      w.write_pod_vec(mr);
      w.write_pod_vec(mw);
      w.write_pod_vec(ms);
    }
    if (include_margin) {
      w.write_pod_vec(train_margin);
      w.write_pod_vec(train_rival_fine);
    }
  }

  template <typename ReaderT>
  void deserialize_from(ReaderT& r, bool include_margin = false) {
    reset();
    active = r.read_bool();
    if (!active) return;
    n_rows = r.read_i32();
    k_coarse = r.read_i32();
    k_fine = r.read_i32();
    gini_threshold = r.read_f32();
    median_core = r.read_f32();
    median_mst_edge = r.read_f32();
    median_barrier = r.read_f32();

    space.n_rows = n_rows;
    space.d_cont = r.read_i32();
    space.c_nom = r.read_i32();
    r.read_pod_vec(space.coords);
    r.read_pod_vec(space.nom_slots);
    r.read_pod_vec(space.nom_rho);
    r.read_pod_vec(space.nu_nom);

    nn.n_rows = n_rows;
    nn.k_nbrs = r.read_i32();
    r.read_pod_vec(nn.adj_offsets);
    r.read_pod_vec(nn.adj_ids);
    r.read_pod_vec(nn.entry_seeds);

    r.read_pod_vec(rho);
    r.read_pod_vec(sigma);
    r.read_pod_vec(core_dist);
    r.read_pod_vec(regime_coarse);
    r.read_pod_vec(regime_fine);

    const bool has_lca = r.read_bool();
    if (has_lca) {
      int n_m = r.read_i32();
      std::vector<int32_t> ml, mr, ms;
      std::vector<float> mw;
      r.read_pod_vec(ml);
      r.read_pod_vec(mr);
      r.read_pod_vec(mw);
      r.read_pod_vec(ms);
      consensus_mst.n_nodes = n_rows;
      consensus_mst.gini_threshold = gini_threshold;
      consensus_mst.median_mst_edge = median_mst_edge;
      consensus_mst.merges.resize(n_m);
      for (int i = 0; i < n_m; ++i) {
        consensus_mst.merges[i] = GenieMST::MergeStep{ml[i], mr[i], mw[i], ms[i]};
      }
      consensus_mst.build_lca_table();
    }
    if (include_margin) {
      r.read_pod_vec(train_margin);
      r.read_pod_vec(train_rival_fine);
    }
  }
};

// Scalable cluster-aware entity/near-duplicate fold detector using DeterministicNNDescent + Genie-MST.
// Works for arbitrary N (removes the O(N^2) N<=3000 cap).
struct ClusterFoldDetectionResult {
  bool clustered = false;
  int clustered_rows = 0;
  int n_groups = 0;
  std::vector<int> fold_of;
};

inline ClusterFoldDetectionResult detect_entity_cluster_folds_scalable(
    const Eigen::MatrixXf& Z_col_major,
    const double* y_tr,
    TaskType task,
    int out_dim,
    int K_cv,
    uint64_t seed,
    const Eigen::MatrixXf* Z_val_col_major = nullptr) {
  ClusterFoldDetectionResult res;
  const int N = static_cast<int>(Z_col_major.rows());
  const int D = static_cast<int>(Z_col_major.cols());
  if (N < 40 || D < 2 || K_cv < 2 || !y_tr) {
    res.fold_of = math::make_stratified_folds(y_tr, task, N, K_cv, seed);
    return res;
  }

  // Scale coordinates by 1/sqrt(D) so squared distances are mean-per-dimension squared distances
  const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(D));
  Eigen::MatrixXf Z_scaled = Z_col_major * inv_sqrt_d;

  ManifoldSpace sp;
  sp.init_from_col_major(Z_scaled);

  // Estimate background median pairwise distance from deterministic 256-row subsample
  const int n_bg = std::min(N, 256);
  std::vector<int> bg_idx(n_bg);
  for (int i = 0; i < n_bg; ++i) bg_idx[i] = static_cast<int>((static_cast<int64_t>(i) * N) / n_bg);
  std::vector<float> bg_d2;
  bg_d2.reserve(static_cast<size_t>(n_bg) * static_cast<size_t>(n_bg - 1) / 2u);
  for (int a = 0; a < n_bg; ++a) {
    for (int b = a + 1; b < n_bg; ++b) {
      bg_d2.push_back(sp.dist_sq(bg_idx[a], bg_idx[b]));
    }
  }
  if (bg_d2.empty()) {
    res.fold_of = math::make_stratified_folds(y_tr, task, N, K_cv, seed);
    return res;
  }
  std::nth_element(bg_d2.begin(), bg_d2.begin() + bg_d2.size() / 2, bg_d2.end());
  const float med_pair = bg_d2[bg_d2.size() / 2];
  if (!std::isfinite(med_pair) || med_pair <= 1e-5f) {
    res.fold_of = math::make_stratified_folds(y_tr, task, N, K_cv, seed);
    return res;
  }

  // Build deterministic sparse k-NN graph (NN-Descent for N<=65536, 3-table LSH for N>65536)
  const int k_nn = std::min(16, N - 1);
  std::vector<int32_t> knn_ids;
  std::vector<float> knn_d2;
  if (N <= 65536) {
    DeterministicNNDescent nn;
    nn.build(sp, k_nn, seed ^ 0xA5A5A5A5ULL, 8, 0.003, 12, false);
    knn_ids = std::move(nn.knn_ids);
    knn_d2 = std::move(nn.knn_d2);
  } else {
    constexpr int kTables = 3;
    const int n_bits = std::clamp(static_cast<int>(std::ceil(std::log2(static_cast<double>(N) / 512.0))), 6, 12);
    const int n_buckets = 1 << n_bits;
    const int total_bits = kTables * n_bits;

    Eigen::MatrixXf R_lsh(D, total_bits);
    uint64_t rng_st = seed ^ 0x5F3759DFULL;
    auto next_u01 = [&]() noexcept -> double {
      rng_st += 0x9E3779B97F4A7C15ULL;
      return static_cast<double>((math::splitmix64(rng_st) >> 11) + 1ULL) * (1.0 / 9007199254740994.0);
    };
    for (int b = 0; b < total_bits; ++b) {
      float norm2 = 0.0f;
      for (int d = 0; d < D; ++d) {
        double u1 = next_u01(), u2 = next_u01();
        float g = static_cast<float>(std::sqrt(-2.0 * std::log(u1)) * std::cos(6.2831853071795864769 * u2));
        R_lsh(d, b) = g;
        norm2 += g * g;
      }
      float inv_n = (norm2 > 1e-12f) ? (1.0f / std::sqrt(norm2)) : 1.0f;
      R_lsh.col(b) *= inv_n;
    }

    Eigen::RowVectorXf z_mean = Eigen::RowVectorXf::Zero(D);
    for (int d = 0; d < D; ++d) {
      double s = 0.0;
      const float* col = Z_scaled.col(d).data();
      for (int i = 0; i < N; ++i) s += static_cast<double>(col[i]);
      z_mean(d) = static_cast<float>(s / static_cast<double>(N));
    }
    const Eigen::RowVectorXf mean_proj = z_mean * R_lsh;

    Eigen::MatrixXf Proj(N, total_bits);
    const int n_pblk = (N + 4095) / 4096;
    math::run_for_static(n_pblk, n_pblk >= 2, [&](int blk) {
      math::ensure_blas_threading_for_call(true);
      const int r0 = blk * 4096;
      const int rn = std::min(4096, N - r0);
      Proj.middleRows(r0, rn).noalias() = Z_scaled.middleRows(r0, rn) * R_lsh;
      Proj.middleRows(r0, rn).rowwise() -= mean_proj;
    });

    std::vector<float> row_sq(static_cast<size_t>(N), 0.0f);
    math::run_for_static(N, N >= 16384, [&](int i) {
      row_sq[static_cast<size_t>(i)] = Z_scaled.row(i).squaredNorm();
    });

    knn_ids.assign(static_cast<size_t>(N) * static_cast<size_t>(k_nn), -1);
    knn_d2.assign(static_cast<size_t>(N) * static_cast<size_t>(k_nn), std::numeric_limits<float>::infinity());

    auto insert_cand = [&](int32_t row_i, int32_t cand_j, float d2) noexcept {
      if (cand_j == row_i || !std::isfinite(d2)) return;
      const size_t base = static_cast<size_t>(row_i) * static_cast<size_t>(k_nn);
      const int last = k_nn - 1;
      const float worst_d2 = knn_d2[base + last];
      const int32_t worst_id = knn_ids[base + last];
      if (d2 > worst_d2 || (d2 == worst_d2 && worst_id >= 0 && cand_j >= worst_id)) return;
      for (int t = 0; t < k_nn; ++t) {
        if (knn_ids[base + t] == cand_j) {
          if (d2 < knn_d2[base + t]) {
            knn_d2[base + t] = d2;
            int p = t;
            while (p > 0 && (knn_d2[base + p] < knn_d2[base + p - 1] ||
                             (knn_d2[base + p] == knn_d2[base + p - 1] &&
                              knn_ids[base + p] < knn_ids[base + p - 1]))) {
              std::swap(knn_d2[base + p], knn_d2[base + p - 1]);
              std::swap(knn_ids[base + p], knn_ids[base + p - 1]);
              --p;
            }
          }
          return;
        }
      }
      int pos = last;
      while (pos > 0 && (d2 < knn_d2[base + pos - 1] ||
                         (d2 == knn_d2[base + pos - 1] &&
                          (knn_ids[base + pos - 1] < 0 || cand_j < knn_ids[base + pos - 1])))) {
        knn_d2[base + pos] = knn_d2[base + pos - 1];
        knn_ids[base + pos] = knn_ids[base + pos - 1];
        --pos;
      }
      knn_d2[base + pos] = d2;
      knn_ids[base + pos] = cand_j;
    };

    const float exact_thr = 0.05f * med_pair;
    std::vector<uint32_t> row_hash(static_cast<size_t>(N));
    std::vector<int32_t> bucket_counts(static_cast<size_t>(n_buckets));
    std::vector<int32_t> bucket_offs(static_cast<size_t>(n_buckets + 1));
    std::vector<int32_t> bucket_cursor(static_cast<size_t>(n_buckets));
    std::vector<int32_t> bucket_items(static_cast<size_t>(N));

    for (int tb = 0; tb < kTables; ++tb) {
      const int b0 = tb * n_bits;
      std::fill(bucket_counts.begin(), bucket_counts.end(), 0);
      for (int i = 0; i < N; ++i) {
        uint32_t h = 0u;
        for (int bit = 0; bit < n_bits; ++bit) {
          if (Proj(i, b0 + bit) >= 0.0f) h |= (1u << bit);
        }
        row_hash[static_cast<size_t>(i)] = h;
        bucket_counts[h]++;
      }
      bucket_offs[0] = 0;
      for (int b = 0; b < n_buckets; ++b) {
        bucket_offs[static_cast<size_t>(b + 1)] = bucket_offs[static_cast<size_t>(b)] + bucket_counts[static_cast<size_t>(b)];
        bucket_cursor[static_cast<size_t>(b)] = bucket_offs[static_cast<size_t>(b)];
      }
      for (int i = 0; i < N; ++i) {
        uint32_t h = row_hash[static_cast<size_t>(i)];
        bucket_items[static_cast<size_t>(bucket_cursor[h]++)] = i;
      }

      const int b1 = b0 + 1;
      math::run_blocks_dyn4(n_buckets, n_buckets >= 4, [&](int b) {
        math::ensure_blas_threading_for_call(true);
        int32_t* b_rows = bucket_items.data() + bucket_offs[static_cast<size_t>(b)];
        const int sz = bucket_offs[static_cast<size_t>(b + 1)] - bucket_offs[static_cast<size_t>(b)];
        if (sz < 2) return;
        if (sz > 768) {
          std::sort(b_rows, b_rows + sz, [&](int32_t a, int32_t c) noexcept {
            float ka = Proj(a, b0) + 0.6180339f * Proj(a, b1);
            float kc = Proj(c, b0) + 0.6180339f * Proj(c, b1);
            return (ka != kc) ? (ka < kc) : (a < c);
          });
        }
        Eigen::MatrixXf Z_blk;
        Eigen::MatrixXf G;
        std::vector<float> blk_sq;
        for (int w0 = 0; w0 < sz; w0 += 512) {
          const int wn = std::min(768, sz - w0);
          if (w0 > 0 && wn <= 256) break;
          Z_blk.resize(wn, D);
          blk_sq.resize(static_cast<size_t>(wn));
          for (int a = 0; a < wn; ++a) {
            const int32_t r = b_rows[w0 + a];
            Z_blk.row(a) = Z_scaled.row(r);
            blk_sq[static_cast<size_t>(a)] = row_sq[static_cast<size_t>(r)];
          }
          G.resize(wn, wn);
          G.noalias() = Z_blk * Z_blk.transpose();
          for (int a = 0; a < wn; ++a) {
            const int32_t ra = b_rows[w0 + a];
            const float sq_a = blk_sq[static_cast<size_t>(a)];
            for (int c = 0; c < wn; ++c) {
              if (a == c) continue;
              const int32_t rc = b_rows[w0 + c];
              float d2 = std::max(0.0f, sq_a + blk_sq[static_cast<size_t>(c)] - 2.0f * G(a, c));
              if (d2 < exact_thr) d2 = sp.dist_sq(ra, rc);
              insert_cand(ra, rc, d2);
            }
          }
        }
      });
    }
  }

  double y_sd = 1.0;
  double base_agree = 0.28;
  if (task == TaskType::Regression) {
    double ys = 0.0, yss = 0.0;
    for (int i = 0; i < N; ++i) { ys += y_tr[i]; yss += y_tr[i] * y_tr[i]; }
    double ym = ys / static_cast<double>(N);
    double yv = std::max(0.0, (yss / static_cast<double>(N)) - ym * ym);
    y_sd = (yv > 1e-12) ? std::sqrt(yv) : 1.0;
  } else if (task == TaskType::Binary) {
    int pos = 0;
    for (int i = 0; i < N; ++i) if (y_tr[i] > 0.5) ++pos;
    double p = static_cast<double>(pos) / static_cast<double>(N);
    base_agree = p * p + (1.0 - p) * (1.0 - p);
  } else {
    const int nc = std::max(2, out_dim);
    std::vector<int> cnt(nc, 0);
    for (int i = 0; i < N; ++i) cnt[std::clamp(static_cast<int>(std::llround(y_tr[i])), 0, nc - 1)]++;
    base_agree = 0.0;
    for (int c = 0; c < nc; ++c) {
      double pc = static_cast<double>(cnt[c]) / static_cast<double>(N);
      base_agree += pc * pc;
    }
  }
  auto same_y = [&](int i, int j) noexcept -> bool {
    if (task == TaskType::Regression) return std::abs(y_tr[i] - y_tr[j]) < 0.35 * y_sd;
    if (task == TaskType::Binary) return (y_tr[i] > 0.5) == (y_tr[j] > 0.5);
    return std::llround(y_tr[i]) == std::llround(y_tr[j]);
  };

  // Dimension- and N-aware near-duplicate thresholds: in low D, dense IID clouds have
  // E[d_1^2 / med_pair] ~ (k_nn / N)^(2/D), so fixed 0.05*med_pair falsely groups IID data.
  const float dim_scale = std::pow(static_cast<float>(k_nn) / static_cast<float>(std::max(k_nn + 1, N)),
                                   2.0f / static_cast<float>(std::max(4, D)));
  const float thr_close = std::min(0.01f, 0.025f * dim_scale) * med_pair;
  const float thr_diam = 2.0f * thr_close;
  const float iid_ratio_1_k = std::pow(1.0f / static_cast<float>(std::max(2, k_nn)),
                                       2.0f / static_cast<float>(std::max(2, D)));
  const float gap_ratio_thr = std::min(0.15f, 0.30f * iid_ratio_1_k);

  int n_close = 0, n_close_agree = 0, n_gap = 0;
  for (int i = 0; i < N; ++i) {
    const size_t base = static_cast<size_t>(i) * static_cast<size_t>(k_nn);
    int32_t j = knn_ids[base];
    float d2 = knn_d2[base];
    float d2_far = knn_d2[base + static_cast<size_t>(k_nn - 1)];
    if (j >= 0 && d2 < thr_close) {
      ++n_close;
      if (same_y(i, j)) ++n_close_agree;
      // Require either ultra-tight near-duplicate distance or a sharp replicate gap vs IID null (1/k)^(2/D)
      if (d2 < 0.002f * med_pair || (d2_far > 1e-6f && d2 < gap_ratio_thr * d2_far)) ++n_gap;
    }
  }
  const double frac_close = static_cast<double>(n_close) / static_cast<double>(N);
  const double agree_close = (n_close > 0) ? (static_cast<double>(n_close_agree) / static_cast<double>(n_close)) : 0.0;
  const double gap_frac = (n_close > 0) ? (static_cast<double>(n_gap) / static_cast<double>(n_close)) : 0.0;
  const double min_agree = (task == TaskType::Multiclass) ? 0.94 : 0.92;
  if (frac_close < 0.25 || agree_close < std::max(min_agree, base_agree + 0.20) || gap_frac < 0.50) {
    res.fold_of = math::make_stratified_folds(y_tr, task, N, K_cv, seed);
    return res;
  }

  // If an external validation split is available, verify it is entity-disjoint from Train
  // rather than an IID draw from the same distribution (avoids artificial OOB pessimism).
  if (Z_val_col_major && Z_val_col_major->rows() >= 16 && Z_val_col_major->cols() == D) {
    const int n_val_r = static_cast<int>(Z_val_col_major->rows());
    const int n_vq = std::min(n_val_r, 512);
    std::vector<uint8_t> val_is_close(static_cast<size_t>(n_vq), 0);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (static_cast<int64_t>(n_vq) * N >= 65536)
#endif
    for (int q = 0; q < n_vq; ++q) {
      const int vi = static_cast<int>((static_cast<int64_t>(q) * n_val_r) / n_vq);
      float qx[32];
      std::vector<float> qx_dyn;
      float* qp = qx;
      if (D > 32) {
        qx_dyn.resize(static_cast<size_t>(D));
        qp = qx_dyn.data();
      }
      for (int c = 0; c < D; ++c) {
        float v = (*Z_val_col_major)(vi, c) * inv_sqrt_d;
        qp[c] = std::isfinite(v) ? v : 0.0f;
      }
      bool hit_close = false;
      for (int i = 0; i < N; ++i) {
        if (sp.dist_sq_to_query(i, qp, nullptr, nullptr) < thr_close) {
          hit_close = true;
          break;
        }
      }
      val_is_close[static_cast<size_t>(q)] = hit_close ? 1 : 0;
    }
    int n_val_close = 0;
    for (uint8_t f : val_is_close) n_val_close += static_cast<int>(f);
    const double frac_val_close = static_cast<double>(n_val_close) / static_cast<double>(n_vq);
    if (frac_val_close >= 0.50 * frac_close) {
      res.fold_of = math::make_stratified_folds(y_tr, task, N, K_cv, seed);
      return res;
    }
  }

  // Collect sparse close same-y edges from the k-NN graph
  struct PairEdge { float d; int32_t u; int32_t v; };
  std::vector<PairEdge> edges;
  edges.reserve(static_cast<size_t>(N) * 4u);
  for (int i = 0; i < N; ++i) {
    const size_t base = static_cast<size_t>(i) * static_cast<size_t>(k_nn);
    for (int t = 0; t < k_nn; ++t) {
      int32_t j = knn_ids[base + static_cast<size_t>(t)];
      float d2 = knn_d2[base + static_cast<size_t>(t)];
      if (j < 0 || d2 >= thr_close) break; // sorted ascending!
      if (i < j && same_y(i, j)) edges.push_back(PairEdge{d2, i, j});
      else if (j < i && same_y(i, j)) edges.push_back(PairEdge{d2, j, i});
    }
  }
  std::sort(edges.begin(), edges.end(), [](const PairEdge& a, const PairEdge& b) noexcept {
    if (a.d != b.d) return a.d < b.d;
    if (a.u != b.u) return a.u < b.u;
    return a.v < b.v;
  });

  // Diameter-checked (rep-checked for large groups) Kruskal grouping
  const int max_gsz = std::clamp(N / (10 * K_cv), 4, (N > 65536) ? 64 : 32);
  std::vector<int32_t> uf(N);
  std::iota(uf.begin(), uf.end(), 0);
  std::vector<std::vector<int32_t>> members(N);
  for (int i = 0; i < N; ++i) members[i].push_back(i);
  auto find_rt = [&](int32_t x) {
    while (uf[x] != x) { uf[x] = uf[uf[x]]; x = uf[x]; }
    return x;
  };
  for (const auto& e : edges) {
    int32_t ru = find_rt(e.u), rv = find_rt(e.v);
    if (ru == rv) continue;
    if (static_cast<int>(members[ru].size() + members[rv].size()) > max_gsz) continue;
    // Check diameter against exact pairs (or up to 16 deterministic reps per component)
    bool ok = true;
    const int su = static_cast<int>(members[ru].size());
    const int sv = static_cast<int>(members[rv].size());
    const int step_u = (su > 16) ? (su / 16) : 1;
    const int step_v = (sv > 16) ? (sv / 16) : 1;
    for (int ia = 0; ia < su && ok; ia += step_u) {
      for (int ib = 0; ib < sv; ib += step_v) {
        if (sp.dist_sq(members[ru][ia], members[rv][ib]) >= thr_diam) { ok = false; break; }
      }
    }
    if (!ok) continue;
    if (members[ru].size() < members[rv].size()) std::swap(ru, rv);
    uf[rv] = ru;
    members[ru].insert(members[ru].end(), members[rv].begin(), members[rv].end());
    members[rv].clear();
  }

  std::vector<std::vector<int32_t>> comp_rows;
  comp_rows.reserve(N);
  int n_in_dup = 0;
  for (int i = 0; i < N; ++i) {
    if (uf[i] != i || members[i].empty()) continue;
    if (members[i].size() >= 2u) n_in_dup += static_cast<int>(members[i].size());
    std::sort(members[i].begin(), members[i].end());
    comp_rows.push_back(std::move(members[i]));
  }
  const int n_comp = static_cast<int>(comp_rows.size());
  if (n_in_dup < static_cast<int>(std::ceil(0.20 * N)) || n_comp < 2 * K_cv) {
    res.fold_of = math::make_stratified_folds(y_tr, task, N, K_cv, seed);
    return res;
  }

  struct CompInfo {
    int cid = 0;
    int bucket = 0;
    int size = 0;
    int min_row = 0;
    double reg_mean = 0.0;
  };
  std::vector<CompInfo> comps(n_comp);
  for (int c = 0; c < n_comp; ++c) {
    comps[c].cid = c;
    comps[c].size = static_cast<int>(comp_rows[c].size());
    comps[c].min_row = comp_rows[c][0];
    if (task == TaskType::Regression) {
      double s = 0.0;
      for (int r : comp_rows[c]) s += y_tr[r];
      comps[c].reg_mean = s / static_cast<double>(comps[c].size);
    } else if (task == TaskType::Binary) {
      int pos = 0;
      for (int r : comp_rows[c]) if (y_tr[r] > 0.5) ++pos;
      comps[c].bucket = (2 * pos >= comps[c].size) ? 1 : 0;
    } else {
      const int nc = std::max(2, out_dim);
      std::vector<int> cnt(nc, 0);
      for (int r : comp_rows[c]) cnt[std::clamp(static_cast<int>(std::llround(y_tr[r])), 0, nc - 1)]++;
      comps[c].bucket = static_cast<int>(std::max_element(cnt.begin(), cnt.end()) - cnt.begin());
    }
  }
  if (task == TaskType::Regression) {
    std::vector<int> rord(n_comp);
    std::iota(rord.begin(), rord.end(), 0);
    std::sort(rord.begin(), rord.end(), [&](int a, int b) noexcept {
      if (comps[a].reg_mean != comps[b].reg_mean) return comps[a].reg_mean < comps[b].reg_mean;
      return comps[a].min_row < comps[b].min_row;
    });
    const int n_bkt = std::min(10, std::max(2, n_comp / K_cv));
    for (int pos = 0; pos < n_comp; ++pos) {
      comps[rord[pos]].bucket = std::min(n_bkt - 1, static_cast<int>((static_cast<int64_t>(pos) * n_bkt) / n_comp));
    }
  }

  std::sort(comps.begin(), comps.end(), [&](const CompInfo& a, const CompInfo& b) noexcept {
    if (a.bucket != b.bucket) return a.bucket < b.bucket;
    if (a.size != b.size) return a.size > b.size;
    uint64_t ha = math::splitmix64(seed ^ static_cast<uint64_t>(a.min_row + 1));
    uint64_t hb = math::splitmix64(seed ^ static_cast<uint64_t>(b.min_row + 1));
    return (ha != hb) ? (ha < hb) : (a.min_row < b.min_row);
  });

  int max_bkt = 0;
  for (const auto& c : comps) max_bkt = std::max(max_bkt, c.bucket);
  std::vector<int> fold_tot(K_cv, 0);
  std::vector<std::vector<int>> fold_bkt(K_cv, std::vector<int>(max_bkt + 1, 0));
  res.fold_of.assign(N, 0);
  for (const auto& c : comps) {
    int best_f = 0;
    for (int f = 1; f < K_cv; ++f) {
      if (fold_bkt[f][c.bucket] < fold_bkt[best_f][c.bucket] ||
          (fold_bkt[f][c.bucket] == fold_bkt[best_f][c.bucket] && fold_tot[f] < fold_tot[best_f])) {
        best_f = f;
      }
    }
    fold_tot[best_f] += c.size;
    fold_bkt[best_f][c.bucket] += c.size;
    for (int r : comp_rows[c.cid]) res.fold_of[r] = best_f;
  }
  res.clustered = true;
  res.clustered_rows = n_in_dup;
  res.n_groups = n_comp;
  return res;
}

// Deterministic fold- & target-stratified support subsampler for unbounded-N manifold indexing.
// Guarantees proportional coverage across (fold, class/quantile) buckets, preserves rare minority
// strata, and is bitwise identical across any thread count.
inline std::vector<int> make_stratified_support_indices(
    int N,
    int max_support,
    const std::vector<int>& fold_of,
    int K_cv,
    const double* y,
    TaskType task,
    int out_dim,
    uint64_t seed) {
  std::vector<int> out;
  if (N <= 0 || max_support <= 0) return out;
  if (N <= max_support) {
    out.resize(N);
    std::iota(out.begin(), out.end(), 0);
    return out;
  }

  const int K_eff = std::max(1, K_cv);
  const bool has_folds = (static_cast<int>(fold_of.size()) == N);

  int n_strata = 1;
  std::vector<int> stratum(N, 0);
  if (y != nullptr) {
    if (task == TaskType::Binary) {
      n_strata = 2;
      for (int i = 0; i < N; ++i) stratum[i] = (y[i] > 0.5) ? 1 : 0;
    } else if (task == TaskType::Multiclass) {
      n_strata = std::clamp(out_dim, 2, 64);
      for (int i = 0; i < N; ++i) {
        int c = std::max(0, static_cast<int>(std::llround(y[i])));
        stratum[i] = (out_dim <= 64) ? std::min(c, n_strata - 1) : (c % n_strata);
      }
    } else {
      n_strata = 16;
      std::vector<int> ord(N);
      std::iota(ord.begin(), ord.end(), 0);
      std::sort(ord.begin(), ord.end(), [&](int a, int b) {
        double ya = std::isfinite(y[a]) ? y[a] : 0.0;
        double yb = std::isfinite(y[b]) ? y[b] : 0.0;
        return (ya != yb) ? (ya < yb) : (a < b);
      });
      for (int r = 0; r < N; ++r) {
        stratum[ord[r]] = static_cast<int>((static_cast<int64_t>(r) * n_strata) / N);
      }
    }
  }

  const int n_bkt = K_eff * n_strata;
  std::vector<std::vector<int>> buckets(n_bkt);
  for (int i = 0; i < N; ++i) {
    int f = (has_folds && fold_of[i] >= 0 && fold_of[i] < K_eff) ? fold_of[i] : 0;
    buckets[f * n_strata + stratum[i]].push_back(i);
  }

  int n_nonempty = 0;
  for (int b = 0; b < n_bkt; ++b) {
    if (!buckets[b].empty()) ++n_nonempty;
  }

  const double scale = static_cast<double>(max_support) / static_cast<double>(N);
  std::vector<int> quota(n_bkt, 0);
  std::vector<double> exact_q(n_bkt, 0.0);
  int q_sum = 0;
  const bool ensure_one = (max_support >= n_nonempty);
  for (int b = 0; b < n_bkt; ++b) {
    const int sz = static_cast<int>(buckets[b].size());
    if (sz == 0) continue;
    exact_q[b] = static_cast<double>(sz) * scale;
    int q = static_cast<int>(std::floor(exact_q[b]));
    if (ensure_one && q == 0) q = 1;
    q = std::min(sz, q);
    quota[b] = q;
    q_sum += q;
  }

  if (q_sum < max_support) {
    std::vector<int> order;
    order.reserve(n_bkt);
    for (int b = 0; b < n_bkt; ++b) {
      if (quota[b] < static_cast<int>(buckets[b].size())) order.push_back(b);
    }
    std::sort(order.begin(), order.end(), [&](int a, int b) {
      double fa = exact_q[a] - static_cast<double>(quota[a]);
      double fb = exact_q[b] - static_cast<double>(quota[b]);
      return (fa != fb) ? (fa > fb) : (a < b);
    });
    for (int b : order) {
      if (q_sum >= max_support) break;
      ++quota[b];
      ++q_sum;
    }
    // Second pass if rounding left any remainder
    for (int b = 0; b < n_bkt && q_sum < max_support; ++b) {
      int avail = static_cast<int>(buckets[b].size()) - quota[b];
      if (avail > 0) {
        int add = std::min(avail, max_support - q_sum);
        quota[b] += add;
        q_sum += add;
      }
    }
  } else if (q_sum > max_support) {
    std::vector<int> order;
    order.reserve(n_bkt);
    for (int b = 0; b < n_bkt; ++b) {
      if (quota[b] > 1) order.push_back(b);
    }
    std::sort(order.begin(), order.end(), [&](int a, int b) {
      double fa = exact_q[a] - static_cast<double>(quota[a]);
      double fb = exact_q[b] - static_cast<double>(quota[b]);
      return (fa != fb) ? (fa < fb) : (a < b);
    });
    for (int b : order) {
      if (q_sum <= max_support) break;
      --quota[b];
      --q_sum;
    }
    for (int b = 0; b < n_bkt && q_sum > max_support; ++b) {
      if (quota[b] > 1) {
        int sub = std::min(quota[b] - 1, q_sum - max_support);
        quota[b] -= sub;
        q_sum -= sub;
      }
    }
  }

  out.reserve(max_support);
  for (int b = 0; b < n_bkt; ++b) {
    const int q = quota[b];
    if (q <= 0) continue;
    auto& rows = buckets[b];
    const int sz = static_cast<int>(rows.size());
    if (q >= sz) {
      out.insert(out.end(), rows.begin(), rows.end());
    } else {
      std::vector<std::pair<uint64_t, int>> keyed(sz);
      for (int j = 0; j < sz; ++j) {
        int r = rows[j];
        keyed[j] = {math::splitmix64(seed ^ (static_cast<uint64_t>(r + 1) * 0x9e3779b97f4a7c15ULL)), r};
      }
      std::nth_element(keyed.begin(), keyed.begin() + q, keyed.end(),
                       [](const auto& a, const auto& b) {
                         return (a.first != b.first) ? (a.first < b.first) : (a.second < b.second);
                       });
      for (int j = 0; j < q; ++j) out.push_back(keyed[j].second);
    }
  }

  std::sort(out.begin(), out.end());
  return out;
}

} // namespace manifold

} // namespace tabweave

#endif // TABWEAVE_MANIFOLD_GRAPH_HPP
