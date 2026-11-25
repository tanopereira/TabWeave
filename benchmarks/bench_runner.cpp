#include "tabweave/c_api.h"
#include "tabweave/tabweave_model.hpp"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace {

struct CsvTable {
  int n_rows = 0;
  int n_feat = 0;
  std::vector<double> X_row_major;
  std::vector<double> y;
  std::vector<int> fold;
};

CsvTable load_prepared_csv(const std::string& path) {
  std::ifstream in(path);
  if (!in) {
    std::fprintf(stderr, "Cannot open CSV: %s\n", path.c_str());
    std::exit(1);
  }
  std::string line;
  if (!std::getline(in, line)) {
    std::fprintf(stderr, "Empty CSV: %s\n", path.c_str());
    std::exit(1);
  }
  int ncols = 1;
  for (char c : line) {
    if (c == ',') ncols++;
  }
  CsvTable tbl;
  tbl.n_feat = ncols - 2;
  if (tbl.n_feat <= 0) {
    std::fprintf(stderr, "Invalid columns in CSV: %s\n", path.c_str());
    std::exit(1);
  }

  while (std::getline(in, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line.empty()) continue;
    std::stringstream ss(line);
    std::string tok;
    int col = 0;
    while (std::getline(ss, tok, ',')) {
      if (col >= ncols) {
        std::fprintf(stderr, "Too many columns at row %d in CSV: %s\n", tbl.n_rows + 1, path.c_str());
        std::exit(1);
      }
      double val = std::numeric_limits<double>::quiet_NaN();
      if (!tok.empty() && tok != "NA" && tok != "NaN" && tok != "nan") {
        const char* p = tok.c_str();
        char* endp = nullptr;
        val = std::strtod(p, &endp);
        if (endp == p || *endp != '\0') {
          std::fprintf(stderr, "Invalid numeric token '%s' at row %d col %d in CSV: %s\n",
                       tok.c_str(), tbl.n_rows + 1, col + 1, path.c_str());
          std::exit(1);
        }
      }
      if (col < tbl.n_feat) {
        tbl.X_row_major.push_back(val);
      } else if (col == tbl.n_feat) {
        if (!std::isfinite(val)) {
          std::fprintf(stderr, "Non-finite target at row %d in CSV: %s\n", tbl.n_rows + 1, path.c_str());
          std::exit(1);
        }
        tbl.y.push_back(val);
      } else if (col == tbl.n_feat + 1) {
        if (!std::isfinite(val)) {
          std::fprintf(stderr, "Non-finite fold id at row %d in CSV: %s\n", tbl.n_rows + 1, path.c_str());
          std::exit(1);
        }
        int f_val = static_cast<int>(std::llround(val));
        if (f_val < 1) {
          std::fprintf(stderr, "Invalid fold id %d (< 1) at row %d in CSV: %s\n", f_val, tbl.n_rows + 1, path.c_str());
          std::exit(1);
        }
        tbl.fold.push_back(f_val);
      }
      col++;
    }
    if (!line.empty() && line.back() == ',') col++;
    if (col != ncols) {
      std::fprintf(stderr, "Column count mismatch (%d vs %d) at row %d in CSV: %s\n",
                   col, ncols, tbl.n_rows + 1, path.c_str());
      std::exit(1);
    }
    tbl.n_rows++;
  }
  if (tbl.n_rows <= 0) {
    std::fprintf(stderr, "CSV has no data rows: %s\n", path.c_str());
    std::exit(1);
  }
  return tbl;
}

} // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::printf("Usage: %s <csv_path> <task:0=reg,1=bin,2=mc> [num_classes=1] [threads=4]\n", argv[0]);
    return 0;
  }
  std::string csv_path = argv[1];
  int task_int = std::atoi(argv[2]);
  if (task_int < 0 || task_int > 2) {
    std::fprintf(stderr, "Invalid task %d (expected 0=reg, 1=bin, 2=mc)\n", task_int);
    return 1;
  }
  int n_classes = (argc >= 4) ? std::atoi(argv[3]) : 1;
  if (task_int == 2 && n_classes < 2) {
    std::fprintf(stderr, "Invalid num_classes %d for multiclass task (must be >= 2)\n", n_classes);
    return 1;
  }
  int n_threads = (argc >= 5) ? std::atoi(argv[4]) : 4;
  if (n_threads < 1) {
    std::fprintf(stderr, "Invalid n_threads %d (must be >= 1)\n", n_threads);
    return 1;
  }
  tabweave::TaskType task = (task_int == 1) ? tabweave::TaskType::Binary
                            : ((task_int == 2) ? tabweave::TaskType::Multiclass : tabweave::TaskType::Regression);

  CsvTable tbl = load_prepared_csv(csv_path);
  int max_fold = 0;
  for (int f : tbl.fold) max_fold = std::max(max_fold, f);
  int n_folds = max_fold;
  if (n_folds < 2) {
    std::fprintf(stderr, "Need at least 2 CV folds (found max_fold=%d)\n", n_folds);
    return 1;
  }
  int out_dim = (task == tabweave::TaskType::Multiclass) ? n_classes : 1;

  for (int st = 1; st <= 5; ++st) {
    std::vector<double> oof_preds(static_cast<size_t>(tbl.n_rows) * out_dim, 0.0);
    auto t0 = std::chrono::steady_clock::now();

    for (int f = 1; f <= n_folds; ++f) {
      std::vector<int> tr_idx, te_idx;
      for (int i = 0; i < tbl.n_rows; ++i) {
        if (tbl.fold[i] == f) te_idx.push_back(i);
        else tr_idx.push_back(i);
      }
      int n_tr = static_cast<int>(tr_idx.size());
      int n_te = static_cast<int>(te_idx.size());
      if (n_tr <= 0 || n_te <= 0) {
        std::fprintf(stderr, "Fold %d has empty split (n_tr=%d, n_te=%d)\n", f, n_tr, n_te);
        return 1;
      }
      int D = tbl.n_feat;

      std::vector<double> X_tr(static_cast<size_t>(n_tr) * D), y_tr(n_tr);
      std::vector<double> X_te(static_cast<size_t>(n_te) * D);
      for (int i = 0; i < n_tr; ++i) {
        int r = tr_idx[i];
        y_tr[i] = tbl.y[r];
        for (int j = 0; j < D; ++j) {
          X_tr[static_cast<size_t>(j) * n_tr + i] = tbl.X_row_major[static_cast<size_t>(r) * D + j];
        }
      }
      for (int i = 0; i < n_te; ++i) {
        int r = te_idx[i];
        for (int j = 0; j < D; ++j) {
          X_te[static_cast<size_t>(j) * n_te + i] = tbl.X_row_major[static_cast<size_t>(r) * D + j];
        }
      }

      std::vector<double> p_te(static_cast<size_t>(n_te) * out_dim);
      int rc = tabweave_fit_predict(X_tr.data(), y_tr.data(), n_tr, D,
                                    X_te.data(), n_te, task_int, st, n_classes,
                                    n_threads, 42 + f, p_te.data());
      if (rc != 0) {
        std::fprintf(stderr, "tabweave_fit_predict failed (rc=%d, stage=%d, fold=%d)\n", rc, st, f);
        return 1;
      }

      for (int i = 0; i < n_te; ++i) {
        int r = te_idx[i];
        for (int c = 0; c < out_dim; ++c) {
          oof_preds[static_cast<size_t>(c) * tbl.n_rows + r] = p_te[static_cast<size_t>(c) * n_te + i];
        }
      }
    }

    auto t1 = std::chrono::steady_clock::now();
    double sec = std::chrono::duration<double>(t1 - t0).count();

    if (task == tabweave::TaskType::Regression) {
      double rmse = tabweave::math::compute_rmse(tbl.n_rows, tbl.y.data(), oof_preds.data());
      double r2 = tabweave::math::compute_r2(tbl.n_rows, tbl.y.data(), oof_preds.data());
      std::printf("v0.%d | RMSE=%.5f | R2=%.5f | %.3fs\n", st, rmse, r2, sec);
    } else if (task == tabweave::TaskType::Binary) {
      double ll = tabweave::math::compute_logloss(tbl.n_rows, tbl.y.data(), oof_preds.data());
      double auc = tabweave::math::compute_roc_auc(tbl.n_rows, tbl.y.data(), oof_preds.data());
      std::printf("v0.%d | LogLoss=%.5f | AUC=%.5f | %.3fs\n", st, ll, auc, sec);
    } else {
      double ll = tabweave::math::compute_multiclass_logloss(tbl.n_rows, n_classes, tbl.y.data(), oof_preds.data());
      double acc = tabweave::math::compute_accuracy(tbl.n_rows, n_classes, tbl.y.data(), oof_preds.data());
      std::printf("v0.%d | MultiLogLoss=%.5f | Acc=%.5f | %.3fs\n", st, ll, acc, sec);
    }
  }
  return 0;
}
