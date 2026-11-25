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
    if (line.empty()) continue;
    std::stringstream ss(line);
    std::string tok;
    int col = 0;
    while (std::getline(ss, tok, ',')) {
      double val = std::numeric_limits<double>::quiet_NaN();
      if (!tok.empty() && tok != "NA" && tok != "NaN" && tok != "nan") {
        val = std::strtod(tok.c_str(), nullptr);
      }
      if (col < tbl.n_feat) {
        tbl.X_row_major.push_back(val);
      } else if (col == tbl.n_feat) {
        tbl.y.push_back(val);
      } else if (col == tbl.n_feat + 1) {
        tbl.fold.push_back(static_cast<int>(std::llround(val)));
      }
      col++;
    }
    tbl.n_rows++;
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
  int n_classes = (argc >= 4) ? std::atoi(argv[3]) : 1;
  int n_threads = (argc >= 5) ? std::atoi(argv[4]) : 4;
  tabweave::TaskType task = (task_int == 1) ? tabweave::TaskType::Binary
                            : ((task_int == 2) ? tabweave::TaskType::Multiclass : tabweave::TaskType::Regression);

  CsvTable tbl = load_prepared_csv(csv_path);
  int max_fold = 0;
  for (int f : tbl.fold) max_fold = std::max(max_fold, f);
  int n_folds = max_fold;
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
      tabweave_fit_predict(X_tr.data(), y_tr.data(), n_tr, D,
                           X_te.data(), n_te, task_int, st, n_classes,
                           n_threads, 42 + f, p_te.data());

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
