"""Python ctypes bindings for TabWeave (supports NumPy arrays and pure Python lists)."""

from __future__ import annotations

import ctypes
import math
import os
import random
import sys
from pathlib import Path
from typing import Any, List, Optional, Tuple

try:
    import numpy as np  # type: ignore

    _HAS_NUMPY = True
except ImportError:
    np = None  # type: ignore
    _HAS_NUMPY = False


def _find_library() -> str:
    env_lib = os.environ.get("TABWEAVE_LIB_PATH")
    if env_lib:
        p = Path(env_lib)
        if p.exists():
            return str(p)
        raise FileNotFoundError(f"TABWEAVE_LIB_PATH does not exist: {env_lib}")
    here = Path(__file__).resolve()
    root = here.parents[2]
    bdir = root / "build"
    if sys.platform == "darwin":
        names = ["libtabweave.dylib", "libtabweave.so"]
    elif sys.platform.startswith("win"):
        names = ["tabweave.dll", "libtabweave.dll"]
    else:
        names = ["libtabweave.so", "libtabweave.dylib"]
    candidates = [bdir / n for n in names]
    if sys.platform.startswith("win"):
        candidates.append(bdir / "Release" / "tabweave.dll")
    for p in candidates:
        if p.exists():
            return str(p)
    raise FileNotFoundError(
        f"Cannot locate libtabweave shared library. Looked in: {[str(c) for c in candidates]}"
    )


class _TabWeaveLib:
    def __init__(self, lib_path: Optional[str] = None) -> None:
        path = lib_path or _find_library()
        self.lib = ctypes.CDLL(path)

        c_double_p = ctypes.POINTER(ctypes.c_double)

        self.lib.tabweave_create.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ]
        self.lib.tabweave_create.restype = ctypes.c_void_p

        self.lib.tabweave_set_params.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_int,
            ctypes.c_double,
            ctypes.c_double,
        ]
        self.lib.tabweave_set_params.restype = ctypes.c_int

        self.lib.tabweave_set_tree_options.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_double,
        ]
        self.lib.tabweave_set_tree_options.restype = ctypes.c_int

        self.lib.tabweave_set_metric.argtypes = [ctypes.c_void_p, ctypes.c_int]
        self.lib.tabweave_set_metric.restype = ctypes.c_int

        self.lib.tabweave_set_verbose.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        self.lib.tabweave_set_verbose.restype = ctypes.c_int

        self.lib.tabweave_set_threads.argtypes = [ctypes.c_void_p, ctypes.c_int]
        self.lib.tabweave_set_threads.restype = ctypes.c_int

        self.lib.tabweave_destroy.argtypes = [ctypes.c_void_p]
        self.lib.tabweave_destroy.restype = None

        self.lib.tabweave_fit.argtypes = [
            ctypes.c_void_p,
            c_double_p,
            c_double_p,
            ctypes.c_int,
            ctypes.c_int,
        ]
        self.lib.tabweave_fit.restype = ctypes.c_int

        self.lib.tabweave_predict.argtypes = [
            ctypes.c_void_p,
            c_double_p,
            ctypes.c_int,
            ctypes.c_int,
            c_double_p,
        ]
        self.lib.tabweave_predict.restype = ctypes.c_int

        self.lib.tabweave_out_dim.argtypes = [ctypes.c_void_p]
        self.lib.tabweave_out_dim.restype = ctypes.c_int

        self.lib.tabweave_importances.argtypes = [
            ctypes.c_void_p,
            c_double_p,
            ctypes.c_int,
        ]
        self.lib.tabweave_importances.restype = ctypes.c_int

        self.lib.tabweave_temp_scale.argtypes = [ctypes.c_void_p]
        self.lib.tabweave_temp_scale.restype = ctypes.c_double

        self.lib.tabweave_fit_predict.argtypes = [
            c_double_p,
            c_double_p,
            ctypes.c_int,
            ctypes.c_int,
            c_double_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            c_double_p,
        ]
        self.lib.tabweave_fit_predict.restype = ctypes.c_int


_LIB_SINGLETON: Optional[_TabWeaveLib] = None


def _get_lib() -> _TabWeaveLib:
    global _LIB_SINGLETON
    if _LIB_SINGLETON is None:
        _LIB_SINGLETON = _TabWeaveLib()
    return _LIB_SINGLETON


def _to_col_major_buffer(X) -> Tuple[ctypes.Array, int, int, Optional[object]]:
    if _HAS_NUMPY and (isinstance(X, np.ndarray) or hasattr(X, "to_numpy") or hasattr(X, "__array__")):
        raw_arr = X.to_numpy() if hasattr(X, "to_numpy") else np.asarray(X)
        arr = np.asfortranarray(raw_arr, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError("X must be 2-dimensional")
        n_rows, n_cols = arr.shape
        if n_rows <= 0 or n_cols <= 0:
            raise ValueError("X must have positive rows and columns")
        ptr = arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        return ptr, int(n_rows), int(n_cols), arr

    rows = [list(r) for r in X]
    n_rows = len(rows)
    if n_rows == 0:
        raise ValueError("X must not be empty")
    n_cols = len(rows[0])
    if n_cols == 0:
        raise ValueError("X must have positive columns")
    buf = (ctypes.c_double * (n_rows * n_cols))()
    for i, row in enumerate(rows):
        if len(row) != n_cols:
            raise ValueError(f"Inconsistent row length at row {i}: expected {n_cols}, got {len(row)}")
    for j in range(n_cols):
        offset = j * n_rows
        for i in range(n_rows):
            v = rows[i][j]
            buf[offset + i] = float("nan") if v is None else float(v)
    return buf, n_rows, n_cols, buf


def _to_double_vec(y) -> Tuple[ctypes.Array, int, Optional[object]]:
    if _HAS_NUMPY and (isinstance(y, np.ndarray) or hasattr(y, "to_numpy") or hasattr(y, "__array__")):
        arr = np.asarray(y, dtype=np.float64)
        if arr.ndim == 2 and arr.shape[1] == 1:
            arr = arr[:, 0]
        elif arr.ndim != 1:
            raise ValueError("y must be 1-dimensional (or shape (n, 1))")
        arr = np.ascontiguousarray(arr, dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            raise ValueError("y must not contain NaN or Inf")
        ptr = arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        return ptr, int(arr.size), arr
    vals = []
    for v in y:
        if v is None:
            raise ValueError("y must not contain None/NaN")
        fv = float(v)
        if not math.isfinite(fv):
            raise ValueError("y must not contain NaN or Inf")
        vals.append(fv)
    buf = (ctypes.c_double * len(vals))(*vals)
    return buf, len(vals), buf


class _BaseTabWeave:
    def __init__(
        self,
        task_type: int,
        stage: int = 5,
        n_threads: int = 4,
        seed: int = 42,
        use_ts_refinement: bool = True,
        verbose: int = 0,
        min_child_cnt: int = -1,
        enable_regime_gain: int = -1,
        regime_alpha: float = -1.0,
    ) -> None:
        self.task_type = int(task_type)
        self.stage = int(stage)
        self.n_threads = int(n_threads)
        self.seed = int(seed)
        self.use_ts_refinement = bool(use_ts_refinement)
        self.verbose = int(verbose)
        self.min_child_cnt = int(min_child_cnt)
        self.enable_regime_gain = int(enable_regime_gain)
        self.regime_alpha = float(regime_alpha)
        self._lib = _get_lib().lib
        self._handle: Optional[int] = None
        self.n_features_: int = 0
        self.out_dim_: int = 1
        self.temp_scale_: float = 1.0
        self.feature_importances_: Any = []

    def __del__(self) -> None:
        self.close()

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.tabweave_destroy(self._handle)
            self._handle = None

    def _free(self) -> None:
        self.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __copy__(self):
        raise TypeError("TabWeave model handles cannot be shallow-copied")

    def __deepcopy__(self, memo):
        raise TypeError("TabWeave model handles cannot be deep-copied")

    def __getstate__(self):
        raise TypeError("TabWeave model handles cannot be pickled")

    def _fit_core(self, X, y, num_classes: int) -> None:
        self.close()
        x_ptr, n_rows, n_cols, _x_keep = _to_col_major_buffer(X)
        y_ptr, n_y, _y_keep = _to_double_vec(y)
        if n_y != n_rows:
            raise ValueError(f"y length ({n_y}) != X rows ({n_rows})")
        handle = self._lib.tabweave_create(
            self.task_type, self.stage, num_classes, self.n_threads, self.seed
        )
        if not handle:
            raise RuntimeError("tabweave_create failed")
        try:
            self._lib.tabweave_set_metric(
                handle, 1 if (self.use_ts_refinement and self.task_type != 0) else 0
            )
            self._lib.tabweave_set_verbose(handle, self.verbose, None)
            self._lib.tabweave_set_tree_options(
                handle, self.min_child_cnt, self.enable_regime_gain, self.regime_alpha
            )
            rc = self._lib.tabweave_fit(handle, x_ptr, y_ptr, n_rows, n_cols)
            if rc != 0:
                raise RuntimeError(f"tabweave_fit failed with code {rc}")
        except Exception:
            self._lib.tabweave_destroy(handle)
            raise
        self._handle = handle
        self.n_features_ = n_cols
        self.out_dim_ = int(self._lib.tabweave_out_dim(handle))
        self.temp_scale_ = float(self._lib.tabweave_temp_scale(handle))

        imp_buf = (ctypes.c_double * n_cols)()
        if self._lib.tabweave_importances(handle, imp_buf, n_cols) == 0:
            vals = [float(imp_buf[j]) for j in range(n_cols)]
            self.feature_importances_ = (
                np.asarray(vals, dtype=np.float64) if _HAS_NUMPY else vals
            )
        else:
            self.feature_importances_ = []

    def _predict_raw(self, X):
        if not self._handle:
            raise RuntimeError("Model is not fitted yet")
        x_ptr, n_rows, n_cols, _x_keep = _to_col_major_buffer(X)
        if n_cols != self.n_features_:
            raise ValueError(f"Expected {self.n_features_} features, got {n_cols}")
        if _HAS_NUMPY:
            out = np.empty((n_rows, self.out_dim_), dtype=np.float64, order="F")
            rc = self._lib.tabweave_predict(
                self._handle,
                x_ptr,
                n_rows,
                n_cols,
                out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
            if rc != 0:
                raise RuntimeError(f"tabweave_predict failed with code {rc}")
            return out.ravel() if self.out_dim_ == 1 else np.ascontiguousarray(out)

        buf = (ctypes.c_double * (n_rows * self.out_dim_))()
        rc = self._lib.tabweave_predict(self._handle, x_ptr, n_rows, n_cols, buf)
        if rc != 0:
            raise RuntimeError(f"tabweave_predict failed with code {rc}")
        if self.out_dim_ == 1:
            return [float(buf[i]) for i in range(n_rows)]
        return [
            [float(buf[c * n_rows + i]) for c in range(self.out_dim_)]
            for i in range(n_rows)
        ]


class TabWeaveRegressor(_BaseTabWeave):
    def __init__(
        self,
        stage: int = 5,
        n_threads: int = 4,
        seed: int = 42,
        verbose: int = 0,
        min_child_cnt: int = -1,
        enable_regime_gain: int = -1,
        regime_alpha: float = -1.0,
    ) -> None:
        super().__init__(
            task_type=0,
            stage=stage,
            n_threads=n_threads,
            seed=seed,
            use_ts_refinement=False,
            verbose=verbose,
            min_child_cnt=min_child_cnt,
            enable_regime_gain=enable_regime_gain,
            regime_alpha=regime_alpha,
        )

    def fit(self, X, y) -> "TabWeaveRegressor":
        self._fit_core(X, y, num_classes=1)
        return self

    def predict(self, X):
        return self._predict_raw(X)


class TabWeaveClassifier(_BaseTabWeave):
    def __init__(
        self,
        stage: int = 5,
        n_threads: int = 4,
        seed: int = 42,
        use_ts_refinement: bool = True,
        verbose: int = 0,
        min_child_cnt: int = -1,
        enable_regime_gain: int = -1,
        regime_alpha: float = -1.0,
    ) -> None:
        super().__init__(
            task_type=1,
            stage=stage,
            n_threads=n_threads,
            seed=seed,
            use_ts_refinement=use_ts_refinement,
            verbose=verbose,
            min_child_cnt=min_child_cnt,
            enable_regime_gain=enable_regime_gain,
            regime_alpha=regime_alpha,
        )
        self.classes_: List[Any] = []

    def fit(self, X, y) -> "TabWeaveClassifier":
        if _HAS_NUMPY and (isinstance(y, np.ndarray) or hasattr(y, "to_numpy") or hasattr(y, "__array__")):
            arr = np.asarray(y)
            if arr.ndim == 2 and arr.shape[1] == 1:
                arr = arr[:, 0]
            elif arr.ndim != 1:
                raise ValueError("y must be 1-dimensional (or shape (n, 1))")
            y_list = arr.tolist()
        else:
            y_list = list(y)
        for v in y_list:
            if v is None or (isinstance(v, float) and not math.isfinite(v)):
                raise ValueError("y must not contain None, NaN, or Inf")
        uniq = sorted(set(y_list))
        if len(uniq) < 2:
            raise ValueError("TabWeaveClassifier requires at least 2 distinct classes in y")
        self.classes_ = uniq
        if len(uniq) == 2:
            self.task_type = 1
            y_bin = [1.0 if v == uniq[-1] else 0.0 for v in y_list]
            self._fit_core(X, y_bin, num_classes=1)
        else:
            self.task_type = 2
            cls_map = {v: idx for idx, v in enumerate(uniq)}
            y_mc = [float(cls_map[v]) for v in y_list]
            self._fit_core(X, y_mc, num_classes=len(uniq))
        return self

    def predict_proba(self, X):
        raw = self._predict_raw(X)
        if self.task_type == 1:
            if _HAS_NUMPY:
                p1 = np.asarray(raw, dtype=np.float64)
                return np.column_stack([1.0 - p1, p1])
            return [[1.0 - p, p] for p in raw]
        return raw

    def predict(self, X):
        probs = self.predict_proba(X)
        if _HAS_NUMPY:
            idx = np.argmax(probs, axis=1)
            return np.asarray([self.classes_[int(i)] for i in idx])
        return [self.classes_[max(range(len(r)), key=lambda c: r[c])] for r in probs]


def _smoke_test() -> None:
    rng = random.Random(42)
    X_tr, y_tr, yc_tr, ym_tr = [], [], [], []
    for _ in range(300):
        x0 = rng.gauss(0.0, 1.0)
        x1 = rng.gauss(0.0, 1.0)
        x2 = rng.gauss(0.0, 1.0)
        X_tr.append([x0, x1, x2])
        y = 2.0 * x0 * (1.0 if x1 > 0.0 else -1.0) + math.sin(x2)
        y_tr.append(y)
        yc_tr.append(1 if y > 0.0 else 0)
        ym_tr.append(0 if y < -0.7 else (2 if y > 0.7 else 1))

    X_te, y_te, yc_te, ym_te = [], [], [], []
    for _ in range(100):
        x0 = rng.gauss(0.0, 1.0)
        x1 = rng.gauss(0.0, 1.0)
        x2 = rng.gauss(0.0, 1.0)
        X_te.append([x0, x1, x2])
        y = 2.0 * x0 * (1.0 if x1 > 0.0 else -1.0) + math.sin(x2)
        y_te.append(y)
        yc_te.append(1 if y > 0.0 else 0)
        ym_te.append(0 if y < -0.7 else (2 if y > 0.7 else 1))

    reg = TabWeaveRegressor(stage=5, n_threads=2, seed=42).fit(X_tr, y_tr)
    preds = reg.predict(X_te)
    rmse = math.sqrt(sum((a - b) ** 2 for a, b in zip(y_te, preds)) / len(y_te))

    clf = TabWeaveClassifier(stage=5, n_threads=2, seed=42, use_ts_refinement=True).fit(X_tr, yc_tr)
    c_preds = clf.predict(X_te)
    acc = sum(1 for a, b in zip(yc_te, c_preds) if a == b) / len(yc_te)

    mc = TabWeaveClassifier(stage=5, n_threads=2, seed=42, use_ts_refinement=True).fit(X_tr, ym_tr)
    mc_preds = mc.predict(X_te)
    mc_acc = sum(1 for a, b in zip(ym_te, mc_preds) if a == b) / len(ym_te)

    print(
        f"[Python Smoke Test] RMSE={rmse:.4f}, BinAcc={acc:.4f} (T_scale={clf.temp_scale_:.3f}), "
        f"McAcc={mc_acc:.4f} (T_scale={mc.temp_scale_:.3f}), imp_len={len(clf.feature_importances_)}"
    )
    assert rmse < 0.8 and acc > 0.80 and mc_acc > 0.75 and len(clf.feature_importances_) == 3


if __name__ == "__main__":
    _smoke_test()
