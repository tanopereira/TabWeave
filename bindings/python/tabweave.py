"""Python ctypes bindings for TabWeave (supports NumPy arrays and pure Python lists)."""

from __future__ import annotations

import copy
import ctypes
import math
import os
import pickle
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_BLEND_WEIGHT_NAMES = (
    "SmoothBase",
    "SlopeTrees",
    "ResidualMLP",
    "DirectTabM",
    "ObliviousTable",
    "RefineTrees",
    "UncertaintyGate",
    "Bias",
)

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
        c_uint8_p = ctypes.POINTER(ctypes.c_uint8)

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

        self.lib.tabweave_fit_weighted.argtypes = [
            ctypes.c_void_p,
            c_double_p,
            c_double_p,
            c_double_p,
            ctypes.c_int,
            ctypes.c_int,
        ]
        self.lib.tabweave_fit_weighted.restype = ctypes.c_int

        self.lib.tabweave_predict.argtypes = [
            ctypes.c_void_p,
            c_double_p,
            ctypes.c_int,
            ctypes.c_int,
            c_double_p,
        ]
        self.lib.tabweave_predict.restype = ctypes.c_int

        self.lib.tabweave_predict_uncertainty.argtypes = [
            ctypes.c_void_p,
            c_double_p,
            ctypes.c_int,
            ctypes.c_int,
            c_double_p,
            c_double_p,
            c_double_p,
        ]
        self.lib.tabweave_predict_uncertainty.restype = ctypes.c_int

        self.lib.tabweave_out_dim.argtypes = [ctypes.c_void_p]
        self.lib.tabweave_out_dim.restype = ctypes.c_int

        self.lib.tabweave_n_train.argtypes = [ctypes.c_void_p]
        self.lib.tabweave_n_train.restype = ctypes.c_int

        self.lib.tabweave_get_oof.argtypes = [
            ctypes.c_void_p,
            c_double_p,
            ctypes.c_int,
            ctypes.c_int,
        ]
        self.lib.tabweave_get_oof.restype = ctypes.c_int

        self.lib.tabweave_blend_weights.argtypes = [
            ctypes.c_void_p,
            c_double_p,
        ]
        self.lib.tabweave_blend_weights.restype = ctypes.c_int

        self.lib.tabweave_importances.argtypes = [
            ctypes.c_void_p,
            c_double_p,
            ctypes.c_int,
        ]
        self.lib.tabweave_importances.restype = ctypes.c_int

        self.lib.tabweave_temp_scale.argtypes = [ctypes.c_void_p]
        self.lib.tabweave_temp_scale.restype = ctypes.c_double

        self.lib.tabweave_serialize.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(c_uint8_p),
            ctypes.POINTER(ctypes.c_size_t),
        ]
        self.lib.tabweave_serialize.restype = ctypes.c_int

        self.lib.tabweave_free_buffer.argtypes = [c_uint8_p]
        self.lib.tabweave_free_buffer.restype = None

        self.lib.tabweave_deserialize.argtypes = [c_uint8_p, ctypes.c_size_t]
        self.lib.tabweave_deserialize.restype = ctypes.c_void_p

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
        self.oof_predictions_: Any = None
        self.blend_weights_: Dict[str, float] = {}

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

    def to_bytes(self) -> bytes:
        if not self._handle:
            raise RuntimeError("Model is not fitted yet")
        buf_ptr = ctypes.POINTER(ctypes.c_uint8)()
        length = ctypes.c_size_t(0)
        rc = self._lib.tabweave_serialize(
            self._handle, ctypes.byref(buf_ptr), ctypes.byref(length)
        )
        try:
            if rc != 0 or not buf_ptr or int(length.value) == 0:
                raise RuntimeError(f"tabweave_serialize failed with code {rc}")
            return ctypes.string_at(buf_ptr, int(length.value))
        finally:
            if buf_ptr:
                self._lib.tabweave_free_buffer(buf_ptr)

    def _restore_from_bytes(self, blob: bytes) -> None:
        self.close()
        if not isinstance(blob, (bytes, bytearray, memoryview)) or len(blob) < 16:
            raise ValueError("Serialized TabWeave payload must be >= 16 bytes")
        raw = bytes(blob)
        arr = (ctypes.c_uint8 * len(raw)).from_buffer_copy(raw)
        h = self._lib.tabweave_deserialize(arr, ctypes.c_size_t(len(raw)))
        if not h:
            raise RuntimeError("tabweave_deserialize failed (corrupt or incompatible blob)")
        self._handle = h

    def __getstate__(self):
        state = dict(self.__dict__)
        state.pop("_lib", None)
        state.pop("_handle", None)
        state["_serialized_bytes"] = self.to_bytes() if self._handle else None
        return state

    def __setstate__(self, state):
        s = dict(state)
        blob = s.pop("_serialized_bytes", None)
        self.__dict__.update(s)
        self._lib = _get_lib().lib
        self._handle = None
        if blob is not None:
            self._restore_from_bytes(blob)

    def __copy__(self):
        cls = self.__class__
        clone = cls.__new__(cls)
        clone.__setstate__(self.__getstate__())
        return clone

    def __deepcopy__(self, memo):
        cls = self.__class__
        clone = cls.__new__(cls)
        memo[id(self)] = clone
        state = self.__getstate__()
        blob = state.pop("_serialized_bytes", None)
        cloned_state = copy.deepcopy(state, memo)
        cloned_state["_serialized_bytes"] = blob
        clone.__setstate__(cloned_state)
        return clone

    def save(self, path) -> None:
        with open(path, "wb") as f:
            pickle.dump(self, f, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, path):
        with open(path, "rb") as f:
            obj = pickle.load(f)
        if not isinstance(obj, cls):
            raise TypeError(f"Expected {cls.__name__}, got {type(obj).__name__}")
        return obj

    def _fit_core(self, X, y, num_classes: int, sample_weight=None) -> None:
        self.close()
        x_ptr, n_rows, n_cols, _x_keep = _to_col_major_buffer(X)
        y_ptr, n_y, _y_keep = _to_double_vec(y)
        if n_y != n_rows:
            raise ValueError(f"y length ({n_y}) != X rows ({n_rows})")
        w_ptr = None
        _w_keep = None
        if sample_weight is not None:
            w_ptr, n_w, _w_keep = _to_double_vec(sample_weight)
            if n_w != n_rows:
                raise ValueError(f"sample_weight length ({n_w}) != X rows ({n_rows})")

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
            if w_ptr is not None:
                rc = self._lib.tabweave_fit_weighted(
                    handle, x_ptr, y_ptr, w_ptr, n_rows, n_cols
                )
                if rc == -1:
                    raise ValueError("Invalid sample_weight (must be finite, non-negative, positive sum)")
            else:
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

        bw_buf = (ctypes.c_double * 8)()
        if self._lib.tabweave_blend_weights(handle, bw_buf) == 0:
            self.blend_weights_ = {
                name: float(bw_buf[i]) for i, name in enumerate(_BLEND_WEIGHT_NAMES)
            }
        else:
            self.blend_weights_ = {}

        n_oof = int(self._lib.tabweave_n_train(handle))
        if n_oof == n_rows and self.out_dim_ > 0:
            if _HAS_NUMPY:
                oof_arr = np.empty((n_rows, self.out_dim_), dtype=np.float64, order="F")
                rc_oof = self._lib.tabweave_get_oof(
                    handle,
                    oof_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    n_rows,
                    self.out_dim_,
                )
                if rc_oof == 0:
                    self.oof_predictions_ = (
                        oof_arr.ravel()
                        if self.out_dim_ == 1
                        else np.ascontiguousarray(oof_arr)
                    )
                else:
                    self.oof_predictions_ = None
            else:
                oof_buf = (ctypes.c_double * (n_rows * self.out_dim_))()
                rc_oof = self._lib.tabweave_get_oof(
                    handle, oof_buf, n_rows, self.out_dim_
                )
                if rc_oof == 0:
                    if self.out_dim_ == 1:
                        self.oof_predictions_ = [float(oof_buf[i]) for i in range(n_rows)]
                    else:
                        self.oof_predictions_ = [
                            [float(oof_buf[c * n_rows + i]) for c in range(self.out_dim_)]
                            for i in range(n_rows)
                        ]
                else:
                    self.oof_predictions_ = None
        else:
            self.oof_predictions_ = None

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

    def _predict_with_uncertainty_raw(self, X):
        if not self._handle:
            raise RuntimeError("Model is not fitted yet")
        x_ptr, n_rows, n_cols, _x_keep = _to_col_major_buffer(X)
        if n_cols != self.n_features_:
            raise ValueError(f"Expected {self.n_features_} features, got {n_cols}")
        if _HAS_NUMPY:
            out = np.empty((n_rows, self.out_dim_), dtype=np.float64, order="F")
            tstd = np.empty(n_rows, dtype=np.float64)
            nstd = np.empty(n_rows, dtype=np.float64)
            rc = self._lib.tabweave_predict_uncertainty(
                self._handle,
                x_ptr,
                n_rows,
                n_cols,
                out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                tstd.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                nstd.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
            if rc != 0:
                raise RuntimeError(f"tabweave_predict_uncertainty failed with code {rc}")
            preds = out.ravel() if self.out_dim_ == 1 else np.ascontiguousarray(out)
            return preds, tstd, nstd

        buf = (ctypes.c_double * (n_rows * self.out_dim_))()
        t_buf = (ctypes.c_double * n_rows)()
        n_buf = (ctypes.c_double * n_rows)()
        rc = self._lib.tabweave_predict_uncertainty(
            self._handle, x_ptr, n_rows, n_cols, buf, t_buf, n_buf
        )
        if rc != 0:
            raise RuntimeError(f"tabweave_predict_uncertainty failed with code {rc}")
        if self.out_dim_ == 1:
            preds = [float(buf[i]) for i in range(n_rows)]
        else:
            preds = [
                [float(buf[c * n_rows + i]) for c in range(self.out_dim_)]
                for i in range(n_rows)
            ]
        tstd_l = [float(t_buf[i]) for i in range(n_rows)]
        nstd_l = [float(n_buf[i]) for i in range(n_rows)]
        return preds, tstd_l, nstd_l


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

    def fit(self, X, y, sample_weight=None) -> "TabWeaveRegressor":
        self._fit_core(X, y, num_classes=1, sample_weight=sample_weight)
        return self

    def predict(self, X):
        return self._predict_raw(X)

    def predict_with_uncertainty(self, X):
        return self._predict_with_uncertainty_raw(X)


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

    def _raw_to_proba(self, raw):
        if self.task_type == 1:
            if _HAS_NUMPY:
                p1 = np.asarray(raw, dtype=np.float64)
                return np.column_stack([1.0 - p1, p1])
            return [[1.0 - p, p] for p in raw]
        return raw

    def fit(self, X, y, sample_weight=None) -> "TabWeaveClassifier":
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
            self._fit_core(X, y_bin, num_classes=1, sample_weight=sample_weight)
            if self.oof_predictions_ is not None:
                self.oof_predictions_ = self._raw_to_proba(self.oof_predictions_)
        else:
            self.task_type = 2
            cls_map = {v: idx for idx, v in enumerate(uniq)}
            y_mc = [float(cls_map[v]) for v in y_list]
            self._fit_core(X, y_mc, num_classes=len(uniq), sample_weight=sample_weight)
        return self

    def predict_proba(self, X):
        return self._raw_to_proba(self._predict_raw(X))

    def predict_with_uncertainty(self, X):
        raw, tstd, nstd = self._predict_with_uncertainty_raw(X)
        return self._raw_to_proba(raw), tstd, nstd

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

    assert rmse < 0.8 and acc > 0.80 and mc_acc > 0.75 and len(clf.feature_importances_) == 3

    # Wave 5C checks: pickle, deepcopy, OOF, blend_weights, uncertainty, sample_weight
    def _max_abs_diff(a, b):
        if _HAS_NUMPY:
            return float(np.max(np.abs(np.asarray(a) - np.asarray(b))))
        if a and isinstance(a[0], list):
            return max(abs(x - y) for r1, r2 in zip(a, b) for x, y in zip(r1, r2))
        return max(abs(x - y) for x, y in zip(a, b))

    for name, mod, pred_fn in [
        ("reg", reg, lambda m, x: m.predict(x)),
        ("bin", clf, lambda m, x: m.predict_proba(x)),
        ("mc", mc, lambda m, x: m.predict_proba(x)),
    ]:
        assert len(mod.blend_weights_) == 8 and set(mod.blend_weights_.keys()) == set(_BLEND_WEIGHT_NAMES)
        assert mod.oof_predictions_ is not None and len(mod.oof_predictions_) == len(X_tr)

        p_orig, ts_orig, ns_orig = mod.predict_with_uncertainty(X_te)
        assert _max_abs_diff(p_orig, pred_fn(mod, X_te)) == 0.0, f"{name}: unc preds mismatch"
        assert all(math.isfinite(float(v)) and float(v) >= 0.0 for v in ts_orig)
        assert all(math.isfinite(float(v)) and float(v) >= 0.0 for v in ns_orig)

        mod_pkl = pickle.loads(pickle.dumps(mod))
        p_pkl, ts_pkl, ns_pkl = mod_pkl.predict_with_uncertainty(X_te)
        assert _max_abs_diff(p_orig, p_pkl) == 0.0, f"{name}: pickle pred mismatch"
        assert _max_abs_diff(ts_orig, ts_pkl) == 0.0, f"{name}: pickle tstd mismatch"
        assert _max_abs_diff(ns_orig, ns_pkl) == 0.0, f"{name}: pickle nstd mismatch"

        mod_cp = copy.deepcopy(mod)
        assert mod_cp._handle != mod._handle
        p_cp = pred_fn(mod_cp, X_te)
        assert _max_abs_diff(p_orig, p_cp) == 0.0, f"{name}: deepcopy mismatch"
        mod_cp.close()
        mod_pkl.close()

    # Binary OOF shape check: (n_train, 2)
    assert len(clf.oof_predictions_[0]) == 2
    assert len(mc.oof_predictions_[0]) == 3

    # Uniform sample_weight == unweighted (0.0 diff) + skewed sample_weight shifts predictions
    w_unif = [3.7] * len(X_tr)
    reg_unif = TabWeaveRegressor(stage=5, n_threads=2, seed=42).fit(X_tr, y_tr, sample_weight=w_unif)
    assert _max_abs_diff(preds, reg_unif.predict(X_te)) == 0.0

    # Pure aleatoric overlap: 10x weight on y=+3/+1 shifts Bayes prediction clearly upward
    X_ov = [[rng.gauss(0.0, 1.0), rng.gauss(0.0, 1.0)] for _ in range(160)]
    y_ov_reg = [3.0 if i < 80 else -3.0 for i in range(160)]
    y_ov_bin = [1 if i < 80 else 0 for i in range(160)]
    w_ov_skew = [10.0 if i < 80 else 1.0 for i in range(160)]
    X_ov_te = [[rng.gauss(0.0, 1.0), rng.gauss(0.0, 1.0)] for _ in range(40)]

    r_ov_u = TabWeaveRegressor(stage=5, n_threads=2, seed=42).fit(X_ov, y_ov_reg)
    r_ov_s = TabWeaveRegressor(stage=5, n_threads=2, seed=42).fit(X_ov, y_ov_reg, sample_weight=w_ov_skew)
    pr_ov_u = r_ov_u.predict(X_ov_te)
    pr_ov_s = r_ov_s.predict(X_ov_te)
    assert (sum(pr_ov_s) / len(pr_ov_s)) > (sum(pr_ov_u) / len(pr_ov_u)) + 1.2

    c_ov_u = TabWeaveClassifier(stage=5, n_threads=2, seed=42).fit(X_ov, y_ov_bin)
    c_ov_s = TabWeaveClassifier(stage=5, n_threads=2, seed=42).fit(X_ov, y_ov_bin, sample_weight=w_ov_skew)
    pb_ov_u = [r[1] for r in c_ov_u.predict_proba(X_ov_te)]
    pb_ov_s = [r[1] for r in c_ov_s.predict_proba(X_ov_te)]
    assert (sum(pb_ov_s) / len(pb_ov_s)) > (sum(pb_ov_u) / len(pb_ov_u)) + 0.25

    print(
        f"[Python Smoke Test] RMSE={rmse:.4f}, BinAcc={acc:.4f} (T_scale={clf.temp_scale_:.3f}), "
        f"McAcc={mc_acc:.4f} (T_scale={mc.temp_scale_:.3f}), imp_len={len(clf.feature_importances_)}, "
        f"Wave5C(pickle/copy/weights/oof/unc)=OK"
    )


if __name__ == "__main__":
    _smoke_test()
