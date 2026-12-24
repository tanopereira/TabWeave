"""Python ctypes bindings for TabWeave (supports NumPy arrays and pure Python lists)."""

from __future__ import annotations

import copy
import ctypes
import inspect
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

_BLEND_WEIGHT_NAMES_EX = (
    "SmoothBase",
    "SlopeTrees",
    "ResidualMLP",
    "DirectTabM",
    "ObliviousTable",
    "RefineTrees",
    "GLT",
    "GLTRes",
    "UncertaintyGate",
    "NeffGate",
    "Bias",
)

_PRESET_MAP = {"balanced": 0, "fast": 1, "best": 2}


def _parse_preset(preset: Any) -> int:
    if isinstance(preset, int):
        return max(0, min(2, int(preset))) if preset >= 0 else 0
    key = str(preset).strip().lower()
    if key not in _PRESET_MAP:
        raise ValueError(
            f"Unsupported preset {preset!r}; expected 'balanced', 'fast', or 'best'."
        )
    return _PRESET_MAP[key]

try:
    import numpy as np  # type: ignore

    _HAS_NUMPY = True
except ImportError:
    np = None  # type: ignore
    _HAS_NUMPY = False

try:
    from sklearn.base import (  # type: ignore
        BaseEstimator as _SkBaseEstimator,
        ClassifierMixin as _SkClassifierMixin,
        RegressorMixin as _SkRegressorMixin,
    )

    _HAS_SKLEARN = True
except ImportError:
    class _SkBaseEstimator:  # type: ignore
        pass

    class _SkRegressorMixin:  # type: ignore
        pass

    class _SkClassifierMixin:  # type: ignore
        pass

    _HAS_SKLEARN = False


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
    candidates = [here.parent / n for n in names] + [bdir / n for n in names]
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

        self.lib.tabweave_set_hpo_options.argtypes = [
            ctypes.c_void_p,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_int,
            ctypes.c_int,
        ]
        self.lib.tabweave_set_hpo_options.restype = ctypes.c_int

        self.lib.tabweave_set_categorical_cols.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int,
        ]
        self.lib.tabweave_set_categorical_cols.restype = ctypes.c_int

        self.lib.tabweave_set_runtime_options.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_double,
            ctypes.c_int,
        ]
        self.lib.tabweave_set_runtime_options.restype = ctypes.c_int

        self.lib.tabweave_set_active_folds.argtypes = [ctypes.c_void_p, ctypes.c_int]
        self.lib.tabweave_set_active_folds.restype = ctypes.c_int

        self.lib.tabweave_set_int_option.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int]
        self.lib.tabweave_set_int_option.restype = ctypes.c_int

        self.lib.tabweave_set_double_option.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_double]
        self.lib.tabweave_set_double_option.restype = ctypes.c_int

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

        self.lib.tabweave_fit_with_val.argtypes = [
            ctypes.c_void_p,
            c_double_p,
            c_double_p,
            c_double_p,
            ctypes.c_int,
            ctypes.c_int,
            c_double_p,
            c_double_p,
            ctypes.c_int,
        ]
        self.lib.tabweave_fit_with_val.restype = ctypes.c_int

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

        self.lib.tabweave_predict_se.argtypes = [
            ctypes.c_void_p,
            c_double_p,
            ctypes.c_int,
            ctypes.c_int,
            c_double_p,
            c_double_p,
        ]
        self.lib.tabweave_predict_se.restype = ctypes.c_int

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

        if hasattr(self.lib, "tabweave_blend_weights_ex"):
            self.lib.tabweave_blend_weights_ex.argtypes = [
                ctypes.c_void_p,
                c_double_p,
            ]
            self.lib.tabweave_blend_weights_ex.restype = ctypes.c_int

        if hasattr(self.lib, "tabweave_last_error"):
            self.lib.tabweave_last_error.argtypes = []
            self.lib.tabweave_last_error.restype = ctypes.c_char_p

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

        # Standalone Geodesic Lattice Transport (GLT) C ABI
        self.lib.glt_create.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        self.lib.glt_create.restype = ctypes.c_void_p

        self.lib.glt_set_params.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_double, ctypes.c_double,
            ctypes.c_double, ctypes.c_double,
            ctypes.c_int, ctypes.c_int,
        ]
        self.lib.glt_set_params.restype = ctypes.c_int

        self.lib.glt_set_categorical_cols.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        self.lib.glt_set_categorical_cols.restype = ctypes.c_int

        self.lib.glt_set_runtime_options.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_int]
        self.lib.glt_set_runtime_options.restype = ctypes.c_int

        self.lib.glt_set_active_folds.argtypes = [ctypes.c_void_p, ctypes.c_int]
        self.lib.glt_set_active_folds.restype = ctypes.c_int

        self.lib.glt_set_int_option.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int]
        self.lib.glt_set_int_option.restype = ctypes.c_int

        self.lib.glt_set_double_option.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_double]
        self.lib.glt_set_double_option.restype = ctypes.c_int

        self.lib.glt_set_metric.argtypes = [ctypes.c_void_p, ctypes.c_int]
        self.lib.glt_set_metric.restype = ctypes.c_int

        self.lib.glt_set_verbose.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
        self.lib.glt_set_verbose.restype = ctypes.c_int

        self.lib.glt_set_threads.argtypes = [ctypes.c_void_p, ctypes.c_int]
        self.lib.glt_set_threads.restype = ctypes.c_int

        self.lib.glt_destroy.argtypes = [ctypes.c_void_p]
        self.lib.glt_destroy.restype = None

        self.lib.glt_fit.argtypes = [ctypes.c_void_p, c_double_p, c_double_p, ctypes.c_int, ctypes.c_int]
        self.lib.glt_fit.restype = ctypes.c_int

        self.lib.glt_fit_weighted.argtypes = [ctypes.c_void_p, c_double_p, c_double_p, c_double_p, ctypes.c_int, ctypes.c_int]
        self.lib.glt_fit_weighted.restype = ctypes.c_int

        self.lib.glt_fit_with_val.argtypes = [
            ctypes.c_void_p, c_double_p, c_double_p, c_double_p,
            ctypes.c_int, ctypes.c_int, c_double_p, c_double_p, ctypes.c_int,
        ]
        self.lib.glt_fit_with_val.restype = ctypes.c_int

        self.lib.glt_predict.argtypes = [ctypes.c_void_p, c_double_p, ctypes.c_int, ctypes.c_int, c_double_p]
        self.lib.glt_predict.restype = ctypes.c_int

        self.lib.glt_predict_se.argtypes = [
            ctypes.c_void_p, c_double_p, ctypes.c_int, ctypes.c_int,
            c_double_p, c_double_p, c_double_p,
        ]
        self.lib.glt_predict_se.restype = ctypes.c_int

        self.lib.glt_out_dim.argtypes = [ctypes.c_void_p]
        self.lib.glt_out_dim.restype = ctypes.c_int

        self.lib.glt_n_train.argtypes = [ctypes.c_void_p]
        self.lib.glt_n_train.restype = ctypes.c_int

        self.lib.glt_get_oof.argtypes = [ctypes.c_void_p, c_double_p, ctypes.c_int, ctypes.c_int]
        self.lib.glt_get_oof.restype = ctypes.c_int

        self.lib.glt_get_oof_neff.argtypes = [ctypes.c_void_p, c_double_p, ctypes.c_int]
        self.lib.glt_get_oof_neff.restype = ctypes.c_int

        self.lib.glt_importances.argtypes = [ctypes.c_void_p, c_double_p, ctypes.c_int]
        self.lib.glt_importances.restype = ctypes.c_int

        self.lib.glt_temp_scale.argtypes = [ctypes.c_void_p]
        self.lib.glt_temp_scale.restype = ctypes.c_double

        self.lib.glt_serialize.argtypes = [ctypes.c_void_p, ctypes.POINTER(c_uint8_p), ctypes.POINTER(ctypes.c_size_t)]
        self.lib.glt_serialize.restype = ctypes.c_int

        self.lib.glt_deserialize.argtypes = [c_uint8_p, ctypes.c_size_t]
        self.lib.glt_deserialize.restype = ctypes.c_void_p

        self.lib.glt_fit_predict.argtypes = [
            c_double_p, c_double_p, ctypes.c_int, ctypes.c_int,
            c_double_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, c_double_p,
        ]
        self.lib.glt_fit_predict.restype = ctypes.c_int


_LIB_SINGLETON: Optional[_TabWeaveLib] = None


def _get_lib() -> _TabWeaveLib:
    global _LIB_SINGLETON
    if _LIB_SINGLETON is None:
        _LIB_SINGLETON = _TabWeaveLib()
    return _LIB_SINGLETON


# Preload libtabweave before external OpenMP runtimes (e.g., PyTorch on macOS) are imported.
try:
    _get_lib()
except FileNotFoundError:
    pass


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


def _is_missing_scalar(v: Any) -> bool:
    if v is None:
        return True
    if isinstance(v, float):
        return not math.isfinite(v)
    try:
        if _HAS_NUMPY and isinstance(v, np.floating):
            return not math.isfinite(float(v))
    except Exception:
        pass
    if v.__class__.__name__ == "NAType":
        return True
    try:
        fv = float(v)
        return not math.isfinite(fv)
    except (TypeError, ValueError):
        return False


def _is_pandas_df(X: Any) -> bool:
    return hasattr(X, "dtypes") and hasattr(X, "columns") and hasattr(X, "__getitem__")


def _compute_oof_mask(oof: Any) -> Any:
    """Return 1D boolean mask where each OOF row is finite across all columns."""
    if oof is None:
        return None
    if _HAS_NUMPY:
        arr = np.asarray(oof, dtype=np.float64)
        if arr.ndim == 1:
            return np.isfinite(arr)
        return np.all(np.isfinite(arr), axis=1)
    if not oof:
        return []
    if isinstance(oof[0], (list, tuple)):
        return [all(math.isfinite(float(v)) for v in row) for row in oof]
    return [math.isfinite(float(v)) for v in oof]


_TABWEAVE_EXTRA_INT_OPTS = (
    "manifold_max_support",
    "smooth_force_kernel",
    "smooth_max_pairs",
    "tree_patience",
    "allow_dual_stream",
    "nn_n_layers",
    "nn_max_epochs",
    "nn_patience",
    "nn_batch_size",
    "nn_ple_bins",
    "nn_periodic_k_freq",
    "nn_allow_cycle2",
    "nn_use_qnorm",
    "glt_mode",
    "glt_n_landmarks",
    "glt_r_eval",
    "glt_top_k",
    "glt_tangent_dim",
    "glt_emb_dim",
    "glt_hidden_dim",
    "glt_max_steps",
    "glt_max_cliffs",
    "glt_n_heads",
    "glt_use_manifold_index",
    "glt_manifold_max_support",
    "refine_n_rounds",
    "blend_prior_mode",
    "cal_mode",
    "eval_metric_code",
    "target_transform_mode",
    "nn_arch_mode",
)

_TABWEAVE_EXTRA_FLOAT_OPTS = (
    "smooth_nystrom_mult",
    "smooth_lambda_mult",
    "slope_lr",
    "lambda_slope",
    "min_child_hess",
    "nn_label_smoothing",
    "nn_adam_beta2",
    "nn_plr_sigma",
    "glt_metric_lr",
    "glt_weight_decay",
    "glt_lambda_0",
    "glt_bw_mult",
    "refine_lr_mult",
    "blend_t_mult",
    "blend_pen_mult",
    "blend_gate_max",
    "blend_w_max",
)

_GLT_EXTRA_INT_OPTS = (
    "r_eval",
    "manifold_max_support",
    "use_manifold_index",
)


class _BaseTabWeave(_SkBaseEstimator):
    def __init__(
        self,
        task_type: int,
        stage: int = 5,
        n_threads: int = 4,
        seed: int = 42,
        use_ts_refinement: bool = True,
        verbose: int = 0,
        max_depth: int = -1,
        max_leaves: int = -1,
        n_rounds: int = -1,
        tree_lr: float = -1.0,
        lambda_level: float = -1.0,
        subsample: float = -1.0,
        colsample: float = -1.0,
        hidden_dim: int = -1,
        trunk_lr: float = -1.0,
        weight_decay: float = -1.0,
        min_child_cnt: int = -1,
        enable_regime_gain: int = -1,
        regime_alpha: float = -1.0,
        lambda_l1: float = -1.0,
        min_split_t2: float = -1.0,
        colsample_bynode: float = -1.0,
        nystrom_bw_mult: float = -1.0,
        direct_hidden_dim: int = -1,
        k_pathways: int = -1,
        nn_wd_mult: float = -1.0,
        nn_dropout_mult: float = -1.0,
        obv_depth: int = -1,
        obv_rounds: int = -1,
        preset: str = "balanced",
        k_folds: int = -1,
        time_limit_sec: float = 0.0,
        surrogate_mode: bool = False,
        categorical_features: Optional[Any] = None,
        active_folds: int = -1,
        manifold_max_support: int = -1,
        smooth_nystrom_mult: float = -1.0,
        smooth_force_kernel: int = -1,
        smooth_lambda_mult: float = -1.0,
        smooth_max_pairs: int = -1,
        slope_lr: float = -1.0,
        lambda_slope: float = -1.0,
        min_child_hess: float = -1.0,
        tree_patience: int = -1,
        allow_dual_stream: int = -1,
        nn_n_layers: int = -1,
        nn_max_epochs: int = -1,
        nn_patience: int = -1,
        nn_batch_size: int = -1,
        nn_ple_bins: int = -1,
        nn_periodic_k_freq: int = -1,
        nn_label_smoothing: float = -1.0,
        nn_adam_beta2: float = -1.0,
        nn_allow_cycle2: int = -1,
        nn_use_qnorm: int = -1,
        glt_mode: int = -1,
        glt_n_landmarks: int = -1,
        glt_r_eval: int = -1,
        glt_top_k: int = -1,
        glt_tangent_dim: int = -1,
        glt_emb_dim: int = -1,
        glt_hidden_dim: int = -1,
        glt_max_steps: int = -1,
        glt_metric_lr: float = -1.0,
        glt_weight_decay: float = -1.0,
        glt_lambda_0: float = -1.0,
        glt_bw_mult: float = -1.0,
        glt_max_cliffs: int = -1,
        glt_n_heads: int = -1,
        glt_use_manifold_index: int = -1,
        glt_manifold_max_support: int = -1,
        refine_n_rounds: int = -1,
        refine_lr_mult: float = -1.0,
        blend_t_mult: float = -1.0,
        blend_pen_mult: float = -1.0,
        blend_prior_mode: int = -1,
        blend_gate_max: float = -1.0,
        blend_w_max: float = -1.0,
        cal_mode: int = -1,
        eval_metric_code: int = 0,
        nn_plr_sigma: float = -1.0,
        target_transform_mode: int = -1,
        nn_arch_mode: int = -1,
    ) -> None:
        self.task_type = int(task_type)
        self.stage = stage
        self.n_threads = n_threads
        self.seed = seed
        self.use_ts_refinement = use_ts_refinement
        self.verbose = verbose
        self.max_depth = max_depth
        self.max_leaves = max_leaves
        self.n_rounds = n_rounds
        self.tree_lr = tree_lr
        self.lambda_level = lambda_level
        self.subsample = subsample
        self.colsample = colsample
        self.hidden_dim = hidden_dim
        self.trunk_lr = trunk_lr
        self.weight_decay = weight_decay
        self.min_child_cnt = min_child_cnt
        self.enable_regime_gain = enable_regime_gain
        self.regime_alpha = regime_alpha
        self.lambda_l1 = lambda_l1
        self.min_split_t2 = min_split_t2
        self.colsample_bynode = colsample_bynode
        self.nystrom_bw_mult = nystrom_bw_mult
        self.direct_hidden_dim = direct_hidden_dim
        self.k_pathways = k_pathways
        self.nn_wd_mult = nn_wd_mult
        self.nn_dropout_mult = nn_dropout_mult
        self.obv_depth = obv_depth
        self.obv_rounds = obv_rounds
        self.preset = preset
        self.k_folds = k_folds
        self.time_limit_sec = time_limit_sec
        self.surrogate_mode = surrogate_mode
        self.categorical_features = categorical_features
        self.active_folds = active_folds
        self.manifold_max_support = manifold_max_support
        self.smooth_nystrom_mult = smooth_nystrom_mult
        self.smooth_force_kernel = smooth_force_kernel
        self.smooth_lambda_mult = smooth_lambda_mult
        self.smooth_max_pairs = smooth_max_pairs
        self.slope_lr = slope_lr
        self.lambda_slope = lambda_slope
        self.min_child_hess = min_child_hess
        self.tree_patience = tree_patience
        self.allow_dual_stream = allow_dual_stream
        self.nn_n_layers = nn_n_layers
        self.nn_max_epochs = nn_max_epochs
        self.nn_patience = nn_patience
        self.nn_batch_size = nn_batch_size
        self.nn_ple_bins = nn_ple_bins
        self.nn_periodic_k_freq = nn_periodic_k_freq
        self.nn_label_smoothing = nn_label_smoothing
        self.nn_adam_beta2 = nn_adam_beta2
        self.nn_allow_cycle2 = nn_allow_cycle2
        self.nn_use_qnorm = nn_use_qnorm
        self.glt_mode = glt_mode
        self.glt_n_landmarks = glt_n_landmarks
        self.glt_r_eval = glt_r_eval
        self.glt_top_k = glt_top_k
        self.glt_tangent_dim = glt_tangent_dim
        self.glt_emb_dim = glt_emb_dim
        self.glt_hidden_dim = glt_hidden_dim
        self.glt_max_steps = glt_max_steps
        self.glt_metric_lr = glt_metric_lr
        self.glt_weight_decay = glt_weight_decay
        self.glt_lambda_0 = glt_lambda_0
        self.glt_bw_mult = glt_bw_mult
        self.glt_max_cliffs = glt_max_cliffs
        self.glt_n_heads = glt_n_heads
        self.glt_use_manifold_index = glt_use_manifold_index
        self.glt_manifold_max_support = glt_manifold_max_support
        self.refine_n_rounds = refine_n_rounds
        self.refine_lr_mult = refine_lr_mult
        self.blend_t_mult = blend_t_mult
        self.blend_pen_mult = blend_pen_mult
        self.blend_prior_mode = blend_prior_mode
        self.blend_gate_max = blend_gate_max
        self.blend_w_max = blend_w_max
        self.cal_mode = cal_mode
        self.eval_metric_code = eval_metric_code
        self.nn_plr_sigma = nn_plr_sigma
        self.target_transform_mode = target_transform_mode
        self.nn_arch_mode = nn_arch_mode
        self._lib = _get_lib().lib
        self._handle: Optional[int] = None
        self.n_features_: int = 0
        self.n_features_in_: int = 0
        self.out_dim_: int = 1
        self.temp_scale_: float = 1.0
        self.feature_importances_: Any = []
        self.oof_predictions_: Any = None
        self.oof_mask_: Any = None
        self.blend_weights_: Dict[str, float] = {}
        self.feature_names_: Optional[List[str]] = None
        self._df_columns_: Optional[List[Any]] = None
        self.cat_col_indices_: List[int] = []
        self.cat_categories_: Dict[int, Dict[Any, int]] = {}

    @classmethod
    def _get_param_names(cls) -> List[str]:
        init_sig = inspect.signature(cls.__init__)
        params = [
            p.name
            for p in init_sig.parameters.values()
            if p.name != "self" and p.kind != inspect.Parameter.VAR_KEYWORD
        ]
        return sorted(params)

    def get_params(self, deep: bool = True) -> Dict[str, Any]:
        del deep
        return {name: getattr(self, name) for name in self._get_param_names()}

    def set_params(self, **params: Any):
        valid = set(self._get_param_names())
        for k, v in params.items():
            if k not in valid:
                raise ValueError(
                    f"Invalid parameter {k!r} for estimator {self.__class__.__name__}."
                )
            setattr(self, k, v)
        return self

    def _prepare_X(
        self, X: Any, fit: bool
    ) -> Tuple[ctypes.Array, int, int, Optional[object]]:
        if _is_pandas_df(X):
            cols = [str(c) for c in X.columns]
            if fit:
                if len(set(cols)) != len(cols):
                    raise ValueError("DataFrame contains duplicate column names")
                self.feature_names_ = cols
                self._df_columns_ = list(X.columns)
            else:
                df_cols = getattr(self, "_df_columns_", None)
                if df_cols is not None and all(c in X.columns for c in df_cols):
                    X = X[df_cols]
                    cols = [str(c) for c in df_cols]
                elif self.feature_names_ is not None:
                    missing = [c for c in self.feature_names_ if c not in cols]
                    if missing:
                        raise ValueError(f"X is missing required columns: {missing}")
                    col_map = {str(c): c for c in X.columns}
                    X = X[[col_map[c] for c in self.feature_names_]]
                    cols = self.feature_names_

            n_rows = int(len(X))
            n_cols = len(cols)
            if n_rows <= 0 or n_cols <= 0:
                raise ValueError("X must have positive rows and columns")

            dtypes = X.dtypes
            if fit:
                self._numeric_cat_cols_ = []
                if self.categorical_features is None:
                    for j in range(n_cols):
                        col_j = X.iloc[:, j]
                        if str(dtypes.iloc[j]).lower() == "category" and hasattr(col_j, "cat"):
                            cats = [v for v in col_j.cat.categories if not _is_missing_scalar(v)]
                            if len(cats) >= 4:
                                all_num = True
                                has_frac = False
                                for v in cats:
                                    if isinstance(v, bool):
                                        all_num = False
                                        break
                                    try:
                                        fv = float(v)
                                    except (TypeError, ValueError):
                                        all_num = False
                                        break
                                    if not math.isfinite(fv):
                                        all_num = False
                                        break
                                    if abs(fv - round(fv)) > 1e-6:
                                        has_frac = True
                                if all_num and has_frac:
                                    self._numeric_cat_cols_.append(j)
                self.cat_categories_ = {}
                self._cat_tuples_ = {}
                if self.categorical_features is None:
                    num_cat_set = set(self._numeric_cat_cols_)
                    cat_idx = []
                    for j in range(n_cols):
                        if j in num_cat_set:
                            continue
                        dt_name = str(dtypes.iloc[j]).lower()
                        if (
                            dt_name == "category"
                            or dt_name == "object"
                            or dt_name.startswith("string")
                            or dt_name.startswith("str")
                        ):
                            cat_idx.append(j)
                else:
                    cat_idx = self._resolve_cat_indices(
                        self.categorical_features, cols, n_cols
                    )
                self.cat_col_indices_ = cat_idx

            if _HAS_NUMPY:
                import pandas as _pd  # type: ignore
                arr = np.empty((n_rows, n_cols), dtype=np.float64, order="F")
                cat_tuples = getattr(self, "_cat_tuples_", {})
                num_cat_set = set(getattr(self, "_numeric_cat_cols_", ()))
                for j in range(n_cols):
                    col_ser = X.iloc[:, j]
                    if j in num_cat_set:
                        try:
                            arr_f = np.asarray(col_ser.astype(float), dtype=np.float64)
                            arr[:, j] = np.where(np.isfinite(arr_f), arr_f, np.nan)
                        except (TypeError, ValueError):
                            mapped = _pd.to_numeric(col_ser, errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)
                            arr[:, j] = np.where(np.isfinite(mapped), mapped, np.nan)
                    elif fit and j in self.cat_col_indices_:
                        if hasattr(col_ser, "cat"):
                            cats = list(col_ser.cat.categories)
                            cat_tuples[j] = tuple(cats)
                            self.cat_categories_[j] = {v: i for i, v in enumerate(cats)}
                            codes = col_ser.cat.codes.to_numpy()
                            arr[:, j] = np.where(codes >= 0, codes.astype(np.float64), np.nan)
                        else:
                            cat_ser = _pd.Categorical(col_ser)
                            cats = list(cat_ser.categories)
                            cat_tuples[j] = tuple(cats)
                            self.cat_categories_[j] = {v: i for i, v in enumerate(cats)}
                            codes = cat_ser.codes
                            arr[:, j] = np.where(codes >= 0, codes.astype(np.float64), np.nan)
                    elif j in self.cat_categories_:
                        mapping = self.cat_categories_[j]
                        if hasattr(col_ser, "cat"):
                            ser_cats = tuple(col_ser.cat.categories)
                            codes = col_ser.cat.codes.to_numpy()
                            if ser_cats == cat_tuples.get(j):
                                arr[:, j] = np.where(codes >= 0, codes.astype(np.float64), np.nan)
                            else:
                                lut = np.array([mapping.get(c, np.nan) for c in ser_cats], dtype=np.float64)
                                safe_c = np.maximum(codes, 0)
                                arr[:, j] = np.where((codes >= 0) & (codes < len(lut)), lut[safe_c], np.nan)
                        else:
                            arr[:, j] = col_ser.map(mapping).to_numpy(dtype=np.float64, na_value=np.nan)
                    else:
                        dt_obj = dtypes.iloc[j]
                        dt_name = str(dt_obj).lower()
                        if isinstance(dt_obj, _pd.PeriodDtype):
                            na_mask = col_ser.isna().to_numpy()
                            ord_arr = np.asarray(col_ser.array.asi8, dtype=np.float64)
                            arr[:, j] = np.where(na_mask, np.nan, ord_arr)
                        elif _pd.api.types.is_datetime64_any_dtype(dt_obj) or _pd.api.types.is_timedelta64_dtype(dt_obj):
                            na_mask = col_ser.isna().to_numpy()
                            ns_arr = col_ser.astype("int64").to_numpy(dtype=np.float64) / 1e9
                            arr[:, j] = np.where(na_mask, np.nan, ns_arr)
                        elif dt_name in ("bool", "boolean"):
                            arr[:, j] = col_ser.astype("float64").to_numpy(dtype=np.float64, na_value=np.nan)
                        else:
                            vals = np.asarray(col_ser.to_numpy(dtype=np.float64, na_value=np.nan), dtype=np.float64)
                            arr[:, j] = vals
                ptr = arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
                return ptr, n_rows, n_cols, arr

            buf = (ctypes.c_double * (n_rows * n_cols))()
            for j in range(n_cols):
                col_vals = X.iloc[:, j].tolist()
                offset = j * n_rows
                if fit and j in self.cat_col_indices_:
                    seen_vals = [v for v in col_vals if not _is_missing_scalar(v)]
                    uniq = sorted(set(seen_vals), key=lambda z: (str(type(z).__name__), str(z)))
                    mapping = {v: i for i, v in enumerate(uniq)}
                    self.cat_categories_[j] = mapping
                    for i, v in enumerate(col_vals):
                        buf[offset + i] = math.nan if _is_missing_scalar(v) else float(mapping.get(v, math.nan))
                elif j in self.cat_categories_:
                    mapping = self.cat_categories_[j]
                    for i, v in enumerate(col_vals):
                        buf[offset + i] = math.nan if _is_missing_scalar(v) else float(mapping.get(v, math.nan))
                else:
                    for i, v in enumerate(col_vals):
                        buf[offset + i] = math.nan if _is_missing_scalar(v) else float(v)
            return buf, n_rows, n_cols, buf

        ptr, n_rows, n_cols, keep = _to_col_major_buffer(X)
        if fit:
            self.feature_names_ = None
            self._df_columns_ = None
            self.cat_categories_ = {}
            self.cat_col_indices_ = (
                self._resolve_cat_indices(self.categorical_features, None, n_cols)
                if self.categorical_features is not None
                else []
            )
        return ptr, n_rows, n_cols, keep

    @staticmethod
    def _resolve_cat_indices(
        spec: Any, feature_names: Optional[List[str]], n_cols: int
    ) -> List[int]:
        if spec is None:
            return []
        seq = list(spec)
        if not seq:
            return []
        if all(isinstance(x, bool) for x in seq):
            if len(seq) != n_cols:
                raise ValueError(
                    f"Boolean categorical_features length ({len(seq)}) != n_cols ({n_cols})"
                )
            return [i for i, flag in enumerate(seq) if flag]
        out: List[int] = []
        for item in seq:
            if isinstance(item, str):
                if feature_names is None:
                    raise ValueError(
                        "String categorical_features requires DataFrame column names"
                    )
                if item not in feature_names:
                    raise ValueError(f"Unknown categorical feature name: {item!r}")
                out.append(feature_names.index(item))
            else:
                idx = int(item)
                if idx < 0 or idx >= n_cols:
                    raise ValueError(
                        f"Categorical feature index {idx} out of [0, {n_cols - 1}]"
                    )
                out.append(idx)
        return sorted(set(out))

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

    def _fit_core(self, X, y, num_classes: int, sample_weight=None, X_val=None, y_val=None) -> None:
        self.close()
        x_ptr, n_rows, n_cols, _x_keep = self._prepare_X(X, fit=True)
        y_ptr, n_y, _y_keep = _to_double_vec(y)
        if n_y != n_rows:
            raise ValueError(f"y length ({n_y}) != X rows ({n_rows})")
        w_ptr = None
        _w_keep = None
        if sample_weight is not None:
            w_ptr, n_w, _w_keep = _to_double_vec(sample_weight)
            if n_w != n_rows:
                raise ValueError(f"sample_weight length ({n_w}) != X rows ({n_rows})")
        xv_ptr = None
        yv_ptr = None
        n_val = 0
        _xv_keep = None
        _yv_keep = None
        if X_val is not None and y_val is not None:
            xv_ptr, n_val_x, n_cols_v, _xv_keep = self._prepare_X(X_val, fit=False)
            yv_ptr, n_val_y, _yv_keep = _to_double_vec(y_val)
            if n_cols_v == n_cols and n_val_x == n_val_y and n_val_x >= 16:
                n_val = n_val_x
            else:
                xv_ptr = None
                yv_ptr = None
                n_val = 0

        handle = self._lib.tabweave_create(
            int(self.task_type),
            int(self.stage),
            int(num_classes),
            int(self.n_threads),
            int(self.seed),
        )
        if not handle:
            raise RuntimeError("tabweave_create failed")
        try:
            self._lib.tabweave_set_params(
                handle,
                int(self.max_depth),
                int(self.max_leaves),
                int(self.n_rounds),
                float(self.tree_lr),
                float(self.lambda_level),
                float(self.subsample),
                float(self.colsample),
                int(self.hidden_dim),
                float(self.trunk_lr),
                float(self.weight_decay),
            )
            self._lib.tabweave_set_metric(
                handle, 1 if (self.use_ts_refinement and self.task_type != 0) else 0
            )
            self._lib.tabweave_set_verbose(handle, int(self.verbose), None)
            self._lib.tabweave_set_tree_options(
                handle,
                int(self.min_child_cnt),
                int(self.enable_regime_gain),
                float(self.regime_alpha),
            )
            self._lib.tabweave_set_hpo_options(
                handle,
                float(self.lambda_l1),
                float(self.min_split_t2),
                float(self.colsample_bynode),
                float(self.nystrom_bw_mult),
                int(self.direct_hidden_dim),
                int(self.k_pathways),
                float(self.nn_wd_mult),
                float(self.nn_dropout_mult),
                int(self.obv_depth),
                int(self.obv_rounds),
            )
            self._lib.tabweave_set_runtime_options(
                handle,
                _parse_preset(self.preset),
                int(self.k_folds),
                float(self.time_limit_sec),
                1 if self.surrogate_mode else 0,
            )
            self._lib.tabweave_set_active_folds(handle, int(self.active_folds))
            for opt_name in _TABWEAVE_EXTRA_INT_OPTS:
                opt_val = getattr(self, opt_name, -1)
                if opt_val is not None:
                    rc_opt = self._lib.tabweave_set_int_option(
                        handle, opt_name.encode("utf-8"), int(opt_val)
                    )
                    if rc_opt != 0:
                        raise ValueError(f"Invalid int option {opt_name!r}={opt_val!r} (code {rc_opt})")
            for opt_name in _TABWEAVE_EXTRA_FLOAT_OPTS:
                opt_val = getattr(self, opt_name, -1.0)
                if opt_val is not None:
                    rc_opt = self._lib.tabweave_set_double_option(
                        handle, opt_name.encode("utf-8"), float(opt_val)
                    )
                    if rc_opt != 0:
                        raise ValueError(f"Invalid float option {opt_name!r}={opt_val!r} (code {rc_opt})")
            if self.cat_col_indices_:
                cc_arr = (ctypes.c_int * len(self.cat_col_indices_))(*self.cat_col_indices_)
                self._lib.tabweave_set_categorical_cols(handle, cc_arr, len(self.cat_col_indices_))
            if n_val > 0 and xv_ptr is not None and yv_ptr is not None:
                rc = self._lib.tabweave_fit_with_val(
                    handle, x_ptr, y_ptr, w_ptr, n_rows, n_cols, xv_ptr, yv_ptr, n_val
                )
                if rc == -1 and w_ptr is not None:
                    raise ValueError("Invalid sample_weight or validation inputs")
            elif w_ptr is not None:
                rc = self._lib.tabweave_fit_weighted(
                    handle, x_ptr, y_ptr, w_ptr, n_rows, n_cols
                )
                if rc == -1:
                    raise ValueError("Invalid sample_weight (must be finite, non-negative, positive sum)")
            else:
                rc = self._lib.tabweave_fit(handle, x_ptr, y_ptr, n_rows, n_cols)
            if rc != 0:
                msg = ""
                if hasattr(self._lib, "tabweave_last_error"):
                    raw_msg = self._lib.tabweave_last_error()
                    if raw_msg:
                        msg = f": {raw_msg.decode('utf-8', errors='replace')}"
                raise RuntimeError(f"tabweave_fit failed with code {rc}{msg}")
        except Exception:
            self._lib.tabweave_destroy(handle)
            raise
        self._handle = handle
        self.n_features_ = n_cols
        self.n_features_in_ = n_cols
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

        if hasattr(self._lib, "tabweave_blend_weights_ex"):
            bw_buf = (ctypes.c_double * 11)()
            if self._lib.tabweave_blend_weights_ex(handle, bw_buf) == 0:
                self.blend_weights_ = {
                    name: float(bw_buf[i]) for i, name in enumerate(_BLEND_WEIGHT_NAMES_EX)
                }
            else:
                self.blend_weights_ = {}
        else:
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
        self.oof_mask_ = _compute_oof_mask(self.oof_predictions_)

    def _predict_raw(self, X):
        if not self._handle:
            raise RuntimeError("Model is not fitted yet")
        x_ptr, n_rows, n_cols, _x_keep = self._prepare_X(X, fit=False)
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
        x_ptr, n_rows, n_cols, _x_keep = self._prepare_X(X, fit=False)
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

    def _predict_with_se_raw(self, X):
        if not self._handle:
            raise RuntimeError("Model is not fitted yet")
        x_ptr, n_rows, n_cols, _x_keep = self._prepare_X(X, fit=False)
        if n_cols != self.n_features_:
            raise ValueError(f"Expected {self.n_features_} features, got {n_cols}")
        if _HAS_NUMPY:
            out = np.empty((n_rows, self.out_dim_), dtype=np.float64, order="F")
            se = np.empty(n_rows, dtype=np.float64)
            rc = self._lib.tabweave_predict_se(
                self._handle,
                x_ptr,
                n_rows,
                n_cols,
                out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                se.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
            if rc != 0:
                raise RuntimeError(f"tabweave_predict_se failed with code {rc}")
            preds = out.ravel() if self.out_dim_ == 1 else np.ascontiguousarray(out)
            return preds, se

        buf = (ctypes.c_double * (n_rows * self.out_dim_))()
        se_buf = (ctypes.c_double * n_rows)()
        rc = self._lib.tabweave_predict_se(
            self._handle, x_ptr, n_rows, n_cols, buf, se_buf
        )
        if rc != 0:
            raise RuntimeError(f"tabweave_predict_se failed with code {rc}")
        if self.out_dim_ == 1:
            preds = [float(buf[i]) for i in range(n_rows)]
        else:
            preds = [
                [float(buf[c * n_rows + i]) for c in range(self.out_dim_)]
                for i in range(n_rows)
            ]
        se_l = [float(se_buf[i]) for i in range(n_rows)]
        return preds, se_l


class TabWeaveRegressor(_SkRegressorMixin, _BaseTabWeave):
    _estimator_type = "regressor"

    def __init__(
        self,
        stage: int = 5,
        n_threads: int = 4,
        seed: int = 42,
        verbose: int = 0,
        max_depth: int = -1,
        max_leaves: int = -1,
        n_rounds: int = -1,
        tree_lr: float = -1.0,
        lambda_level: float = -1.0,
        subsample: float = -1.0,
        colsample: float = -1.0,
        hidden_dim: int = -1,
        trunk_lr: float = -1.0,
        weight_decay: float = -1.0,
        min_child_cnt: int = -1,
        enable_regime_gain: int = -1,
        regime_alpha: float = -1.0,
        lambda_l1: float = -1.0,
        min_split_t2: float = -1.0,
        colsample_bynode: float = -1.0,
        nystrom_bw_mult: float = -1.0,
        direct_hidden_dim: int = -1,
        k_pathways: int = -1,
        nn_wd_mult: float = -1.0,
        nn_dropout_mult: float = -1.0,
        obv_depth: int = -1,
        obv_rounds: int = -1,
        preset: str = "balanced",
        k_folds: int = -1,
        time_limit_sec: float = 0.0,
        surrogate_mode: bool = False,
        categorical_features: Optional[Any] = None,
        active_folds: int = -1,
        manifold_max_support: int = -1,
        smooth_nystrom_mult: float = -1.0,
        smooth_force_kernel: int = -1,
        smooth_lambda_mult: float = -1.0,
        smooth_max_pairs: int = -1,
        slope_lr: float = -1.0,
        lambda_slope: float = -1.0,
        min_child_hess: float = -1.0,
        tree_patience: int = -1,
        allow_dual_stream: int = -1,
        nn_n_layers: int = -1,
        nn_max_epochs: int = -1,
        nn_patience: int = -1,
        nn_batch_size: int = -1,
        nn_ple_bins: int = -1,
        nn_periodic_k_freq: int = -1,
        nn_label_smoothing: float = -1.0,
        nn_adam_beta2: float = -1.0,
        nn_allow_cycle2: int = -1,
        nn_use_qnorm: int = -1,
        glt_mode: int = -1,
        glt_n_landmarks: int = -1,
        glt_r_eval: int = -1,
        glt_top_k: int = -1,
        glt_tangent_dim: int = -1,
        glt_emb_dim: int = -1,
        glt_hidden_dim: int = -1,
        glt_max_steps: int = -1,
        glt_metric_lr: float = -1.0,
        glt_weight_decay: float = -1.0,
        glt_lambda_0: float = -1.0,
        glt_bw_mult: float = -1.0,
        glt_max_cliffs: int = -1,
        glt_n_heads: int = -1,
        glt_use_manifold_index: int = -1,
        glt_manifold_max_support: int = -1,
        refine_n_rounds: int = -1,
        refine_lr_mult: float = -1.0,
        blend_t_mult: float = -1.0,
        blend_pen_mult: float = -1.0,
        blend_prior_mode: int = -1,
        blend_gate_max: float = -1.0,
        blend_w_max: float = -1.0,
        cal_mode: int = -1,
        eval_metric_code: int = 0,
        nn_plr_sigma: float = -1.0,
        target_transform_mode: int = -1,
        nn_arch_mode: int = -1,
    ) -> None:
        super().__init__(
            task_type=0,
            stage=stage,
            n_threads=n_threads,
            seed=seed,
            use_ts_refinement=False,
            verbose=verbose,
            max_depth=max_depth,
            max_leaves=max_leaves,
            n_rounds=n_rounds,
            tree_lr=tree_lr,
            lambda_level=lambda_level,
            subsample=subsample,
            colsample=colsample,
            hidden_dim=hidden_dim,
            trunk_lr=trunk_lr,
            weight_decay=weight_decay,
            min_child_cnt=min_child_cnt,
            enable_regime_gain=enable_regime_gain,
            regime_alpha=regime_alpha,
            lambda_l1=lambda_l1,
            min_split_t2=min_split_t2,
            colsample_bynode=colsample_bynode,
            nystrom_bw_mult=nystrom_bw_mult,
            direct_hidden_dim=direct_hidden_dim,
            k_pathways=k_pathways,
            nn_wd_mult=nn_wd_mult,
            nn_dropout_mult=nn_dropout_mult,
            obv_depth=obv_depth,
            obv_rounds=obv_rounds,
            preset=preset,
            k_folds=k_folds,
            time_limit_sec=time_limit_sec,
            surrogate_mode=surrogate_mode,
            categorical_features=categorical_features,
            active_folds=active_folds,
            manifold_max_support=manifold_max_support,
            smooth_nystrom_mult=smooth_nystrom_mult,
            smooth_force_kernel=smooth_force_kernel,
            smooth_lambda_mult=smooth_lambda_mult,
            smooth_max_pairs=smooth_max_pairs,
            slope_lr=slope_lr,
            lambda_slope=lambda_slope,
            min_child_hess=min_child_hess,
            tree_patience=tree_patience,
            allow_dual_stream=allow_dual_stream,
            nn_n_layers=nn_n_layers,
            nn_max_epochs=nn_max_epochs,
            nn_patience=nn_patience,
            nn_batch_size=nn_batch_size,
            nn_ple_bins=nn_ple_bins,
            nn_periodic_k_freq=nn_periodic_k_freq,
            nn_label_smoothing=nn_label_smoothing,
            nn_adam_beta2=nn_adam_beta2,
            nn_allow_cycle2=nn_allow_cycle2,
            nn_use_qnorm=nn_use_qnorm,
            glt_mode=glt_mode,
            glt_n_landmarks=glt_n_landmarks,
            glt_r_eval=glt_r_eval,
            glt_top_k=glt_top_k,
            glt_tangent_dim=glt_tangent_dim,
            glt_emb_dim=glt_emb_dim,
            glt_hidden_dim=glt_hidden_dim,
            glt_max_steps=glt_max_steps,
            glt_metric_lr=glt_metric_lr,
            glt_weight_decay=glt_weight_decay,
            glt_lambda_0=glt_lambda_0,
            glt_bw_mult=glt_bw_mult,
            glt_max_cliffs=glt_max_cliffs,
            glt_n_heads=glt_n_heads,
            glt_use_manifold_index=glt_use_manifold_index,
            glt_manifold_max_support=glt_manifold_max_support,
            refine_n_rounds=refine_n_rounds,
            refine_lr_mult=refine_lr_mult,
            blend_t_mult=blend_t_mult,
            blend_pen_mult=blend_pen_mult,
            blend_prior_mode=blend_prior_mode,
            blend_gate_max=blend_gate_max,
            blend_w_max=blend_w_max,
            cal_mode=cal_mode,
            eval_metric_code=eval_metric_code,
            nn_plr_sigma=nn_plr_sigma,
            target_transform_mode=target_transform_mode,
            nn_arch_mode=nn_arch_mode,
        )

    def fit(self, X, y, sample_weight=None, X_val=None, y_val=None) -> "TabWeaveRegressor":
        self._fit_core(X, y, num_classes=1, sample_weight=sample_weight, X_val=X_val, y_val=y_val)
        return self

    def predict(self, X):
        return self._predict_raw(X)

    def predict_with_uncertainty(self, X):
        return self._predict_with_uncertainty_raw(X)

    def predict_with_se(self, X):
        return self._predict_with_se_raw(X)

    def score(self, X, y, sample_weight=None) -> float:
        preds = self.predict(X)
        if _HAS_NUMPY:
            yt = np.asarray(y, dtype=np.float64).ravel()
            pt = np.asarray(preds, dtype=np.float64).ravel()
            if yt.size == 0:
                return 0.0
            wt = np.asarray(sample_weight, dtype=np.float64).ravel() if sample_weight is not None else np.ones_like(yt)
            w_sum = float(wt.sum())
            if w_sum <= 0.0:
                return 0.0
            y_mean = float(np.dot(wt, yt) / w_sum)
            ss_res = float(np.dot(wt, (yt - pt) ** 2))
            ss_tot = float(np.dot(wt, (yt - y_mean) ** 2))
            if ss_tot <= 1e-18:
                return 0.0
            return 1.0 - ss_res / ss_tot
        yt = list(y)
        pt = list(preds)
        n = len(yt)
        if n == 0:
            return 0.0
        wt = [float(w) for w in sample_weight] if sample_weight is not None else [1.0] * n
        w_sum = sum(wt)
        if w_sum <= 0.0:
            return 0.0
        y_mean = sum(w * float(yi) for w, yi in zip(wt, yt)) / w_sum
        ss_res = sum(w * (float(yi) - float(pi)) ** 2 for w, yi, pi in zip(wt, yt, pt))
        ss_tot = sum(w * (float(yi) - y_mean) ** 2 for w, yi in zip(wt, yt))
        if ss_tot <= 1e-18:
            return 0.0
        return 1.0 - ss_res / ss_tot


class TabWeaveClassifier(_SkClassifierMixin, _BaseTabWeave):
    _estimator_type = "classifier"

    def __init__(
        self,
        stage: int = 5,
        n_threads: int = 4,
        seed: int = 42,
        use_ts_refinement: bool = True,
        verbose: int = 0,
        max_depth: int = -1,
        max_leaves: int = -1,
        n_rounds: int = -1,
        tree_lr: float = -1.0,
        lambda_level: float = -1.0,
        subsample: float = -1.0,
        colsample: float = -1.0,
        hidden_dim: int = -1,
        trunk_lr: float = -1.0,
        weight_decay: float = -1.0,
        min_child_cnt: int = -1,
        enable_regime_gain: int = -1,
        regime_alpha: float = -1.0,
        lambda_l1: float = -1.0,
        min_split_t2: float = -1.0,
        colsample_bynode: float = -1.0,
        nystrom_bw_mult: float = -1.0,
        direct_hidden_dim: int = -1,
        k_pathways: int = -1,
        nn_wd_mult: float = -1.0,
        nn_dropout_mult: float = -1.0,
        obv_depth: int = -1,
        obv_rounds: int = -1,
        preset: str = "balanced",
        k_folds: int = -1,
        time_limit_sec: float = 0.0,
        surrogate_mode: bool = False,
        categorical_features: Optional[Any] = None,
        active_folds: int = -1,
        manifold_max_support: int = -1,
        smooth_nystrom_mult: float = -1.0,
        smooth_force_kernel: int = -1,
        smooth_lambda_mult: float = -1.0,
        smooth_max_pairs: int = -1,
        slope_lr: float = -1.0,
        lambda_slope: float = -1.0,
        min_child_hess: float = -1.0,
        tree_patience: int = -1,
        allow_dual_stream: int = -1,
        nn_n_layers: int = -1,
        nn_max_epochs: int = -1,
        nn_patience: int = -1,
        nn_batch_size: int = -1,
        nn_ple_bins: int = -1,
        nn_periodic_k_freq: int = -1,
        nn_label_smoothing: float = -1.0,
        nn_adam_beta2: float = -1.0,
        nn_allow_cycle2: int = -1,
        nn_use_qnorm: int = -1,
        glt_mode: int = -1,
        glt_n_landmarks: int = -1,
        glt_r_eval: int = -1,
        glt_top_k: int = -1,
        glt_tangent_dim: int = -1,
        glt_emb_dim: int = -1,
        glt_hidden_dim: int = -1,
        glt_max_steps: int = -1,
        glt_metric_lr: float = -1.0,
        glt_weight_decay: float = -1.0,
        glt_lambda_0: float = -1.0,
        glt_bw_mult: float = -1.0,
        glt_max_cliffs: int = -1,
        glt_n_heads: int = -1,
        glt_use_manifold_index: int = -1,
        glt_manifold_max_support: int = -1,
        refine_n_rounds: int = -1,
        refine_lr_mult: float = -1.0,
        blend_t_mult: float = -1.0,
        blend_pen_mult: float = -1.0,
        blend_prior_mode: int = -1,
        blend_gate_max: float = -1.0,
        blend_w_max: float = -1.0,
        cal_mode: int = -1,
        eval_metric_code: int = 0,
        nn_plr_sigma: float = -1.0,
        target_transform_mode: int = -1,
        nn_arch_mode: int = -1,
    ) -> None:
        super().__init__(
            task_type=1,
            stage=stage,
            n_threads=n_threads,
            seed=seed,
            use_ts_refinement=use_ts_refinement,
            verbose=verbose,
            max_depth=max_depth,
            max_leaves=max_leaves,
            n_rounds=n_rounds,
            tree_lr=tree_lr,
            lambda_level=lambda_level,
            subsample=subsample,
            colsample=colsample,
            hidden_dim=hidden_dim,
            trunk_lr=trunk_lr,
            weight_decay=weight_decay,
            min_child_cnt=min_child_cnt,
            enable_regime_gain=enable_regime_gain,
            regime_alpha=regime_alpha,
            lambda_l1=lambda_l1,
            min_split_t2=min_split_t2,
            colsample_bynode=colsample_bynode,
            nystrom_bw_mult=nystrom_bw_mult,
            direct_hidden_dim=direct_hidden_dim,
            k_pathways=k_pathways,
            nn_wd_mult=nn_wd_mult,
            nn_dropout_mult=nn_dropout_mult,
            obv_depth=obv_depth,
            obv_rounds=obv_rounds,
            preset=preset,
            k_folds=k_folds,
            time_limit_sec=time_limit_sec,
            surrogate_mode=surrogate_mode,
            categorical_features=categorical_features,
            active_folds=active_folds,
            manifold_max_support=manifold_max_support,
            smooth_nystrom_mult=smooth_nystrom_mult,
            smooth_force_kernel=smooth_force_kernel,
            smooth_lambda_mult=smooth_lambda_mult,
            smooth_max_pairs=smooth_max_pairs,
            slope_lr=slope_lr,
            lambda_slope=lambda_slope,
            min_child_hess=min_child_hess,
            tree_patience=tree_patience,
            allow_dual_stream=allow_dual_stream,
            nn_n_layers=nn_n_layers,
            nn_max_epochs=nn_max_epochs,
            nn_patience=nn_patience,
            nn_batch_size=nn_batch_size,
            nn_ple_bins=nn_ple_bins,
            nn_periodic_k_freq=nn_periodic_k_freq,
            nn_label_smoothing=nn_label_smoothing,
            nn_adam_beta2=nn_adam_beta2,
            nn_allow_cycle2=nn_allow_cycle2,
            nn_use_qnorm=nn_use_qnorm,
            glt_mode=glt_mode,
            glt_n_landmarks=glt_n_landmarks,
            glt_r_eval=glt_r_eval,
            glt_top_k=glt_top_k,
            glt_tangent_dim=glt_tangent_dim,
            glt_emb_dim=glt_emb_dim,
            glt_hidden_dim=glt_hidden_dim,
            glt_max_steps=glt_max_steps,
            glt_metric_lr=glt_metric_lr,
            glt_weight_decay=glt_weight_decay,
            glt_lambda_0=glt_lambda_0,
            glt_bw_mult=glt_bw_mult,
            glt_max_cliffs=glt_max_cliffs,
            glt_n_heads=glt_n_heads,
            glt_use_manifold_index=glt_use_manifold_index,
            glt_manifold_max_support=glt_manifold_max_support,
            refine_n_rounds=refine_n_rounds,
            refine_lr_mult=refine_lr_mult,
            blend_t_mult=blend_t_mult,
            blend_pen_mult=blend_pen_mult,
            blend_prior_mode=blend_prior_mode,
            blend_gate_max=blend_gate_max,
            blend_w_max=blend_w_max,
            cal_mode=cal_mode,
            eval_metric_code=eval_metric_code,
            nn_plr_sigma=nn_plr_sigma,
            target_transform_mode=target_transform_mode,
            nn_arch_mode=nn_arch_mode,
        )
        self.classes_: List[Any] = []

    def _raw_to_proba(self, raw):
        if self.task_type == 1:
            if _HAS_NUMPY:
                p1 = np.asarray(raw, dtype=np.float64)
                return np.column_stack([1.0 - p1, p1])
            return [[1.0 - p, p] for p in raw]
        return raw

    def fit(self, X, y, sample_weight=None, X_val=None, y_val=None) -> "TabWeaveClassifier":
        if _HAS_NUMPY and (isinstance(y, np.ndarray) or hasattr(y, "to_numpy") or hasattr(y, "__array__")):
            arr = np.asarray(y)
            if arr.ndim == 2 and arr.shape[1] == 1:
                arr = arr[:, 0]
            elif arr.ndim != 1:
                raise ValueError("y must be 1-dimensional (or shape (n, 1))")
            if arr.dtype.kind in ("f", "c") and not np.all(np.isfinite(arr)):
                raise ValueError("y must not contain None, NaN, or Inf")
            if arr.dtype == object:
                for v in arr.tolist():
                    if v is None or (isinstance(v, float) and not math.isfinite(v)):
                        raise ValueError("y must not contain None, NaN, or Inf")
            uniq, y_idx = np.unique(arr, return_inverse=True)
            if uniq.size < 2:
                raise ValueError("TabWeaveClassifier requires at least 2 distinct classes in y")
            self.classes_ = np.asarray(uniq)
            yv_encoded = None
            xv_use = None
            if X_val is not None and y_val is not None:
                av = np.asarray(y_val)
                if av.ndim == 2 and av.shape[1] == 1:
                    av = av[:, 0]
                if av.ndim == 1 and av.size > 0:
                    pos = np.searchsorted(uniq, av)
                    valid_v = (pos < uniq.size) & (uniq[np.minimum(pos, uniq.size - 1)] == av)
                    if bool(np.all(valid_v)):
                        xv_use = X_val
                        yv_encoded = pos.astype(np.float64)
            if uniq.size == 2:
                self.task_type = 1
                self._fit_core(X, y_idx.astype(np.float64), num_classes=1, sample_weight=sample_weight, X_val=xv_use, y_val=yv_encoded)
                if self.oof_predictions_ is not None:
                    self.oof_predictions_ = self._raw_to_proba(self.oof_predictions_)
                    self.oof_mask_ = _compute_oof_mask(self.oof_predictions_)
            else:
                self.task_type = 2
                self._fit_core(X, y_idx.astype(np.float64), num_classes=int(uniq.size), sample_weight=sample_weight, X_val=xv_use, y_val=yv_encoded)
            return self
        y_list = list(y)
        for v in y_list:
            if v is None or (isinstance(v, float) and not math.isfinite(v)):
                raise ValueError("y must not contain None, NaN, or Inf")
        uniq = sorted(set(y_list))
        if len(uniq) < 2:
            raise ValueError("TabWeaveClassifier requires at least 2 distinct classes in y")
        self.classes_ = np.asarray(uniq) if _HAS_NUMPY else uniq
        yv_encoded = None
        xv_use = None
        if X_val is not None and y_val is not None:
            yv_list = list(y_val)
            cls_map_chk = {v: idx for idx, v in enumerate(uniq)}
            if yv_list and all(v in cls_map_chk for v in yv_list):
                xv_use = X_val
                yv_encoded = [float(cls_map_chk[v]) for v in yv_list]
        if len(uniq) == 2:
            self.task_type = 1
            y_bin = [1.0 if v == uniq[-1] else 0.0 for v in y_list]
            self._fit_core(X, y_bin, num_classes=1, sample_weight=sample_weight, X_val=xv_use, y_val=yv_encoded)
            if self.oof_predictions_ is not None:
                self.oof_predictions_ = self._raw_to_proba(self.oof_predictions_)
                self.oof_mask_ = _compute_oof_mask(self.oof_predictions_)
        else:
            self.task_type = 2
            cls_map = {v: idx for idx, v in enumerate(uniq)}
            y_mc = [float(cls_map[v]) for v in y_list]
            self._fit_core(X, y_mc, num_classes=len(uniq), sample_weight=sample_weight, X_val=xv_use, y_val=yv_encoded)
        return self

    def predict_proba(self, X):
        return self._raw_to_proba(self._predict_raw(X))

    def predict_with_uncertainty(self, X):
        raw, tstd, nstd = self._predict_with_uncertainty_raw(X)
        return self._raw_to_proba(raw), tstd, nstd

    def predict_with_se(self, X):
        raw, se = self._predict_with_se_raw(X)
        return self._raw_to_proba(raw), se

    def predict(self, X):
        probs = self.predict_proba(X)
        if _HAS_NUMPY:
            idx = np.argmax(probs, axis=1)
            return np.asarray([self.classes_[int(i)] for i in idx])
        return [self.classes_[max(range(len(r)), key=lambda c: r[c])] for r in probs]

    def score(self, X, y, sample_weight=None) -> float:
        preds = self.predict(X)
        if _HAS_NUMPY:
            yt = np.asarray(y)
            pt = np.asarray(preds)
            if yt.size == 0:
                return 0.0
            wt = np.asarray(sample_weight, dtype=np.float64).ravel() if sample_weight is not None else np.ones(yt.size, dtype=np.float64)
            w_sum = float(wt.sum())
            if w_sum <= 0.0:
                return 0.0
            return float(np.dot(wt, (yt == pt).astype(np.float64)) / w_sum)
        preds = list(preds)
        yt = list(y)
        n = len(yt)
        if n == 0:
            return 0.0
        wt = [float(w) for w in sample_weight] if sample_weight is not None else [1.0] * n
        w_sum = sum(wt)
        if w_sum <= 0.0:
            return 0.0
        return sum(w for w, a, b in zip(wt, yt, preds) if a == b) / w_sum


def tabweave_mbo_search_space() -> Dict[str, Dict[str, Any]]:
    """Compact 10D continuous/log search space aligned with R tabweave_mbo."""
    return {
        "tree_lr": {"type": "float", "lower": 0.02, "upper": 0.14, "log": True},
        "max_depth": {"type": "int", "lower": 4, "upper": 10},
        "max_leaves": {"type": "int", "lower": 16, "upper": 128},
        "lambda_level": {"type": "float", "lower": 0.5, "upper": 12.0, "log": True},
        "lambda_l1": {"type": "float", "lower": 0.0, "upper": 1.5, "log": False},
        "min_split_t2": {"type": "float", "lower": 0.6, "upper": 2.5, "log": True},
        "colsample_bynode": {"type": "float", "lower": 0.45, "upper": 1.0, "log": False},
        "regime_alpha": {"type": "float", "lower": 0.0, "upper": 1.0, "log": False},
        "trunk_lr": {"type": "float", "lower": 3e-3, "upper": 2.5e-2, "log": True},
        "nn_wd_mult": {"type": "float", "lower": 0.25, "upper": 4.0, "log": True},
    }


def tabweave_tabarena_search_space() -> Dict[str, Dict[str, Any]]:
    """Safe, coupled 30D multi-stage portfolio search space (OOF-overfitters removed)."""
    return {
        # Stage 1: SmoothBase
        "nystrom_bw_mult": {"type": "float", "lower": 0.5, "upper": 2.0, "log": True},
        "smooth_nystrom_mult": {"type": "categorical", "choices": [0.0, 0.5, 1.0, 1.5]},
        "smooth_lambda_mult": {"type": "float", "lower": 0.25, "upper": 4.0, "log": True},
        # Stage 2: Wave 1 Trees (no depth 3 stumps)
        "tree_lr": {"type": "float", "lower": 0.025, "upper": 0.12, "log": True},
        "max_depth": {"type": "int", "lower": 4, "upper": 9},
        "max_leaves": {"type": "int", "lower": 12, "upper": 160},
        "lambda_level": {"type": "float", "lower": 0.2, "upper": 8.0, "log": True},
        "lambda_l1": {"type": "float", "lower": 0.0, "upper": 1.2, "log": False},
        "min_split_t2": {"type": "float", "lower": 0.15, "upper": 2.2, "log": True},
        "min_child_hess": {"type": "float", "lower": 0.5, "upper": 12.0, "log": True},
        "subsample": {"type": "float", "lower": 0.65, "upper": 1.0, "log": False},
        "colsample_bynode": {"type": "float", "lower": 0.50, "upper": 1.0, "log": False},
        "enable_regime_gain": {"type": "categorical", "choices": [0, 1]},
        "regime_alpha": {"type": "float", "lower": 0.0, "upper": 0.90, "log": False},
        "obv_depth": {"type": "int", "lower": 4, "upper": 7},
        # Stage 3: Neural Trunks (RealTabM-v2)
        "direct_hidden_dim": {"type": "categorical", "choices": [128, 192, 256, 384]},
        "k_pathways": {"type": "categorical", "choices": [8, 16, 24, 32]},
        "nn_n_layers": {"type": "categorical", "choices": [2, 3]},
        "nn_ple_bins": {"type": "categorical", "choices": [8, 12, 16, 24]},
        "nn_label_smoothing": {"type": "categorical", "choices": [-1.0, 0.0]},
        "nn_use_qnorm": {"type": "categorical", "choices": [0, 1]},
        "nn_plr_sigma": {"type": "float", "lower": 0.03, "upper": 1.5, "log": True},
        "trunk_lr": {"type": "float", "lower": 1.5e-3, "upper": 1.5e-2, "log": True},
        "nn_wd_mult": {"type": "float", "lower": 0.15, "upper": 3.0, "log": True},
        "nn_dropout_mult": {"type": "float", "lower": 0.0, "upper": 1.2, "log": False},
        # Stage 4a: Embedded GLT / WeaveICL
        "glt_r_eval": {"type": "categorical", "choices": [1024, 2048, 4096]},
        "glt_top_k": {"type": "categorical", "choices": [32, 64, 96]},
        "glt_bw_mult": {"type": "float", "lower": 0.5, "upper": 2.0, "log": True},
        "glt_lambda_0": {"type": "float", "lower": 0.15, "upper": 6.0, "log": True},
        "glt_tangent_dim": {"type": "categorical", "choices": [0, 4, 8]},
        # Stage 4b: RefineTrees
        "refine_lr_mult": {"type": "float", "lower": 0.5, "upper": 2.0, "log": True},
    }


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
        assert len(mod.blend_weights_) == 11 and set(mod.blend_weights_.keys()) == set(_BLEND_WEIGHT_NAMES_EX)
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

    # Wave 6A/6B checks: get_params / set_params / search spaces / explicit categorical_features
    assert set(tabweave_mbo_search_space().keys()) and len(tabweave_mbo_search_space()) == 10
    assert len(tabweave_tabarena_search_space()) == 31
    assert len(glt_tabarena_search_space()) == 12
    params_check = reg.get_params()
    assert "colsample_bynode" in params_check and "categorical_features" in params_check
    reg_cfg = TabWeaveRegressor(stage=5, n_threads=2, seed=42, colsample_bynode=0.75, obv_rounds=0)
    reg_cfg.set_params(nn_wd_mult=1.5, k_pathways=4, categorical_features=[])
    assert reg_cfg.get_params()["nn_wd_mult"] == 1.5
    reg_cfg.fit(X_tr, y_tr)
    p_cfg = reg_cfg.predict(X_te)
    assert reg_cfg.score(X_te, y_te) > 0.70 and len(p_cfg) == len(X_te)

    # Pure-list explicit nominal categorical feature check + pickle parity
    X_cat_tr = [
        [float(i % 5), rng.gauss(0.0, 1.0), rng.gauss(0.0, 1.0)] for i in range(180)
    ]
    y_cat_tr = [
        (2.5 if r[0] in (1.0, 3.0) else -1.5) + r[1] + 0.3 * rng.gauss(0.0, 1.0)
        for r in X_cat_tr
    ]
    X_cat_te = [[1.0, 0.5, 0.0], [3.0, 0.5, 0.0], [2.0, 0.5, 0.0], [99.0, 0.5, 0.0]]
    cat_m = TabWeaveRegressor(stage=5, n_threads=2, seed=42, categorical_features=[0]).fit(
        X_cat_tr, y_cat_tr
    )
    p_cat = cat_m.predict(X_cat_te)
    assert p_cat[0] > p_cat[2] + 1.5 and p_cat[1] > p_cat[2] + 1.5 and math.isfinite(p_cat[3])
    cat_m_pkl = pickle.loads(pickle.dumps(cat_m))
    assert _max_abs_diff(p_cat, cat_m_pkl.predict(X_cat_te)) == 0.0
    cat_m_pkl.close()
    cat_m.close()

    try:
        import pandas as pd  # type: ignore

        df_tr = pd.DataFrame(
            {
                "color": pd.Categorical(["red", "blue", "green", "yellow"] * 45),
                "city": ["ny", "la", "sf", "chi", "bos"] * 36,
                "num": [r[0] for r in X_tr[:180]],
            }
        )
        y_df = [
            (2.0 if c in ("red", "green") else -1.0) + 0.8 * x
            for c, x in zip(df_tr["color"], df_tr["num"])
        ]
        df_te = pd.DataFrame(
            {
                "color": pd.Categorical(["red", "blue", "unseen_color"]),
                "city": ["ny", "unseen_city", "sf"],
                "num": [0.5, 0.5, 0.5],
            }
        )
        df_m = TabWeaveRegressor(stage=5, n_threads=2, seed=42).fit(df_tr, y_df)
        assert df_m.cat_col_indices_ == [0, 1]
        p_df = df_m.predict(df_te)
        assert p_df[0] > p_df[1] + 1.0 and math.isfinite(float(p_df[2]))
        df_m_pkl = pickle.loads(pickle.dumps(df_m))
        assert _max_abs_diff(p_df, df_m_pkl.predict(df_te)) == 0.0
        df_m_pkl.close()
        df_m.close()
    except ImportError:
        pass

    # Wave 6C checks: preset="fast", k_folds=3, time_limit_sec, surrogate_mode + predict_with_se
    fast_m = TabWeaveRegressor(
        stage=5, n_threads=2, seed=42, preset="fast", k_folds=3
    ).fit(X_tr, y_tr)
    p_fast, se_fast = fast_m.predict_with_se(X_te)
    assert len(p_fast) == len(X_te) and len(se_fast) == len(X_te)
    assert all(math.isfinite(float(v)) and float(v) > 0.0 for v in se_fast)
    assert fast_m.score(X_te, y_te) > 0.70

    tl_m = TabWeaveRegressor(
        stage=5, n_threads=2, seed=42, time_limit_sec=0.002
    ).fit(X_tr, y_tr)
    p_tl, se_tl = tl_m.predict_with_se(X_te)
    assert len(p_tl) == len(X_te) and all(math.isfinite(float(v)) for v in p_tl)
    assert all(math.isfinite(float(v)) and float(v) > 0.0 for v in se_tl)

    X_sur = [
        [-1.0 + 2.0 * (i / 15.0), math.sin(i * 0.7), float(i % 3)]
        for i in range(16)
    ]
    y_sur = [
        (r[0] - 0.3) ** 2 + 0.5 * r[1] + (0.6 if r[2] == 1.0 else -0.4)
        for r in X_sur
    ]
    X_near = [X_sur[3], X_sur[10]]
    X_far = [[6.0, 5.0, 9.0], [-7.0, -4.0, 8.0]]
    sur_m = TabWeaveRegressor(
        stage=3, n_threads=2, seed=42, surrogate_mode=True, categorical_features=[2]
    ).fit(X_sur, y_sur)
    pn, sn = sur_m.predict_with_se(X_near)
    pf, sf = sur_m.predict_with_se(X_far)
    assert sum(sf) / len(sf) > sum(sn) / len(sn)
    sur_pkl = pickle.loads(pickle.dumps(sur_m))
    pf_pkl, sf_pkl = sur_pkl.predict_with_se(X_far)
    assert _max_abs_diff(pf, pf_pkl) == 0.0 and _max_abs_diff(sf, sf_pkl) == 0.0
    sur_pkl.close()
    sur_m.close()
    fast_m.close()
    tl_m.close()

    print(
        f"[Python Smoke Test] RMSE={rmse:.4f}, BinAcc={acc:.4f} (T_scale={clf.temp_scale_:.3f}), "
        f"McAcc={mc_acc:.4f} (T_scale={mc.temp_scale_:.3f}), imp_len={len(clf.feature_importances_)}, "
        f"Wave5C+6A/6B+6C(preset/tl/surrogate/se)=OK"
    )

    # Standalone GLT smoke checks
    glt_reg = GLTRegressor(n_threads=2, seed=42).fit(X_tr, y_tr)
    glt_p, glt_se, glt_neff = glt_reg.predict_with_se(X_te, return_neff=True)
    glt_rmse = math.sqrt(sum((a - b) ** 2 for a, b in zip(y_te, glt_p)) / len(y_te))
    assert glt_rmse < 0.85 and len(glt_se) == len(X_te) and len(glt_neff) == len(X_te)
    assert all(math.isfinite(float(v)) and float(v) > 0.0 for v in glt_se)
    assert glt_reg.oof_predictions_ is not None and len(glt_reg.oof_predictions_) == len(X_tr)
    assert glt_reg.oof_neff_ is not None and len(glt_reg.oof_neff_) == len(X_tr)

    glt_bin = GLTClassifier(n_threads=2, seed=42).fit(X_tr, yc_tr)
    glt_acc = glt_bin.score(X_te, yc_te)
    assert glt_acc > 0.80 and len(glt_bin.oof_predictions_[0]) == 2

    glt_mc = GLTClassifier(n_threads=2, seed=42).fit(X_tr, ym_tr)
    glt_mc_acc = glt_mc.score(X_te, ym_te)
    assert glt_mc_acc > 0.72 and len(glt_mc.oof_predictions_[0]) == 3

    glt_pkl = pickle.loads(pickle.dumps(glt_reg))
    assert _max_abs_diff(glt_p, glt_pkl.predict(X_te)) == 0.0
    glt_pkl.close()
    glt_reg.close()
    glt_bin.close()
    glt_mc.close()

    try:
        import pandas as pd  # type: ignore

        angles = [0.0, 1.5, 2.7, 3.3, 4.8, 6.2]
        df_numcat_tr = pd.DataFrame(
            {
                "angle": pd.Categorical([angles[i % len(angles)] for i in range(180)]),
                "label": pd.Categorical([["a", "b", "c"][i % 3] for i in range(180)]),
                "x": [r[0] for r in X_tr[:180]],
            }
        )
        y_numcat_tr = [
            0.9 * float(a) + (1.2 if l == "b" else -0.4) + 0.5 * x
            for a, l, x in zip(df_numcat_tr["angle"], df_numcat_tr["label"], df_numcat_tr["x"])
        ]
        df_numcat_te = pd.DataFrame(
            {
                "angle": pd.Categorical([1.5, 4.8, 3.3]),
                "label": pd.Categorical(["a", "b", "c"]),
                "x": [0.2, -0.3, 0.5],
            }
        )
        glt_nc = GLTRegressor(n_threads=2, seed=42).fit(df_numcat_tr, y_numcat_tr)
        assert glt_nc._glt_numeric_cat_cols_ == [0]
        assert glt_nc.cat_col_indices_ == [1]
        p_nc = glt_nc.predict(df_numcat_te)
        assert p_nc[1] > p_nc[0] + 1.0 and all(math.isfinite(float(v)) for v in p_nc)
        glt_nc_pkl = pickle.loads(pickle.dumps(glt_nc))
        assert _max_abs_diff(p_nc, glt_nc_pkl.predict(df_numcat_te)) == 0.0
        glt_nc_pkl.close()
        glt_nc.close()
    except ImportError:
        pass

    print(f"[Python GLT Smoke Test] RMSE={glt_rmse:.4f}, BinAcc={glt_acc:.4f}, McAcc={glt_mc_acc:.4f}, GLTV1+SE+Neff=OK")


class _BaseGLT(_SkBaseEstimator):
    def __init__(
        self,
        task_type: int = 0,
        n_threads: int = 4,
        seed: int = 42,
        use_ts_refinement: bool = True,
        verbose: int = 0,
        n_landmarks: int = -1,
        top_k: int = -1,
        tangent_dim: int = -1,
        emb_dim: int = -1,
        hidden_dim: int = -1,
        max_steps: int = -1,
        metric_lr: float = -1.0,
        weight_decay: float = -1.0,
        lambda_0: float = -1.0,
        bw_mult: float = -1.0,
        max_cliffs: int = -1,
        n_heads: int = -1,
        preset: str = "balanced",
        k_folds: int = -1,
        time_limit_sec: float = 0.0,
        surrogate_mode: bool = False,
        categorical_features: Optional[Any] = None,
        active_folds: int = -1,
        r_eval: int = -1,
        manifold_max_support: int = -1,
        use_manifold_index: int = -1,
    ) -> None:
        self.task_type = task_type
        self.n_threads = n_threads
        self.seed = seed
        self.use_ts_refinement = use_ts_refinement
        self.verbose = verbose
        self.n_landmarks = n_landmarks
        self.top_k = top_k
        self.tangent_dim = tangent_dim
        self.emb_dim = emb_dim
        self.hidden_dim = hidden_dim
        self.max_steps = max_steps
        self.metric_lr = metric_lr
        self.weight_decay = weight_decay
        self.lambda_0 = lambda_0
        self.bw_mult = bw_mult
        self.max_cliffs = max_cliffs
        self.n_heads = n_heads
        self.preset = preset
        self.k_folds = k_folds
        self.time_limit_sec = time_limit_sec
        self.surrogate_mode = surrogate_mode
        self.categorical_features = categorical_features
        self.active_folds = active_folds
        self.r_eval = r_eval
        self.manifold_max_support = manifold_max_support
        self.use_manifold_index = use_manifold_index
        self._lib = _get_lib().lib
        self._handle: Optional[int] = None
        self.n_features_: int = 0
        self.n_features_in_: int = 0
        self.out_dim_: int = 1
        self.temp_scale_: float = 1.0
        self.feature_importances_: Any = []
        self.oof_predictions_: Any = None
        self.oof_mask_: Any = None
        self.oof_neff_: Any = None
        self.feature_names_: Optional[List[str]] = None
        self._df_columns_: Optional[List[Any]] = None
        self.cat_col_indices_: List[int] = []
        self.cat_categories_: Dict[int, Dict[Any, int]] = {}
        self._glt_numeric_cat_cols_: List[int] = []

    _get_param_names = classmethod(_BaseTabWeave._get_param_names.__func__)
    get_params = _BaseTabWeave.get_params
    set_params = _BaseTabWeave.set_params
    _resolve_cat_indices = _BaseTabWeave._resolve_cat_indices

    def _prepare_X(self, X, fit: bool):
        if fit:
            self._glt_numeric_cat_cols_ = []
            if hasattr(X, "iloc") and hasattr(X, "dtypes") and self.categorical_features is None:
                n_cols = X.shape[1]
                for j in range(n_cols):
                    if str(X.dtypes.iloc[j]).lower() == "category" and hasattr(X.iloc[:, j], "cat"):
                        cats = [v for v in X.iloc[:, j].cat.categories if not _is_missing_scalar(v)]
                        if len(cats) >= 4:
                            all_num = True
                            has_frac = False
                            for v in cats:
                                if isinstance(v, bool):
                                    all_num = False
                                    break
                                try:
                                    fv = float(v)
                                except (TypeError, ValueError):
                                    all_num = False
                                    break
                                if not math.isfinite(fv):
                                    all_num = False
                                    break
                                if abs(fv - round(fv)) > 1e-6:
                                    has_frac = True
                            if all_num and has_frac:
                                self._glt_numeric_cat_cols_.append(j)
        if getattr(self, "_glt_numeric_cat_cols_", None) and hasattr(X, "iloc"):
            X = X.copy()
            n_cols = X.shape[1]
            for j in self._glt_numeric_cat_cols_:
                if 0 <= j < n_cols:
                    ser = X.iloc[:, j]
                    try:
                        if _HAS_NUMPY:
                            arr_f = np.asarray(ser.astype(float), dtype=np.float64)
                            arr_f = np.where(np.isfinite(arr_f), arr_f, np.nan)
                        else:
                            arr_f = [
                                (fv if math.isfinite(fv) else math.nan)
                                for fv in (float(v) for v in ser.tolist())
                            ]
                    except (TypeError, ValueError):
                        vals_out: List[float] = []
                        for v in ser.tolist():
                            if _is_missing_scalar(v) or isinstance(v, bool):
                                vals_out.append(math.nan)
                            else:
                                try:
                                    fv = float(v)
                                except (TypeError, ValueError):
                                    fv = math.nan
                                vals_out.append(fv if math.isfinite(fv) else math.nan)
                        arr_f = np.asarray(vals_out, dtype=np.float64) if _HAS_NUMPY else vals_out
                    if hasattr(X, "isetitem"):
                        X.isetitem(j, arr_f)
                    else:
                        X[X.columns[j]] = arr_f
        return _BaseTabWeave._prepare_X(self, X, fit=fit)

    __copy__ = _BaseTabWeave.__copy__
    __deepcopy__ = _BaseTabWeave.__deepcopy__
    save = _BaseTabWeave.save

    @classmethod
    def load(cls, path):
        with open(path, "rb") as f:
            obj = pickle.load(f)
        if not isinstance(obj, cls):
            raise TypeError(f"Expected {cls.__name__}, got {type(obj).__name__}")
        return obj

    def __del__(self) -> None:
        self.close()

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.glt_destroy(self._handle)
            self._handle = None

    def _free(self) -> None:
        self.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def to_bytes(self) -> bytes:
        if not self._handle:
            raise RuntimeError("GLT model is not fitted yet")
        buf_ptr = ctypes.POINTER(ctypes.c_uint8)()
        length = ctypes.c_size_t(0)
        rc = self._lib.glt_serialize(self._handle, ctypes.byref(buf_ptr), ctypes.byref(length))
        try:
            if rc != 0 or not buf_ptr or int(length.value) == 0:
                raise RuntimeError(f"glt_serialize failed with code {rc}")
            return ctypes.string_at(buf_ptr, int(length.value))
        finally:
            if buf_ptr:
                self._lib.tabweave_free_buffer(buf_ptr)

    def _restore_from_bytes(self, blob: bytes) -> None:
        self.close()
        if not isinstance(blob, (bytes, bytearray, memoryview)) or len(blob) < 16:
            raise ValueError("Serialized GLT payload must be >= 16 bytes")
        raw = bytes(blob)
        arr = (ctypes.c_uint8 * len(raw)).from_buffer_copy(raw)
        h = self._lib.glt_deserialize(arr, ctypes.c_size_t(len(raw)))
        if not h:
            raise RuntimeError("glt_deserialize failed (corrupt or incompatible blob)")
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

    def _fit_core(self, X, y, num_classes: int, sample_weight=None, X_val=None, y_val=None) -> None:
        self.close()
        x_ptr, n_rows, n_cols, _x_keep = self._prepare_X(X, fit=True)
        y_ptr, n_y, _y_keep = _to_double_vec(y)
        if n_y != n_rows:
            raise ValueError(f"y length ({n_y}) != X rows ({n_rows})")
        w_ptr = None
        _w_keep = None
        if sample_weight is not None:
            w_ptr, n_w, _w_keep = _to_double_vec(sample_weight)
            if n_w != n_rows:
                raise ValueError(f"sample_weight length ({n_w}) != X rows ({n_rows})")
        xv_ptr = None
        yv_ptr = None
        n_val = 0
        _xv_keep = None
        _yv_keep = None
        if X_val is not None and y_val is not None:
            xv_ptr, n_val_x, n_cols_v, _xv_keep = self._prepare_X(X_val, fit=False)
            yv_ptr, n_val_y, _yv_keep = _to_double_vec(y_val)
            if n_cols_v == n_cols and n_val_x == n_val_y and n_val_x >= 16:
                n_val = n_val_x

        handle = self._lib.glt_create(int(self.task_type), int(num_classes), int(self.n_threads), int(self.seed))
        if not handle:
            raise RuntimeError("glt_create failed")
        try:
            self._lib.glt_set_params(
                handle,
                int(self.n_landmarks), int(self.top_k), int(self.tangent_dim),
                int(self.emb_dim), int(self.hidden_dim), int(self.max_steps),
                float(self.metric_lr), float(self.weight_decay),
                float(self.lambda_0), float(self.bw_mult),
                int(self.max_cliffs), int(self.n_heads),
            )
            self._lib.glt_set_metric(handle, 1 if (self.use_ts_refinement and self.task_type != 0) else 0)
            self._lib.glt_set_verbose(handle, int(self.verbose), None)
            self._lib.glt_set_runtime_options(
                handle, _parse_preset(self.preset), int(self.k_folds),
                float(self.time_limit_sec), 1 if self.surrogate_mode else 0,
            )
            self._lib.glt_set_active_folds(handle, int(self.active_folds))
            for opt_name in _GLT_EXTRA_INT_OPTS:
                opt_val = getattr(self, opt_name, -1)
                if opt_val is not None:
                    rc_opt = self._lib.glt_set_int_option(
                        handle, opt_name.encode("utf-8"), int(opt_val)
                    )
                    if rc_opt != 0:
                        raise ValueError(f"Invalid GLT int option {opt_name!r}={opt_val!r} (code {rc_opt})")
            if self.cat_col_indices_:
                cc_arr = (ctypes.c_int * len(self.cat_col_indices_))(*self.cat_col_indices_)
                self._lib.glt_set_categorical_cols(handle, cc_arr, len(self.cat_col_indices_))
            if n_val > 0 and xv_ptr is not None and yv_ptr is not None:
                rc = self._lib.glt_fit_with_val(handle, x_ptr, y_ptr, w_ptr, n_rows, n_cols, xv_ptr, yv_ptr, n_val)
            elif w_ptr is not None:
                rc = self._lib.glt_fit_weighted(handle, x_ptr, y_ptr, w_ptr, n_rows, n_cols)
            else:
                rc = self._lib.glt_fit(handle, x_ptr, y_ptr, n_rows, n_cols)
            if rc != 0:
                raise RuntimeError(f"glt_fit failed with code {rc}")
        except Exception:
            self._lib.glt_destroy(handle)
            raise
        self._handle = handle
        self.n_features_ = n_cols
        self.n_features_in_ = n_cols
        self.out_dim_ = int(self._lib.glt_out_dim(handle))
        self.temp_scale_ = float(self._lib.glt_temp_scale(handle))

        imp_buf = (ctypes.c_double * n_cols)()
        if self._lib.glt_importances(handle, imp_buf, n_cols) == 0:
            vals = [float(imp_buf[j]) for j in range(n_cols)]
            self.feature_importances_ = np.asarray(vals, dtype=np.float64) if _HAS_NUMPY else vals
        else:
            self.feature_importances_ = []

        n_oof = int(self._lib.glt_n_train(handle))
        if n_oof == n_rows and self.out_dim_ > 0:
            if _HAS_NUMPY:
                oof_arr = np.empty((n_rows, self.out_dim_), dtype=np.float64, order="F")
                if self._lib.glt_get_oof(handle, oof_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), n_rows, self.out_dim_) == 0:
                    self.oof_predictions_ = oof_arr.ravel() if self.out_dim_ == 1 else np.ascontiguousarray(oof_arr)
                else:
                    self.oof_predictions_ = None
                neff_arr = np.empty(n_rows, dtype=np.float64)
                if self._lib.glt_get_oof_neff(handle, neff_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), n_rows) == 0:
                    self.oof_neff_ = neff_arr
                else:
                    self.oof_neff_ = None
            else:
                oof_buf = (ctypes.c_double * (n_rows * self.out_dim_))()
                if self._lib.glt_get_oof(handle, oof_buf, n_rows, self.out_dim_) == 0:
                    if self.out_dim_ == 1:
                        self.oof_predictions_ = [float(oof_buf[i]) for i in range(n_rows)]
                    else:
                        self.oof_predictions_ = [[float(oof_buf[c * n_rows + i]) for c in range(self.out_dim_)] for i in range(n_rows)]
                else:
                    self.oof_predictions_ = None
                neff_buf = (ctypes.c_double * n_rows)()
                if self._lib.glt_get_oof_neff(handle, neff_buf, n_rows) == 0:
                    self.oof_neff_ = [float(neff_buf[i]) for i in range(n_rows)]
                else:
                    self.oof_neff_ = None
        else:
            self.oof_predictions_ = None
            self.oof_neff_ = None
        self.oof_mask_ = _compute_oof_mask(self.oof_predictions_)

    def _predict_raw(self, X):
        if not self._handle:
            raise RuntimeError("GLT model is not fitted yet")
        x_ptr, n_rows, n_cols, _x_keep = self._prepare_X(X, fit=False)
        if n_cols != self.n_features_:
            raise ValueError(f"Expected {self.n_features_} features, got {n_cols}")
        if _HAS_NUMPY:
            out = np.empty((n_rows, self.out_dim_), dtype=np.float64, order="F")
            rc = self._lib.glt_predict(self._handle, x_ptr, n_rows, n_cols, out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
            if rc != 0:
                raise RuntimeError(f"glt_predict failed with code {rc}")
            return out.ravel() if self.out_dim_ == 1 else np.ascontiguousarray(out)
        buf = (ctypes.c_double * (n_rows * self.out_dim_))()
        rc = self._lib.glt_predict(self._handle, x_ptr, n_rows, n_cols, buf)
        if rc != 0:
            raise RuntimeError(f"glt_predict failed with code {rc}")
        if self.out_dim_ == 1:
            return [float(buf[i]) for i in range(n_rows)]
        return [[float(buf[c * n_rows + i]) for c in range(self.out_dim_)] for i in range(n_rows)]

    def _predict_with_se_raw(self, X, return_neff: bool = False):
        if not self._handle:
            raise RuntimeError("GLT model is not fitted yet")
        x_ptr, n_rows, n_cols, _x_keep = self._prepare_X(X, fit=False)
        if n_cols != self.n_features_:
            raise ValueError(f"Expected {self.n_features_} features, got {n_cols}")
        if _HAS_NUMPY:
            out = np.empty((n_rows, self.out_dim_), dtype=np.float64, order="F")
            se = np.empty(n_rows, dtype=np.float64)
            neff = np.empty(n_rows, dtype=np.float64) if return_neff else None
            rc = self._lib.glt_predict_se(
                self._handle, x_ptr, n_rows, n_cols,
                out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                se.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                neff.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if neff is not None else None,
            )
            if rc != 0:
                raise RuntimeError(f"glt_predict_se failed with code {rc}")
            preds = out.ravel() if self.out_dim_ == 1 else np.ascontiguousarray(out)
            return (preds, se, neff) if return_neff else (preds, se)
        buf = (ctypes.c_double * (n_rows * self.out_dim_))()
        se_buf = (ctypes.c_double * n_rows)()
        neff_buf = (ctypes.c_double * n_rows)() if return_neff else None
        rc = self._lib.glt_predict_se(self._handle, x_ptr, n_rows, n_cols, buf, se_buf, neff_buf)
        if rc != 0:
            raise RuntimeError(f"glt_predict_se failed with code {rc}")
        preds = ([float(buf[i]) for i in range(n_rows)] if self.out_dim_ == 1
                 else [[float(buf[c * n_rows + i]) for c in range(self.out_dim_)] for i in range(n_rows)])
        se_l = [float(se_buf[i]) for i in range(n_rows)]
        if return_neff:
            return preds, se_l, [float(neff_buf[i]) for i in range(n_rows)]
        return preds, se_l


class GLTRegressor(_SkRegressorMixin, _BaseGLT):
    _estimator_type = "regressor"

    def __init__(
        self,
        n_threads: int = 4,
        seed: int = 42,
        verbose: int = 0,
        n_landmarks: int = -1,
        top_k: int = -1,
        tangent_dim: int = -1,
        emb_dim: int = -1,
        hidden_dim: int = -1,
        max_steps: int = -1,
        metric_lr: float = -1.0,
        weight_decay: float = -1.0,
        lambda_0: float = -1.0,
        bw_mult: float = -1.0,
        max_cliffs: int = -1,
        n_heads: int = -1,
        preset: str = "balanced",
        k_folds: int = -1,
        time_limit_sec: float = 0.0,
        surrogate_mode: bool = False,
        categorical_features: Optional[Any] = None,
        active_folds: int = -1,
        r_eval: int = -1,
        manifold_max_support: int = -1,
        use_manifold_index: int = -1,
    ) -> None:
        super().__init__(
            task_type=0,
            n_threads=n_threads,
            seed=seed,
            use_ts_refinement=False,
            verbose=verbose,
            n_landmarks=n_landmarks,
            top_k=top_k,
            tangent_dim=tangent_dim,
            emb_dim=emb_dim,
            hidden_dim=hidden_dim,
            max_steps=max_steps,
            metric_lr=metric_lr,
            weight_decay=weight_decay,
            lambda_0=lambda_0,
            bw_mult=bw_mult,
            max_cliffs=max_cliffs,
            n_heads=n_heads,
            preset=preset,
            k_folds=k_folds,
            time_limit_sec=time_limit_sec,
            surrogate_mode=surrogate_mode,
            categorical_features=categorical_features,
            active_folds=active_folds,
            r_eval=r_eval,
            manifold_max_support=manifold_max_support,
            use_manifold_index=use_manifold_index,
        )

    def fit(self, X, y, sample_weight=None, X_val=None, y_val=None) -> "GLTRegressor":
        self._fit_core(X, y, num_classes=1, sample_weight=sample_weight, X_val=X_val, y_val=y_val)
        return self

    def predict(self, X):
        return self._predict_raw(X)

    def predict_with_se(self, X, return_neff: bool = False):
        return self._predict_with_se_raw(X, return_neff=return_neff)

    def predict_mean_and_std(self, X):
        return self._predict_with_se_raw(X, return_neff=False)

    def score(self, X, y, sample_weight=None) -> float:
        preds = list(self.predict(X))
        yt = [float(v) for v in y]
        n = len(yt)
        if n == 0:
            return 0.0
        wt = [float(w) for w in sample_weight] if sample_weight is not None else [1.0] * n
        w_sum = sum(wt)
        if w_sum <= 0.0:
            return 0.0
        mean_y = sum(w * v for w, v in zip(wt, yt)) / w_sum
        ss_res = sum(w * (v - p) ** 2 for w, v, p in zip(wt, yt, preds))
        ss_tot = sum(w * (v - mean_y) ** 2 for w, v in zip(wt, yt))
        return (1.0 - ss_res / ss_tot) if ss_tot > 1e-18 else 0.0


class GLTClassifier(_SkClassifierMixin, _BaseGLT):
    _estimator_type = "classifier"

    def __init__(
        self,
        n_threads: int = 4,
        seed: int = 42,
        use_ts_refinement: bool = True,
        verbose: int = 0,
        n_landmarks: int = -1,
        top_k: int = -1,
        tangent_dim: int = -1,
        emb_dim: int = -1,
        hidden_dim: int = -1,
        max_steps: int = -1,
        metric_lr: float = -1.0,
        weight_decay: float = -1.0,
        lambda_0: float = -1.0,
        bw_mult: float = -1.0,
        max_cliffs: int = -1,
        n_heads: int = -1,
        preset: str = "balanced",
        k_folds: int = -1,
        time_limit_sec: float = 0.0,
        surrogate_mode: bool = False,
        categorical_features: Optional[Any] = None,
        active_folds: int = -1,
        r_eval: int = -1,
        manifold_max_support: int = -1,
        use_manifold_index: int = -1,
    ) -> None:
        super().__init__(
            task_type=1,
            n_threads=n_threads,
            seed=seed,
            use_ts_refinement=use_ts_refinement,
            verbose=verbose,
            n_landmarks=n_landmarks,
            top_k=top_k,
            tangent_dim=tangent_dim,
            emb_dim=emb_dim,
            hidden_dim=hidden_dim,
            max_steps=max_steps,
            metric_lr=metric_lr,
            weight_decay=weight_decay,
            lambda_0=lambda_0,
            bw_mult=bw_mult,
            max_cliffs=max_cliffs,
            n_heads=n_heads,
            preset=preset,
            k_folds=k_folds,
            time_limit_sec=time_limit_sec,
            surrogate_mode=surrogate_mode,
            categorical_features=categorical_features,
            active_folds=active_folds,
            r_eval=r_eval,
            manifold_max_support=manifold_max_support,
            use_manifold_index=use_manifold_index,
        )
        self.classes_ = []

    _raw_to_proba = TabWeaveClassifier._raw_to_proba

    def fit(self, X, y, sample_weight=None, X_val=None, y_val=None) -> "GLTClassifier":
        if _HAS_NUMPY and (isinstance(y, np.ndarray) or hasattr(y, "to_numpy") or hasattr(y, "__array__")):
            arr = np.asarray(y)
            if arr.ndim == 2 and arr.shape[1] == 1:
                arr = arr[:, 0]
            elif arr.ndim != 1:
                raise ValueError("y must be 1-dimensional (or shape (n, 1))")
            if arr.dtype.kind in ("f", "c") and not np.all(np.isfinite(arr)):
                raise ValueError("y must not contain None, NaN, or Inf")
            if arr.dtype == object:
                for v in arr.tolist():
                    if v is None or (isinstance(v, float) and not math.isfinite(v)):
                        raise ValueError("y must not contain None, NaN, or Inf")
            uniq, y_idx = np.unique(arr, return_inverse=True)
            if uniq.size < 2:
                raise ValueError("GLTClassifier requires at least 2 distinct classes in y")
            self.classes_ = np.asarray(uniq)
            yv_encoded = None
            xv_use = None
            if X_val is not None and y_val is not None:
                av = np.asarray(y_val)
                if av.ndim == 2 and av.shape[1] == 1:
                    av = av[:, 0]
                if av.ndim == 1 and av.size > 0:
                    pos = np.searchsorted(uniq, av)
                    valid_v = (pos < uniq.size) & (uniq[np.minimum(pos, uniq.size - 1)] == av)
                    if bool(np.all(valid_v)):
                        xv_use = X_val
                        yv_encoded = pos.astype(np.float64)
            if uniq.size == 2:
                self.task_type = 1
                self._fit_core(X, y_idx.astype(np.float64), num_classes=1, sample_weight=sample_weight, X_val=xv_use, y_val=yv_encoded)
                if self.oof_predictions_ is not None:
                    self.oof_predictions_ = self._raw_to_proba(self.oof_predictions_)
                    self.oof_mask_ = _compute_oof_mask(self.oof_predictions_)
            else:
                self.task_type = 2
                self._fit_core(X, y_idx.astype(np.float64), num_classes=int(uniq.size), sample_weight=sample_weight, X_val=xv_use, y_val=yv_encoded)
            return self
        y_list = list(y)
        for v in y_list:
            if v is None or (isinstance(v, float) and not math.isfinite(v)):
                raise ValueError("y must not contain None, NaN, or Inf")
        uniq = sorted(set(y_list))
        if len(uniq) < 2:
            raise ValueError("GLTClassifier requires at least 2 distinct classes in y")
        self.classes_ = np.asarray(uniq) if _HAS_NUMPY else uniq
        yv_encoded = None
        xv_use = None
        if X_val is not None and y_val is not None:
            xv_use = X_val
            if len(uniq) <= 2:
                yv_encoded = [1.0 if v == uniq[-1] else 0.0 for v in y_val]
            else:
                cls_map_v = {v: idx for idx, v in enumerate(uniq)}
                yv_encoded = [float(cls_map_v.get(v, -1)) for v in y_val]
                if any(v < 0.0 for v in yv_encoded):
                    xv_use = None
                    yv_encoded = None
        if len(uniq) <= 2:
            self.task_type = 1
            y_bin = [1.0 if v == uniq[-1] else 0.0 for v in y_list]
            self._fit_core(X, y_bin, num_classes=1, sample_weight=sample_weight, X_val=xv_use, y_val=yv_encoded)
            if self.oof_predictions_ is not None:
                self.oof_predictions_ = self._raw_to_proba(self.oof_predictions_)
                self.oof_mask_ = _compute_oof_mask(self.oof_predictions_)
        else:
            self.task_type = 2
            cls_map = {v: idx for idx, v in enumerate(uniq)}
            y_mc = [float(cls_map[v]) for v in y_list]
            self._fit_core(X, y_mc, num_classes=len(uniq), sample_weight=sample_weight, X_val=xv_use, y_val=yv_encoded)
        return self

    def predict_proba(self, X):
        return self._raw_to_proba(self._predict_raw(X))

    def predict_with_se(self, X, return_neff: bool = False):
        res = self._predict_with_se_raw(X, return_neff=return_neff)
        if return_neff:
            return self._raw_to_proba(res[0]), res[1], res[2]
        return self._raw_to_proba(res[0]), res[1]

    def predict(self, X):
        probs = self.predict_proba(X)
        if _HAS_NUMPY:
            idx = np.argmax(probs, axis=1)
            return np.asarray([self.classes_[int(i)] for i in idx])
        return [self.classes_[max(range(len(r)), key=lambda c: r[c])] for r in probs]

    def score(self, X, y, sample_weight=None) -> float:
        return TabWeaveClassifier.score(self, X, y, sample_weight=sample_weight)


def glt_fit_predict(X_train, y_train, X_test, task: str = "regression",
                    n_threads: int = 4, seed: int = 42, preset: str = "balanced", **kwargs):
    t = task.strip().lower()
    if t in ("regression", "reg"):
        return GLTRegressor(n_threads=n_threads, seed=seed, preset=preset, **kwargs).fit(X_train, y_train).predict(X_test)
    clf = GLTClassifier(n_threads=n_threads, seed=seed, preset=preset, **kwargs).fit(X_train, y_train)
    return clf.predict_proba(X_test)


def glt_mbo_search_space() -> Dict[str, Dict[str, Any]]:
    """Compact 8D search space aligned with R glt_mbo."""
    return {
        "top_k": {"type": "int", "lower": 24, "upper": 128},
        "tangent_dim": {"type": "int", "lower": 0, "upper": 8},
        "emb_dim": {"type": "int", "lower": 4, "upper": 24},
        "hidden_dim": {"type": "int", "lower": 16, "upper": 64},
        "metric_lr": {"type": "float", "lower": 8e-3, "upper": 8e-2, "log": True},
        "lambda_0": {"type": "float", "lower": 0.05, "upper": 2.0, "log": True},
        "bw_mult": {"type": "float", "lower": 0.5, "upper": 2.0, "log": True},
        "max_cliffs": {"type": "int", "lower": 4, "upper": 32},
    }


def glt_tabarena_search_space() -> Dict[str, Dict[str, Any]]:
    """Diverse 12D portfolio search space aligned with R glt_tabarena."""
    sp = glt_mbo_search_space()
    sp["weight_decay"] = {"type": "float", "lower": 1e-5, "upper": 1e-2, "log": True}
    sp["n_heads"] = {"type": "int", "lower": 1, "upper": 3}
    sp["r_eval"] = {"type": "categorical", "choices": [1024, 2048, 4096, 8192, 16384]}
    sp["manifold_max_support"] = {"type": "categorical", "choices": [4096, 8192, 16384, 32768]}
    return sp


if __name__ == "__main__":
    _smoke_test()
