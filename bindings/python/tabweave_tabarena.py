"""Official AutoGluon / TabArena adapter for TabWeave."""

from __future__ import annotations

import math
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    from .tabweave import (
        GLTClassifier,
        GLTRegressor,
        TabWeaveClassifier,
        TabWeaveRegressor,
        glt_tabarena_search_space,
        tabweave_tabarena_search_space,
    )
except ImportError:
    _dir = str(Path(__file__).resolve().parent)
    if _dir not in sys.path:
        sys.path.insert(0, _dir)
    from tabweave import (
        GLTClassifier,
        GLTRegressor,
        TabWeaveClassifier,
        TabWeaveRegressor,
        glt_tabarena_search_space,
        tabweave_tabarena_search_space,
    )

try:
    import numpy as np  # type: ignore

    _HAS_NUMPY = True
except ImportError:
    np = None  # type: ignore
    _HAS_NUMPY = False

try:
    from autogluon.core.models import AbstractModel as _AGAbstractModel  # type: ignore

    _HAS_AUTOGLUON = True
except ImportError:
    _HAS_AUTOGLUON = False

    class _AGAbstractModel:  # type: ignore
        ag_key = "TABWEAVE"
        ag_name = "TabWeave"

        def __init__(
            self,
            path: Optional[str] = None,
            name: Optional[str] = None,
            problem_type: Optional[str] = None,
            eval_metric: Any = None,
            hyperparameters: Optional[Dict[str, Any]] = None,
            **kwargs: Any,
        ) -> None:
            self.path = path
            self.name = name or self.ag_name
            self.problem_type = problem_type or "regression"
            self.eval_metric = eval_metric
            self.params: Dict[str, Any] = dict(hyperparameters or {})
            self._default_params: Dict[str, Any] = {}
            self.num_classes: Optional[int] = kwargs.get("num_classes")
            self.model: Any = None
            for k, v in kwargs.items():
                setattr(self, k, v)

        def _set_default_param_value(self, param: str, val: Any) -> None:
            self._default_params[param] = val

        def _get_model_params(self) -> Dict[str, Any]:
            self._set_default_params()
            merged = dict(self._default_params)
            merged.update(self.params)
            return merged

        def _preprocess(self, X, is_train: bool = False, **kwargs: Any):
            del is_train, kwargs
            return X

        def preprocess(self, X, is_train: bool = False, **kwargs: Any):
            return self._preprocess(X, is_train=is_train, **kwargs)


_INT_HP_KEYS = frozenset(
    {
        "stage",
        "n_threads",
        "seed",
        "verbose",
        "k_folds",
        "active_folds",
        "max_depth",
        "max_leaves",
        "n_rounds",
        "hidden_dim",
        "min_child_cnt",
        "enable_regime_gain",
        "direct_hidden_dim",
        "k_pathways",
        "obv_depth",
        "obv_rounds",
        "n_landmarks",
        "top_k",
        "tangent_dim",
        "emb_dim",
        "max_steps",
        "max_cliffs",
        "n_heads",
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
        "r_eval",
        "use_manifold_index",
    }
)

_EVAL_METRIC_MAP = {
    "roc_auc": 1,
    "roc_auc_ovo_macro": 1,
    "roc_auc_ovr_macro": 1,
    "average_precision": 1,
    "log_loss": 2,
    "pac_score": 2,
    "root_mean_squared_error": 3,
    "rmse": 3,
    "mse": 3,
    "mean_squared_error": 3,
    "r2": 3,
    "mean_absolute_error": 4,
    "mae": 4,
    "median_absolute_error": 4,
}


def _resolve_metric_code(metric_obj: Any) -> int:
    if metric_obj is None:
        return 0
    name = str(getattr(metric_obj, "name", metric_obj)).strip().lower()
    return _EVAL_METRIC_MAP.get(name, 0)


def generate_single_config_tabweave(rng) -> Dict[str, Any]:
    """Sample a single coupled, safe TabWeave HPO configuration (no toxic OOF overfitters)."""
    max_depth = int(rng.integers(4, 9, endpoint=True))
    leaf_frac = float(math.exp(rng.uniform(math.log(0.25), math.log(0.85))))
    max_leaves = int(max(12, min(160, round(leaf_frac * (2 ** max_depth)))))

    use_regime = int(rng.choice([0, 1]))
    regime_alpha = float(rng.uniform(0.15, 0.90)) if use_regime else 0.0

    smooth_nystrom_mult = float(rng.choice([0.0, 0.5, 1.0, 1.5]))
    nystrom_bw_mult = (
        float(math.exp(rng.uniform(math.log(0.5), math.log(2.0))))
        if smooth_nystrom_mult > 0.0
        else 1.0
    )

    direct_hidden_dim = int(rng.choice([128, 192, 256, 384]))
    lr_hi = 8.0e-3 if direct_hidden_dim >= 384 else 1.5e-2
    trunk_lr = float(math.exp(rng.uniform(math.log(1.5e-3), math.log(lr_hi))))

    glt_tier = str(rng.choice(["compact", "balanced", "dense"]))
    if glt_tier == "compact":
        glt_r_eval, glt_top_k, glt_tangent_dim = 1024, 32, 0
    elif glt_tier == "balanced":
        glt_r_eval, glt_top_k, glt_tangent_dim = 2048, 64, 4
    else:
        glt_r_eval, glt_top_k, glt_tangent_dim = 4096, 96, 8

    return {
        # Stage 1: SmoothBase
        "smooth_nystrom_mult": smooth_nystrom_mult,
        "nystrom_bw_mult": nystrom_bw_mult,
        "smooth_lambda_mult": float(math.exp(rng.uniform(math.log(0.25), math.log(4.0)))),
        # Stage 2: Wave 1 Trees (coupled depth/leaf & regime)
        "tree_lr": float(math.exp(rng.uniform(math.log(0.025), math.log(0.12)))),
        "max_depth": max_depth,
        "max_leaves": max_leaves,
        "lambda_level": float(math.exp(rng.uniform(math.log(0.2), math.log(8.0)))),
        "lambda_l1": float(rng.uniform(0.0, 1.2)),
        "min_split_t2": float(math.exp(rng.uniform(math.log(0.15), math.log(2.2)))),
        "min_child_hess": float(math.exp(rng.uniform(math.log(0.5), math.log(12.0)))),
        "subsample": float(rng.uniform(0.65, 1.0)),
        "colsample_bynode": float(rng.uniform(0.50, 1.0)),
        "enable_regime_gain": use_regime,
        "regime_alpha": regime_alpha,
        "obv_depth": int(rng.integers(4, 7, endpoint=True)),
        # Stage 3: Neural Trunks (RealTabM-v2 coupled width/LR)
        "direct_hidden_dim": direct_hidden_dim,
        "k_pathways": int(rng.choice([8, 16, 24, 32])),
        "nn_n_layers": int(rng.choice([2, 3])),
        "nn_ple_bins": int(rng.choice([8, 12, 16, 24])),
        "nn_label_smoothing": float(rng.choice([-1.0, 0.0])),
        "nn_use_qnorm": int(rng.choice([0, 1])),
        "nn_arch_mode": int(rng.choice([-1, 0, 1])),
        "nn_plr_sigma": float(math.exp(rng.uniform(math.log(0.03), math.log(1.5)))),
        "trunk_lr": trunk_lr,
        "nn_wd_mult": float(math.exp(rng.uniform(math.log(0.15), math.log(3.0)))),
        "nn_dropout_mult": float(rng.uniform(0.0, 1.2)),
        # Stage 4a: Embedded GLT / WeaveICL (coherent tier)
        "glt_r_eval": glt_r_eval,
        "glt_top_k": glt_top_k,
        "glt_tangent_dim": glt_tangent_dim,
        "glt_bw_mult": float(math.exp(rng.uniform(math.log(0.5), math.log(2.0)))),
        "glt_lambda_0": float(math.exp(rng.uniform(math.log(0.15), math.log(6.0)))),
        # Stage 4b: RefineTrees
        "refine_lr_mult": float(math.exp(rng.uniform(math.log(0.5), math.log(2.0)))),
    }


def _curated_specialist_archetypes() -> List[Dict[str, Any]]:
    """Curated orthogonal specialist configs seeded at _r1.._r4 (no hardcoded seed!)."""
    return [
        # _r1: GBDT-dominant deep-tree fast config
        {
            "max_depth": 8, "max_leaves": 96, "tree_lr": 0.05,
            "lambda_level": 1.5, "colsample_bynode": 0.70, "subsample": 0.85,
            "enable_regime_gain": 1, "regime_alpha": 0.55, "obv_depth": 6,
            "smooth_nystrom_mult": 0.0, "direct_hidden_dim": 192, "k_pathways": 12,
        },
        # _r2: RealTabM neural-heavy smooth-surface config
        {
            "direct_hidden_dim": 384, "k_pathways": 24, "nn_n_layers": 3,
            "nn_use_qnorm": 1, "nn_arch_mode": 1, "nn_plr_sigma": 0.15, "trunk_lr": 5.0e-3,
            "nn_wd_mult": 0.5, "nn_dropout_mult": 0.4, "nn_label_smoothing": 0.0,
            "max_depth": 5, "max_leaves": 24, "obv_depth": 5,
        },
        # _r3: High-regularization noisy / small / shifted table config
        {
            "max_depth": 4, "max_leaves": 14, "tree_lr": 0.035,
            "lambda_level": 6.0, "lambda_l1": 0.8, "min_split_t2": 1.8,
            "min_child_hess": 6.0, "subsample": 0.72, "colsample_bynode": 0.60,
            "smooth_lambda_mult": 2.5, "nn_wd_mult": 2.0, "nn_dropout_mult": 1.0,
            "glt_lambda_0": 3.0,
        },
        # _r4: SmoothBase + GLT geometry-heavy config
        {
            "smooth_nystrom_mult": 1.5, "nystrom_bw_mult": 0.9, "smooth_lambda_mult": 0.5,
            "glt_r_eval": 4096, "glt_top_k": 64, "glt_tangent_dim": 6,
            "glt_bw_mult": 0.85, "glt_lambda_0": 0.4, "refine_lr_mult": 1.25,
            "nn_plr_sigma": 0.35, "direct_hidden_dim": 256, "k_pathways": 16,
        },
    ]


def generate_configs_tabweave(num_random_configs: int = 200, seed: int = 1234) -> List[Dict[str, Any]]:
    """Generate curated specialist archetypes followed by coupled random configs."""
    if num_random_configs <= 0:
        return []
    if _HAS_NUMPY:
        rng = np.random.default_rng(seed)
    else:
        class _PyRng:
            def __init__(self, s: int) -> None:
                self._r = random.Random(s)
            def integers(self, lo: int, hi: int, endpoint: bool = False) -> int:
                return self._r.randint(lo, hi if endpoint else hi - 1)
            def uniform(self, lo: float, hi: float) -> float:
                return self._r.uniform(lo, hi)
            def choice(self, seq):
                return self._r.choice(list(seq))
        rng = _PyRng(seed)

    archetypes = _curated_specialist_archetypes()
    out: List[Dict[str, Any]] = []
    for cfg in archetypes[:num_random_configs]:
        out.append(dict(cfg))
    for _ in range(max(0, num_random_configs - len(out))):
        out.append(generate_single_config_tabweave(rng))
    return out

def _build_ag_config_generator(cls, raw_space: Dict[str, Dict[str, Any]], manual_configs: Optional[List[Dict[str, Any]]] = None):
    from autogluon.common.space import Categorical, Int, Real  # type: ignore
    from tabarena.utils.config_utils import ConfigGenerator  # type: ignore

    ag_space: Dict[str, Any] = {}
    for name, spec in raw_space.items():
        stype = spec["type"]
        if stype == "categorical":
            ag_space[name] = Categorical(*spec["choices"])
        elif stype == "int":
            ag_space[name] = Int(int(spec["lower"]), int(spec["upper"]))
        elif stype == "float":
            ag_space[name] = Real(
                float(spec["lower"]),
                float(spec["upper"]),
                log=bool(spec.get("log", False)),
            )
        else:
            raise ValueError(f"Unsupported search space type {stype!r} for {name!r}")

    return ConfigGenerator(
        model_cls=cls,
        manual_configs=manual_configs if manual_configs is not None else [{}],
        search_space=ag_space,
    )


def get_glt_search_space() -> Dict[str, Dict[str, Any]]:
    """Return the 12D TabArena hyperparameter search space for standalone GLT."""
    return glt_tabarena_search_space()


def get_glt_portfolio_configs(
    n_configs: int = 25, seed: int = 42
) -> List[Dict[str, Any]]:
    """Generate deterministic diverse standalone GLT portfolio configs."""
    if n_configs <= 0:
        return []
    configs: List[Dict[str, Any]] = [
        {"preset": "balanced", "seed": int(seed), "config_name": "GLT_default"}
    ]
    if n_configs == 1:
        return configs
    space = get_glt_search_space()
    rng = random.Random(seed + 2003)
    n_rem = n_configs - 1
    keys = list(space.keys())
    strata: Dict[str, List[Any]] = {}
    for k in keys:
        spec = space[k]
        st = spec["type"]
        vals: List[Any] = []
        if st == "categorical":
            choices = list(spec["choices"])
            vals = [choices[i % len(choices)] for i in range(n_rem)]
        elif st == "int":
            lo, hi = int(spec["lower"]), int(spec["upper"])
            for i in range(n_rem):
                u = (i + rng.random()) / float(n_rem)
                vals.append(min(hi, max(lo, int(round(lo + u * (hi - lo))))))
        else:
            lo, hi = float(spec["lower"]), float(spec["upper"])
            is_log = bool(spec.get("log", False))
            for i in range(n_rem):
                u = (i + rng.random()) / float(n_rem)
                vals.append(math.exp(math.log(lo) + u * (math.log(hi) - math.log(lo))) if is_log else (lo + u * (hi - lo)))
        rng.shuffle(vals)
        strata[k] = vals
    for i in range(n_rem):
        cfg = {k: strata[k][i] for k in keys}
        cfg["preset"] = "balanced"
        cfg["seed"] = int(seed + 19 * (i + 1))
        cfg["config_name"] = f"GLT_portfolio_{i + 1}"
        configs.append(cfg)
    return configs


def get_tabarena_search_space() -> Dict[str, Dict[str, Any]]:
    """Return the 33D TabArena hyperparameter search space for TabWeave."""
    return tabweave_tabarena_search_space()


def get_tabarena_portfolio_configs(
    n_configs: int = 25, seed: int = 42
) -> List[Dict[str, Any]]:
    """Generate deterministic diverse TabArena portfolio configs (index 0 = default balanced)."""
    if n_configs <= 0:
        return []
    configs: List[Dict[str, Any]] = [
        {"preset": "balanced", "seed": int(seed), "config_name": "TabWeave_default"}
    ]
    if n_configs == 1:
        return configs

    space = get_tabarena_search_space()
    rng = random.Random(seed + 1009)
    n_rem = n_configs - 1
    keys = list(space.keys())

    # Stratified Latin-style sampling across each dimension
    strata: Dict[str, List[Any]] = {}
    for k in keys:
        spec = space[k]
        st = spec["type"]
        vals: List[Any] = []
        if st == "categorical":
            choices = list(spec["choices"])
            vals = [choices[i % len(choices)] for i in range(n_rem)]
        elif st == "int":
            lo, hi = int(spec["lower"]), int(spec["upper"])
            for i in range(n_rem):
                u = (i + rng.random()) / float(n_rem)
                vals.append(min(hi, max(lo, int(round(lo + u * (hi - lo))))))
        else:
            lo, hi = float(spec["lower"]), float(spec["upper"])
            is_log = bool(spec.get("log", False))
            for i in range(n_rem):
                u = (i + rng.random()) / float(n_rem)
                if is_log:
                    vals.append(math.exp(math.log(lo) + u * (math.log(hi) - math.log(lo))))
                else:
                    vals.append(lo + u * (hi - lo))
        rng.shuffle(vals)
        strata[k] = vals

    for i in range(n_rem):
        cfg = {k: strata[k][i] for k in keys}
        cfg["preset"] = "balanced"
        cfg["seed"] = int(seed + 17 * (i + 1))
        cfg["config_name"] = f"TabWeave_portfolio_{i + 1}"
        configs.append(cfg)
    return configs


def _extract_binary_pos_proba(probs: Any, classes: List[Any]):
    """Extract 1D P(y == pos) probabilities matching AutoGluon binary convention."""
    pos_idx = classes.index(1) if 1 in classes else (len(classes) - 1 if len(classes) > 1 else 0)
    if _HAS_NUMPY:
        arr = np.asarray(probs, dtype=np.float64)
        if arr.ndim == 2 and arr.shape[1] >= 1:
            idx = pos_idx if pos_idx < arr.shape[1] else arr.shape[1] - 1
            return np.ascontiguousarray(arr[:, idx], dtype=np.float64)
        return np.asarray(arr, dtype=np.float64).ravel()
    if isinstance(probs, list) and probs and isinstance(probs[0], list):
        idx = pos_idx if pos_idx < len(probs[0]) else len(probs[0]) - 1
        return [float(r[idx]) for r in probs]
    return probs


def _align_multiclass_proba(probs: Any, classes: List[Any], num_classes: Optional[int]):
    """Align multiclass probability matrix to (n, num_classes) in case a fold drops a rare class."""
    if _HAS_NUMPY:
        arr = np.asarray(probs, dtype=np.float64)
        if num_classes is not None and arr.ndim == 2 and arr.shape[1] != int(num_classes):
            out = np.zeros((arr.shape[0], int(num_classes)), dtype=np.float64)
            for src_j, cls_val in enumerate(classes):
                dst_j = int(cls_val)
                if 0 <= dst_j < int(num_classes):
                    out[:, dst_j] = arr[:, src_j]
            if np.isnan(arr).any():
                out[np.isnan(arr).any(axis=1), :] = np.nan
            return out
        return np.ascontiguousarray(arr, dtype=np.float64)
    return probs


class TabWeaveTabArenaModel(_AGAbstractModel):
    """AutoGluon AbstractModel adapter implementing the official TabArena model contract."""

    ag_key = "TABWEAVE"
    ag_name = "TabWeave"
    ag_priority = 100
    seed_name = "seed"
    _default_ag_args_ensemble_extra = {"vary_seed_across_folds": True}
    default_resources_physical_cores_only = True
    cheap_hyperparameters = {"preset": "fast", "stage": 1, "k_folds": 2}

    @classmethod
    def supported_problem_types(cls) -> List[str]:
        return ["binary", "multiclass", "regression"]

    @classmethod
    def config_generator(cls, manual_configs: Optional[List[Dict[str, Any]]] = None):
        """Return TabArena CustomAGConfigGenerator wrapping coupled TabWeave search space."""
        if _HAS_AUTOGLUON:
            from tabarena.utils.config_utils import CustomAGConfigGenerator  # type: ignore
            return CustomAGConfigGenerator(
                model_cls=cls,
                search_space_func=generate_configs_tabweave,
                manual_configs=manual_configs if manual_configs is not None else [{}],
            )
        return _build_ag_config_generator(cls, tabweave_tabarena_search_space(), manual_configs)

    @classmethod
    def _estimate_memory_usage_static(
        cls,
        *,
        X,
        hyperparameters: Optional[Dict[str, Any]] = None,
        num_classes: int = 1,
        **kwargs: Any,
    ) -> int:
        del hyperparameters, kwargs
        n_rows = int(len(X)) if hasattr(X, "__len__") else 1000
        n_cols = int(X.shape[1]) if hasattr(X, "shape") and len(X.shape) >= 2 else 16
        nc = max(1, int(num_classes or 1))
        data_bytes = n_rows * n_cols * 8
        est = 256 * 1024 * 1024 + max(5 * data_bytes, n_rows * nc * 24 * 8 + n_rows * n_cols * 12)
        return int(est)

    def reduce_memory_size(
        self,
        remove_fit: bool = True,
        remove_info: bool = False,
        requires_save: bool = True,
        **kwargs: Any,
    ):
        if remove_fit and getattr(self, "model", None) is not None:
            self.model.oof_predictions_ = None
            self.model.oof_mask_ = None
        if _HAS_AUTOGLUON:
            return super().reduce_memory_size(
                remove_fit=remove_fit,
                remove_info=remove_info,
                requires_save=requires_save,
                **kwargs,
            )  # type: ignore[misc]
        return None

    def _set_default_params(self) -> None:
        default_params: Dict[str, Any] = {
            "stage": 5,
            "preset": "balanced",
            "k_folds": -1,
            "active_folds": -1,
            "n_threads": 4,
            "seed": 42,
            "use_ts_refinement": True,
            "surrogate_mode": False,
            "use_ext_val": False,
            "verbose": 0,
        }
        for param, val in default_params.items():
            self._set_default_param_value(param, val)

    def _get_default_auxiliary_params(self) -> Dict[str, Any]:
        default_aux: Dict[str, Any] = {}
        if _HAS_AUTOGLUON:
            try:
                default_aux = dict(super()._get_default_auxiliary_params())  # type: ignore[misc]
            except Exception:
                default_aux = {}
        default_aux["valid_raw_types"] = ["int", "float", "category", "bool"]
        return default_aux

    def _preprocess(self, X, is_train: bool = False, **kwargs: Any):
        del is_train
        if _HAS_AUTOGLUON:
            return super()._preprocess(X, **kwargs)  # type: ignore[misc]
        return X

    def _fit(
        self,
        X,
        y,
        X_val=None,
        y_val=None,
        time_limit: Optional[float] = None,
        sample_weight=None,
        num_cpus: Any = None,
        **kwargs: Any,
    ) -> "TabWeaveTabArenaModel":
        X = self.preprocess(X, y=y, is_train=True)
        raw_params = dict(self._get_model_params())
        # Never leak outer AutoGluon bag holdout (X_val, y_val) into 7-stage selection unless opted in
        use_ext_val = bool(raw_params.get("use_ext_val", False))
        X_val_proc = (
            self.preprocess(X_val)
            if (use_ext_val and X_val is not None and y_val is not None)
            else None
        )
        y_val_use = y_val if (X_val_proc is not None) else None

        ptype = str(getattr(self, "problem_type", "regression")).lower()
        est_cls = TabWeaveRegressor if ptype == "regression" else TabWeaveClassifier
        valid_param_names = set(est_cls._get_param_names())

        if isinstance(num_cpus, (int, float)) and not isinstance(num_cpus, bool) and int(num_cpus) > 0:
            raw_params["n_threads"] = int(num_cpus)
        if isinstance(time_limit, (int, float)) and not isinstance(time_limit, bool) and float(time_limit) > 0.0:
            tl = float(time_limit)
            raw_params["time_limit_sec"] = max(1e-3, tl - min(0.10 * tl, 25.0))
        if "categorical_features" in kwargs and kwargs["categorical_features"] is not None:
            raw_params["categorical_features"] = kwargs["categorical_features"]

        # Map AutoGluon eval_metric / stopping_metric into TabWeave objective & calibration
        metric_code = _resolve_metric_code(getattr(self, "eval_metric", None))
        if metric_code == 0:
            metric_code = _resolve_metric_code(getattr(self, "stopping_metric", None))
        if metric_code > 0 and "eval_metric_code" in valid_param_names:
            raw_params["eval_metric_code"] = metric_code
            if metric_code == 1:  # roc_auc / rank: monotone scalar TempScale prevents multi-bag 0/1 prob saturation without nonlinear BetaCal rank distortion
                if int(raw_params.get("cal_mode", -1)) < 0:
                    raw_params["cal_mode"] = 1
                if float(raw_params.get("nn_label_smoothing", -1.0)) < 0.0:
                    raw_params["nn_label_smoothing"] = 0.0
            elif metric_code == 2:  # log_loss
                if float(raw_params.get("nn_label_smoothing", -1.0)) < 0.0:
                    raw_params["nn_label_smoothing"] = 0.0

        params: Dict[str, Any] = {}
        for k, v in raw_params.items():
            if k not in valid_param_names:
                continue
            if k in _INT_HP_KEYS and v is not None:
                params[k] = int(v)
            else:
                params[k] = v

        est = est_cls(**params)
        est.fit(X, y, sample_weight=sample_weight, X_val=X_val_proc, y_val=y_val_use)
        self.model = est
        if ptype == "regression":
            self._is_binary = False
            self._fitted_classes: List[Any] = []
        else:
            self._fitted_classes = list(est.classes_)
            self._is_binary = ptype == "binary" or len(self._fitted_classes) == 2
        return self

    def _predict_proba(self, X, **kwargs: Any):
        if self.model is None:
            raise RuntimeError("TabWeaveTabArenaModel must be fitted before _predict_proba")
        X = self.preprocess(X, **kwargs)
        ptype = str(getattr(self, "problem_type", "regression")).lower()
        if ptype == "regression":
            preds = self.model.predict(X)
            return np.asarray(preds, dtype=np.float64).ravel() if _HAS_NUMPY else preds
        probs = self.model.predict_proba(X)
        classes = getattr(self, "_fitted_classes", list(getattr(self.model, "classes_", [])))
        if getattr(self, "_is_binary", False):
            return _extract_binary_pos_proba(probs, classes)
        return _align_multiclass_proba(probs, classes, getattr(self, "num_classes", None))

    def get_oof_pred_proba(self, **kwargs: Any):
        del kwargs
        if self.model is None or self.model.oof_predictions_ is None:
            raise RuntimeError("No OOF predictions available on TabWeaveTabArenaModel")
        oof = self.model.oof_predictions_
        classes = getattr(self, "_fitted_classes", list(getattr(self.model, "classes_", [])))
        if getattr(self, "_is_binary", False):
            return _extract_binary_pos_proba(oof, classes)
        if str(getattr(self, "problem_type", "regression")).lower() == "multiclass":
            return _align_multiclass_proba(oof, classes, getattr(self, "num_classes", None))
        return oof


class GLTTabArenaModel(TabWeaveTabArenaModel):
    """AutoGluon AbstractModel adapter implementing TabArena contract for standalone GLT."""

    ag_key = "GLT"
    ag_name = "GLT"
    ag_priority = 100
    cheap_hyperparameters = {"preset": "fast", "k_folds": 2, "max_steps": 4, "n_landmarks": 64}

    @classmethod
    def config_generator(cls, manual_configs: Optional[List[Dict[str, Any]]] = None):
        """Return TabArena ConfigGenerator wrapping the 12D GLT search space."""
        return _build_ag_config_generator(cls, glt_tabarena_search_space(), manual_configs)

    def _set_default_params(self) -> None:
        default_params: Dict[str, Any] = {
            "preset": "balanced",
            "k_folds": -1,
            "active_folds": -1,
            "n_threads": 4,
            "seed": 42,
            "use_ts_refinement": True,
            "surrogate_mode": False,
            "use_ext_val": False,
            "verbose": 0,
        }
        for param, val in default_params.items():
            self._set_default_param_value(param, val)

    def _fit(
        self,
        X,
        y,
        X_val=None,
        y_val=None,
        time_limit: Optional[float] = None,
        sample_weight=None,
        num_cpus: Any = None,
        **kwargs: Any,
    ) -> "GLTTabArenaModel":
        X = self.preprocess(X, y=y, is_train=True)
        raw_params = dict(self._get_model_params())
        use_ext_val = bool(raw_params.get("use_ext_val", False))
        X_val_proc = (
            self.preprocess(X_val)
            if (use_ext_val and X_val is not None and y_val is not None)
            else None
        )
        y_val_use = y_val if (X_val_proc is not None) else None

        ptype = str(getattr(self, "problem_type", "regression")).lower()
        est_cls = GLTRegressor if ptype == "regression" else GLTClassifier
        valid_param_names = set(est_cls._get_param_names())

        if isinstance(num_cpus, (int, float)) and not isinstance(num_cpus, bool) and int(num_cpus) > 0:
            raw_params["n_threads"] = int(num_cpus)
        if isinstance(time_limit, (int, float)) and not isinstance(time_limit, bool) and float(time_limit) > 0.0:
            tl = float(time_limit)
            raw_params["time_limit_sec"] = max(1e-3, tl - min(0.10 * tl, 25.0))
        if "categorical_features" in kwargs and kwargs["categorical_features"] is not None:
            raw_params["categorical_features"] = kwargs["categorical_features"]

        params: Dict[str, Any] = {}
        for k, v in raw_params.items():
            if k not in valid_param_names:
                continue
            params[k] = int(v) if (k in _INT_HP_KEYS and v is not None) else v

        est = est_cls(**params)
        est.fit(X, y, sample_weight=sample_weight, X_val=X_val_proc, y_val=y_val_use)
        self.model = est
        if ptype == "regression":
            self._is_binary = False
            self._fitted_classes = []
        else:
            self._fitted_classes = list(est.classes_)
            self._is_binary = ptype == "binary" or len(self._fitted_classes) == 2
        return self


def _self_test() -> None:
    rng = random.Random(101)
    X_tr = [[rng.gauss(0.0, 1.0), rng.gauss(0.0, 1.0), float(i % 4)] for i in range(180)]
    y_reg = [1.8 * r[0] - 0.9 * r[1] + (1.0 if r[2] == 1.0 else -0.5) for r in X_tr]
    y_bin = [1 if y > 0.0 else 0 for y in y_reg]
    y_mc = [0 if y < -0.6 else (2 if y > 0.6 else 1) for y in y_reg]
    X_te = [[rng.gauss(0.0, 1.0), rng.gauss(0.0, 1.0), float(i % 4)] for i in range(50)]

    port = get_tabarena_portfolio_configs(n_configs=5, seed=42)
    assert len(port) == 5 and port[0]["config_name"] == "TabWeave_default"
    sp = get_tabarena_search_space()
    assert len(sp) >= 25
    gen_cfgs = generate_configs_tabweave(6, seed=1234)
    assert len(gen_cfgs) == 6 and all("seed" not in c for c in gen_cfgs)
    assert all("blend_prior_mode" not in c for c in gen_cfgs)
    assert TabWeaveTabArenaModel.seed_name == "seed"
    assert TabWeaveTabArenaModel._default_ag_args_ensemble_extra.get("vary_seed_across_folds") is True
    assert TabWeaveTabArenaModel.default_resources_physical_cores_only is True
    assert TabWeaveTabArenaModel.supported_problem_types() == ["binary", "multiclass", "regression"]

    for ptype, yv in [("regression", y_reg), ("binary", y_bin), ("multiclass", y_mc)]:
        hp = dict(port[1])
        m = TabWeaveTabArenaModel(problem_type=ptype, hyperparameters=hp)
        if ptype == "multiclass":
            m.num_classes = 3
        if _HAS_AUTOGLUON:
            import pandas as pd  # type: ignore

            X_tr_df = pd.DataFrame(X_tr, columns=["f0", "f1", "cat0"])
            X_tr_df["cat0"] = X_tr_df["cat0"].astype("category")
            X_te_df = pd.DataFrame(X_te, columns=["f0", "f1", "cat0"])
            X_te_df["cat0"] = X_te_df["cat0"].astype("category")
            y_ser = pd.Series(yv)
            m.fit(X=X_tr_df, y=y_ser, num_cpus=2)
            p = m.predict_proba(X=X_te_df)
        else:
            m._fit(X_tr, yv, num_cpus=2, categorical_features=[2])
            p = m._predict_proba(X_te)
        oof = m.get_oof_pred_proba()
        assert len(p) == len(X_te) and len(oof) == len(X_tr)
        if ptype == "binary":
            assert all(0.0 <= float(v) <= 1.0 for v in p)
        elif ptype == "multiclass":
            assert len(p[0]) == 3

    # Time-limit check and auto num_cpus guard via AutoGluon _fit contract
    m_tl = TabWeaveTabArenaModel(problem_type="regression", hyperparameters={"extra_ignored_key": 123})
    if _HAS_AUTOGLUON:
        import pandas as pd  # type: ignore

        m_tl.fit(X=pd.DataFrame(X_tr), y=pd.Series(y_reg), time_limit=0.05, num_cpus="auto")
        assert len(m_tl.predict_proba(X=pd.DataFrame(X_te))) == len(X_te)
    else:
        m_tl._fit(X_tr, y_reg, time_limit=0.002, num_cpus="auto")
        assert len(m_tl._predict_proba(X_te)) == len(X_te)
    # Bounded-seconds reserve check: tl=1440 -> 1415.0 (capped 25s), tl=60 -> 54.0 (10%)
    for _tl_in, _tl_exp in [(1440.0, 1415.0), (60.0, 54.0)]:
        m_big = TabWeaveTabArenaModel(problem_type="regression", hyperparameters={"preset": "fast"})
        if _HAS_AUTOGLUON:
            import pandas as pd  # type: ignore

            m_big.fit(X=pd.DataFrame(X_tr), y=pd.Series(y_reg), time_limit=_tl_in, num_cpus=2)
        else:
            m_big._fit(X_tr, y_reg, time_limit=_tl_in, num_cpus=2)
        assert abs(m_big.model.time_limit_sec - _tl_exp) < 0.5, (
            f"Expected time_limit_sec={_tl_exp}, got {m_big.model.time_limit_sec}"
        )
    print(f"[TabArena Adapter Test] portfolio={len(port)}, space_dims={len(get_tabarena_search_space())}, OK")

    glt_port = get_glt_portfolio_configs(n_configs=5, seed=42)
    assert len(glt_port) == 5 and glt_port[0]["config_name"] == "GLT_default"
    for ptype, yv in [("regression", y_reg), ("binary", y_bin), ("multiclass", y_mc)]:
        gm = GLTTabArenaModel(problem_type=ptype, hyperparameters=dict(glt_port[0]))
        if ptype == "multiclass":
            gm.num_classes = 3
        if _HAS_AUTOGLUON:
            import pandas as pd  # type: ignore

            X_tr_df = pd.DataFrame(X_tr, columns=["f0", "f1", "cat0"])
            X_tr_df["cat0"] = X_tr_df["cat0"].astype("category")
            X_te_df = pd.DataFrame(X_te, columns=["f0", "f1", "cat0"])
            X_te_df["cat0"] = X_te_df["cat0"].astype("category")
            gm.fit(X=X_tr_df, y=pd.Series(yv), num_cpus=2)
            gp = gm.predict_proba(X=X_te_df)
        else:
            gm._fit(X_tr, yv, num_cpus=2, categorical_features=[2])
            gp = gm._predict_proba(X_te)
        goof = gm.get_oof_pred_proba()
        assert len(gp) == len(X_te) and len(goof) == len(X_tr)
    print(f"[GLT TabArena Adapter Test] portfolio={len(glt_port)}, space_dims={len(get_glt_search_space())}, OK")


if __name__ == "__main__":
    _self_test()
