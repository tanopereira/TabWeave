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
        "r_eval",
        "use_manifold_index",
    }
)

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

    @classmethod
    def supported_problem_types(cls) -> List[str]:
        return ["binary", "multiclass", "regression"]

    @classmethod
    def config_generator(cls, manual_configs: Optional[List[Dict[str, Any]]] = None):
        """Return TabArena ConfigGenerator wrapping the 33D TabWeave search space."""
        return _build_ag_config_generator(cls, tabweave_tabarena_search_space(), manual_configs)

    def _set_default_params(self) -> None:
        default_params: Dict[str, Any] = {
            "stage": 5,
            "preset": "balanced",
            "k_folds": -1,
            "n_threads": 4,
            "seed": 42,
            "use_ts_refinement": True,
            "surrogate_mode": False,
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
        default_aux["valid_raw_types"] = ["int", "float", "category"]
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
        X_val_proc = self.preprocess(X_val) if (X_val is not None and y_val is not None) else None

        ptype = str(getattr(self, "problem_type", "regression")).lower()
        est_cls = TabWeaveRegressor if ptype == "regression" else TabWeaveClassifier
        valid_param_names = set(est_cls._get_param_names())

        raw_params = dict(self._get_model_params())
        if isinstance(num_cpus, (int, float)) and not isinstance(num_cpus, bool) and int(num_cpus) > 0:
            raw_params["n_threads"] = int(num_cpus)
        if isinstance(time_limit, (int, float)) and not isinstance(time_limit, bool) and float(time_limit) > 0.0:
            raw_params["time_limit_sec"] = float(time_limit)
        if "categorical_features" in kwargs and kwargs["categorical_features"] is not None:
            raw_params["categorical_features"] = kwargs["categorical_features"]

        params: Dict[str, Any] = {}
        for k, v in raw_params.items():
            if k not in valid_param_names:
                continue
            if k in _INT_HP_KEYS and v is not None:
                params[k] = int(v)
            else:
                params[k] = v

        est = est_cls(**params)
        est.fit(X, y, sample_weight=sample_weight, X_val=X_val_proc, y_val=y_val)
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

    @classmethod
    def config_generator(cls, manual_configs: Optional[List[Dict[str, Any]]] = None):
        """Return TabArena ConfigGenerator wrapping the 12D GLT search space."""
        return _build_ag_config_generator(cls, glt_tabarena_search_space(), manual_configs)

    def _set_default_params(self) -> None:
        default_params: Dict[str, Any] = {
            "preset": "balanced",
            "k_folds": -1,
            "n_threads": 4,
            "seed": 42,
            "use_ts_refinement": True,
            "surrogate_mode": False,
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
        X_val_proc = self.preprocess(X_val) if (X_val is not None and y_val is not None) else None

        ptype = str(getattr(self, "problem_type", "regression")).lower()
        est_cls = GLTRegressor if ptype == "regression" else GLTClassifier
        valid_param_names = set(est_cls._get_param_names())

        raw_params = dict(self._get_model_params())
        if isinstance(num_cpus, (int, float)) and not isinstance(num_cpus, bool) and int(num_cpus) > 0:
            raw_params["n_threads"] = int(num_cpus)
        if isinstance(time_limit, (int, float)) and not isinstance(time_limit, bool) and float(time_limit) > 0.0:
            raw_params["time_limit_sec"] = float(time_limit)
        if "categorical_features" in kwargs and kwargs["categorical_features"] is not None:
            raw_params["categorical_features"] = kwargs["categorical_features"]

        params: Dict[str, Any] = {}
        for k, v in raw_params.items():
            if k not in valid_param_names:
                continue
            params[k] = int(v) if (k in _INT_HP_KEYS and v is not None) else v

        est = est_cls(**params)
        est.fit(X, y, sample_weight=sample_weight, X_val=X_val_proc, y_val=y_val)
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
    assert len(get_tabarena_search_space()) == 17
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
