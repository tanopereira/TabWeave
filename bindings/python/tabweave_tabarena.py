"""Official AutoGluon / TabArena adapter for TabWeave."""

from __future__ import annotations

import math
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    from .tabweave import (
        TabWeaveClassifier,
        TabWeaveRegressor,
        tabweave_tabarena_search_space,
    )
except ImportError:
    _dir = str(Path(__file__).resolve().parent)
    if _dir not in sys.path:
        sys.path.insert(0, _dir)
    from tabweave import (
        TabWeaveClassifier,
        TabWeaveRegressor,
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
            self.model: Any = None
            for k, v in kwargs.items():
                setattr(self, k, v)

        def _get_model_params(self) -> Dict[str, Any]:
            merged = dict(self._set_default_params())
            merged.update(self.params)
            return merged


def get_tabarena_search_space() -> Dict[str, Dict[str, Any]]:
    """Return the 17D TabArena hyperparameter search space for TabWeave."""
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


class TabWeaveTabArenaModel(_AGAbstractModel):
    """AutoGluon AbstractModel adapter implementing the official TabArena model contract."""

    ag_key = "TABWEAVE"
    ag_name = "TabWeave"
    ag_priority = 100

    def _set_default_params(self) -> Dict[str, Any]:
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
        return default_params

    def _get_default_auxiliary_params(self) -> Dict[str, Any]:
        default_aux: Dict[str, Any] = {}
        if _HAS_AUTOGLUON:
            try:
                default_aux = dict(super()._get_default_auxiliary_params())  # type: ignore[misc]
            except Exception:
                default_aux = {}
        default_aux.setdefault(
            "valid_raw_types", ["int", "float", "category", "object"]
        )
        return default_aux

    def _fit(
        self,
        X,
        y,
        X_val=None,
        y_val=None,
        time_limit: Optional[float] = None,
        sample_weight=None,
        num_cpus: Optional[int] = None,
        **kwargs: Any,
    ) -> "TabWeaveTabArenaModel":
        del X_val, y_val
        params = dict(self._get_model_params())
        params.pop("config_name", None)
        if num_cpus is not None and int(num_cpus) > 0:
            params["n_threads"] = int(num_cpus)
        if time_limit is not None and float(time_limit) > 0.0:
            params["time_limit_sec"] = float(time_limit)
        if "categorical_features" in kwargs and kwargs["categorical_features"] is not None:
            params["categorical_features"] = kwargs["categorical_features"]

        ptype = str(getattr(self, "problem_type", "regression")).lower()
        if ptype == "regression":
            params.pop("use_ts_refinement", None)
            est = TabWeaveRegressor(**params)
            est.fit(X, y, sample_weight=sample_weight)
            self._is_binary = False
        else:
            est = TabWeaveClassifier(**params)
            est.fit(X, y, sample_weight=sample_weight)
            self._is_binary = len(est.classes_) == 2
        self.model = est
        return self

    def _predict_proba(self, X, **kwargs: Any):
        del kwargs
        if self.model is None:
            raise RuntimeError("TabWeaveTabArenaModel must be fitted before _predict_proba")
        ptype = str(getattr(self, "problem_type", "regression")).lower()
        if ptype == "regression":
            return self.model.predict(X)
        probs = self.model.predict_proba(X)
        if self._is_binary and _HAS_NUMPY and isinstance(probs, np.ndarray) and probs.ndim == 2 and probs.shape[1] == 2:
            return probs[:, 1]
        if self._is_binary and isinstance(probs, list) and probs and isinstance(probs[0], list):
            return [r[1] for r in probs]
        return probs

    def get_oof_pred_proba(self, **kwargs: Any):
        del kwargs
        if self.model is None or self.model.oof_predictions_ is None:
            raise RuntimeError("No OOF predictions available on TabWeaveTabArenaModel")
        oof = self.model.oof_predictions_
        if self._is_binary:
            if _HAS_NUMPY and isinstance(oof, np.ndarray) and oof.ndim == 2 and oof.shape[1] == 2:
                return oof[:, 1]
            if isinstance(oof, list) and oof and isinstance(oof[0], list):
                return [r[1] for r in oof]
        return oof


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

    for ptype, yv in [("regression", y_reg), ("binary", y_bin), ("multiclass", y_mc)]:
        hp = dict(port[1])
        m = TabWeaveTabArenaModel(problem_type=ptype, hyperparameters=hp)
        m._fit(X_tr, yv, num_cpus=2, categorical_features=[2])
        p = m._predict_proba(X_te)
        oof = m.get_oof_pred_proba()
        assert len(p) == len(X_te) and len(oof) == len(X_tr)
        if ptype == "binary":
            assert all(0.0 <= float(v) <= 1.0 for v in p)
        elif ptype == "multiclass":
            assert len(p[0]) == 3

    # Time-limit check via AutoGluon _fit contract
    m_tl = TabWeaveTabArenaModel(problem_type="regression")
    m_tl._fit(X_tr, y_reg, time_limit=0.002, num_cpus=2)
    assert len(m_tl._predict_proba(X_te)) == len(X_te)
    print(f"[TabArena Adapter Test] portfolio={len(port)}, space_dims={len(get_tabarena_search_space())}, OK")


if __name__ == "__main__":
    _self_test()
