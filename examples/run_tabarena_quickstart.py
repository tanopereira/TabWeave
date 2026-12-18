"""Run TabWeave on the official TabArena benchmark and compare against cached baselines.

Supports two official TabArena suites:
  - ``beyondarena`` (default): HuggingFace/data-foundry-backed TabArena benchmark
    with 32 SOTA cached baselines (avoids OpenML split-server outages).
  - ``v0.1``: Classic OpenML-backed TabArena-v0.1 benchmark with 75 cached baselines.

Usage:
    # Clean 1-line-per-job 8-dataset BeyondArena-Lite quickstart (1 default + 5 HPO = 6 configs/task):
    .tabarena_venv/bin/python examples/run_tabarena_quickstart.py --n-configs 5

    # Larger 20-dataset BeyondArena-Lite sweep (1 default + 15 HPO = 16 configs/task):
    .tabarena_venv/bin/python examples/run_tabarena_quickstart.py --preset sweep20 --n-configs 15

    # Run official BeyondArena core2k slice (e.g. core2k,tiny or full subset):
    .tabarena_venv/bin/python examples/run_tabarena_quickstart.py --subset core2k,tiny --all-datasets --n-configs 5

    # Full BeyondArena-Lite (all 142 Lite datasets):
    .tabarena_venv/bin/python examples/run_tabarena_quickstart.py --all-datasets --n-configs 25
"""

from __future__ import annotations

import argparse
import contextlib
import io
import logging
import os
import re
import sys
import time
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterator, Optional, TextIO

_REPO_ROOT = Path(__file__).resolve().parents[1]
_PY_BINDINGS = _REPO_ROOT / "bindings" / "python"
if str(_PY_BINDINGS) not in sys.path:
    sys.path.insert(0, str(_PY_BINDINGS))

# Import TabWeave before AutoGluon/PyTorch so libtabweave's OpenMP runtime initializes first on macOS.
import tabweave  # noqa: F401,E402
from tabweave_tabarena import GLTTabArenaModel, TabWeaveTabArenaModel  # noqa: E402

from tabarena.benchmark.experiment import (  # noqa: E402
    BeyondArenaExperimentBundle,
    ExperimentBatchRunner,
    TabArenaV0pt1ExperimentBundle,
)
from tabarena.contexts import BeyondArenaContext, TabArenaContext  # noqa: E402

DEFAULT_BEYONDARENA_DATASETS = [
    # Binary classification (numeric & mixed categorical+numeric)
    "blood_transfusion-c0b8fbb104f3",
    "credit_g-6ced9fa4ef3f",
    "qsar_biodeg-99edbe20f66b",
    # Multiclass classification (mixed cat+num, 3-8 classes, high-dim)
    "maternal_health_risk-002da4815804",
    "website_phishing-e1ffdd9e6d3a",
    "mic-ba10980b94f8",
    # Regression
    "qsar_fish_toxicity-7d92081eed10",
    "concrete_compressive_strength-4c0702dec5d1",
]

SWEEP20_BEYONDARENA_DATASETS = [
    # Binary (7)
    "blood_transfusion-c0b8fbb104f3",
    "credit_g-6ced9fa4ef3f",
    "qsar_biodeg-99edbe20f66b",
    "credit_approval-a37d9105992b",
    "fitness_club-95daf6614f7a",
    "bad_customer_detection-7b2ea3462dce",
    "marketing_campaign-45b76b0f0de6",
    # Multiclass (6)
    "maternal_health_risk-002da4815804",
    "website_phishing-e1ffdd9e6d3a",
    "mic-ba10980b94f8",
    "eryhemato_squamous_disease-a64cf6ea937e",
    "cardiotocography-172ef52f9a1b",
    "splice-0b61e96684a9",
    # Regression (7)
    "qsar_fish_toxicity-7d92081eed10",
    "concrete_compressive_strength-4c0702dec5d1",
    "qsar_aquatic_toxicity-96e503f00d74",
    "student_portuguese_performance-3bb888dc8310",
    "garments_worker_productivity-7b6a94e87c93",
    "healthcare_insurance_expenses-ad067e29f4ae",
    "airfoil_self_noise-6278f0ada559",
]

DEFAULT_V0PT1_DATASETS = [
    "blood-transfusion-service-center",
    "credit-g",
    "qsar-biodeg",
    "anneal",
    "maternal_health_risk",
    "splice",
    "QSAR_fish_toxicity",
    "concrete_compressive_strength",
]

_HASH_SUFFIX_RE = re.compile(r"-[0-9a-f]{8,}$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run TabWeave in official TabArena and compare against cached baselines."
    )
    parser.add_argument(
        "--suite",
        choices=["beyondarena", "v0.1"],
        default="beyondarena",
        help="Official TabArena benchmark suite to run (default: beyondarena).",
    )
    parser.add_argument(
        "--subset",
        type=str,
        default="lite",
        help=(
            "TabArena/BeyondArena subset name or comma-separated predicates "
            "(e.g. 'lite', 'core', 'core2k', 'core2k,tiny'; default: lite)."
        ),
    )
    parser.add_argument(
        "--preset",
        choices=["quickstart", "sweep20"],
        default="quickstart",
        help="Dataset preset when --datasets and --all-datasets/--lite-all are unset (default: quickstart).",
    )
    parser.add_argument(
        "--n-configs",
        type=int,
        default=5,
        help="Number of random HPO configs in addition to the 1 default config (default: 5).",
    )
    parser.add_argument(
        "--datasets",
        type=str,
        default="",
        help="Comma-separated TabArena dataset names (overrides --preset).",
    )
    parser.add_argument(
        "--all-datasets",
        "--lite-all",
        dest="all_datasets",
        action="store_true",
        help="Run all datasets in the selected --subset instead of a preset dataset list.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(_REPO_ROOT / "benchmarks" / "tabarena_runs" / "quickstart"),
        help="Directory for cached job results, leaderboards, and TabArena comparison plots.",
    )
    parser.add_argument(
        "--num-cpus",
        type=int,
        default=4,
        help="CPU threads passed per model fit (default: 4).",
    )
    parser.add_argument(
        "--sequential-folds",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Fit the outer CV folds sequentially in-process (recommended on macOS).",
    )
    parser.add_argument(
        "--materialize-only",
        action="store_true",
        help="Pre-download/materialize selected datasets into local cache and exit.",
    )
    parser.add_argument(
        "--skip-compare",
        action="store_true",
        help="Run and cache jobs without running context.compare() (useful for parallel shards).",
    )
    parser.add_argument(
        "--tabweave-verbose",
        type=int,
        choices=[0, 1, 2],
        default=0,
        help="Show live TabWeave C++ training stages (0=silent, 1=steps, 2=fold details; default: 0).",
    )
    parser.add_argument(
        "--verbose-ag",
        action="store_true",
        help="Print full raw AutoGluon/TabArena Stage 1/Stage 2 transform and fold logs.",
    )
    parser.add_argument(
        "--model",
        choices=["tabweave", "glt", "both"],
        default="tabweave",
        help="Which model family to benchmark: tabweave, standalone glt, or both (default: tabweave).",
    )
    parser.add_argument(
        "--log-file",
        type=str,
        default="",
        help="Optional path to write full raw AutoGluon/TabArena logs while keeping console output clean.",
    )
    parser.add_argument(
        "--max-mem-ratio",
        type=float,
        default=0.0,
        help="Override AutoGluon ag.max_memory_usage_ratio (e.g. 1.6) when > 0.",
    )
    return parser.parse_args()


def _parse_subset(raw_subset: str) -> str | list[str]:
    parts = [p.strip() for p in raw_subset.split(",") if p.strip()]
    if not parts:
        return "lite"
    return parts[0] if len(parts) == 1 else parts


def _resolve_datasets(args: argparse.Namespace) -> list[str]:
    if args.datasets.strip():
        return [d.strip() for d in args.datasets.split(",") if d.strip()]
    if args.suite == "v0.1":
        return list(DEFAULT_V0PT1_DATASETS)
    if args.preset == "sweep20":
        return list(SWEEP20_BEYONDARENA_DATASETS)
    return list(DEFAULT_BEYONDARENA_DATASETS)


def _short_dataset_name(name: str) -> str:
    return _HASH_SUFFIX_RE.sub("", name)


def _short_method_name(name: str) -> str:
    return name[:-7] if name.endswith("_BAG_L1") else name


def _fmt_metric(val: Any) -> str:
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return "n/a"
    return f"{fv:.6f}"


def _style_highlight(text: str, stream: TextIO, ansi_code: str = "1;92") -> str:
    try:
        is_tty = bool(stream.isatty())
    except Exception:
        is_tty = False
    if is_tty and not os.environ.get("NO_COLOR"):
        return f"\033[{ansi_code}m{text}\033[0m"
    return text


def _job_cache_exists(results_dir: Path, exp_name: str, dataset: str, repeat: int, fold: int) -> bool:
    base = results_dir / "data" / exp_name / dataset
    for sub in (f"{fold}_{repeat}", f"{repeat}_{fold}"):
        if (base / sub / "results.pkl").exists():
            return True
    return False


def _configure_logging(verbose_ag: bool, log_file: Optional[Path]) -> None:
    if verbose_ag:
        return
    os.environ.setdefault("TQDM_DISABLE", "1")
    warnings.filterwarnings("ignore", category=FutureWarning)
    try:
        import pandas as pd  # type: ignore

        pd.options.mode.chained_assignment = None
        if hasattr(pd, "errors") and hasattr(pd.errors, "SettingWithCopyWarning"):
            warnings.filterwarnings("ignore", category=pd.errors.SettingWithCopyWarning)
    except Exception:
        pass

    for logger_name in (
        "autogluon",
        "autogluon.common",
        "autogluon.core",
        "autogluon.features",
        "autogluon.tabular",
        "tabarena",
        "openml",
        "huggingface_hub",
    ):
        logging.getLogger(logger_name).setLevel(logging.WARNING)

    try:
        from loguru import logger as loguru_logger  # type: ignore

        loguru_logger.remove()
        if log_file is not None:
            loguru_logger.add(str(log_file), level="DEBUG")
        else:
            loguru_logger.add(sys.stderr, level="WARNING")
    except Exception:
        pass


@contextlib.contextmanager
def _quiet_scope(verbose_ag: bool, log_fh: Optional[TextIO], orig_stderr: TextIO) -> Iterator[None]:
    if verbose_ag:
        yield
        return
    if log_fh is not None:
        with contextlib.redirect_stdout(log_fh), contextlib.redirect_stderr(log_fh):
            yield
        return
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            yield
    except Exception:
        captured = buf.getvalue()
        if captured.strip():
            orig_stderr.write(captured)
            orig_stderr.flush()
        raise


def main() -> None:
    args = parse_args()
    orig_stdout = sys.stdout
    orig_stderr = sys.stderr

    out_dir = Path(args.output_dir).resolve() / args.suite
    results_dir = out_dir / "results"
    eval_dir = out_dir / "eval"
    ag_tmp_dir = out_dir / f"ag_tmp_{os.getpid()}"
    results_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)
    ag_tmp_dir.mkdir(parents=True, exist_ok=True)

    log_path: Optional[Path] = Path(args.log_file).resolve() if args.log_file.strip() else None
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)

    _configure_logging(verbose_ag=bool(args.verbose_ag), log_file=log_path)

    log_fh: Optional[TextIO] = open(log_path, "a", encoding="utf-8") if log_path is not None else None
    try:
        subset_arg = _parse_subset(args.subset)
        datasets = _resolve_datasets(args)

        extra_model_kwargs: dict[str, Any] = {}
        ag_args_fit: dict[str, Any] = {}
        if args.num_cpus > 0:
            ag_args_fit["num_cpus"] = int(args.num_cpus)
        if args.max_mem_ratio > 0.0:
            ag_args_fit["ag.max_memory_usage_ratio"] = float(args.max_mem_ratio)
        if ag_args_fit:
            extra_model_kwargs["ag_args_fit"] = ag_args_fit
        if args.tabweave_verbose > 0:
            extra_model_kwargs["verbose"] = int(args.tabweave_verbose)

        model_specs = []
        if args.model in ("tabweave", "both"):
            tw_cfg = TabWeaveTabArenaModel.config_generator()
            model_specs.append(
                (tw_cfg, int(args.n_configs), dict(extra_model_kwargs))
                if extra_model_kwargs
                else (tw_cfg, int(args.n_configs))
            )
        if args.model in ("glt", "both"):
            glt_cfg = GLTTabArenaModel.config_generator()
            model_specs.append(
                (glt_cfg, int(args.n_configs), dict(extra_model_kwargs))
                if extra_model_kwargs
                else (glt_cfg, int(args.n_configs))
            )

        bundle_cls = (
            BeyondArenaExperimentBundle if args.suite == "beyondarena" else TabArenaV0pt1ExperimentBundle
        )
        context_cls = BeyondArenaContext if args.suite == "beyondarena" else TabArenaContext

        with _quiet_scope(bool(args.verbose_ag), log_fh, orig_stderr):
            experiments = bundle_cls(
                models=model_specs,
                sequential_local_fold_fitting=bool(args.sequential_folds),
                model_artifacts_base_path=str(ag_tmp_dir),
                verbosity=2 if args.verbose_ag else 0,
                model_verbosity=4 if args.verbose_ag else 0,
            ).build_experiments()
            context = context_cls(backend="native")
            build_kwargs = {} if args.all_datasets else {"dataset_names": datasets}
            jobs = context.build_jobs(experiments, subset=subset_arg, **build_kwargs)

        exp_order = {exp.name: idx for idx, exp in enumerate(experiments)}
        jobs.sort(
            key=lambda j: (
                j.task.dataset,
                j.task.repeat,
                j.task.fold,
                exp_order.get(j.experiment.name, 9999),
            )
        )

        if args.materialize_only:
            with _quiet_scope(bool(args.verbose_ag), log_fh, orig_stderr):
                with context._cache_scope():
                    collection = context.task_metadata_collection.subset_to_jobs(jobs[:1] if not jobs else jobs)
                    context._check_task_collection_structure(collection)
                    collection.materialize()
            n_tasks = len(collection.tasks) if jobs else 0
            print(
                f"[TabArena Materialize | suite={args.suite} | subset={subset_arg}] "
                f"Materialized {n_tasks} task(s) cleanly.",
                file=orig_stdout,
                flush=True,
            )
            return

        if not jobs:
            print(
                f"[TabArena | suite={args.suite} | subset={subset_arg}] No matching jobs to run.",
                file=orig_stdout,
                flush=True,
            )
            return

        n_unique_ds = len({j.task.dataset for j in jobs})
        print(
            f"[TabArena | suite={args.suite} | subset={subset_arg}] "
            f"{len(experiments)} configs (1 default + {args.n_configs} HPO) × "
            f"{len(jobs) // max(1, len(experiments))} split(s) across {n_unique_ds} dataset(s) "
            f"= {len(jobs)} jobs",
            file=orig_stdout,
            flush=True,
        )

        print(
            f"[TabArena | suite={args.suite} | subset={subset_arg}] "
            f"Materializing {n_unique_ds} dataset(s)...",
            file=orig_stdout,
            flush=True,
        )
        raw_results: list[dict[str, Any]] = []
        split_results: dict[tuple[str, int, int], list[dict[str, Any]]] = defaultdict(list)

        with _quiet_scope(bool(args.verbose_ag), log_fh, orig_stderr):
            context._prepare_experiments(experiments, announce=False)
            with context._cache_scope():
                collection = context.task_metadata_collection.subset_to_jobs(jobs)
                context._check_task_collection_structure(collection)
                collection = collection.materialize()
                runner = ExperimentBatchRunner(
                    expname=str(results_dir),
                    task_metadata=collection,
                    debug_mode=True,
                )

                idx_width = len(str(len(jobs)))
                for idx, job in enumerate(jobs, start=1):
                    ds_full, fold, repeat = job.task.as_triple()
                    ds_short = _short_dataset_name(ds_full)
                    m_short = _short_method_name(job.experiment.name)
                    was_cached = _job_cache_exists(results_dir, job.experiment.name, ds_full, repeat, fold)
                    tag = "cached" if was_cached else "fit   "
                    prefix = (
                        f"[{idx:{idx_width}d}/{len(jobs)}] {ds_short:<30s} r{repeat}f{fold} | "
                        f"{m_short:<13s} [{tag}]"
                    )
                    if args.tabweave_verbose > 0 and not was_cached:
                        print(f"{prefix} START", file=orig_stdout, flush=True)
                    else:
                        print(f"{prefix} ... ", end="", file=orig_stdout, flush=True)

                    t0 = time.perf_counter()
                    res_list = runner.run_jobs([job])
                    wall_s = time.perf_counter() - t0

                    if not res_list:
                        done_msg = f"SKIPPED/FAILED ({wall_s:5.1f}s)"
                        if args.tabweave_verbose > 0 and not was_cached:
                            print(f"  -> {prefix} | {done_msg}", file=orig_stdout, flush=True)
                        else:
                            print(done_msg, file=orig_stdout, flush=True)
                        continue

                    res = res_list[0]
                    raw_results.append(res)
                    split_key = (ds_full, repeat, fold)
                    split_results[split_key].append(res)

                    metric_name = str(res.get("metric", "?"))
                    val_str = _fmt_metric(res.get("metric_error_val"))
                    test_str = _fmt_metric(res.get("metric_error"))
                    train_s = float(res.get("time_train_s", wall_s) or wall_s)
                    done_msg = f"{metric_name:<8s} | val={val_str} | test={test_str} | {train_s:5.1f}s"
                    if args.tabweave_verbose > 0 and not was_cached:
                        bar = "=" * 96
                        res_line = f">>> RESULT {prefix} | {done_msg}"
                        print(
                            f"\n{_style_highlight(bar, orig_stdout, '1;92')}\n"
                            f"{_style_highlight(res_line, orig_stdout, '1;92')}\n"
                            f"{_style_highlight(bar, orig_stdout, '1;92')}\n",
                            file=orig_stdout,
                            flush=True,
                        )
                    else:
                        print(done_msg, file=orig_stdout, flush=True)

                    # Emit 1-line summary once the last job of this (dataset, repeat, fold) finishes
                    is_last_in_split = (
                        idx == len(jobs)
                        or jobs[idx].task.as_triple() != (ds_full, fold, repeat)
                    )
                    if is_last_in_split and len(split_results[split_key]) > 1:
                        s_res = split_results[split_key]
                        def_item = next(
                            (r for r in s_res if "_c1" in str(r.get("framework", ""))),
                            s_res[0],
                        )
                        valid_val = [r for r in s_res if r.get("metric_error_val") is not None]
                        best_val = (
                            min(valid_val, key=lambda r: float(r["metric_error_val"]))
                            if valid_val
                            else s_res[0]
                        )
                        best_test = min(s_res, key=lambda r: float(r["metric_error"]))
                        sbar = "*" * 96
                        sum_line = (
                            f"*** SUMMARY {ds_short} r{repeat}f{fold} ({len(s_res)} cfgs): "
                            f"default={_fmt_metric(def_item.get('metric_error'))} | "
                            f"best_val={_short_method_name(str(best_val.get('framework', '?')))} "
                            f"(val={_fmt_metric(best_val.get('metric_error_val'))}, "
                            f"test={_fmt_metric(best_val.get('metric_error'))}) | "
                            f"best_test={_short_method_name(str(best_test.get('framework', '?')))}="
                            f"{_fmt_metric(best_test.get('metric_error'))}"
                        )
                        print(
                            f"{_style_highlight(sbar, orig_stdout, '1;96')}\n"
                            f"{_style_highlight(sum_line, orig_stdout, '1;96')}\n"
                            f"{_style_highlight(sbar, orig_stdout, '1;96')}\n",
                            file=orig_stdout,
                            flush=True,
                        )

        print(
            f"[TabArena] Completed {len(raw_results)}/{len(jobs)} jobs cleanly.",
            file=orig_stdout,
            flush=True,
        )

        if args.skip_compare or not raw_results:
            return

        print(
            "[TabArena] Comparing against official cached baselines & generating plots...",
            file=orig_stdout,
            flush=True,
        )
        with _quiet_scope(bool(args.verbose_ag), log_fh, orig_stderr):
            context.register(raw_results, new_result_prefix="[New] ")
            leaderboard, per_dataset_results = context.compare(
                output_dir=str(eval_dir),
                return_results=True,
            )
            leaderboard_website = context.leaderboard_to_website_format(leaderboard=leaderboard)

        leaderboard.to_csv(eval_dir / "leaderboard.csv", index=True)
        leaderboard_website.to_csv(eval_dir / "leaderboard_website.csv", index=True)
        per_dataset_results.to_csv(eval_dir / "per_dataset_results.csv", index=False)

        print("\n=== Official TabArena Leaderboard (Website Format) ===", file=orig_stdout)
        print(leaderboard_website.to_string(), file=orig_stdout)
        print(f"\nSaved artifacts to: {eval_dir}", file=orig_stdout, flush=True)
    finally:
        if log_fh is not None:
            log_fh.close()


if __name__ == "__main__":
    main()
