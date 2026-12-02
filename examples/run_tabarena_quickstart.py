"""Run TabWeave on the official TabArena benchmark and compare against cached baselines.

Supports two official TabArena suites:
  - ``beyondarena`` (default): HuggingFace/data-foundry-backed TabArena benchmark
    with 32 SOTA cached baselines (avoids OpenML split-server outages).
  - ``v0.1``: Classic OpenML-backed TabArena-v0.1 benchmark with 75 cached baselines.

Usage:
    # Diverse 8-dataset BeyondArena-Lite quickstart (1 default + 5 HPO configs = 6 configs/task):
    .tabarena_venv/bin/python examples/run_tabarena_quickstart.py --n-configs 5

    # Larger 20-dataset BeyondArena-Lite sweep (1 default + 15 HPO configs = 16 configs/task):
    .tabarena_venv/bin/python examples/run_tabarena_quickstart.py --preset sweep20 --n-configs 15

    # Full BeyondArena-Lite (all Lite datasets, default + 25 HPO configs):
    .tabarena_venv/bin/python examples/run_tabarena_quickstart.py --lite-all --n-configs 25

    # Classic TabArena-v0.1 (requires working OpenML api_splits):
    .tabarena_venv/bin/python examples/run_tabarena_quickstart.py --suite v0.1 --n-configs 5
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
_PY_BINDINGS = _REPO_ROOT / "bindings" / "python"
if str(_PY_BINDINGS) not in sys.path:
    sys.path.insert(0, str(_PY_BINDINGS))

# Import TabWeave before AutoGluon/PyTorch so libtabweave's OpenMP runtime initializes first on macOS.
import tabweave  # noqa: F401,E402
from tabweave_tabarena import TabWeaveTabArenaModel  # noqa: E402

from tabarena.benchmark.experiment import (  # noqa: E402
    BeyondArenaExperimentBundle,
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
        "--preset",
        choices=["quickstart", "sweep20"],
        default="quickstart",
        help="Dataset preset when --datasets and --lite-all are unset (default: quickstart).",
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
        "--lite-all",
        action="store_true",
        help="Run all Lite datasets in the selected suite instead of a dataset subset.",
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
        help="Fit the 8 outer CV folds sequentially in-process (recommended on macOS).",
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
    return parser.parse_args()


def _resolve_datasets(args: argparse.Namespace) -> list[str]:
    if args.datasets.strip():
        return [d.strip() for d in args.datasets.split(",") if d.strip()]
    if args.suite == "v0.1":
        return list(DEFAULT_V0PT1_DATASETS)
    if args.preset == "sweep20":
        return list(SWEEP20_BEYONDARENA_DATASETS)
    return list(DEFAULT_BEYONDARENA_DATASETS)


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir).resolve() / args.suite
    results_dir = out_dir / "results"
    eval_dir = out_dir / "eval"
    ag_tmp_dir = out_dir / f"ag_tmp_{os.getpid()}"
    results_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)
    ag_tmp_dir.mkdir(parents=True, exist_ok=True)

    datasets = _resolve_datasets(args)

    model_cfg = TabWeaveTabArenaModel.config_generator()
    extra_model_kwargs = {"ag_args_fit": {"num_cpus": int(args.num_cpus)}} if args.num_cpus > 0 else {}
    model_spec = (
        (model_cfg, int(args.n_configs), extra_model_kwargs)
        if extra_model_kwargs
        else (model_cfg, int(args.n_configs))
    )

    bundle_cls = (
        BeyondArenaExperimentBundle if args.suite == "beyondarena" else TabArenaV0pt1ExperimentBundle
    )
    context_cls = BeyondArenaContext if args.suite == "beyondarena" else TabArenaContext

    experiments = bundle_cls(
        models=[model_spec],
        sequential_local_fold_fitting=bool(args.sequential_folds),
        model_artifacts_base_path=str(ag_tmp_dir),
    ).build_experiments()

    context = context_cls(backend="native")
    build_kwargs = {} if args.lite_all else {"dataset_names": datasets}

    if args.materialize_only:
        jobs = context.build_jobs(experiments[:1], subset="lite", **build_kwargs)
        with context._cache_scope():
            collection = context.task_metadata_collection.subset_to_jobs(jobs)
            context._check_task_collection_structure(collection)
            collection.materialize()
        print(
            f"[TabArena Materialize | suite={args.suite}] Materialized "
            f"{len(collection.tasks)} task(s) cleanly."
        )
        return

    print(
        f"[TabArena Quickstart | suite={args.suite}] Running {len(experiments)} TabWeave configs "
        f"(1 default + {args.n_configs} HPO) across "
        f"{'all Lite datasets' if args.lite_all else f'{len(datasets)} datasets: {datasets}'}"
    )

    raw_results = context.build_and_run_jobs(
        experiments,
        expname=str(results_dir),
        subset="lite",
        build_kwargs=build_kwargs,
        new_result_prefix="[New] ",
        debug_mode=True,
    )
    print(f"[TabArena Quickstart] Completed {len(raw_results)} task-config jobs.")

    if args.skip_compare:
        print("[TabArena Quickstart] --skip-compare set; exiting after caching job results.")
        return

    leaderboard, per_dataset_results = context.compare(
        output_dir=str(eval_dir),
        return_results=True,
    )
    leaderboard_website = context.leaderboard_to_website_format(leaderboard=leaderboard)

    leaderboard.to_csv(eval_dir / "leaderboard.csv", index=True)
    leaderboard_website.to_csv(eval_dir / "leaderboard_website.csv", index=True)
    per_dataset_results.to_csv(eval_dir / "per_dataset_results.csv", index=False)

    print("\n=== Official TabArena Leaderboard (Website Format) ===")
    print(leaderboard_website.to_string())
    print(f"\nSaved artifacts to: {eval_dir}")


if __name__ == "__main__":
    main()
