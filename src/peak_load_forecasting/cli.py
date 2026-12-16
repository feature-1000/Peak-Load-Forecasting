from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from .config import PROJECT_ROOT, PipelineConfig
from .models import MODEL_ORDER
from .pipeline import prepare_dataset, run_training
from .plotting import run_plotting
from .shap_analysis import run_shap_analysis


def _common_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--load-path", type=Path, default=Path("data/dataset.csv"))
    parser.add_argument(
        "--weather-path", type=Path, default=Path("data/气象资料（国家站）.xlsx")
    )
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--figures-dir", type=Path, default=Path("Figure"))
    parser.add_argument("--tables-dir", type=Path, default=Path("Tables"))
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--test-ratio", type=float, default=0.20)
    parser.add_argument("--n-estimators", type=int, default=100)
    parser.add_argument("--tabpfn-device", default="cpu", choices=["cpu", "cuda", "auto"])
    return parser


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="peak-load-forecast",
        description="Leakage-safe day-ahead peak-load forecasting pipeline.",
    )
    common = _common_parser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("prepare", parents=[common], help="Validate inputs and build features.")

    train = subparsers.add_parser("train", parents=[common], help="Train and evaluate models.")
    train.add_argument(
        "--models",
        default=",".join(MODEL_ORDER),
        help="Comma-separated model names.",
    )
    subparsers.add_parser("plot", parents=[common], help="Create paper tables and figures.")

    shap_parser = subparsers.add_parser("shap", parents=[common], help="Run optional SHAP analysis.")
    shap_parser.add_argument("--sample-size", type=int, default=10)
    shap_parser.add_argument("--background-size", type=int, default=20)

    run_all = subparsers.add_parser("all", parents=[common], help="Train, optionally explain, and plot.")
    run_all.add_argument("--models", default=",".join(MODEL_ORDER))
    run_all.add_argument("--run-shap", action="store_true")
    run_all.add_argument("--shap-sample-size", type=int, default=10)
    return parser


def _config(args: argparse.Namespace) -> PipelineConfig:
    return PipelineConfig(
        project_root=args.project_root,
        load_path=args.load_path,
        weather_path=args.weather_path,
        artifacts_dir=args.artifacts_dir,
        figures_dir=args.figures_dir,
        tables_dir=args.tables_dir,
        random_state=args.random_state,
        test_ratio=args.test_ratio,
        n_estimators=args.n_estimators,
        tabpfn_device=args.tabpfn_device,
    ).resolve()


def _model_names(value: str) -> list[str]:
    return [name.strip() for name in value.split(",") if name.strip()]


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    config = _config(args)
    if args.command == "prepare":
        table, features = prepare_dataset(config)
        print(f"Prepared {len(table)} samples with {len(features)} selected features.")
    elif args.command == "train":
        run_training(config, _model_names(args.models))
    elif args.command == "plot":
        run_plotting(config)
    elif args.command == "shap":
        run_shap_analysis(config, args.sample_size, args.background_size)
    elif args.command == "all":
        run_training(config, _model_names(args.models))
        if args.run_shap:
            run_shap_analysis(config, args.shap_sample_size)
        run_plotting(config)


if __name__ == "__main__":
    main()
