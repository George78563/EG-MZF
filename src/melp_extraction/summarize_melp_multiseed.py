"""Aggregate completed MELP linear-probe runs across fixed random seeds.

This script reads only the per-seed result directories. It does not train a
model, modify embeddings, or alter any existing per-seed result.
"""

from __future__ import annotations

import os

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


TASKS = ("super_class", "rhythm", "sub_class", "form")
SEEDS = (42, 123, 2026)
METRICS = ("AUROC_macro", "AUPRC_macro", "F1_macro", "Accuracy_macro")


def parse_args() -> argparse.Namespace:
    project_root = Path(os.environ.get("EG_MZF_MELP_ROOT", Path(__file__).resolve().parents[2]))
    parser = argparse.ArgumentParser(
        description="Summarize completed MELP linear-probe runs across seeds."
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=project_root / "outputs" / "melp_linear_probe",
        help="Directory containing {task}/seed_{seed}/ result folders.",
    )
    return parser.parse_args()


def load_run(output_root: Path, task: str, seed: int) -> dict[str, float]:
    run_dir = output_root / task / f"seed_{seed}"
    config_path = run_dir / "config.json"
    summary_path = run_dir / "summary_results.csv"

    if not config_path.is_file() or not summary_path.is_file():
        raise FileNotFoundError(f"Incomplete result directory: {run_dir}")

    with config_path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)

    if config.get("status") != "completed":
        raise ValueError(f"Run is not completed: {run_dir}")
    if config.get("task") != task or int(config.get("seed")) != seed:
        raise ValueError(f"Task/seed mismatch in {config_path}")
    if int(config.get("test_evaluation_count", 0)) != 1:
        raise ValueError(f"Expected one test evaluation in {config_path}")

    frame = pd.read_csv(summary_path)
    if len(frame) != 1 or frame.loc[0, "task"] != task:
        raise ValueError(f"Unexpected summary format: {summary_path}")

    values = {metric: float(frame.loc[0, metric]) for metric in METRICS}
    if not np.isfinite(list(values.values())).all():
        raise ValueError(f"Non-finite metric found in {summary_path}")
    return values


def main() -> None:
    args = parse_args()
    output_root = args.output_root.resolve()

    results: dict[tuple[str, int], dict[str, float]] = {}
    for task in TASKS:
        for seed in SEEDS:
            results[(task, seed)] = load_run(output_root, task, seed)

    multiseed_rows: list[dict[str, float | str]] = []
    paper_rows: list[dict[str, float | str]] = []

    for task in TASKS:
        paper_row: dict[str, float | str] = {"task": task}
        for metric in METRICS:
            values = np.asarray(
                [results[(task, seed)][metric] for seed in SEEDS],
                dtype=np.float64,
            )
            mean = float(values.mean())
            std = float(values.std(ddof=1))
            multiseed_rows.append(
                {
                    "task": task,
                    "metric": metric,
                    **{
                        f"seed_{seed}": results[(task, seed)][metric]
                        for seed in SEEDS
                    },
                    "mean": mean,
                    "std": std,
                }
            )
            paper_row[f"{metric}_mean"] = mean
            paper_row[f"{metric}_std"] = std
        paper_rows.append(paper_row)

    multiseed_path = output_root / "multiseed_summary.csv"
    paper_path = output_root / "paper_table_mean_std.csv"
    pd.DataFrame(multiseed_rows).to_csv(multiseed_path, index=False)
    pd.DataFrame(paper_rows).to_csv(paper_path, index=False)

    print("Seeds:", list(SEEDS))
    print("Standard deviation: sample SD (ddof=1)")
    print("Saved:", multiseed_path)
    print("Saved:", paper_path)


if __name__ == "__main__":
    main()
