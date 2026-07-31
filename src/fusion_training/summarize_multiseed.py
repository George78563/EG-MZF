"""Summarize all real single-seed results and M6 evidence gates."""

from __future__ import annotations

import os

import json
from pathlib import Path

import numpy as np
import pandas as pd

from fusion_dataset import ROOT, TASKS
from fusion_models import SUPERVISED_MODELS


SEEDS = (42, 123, 2026)
METRICS = ("AUROC_macro", "AUPRC_macro", "F1_macro", "Accuracy_macro")


def run_dir(task: str, model: str, seed: int) -> Path:
    if model.startswith("A"):
        return ROOT / task / "ablations" / model / f"seed_{seed}"
    return ROOT / task / model / f"seed_{seed}"


def main() -> None:
    single_rows = []
    efficiency_rows = []
    per_class_rows = []
    for task in TASKS:
        for model in SUPERVISED_MODELS:
            for seed in SEEDS:
                path = run_dir(task, model, seed)
                summary = pd.read_csv(path / "summary_results.csv").iloc[0].to_dict()
                config = json.loads((path / "config.json").read_text(encoding="utf-8"))
                single_rows.append(summary)
                efficiency_rows.append(
                    {
                        "task": task,
                        "model": model,
                        "seed": seed,
                        "trainable_parameters": config["trainable_parameters"],
                        "checkpoint_bytes": config["checkpoint_bytes"],
                        "best_epoch": config["best_epoch"],
                        "completed_epochs": config["completed_epochs"],
                        "mean_epoch_seconds": config["mean_epoch_seconds"],
                        "total_seconds": config[
                            "total_training_and_evaluation_seconds"
                        ],
                        "test_inference_seconds": config["test_inference_seconds"],
                        "peak_gpu_memory_bytes": config["peak_gpu_memory_bytes"],
                    }
                )
                frame = pd.read_csv(path / "per_class_results.csv")
                frame.insert(0, "seed", seed)
                frame.insert(0, "model", model)
                frame.insert(0, "task", task)
                per_class_rows.extend(frame.to_dict("records"))
        # A4 is scientifically identical to M2 and is intentionally not retrained.
        for seed in SEEDS:
            source = next(
                row
                for row in single_rows
                if row["task"] == task
                and row["model"] == "M2_melp_global_beat"
                and int(row["seed"]) == seed
            )
            single_rows.append({**source, "model": "A4_without_zeta"})
            source_classes = [
                row
                for row in per_class_rows
                if row["task"] == task
                and row["model"] == "M2_melp_global_beat"
                and int(row["seed"]) == seed
            ]
            per_class_rows.extend(
                [{**row, "model": "A4_without_zeta"} for row in source_classes]
            )
    single = pd.DataFrame(single_rows)
    single.to_csv(ROOT / "all_single_seed_results.csv", index=False)
    efficiency = pd.DataFrame(efficiency_rows)
    efficiency.to_csv(ROOT / "model_efficiency.csv", index=False)
    per_class = pd.DataFrame(per_class_rows)
    per_class.to_csv(ROOT / "per_class_all_seeds.csv", index=False)

    long_rows = []
    paper_rows = []
    all_models = list(SUPERVISED_MODELS) + ["A4_without_zeta"]
    for task in TASKS:
        for model in all_models:
            subset = single[(single.task == task) & (single.model == model)]
            if sorted(subset.seed.astype(int)) != list(SEEDS):
                raise RuntimeError(f"Missing seed: {task}/{model}")
            paper = {"task": task, "model": model}
            for metric in METRICS:
                by_seed = {
                    int(row.seed): float(getattr(row, metric))
                    for row in subset.itertuples()
                }
                values = np.asarray([by_seed[seed] for seed in SEEDS])
                mean = float(values.mean())
                std = float(values.std(ddof=1))
                long_rows.append(
                    {
                        "task": task,
                        "model": model,
                        "metric": metric,
                        "seed_42": by_seed[42],
                        "seed_123": by_seed[123],
                        "seed_2026": by_seed[2026],
                        "mean": mean,
                        "std": std,
                    }
                )
                paper[f"{metric}_mean"] = mean
                paper[f"{metric}_std"] = std
                paper[f"{metric}_mean_std"] = f"{mean:.4f} ± {std:.4f}"
            paper_rows.append(paper)
    pd.DataFrame(long_rows).to_csv(ROOT / "multiseed_summary.csv", index=False)
    pd.DataFrame(paper_rows).to_csv(ROOT / "paper_table_mean_std.csv", index=False)

    m0_rows = []
    for task in TASKS:
        m0_rows.append(
            pd.read_csv(ROOT / task / "M0_zeta_raw" / "summary_results.csv").iloc[
                0
            ].to_dict()
        )
    pd.DataFrame(m0_rows).to_csv(ROOT / "zeta_raw_results.csv", index=False)

    gate_rows = []
    for task in TASKS:
        class_names = None
        seed_gates = []
        seed_scales = []
        for seed in SEEDS:
            path = (
                ROOT
                / task
                / "M6_evidence_gated"
                / f"seed_{seed}"
                / "test_predictions.npz"
            )
            with np.load(path, allow_pickle=False) as saved:
                names = [str(value) for value in saved["class_names"]]
                if class_names is None:
                    class_names = names
                elif names != class_names:
                    raise RuntimeError(f"{task}: M6 class order differs")
                seed_gates.append(saved["evidence_gates"])
                seed_scales.append(saved["effective_scales"])
        for class_index, class_name in enumerate(class_names or []):
            for seed_index, seed in enumerate(SEEDS):
                values = seed_gates[seed_index][:, class_index]
                gate_rows.append(
                    {
                        "task": task,
                        "class_name": class_name,
                        "seed": seed,
                        "gate_mean": float(values.mean()),
                        "gate_std": float(values.std(ddof=1)),
                        "gate_min": float(values.min()),
                        "gate_max": float(values.max()),
                        "effective_scale": float(seed_scales[seed_index][class_index]),
                    }
                )
    pd.DataFrame(gate_rows).to_csv(ROOT / "gate_analysis.csv", index=False)
    print(
        f"summary complete: {len(single_rows)} single-seed rows, "
        f"{len(long_rows)} metric summary rows"
    )


if __name__ == "__main__":
    main()
