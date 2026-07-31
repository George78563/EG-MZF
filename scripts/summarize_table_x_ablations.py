"""Independently recompute saved predictions and build the compact Table X."""

from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    roc_auc_score,
)


RELEASE_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = RELEASE_ROOT.parent
RUN_ROOT = WORKSPACE / "reproduction_runs" / "ablation_table_x_001"
TRAINING_ROOT = RUN_ROOT / "fusion_training"
TASKS = (
    ("super_class", "Super-class"),
    ("rhythm", "Rhythm"),
    ("form", "Form"),
    ("sub_class_official22", "Sub-class Official22"),
)
SEEDS = (42, 123, 2026)
MODELS = (
    (
        "M6_evidence_gated",
        "EG-MZF (Full)",
        "None",
        False,
    ),
    (
        "A1_without_beat",
        "w/o Beat",
        "Beat mean and beat max",
        True,
    ),
    (
        "A5_probability_only_gate",
        "Probability-only Evidence",
        "Positive/negative similarities and margins",
        True,
    ),
    (
        "A3_without_gate",
        "w/o Evidence Gate",
        "Sample-adaptive evidence gate; q_c=1",
        True,
    ),
    (
        "A4_without_zeta_strict",
        "w/o ZETA",
        "ZETA scores, evidence statistics, and gate",
        True,
    ),
)
METRICS = ("AUROC_macro", "AUPRC_macro", "F1_macro", "Accuracy_macro")


def now() -> str:
    return datetime.now().astimezone().isoformat()


def write_json(path: Path, value: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def write_csv(path: Path, rows: list[dict[str, object]], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run_dir(task: str, model: str, ablation: bool, seed: int) -> Path:
    if ablation:
        return TRAINING_ROOT / task / "ablations" / model / f"seed_{seed}"
    return TRAINING_ROOT / task / model / f"seed_{seed}"


def recompute(
    labels: np.ndarray,
    probabilities: np.ndarray,
    thresholds: np.ndarray,
) -> dict[str, float]:
    predictions = probabilities >= thresholds.reshape(1, -1)
    per_class = []
    for index in range(labels.shape[1]):
        target = labels[:, index].astype(np.uint8)
        predicted = predictions[:, index].astype(np.uint8)
        if target.min() == target.max():
            raise ValueError(f"class {index} does not contain both outcomes")
        per_class.append(
            {
                "AUROC": float(roc_auc_score(target, probabilities[:, index])),
                "AUPRC": float(
                    average_precision_score(target, probabilities[:, index])
                ),
                "F1": float(f1_score(target, predicted, zero_division=0)),
                "Accuracy": float(accuracy_score(target, predicted)),
            }
        )
    return {
        "AUROC_macro": float(np.mean([row["AUROC"] for row in per_class])),
        "AUPRC_macro": float(np.mean([row["AUPRC"] for row in per_class])),
        "F1_macro": float(np.mean([row["F1"] for row in per_class])),
        "Accuracy_macro": float(np.mean([row["Accuracy"] for row in per_class])),
    }


def format_pair(row: dict[str, object]) -> str:
    return (
        f"{row['AUROC_macro_mean']:.4f} ± {row['AUROC_macro_std']:.4f} / "
        f"{row['AUPRC_macro_mean']:.4f} ± {row['AUPRC_macro_std']:.4f}"
    )


def main() -> None:
    completion = json.loads(
        (RUN_ROOT / "TABLE_X_ABLATION_TRAINING_COMPLETE.json").read_text(
            encoding="utf-8"
        )
    )
    if completion["status"] != "completed" or completion["failed_runs"] != 0:
        raise RuntimeError("Training completion marker is not clean")

    seed_rows: list[dict[str, object]] = []
    run_checks = []
    references: dict[str, dict[str, np.ndarray]] = {}
    maximum_error = 0.0

    for task, task_label in TASKS:
        for model, paper_label, changed_component, ablation in MODELS:
            for seed in SEEDS:
                directory = run_dir(task, model, ablation, seed)
                config_path = directory / "config.json"
                prediction_path = directory / "test_predictions.npz"
                summary_path = directory / "summary_results.csv"
                for required in (
                    config_path,
                    prediction_path,
                    summary_path,
                    directory / "console.log",
                    directory / "train_log.csv",
                    directory / "best_model.pt",
                    directory / "validation_thresholds.csv",
                ):
                    if not required.is_file():
                        raise FileNotFoundError(required)

                config = json.loads(config_path.read_text(encoding="utf-8"))
                if config["status"] != "completed":
                    raise RuntimeError(f"Incomplete run: {directory}")
                if config["test_evaluation_count"] != 1:
                    raise RuntimeError(f"Invalid test count: {directory}")
                if model == "A4_without_zeta_strict":
                    expected = {
                        "learning_rate": 3e-4,
                        "patience": 12,
                        "scheduler": None,
                        "gradient_clip_norm": 5.0,
                    }
                    for key, value in expected.items():
                        if config[key] != value:
                            raise RuntimeError(f"A4 strict mismatch {key}: {directory}")

                saved = np.load(prediction_path, allow_pickle=False)
                ecg_id = saved["ecg_id"]
                labels = saved["labels"].astype(np.float64)
                probabilities = saved["probabilities"].astype(np.float64)
                thresholds = saved["thresholds"].astype(np.float64)
                class_names = saved["class_names"].astype(str)
                saved_predictions = saved["predictions"].astype(np.uint8)
                if not np.isfinite(probabilities).all():
                    raise ValueError(f"Non-finite probability: {directory}")
                if probabilities.min() < 0.0 or probabilities.max() > 1.0:
                    raise ValueError(f"Probability outside [0,1]: {directory}")
                if not np.array_equal(
                    saved_predictions,
                    (probabilities >= thresholds.reshape(1, -1)).astype(np.uint8),
                ):
                    raise ValueError(f"Saved binary predictions differ: {directory}")

                reference = references.setdefault(
                    task,
                    {
                        "ecg_id": ecg_id.copy(),
                        "labels": labels.copy(),
                        "class_names": class_names.copy(),
                    },
                )
                if not np.array_equal(ecg_id, reference["ecg_id"]):
                    raise ValueError(f"ecg_id alignment failure: {directory}")
                if not np.array_equal(labels, reference["labels"]):
                    raise ValueError(f"label alignment failure: {directory}")
                if not np.array_equal(class_names, reference["class_names"]):
                    raise ValueError(f"class order failure: {directory}")

                metrics = recompute(labels, probabilities, thresholds)
                with summary_path.open("r", encoding="utf-8-sig", newline="") as handle:
                    stored = next(csv.DictReader(handle))
                errors = {
                    metric: abs(metrics[metric] - float(stored[metric]))
                    for metric in METRICS
                }
                run_error = max(errors.values())
                maximum_error = max(maximum_error, run_error)
                if run_error > 1e-12:
                    raise ValueError(
                        f"Metric mismatch {run_error:.3e}: {directory}"
                    )
                row: dict[str, object] = {
                    "task": task,
                    "task_label": task_label,
                    "model": model,
                    "paper_label": paper_label,
                    "changed_component": changed_component,
                    "seed": seed,
                    **metrics,
                }
                seed_rows.append(row)
                run_checks.append(
                    {
                        "task": task,
                        "model": model,
                        "seed": seed,
                        "samples": int(labels.shape[0]),
                        "classes": int(labels.shape[1]),
                        "maximum_metric_absolute_error": run_error,
                        "status": "passed",
                    }
                )

    if len(seed_rows) != len(TASKS) * len(MODELS) * len(SEEDS):
        raise RuntimeError("Unexpected number of seed rows")

    aggregate_rows: list[dict[str, object]] = []
    for task, task_label in TASKS:
        for model, paper_label, changed_component, _ in MODELS:
            selected = [
                row
                for row in seed_rows
                if row["task"] == task and row["model"] == model
            ]
            aggregate: dict[str, object] = {
                "task": task,
                "task_label": task_label,
                "model": model,
                "paper_label": paper_label,
                "changed_component": changed_component,
                "n_seeds": len(selected),
            }
            for metric in METRICS:
                values = np.asarray([row[metric] for row in selected], dtype=np.float64)
                aggregate[f"{metric}_mean"] = float(values.mean())
                aggregate[f"{metric}_std"] = float(values.std(ddof=1))
            aggregate_rows.append(aggregate)

    seed_fields = [
        "task",
        "task_label",
        "model",
        "paper_label",
        "changed_component",
        "seed",
        *METRICS,
    ]
    aggregate_fields = [
        "task",
        "task_label",
        "model",
        "paper_label",
        "changed_component",
        "n_seeds",
        *[
            field
            for metric in METRICS
            for field in (f"{metric}_mean", f"{metric}_std")
        ],
    ]
    write_csv(RUN_ROOT / "table_x_seed_results.csv", seed_rows, seed_fields)
    write_csv(
        RUN_ROOT / "table_x_results_long.csv", aggregate_rows, aggregate_fields
    )

    compact_rows = []
    for model, paper_label, changed_component, _ in MODELS:
        compact: dict[str, object] = {
            "model": paper_label,
            "removed_or_changed_component": changed_component,
        }
        for task, task_label in TASKS:
            row = next(
                value
                for value in aggregate_rows
                if value["task"] == task and value["model"] == model
            )
            compact[task_label] = format_pair(row)
        compact_rows.append(compact)
    compact_fields = [
        "model",
        "removed_or_changed_component",
        *[label for _, label in TASKS],
    ]
    write_csv(RUN_ROOT / "table_x_filled.csv", compact_rows, compact_fields)

    header = (
        "| Model | Removed or changed component | Super-class | Rhythm | Form | "
        "Sub-class Official22 |\n"
        "|---|---|---:|---:|---:|---:|\n"
    )
    lines = [header]
    for row in compact_rows:
        lines.append(
            "| "
            + " | ".join(str(row[field]) for field in compact_fields)
            + " |\n"
        )
    lines.extend(
        [
            "\n",
            "Values are Macro AUROC / Macro AUPRC (mean ± sample standard "
            "deviation) over seeds 42, 123, and 2026.\n",
            "Sub-class Official22 excludes ISCA because no official "
            "Expert-Reviewed observation is available.\n",
        ]
    )
    (RUN_ROOT / "TABLE_X_FILLED.md").write_text("".join(lines), encoding="utf-8")

    validation = {
        "status": "passed",
        "validated_at": now(),
        "models_loaded": False,
        "runs_validated": len(run_checks),
        "expected_runs": len(TASKS) * len(MODELS) * len(SEEDS),
        "maximum_metric_absolute_error": maximum_error,
        "tolerance": 1e-12,
        "all_ecg_ids_aligned": True,
        "all_labels_aligned": True,
        "all_class_names_aligned": True,
        "all_probabilities_finite_and_bounded": True,
        "all_test_evaluation_counts_equal_one": True,
        "a4_strict_protocol_verified": True,
        "run_checks": run_checks,
    }
    write_json(RUN_ROOT / "validation_report.json", validation)
    write_json(
        RUN_ROOT / "TABLE_X_ABLATION_COMPLETE.json",
        {
            "status": "complete",
            "completed_at": now(),
            "training_runs": len(seed_rows),
            "failed_runs": 0,
            "independent_validation": "passed",
            "maximum_metric_absolute_error": maximum_error,
            "table_csv": str(RUN_ROOT / "table_x_filled.csv"),
            "table_markdown": str(RUN_ROOT / "TABLE_X_FILLED.md"),
        },
    )
    print((RUN_ROOT / "TABLE_X_FILLED.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
