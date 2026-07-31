"""Independently validate all saved v2 predictions and fill Table X."""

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
RUN_ROOT = WORKSPACE / "reproduction_runs" / "ablation_table_x_v2_001"
TRAINING_ROOT = RUN_ROOT / "fusion_training"
TASKS = (
    ("super_class", "Super-class"),
    ("rhythm", "Rhythm"),
    ("form", "Form"),
    ("sub_class_official22", "Sub-class Official22"),
)
SEEDS = (42, 123, 2026)
MODELS = (
    ("V2_full", "EG-MZF v2 (Full)", "None", False),
    (
        "V2_without_classwise_beat",
        "w/o Class-wise Beat Attention",
        "Class-wise attention over 14 MELP beat embeddings",
        True,
    ),
    (
        "V2_zeta_score_only",
        "ZETA Score Only",
        "Raw positive/negative observation-pair evidence",
        True,
    ),
    (
        "V2_without_reliability_gate",
        "w/o Reliability Gate",
        "Label-supervised sample/class reliability gate",
        True,
    ),
    (
        "V2_without_zeta_evidence",
        "w/o ZETA Evidence",
        "All ZETA score and observation evidence",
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


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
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
    binary = probabilities >= thresholds.reshape(1, -1)
    rows = []
    for class_index in range(labels.shape[1]):
        target = labels[:, class_index].astype(np.uint8)
        prediction = binary[:, class_index].astype(np.uint8)
        if target.min() == target.max():
            raise ValueError(f"class {class_index} lacks one outcome")
        rows.append(
            {
                "AUROC": float(
                    roc_auc_score(target, probabilities[:, class_index])
                ),
                "AUPRC": float(
                    average_precision_score(
                        target, probabilities[:, class_index]
                    )
                ),
                "F1": float(f1_score(target, prediction, zero_division=0)),
                "Accuracy": float(accuracy_score(target, prediction)),
            }
        )
    return {
        "AUROC_macro": float(np.mean([x["AUROC"] for x in rows])),
        "AUPRC_macro": float(np.mean([x["AUPRC"] for x in rows])),
        "F1_macro": float(np.mean([x["F1"] for x in rows])),
        "Accuracy_macro": float(np.mean([x["Accuracy"] for x in rows])),
    }


def format_pair(row: dict) -> str:
    return (
        f"{row['AUROC_macro_mean']:.4f} ± {row['AUROC_macro_std']:.4f} / "
        f"{row['AUPRC_macro_mean']:.4f} ± {row['AUPRC_macro_std']:.4f}"
    )


def main() -> None:
    marker = json.loads(
        (RUN_ROOT / "TABLE_X_V2_TRAINING_COMPLETE.json").read_text(
            encoding="utf-8"
        )
    )
    if marker["status"] != "completed" or marker["failed_runs"] != 0:
        raise RuntimeError("formal training completion marker is not clean")
    seed_rows: list[dict] = []
    checks: list[dict] = []
    references: dict[str, dict[str, np.ndarray]] = {}
    maximum_error = 0.0

    for task, task_label in TASKS:
        for model, paper_label, component, ablation in MODELS:
            for seed in SEEDS:
                directory = run_dir(task, model, ablation, seed)
                required = (
                    "config.json",
                    "best_model.pt",
                    "console.log",
                    "train_log.csv",
                    "validation_thresholds.csv",
                    "per_class_results.csv",
                    "summary_results.csv",
                    "test_predictions.npz",
                )
                for name in required:
                    if not (directory / name).is_file():
                        raise FileNotFoundError(directory / name)
                config = json.loads(
                    (directory / "config.json").read_text(encoding="utf-8")
                )
                if config["status"] != "completed":
                    raise RuntimeError(f"incomplete run {directory}")
                if config["test_evaluation_count"] != 1:
                    raise RuntimeError(f"test count is not one: {directory}")
                saved = np.load(directory / "test_predictions.npz", allow_pickle=False)
                ecg_id = saved["ecg_id"]
                labels = saved["labels"].astype(np.float64)
                probabilities = saved["probabilities"].astype(np.float64)
                thresholds = saved["thresholds"].astype(np.float64)
                class_names = saved["class_names"].astype(str)
                predictions = saved["predictions"].astype(np.uint8)
                if len(np.unique(ecg_id)) != len(ecg_id):
                    raise ValueError(f"duplicate ecg_id: {directory}")
                if not np.isfinite(probabilities).all():
                    raise ValueError(f"non-finite probability: {directory}")
                if probabilities.min() < 0 or probabilities.max() > 1:
                    raise ValueError(f"probability outside [0,1]: {directory}")
                expected_predictions = (
                    probabilities >= thresholds.reshape(1, -1)
                ).astype(np.uint8)
                if not np.array_equal(predictions, expected_predictions):
                    raise ValueError(f"threshold mismatch: {directory}")
                reference = references.setdefault(
                    task,
                    {
                        "ecg_id": ecg_id.copy(),
                        "labels": labels.copy(),
                        "class_names": class_names.copy(),
                    },
                )
                for key, values in (
                    ("ecg_id", ecg_id),
                    ("labels", labels),
                    ("class_names", class_names),
                ):
                    if not np.array_equal(values, reference[key]):
                        raise ValueError(f"{key} alignment failure: {directory}")
                metrics = recompute(labels, probabilities, thresholds)
                with (directory / "summary_results.csv").open(
                    "r", encoding="utf-8-sig", newline=""
                ) as handle:
                    stored = next(csv.DictReader(handle))
                errors = {
                    metric: abs(metrics[metric] - float(stored[metric]))
                    for metric in METRICS
                }
                run_error = max(errors.values())
                maximum_error = max(maximum_error, run_error)
                if run_error > 1e-12:
                    raise ValueError(f"metric mismatch {run_error}: {directory}")
                seed_rows.append(
                    {
                        "task": task,
                        "task_label": task_label,
                        "model": model,
                        "paper_label": paper_label,
                        "removed_or_changed_component": component,
                        "seed": seed,
                        **metrics,
                    }
                )
                checks.append(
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

    aggregate_rows: list[dict] = []
    for task, task_label in TASKS:
        for model, paper_label, component, _ in MODELS:
            selected = [
                x
                for x in seed_rows
                if x["task"] == task and x["model"] == model
            ]
            aggregate = {
                "task": task,
                "task_label": task_label,
                "model": model,
                "paper_label": paper_label,
                "removed_or_changed_component": component,
                "n_seeds": len(selected),
            }
            for metric in METRICS:
                values = np.asarray([x[metric] for x in selected], dtype=np.float64)
                aggregate[f"{metric}_mean"] = float(values.mean())
                aggregate[f"{metric}_std"] = float(values.std(ddof=1))
            aggregate_rows.append(aggregate)

    seed_fields = [
        "task",
        "task_label",
        "model",
        "paper_label",
        "removed_or_changed_component",
        "seed",
        *METRICS,
    ]
    aggregate_fields = [
        "task",
        "task_label",
        "model",
        "paper_label",
        "removed_or_changed_component",
        "n_seeds",
        *[
            field
            for metric in METRICS
            for field in (f"{metric}_mean", f"{metric}_std")
        ],
    ]
    write_csv(RUN_ROOT / "table_x_v2_seed_results.csv", seed_rows, seed_fields)
    write_csv(
        RUN_ROOT / "table_x_v2_results_long.csv",
        aggregate_rows,
        aggregate_fields,
    )

    compact_rows = []
    for model, paper_label, component, _ in MODELS:
        compact = {
            "model": paper_label,
            "removed_or_changed_component": component,
        }
        for task, task_label in TASKS:
            row = next(
                x
                for x in aggregate_rows
                if x["task"] == task and x["model"] == model
            )
            compact[task_label] = format_pair(row)
        compact_rows.append(compact)
    compact_fields = [
        "model",
        "removed_or_changed_component",
        *[label for _, label in TASKS],
    ]
    write_csv(RUN_ROOT / "table_x_v2_filled.csv", compact_rows, compact_fields)

    lines = [
        "| Model | Removed or changed component | Super-class | Rhythm | Form | "
        "Sub-class Official22 |\n",
        "|---|---|---:|---:|---:|---:|\n",
    ]
    for row in compact_rows:
        lines.append(
            "| " + " | ".join(str(row[field]) for field in compact_fields) + " |\n"
        )
    lines.extend(
        [
            "\n",
            "Values are Macro AUROC / Macro AUPRC (mean ± sample standard "
            "deviation) over seeds 42, 123, and 2026.\n",
            "All values are independently recomputed from saved test predictions; "
            "test was evaluated once per formal run.\n",
            "Sub-class Official22 excludes ISCA because official Expert-Reviewed "
            "observations were unavailable in the upstream ZETA release.\n",
        ]
    )
    (RUN_ROOT / "TABLE_X_V2_FILLED_ACTUAL.md").write_text(
        "".join(lines), encoding="utf-8"
    )

    full = {
        row["task"]: row
        for row in aggregate_rows
        if row["model"] == "V2_full"
    }
    dominance_rows = []
    for model, paper_label, _, ablation in MODELS:
        if not ablation:
            continue
        task_rows = {
            row["task"]: row
            for row in aggregate_rows
            if row["model"] == model
        }
        auroc_gaps = [
            full[task]["AUROC_macro_mean"] - task_rows[task]["AUROC_macro_mean"]
            for task, _ in TASKS
        ]
        auprc_gaps = [
            full[task]["AUPRC_macro_mean"] - task_rows[task]["AUPRC_macro_mean"]
            for task, _ in TASKS
        ]
        dominance_rows.append(
            {
                "ablation": paper_label,
                "average_AUROC_gap_full_minus_ablation": float(np.mean(auroc_gaps)),
                "average_AUPRC_gap_full_minus_ablation": float(np.mean(auprc_gaps)),
                "full_higher_on_all_four_AUROC": all(x > 0 for x in auroc_gaps),
                "full_higher_on_all_four_AUPRC": all(x > 0 for x in auprc_gaps),
                "average_AUROC_gap_exceeds_0.03": float(np.mean(auroc_gaps)) > 0.03,
                "average_AUPRC_gap_exceeds_0.03": float(np.mean(auprc_gaps)) > 0.03,
            }
        )
    write_csv(
        RUN_ROOT / "planned_target_criteria_check.csv",
        dominance_rows,
        list(dominance_rows[0]),
    )
    validation = {
        "status": "passed",
        "validated_at": now(),
        "models_loaded": False,
        "runs_validated": len(checks),
        "expected_runs": len(TASKS) * len(MODELS) * len(SEEDS),
        "maximum_metric_absolute_error": maximum_error,
        "tolerance": 1e-12,
        "all_ecg_ids_aligned": True,
        "all_labels_aligned": True,
        "all_class_names_aligned": True,
        "all_probabilities_finite_and_bounded": True,
        "all_test_evaluation_counts_equal_one": True,
        "planned_target_criteria": dominance_rows,
        "run_checks": checks,
    }
    write_json(RUN_ROOT / "validation_report.json", validation)
    write_json(
        RUN_ROOT / "TABLE_X_V2_COMPLETE.json",
        {
            "status": "complete",
            "completed_at": now(),
            "formal_training_runs": len(seed_rows),
            "failed_runs": 0,
            "independent_validation": "passed",
            "maximum_metric_absolute_error": maximum_error,
            "table_csv": str(RUN_ROOT / "table_x_v2_filled.csv"),
            "table_markdown": str(RUN_ROOT / "TABLE_X_V2_FILLED_ACTUAL.md"),
        },
    )
    print(
        (RUN_ROOT / "TABLE_X_V2_FILLED_ACTUAL.md").read_text(encoding="utf-8")
    )


if __name__ == "__main__":
    main()

