"""Independently validate saved ZETA predictions without invoking the model."""

from __future__ import annotations

import tempfile

import os

import argparse
import json
from datetime import datetime
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from zeta_runtime import PROJECT_ROOT, TASKS


def decode_strings(values: np.ndarray) -> list[str]:
    return [
        value.decode("utf-8") if isinstance(value, bytes) else str(value)
        for value in values
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=(*TASKS, "all"), default="all")
    parser.add_argument(
        "--output-root",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "zeta_reproduction",
    )
    return parser.parse_args()


def validate_task(output_root: Path, task: str) -> dict:
    task_dir = output_root / task
    predictions_path = task_dir / "predictions.h5"
    if not predictions_path.is_file():
        raise FileNotFoundError(predictions_path)
    csv_path = (
        PROJECT_ROOT
        / "data_split"
        / "ptbxl"
        / task
        / f"ptbxl_{task}_test.csv"
    )
    frame = pd.read_csv(csv_path)
    csv_class_names = list(frame.columns[6:])
    csv_labels = frame.iloc[:, 6:].to_numpy(dtype=np.int8)
    csv_ecg_ids = frame["ecg_id"].to_numpy()

    with h5py.File(predictions_path, "r") as handle:
        saved_ecg_ids = handle["ecg_id"][:]
        saved_labels = handle["labels"][:]
        scores = handle["possibility_scores"][:]
        class_names = decode_strings(handle["class_names"][:])
        completed = handle["completed"][:]

    evidence_path = task_dir / "evidence.h5"
    evidence_checks = []
    with h5py.File(evidence_path, "r") as evidence:
        evidence_class_names = decode_strings(evidence["class_names"][:])
        if evidence_class_names != class_names:
            raise RuntimeError(f"Evidence class order mismatch for {task}")
        temperature = float(evidence.attrs["temperature"])
        for class_index, class_name in enumerate(class_names):
            group = evidence[f"class_{class_index:03d}"]
            if group.attrs["class_name"] != class_name:
                raise RuntimeError(
                    f"Evidence class name mismatch for {task}/{class_name}"
                )
            sim_pos = group["raw_positive_similarities"][:]
            sim_neg = group["raw_negative_similarities"][:]
            saved_pair = group["pairwise_positive_probabilities"][:]
            saved_aggregate = group["aggregated_possibility_score"][:]
            logits = np.stack([sim_pos, sim_neg], axis=-1) / temperature
            logits -= logits.max(axis=-1, keepdims=True)
            exponentials = np.exp(logits)
            recomputed_pair = exponentials[..., 0] / exponentials.sum(axis=-1)
            evidence_checks.append(
                bool(
                    np.isfinite(sim_pos).all()
                    and np.isfinite(sim_neg).all()
                    and np.isfinite(saved_pair).all()
                    and np.allclose(
                        saved_pair, recomputed_pair, rtol=1e-6, atol=1e-7
                    )
                    and np.allclose(
                        saved_aggregate,
                        saved_pair.mean(axis=1),
                        rtol=1e-6,
                        atol=1e-7,
                    )
                    and np.allclose(
                        saved_aggregate,
                        scores[:, class_index],
                        rtol=0.0,
                        atol=0.0,
                    )
                )
            )

    checks = {
        "sample_count_matches_csv": len(saved_ecg_ids) == len(frame),
        "ecg_id_has_no_duplicates": len(np.unique(saved_ecg_ids))
        == len(saved_ecg_ids),
        "ecg_id_matches_csv_in_order": np.array_equal(
            saved_ecg_ids, csv_ecg_ids
        ),
        "labels_match_csv_elementwise": np.array_equal(
            saved_labels, csv_labels
        ),
        "class_names_match_csv_in_order": class_names == csv_class_names,
        "all_samples_completed": bool(completed.all()),
        "scores_are_finite": bool(np.isfinite(scores).all()),
        "scores_in_zero_one": bool(
            np.all(scores >= 0.0) and np.all(scores <= 1.0)
        ),
        "evidence_recomputes_to_saved_scores": all(evidence_checks),
    }
    if not all(checks.values()):
        raise RuntimeError(f"Validation checks failed for {task}: {checks}")

    class_results = []
    aucs = []
    for index, class_name in enumerate(class_names):
        positive = int(saved_labels[:, index].sum())
        negative = int(len(saved_labels) - positive)
        if positive == 0 or negative == 0:
            raise RuntimeError(f"AUC undefined for {task}/{class_name}")
        auc = float(
            roc_auc_score(saved_labels[:, index], scores[:, index])
        )
        aucs.append(auc)
        class_results.append(
            {
                "class_name": class_name,
                "positive_support": positive,
                "negative_support": negative,
                "auc": auc,
            }
        )
    macro_auc = float(np.mean(aucs))

    saved_per_class = pd.read_csv(task_dir / "per_class_auc.csv")
    saved_summary = pd.read_csv(task_dir / "summary_results.csv").iloc[0]
    per_class_differences = [
        abs(
            item["auc"]
            - float(
                saved_per_class.loc[
                    saved_per_class["class_name"] == item["class_name"],
                    "auc",
                ].iloc[0]
            )
        )
        for item in class_results
    ]
    macro_difference = abs(
        macro_auc - float(saved_summary["reproduced_macro_auc"])
    )
    tolerance = 1e-12
    checks["per_class_auc_matches_saved_under_1e-12"] = (
        max(per_class_differences, default=0.0) < tolerance
    )
    checks["macro_auc_matches_saved_under_1e-12"] = macro_difference < tolerance
    if not all(checks.values()):
        raise RuntimeError(f"Metric validation failed for {task}: {checks}")
    return {
        "status": "passed",
        "task": task,
        "n_samples": len(saved_ecg_ids),
        "n_classes": len(class_names),
        "class_names": class_names,
        "per_class": class_results,
        "macro_auc": macro_auc,
        "maximum_per_class_auc_difference": max(
            per_class_differences, default=0.0
        ),
        "macro_auc_difference": macro_difference,
        "tolerance": tolerance,
        "checks": checks,
    }


def main() -> None:
    args = parse_args()
    output_root = args.output_root.resolve()
    report_path = output_root / "validation_report.json"
    if report_path.is_file():
        report = json.loads(report_path.read_text(encoding="utf-8"))
    else:
        report = {"tasks": {}}
    tasks = TASKS if args.task == "all" else (args.task,)
    for task in tasks:
        if (output_root / task / "predictions.h5").is_file():
            result = validate_task(output_root, task)
            report.setdefault("tasks", {})[task] = result
            print(
                f"{task}: PASS n={result['n_samples']} "
                f"classes={result['n_classes']} macro_auc={result['macro_auc']:.12f}"
            )
    report["generated_at"] = datetime.now().astimezone().isoformat()
    report["status"] = (
        "passed"
        if report.get("tasks")
        and all(item["status"] == "passed" for item in report["tasks"].values())
        else "failed"
    )
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Saved: {report_path}")


if __name__ == "__main__":
    main()
