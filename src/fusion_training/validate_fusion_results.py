"""Independently recompute every saved test metric without loading a model."""

from __future__ import annotations

import os

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    roc_auc_score,
)

from fusion_dataset import ROOT, TASKS
from fusion_models import SUPERVISED_MODELS


SEEDS = (42, 123, 2026)
EXPECTED_TEST = {
    "super_class": 2158,
    "rhythm": 2098,
    "form": 880,
    "sub_class_official22": 2158,
}


def run_dir(task: str, model: str, seed: int) -> Path:
    if model.startswith("A"):
        return ROOT / task / "ablations" / model / f"seed_{seed}"
    return ROOT / task / model / f"seed_{seed}"


def recompute(
    labels: np.ndarray,
    probabilities: np.ndarray,
    thresholds: np.ndarray,
    class_names: list[str],
) -> tuple[pd.DataFrame, dict[str, float]]:
    predictions = probabilities >= thresholds.reshape(1, -1)
    rows = []
    for index, name in enumerate(class_names):
        y = labels[:, index].astype(np.uint8)
        prediction = predictions[:, index].astype(np.uint8)
        rows.append(
            {
                "class_name": name,
                "AUROC": float(roc_auc_score(y, probabilities[:, index])),
                "AUPRC": float(average_precision_score(y, probabilities[:, index])),
                "F1": float(f1_score(y, prediction, zero_division=0)),
                "Accuracy": float(accuracy_score(y, prediction)),
                "validation_threshold": float(thresholds[index]),
                "positive_support": int(y.sum()),
                "negative_support": int(len(y) - y.sum()),
            }
        )
    frame = pd.DataFrame(rows)
    summary = {
        "AUROC_macro": float(frame.AUROC.mean()),
        "AUPRC_macro": float(frame.AUPRC.mean()),
        "F1_macro": float(frame.F1.mean()),
        "Accuracy_macro": float(frame.Accuracy.mean()),
    }
    return frame, summary


def validate_one(path: Path, task: str, model: str, seed: int | None) -> dict:
    prediction_path = path / "test_predictions.npz"
    with np.load(prediction_path, allow_pickle=False) as saved:
        labels = saved["labels"].astype(np.float32)
        probabilities = saved["probabilities"].astype(np.float32)
        thresholds = saved["thresholds"].astype(np.float64)
        class_names = [str(value) for value in saved["class_names"]]
        evaluation_count = int(saved["test_evaluation_count"])
    if labels.shape != probabilities.shape:
        raise AssertionError(f"{path}: label/probability shape mismatch")
    if labels.shape[0] != EXPECTED_TEST[task]:
        raise AssertionError(f"{path}: wrong test sample count")
    if labels.shape[1] != len(class_names) or thresholds.shape != (len(class_names),):
        raise AssertionError(f"{path}: class dimension mismatch")
    if not np.isin(labels, (0, 1)).all():
        raise AssertionError(f"{path}: non-binary labels")
    if not np.isfinite(probabilities).all():
        raise AssertionError(f"{path}: NaN/Inf probability")
    if not ((probabilities >= 0) & (probabilities <= 1)).all():
        raise AssertionError(f"{path}: probability out of range")
    if evaluation_count != 1:
        raise AssertionError(f"{path}: test_evaluation_count != 1")
    recomputed_class, recomputed_summary = recompute(
        labels, probabilities, thresholds, class_names
    )
    saved_class = pd.read_csv(path / "per_class_results.csv")
    saved_summary = pd.read_csv(path / "summary_results.csv").iloc[0]
    maximum_error = 0.0
    for metric in ("AUROC", "AUPRC", "F1", "Accuracy", "validation_threshold"):
        maximum_error = max(
            maximum_error,
            float(np.max(np.abs(recomputed_class[metric] - saved_class[metric]))),
        )
    for metric, value in recomputed_summary.items():
        maximum_error = max(maximum_error, abs(float(saved_summary[metric]) - value))
    if maximum_error >= 1e-12:
        raise AssertionError(f"{path}: metric error {maximum_error}")
    if class_names != saved_class.class_name.tolist():
        raise AssertionError(f"{path}: class_names mismatch")
    report = {
        "status": "passed",
        "task": task,
        "model": model,
        "seed": seed,
        "samples": len(labels),
        "classes": len(class_names),
        "class_names": class_names,
        "test_evaluation_count": evaluation_count,
        "maximum_metric_absolute_error": maximum_error,
        "probability_min": float(probabilities.min()),
        "probability_max": float(probabilities.max()),
    }
    if seed is not None:
        config = json.loads((path / "config.json").read_text(encoding="utf-8"))
        if config["test_evaluation_count"] != 1 or config["status"] != "completed":
            raise AssertionError(f"{path}: invalid run configuration")
        write_path = path / "result_validated.json"
        write_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    return report


def main() -> None:
    reports = []
    reference_labels = {}
    reference_classes = {}
    for task in TASKS:
        m0_path = ROOT / task / "M0_zeta_raw"
        reports.append(validate_one(m0_path, task, "M0_zeta_raw", None))
        with np.load(m0_path / "test_predictions.npz", allow_pickle=False) as saved:
            reference_labels[task] = saved["labels"]
            reference_classes[task] = [str(value) for value in saved["class_names"]]
        for model in SUPERVISED_MODELS:
            for seed in SEEDS:
                path = run_dir(task, model, seed)
                report = validate_one(path, task, model, seed)
                with np.load(path / "test_predictions.npz", allow_pickle=False) as saved:
                    if not np.array_equal(saved["labels"], reference_labels[task]):
                        raise AssertionError(f"{path}: labels differ across runs")
                    if [str(value) for value in saved["class_names"]] != reference_classes[
                        task
                    ]:
                        raise AssertionError(f"{path}: classes differ across runs")
                reports.append(report)
    a4 = []
    for task in TASKS:
        for seed in SEEDS:
            reference = (
                ROOT
                / task
                / "ablations"
                / "A4_without_zeta"
                / f"seed_{seed}"
                / "reuse.json"
            )
            value = json.loads(reference.read_text(encoding="utf-8"))
            if value["scientific_equivalence"] != "M2_melp_global_beat":
                raise AssertionError(reference)
            a4.append({"task": task, "seed": seed, "status": "validated_reuse"})
    report = {
        "status": "passed",
        "models_loaded": False,
        "runs_validated": len(reports),
        "supervised_runs_validated": len(TASKS) * len(SUPERVISED_MODELS) * len(SEEDS),
        "zero_shot_runs_validated": len(TASKS),
        "A4_reused_runs_validated": len(a4),
        "tolerance": 1e-12,
        "reports": reports,
        "A4_reuse": a4,
    }
    (ROOT / "validation_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({key: report[key] for key in report if key != "reports"}, indent=2))


if __name__ == "__main__":
    main()
