"""Paired ECG-level bootstrap comparisons of M6 against fixed baselines."""

from __future__ import annotations

import os

import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from fusion_dataset import ROOT, TASKS


SEEDS = (42, 123, 2026)
COMPARATORS = (
    "M1_melp_global",
    "M2_melp_global_beat",
    "M4_simple_concat",
    "M5_global_beat_zeta",
    "M0_zeta_raw",
)
BOOTSTRAPS = 2000
RANDOM_SEED = 2026


def prediction_path(task: str, model: str, seed: int | None) -> Path:
    if model == "M0_zeta_raw":
        return ROOT / task / model / "test_predictions.npz"
    return ROOT / task / model / f"seed_{seed}" / "test_predictions.npz"


def ensemble(task: str, model: str) -> tuple[np.ndarray, np.ndarray, list[str]]:
    if model == "M0_zeta_raw":
        paths = [prediction_path(task, model, None)]
    else:
        paths = [prediction_path(task, model, seed) for seed in SEEDS]
    probabilities = []
    labels = None
    class_names = None
    for path in paths:
        with np.load(path, allow_pickle=False) as saved:
            current_labels = saved["labels"].astype(np.uint8)
            current_names = [str(value) for value in saved["class_names"]]
            if labels is None:
                labels = current_labels
                class_names = current_names
            elif not np.array_equal(labels, current_labels) or class_names != current_names:
                raise RuntimeError(f"Incompatible predictions: {path}")
            probabilities.append(saved["probabilities"].astype(np.float64))
    return labels, np.mean(probabilities, axis=0), class_names


def macro_auc(labels: np.ndarray, probabilities: np.ndarray) -> float:
    return float(roc_auc_score(labels, probabilities, average="macro"))


def main() -> None:
    output_rows = []
    diagnostics = {}
    for task in TASKS:
        labels, m6, class_names = ensemble(task, "M6_evidence_gated")
        models = {"M6_evidence_gated": m6}
        for comparator in COMPARATORS:
            comparator_labels, scores, comparator_names = ensemble(task, comparator)
            if not np.array_equal(labels, comparator_labels) or class_names != comparator_names:
                raise RuntimeError(f"{task}/{comparator}: alignment mismatch")
            models[comparator] = scores
        observed_m6 = macro_auc(labels, m6)
        observed = {
            name: macro_auc(labels, scores) for name, scores in models.items()
        }
        rng = np.random.default_rng(RANDOM_SEED)
        differences = {name: [] for name in COMPARATORS}
        accepted = 0
        rejected = 0
        while accepted < BOOTSTRAPS:
            indices = rng.integers(0, len(labels), size=len(labels))
            sampled_labels = labels[indices]
            positives = sampled_labels.sum(axis=0)
            if np.any(positives == 0) or np.any(positives == len(sampled_labels)):
                rejected += 1
                continue
            m6_auc = macro_auc(sampled_labels, m6[indices])
            for comparator in COMPARATORS:
                comparison_auc = macro_auc(
                    sampled_labels, models[comparator][indices]
                )
                differences[comparator].append(m6_auc - comparison_auc)
            accepted += 1
        for comparator in COMPARATORS:
            values = np.asarray(differences[comparator], dtype=np.float64)
            observed_difference = observed_m6 - observed[comparator]
            nonpositive = (np.count_nonzero(values <= 0) + 1) / (BOOTSTRAPS + 1)
            nonnegative = (np.count_nonzero(values >= 0) + 1) / (BOOTSTRAPS + 1)
            p_value = min(1.0, 2.0 * min(nonpositive, nonnegative))
            output_rows.append(
                {
                    "task": task,
                    "main_model": "M6_evidence_gated_3seed_ensemble_mean",
                    "comparator": (
                        "M0_zeta_raw"
                        if comparator == "M0_zeta_raw"
                        else f"{comparator}_3seed_ensemble_mean"
                    ),
                    "n_samples": len(labels),
                    "n_classes": len(class_names),
                    "bootstrap_iterations": BOOTSTRAPS,
                    "bootstrap_seed": RANDOM_SEED,
                    "m6_macro_auroc": observed_m6,
                    "comparator_macro_auroc": observed[comparator],
                    "observed_difference": observed_difference,
                    "ci_2_5": float(np.percentile(values, 2.5)),
                    "ci_97_5": float(np.percentile(values, 97.5)),
                    "two_sided_bootstrap_p_value": p_value,
                    "valid_resamples": accepted,
                    "rejected_resamples": rejected,
                }
            )
        diagnostics[task] = {
            "accepted": accepted,
            "rejected": rejected,
            "all_classes_required_in_each_resample": True,
        }
        print(f"{task}: accepted={accepted}, rejected={rejected}", flush=True)
    with (ROOT / "bootstrap_comparisons.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(output_rows[0]))
        writer.writeheader()
        writer.writerows(output_rows)
    (ROOT / "bootstrap_config.json").write_text(
        json.dumps(
            {
                "iterations": BOOTSTRAPS,
                "seed": RANDOM_SEED,
                "unit": "ECG sample row",
                "paired": True,
                "missing_class_resample_policy": "reject entire resample and draw again",
                "ensemble": "arithmetic mean of three seed probabilities",
                "p_value": "two-sided empirical bootstrap with +1 correction",
                "diagnostics": diagnostics,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
