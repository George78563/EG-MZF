"""Independently validate the frozen ZETA outputs prepared for every split."""

from __future__ import annotations

import tempfile

import os

import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from fusion_common import (
    BASE_TASK,
    FUSION_ROOT,
    TASKS,
    ZETA_REPRODUCTION_ROOT,
    decode_strings,
    melp_file,
    sha256_file,
    split_csv,
    write_json,
)


def check(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def expected_from_csv(task: str, class_names: list[str]) -> dict[int, tuple[str, np.ndarray]]:
    expected: dict[int, tuple[str, np.ndarray]] = {}
    for split in ("train", "val", "test"):
        frame = pd.read_csv(split_csv(task, split))
        csv_classes = list(frame.columns[6:])
        indices = [csv_classes.index(name) for name in class_names]
        for _, row in frame.iterrows():
            ecg_id = int(row["ecg_id"])
            check(ecg_id not in expected, f"CSV duplicate ecg_id={ecg_id}")
            expected[ecg_id] = (
                split,
                row.iloc[6:].to_numpy(dtype=np.uint8)[indices],
            )
    return expected


def validate_task(task: str) -> dict:
    task_dir = FUSION_ROOT / "zeta_all_splits" / task
    prediction_path = task_dir / "zeta_all_splits.h5"
    evidence_path = task_dir / "evidence.h5"
    run_config = json.loads((task_dir / "run_config.json").read_text(encoding="utf-8"))

    with h5py.File(prediction_path, "r") as prediction, h5py.File(
        evidence_path, "r"
    ) as evidence:
        ids = prediction["ecg_id"][:].astype(np.int64)
        splits = np.asarray(decode_strings(prediction["split"][:]))
        labels = prediction["labels"][:].astype(np.uint8)
        class_names = decode_strings(prediction["class_names"][:])
        scores = prediction["possibility_scores"][:]
        ecg_embeddings = prediction["zeta_ecg_embedding"][:]
        completed = {
            "score": bool(prediction["score_completed"][:].all()),
            "embedding": bool(prediction["embedding_completed"][:].all()),
            "evidence": bool(evidence["evidence_completed"][:].all()),
        }
        evidence_classes = decode_strings(evidence["class_names"][:])
        evidence_mask = evidence["evidence_mask"][:]
        pair_counts = evidence["observation_pair_count"][:].astype(np.int64)
        pair_probabilities = evidence["pairwise_positive_probabilities"][:]
        raw_positive = evidence["raw_positive_similarities"][:]
        raw_negative = evidence["raw_negative_similarities"][:]
        aggregate = evidence["aggregated_possibility_score"][:]

    check(len(np.unique(ids)) == len(ids), f"{task}: duplicate ecg_id")
    check(set(splits) == {"train", "val", "test"}, f"{task}: invalid splits")
    check(all(completed.values()), f"{task}: incomplete result flags")
    check(evidence_classes == class_names, f"{task}: evidence classes differ")
    check(labels.shape == scores.shape, f"{task}: label/score shape mismatch")
    check(ecg_embeddings.shape == (len(ids), 768), f"{task}: ECG shape")
    check(np.isfinite(scores).all(), f"{task}: score NaN/Inf")
    check(np.isfinite(ecg_embeddings).all(), f"{task}: ECG embedding NaN/Inf")
    check(bool(((scores >= 0) & (scores <= 1)).all()), f"{task}: score range")
    check(
        np.array_equal(evidence_mask.sum(axis=1), pair_counts),
        f"{task}: evidence mask/count mismatch",
    )
    valid = np.broadcast_to(evidence_mask[None, :, :], pair_probabilities.shape)
    for name, values in (
        ("positive similarity", raw_positive),
        ("negative similarity", raw_negative),
        ("pair probability", pair_probabilities),
    ):
        check(np.isfinite(values[valid]).all(), f"{task}: invalid {name}")
    check(
        bool(((pair_probabilities[valid] >= 0) & (pair_probabilities[valid] <= 1)).all()),
        f"{task}: pair probability range",
    )
    recomputed = np.empty_like(scores)
    for class_index, pair_count in enumerate(pair_counts):
        recomputed[:, class_index] = pair_probabilities[
            :, class_index, : int(pair_count)
        ].mean(axis=1)
    evidence_score_max_error = float(np.max(np.abs(recomputed - scores)))
    aggregate_score_max_error = float(np.max(np.abs(aggregate - scores)))
    check(evidence_score_max_error <= 1e-6, f"{task}: evidence does not reproduce score")
    check(aggregate_score_max_error == 0.0, f"{task}: aggregate differs from score")

    expected = expected_from_csv(task, class_names)
    check(set(map(int, ids)) == set(expected), f"{task}: CSV ID set mismatch")
    id_index = {int(ecg_id): index for index, ecg_id in enumerate(ids)}
    for ecg_id, (expected_split, expected_labels) in expected.items():
        row = id_index[ecg_id]
        check(splits[row] == expected_split, f"{task}: split mismatch {ecg_id}")
        check(
            np.array_equal(labels[row], expected_labels),
            f"{task}: CSV label mismatch {ecg_id}",
        )

    melp_path = melp_file(task)
    with h5py.File(melp_path, "r") as melp:
        melp_ids = melp["ecg_id"][:].astype(np.int64)
        melp_classes = decode_strings(melp["class_names"][:])
        indices = [melp_classes.index(name) for name in class_names]
        melp_labels = melp["labels"][:, indices].astype(np.uint8)
        melp_splits = np.asarray(decode_strings(melp["split"][:]))
    check(np.array_equal(ids, melp_ids), f"{task}: MELP order/IDs differ")
    check(np.array_equal(labels, melp_labels), f"{task}: MELP labels differ")
    check(np.array_equal(splits, melp_splits), f"{task}: MELP splits differ")

    formal_test = None
    if task != "sub_class_official22":
        formal_path = ZETA_REPRODUCTION_ROOT / task / "predictions.h5"
        formal_evidence = ZETA_REPRODUCTION_ROOT / task / "evidence.h5"
        with h5py.File(formal_path, "r") as formal:
            formal_ids = formal["ecg_id"][:].astype(np.int64)
            formal_labels = formal["labels"][:].astype(np.uint8)
            formal_classes = decode_strings(formal["class_names"][:])
            formal_scores = formal["possibility_scores"][:]
        rows = np.asarray([id_index[int(ecg_id)] for ecg_id in formal_ids])
        max_score_error = float(np.max(np.abs(scores[rows] - formal_scores)))
        check(formal_classes == class_names, f"{task}: formal test classes differ")
        check(np.array_equal(labels[rows], formal_labels), f"{task}: formal labels differ")
        check(max_score_error == 0.0, f"{task}: formal test scores changed")
        check(
            sha256_file(formal_path)
            == run_config["source_test_prediction_sha256_after"],
            f"{task}: formal prediction hash changed",
        )
        check(
            sha256_file(formal_evidence)
            == run_config["source_test_evidence_sha256_after"],
            f"{task}: formal evidence hash changed",
        )
        formal_test = {
            "samples": len(formal_ids),
            "possibility_score_max_absolute_error": max_score_error,
            "source_prediction_sha256": sha256_file(formal_path),
            "source_evidence_sha256": sha256_file(formal_evidence),
        }

    failed_lines = (task_dir / "failed_records.csv").read_text(
        encoding="utf-8-sig"
    ).splitlines()
    check(len(failed_lines) == 1, f"{task}: failed records exist")
    split_counts = {name: int((splits == name).sum()) for name in ("train", "val", "test")}
    return {
        "task": task,
        "status": "passed",
        "prediction_file": str(prediction_path),
        "prediction_sha256": sha256_file(prediction_path),
        "evidence_file": str(evidence_path),
        "evidence_sha256": sha256_file(evidence_path),
        "samples": len(ids),
        "split_counts": split_counts,
        "n_classes": len(class_names),
        "class_names": class_names,
        "labels_shape": list(labels.shape),
        "possibility_scores_shape": list(scores.shape),
        "zeta_ecg_embedding_shape": list(ecg_embeddings.shape),
        "evidence_shape": list(pair_probabilities.shape),
        "completed": completed,
        "duplicate_ids": 0,
        "missing_ids": 0,
        "failed_samples": 0,
        "score_range": [float(scores.min()), float(scores.max())],
        "evidence_score_max_absolute_error": evidence_score_max_error,
        "aggregate_score_max_absolute_error": aggregate_score_max_error,
        "csv_labels_exact": True,
        "melp_labels_exact": True,
        "melp_splits_exact": True,
        "formal_test": formal_test,
    }


def main() -> None:
    results = [validate_task(task) for task in TASKS]
    report = {
        "status": "passed",
        "independent_of_models": True,
        "tasks": results,
    }
    output = FUSION_ROOT / "zeta_all_splits_validation_report.json"
    write_json(output, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
