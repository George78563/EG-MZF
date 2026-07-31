"""Model-free, independent validation of fusion-ready HDF5 datasets."""

from __future__ import annotations

import tempfile

import os

import json

import h5py
import numpy as np
import pandas as pd

from fusion_common import (
    FUSION_ROOT,
    TASKS,
    decode_strings,
    melp_file,
    split_csv,
    write_json,
)


CHUNK_ROWS = 256


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def mapped_values(dataset: h5py.Dataset, rows: np.ndarray) -> np.ndarray:
    if np.all(np.diff(rows) >= 0):
        return dataset[rows]
    return dataset[:][rows]


def compare_exact(
    fused: h5py.Dataset,
    source: h5py.Dataset,
    source_rows: np.ndarray,
    source_columns: np.ndarray | None = None,
) -> tuple[bool, float]:
    exact = True
    max_error = 0.0
    for start in range(0, len(source_rows), CHUNK_ROWS):
        end = min(start + CHUNK_ROWS, len(source_rows))
        rows = source_rows[start:end]
        expected = mapped_values(source, rows)
        if source_columns is not None:
            expected = expected[:, source_columns]
        actual = fused[start:end]
        if not np.array_equal(actual, expected):
            exact = False
        if np.issubdtype(actual.dtype, np.number):
            max_error = max(
                max_error,
                float(
                    np.max(
                        np.abs(actual.astype(np.float64) - expected.astype(np.float64))
                    )
                ),
            )
    return exact, max_error


def validate_csv(
    task: str,
    ids: np.ndarray,
    splits: np.ndarray,
    labels: np.ndarray,
    class_names: list[str],
) -> None:
    index = {int(value): row for row, value in enumerate(ids)}
    seen: set[int] = set()
    for split in ("train", "val", "test"):
        frame = pd.read_csv(split_csv(task, split))
        csv_classes = list(frame.columns[6:])
        columns = [csv_classes.index(name) for name in class_names]
        for _, record in frame.iterrows():
            ecg_id = int(record["ecg_id"])
            require(ecg_id in index, f"{task}: CSV ID missing from fusion {ecg_id}")
            require(ecg_id not in seen, f"{task}: duplicate CSV ID {ecg_id}")
            seen.add(ecg_id)
            row = index[ecg_id]
            expected = record.iloc[6:].to_numpy(dtype=np.uint8)[columns]
            require(splits[row] == split, f"{task}: CSV split mismatch {ecg_id}")
            require(
                np.array_equal(labels[row], expected),
                f"{task}: CSV label mismatch {ecg_id}",
            )
    require(seen == set(map(int, ids)), f"{task}: CSV/fusion ID set mismatch")


def validate_task(task: str) -> dict:
    fusion_dir = FUSION_ROOT / "fusion_datasets" / task
    fusion_path = fusion_dir / "fusion_data.h5"
    zeta_dir = FUSION_ROOT / "zeta_all_splits" / task
    zeta_path = zeta_dir / "zeta_all_splits.h5"
    evidence_path = zeta_dir / "evidence.h5"
    melp_path = melp_file(task)

    with h5py.File(fusion_path, "r") as fused, h5py.File(
        melp_path, "r"
    ) as melp, h5py.File(zeta_path, "r") as zeta, h5py.File(
        evidence_path, "r"
    ) as evidence:
        ids = fused["ecg_id"][:].astype(np.int64)
        splits = np.asarray(decode_strings(fused["split"][:]))
        labels = fused["labels"][:].astype(np.uint8)
        class_names = decode_strings(fused["class_names"][:])
        require(len(np.unique(ids)) == len(ids), f"{task}: duplicate fusion IDs")
        require(set(splits) == {"train", "val", "test"}, f"{task}: split values")
        require(np.isin(labels, (0, 1)).all(), f"{task}: non-binary labels")

        melp_ids = melp["ecg_id"][:].astype(np.int64)
        melp_index = {int(value): row for row, value in enumerate(melp_ids)}
        require(len(melp_index) == len(melp_ids), f"{task}: duplicate MELP IDs")
        require(set(melp_index) == set(map(int, ids)), f"{task}: MELP IDs differ")
        melp_rows = np.asarray([melp_index[int(value)] for value in ids])
        melp_classes = decode_strings(melp["class_names"][:])
        melp_columns = np.asarray([melp_classes.index(name) for name in class_names])
        require(
            np.array_equal(labels, melp["labels"][:][melp_rows][:, melp_columns]),
            f"{task}: MELP labels differ",
        )
        require(
            splits.tolist()
            == np.asarray(decode_strings(melp["split"][:]))[melp_rows].tolist(),
            f"{task}: MELP splits differ",
        )
        global_exact, global_error = compare_exact(
            fused["melp_global_embedding"],
            melp["global_embedding"],
            melp_rows,
        )
        beat_exact, beat_error = compare_exact(
            fused["melp_beat_embedding"],
            melp["beat_embedding"],
            melp_rows,
        )
        require(global_exact and global_error == 0.0, f"{task}: MELP global changed")
        require(beat_exact and beat_error == 0.0, f"{task}: MELP beat changed")

        zeta_ids = zeta["ecg_id"][:].astype(np.int64)
        zeta_index = {int(value): row for row, value in enumerate(zeta_ids)}
        require(len(zeta_index) == len(zeta_ids), f"{task}: duplicate ZETA IDs")
        require(set(zeta_index) == set(map(int, ids)), f"{task}: ZETA IDs differ")
        zeta_rows = np.asarray([zeta_index[int(value)] for value in ids])
        require(
            decode_strings(zeta["class_names"][:]) == class_names,
            f"{task}: ZETA class names differ",
        )
        require(
            np.array_equal(labels, zeta["labels"][:][zeta_rows]),
            f"{task}: ZETA labels differ",
        )
        score_exact, score_error = compare_exact(
            fused["zeta_possibility_scores"],
            zeta["possibility_scores"],
            zeta_rows,
        )
        ecg_exact, ecg_error = compare_exact(
            fused["zeta_ecg_embedding"],
            zeta["zeta_ecg_embedding"],
            zeta_rows,
        )
        require(score_exact and score_error == 0.0, f"{task}: ZETA scores changed")
        require(ecg_exact and ecg_error == 0.0, f"{task}: ZETA embedding changed")

        mask = fused["zeta_evidence_mask"][:].astype(bool)
        counts = fused["zeta_observation_pair_count"][:].astype(np.int64)
        require(
            np.array_equal(mask, evidence["evidence_mask"][:]),
            f"{task}: evidence mask changed",
        )
        require(
            np.array_equal(counts, evidence["observation_pair_count"][:]),
            f"{task}: evidence counts changed",
        )
        evidence_exact = {}
        evidence_error = {}
        for fused_name, source_name in (
            ("zeta_raw_positive_similarities", "raw_positive_similarities"),
            ("zeta_raw_negative_similarities", "raw_negative_similarities"),
            (
                "zeta_pairwise_positive_probabilities",
                "pairwise_positive_probabilities",
            ),
        ):
            max_error = 0.0
            exact = True
            for start in range(0, len(ids), CHUNK_ROWS):
                end = min(start + CHUNK_ROWS, len(ids))
                expected = mapped_values(evidence[source_name], zeta_rows[start:end])
                actual = fused[fused_name][start:end]
                valid = np.broadcast_to(mask[None, :, :], actual.shape)
                if not np.array_equal(actual[valid], expected[valid]):
                    exact = False
                max_error = max(
                    max_error,
                    float(
                        np.max(
                            np.abs(
                                actual[valid].astype(np.float64)
                                - expected[valid].astype(np.float64)
                            )
                        )
                    ),
                )
                require(
                    np.all(actual[~valid] == 0),
                    f"{task}: invalid evidence padding is not zero",
                )
            evidence_exact[fused_name] = exact
            evidence_error[fused_name] = max_error
            require(exact and max_error == 0.0, f"{task}: evidence changed")

        finite = {}
        for name in (
            "melp_global_embedding",
            "melp_beat_embedding",
            "zeta_possibility_scores",
            "zeta_ecg_embedding",
            "zeta_raw_positive_similarities",
            "zeta_raw_negative_similarities",
            "zeta_pairwise_positive_probabilities",
        ):
            finite[name] = True
            for start in range(0, len(ids), CHUNK_ROWS):
                if not np.isfinite(fused[name][start : start + CHUNK_ROWS]).all():
                    finite[name] = False
                    break
            require(finite[name], f"{task}: {name} contains NaN/Inf")

        scores = fused["zeta_possibility_scores"][:]
        probabilities = fused["zeta_pairwise_positive_probabilities"][:]
        require(bool(((scores >= 0) & (scores <= 1)).all()), f"{task}: score range")
        valid = np.broadcast_to(mask[None, :, :], probabilities.shape)
        require(
            bool(((probabilities[valid] >= 0) & (probabilities[valid] <= 1)).all()),
            f"{task}: evidence probability range",
        )
        recomputed = np.empty_like(scores)
        for class_index, count in enumerate(counts):
            recomputed[:, class_index] = probabilities[
                :, class_index, : int(count)
            ].mean(axis=1)
        evidence_score_error = float(np.max(np.abs(recomputed - scores)))
        require(evidence_score_error <= 1e-6, f"{task}: evidence cannot reproduce score")
        require(
            fused["zeta_ecg_embedding"].shape == (len(ids), 768),
            f"{task}: ZETA embedding shape",
        )
        validate_csv(task, ids, splits, labels, class_names)

        split_counts = {
            split: int((splits == split).sum()) for split in ("train", "val", "test")
        }
        test_labels = labels[splits == "test"]
        test_support_ok = {
            name: bool(
                test_labels[:, index].sum() > 0
                and test_labels[:, index].sum() < len(test_labels)
            )
            for index, name in enumerate(class_names)
        }
        require(all(test_support_ok.values()), f"{task}: invalid test class support")

        fields = {
            name: {"shape": list(value.shape), "dtype": str(value.dtype)}
            for name, value in fused.items()
            if isinstance(value, h5py.Dataset)
        }

    return {
        "task": task,
        "status": "passed",
        "fusion_file": str(fusion_path),
        "total_samples": len(ids),
        "split_counts": split_counts,
        "n_classes": len(class_names),
        "class_names": class_names,
        "duplicate_ids": 0,
        "missing_melp_ids": 0,
        "missing_zeta_ids": 0,
        "csv_id_split_label_validation": "passed",
        "melp_embedding_exact": {
            "global": global_exact,
            "global_max_absolute_error": global_error,
            "beat": beat_exact,
            "beat_max_absolute_error": beat_error,
        },
        "zeta_exact": {
            "possibility_scores": score_exact,
            "possibility_scores_max_absolute_error": score_error,
            "ecg_embedding": ecg_exact,
            "ecg_embedding_max_absolute_error": ecg_error,
            "evidence": evidence_exact,
            "evidence_max_absolute_error": evidence_error,
        },
        "evidence_score_max_absolute_error": evidence_score_error,
        "finite": finite,
        "test_class_positive_and_negative_support": test_support_ok,
        "fields": fields,
    }


def main() -> None:
    task_reports = [validate_task(task) for task in TASKS]
    report = {
        "status": "passed",
        "models_called": False,
        "validation_sources": [
            "original MELP HDF5",
            "prepared ZETA HDF5",
            "fusion HDF5",
            "task split CSV files",
        ],
        "tasks": task_reports,
    }
    write_json(FUSION_ROOT / "validation_report.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
