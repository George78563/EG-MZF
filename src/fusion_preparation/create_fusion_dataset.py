"""Join immutable MELP features and frozen ZETA outputs by ecg_id."""

from __future__ import annotations

import tempfile

import os

import json
from pathlib import Path

import h5py
import numpy as np

from fusion_common import (
    FUSION_ROOT,
    TASKS,
    ZETA_ROOT,
    create_string_dataset,
    decode_strings,
    melp_file,
    sha256_file,
    write_json,
)


CHUNK_ROWS = 256


def inventory(handle: h5py.File) -> dict:
    return {
        "datasets": {
            name: {"shape": list(value.shape), "dtype": str(value.dtype)}
            for name, value in handle.items()
            if isinstance(value, h5py.Dataset)
        },
        "attributes": {name: str(value) for name, value in handle.attrs.items()},
    }


def create_numeric(
    target: h5py.File,
    name: str,
    shape: tuple[int, ...],
    dtype: np.dtype | str,
) -> h5py.Dataset:
    chunks = (min(CHUNK_ROWS, shape[0]), *shape[1:]) if shape else None
    return target.create_dataset(
        name,
        shape=shape,
        dtype=dtype,
        chunks=chunks,
        compression="lzf" if shape else None,
    )


def copy_rows(
    source: h5py.Dataset,
    target: h5py.Dataset,
    source_rows: np.ndarray,
    transform=None,
) -> None:
    for start in range(0, len(source_rows), CHUNK_ROWS):
        end = min(start + CHUNK_ROWS, len(source_rows))
        rows = source_rows[start:end]
        if len(rows) == 0:
            continue
        if np.all(np.diff(rows) >= 0):
            values = source[rows]
        else:
            values = source[:][rows]
        if transform is not None:
            values = transform(values)
        target[start:end] = values


def finite_scan(dataset: h5py.Dataset) -> bool:
    for start in range(0, dataset.shape[0], CHUNK_ROWS):
        if not np.isfinite(dataset[start : start + CHUNK_ROWS]).all():
            return False
    return True


def range_scan(dataset: h5py.Dataset) -> tuple[float, float]:
    minimum = float("inf")
    maximum = float("-inf")
    for start in range(0, dataset.shape[0], CHUNK_ROWS):
        values = dataset[start : start + CHUNK_ROWS]
        minimum = min(minimum, float(values.min()))
        maximum = max(maximum, float(values.max()))
    return minimum, maximum


def build_task(task: str) -> None:
    output_dir = FUSION_ROOT / "fusion_datasets" / task
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "fusion_data.h5"
    if output_path.exists():
        print(f"reuse existing {output_path}")
        return

    source_melp = melp_file(task)
    zeta_dir = FUSION_ROOT / "zeta_all_splits" / task
    source_zeta = zeta_dir / "zeta_all_splits.h5"
    source_evidence = zeta_dir / "evidence.h5"
    observations_path = ZETA_ROOT / "configs" / "observations.json"
    observations = json.loads(observations_path.read_text(encoding="utf-8"))

    with h5py.File(source_melp, "r") as melp, h5py.File(
        source_zeta, "r"
    ) as zeta, h5py.File(source_evidence, "r") as evidence:
        melp_ids = melp["ecg_id"][:].astype(np.int64)
        zeta_ids = zeta["ecg_id"][:].astype(np.int64)
        if len(np.unique(melp_ids)) != len(melp_ids):
            raise RuntimeError(f"{task}: duplicate MELP IDs")
        if len(np.unique(zeta_ids)) != len(zeta_ids):
            raise RuntimeError(f"{task}: duplicate ZETA IDs")
        zeta_index = {int(value): index for index, value in enumerate(zeta_ids)}
        missing_in_zeta = sorted(set(map(int, melp_ids)) - set(zeta_index))
        extra_in_zeta = sorted(set(zeta_index) - set(map(int, melp_ids)))
        if missing_in_zeta or extra_in_zeta:
            raise RuntimeError(f"{task}: MELP/ZETA ID sets differ")
        zeta_rows = np.asarray([zeta_index[int(value)] for value in melp_ids])

        melp_classes_original = decode_strings(melp["class_names"][:])
        class_names = decode_strings(zeta["class_names"][:])
        melp_class_indices = np.asarray(
            [melp_classes_original.index(name) for name in class_names], dtype=np.int64
        )
        melp_labels = melp["labels"][:, melp_class_indices].astype(np.uint8)
        zeta_labels = zeta["labels"][:][zeta_rows].astype(np.uint8)
        melp_splits = decode_strings(melp["split"][:])
        zeta_splits = np.asarray(decode_strings(zeta["split"][:]))[zeta_rows].tolist()
        if not np.array_equal(melp_labels, zeta_labels):
            raise RuntimeError(f"{task}: label mismatch")
        if melp_splits != zeta_splits:
            raise RuntimeError(f"{task}: split mismatch")

        count = len(melp_ids)
        class_count = len(class_names)
        max_pairs = evidence["pairwise_positive_probabilities"].shape[2]
        temp_path = output_path.with_suffix(".h5.incomplete")
        if temp_path.exists():
            temp_path.unlink()
        with h5py.File(temp_path, "x") as output:
            output.attrs["task"] = task
            output.attrs["join_key"] = "ecg_id"
            output.attrs["row_order"] = "original MELP row order"
            output.attrs["melp_token_embedding_available"] = (
                "token_embedding" in melp
            )
            output.attrs["invalid_evidence_padding"] = (
                "0.0 with zeta_evidence_mask=false"
            )
            output.create_dataset("ecg_id", data=melp_ids, dtype=np.int64)
            if "patient_id" in melp:
                output.create_dataset("patient_id", data=melp["patient_id"][:])
            if "filename_hr" in melp:
                create_string_dataset(
                    output, "filename_hr", decode_strings(melp["filename_hr"][:])
                )
            create_string_dataset(output, "split", melp_splits)
            output.create_dataset("labels", data=melp_labels, dtype=np.uint8)
            create_string_dataset(output, "class_names", class_names)
            output.create_dataset(
                "melp_token_embedding_available",
                data=np.asarray("token_embedding" in melp, dtype=np.bool_),
            )

            global_target = create_numeric(
                output,
                "melp_global_embedding",
                tuple(melp["global_embedding"].shape),
                np.float32,
            )
            copy_rows(
                melp["global_embedding"],
                global_target,
                np.arange(count, dtype=np.int64),
            )
            beat_target = create_numeric(
                output,
                "melp_beat_embedding",
                tuple(melp["beat_embedding"].shape),
                np.float32,
            )
            copy_rows(
                melp["beat_embedding"],
                beat_target,
                np.arange(count, dtype=np.int64),
            )
            if "token_embedding" in melp:
                token_target = create_numeric(
                    output,
                    "melp_token_embedding",
                    tuple(melp["token_embedding"].shape),
                    np.float32,
                )
                copy_rows(
                    melp["token_embedding"],
                    token_target,
                    np.arange(count, dtype=np.int64),
                )

            score_target = create_numeric(
                output, "zeta_possibility_scores", (count, class_count), np.float32
            )
            copy_rows(zeta["possibility_scores"], score_target, zeta_rows)
            ecg_target = create_numeric(
                output, "zeta_ecg_embedding", (count, 768), np.float32
            )
            copy_rows(zeta["zeta_ecg_embedding"], ecg_target, zeta_rows)

            mask = evidence["evidence_mask"][:].astype(np.bool_)
            pair_counts = evidence["observation_pair_count"][:].astype(np.int16)
            output.create_dataset("zeta_evidence_mask", data=mask, dtype=np.bool_)
            output.create_dataset(
                "zeta_observation_pair_count", data=pair_counts, dtype=np.int16
            )
            valid = np.broadcast_to(mask[None, :, :], (CHUNK_ROWS, *mask.shape))

            def zero_padding(values: np.ndarray) -> np.ndarray:
                local_valid = valid[: values.shape[0]]
                return np.where(local_valid, values, 0.0).astype(np.float32)

            for source_name, target_name in (
                (
                    "raw_positive_similarities",
                    "zeta_raw_positive_similarities",
                ),
                (
                    "raw_negative_similarities",
                    "zeta_raw_negative_similarities",
                ),
                (
                    "pairwise_positive_probabilities",
                    "zeta_pairwise_positive_probabilities",
                ),
            ):
                target = create_numeric(
                    output,
                    target_name,
                    (count, class_count, max_pairs),
                    np.float32,
                )
                copy_rows(
                    evidence[source_name],
                    target,
                    zeta_rows,
                    transform=zero_padding,
                )
            output.flush()
        temp_path.replace(output_path)

        source_inventory = {
            "melp": inventory(melp),
            "zeta": inventory(zeta),
            "zeta_evidence": inventory(evidence),
        }

    structured = {
        "task": task,
        "class_names": class_names,
        "observations_sha256": sha256_file(observations_path),
        "source": str(observations_path),
        "pairs": [
            {
                "class_name": name,
                "positive_observations": observations[name]["P"],
                "negative_observations": observations[name]["N"],
                "pair_order": list(range(len(observations[name]["P"]))),
            }
            for name in class_names
        ],
    }
    write_json(output_dir / "structured_observations.json", structured)

    alignment = {
        "task": task,
        "status": "passed",
        "join_key": "ecg_id",
        "target_order": "MELP original row order",
        "melp_samples": len(melp_ids),
        "zeta_samples": len(zeta_ids),
        "matched_samples": len(melp_ids),
        "missing_in_zeta": missing_in_zeta,
        "extra_in_zeta": extra_in_zeta,
        "duplicate_melp_ids": 0,
        "duplicate_zeta_ids": 0,
        "split_exact": True,
        "labels_exact": True,
        "source_melp_class_names": melp_classes_original,
        "source_zeta_class_names": class_names,
        "target_class_names": class_names,
        "melp_class_column_indices": melp_class_indices.tolist(),
        "excluded_classes": ["ISCA"] if task == "sub_class_official22" else [],
        "source_inventory": source_inventory,
    }
    write_json(output_dir / "alignment_report.json", alignment)

    with h5py.File(output_path, "r") as output:
        splits = np.asarray(decode_strings(output["split"][:]))
        labels = output["labels"][:]
        scores = output["zeta_possibility_scores"][:]
        probabilities = output["zeta_pairwise_positive_probabilities"][:]
        mask = output["zeta_evidence_mask"][:]
        pair_counts = output["zeta_observation_pair_count"][:]
        recomputed = np.empty_like(scores)
        for class_index, pair_count in enumerate(pair_counts):
            recomputed[:, class_index] = probabilities[
                :, class_index, : int(pair_count)
            ].mean(axis=1)
        support = {}
        for split in ("train", "val", "test"):
            split_labels = labels[splits == split]
            support[split] = {
                name: {
                    "positive": int(split_labels[:, index].sum()),
                    "negative": int(len(split_labels) - split_labels[:, index].sum()),
                }
                for index, name in enumerate(class_names)
            }
        quality = {
            "task": task,
            "status": "passed",
            "split_counts": {
                split: int((splits == split).sum())
                for split in ("train", "val", "test")
            },
            "global_unique_ecg_id": len(np.unique(output["ecg_id"][:])) == len(splits),
            "labels_binary": bool(np.isin(labels, (0, 1)).all()),
            "class_support": support,
            "melp_global_finite": finite_scan(output["melp_global_embedding"]),
            "melp_beat_finite": finite_scan(output["melp_beat_embedding"]),
            "zeta_scores_finite": finite_scan(output["zeta_possibility_scores"]),
            "zeta_ecg_embedding_finite": finite_scan(output["zeta_ecg_embedding"]),
            "evidence_positive_finite": finite_scan(
                output["zeta_raw_positive_similarities"]
            ),
            "evidence_negative_finite": finite_scan(
                output["zeta_raw_negative_similarities"]
            ),
            "evidence_probability_finite": finite_scan(
                output["zeta_pairwise_positive_probabilities"]
            ),
            "zeta_score_range": list(range_scan(output["zeta_possibility_scores"])),
            "pair_probability_range": list(
                range_scan(output["zeta_pairwise_positive_probabilities"])
            ),
            "evidence_score_max_absolute_error": float(
                np.max(np.abs(recomputed - scores))
            ),
            "evidence_mask_shape": list(mask.shape),
            "failed_samples": 0,
            "melp_token_embedding_available": bool(
                output["melp_token_embedding_available"][()]
            ),
        }
        if not all(
            value
            for key, value in quality.items()
            if key.endswith("_finite")
        ):
            raise RuntimeError(f"{task}: non-finite fusion data")
        if quality["evidence_score_max_absolute_error"] > 1e-6:
            raise RuntimeError(f"{task}: evidence/score mismatch")
    write_json(output_dir / "quality_report.json", quality)
    print(f"created {task}: {output_path}")


def main() -> None:
    for task in TASKS:
        build_task(task)


if __name__ == "__main__":
    main()
