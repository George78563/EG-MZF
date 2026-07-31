"""Read-only ECG/label/class alignment check between ZETA and MELP outputs."""

from __future__ import annotations

import tempfile

import os

import argparse
import json
from datetime import datetime
from pathlib import Path

import h5py
import numpy as np

from zeta_runtime import PROJECT_ROOT, TASKS


def decode_strings(values: np.ndarray) -> list[str]:
    return [
        value.decode("utf-8") if isinstance(value, bytes) else str(value)
        for value in values
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--zeta-output",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "zeta_reproduction",
    )
    parser.add_argument(
        "--melp-output",
        type=Path,
        default=PROJECT_ROOT.parent / "MELP-main" / "outputs",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    zeta_output = args.zeta_output.resolve()
    melp_output = args.melp_output.resolve()
    report = {
        "generated_at": datetime.now().astimezone().isoformat(),
        "read_only": True,
        "melp_fields_read": ["ecg_id", "split", "labels", "class_names"],
        "melp_embeddings_read": False,
        "melp_predictions_read": False,
        "tasks": {},
    }
    for task in TASKS:
        zeta_path = zeta_output / task / "predictions.h5"
        melp_path = melp_output / f"melp_ptbxl_{task}_all" / "embeddings.h5"
        if not zeta_path.is_file():
            report["tasks"][task] = {
                "status": "blocked_or_not_run",
                "reason": (
                    "ZETA predictions unavailable; sub_class is scientifically "
                    "blocked by missing official ISCA observations."
                    if task == "sub_class"
                    else "ZETA predictions unavailable."
                ),
            }
            continue
        with h5py.File(zeta_path, "r") as zeta:
            zeta_ids = zeta["ecg_id"][:]
            zeta_labels = zeta["labels"][:]
            zeta_classes = decode_strings(zeta["class_names"][:])
        with h5py.File(melp_path, "r") as melp:
            splits = np.asarray(decode_strings(melp["split"][:]))
            test_mask = splits == "test"
            melp_ids = melp["ecg_id"][:][test_mask]
            melp_labels = melp["labels"][:][test_mask]
            melp_classes = decode_strings(melp["class_names"][:])

        melp_index = {int(ecg_id): index for index, ecg_id in enumerate(melp_ids)}
        zeta_id_set = {int(value) for value in zeta_ids}
        melp_id_set = set(melp_index)
        missing_in_melp = sorted(zeta_id_set - melp_id_set)
        extra_in_melp = sorted(melp_id_set - zeta_id_set)
        common = [int(value) for value in zeta_ids if int(value) in melp_index]

        if set(zeta_classes) == set(melp_classes):
            reorder = [melp_classes.index(name) for name in zeta_classes]
            aligned_melp_labels = np.stack(
                [melp_labels[melp_index[ecg_id], reorder] for ecg_id in common]
            )
            aligned_zeta_labels = np.stack(
                [
                    zeta_labels[index]
                    for index, ecg_id in enumerate(zeta_ids)
                    if int(ecg_id) in melp_index
                ]
            )
            differing_rows = np.flatnonzero(
                np.any(aligned_zeta_labels != aligned_melp_labels, axis=1)
            )
            label_difference_count = int(differing_rows.size)
            differing_ecg_ids = [common[index] for index in differing_rows[:100]]
        else:
            label_difference_count = None
            differing_ecg_ids = []

        report["tasks"][task] = {
            "status": "passed"
            if not missing_in_melp
            and not extra_in_melp
            and set(zeta_classes) == set(melp_classes)
            and label_difference_count == 0
            else "failed",
            "zeta_predictions": str(zeta_path),
            "melp_embeddings": str(melp_path),
            "zeta_sample_count": len(zeta_ids),
            "melp_test_sample_count": len(melp_ids),
            "directly_aligned_sample_count": len(common),
            "missing_in_melp_ecg_ids": missing_in_melp,
            "extra_in_melp_ecg_ids": extra_in_melp,
            "zeta_class_names": zeta_classes,
            "melp_class_names": melp_classes,
            "class_order_identical": zeta_classes == melp_classes,
            "class_set_identical": set(zeta_classes) == set(melp_classes),
            "label_difference_row_count_after_class_alignment": label_difference_count,
            "first_differing_ecg_ids": differing_ecg_ids,
        }
    completed = [
        value
        for value in report["tasks"].values()
        if value["status"] not in ("blocked_or_not_run",)
    ]
    report["status"] = (
        "passed_for_all_available_zeta_tasks"
        if completed and all(value["status"] == "passed" for value in completed)
        else "failed"
    )
    output_path = zeta_output / "alignment_with_melp.json"
    output_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"status={report['status']}")
    for task, item in report["tasks"].items():
        print(task, item["status"], item.get("directly_aligned_sample_count"))
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
