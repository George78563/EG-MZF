"""Evidence-grounded representative case selection for M6 seed 42."""

from __future__ import annotations

import os

import json

import h5py
import numpy as np
import pandas as pd

from fusion_dataset import INPUT_ROOT, ROOT, TASKS, decode


MAX_PER_CATEGORY_PER_CLASS = 3


def main() -> None:
    all_rows = []
    for task in TASKS:
        m1_path = (
            ROOT / task / "M1_melp_global" / "seed_42" / "test_predictions.npz"
        )
        m6_dir = ROOT / task / "M6_evidence_gated" / "seed_42"
        m6_path = m6_dir / "test_predictions.npz"
        with np.load(m1_path, allow_pickle=False) as m1, np.load(
            m6_path, allow_pickle=False
        ) as m6:
            ids = m6["ecg_id"].astype(np.int64)
            if not np.array_equal(ids, m1["ecg_id"]):
                raise RuntimeError(f"{task}: M1/M6 test IDs differ")
            labels = m6["labels"].astype(np.uint8)
            m1_probability = m1["probabilities"]
            m1_threshold = m1["thresholds"]
            fusion_probability = m6["probabilities"]
            fusion_threshold = m6["thresholds"]
            gates = m6["evidence_gates"]
            class_names = [str(value) for value in m6["class_names"]]

        fusion_file = INPUT_ROOT / task / "fusion_data.h5"
        with h5py.File(fusion_file, "r") as handle:
            fusion_ids = handle["ecg_id"][:].astype(np.int64)
            split = np.asarray(decode(handle["split"][:]))
            index = {int(value): row for row, value in enumerate(fusion_ids)}
            fusion_rows = np.asarray([index[int(value)] for value in ids])
            if not np.all(split[fusion_rows] == "test"):
                raise RuntimeError(f"{task}: selected rows are not all test")
            zeta = handle["zeta_possibility_scores"][:][fusion_rows]
            raw_positive = handle["zeta_raw_positive_similarities"][:][fusion_rows]
            raw_negative = handle["zeta_raw_negative_similarities"][:][fusion_rows]
            pair_probability = handle[
                "zeta_pairwise_positive_probabilities"
            ][:][fusion_rows]
            mask = handle["zeta_evidence_mask"][:].astype(bool)
        structured = json.loads(
            (INPUT_ROOT / task / "structured_observations.json").read_text(
                encoding="utf-8"
            )
        )
        observation_by_class = {
            item["class_name"]: item for item in structured["pairs"]
        }

        m1_prediction = m1_probability >= m1_threshold.reshape(1, -1)
        fusion_prediction = fusion_probability >= fusion_threshold.reshape(1, -1)
        zeta_prediction = zeta >= 0.5
        for class_index, class_name in enumerate(class_names):
            truth = labels[:, class_index].astype(bool)
            m1_correct = m1_prediction[:, class_index] == truth
            fusion_correct = fusion_prediction[:, class_index] == truth
            zeta_correct = zeta_prediction[:, class_index] == truth
            categories = {
                "fusion_corrects_melp_error": (~m1_correct) & fusion_correct,
                "fusion_misled_by_zeta": (
                    m1_correct
                    & (~fusion_correct)
                    & (~zeta_correct)
                    & (
                        fusion_prediction[:, class_index]
                        == zeta_prediction[:, class_index]
                    )
                ),
                "melp_and_zeta_both_correct": m1_correct & zeta_correct,
                "melp_and_zeta_both_wrong": (~m1_correct) & (~zeta_correct),
            }
            observation = observation_by_class[class_name]
            valid = mask[class_index]
            for category, category_mask in categories.items():
                candidates = np.flatnonzero(category_mask)
                if not len(candidates):
                    continue
                if category.startswith("fusion_"):
                    priority = np.abs(
                        fusion_probability[candidates, class_index]
                        - m1_probability[candidates, class_index]
                    )
                else:
                    priority = pair_probability[candidates, class_index][:, valid].max(
                        axis=1
                    )
                selected = candidates[
                    np.argsort(priority, kind="mergesort")[::-1][
                        :MAX_PER_CATEGORY_PER_CLASS
                    ]
                ]
                for row in selected:
                    positive_values = raw_positive[row, class_index, valid]
                    negative_values = raw_negative[row, class_index, valid]
                    probability_values = pair_probability[row, class_index, valid]
                    positive_index = int(np.argmax(positive_values))
                    negative_index = int(np.argmax(negative_values))
                    strongest_pair = int(np.argmax(probability_values))
                    all_rows.append(
                        {
                            "task": task,
                            "ecg_id": int(ids[row]),
                            "class_name": class_name,
                            "ground_truth": int(labels[row, class_index]),
                            "melp_probability": float(
                                m1_probability[row, class_index]
                            ),
                            "zeta_score": float(zeta[row, class_index]),
                            "fusion_probability": float(
                                fusion_probability[row, class_index]
                            ),
                            "evidence_gate": float(gates[row, class_index]),
                            "strongest_positive_observation": observation[
                                "positive_observations"
                            ][positive_index],
                            "strongest_negative_observation": observation[
                                "negative_observations"
                            ][negative_index],
                            "strongest_pair_probability": float(
                                probability_values[strongest_pair]
                            ),
                            "strongest_pair_index": strongest_pair,
                            "prediction_change_category": category,
                            "selection_note": "model-output description only; no medical conclusion",
                        }
                    )
        task_frame = pd.DataFrame([row for row in all_rows if row["task"] == task])
        task_frame.to_csv(m6_dir / "case_analysis.csv", index=False)
        print(f"{task}: {len(task_frame)} representative rows")
    pd.DataFrame(all_rows).to_csv(ROOT / "case_analysis.csv", index=False)


if __name__ == "__main__":
    main()
