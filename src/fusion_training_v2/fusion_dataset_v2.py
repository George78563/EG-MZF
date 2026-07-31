"""Read-only access to the prepared MELP-ZETA fusion datasets."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np


HERE = Path(__file__).resolve().parent
V1_ROOT = HERE.parent / "fusion_training"
if str(V1_ROOT) not in sys.path:
    sys.path.insert(0, str(V1_ROOT))

from fusion_dataset import (  # noqa: E402
    FUSION_PREPARATION,
    INPUT_ROOT,
    ROOT as V1_OUTPUT_ROOT,
    SPLITS,
    TASKS,
    load_task as load_v1_task,
)


def _finite(name: str, values: np.ndarray) -> None:
    if not np.isfinite(values).all():
        raise ValueError(f"{name} contains NaN or Inf")


@dataclass
class TaskDataV2:
    task: str
    source_path: Path
    ecg_id: np.ndarray
    split: np.ndarray
    labels: np.ndarray
    class_names: list[str]
    global_embedding: np.ndarray
    beat_embedding: np.ndarray
    zeta_scores: np.ndarray
    evidence_pairs: np.ndarray
    evidence_mask: np.ndarray
    audit: dict

    def indices(self, split: str) -> np.ndarray:
        return np.flatnonzero(self.split == split)

    def model_inputs(self) -> tuple[np.ndarray, ...]:
        return (
            self.global_embedding,
            self.beat_embedding,
            self.evidence_pairs,
            self.zeta_scores,
        )


def load_task_v2(task: str) -> TaskDataV2:
    """Load raw beats and raw observation-pair evidence without altering inputs."""
    base = load_v1_task(task)
    path = base.source_path
    with h5py.File(path, "r") as handle:
        beats = handle["melp_beat_embedding"][:].astype(np.float32)
        positive = handle["zeta_raw_positive_similarities"][:].astype(np.float32)
        negative = handle["zeta_raw_negative_similarities"][:].astype(np.float32)
        probabilities = handle["zeta_pairwise_positive_probabilities"][:].astype(
            np.float32
        )
        mask = handle["zeta_evidence_mask"][:].astype(bool)

    if beats.shape != (len(base.ecg_id), 14, 256):
        raise ValueError(f"{task}: unexpected beat shape {beats.shape}")
    expected_evidence_shape = (
        len(base.ecg_id),
        len(base.class_names),
        mask.shape[1],
    )
    for name, values in (
        ("positive similarities", positive),
        ("negative similarities", negative),
        ("pairwise probabilities", probabilities),
    ):
        if values.shape != expected_evidence_shape:
            raise ValueError(f"{task}: unexpected {name} shape {values.shape}")
        _finite(name, values)

    margin = positive - negative
    evidence_pairs = np.stack(
        (positive, negative, margin, probabilities), axis=-1
    ).astype(np.float32)
    _finite("beat_embedding", beats)
    _finite("evidence_pairs", evidence_pairs)
    reconstructed = np.empty_like(base.zeta_scores)
    for class_index in range(len(base.class_names)):
        reconstructed[:, class_index] = probabilities[
            :, class_index, mask[class_index]
        ].mean(axis=1)
    score_error = float(np.max(np.abs(reconstructed - base.zeta_scores)))
    if score_error > 1e-6:
        raise ValueError(f"{task}: raw evidence score mismatch {score_error}")

    audit = {
        **base.audit,
        "v2_status": "passed",
        "v2_inputs": {
            "melp_global_embedding": list(base.global_embedding.shape),
            "melp_beat_embedding": list(beats.shape),
            "zeta_possibility_scores": list(base.zeta_scores.shape),
            "zeta_evidence_pairs": list(evidence_pairs.shape),
            "zeta_evidence_mask": list(mask.shape),
        },
        "evidence_pair_feature_order": [
            "positive_similarity",
            "negative_similarity",
            "similarity_margin",
            "pairwise_positive_probability",
        ],
        "evidence_score_max_absolute_error": score_error,
        "upstream_files_modified": False,
    }
    return TaskDataV2(
        task=task,
        source_path=path,
        ecg_id=base.ecg_id,
        split=base.split,
        labels=base.labels,
        class_names=base.class_names,
        global_embedding=base.global_embedding,
        beat_embedding=beats,
        zeta_scores=base.zeta_scores,
        evidence_pairs=evidence_pairs,
        evidence_mask=mask,
        audit=audit,
    )


__all__ = [
    "FUSION_PREPARATION",
    "INPUT_ROOT",
    "SPLITS",
    "TASKS",
    "TaskDataV2",
    "V1_OUTPUT_ROOT",
    "load_task_v2",
]

