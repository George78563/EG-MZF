"""Read-only loading and deterministic feature construction for fusion experiments."""

from __future__ import annotations

import os

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np


RELEASE_ROOT = Path(__file__).resolve().parents[2]
ROOT = Path(os.environ.get("EG_MZF_FUSION_TRAINING_ROOT", RELEASE_ROOT / "outputs" / "fusion_training"))
WORKSPACE = Path(os.environ.get("EG_MZF_WORKSPACE_ROOT", RELEASE_ROOT.parent))
FUSION_PREPARATION = Path(os.environ.get(
    "EG_MZF_FUSION_PREPARATION_ROOT", WORKSPACE / "fusion_preparation"
))
INPUT_ROOT = Path(os.environ.get(
    "EG_MZF_FUSION_DATASETS_ROOT", FUSION_PREPARATION / "fusion_datasets"
))
TASKS = ("super_class", "rhythm", "form", "sub_class_official22")
SPLITS = ("train", "val", "test")


def decode(values: np.ndarray) -> list[str]:
    return [
        value.decode("utf-8") if isinstance(value, bytes) else str(value)
        for value in values
    ]


@dataclass
class TaskData:
    task: str
    source_path: Path
    ecg_id: np.ndarray
    split: np.ndarray
    labels: np.ndarray
    class_names: list[str]
    global_embedding: np.ndarray
    beat_mean: np.ndarray
    beat_max: np.ndarray
    zeta_scores: np.ndarray
    evidence_statistics: np.ndarray
    zeta_ecg_embedding: np.ndarray
    audit: dict[str, Any]

    def indices(self, split: str) -> np.ndarray:
        return np.flatnonzero(self.split == split)

    def model_inputs(self, model_name: str) -> tuple[np.ndarray, ...]:
        melp_all = np.concatenate(
            [self.global_embedding, self.beat_mean, self.beat_max], axis=1
        )
        if model_name == "M1_melp_global":
            return (self.global_embedding,)
        if model_name == "M2_melp_global_beat":
            return (melp_all,)
        if model_name == "M3_zeta_supervised":
            return (self.zeta_scores,)
        if model_name == "M4_simple_concat":
            return (
                np.concatenate([self.global_embedding, self.zeta_scores], axis=1),
            )
        if model_name == "M5_global_beat_zeta":
            return (np.concatenate([melp_all, self.zeta_scores], axis=1),)
        if model_name in (
            "M6_evidence_gated",
            "A2_without_evidence_statistics",
            "A3_without_gate",
            "A5_probability_only_gate",
        ):
            return (melp_all, self.evidence_statistics, self.zeta_scores)
        if model_name == "A4_without_zeta_strict":
            return (melp_all,)
        if model_name == "A1_without_beat":
            return (
                self.global_embedding,
                self.evidence_statistics,
                self.zeta_scores,
            )
        if model_name == "M7_dual_ecg_embedding":
            return (melp_all, self.zeta_ecg_embedding)
        raise KeyError(model_name)


def _finite(name: str, values: np.ndarray) -> None:
    if not np.isfinite(values).all():
        raise ValueError(f"{name} contains NaN or Inf")


def compute_evidence_statistics(
    scores: np.ndarray,
    positive: np.ndarray,
    negative: np.ndarray,
    probabilities: np.ndarray,
    mask: np.ndarray,
) -> tuple[np.ndarray, float]:
    n_samples, n_classes = scores.shape
    statistics = np.empty((n_samples, n_classes, 10), dtype=np.float32)
    maximum_error = 0.0
    for class_index in range(n_classes):
        valid = mask[class_index]
        if not valid.any():
            raise ValueError(f"Class {class_index} has no valid evidence pairs")
        class_probabilities = probabilities[:, class_index, valid]
        class_positive = positive[:, class_index, valid]
        class_negative = negative[:, class_index, valid]
        margin = class_positive - class_negative
        probability_mean = class_probabilities.mean(axis=1)
        maximum_error = max(
            maximum_error,
            float(np.max(np.abs(probability_mean - scores[:, class_index]))),
        )
        statistics[:, class_index, 0] = probability_mean
        statistics[:, class_index, 1] = class_probabilities.max(axis=1)
        statistics[:, class_index, 2] = class_probabilities.min(axis=1)
        statistics[:, class_index, 3] = class_probabilities.std(axis=1, ddof=0)
        statistics[:, class_index, 4] = (
            statistics[:, class_index, 1] - statistics[:, class_index, 2]
        )
        statistics[:, class_index, 5] = margin.mean(axis=1)
        statistics[:, class_index, 6] = margin.max(axis=1)
        statistics[:, class_index, 7] = margin.min(axis=1)
        statistics[:, class_index, 8] = class_positive.mean(axis=1)
        statistics[:, class_index, 9] = class_negative.mean(axis=1)
    return statistics, maximum_error


def load_task(task: str) -> TaskData:
    if task not in TASKS:
        raise ValueError(task)
    path = INPUT_ROOT / task / "fusion_data.h5"
    ready = json.loads(
        (FUSION_PREPARATION / "READY_FOR_FUSION.json").read_text(encoding="utf-8")
    )
    manifest = json.loads(
        (FUSION_PREPARATION / "fusion_manifest.json").read_text(encoding="utf-8")
    )
    validation = json.loads(
        (FUSION_PREPARATION / "validation_report.json").read_text(encoding="utf-8")
    )
    if not ready["tasks"][task]["ready_for_fusion_training"]:
        raise RuntimeError(f"{task} is not marked READY_FOR_FUSION")
    if next(item for item in validation["tasks"] if item["task"] == task)[
        "status"
    ] != "passed":
        raise RuntimeError(f"{task} preparation validation did not pass")
    manifest_task = next(item for item in manifest["tasks"] if item["task"] == task)

    with h5py.File(path, "r") as handle:
        inventory = {
            name: {"shape": list(value.shape), "dtype": str(value.dtype)}
            for name, value in handle.items()
            if isinstance(value, h5py.Dataset)
        }
        attributes = {key: str(value) for key, value in handle.attrs.items()}
        required = {
            "ecg_id",
            "split",
            "labels",
            "class_names",
            "melp_global_embedding",
            "melp_beat_embedding",
            "zeta_possibility_scores",
            "zeta_ecg_embedding",
            "zeta_raw_positive_similarities",
            "zeta_raw_negative_similarities",
            "zeta_pairwise_positive_probabilities",
            "zeta_evidence_mask",
            "zeta_observation_pair_count",
        }
        missing = required - set(handle)
        if missing:
            raise ValueError(f"{task}: missing HDF5 fields {sorted(missing)}")
        ecg_id = handle["ecg_id"][:].astype(np.int64)
        split = np.asarray(decode(handle["split"][:]))
        labels = handle["labels"][:].astype(np.float32)
        class_names = decode(handle["class_names"][:])
        global_embedding = handle["melp_global_embedding"][:].astype(np.float32)
        beats = handle["melp_beat_embedding"][:].astype(np.float32)
        zeta_scores = handle["zeta_possibility_scores"][:].astype(np.float32)
        zeta_ecg = handle["zeta_ecg_embedding"][:].astype(np.float32)
        positive = handle["zeta_raw_positive_similarities"][:].astype(np.float32)
        negative = handle["zeta_raw_negative_similarities"][:].astype(np.float32)
        probabilities = handle["zeta_pairwise_positive_probabilities"][:].astype(
            np.float32
        )
        evidence_mask = handle["zeta_evidence_mask"][:].astype(bool)
        pair_counts = handle["zeta_observation_pair_count"][:].astype(np.int64)

    n_samples = len(ecg_id)
    n_classes = len(class_names)
    if len(np.unique(ecg_id)) != n_samples:
        raise ValueError(f"{task}: duplicate ecg_id")
    if set(split) != set(SPLITS):
        raise ValueError(f"{task}: illegal or missing split")
    if labels.shape != (n_samples, n_classes) or not np.isin(labels, (0, 1)).all():
        raise ValueError(f"{task}: invalid labels")
    if global_embedding.shape != (n_samples, 256):
        raise ValueError(f"{task}: invalid MELP global shape")
    if beats.shape != (n_samples, 14, 256):
        raise ValueError(f"{task}: invalid MELP beat shape")
    if zeta_scores.shape != (n_samples, n_classes):
        raise ValueError(f"{task}: invalid ZETA score shape")
    if zeta_ecg.shape != (n_samples, 768):
        raise ValueError(f"{task}: invalid ZETA ECG shape")
    if not np.array_equal(evidence_mask.sum(axis=1), pair_counts):
        raise ValueError(f"{task}: evidence mask/count mismatch")
    if not ((zeta_scores >= 0) & (zeta_scores <= 1)).all():
        raise ValueError(f"{task}: ZETA scores outside [0,1]")
    for name, values in (
        ("labels", labels),
        ("global", global_embedding),
        ("beats", beats),
        ("zeta_scores", zeta_scores),
        ("zeta_ecg", zeta_ecg),
        ("positive_evidence", positive),
        ("negative_evidence", negative),
        ("pair_probabilities", probabilities),
    ):
        _finite(name, values)

    evidence_statistics, evidence_score_error = compute_evidence_statistics(
        zeta_scores, positive, negative, probabilities, evidence_mask
    )
    if evidence_score_error > 1e-6:
        raise ValueError(f"{task}: evidence cannot reproduce ZETA score")
    beat_mean = beats.mean(axis=1).astype(np.float32)
    beat_max = beats.max(axis=1).astype(np.float32)
    _finite("beat_mean", beat_mean)
    _finite("beat_max", beat_max)
    _finite("evidence_statistics", evidence_statistics)
    split_counts = {name: int((split == name).sum()) for name in SPLITS}
    if split_counts != {
        "train": manifest_task["train_samples"],
        "val": manifest_task["val_samples"],
        "test": manifest_task["test_samples"],
    }:
        raise ValueError(f"{task}: split counts differ from manifest")
    patient_overlap = {}
    if "patient_id" in inventory:
        with h5py.File(path, "r") as handle:
            patient_id = handle["patient_id"][:].astype(np.int64)
        sets = {name: set(patient_id[split == name]) for name in SPLITS}
        patient_overlap = {
            "train_val": len(sets["train"] & sets["val"]),
            "train_test": len(sets["train"] & sets["test"]),
            "val_test": len(sets["val"] & sets["test"]),
        }
        if any(patient_overlap.values()):
            raise ValueError(f"{task}: patient split leakage {patient_overlap}")

    audit = {
        "status": "passed",
        "source": str(path),
        "source_sha256": manifest_task["fusion_file_sha256"],
        "fields": inventory,
        "attributes": attributes,
        "total_samples": n_samples,
        "split_counts": split_counts,
        "n_classes": n_classes,
        "class_names": class_names,
        "unique_ecg_ids": n_samples,
        "patient_overlap": patient_overlap,
        "labels_binary": True,
        "all_features_finite": True,
        "evidence_score_max_absolute_error": evidence_score_error,
        "evidence_statistic_names": [
            "zeta_score",
            "probability_max",
            "probability_min",
            "probability_std",
            "probability_range",
            "mean_similarity_margin",
            "max_similarity_margin",
            "min_similarity_margin",
            "positive_similarity_mean",
            "negative_similarity_mean",
        ],
        "excluded_classes": ["ISCA"] if task == "sub_class_official22" else [],
    }
    return TaskData(
        task=task,
        source_path=path,
        ecg_id=ecg_id,
        split=split,
        labels=labels,
        class_names=class_names,
        global_embedding=global_embedding,
        beat_mean=beat_mean,
        beat_max=beat_max,
        zeta_scores=zeta_scores,
        evidence_statistics=evidence_statistics,
        zeta_ecg_embedding=zeta_ecg,
        audit=audit,
    )
