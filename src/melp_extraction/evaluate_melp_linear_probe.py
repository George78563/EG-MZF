"""Evaluate frozen MELP global embeddings with a multilabel linear probe.

This module reads the official train/val/test membership already stored in the
batch-extracted HDF5 files. The MELP encoder is never instantiated or trained.
Validation data selects both the best checkpoint and per-class F1 thresholds;
test data is evaluated once after those choices are fixed.
"""

from __future__ import annotations

import os

import argparse
import csv
import hashlib
import json
import platform
import random
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd
import sklearn
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
)
from torch.utils.data import DataLoader, TensorDataset


PROJECT_ROOT = Path(os.environ.get("EG_MZF_MELP_ROOT", Path(__file__).resolve().parents[2]))
TASKS = ("super_class", "rhythm", "sub_class", "form")
SPLIT_NAMES = ("train", "val", "test")
REQUIRED_H5_KEYS = {
    "ecg_id",
    "patient_id",
    "filename_hr",
    "split",
    "labels",
    "class_names",
    "global_embedding",
    "beat_embedding",
}
SUMMARY_COLUMNS = (
    "task",
    "AUROC_macro",
    "AUPRC_macro",
    "F1_macro",
    "Accuracy_macro",
)


@dataclass(frozen=True)
class SplitArrays:
    features: np.ndarray
    labels: np.ndarray
    ecg_id: np.ndarray
    patient_id: np.ndarray
    filename_hr: np.ndarray


class LinearProbe(nn.Module):
    def __init__(self, input_dim: int, num_classes: int) -> None:
        super().__init__()
        self.classifier = nn.Linear(input_dim, num_classes)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.classifier(features)


class Tee:
    def __init__(self, *streams: Any) -> None:
        self.streams = streams

    def write(self, data: str) -> int:
        for stream in self.streams:
            stream.write(data)
            stream.flush()
        return len(data)

    def flush(self) -> None:
        for stream in self.streams:
            stream.flush()

    def isatty(self) -> bool:
        return False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate a frozen MELP embedding linear probe."
    )
    parser.add_argument("--task", required=True, choices=TASKS)
    parser.add_argument(
        "--embedding-file",
        type=Path,
        default=None,
        help="Override the automatically selected task HDF5 file.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "melp_linear_probe",
    )
    parser.add_argument(
        "--run-name",
        default=None,
        help="Output subdirectory name. Defaults to seed_<seed>.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--min-learning-rate", type=float, default=1e-6)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    args = parser.parse_args()

    if args.batch_size <= 0:
        parser.error("--batch-size must be greater than zero.")
    if args.num_workers < 0:
        parser.error("--num-workers cannot be negative.")
    if args.max_epochs <= 0:
        parser.error("--max-epochs must be greater than zero.")
    if args.patience <= 0:
        parser.error("--patience must be greater than zero.")
    if args.learning_rate <= 0 or args.min_learning_rate < 0:
        parser.error("Learning rates must be non-negative and initial LR positive.")
    if args.weight_decay < 0:
        parser.error("--weight-decay cannot be negative.")
    return args


def select_device(requested: str) -> torch.device:
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but torch.cuda.is_available() is False.")
    return torch.device(requested)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    with temporary_path.open("w", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    temporary_path.replace(path)


def decode_string_array(values: np.ndarray) -> np.ndarray:
    return np.asarray(
        [
            value.decode("utf-8") if isinstance(value, bytes) else str(value)
            for value in values
        ]
    )


def verify_against_official_csv(
    task: str,
    class_names: list[str],
    ecg_id: np.ndarray,
    patient_id: np.ndarray,
    filename_hr: np.ndarray,
    split: np.ndarray,
    labels: np.ndarray,
) -> dict[str, Any]:
    split_root = (
        PROJECT_ROOT / "src" / "melp" / "data_split" / "ptbxl" / task
    )
    cursor = 0
    csv_paths: dict[str, str] = {}
    split_counts: dict[str, int] = {}
    for split_name in SPLIT_NAMES:
        csv_path = split_root / f"ptbxl_{task}_{split_name}.csv"
        frame = pd.read_csv(csv_path)
        csv_paths[split_name] = str(csv_path.resolve())
        split_counts[split_name] = len(frame)
        end = cursor + len(frame)

        csv_class_names = list(frame.columns[6:])
        if set(csv_class_names) != set(class_names):
            raise ValueError(
                f"Class set mismatch between HDF5 and {csv_path}: "
                f"{class_names} versus {csv_class_names}."
            )
        if not np.array_equal(
            ecg_id[cursor:end], frame["ecg_id"].to_numpy(dtype=np.int64)
        ):
            raise ValueError(f"ecg_id order does not match {csv_path}.")
        if not np.array_equal(
            patient_id[cursor:end], frame["patient_id"].to_numpy(dtype=np.int64)
        ):
            raise ValueError(f"patient_id order does not match {csv_path}.")
        if filename_hr[cursor:end].tolist() != frame["filename_hr"].astype(str).tolist():
            raise ValueError(f"filename_hr order does not match {csv_path}.")
        if not np.all(split[cursor:end] == split_name):
            raise ValueError(f"Stored split values do not match {split_name}.")
        expected_labels = frame.loc[:, class_names].to_numpy(dtype=np.float32)
        if not np.array_equal(labels[cursor:end], expected_labels):
            raise ValueError(f"Labels or label order do not match {csv_path}.")
        cursor = end

    if cursor != len(ecg_id):
        raise ValueError(
            f"Official CSV rows total {cursor}, but HDF5 contains {len(ecg_id)}."
        )
    return {
        "passed": True,
        "source_csvs": csv_paths,
        "split_counts": split_counts,
    }


def load_and_validate_embeddings(
    embedding_path: Path,
    task: str,
) -> tuple[dict[str, SplitArrays], list[str], dict[str, Any]]:
    with h5py.File(embedding_path, "r") as h5_file:
        missing_keys = REQUIRED_H5_KEYS.difference(h5_file.keys())
        if missing_keys:
            raise ValueError(f"HDF5 is missing keys: {sorted(missing_keys)}")
        stored_task = str(h5_file.attrs.get("task", ""))
        if stored_task != task:
            raise ValueError(
                f"HDF5 task is {stored_task!r}, but --task requested {task!r}."
            )
        if str(h5_file.attrs.get("requested_split", "")) != "all":
            raise ValueError("Linear probe requires an HDF5 generated with split=all.")

        ecg_id = h5_file["ecg_id"][:].astype(np.int64, copy=False)
        patient_id = h5_file["patient_id"][:].astype(np.int64, copy=False)
        filename_hr = decode_string_array(h5_file["filename_hr"][:])
        split = decode_string_array(h5_file["split"][:])
        labels = h5_file["labels"][:].astype(np.float32, copy=False)
        features = h5_file["global_embedding"][:].astype(np.float32, copy=False)
        class_names = decode_string_array(h5_file["class_names"][:]).tolist()
        beat_shape = list(h5_file["beat_embedding"].shape)
        valid_count = int(h5_file.attrs.get("valid_count", len(ecg_id)))

    row_count = len(ecg_id)
    if valid_count != row_count:
        raise ValueError(f"valid_count={valid_count}, but HDF5 rows={row_count}.")
    if features.shape != (row_count, 256):
        raise ValueError(f"Unexpected global_embedding shape: {features.shape}.")
    if beat_shape != [row_count, 14, 256]:
        raise ValueError(f"Unexpected beat_embedding shape: {beat_shape}.")
    if labels.shape != (row_count, len(class_names)):
        raise ValueError(
            f"labels shape {labels.shape} is inconsistent with "
            f"{len(class_names)} class_names."
        )
    if len(np.unique(ecg_id)) != row_count:
        raise ValueError("Duplicate ecg_id values found in HDF5.")
    if not np.isfinite(features).all():
        raise ValueError("global_embedding contains NaN or Inf.")
    if not np.isfinite(labels).all():
        raise ValueError("labels contain NaN or Inf.")
    if not np.isin(labels, (0.0, 1.0)).all():
        raise ValueError("Labels are not strictly binary 0/1 values.")
    unexpected_splits = set(np.unique(split)).difference(SPLIT_NAMES)
    if unexpected_splits:
        raise ValueError(f"Unexpected split values: {sorted(unexpected_splits)}")

    official_verification = verify_against_official_csv(
        task=task,
        class_names=class_names,
        ecg_id=ecg_id,
        patient_id=patient_id,
        filename_hr=filename_hr,
        split=split,
        labels=labels,
    )

    split_arrays: dict[str, SplitArrays] = {}
    positive_counts: dict[str, list[int]] = {}
    negative_counts: dict[str, list[int]] = {}
    patient_sets: dict[str, set[int]] = {}
    for split_name in SPLIT_NAMES:
        mask = split == split_name
        if not mask.any():
            raise ValueError(f"Split {split_name!r} is empty.")
        split_labels = labels[mask]
        positives = split_labels.sum(axis=0).astype(np.int64)
        negatives = len(split_labels) - positives
        if np.any(positives == 0) or np.any(negatives == 0):
            problem_classes = [
                class_names[index]
                for index in range(len(class_names))
                if positives[index] == 0 or negatives[index] == 0
            ]
            raise ValueError(
                f"Split {split_name} cannot support all metrics for: "
                f"{problem_classes}."
            )
        positive_counts[split_name] = positives.tolist()
        negative_counts[split_name] = negatives.tolist()
        patient_sets[split_name] = set(patient_id[mask].tolist())
        split_arrays[split_name] = SplitArrays(
            features=np.ascontiguousarray(features[mask]),
            labels=np.ascontiguousarray(split_labels),
            ecg_id=np.ascontiguousarray(ecg_id[mask]),
            patient_id=np.ascontiguousarray(patient_id[mask]),
            filename_hr=np.ascontiguousarray(filename_hr[mask]),
        )

    patient_overlap = {
        "train_val": len(patient_sets["train"] & patient_sets["val"]),
        "train_test": len(patient_sets["train"] & patient_sets["test"]),
        "val_test": len(patient_sets["val"] & patient_sets["test"]),
    }
    if any(patient_overlap.values()):
        raise ValueError(f"Patient leakage detected: {patient_overlap}")

    audit = {
        "official_csv_verification": official_verification,
        "row_count": row_count,
        "global_embedding_shape": list(features.shape),
        "beat_embedding_shape": beat_shape,
        "label_shape": list(labels.shape),
        "split_counts": {
            split_name: len(split_arrays[split_name].features)
            for split_name in SPLIT_NAMES
        },
        "positive_counts": positive_counts,
        "negative_counts": negative_counts,
        "patient_overlap": patient_overlap,
        "unique_ecg_ids": int(len(np.unique(ecg_id))),
        "finite_global_embedding": True,
        "binary_labels": True,
    }
    return split_arrays, class_names, audit


def make_loader(
    split_data: SplitArrays,
    batch_size: int,
    num_workers: int,
    shuffle: bool,
    seed: int,
    pin_memory: bool,
) -> DataLoader:
    dataset = TensorDataset(
        torch.from_numpy(split_data.features),
        torch.from_numpy(split_data.labels),
    )
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
        generator=generator,
    )


@torch.inference_mode()
def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, np.ndarray, np.ndarray]:
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_labels: list[np.ndarray] = []
    all_probabilities: list[np.ndarray] = []
    for features, labels in loader:
        features = features.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model(features)
        loss = criterion(logits, labels)
        batch_size = len(features)
        total_loss += float(loss.item()) * batch_size
        total_samples += batch_size
        all_labels.append(labels.cpu().numpy())
        all_probabilities.append(torch.sigmoid(logits).cpu().numpy())
    return (
        total_loss / total_samples,
        np.concatenate(all_labels, axis=0),
        np.concatenate(all_probabilities, axis=0),
    )


def threshold_free_metrics(
    labels: np.ndarray,
    probabilities: np.ndarray,
) -> tuple[float, float]:
    aurocs = [
        roc_auc_score(labels[:, index], probabilities[:, index])
        for index in range(labels.shape[1])
    ]
    auprcs = [
        average_precision_score(labels[:, index], probabilities[:, index])
        for index in range(labels.shape[1])
    ]
    return float(np.mean(aurocs)), float(np.mean(auprcs))


def find_validation_thresholds(
    labels: np.ndarray,
    probabilities: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    thresholds = np.empty(labels.shape[1], dtype=np.float64)
    best_f1_values = np.empty(labels.shape[1], dtype=np.float64)
    for index in range(labels.shape[1]):
        precision, recall, candidate_thresholds = precision_recall_curve(
            labels[:, index], probabilities[:, index]
        )
        if len(candidate_thresholds) == 0:
            thresholds[index] = 0.5
            best_f1_values[index] = f1_score(
                labels[:, index],
                probabilities[:, index] >= 0.5,
                zero_division=0,
            )
            continue
        numerator = 2.0 * precision[:-1] * recall[:-1]
        denominator = precision[:-1] + recall[:-1]
        f1_values = np.divide(
            numerator,
            denominator,
            out=np.zeros_like(numerator),
            where=denominator != 0,
        )
        best_index = int(np.argmax(f1_values))
        thresholds[index] = float(candidate_thresholds[best_index])
        best_f1_values[index] = float(f1_values[best_index])
    return thresholds, best_f1_values


def compute_test_results(
    labels: np.ndarray,
    probabilities: np.ndarray,
    thresholds: np.ndarray,
    class_names: list[str],
) -> tuple[pd.DataFrame, dict[str, float], np.ndarray]:
    predictions = probabilities >= thresholds.reshape(1, -1)
    rows: list[dict[str, Any]] = []
    for index, class_name in enumerate(class_names):
        class_labels = labels[:, index].astype(np.int64)
        class_predictions = predictions[:, index].astype(np.int64)
        rows.append(
            {
                "class_name": class_name,
                "positive_count": int(class_labels.sum()),
                "negative_count": int(len(class_labels) - class_labels.sum()),
                "validation_threshold": float(thresholds[index]),
                "AUROC": float(
                    roc_auc_score(class_labels, probabilities[:, index])
                ),
                "AUPRC": float(
                    average_precision_score(class_labels, probabilities[:, index])
                ),
                "F1": float(
                    f1_score(class_labels, class_predictions, zero_division=0)
                ),
                "Accuracy": float(
                    accuracy_score(class_labels, class_predictions)
                ),
            }
        )
    per_class = pd.DataFrame(rows)
    summary = {
        "AUROC_macro": float(per_class["AUROC"].mean()),
        "AUPRC_macro": float(per_class["AUPRC"].mean()),
        "F1_macro": float(per_class["F1"].mean()),
        "Accuracy_macro": float(per_class["Accuracy"].mean()),
    }
    return per_class, summary, predictions


def train_linear_probe(
    model: LinearProbe,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    learning_rate: float,
    weight_decay: float,
    min_learning_rate: float,
    max_epochs: int,
    patience: int,
    checkpoint_path: Path,
    train_log_path: Path,
    checkpoint_metadata: dict[str, Any],
) -> dict[str, Any]:
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max_epochs,
        eta_min=min_learning_rate,
    )

    best_val_auroc = -np.inf
    best_epoch = 0
    epochs_without_improvement = 0
    completed_epochs = 0
    log_columns = (
        "epoch",
        "learning_rate",
        "train_loss",
        "validation_loss",
        "validation_AUROC_macro",
        "validation_AUPRC_macro",
        "is_best",
    )

    with train_log_path.open("w", newline="", encoding="utf-8") as log_stream:
        writer = csv.DictWriter(log_stream, fieldnames=log_columns)
        writer.writeheader()
        for epoch in range(1, max_epochs + 1):
            model.train()
            total_train_loss = 0.0
            total_train_samples = 0
            for features, labels in train_loader:
                features = features.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                logits = model(features)
                loss = criterion(logits, labels)
                loss.backward()
                optimizer.step()
                batch_size = len(features)
                total_train_loss += float(loss.item()) * batch_size
                total_train_samples += batch_size

            train_loss = total_train_loss / total_train_samples
            val_loss, val_labels, val_probabilities = evaluate_loader(
                model, val_loader, criterion, device
            )
            val_auroc, val_auprc = threshold_free_metrics(
                val_labels, val_probabilities
            )
            current_lr = float(optimizer.param_groups[0]["lr"])
            improved = val_auroc > best_val_auroc + 1e-8
            if improved:
                best_val_auroc = val_auroc
                best_epoch = epoch
                epochs_without_improvement = 0
                torch.save(
                    {
                        **checkpoint_metadata,
                        "model_state_dict": model.state_dict(),
                        "best_epoch": best_epoch,
                        "best_validation_AUROC_macro": best_val_auroc,
                        "best_validation_AUPRC_macro": val_auprc,
                        "best_validation_loss": val_loss,
                    },
                    checkpoint_path,
                )
            else:
                epochs_without_improvement += 1

            writer.writerow(
                {
                    "epoch": epoch,
                    "learning_rate": current_lr,
                    "train_loss": train_loss,
                    "validation_loss": val_loss,
                    "validation_AUROC_macro": val_auroc,
                    "validation_AUPRC_macro": val_auprc,
                    "is_best": improved,
                }
            )
            log_stream.flush()
            completed_epochs = epoch
            print(
                f"epoch={epoch:03d} lr={current_lr:.8f} "
                f"train_loss={train_loss:.6f} val_loss={val_loss:.6f} "
                f"val_AUROC_macro={val_auroc:.6f} "
                f"val_AUPRC_macro={val_auprc:.6f} best={improved}"
            )
            scheduler.step()
            if epochs_without_improvement >= patience:
                print(
                    f"early_stopping: epoch={epoch}, patience={patience}, "
                    f"best_epoch={best_epoch}"
                )
                break

    if not checkpoint_path.is_file():
        raise RuntimeError("Training finished without producing a best checkpoint.")
    return {
        "completed_epochs": completed_epochs,
        "best_epoch": best_epoch,
        "best_validation_AUROC_macro": float(best_val_auroc),
    }


def update_root_summary(output_root: Path, result_row: dict[str, Any]) -> Path:
    summary_path = output_root / "summary_results.csv"
    if summary_path.is_file():
        summary_frame = pd.read_csv(summary_path)
        summary_frame = summary_frame[summary_frame["task"] != result_row["task"]]
        summary_frame = pd.concat(
            [summary_frame, pd.DataFrame([result_row])], ignore_index=True
        )
    else:
        summary_frame = pd.DataFrame([result_row])
    task_order = {task: index for index, task in enumerate(TASKS)}
    summary_frame["_task_order"] = summary_frame["task"].map(task_order)
    summary_frame = summary_frame.sort_values("_task_order").drop(
        columns="_task_order"
    )
    summary_frame.loc[:, list(SUMMARY_COLUMNS)].to_csv(summary_path, index=False)
    return summary_path


def run_experiment(
    args: argparse.Namespace,
    run_dir: Path,
    config_path: Path,
) -> dict[str, Any]:
    start_time = time.perf_counter()
    embedding_path = (
        args.embedding_file
        if args.embedding_file is not None
        else (
            PROJECT_ROOT
            / "outputs"
            / f"melp_ptbxl_{args.task}_all"
            / "embeddings.h5"
        )
    ).resolve()
    if not embedding_path.is_file():
        raise FileNotFoundError(f"Embedding HDF5 not found: {embedding_path}")

    device = select_device(args.device)
    seed_everything(args.seed)
    extraction_config_path = embedding_path.parent / "run_config.json"
    extraction_config = (
        json.loads(extraction_config_path.read_text(encoding="utf-8"))
        if extraction_config_path.is_file()
        else {}
    )
    config: dict[str, Any] = {
        "status": "running",
        "started_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "task": args.task,
        "seed": args.seed,
        "model": "Linear(256, num_classes)",
        "feature_key": "global_embedding",
        "feature_standardization": False,
        "loss": "BCEWithLogitsLoss",
        "class_weighting": False,
        "optimizer": "AdamW",
        "scheduler": "CosineAnnealingLR",
        "model_selection_metric": "validation_AUROC_macro",
        "threshold_selection": "per-class maximum F1 on validation",
        "test_evaluation_count": 0,
        "metric_scale": "0_to_1",
        "accuracy_definition": "macro mean of per-class binary accuracy",
        "learning_rate": args.learning_rate,
        "min_learning_rate": args.min_learning_rate,
        "weight_decay": args.weight_decay,
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "max_epochs": args.max_epochs,
        "early_stopping_patience": args.patience,
        "device": str(device),
        "python_version": sys.version.replace("\n", " "),
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "pytorch_version": torch.__version__,
        "pytorch_cuda_version": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": (
            torch.cuda.get_device_name(device) if device.type == "cuda" else None
        ),
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "h5py_version": h5py.__version__,
        "sklearn_version": sklearn.__version__,
        "embedding_file": str(embedding_path),
        "embedding_file_sha256": sha256_file(embedding_path),
        "extraction_run_config": (
            str(extraction_config_path.resolve())
            if extraction_config_path.is_file()
            else None
        ),
        "melp_encoder_weights_sha256": extraction_config.get("weights_sha256"),
        "command": subprocess.list2cmdline([sys.executable, *sys.argv]),
    }
    atomic_write_json(config_path, config)

    print(f"task: {args.task}")
    print(f"embedding_file: {embedding_path}")
    print(f"embedding_file_sha256: {config['embedding_file_sha256']}")
    print(f"device: {device}")
    if device.type == "cuda":
        print(f"gpu: {config['gpu_name']}")

    split_arrays, class_names, data_audit = load_and_validate_embeddings(
        embedding_path, args.task
    )
    config.update(
        {
            "class_names": class_names,
            "num_classes": len(class_names),
            "input_dim": 256,
            "data_audit": data_audit,
            "data_counts": {
                split_name: len(split_arrays[split_name].features)
                for split_name in SPLIT_NAMES
            },
        }
    )
    atomic_write_json(config_path, config)
    print(f"class_names ({len(class_names)}): {class_names}")
    print(f"data_counts: {config['data_counts']}")
    print("official_split_verification: passed")
    print(f"patient_overlap: {data_audit['patient_overlap']}")

    pin_memory = device.type == "cuda"
    train_loader = make_loader(
        split_arrays["train"],
        args.batch_size,
        args.num_workers,
        shuffle=True,
        seed=args.seed,
        pin_memory=pin_memory,
    )
    val_loader = make_loader(
        split_arrays["val"],
        args.batch_size,
        args.num_workers,
        shuffle=False,
        seed=args.seed,
        pin_memory=pin_memory,
    )
    test_loader = make_loader(
        split_arrays["test"],
        args.batch_size,
        args.num_workers,
        shuffle=False,
        seed=args.seed,
        pin_memory=pin_memory,
    )

    model = LinearProbe(256, len(class_names)).to(device)
    checkpoint_path = run_dir / "best_classifier.pt"
    train_log_path = run_dir / "train_log.csv"
    checkpoint_metadata = {
        "task": args.task,
        "class_names": class_names,
        "input_dim": 256,
        "num_classes": len(class_names),
        "seed": args.seed,
        "embedding_file": str(embedding_path),
        "embedding_file_sha256": config["embedding_file_sha256"],
    }
    training_result = train_linear_probe(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        min_learning_rate=args.min_learning_rate,
        max_epochs=args.max_epochs,
        patience=args.patience,
        checkpoint_path=checkpoint_path,
        train_log_path=train_log_path,
        checkpoint_metadata=checkpoint_metadata,
    )
    config["training_result"] = training_result
    atomic_write_json(config_path, config)

    checkpoint = torch.load(
        checkpoint_path, map_location=device, weights_only=False
    )
    if checkpoint["class_names"] != class_names:
        raise ValueError("Best checkpoint class_names do not match current HDF5.")
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    criterion = nn.BCEWithLogitsLoss()

    val_loss, val_labels, val_probabilities = evaluate_loader(
        model, val_loader, criterion, device
    )
    val_auroc, val_auprc = threshold_free_metrics(
        val_labels, val_probabilities
    )
    thresholds, validation_f1 = find_validation_thresholds(
        val_labels, val_probabilities
    )
    threshold_frame = pd.DataFrame(
        {
            "class_name": class_names,
            "threshold": thresholds,
            "validation_F1": validation_f1,
        }
    )
    threshold_path = run_dir / "validation_thresholds.csv"
    threshold_frame.to_csv(threshold_path, index=False)
    print(f"best_epoch: {training_result['best_epoch']}")
    print(f"best_validation_AUROC_macro: {val_auroc:.6f}")
    print(f"best_validation_AUPRC_macro: {val_auprc:.6f}")
    print(f"validation_thresholds: {thresholds.tolist()}")

    # The test loader is evaluated exactly once, after checkpoint and threshold
    # choices have been fixed using validation data.
    test_loss, test_labels, test_probabilities = evaluate_loader(
        model, test_loader, criterion, device
    )
    config["test_evaluation_count"] = 1
    per_class, summary, test_predictions = compute_test_results(
        test_labels,
        test_probabilities,
        thresholds,
        class_names,
    )
    per_class_path = run_dir / "per_class_results.csv"
    per_class.to_csv(per_class_path, index=False)

    summary_row = {"task": args.task, **summary}
    run_summary_path = run_dir / "summary_results.csv"
    pd.DataFrame([summary_row], columns=SUMMARY_COLUMNS).to_csv(
        run_summary_path, index=False
    )
    root_summary_path = update_root_summary(args.output_root.resolve(), summary_row)
    predictions_path = run_dir / "test_predictions.npz"
    np.savez_compressed(
        predictions_path,
        ecg_id=split_arrays["test"].ecg_id,
        patient_id=split_arrays["test"].patient_id,
        filename_hr=split_arrays["test"].filename_hr,
        class_names=np.asarray(class_names),
        labels=test_labels.astype(np.float32, copy=False),
        probabilities=test_probabilities.astype(np.float32, copy=False),
        predictions=test_predictions.astype(np.uint8, copy=False),
        validation_thresholds=thresholds.astype(np.float64, copy=False),
    )

    config.update(
        {
            "status": "completed",
            "finished_at": datetime.now()
            .astimezone()
            .isoformat(timespec="seconds"),
            "elapsed_seconds": time.perf_counter() - start_time,
            "best_epoch": training_result["best_epoch"],
            "best_validation_loss": val_loss,
            "best_validation_AUROC_macro": val_auroc,
            "best_validation_AUPRC_macro": val_auprc,
            "validation_thresholds": thresholds.tolist(),
            "test_loss": test_loss,
            "test_metrics": summary,
            "output_files": {
                "best_classifier": str(checkpoint_path.resolve()),
                "train_log": str(train_log_path.resolve()),
                "validation_thresholds": str(threshold_path.resolve()),
                "per_class_results": str(per_class_path.resolve()),
                "summary_results": str(run_summary_path.resolve()),
                "root_summary_results": str(root_summary_path.resolve()),
                "test_predictions": str(predictions_path.resolve()),
            },
        }
    )
    atomic_write_json(config_path, config)

    print(f"test_loss: {test_loss:.6f}")
    print(f"test_AUROC_macro: {summary['AUROC_macro']:.6f}")
    print(f"test_AUPRC_macro: {summary['AUPRC_macro']:.6f}")
    print(f"test_F1_macro: {summary['F1_macro']:.6f}")
    print(f"test_Accuracy_macro: {summary['Accuracy_macro']:.6f}")
    print(f"run_output: {run_dir}")
    return config


def main() -> None:
    args = parse_args()
    if Path(sys.prefix).name.lower() != "melp_fusion":
        raise RuntimeError(
            "Use the melp_fusion interpreter. "
            f"Current interpreter is: {sys.executable}"
        )
    args.output_root = args.output_root.resolve()
    run_name = args.run_name or f"seed_{args.seed}"
    run_dir = args.output_root / args.task / run_name
    if run_dir.exists() and any(run_dir.iterdir()):
        raise FileExistsError(
            f"Run output already exists: {run_dir}. "
            "Choose a different --run-name; existing results are not overwritten."
        )
    run_dir.mkdir(parents=True, exist_ok=True)
    config_path = run_dir / "config.json"
    console_path = run_dir / "console.log"

    original_stdout = sys.stdout
    original_stderr = sys.stderr
    with console_path.open("w", encoding="utf-8") as console_stream:
        sys.stdout = Tee(original_stdout, console_stream)
        sys.stderr = Tee(original_stderr, console_stream)
        try:
            print(
                "command: "
                + subprocess.list2cmdline([sys.executable, *sys.argv])
            )
            run_experiment(args, run_dir, config_path)
        except Exception as error:
            print(traceback.format_exc())
            if config_path.is_file():
                config = json.loads(config_path.read_text(encoding="utf-8"))
                config.update(
                    {
                        "status": "failed",
                        "failed_at": datetime.now()
                        .astimezone()
                        .isoformat(timespec="seconds"),
                        "error": f"{type(error).__name__}: {error}",
                    }
                )
                atomic_write_json(config_path, config)
            raise
        finally:
            sys.stdout = original_stdout
            sys.stderr = original_stderr


if __name__ == "__main__":
    main()
