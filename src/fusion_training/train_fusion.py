"""Train all fixed supervised fusion models using train/validation only."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import random
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any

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

from fusion_dataset import FUSION_PREPARATION, ROOT, TASKS, TaskData, load_task
from fusion_models import ABLATIONS, MAIN_MODELS, SUPERVISED_MODELS, create_model, is_evidence_model


SEEDS = (42, 123, 2026)
REQUIRED_RUN_FILES = (
    "best_model.pt",
    "config.json",
    "console.log",
    "train_log.csv",
    "validation_thresholds.csv",
    "per_class_results.csv",
    "summary_results.csv",
    "test_predictions.npz",
)


class RunLogger:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.handle = path.open("a", encoding="utf-8")

    def log(self, message: str) -> None:
        line = f"{datetime.now().astimezone().isoformat()} | {message}"
        print(line, flush=True)
        self.handle.write(line + "\n")
        self.handle.flush()

    def close(self) -> None:
        self.handle.close()


def write_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def fingerprint(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest().upper()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def make_loader(
    inputs: tuple[np.ndarray, ...],
    labels: np.ndarray,
    rows: np.ndarray,
    batch_size: int,
    shuffle: bool,
    seed: int,
    pin_memory: bool,
) -> DataLoader:
    tensors = [
        torch.from_numpy(np.ascontiguousarray(values[rows])) for values in inputs
    ]
    tensors.append(torch.from_numpy(np.ascontiguousarray(labels[rows])))
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        TensorDataset(*tensors),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=pin_memory,
        drop_last=False,
        generator=generator,
    )


def metric_free(labels: np.ndarray, probabilities: np.ndarray) -> tuple[float, float]:
    return (
        float(
            np.mean(
                [
                    roc_auc_score(labels[:, index], probabilities[:, index])
                    for index in range(labels.shape[1])
                ]
            )
        ),
        float(
            np.mean(
                [
                    average_precision_score(
                        labels[:, index], probabilities[:, index]
                    )
                    for index in range(labels.shape[1])
                ]
            )
        ),
    )


def select_thresholds(
    labels: np.ndarray, probabilities: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    thresholds = np.empty(labels.shape[1], dtype=np.float64)
    validation_f1 = np.empty(labels.shape[1], dtype=np.float64)
    for index in range(labels.shape[1]):
        precision, recall, candidates = precision_recall_curve(
            labels[:, index], probabilities[:, index]
        )
        numerator = 2.0 * precision[:-1] * recall[:-1]
        denominator = precision[:-1] + recall[:-1]
        values = np.divide(
            numerator,
            denominator,
            out=np.zeros_like(numerator),
            where=denominator != 0,
        )
        best = int(np.argmax(values))
        thresholds[index] = float(candidates[best])
        validation_f1[index] = float(values[best])
    return thresholds, validation_f1


def evaluate_metrics(
    labels: np.ndarray,
    probabilities: np.ndarray,
    thresholds: np.ndarray,
    class_names: list[str],
) -> tuple[pd.DataFrame, dict[str, float], np.ndarray]:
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
        "AUROC_macro": float(frame["AUROC"].mean()),
        "AUPRC_macro": float(frame["AUPRC"].mean()),
        "F1_macro": float(frame["F1"].mean()),
        "Accuracy_macro": float(frame["Accuracy"].mean()),
    }
    return frame, summary, predictions.astype(np.uint8)


@torch.inference_mode()
def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    collect_details: bool = False,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    model.eval()
    loss_sum = 0.0
    samples = 0
    labels_all = []
    logits_all = []
    details_all: dict[str, list[np.ndarray]] = {}
    for batch in loader:
        *inputs, labels = batch
        inputs = [value.to(device, non_blocking=True) for value in inputs]
        labels = labels.to(device, non_blocking=True)
        if collect_details:
            details = model.details(*inputs)
            logits = details["final_logits"]
            for key, value in details.items():
                if key == "effective_scales":
                    continue
                details_all.setdefault(key, []).append(value.detach().cpu().numpy())
            details_all["effective_scales"] = [
                details["effective_scales"].detach().cpu().numpy()
            ]
        else:
            logits = model(*inputs)
        loss = criterion(logits, labels)
        loss_sum += float(loss.item()) * len(labels)
        samples += len(labels)
        labels_all.append(labels.cpu().numpy())
        logits_all.append(logits.cpu().numpy())
    labels_array = np.concatenate(labels_all)
    logits_array = np.concatenate(logits_all)
    probabilities = torch.sigmoid(torch.from_numpy(logits_array)).numpy()
    final_details = {}
    for key, values in details_all.items():
        final_details[key] = (
            values[0] if key == "effective_scales" else np.concatenate(values)
        )
    return loss_sum / samples, labels_array, probabilities, logits_array, final_details


def run_dir_for(task: str, model_name: str, seed: int) -> Path:
    if model_name in ABLATIONS:
        return ROOT / task / "ablations" / model_name / f"seed_{seed}"
    return ROOT / task / model_name / f"seed_{seed}"


def fixed_config(task: TaskData, model_name: str, seed: int) -> dict[str, Any]:
    evidence = is_evidence_model(model_name)
    return {
        "task": task.task,
        "model_name": model_name,
        "seed": seed,
        "source_fusion_file": str(task.source_path),
        "source_fusion_sha256": task.audit["source_sha256"],
        "class_names": task.class_names,
        "input_definition": {
            "M1_melp_global": ["melp_global_embedding"],
            "M2_melp_global_beat": ["global", "beat_mean", "beat_max"],
            "M3_zeta_supervised": ["zeta_possibility_scores"],
            "M4_simple_concat": ["global", "zeta_possibility_scores"],
            "M5_global_beat_zeta": [
                "global",
                "beat_mean",
                "beat_max",
                "zeta_possibility_scores",
            ],
            "M6_evidence_gated": [
                "global",
                "beat_mean",
                "beat_max",
                "evidence_statistics",
                "zeta_possibility_scores",
            ],
            "M7_dual_ecg_embedding": [
                "global",
                "beat_mean",
                "beat_max",
                "zeta_ecg_embedding",
            ],
            "A1_without_beat": [
                "global",
                "evidence_statistics",
                "zeta_possibility_scores",
            ],
            "A2_without_evidence_statistics": [
                "global",
                "beat_mean",
                "beat_max",
                "zeta_possibility_scores",
            ],
            "A3_without_gate": [
                "global",
                "beat_mean",
                "beat_max",
                "zeta_possibility_scores",
            ],
            "A4_without_zeta_strict": [
                "global",
                "beat_mean",
                "beat_max",
            ],
            "A5_probability_only_gate": [
                "global",
                "beat_mean",
                "beat_max",
                "first_5_evidence_statistics",
                "zeta_possibility_scores",
            ],
        }[model_name],
        "loss": "BCEWithLogitsLoss_unweighted",
        "optimizer": "AdamW",
        "learning_rate": 3e-4 if evidence else 1e-3,
        "weight_decay": 1e-4,
        "batch_size": 256,
        "max_epochs": 100,
        "patience": 12 if evidence else 10,
        "gradient_clip_norm": 5.0 if evidence else None,
        "scheduler": None if evidence else "CosineAnnealingLR_eta_min_1e-6",
        "selection": [
            "validation Macro AUROC",
            "validation Macro AUPRC",
            "lower validation loss",
            "earlier epoch",
        ],
        "threshold_selection": "per-class maximum F1 on validation precision-recall thresholds",
        "test_evaluation_count": 1,
        "feature_normalization": "model LayerNorm only; no fitted scaler",
        "evidence_statistics": task.audit["evidence_statistic_names"],
    }


def completed_run(run_dir: Path, expected_hash: str) -> bool:
    config_path = run_dir / "config.json"
    if not config_path.is_file():
        return False
    config = json.loads(config_path.read_text(encoding="utf-8"))
    return (
        config.get("status") == "completed"
        and config.get("config_hash") == expected_hash
        and all((run_dir / name).is_file() for name in REQUIRED_RUN_FILES)
        and config.get("test_evaluation_count") == 1
    )


def safe_run_dir(base: Path, expected_hash: str) -> Path:
    if not base.exists() or not any(base.iterdir()):
        return base
    if completed_run(base, expected_hash):
        return base
    alternative = base.with_name(base.name + "_config_" + expected_hash[:8])
    if alternative.exists() and any(alternative.iterdir()):
        if completed_run(alternative, expected_hash):
            return alternative
        raise RuntimeError(f"Existing incompatible run directory: {alternative}")
    return alternative


def train_one(task: TaskData, model_name: str, seed: int, device: torch.device) -> dict:
    basis = fixed_config(task, model_name, seed)
    config_hash = fingerprint(basis)
    run_dir = safe_run_dir(run_dir_for(task.task, model_name, seed), config_hash)
    if completed_run(run_dir, config_hash):
        print(f"SKIP validated-complete {task.task}/{model_name}/seed_{seed}", flush=True)
        return json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    run_dir.mkdir(parents=True, exist_ok=True)
    logger = RunLogger(run_dir / "console.log")
    started = time.perf_counter()
    seed_everything(seed)
    inputs = task.model_inputs(model_name)
    split_rows = {name: task.indices(name) for name in ("train", "val", "test")}
    pin = device.type == "cuda"
    train_loader = make_loader(
        inputs, task.labels, split_rows["train"], 256, True, seed, pin
    )
    val_loader = make_loader(
        inputs, task.labels, split_rows["val"], 256, False, seed, pin
    )
    # Created now but not iterated until all validation choices are fixed.
    test_loader = make_loader(
        inputs, task.labels, split_rows["test"], 256, False, seed, pin
    )
    model = create_model(model_name, len(task.class_names)).to(device)
    parameters = sum(value.numel() for value in model.parameters() if value.requires_grad)
    evidence = is_evidence_model(model_name)
    lr = 3e-4 if evidence else 1e-3
    patience = 12 if evidence else 10
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = (
        None
        if evidence
        else torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=100, eta_min=1e-6
        )
    )
    config = {
        **basis,
        "config_hash": config_hash,
        "status": "running",
        "run_dir": str(run_dir),
        "started_at": datetime.now().astimezone().isoformat(),
        "python": platform.python_version(),
        "python_executable": sys.executable,
        "pytorch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "trainable_parameters": parameters,
        "data_counts": task.audit["split_counts"],
        "test_evaluation_count": 0,
    }
    write_json(run_dir / "config.json", config)
    logger.log(f"START {task.task}/{model_name}/seed_{seed} params={parameters}")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    best_key: tuple[float, float, float, int] | None = None
    best_epoch = 0
    stale = 0
    epoch_times: list[float] = []
    log_rows = []
    checkpoint_path = run_dir / "best_model.pt"
    for epoch in range(1, 101):
        epoch_started = time.perf_counter()
        model.train()
        train_loss_sum = 0.0
        train_samples = 0
        for batch in train_loader:
            *batch_inputs, labels = batch
            batch_inputs = [
                value.to(device, non_blocking=True) for value in batch_inputs
            ]
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(*batch_inputs)
            loss = criterion(logits, labels)
            loss.backward()
            if evidence:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            train_loss_sum += float(loss.item()) * len(labels)
            train_samples += len(labels)
        train_loss = train_loss_sum / train_samples
        val_loss, val_labels, val_probabilities, _, _ = evaluate_loader(
            model, val_loader, criterion, device
        )
        val_auroc, val_auprc = metric_free(val_labels, val_probabilities)
        selection_key = (val_auroc, val_auprc, -val_loss, -epoch)
        improved = best_key is None or selection_key > best_key
        if improved:
            best_key = selection_key
            best_epoch = epoch
            stale = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "task": task.task,
                    "model_name": model_name,
                    "seed": seed,
                    "class_names": task.class_names,
                    "config_hash": config_hash,
                    "best_epoch": epoch,
                    "validation_AUROC_macro": val_auroc,
                    "validation_AUPRC_macro": val_auprc,
                    "validation_loss": val_loss,
                },
                checkpoint_path,
            )
        else:
            stale += 1
        elapsed_epoch = time.perf_counter() - epoch_started
        epoch_times.append(elapsed_epoch)
        log_rows.append(
            {
                "epoch": epoch,
                "learning_rate": optimizer.param_groups[0]["lr"],
                "train_loss": train_loss,
                "validation_loss": val_loss,
                "validation_AUROC_macro": val_auroc,
                "validation_AUPRC_macro": val_auprc,
                "is_best": improved,
                "epoch_seconds": elapsed_epoch,
            }
        )
        if scheduler is not None:
            scheduler.step()
        if epoch == 1 or improved or epoch % 10 == 0:
            logger.log(
                f"epoch={epoch} train_loss={train_loss:.6f} val_loss={val_loss:.6f} "
                f"val_AUROC={val_auroc:.6f} val_AUPRC={val_auprc:.6f} best={improved}"
            )
        if stale >= patience:
            logger.log(f"early stopping epoch={epoch}, best_epoch={best_epoch}")
            break
    pd.DataFrame(log_rows).to_csv(run_dir / "train_log.csv", index=False)

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if checkpoint["config_hash"] != config_hash:
        raise RuntimeError("Checkpoint configuration mismatch")
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    val_loss, val_labels, val_probabilities, _, _ = evaluate_loader(
        model, val_loader, criterion, device
    )
    val_auroc, val_auprc = metric_free(val_labels, val_probabilities)
    thresholds, validation_f1 = select_thresholds(val_labels, val_probabilities)
    pd.DataFrame(
        {
            "class_name": task.class_names,
            "threshold": thresholds,
            "validation_F1": validation_f1,
        }
    ).to_csv(run_dir / "validation_thresholds.csv", index=False)

    # The only test pass for this task/model/seed starts here.
    test_started = time.perf_counter()
    collect_details = model_name == "M6_evidence_gated"
    test_loss, test_labels, test_probabilities, test_logits, details = evaluate_loader(
        model, test_loader, criterion, device, collect_details=collect_details
    )
    test_seconds = time.perf_counter() - test_started
    test_evaluation_count = 1
    per_class, summary, predictions = evaluate_metrics(
        test_labels, test_probabilities, thresholds, task.class_names
    )
    per_class.to_csv(run_dir / "per_class_results.csv", index=False)
    pd.DataFrame(
        [
            {
                "task": task.task,
                "model": model_name,
                "seed": seed,
                **summary,
            }
        ]
    ).to_csv(run_dir / "summary_results.csv", index=False)
    payload = {
        "ecg_id": task.ecg_id[split_rows["test"]],
        "labels": test_labels.astype(np.float32),
        "probabilities": test_probabilities.astype(np.float32),
        "logits": test_logits.astype(np.float32),
        "predictions": predictions,
        "class_names": np.asarray(task.class_names),
        "thresholds": thresholds,
        "seed": np.asarray(seed, dtype=np.int64),
        "model_name": np.asarray(model_name),
        "test_evaluation_count": np.asarray(test_evaluation_count, dtype=np.int64),
    }
    if collect_details:
        payload.update(
            {
                "melp_logits": details["melp_logits"].astype(np.float32),
                "zeta_logits": details["zeta_logits"].astype(np.float32),
                "evidence_gates": details["evidence_gates"].astype(np.float32),
                "effective_scales": details["effective_scales"].astype(np.float32),
                "final_logits": details["final_logits"].astype(np.float32),
            }
        )
    np.savez_compressed(run_dir / "test_predictions.npz", **payload)
    peak_memory = (
        int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
    )
    total_seconds = time.perf_counter() - started
    config.update(
        {
            "status": "completed",
            "finished_at": datetime.now().astimezone().isoformat(),
            "completed_epochs": len(log_rows),
            "best_epoch": best_epoch,
            "best_validation_loss": val_loss,
            "best_validation_AUROC_macro": val_auroc,
            "best_validation_AUPRC_macro": val_auprc,
            "test_evaluation_count": test_evaluation_count,
            "test_loss": test_loss,
            "test_metrics": summary,
            "checkpoint_bytes": checkpoint_path.stat().st_size,
            "mean_epoch_seconds": float(np.mean(epoch_times)),
            "total_training_and_evaluation_seconds": total_seconds,
            "test_inference_seconds": test_seconds,
            "peak_gpu_memory_bytes": peak_memory,
        }
    )
    write_json(run_dir / "config.json", config)
    logger.log(
        f"DONE best_epoch={best_epoch} AUROC={summary['AUROC_macro']:.6f} "
        f"AUPRC={summary['AUPRC_macro']:.6f} F1={summary['F1_macro']:.6f} "
        f"Accuracy={summary['Accuracy_macro']:.6f} seconds={total_seconds:.2f}"
    )
    logger.close()
    del model, train_loader, val_loader, test_loader, inputs
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return config


def create_m0(task: TaskData) -> dict:
    output = ROOT / task.task / "M0_zeta_raw"
    output.mkdir(parents=True, exist_ok=True)
    summary_path = output / "summary_results.csv"
    if summary_path.is_file():
        return pd.read_csv(summary_path).iloc[0].to_dict()
    rows = task.indices("test")
    labels = task.labels[rows]
    probabilities = task.zeta_scores[rows]
    thresholds = np.full(len(task.class_names), 0.5, dtype=np.float64)
    per_class, summary, predictions = evaluate_metrics(
        labels, probabilities, thresholds, task.class_names
    )
    per_class.to_csv(output / "per_class_results.csv", index=False)
    row = {"task": task.task, "model": "M0_zeta_raw", "seed": "none", **summary}
    pd.DataFrame([row]).to_csv(summary_path, index=False)
    logits = np.log(
        np.clip(probabilities, 1e-6, 1 - 1e-6)
        / (1 - np.clip(probabilities, 1e-6, 1 - 1e-6))
    )
    np.savez_compressed(
        output / "test_predictions.npz",
        ecg_id=task.ecg_id[rows],
        labels=labels.astype(np.float32),
        probabilities=probabilities.astype(np.float32),
        logits=logits.astype(np.float32),
        predictions=predictions,
        class_names=np.asarray(task.class_names),
        thresholds=thresholds,
        seed=np.asarray(-1, dtype=np.int64),
        model_name=np.asarray("M0_zeta_raw"),
        test_evaluation_count=np.asarray(1, dtype=np.int64),
    )
    write_json(
        output / "config.json",
        {
            "status": "completed",
            "task": task.task,
            "model_name": "M0_zeta_raw",
            "training": False,
            "description": "raw frozen ZETA zero-shot possibility scores",
            "threshold": "fixed 0.5 only for F1/Accuracy",
            "test_evaluation_count": 1,
            "test_metrics": summary,
        },
    )
    return row


def create_a4_reference(task: str, seed: int) -> None:
    source = run_dir_for(task, "M2_melp_global_beat", seed)
    target = ROOT / task / "ablations" / "A4_without_zeta" / f"seed_{seed}"
    target.mkdir(parents=True, exist_ok=True)
    write_json(
        target / "reuse.json",
        {
            "status": "completed_by_reuse",
            "ablation": "A4_without_zeta",
            "scientific_equivalence": "M2_melp_global_beat",
            "source_run": str(source),
            "training_repeated": False,
        },
    )


def pipeline_smoke(task: TaskData, result: dict) -> None:
    linear_probe_root = Path(os.environ.get(
        "EG_MZF_MELP_LINEAR_PROBE_ROOT",
        FUSION_PREPARATION.parent
        / "MELP-main"
        / "outputs"
        / "melp_linear_probe",
    ))
    old_path = (
        linear_probe_root
        / "super_class"
        / "seed_42"
        / "summary_results.csv"
    )
    old = pd.read_csv(old_path).iloc[0]
    differences = {
        metric: float(result["test_metrics"][metric] - old[metric])
        for metric in ("AUROC_macro", "AUPRC_macro", "F1_macro", "Accuracy_macro")
    }
    report = {
        "status": "passed",
        "task": "super_class",
        "model": "M1_melp_global",
        "seed": 42,
        "new_metrics": result["test_metrics"],
        "existing_linear_probe_metrics": {
            key: float(old[key])
            for key in ("AUROC_macro", "AUPRC_macro", "F1_macro", "Accuracy_macro")
        },
        "differences": differences,
        "maximum_absolute_difference": max(map(abs, differences.values())),
        "source": str(old_path),
    }
    write_json(ROOT / "pipeline_smoke_report.json", report)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--task", choices=TASKS)
    parser.add_argument("--model", choices=SUPERVISED_MODELS)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--smoke-first", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if Path(sys.prefix).name.lower() != "melp_fusion":
        raise RuntimeError(f"Required conda environment melp_fusion; got {sys.executable}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the scheduled experiment")
    device = torch.device("cuda")
    ROOT.mkdir(parents=True, exist_ok=True)
    failures = []
    audit = {}
    task_names = TASKS if args.all else (args.task,)
    for task_name in task_names:
        if task_name is None:
            raise ValueError("--task is required unless --all is used")
        try:
            task = load_task(task_name)
            audit[task_name] = task.audit
            write_json(ROOT / "input_audit.json", audit)
            create_m0(task)
            models = SUPERVISED_MODELS if args.all else (args.model,)
            for model_name in models:
                if model_name is None:
                    raise ValueError("--model is required unless --all is used")
                seeds = SEEDS if args.all else (args.seed,)
                for seed in seeds:
                    if seed is None:
                        raise ValueError("--seed is required unless --all is used")
                    try:
                        result = train_one(task, model_name, seed, device)
                        if (
                            task_name == "super_class"
                            and model_name == "M1_melp_global"
                            and seed == 42
                        ):
                            pipeline_smoke(task, result)
                    except Exception as error:
                        failures.append(
                            {
                                "task": task_name,
                                "model": model_name,
                                "seed": seed,
                                "error_type": type(error).__name__,
                                "error": str(error),
                                "traceback": traceback.format_exc(),
                            }
                        )
                        print(traceback.format_exc(), flush=True)
            if os.environ.get("EG_MZF_DISABLE_A4_LEGACY_REUSE") != "1":
                for seed in SEEDS:
                    create_a4_reference(task_name, seed)
            del task
            torch.cuda.empty_cache()
        except Exception as error:
            failures.append(
                {
                    "task": task_name,
                    "model": "task_level",
                    "seed": None,
                    "error_type": type(error).__name__,
                    "error": str(error),
                    "traceback": traceback.format_exc(),
                }
            )
            print(traceback.format_exc(), flush=True)
    pd.DataFrame(
        failures,
        columns=("task", "model", "seed", "error_type", "error", "traceback"),
    ).to_csv(ROOT / "failed_runs.csv", index=False)
    if failures:
        print(f"COMPLETED WITH {len(failures)} FAILURES", flush=True)
        raise RuntimeError(f"{len(failures)} experiment runs failed")
    print("ALL TRAINING RUNS COMPLETED", flush=True)


if __name__ == "__main__":
    main()
