"""Train EG-MZF v2 and its fixed ablations using train/validation only."""

from __future__ import annotations

import argparse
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
from torch.utils.data import DataLoader, TensorDataset

HERE = Path(__file__).resolve().parent
V1_ROOT = HERE.parent / "fusion_training"
if str(V1_ROOT) not in sys.path:
    sys.path.insert(0, str(V1_ROOT))

from train_fusion import (  # noqa: E402
    evaluate_metrics,
    metric_free,
    select_thresholds,
)

from fusion_dataset_v2 import TASKS, TaskDataV2, load_task_v2  # noqa: E402
from fusion_models_v2 import V2_ABLATIONS, V2_MODELS, EGMZFV2, create_v2_model  # noqa: E402


SEEDS = (42, 123, 2026)
ROOT = Path(
    os.environ.get(
        "EG_MZF_V2_TRAINING_ROOT",
        HERE.parents[1] / "outputs" / "fusion_training_v2",
    )
)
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
    task: TaskDataV2,
    rows: np.ndarray,
    batch_size: int,
    shuffle: bool,
    seed: int,
    pin_memory: bool,
) -> DataLoader:
    tensors = [
        torch.from_numpy(np.ascontiguousarray(values[rows]))
        for values in task.model_inputs()
    ]
    tensors.append(torch.from_numpy(np.ascontiguousarray(task.labels[rows])))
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


def loss_components(
    model: EGMZFV2,
    details: dict[str, torch.Tensor],
    labels: torch.Tensor,
    scores: torch.Tensor,
    classification_criterion: nn.Module,
    probability_criterion: nn.Module,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    classification = classification_criterion(details["final_logits"], labels)
    if model.use_zeta:
        evidence = classification_criterion(details["evidence_logits"], labels)
    else:
        evidence = classification.new_zeros(())
    if model.use_gate:
        reliability_target = labels * scores + (1.0 - labels) * (1.0 - scores)
        gate = probability_criterion(details["reliability"], reliability_target)
    else:
        gate = classification.new_zeros(())
    total = classification + 0.2 * evidence + 0.1 * gate
    return total, classification, evidence, gate


@torch.inference_mode()
def evaluate_loader(
    model: EGMZFV2,
    loader: DataLoader,
    device: torch.device,
    collect_details: bool = False,
) -> dict[str, Any]:
    model.eval()
    classification_criterion = nn.BCEWithLogitsLoss()
    probability_criterion = nn.BCELoss()
    sums = {"total": 0.0, "classification": 0.0, "evidence": 0.0, "gate": 0.0}
    samples = 0
    labels_all: list[np.ndarray] = []
    logits_all: list[np.ndarray] = []
    collected: dict[str, list[np.ndarray]] = {}
    detail_keys = ("reliability", "beat_attention", "evidence_attention")
    for batch in loader:
        global_embedding, beats, evidence_pairs, scores, labels = [
            value.to(device, non_blocking=True) for value in batch
        ]
        details = model.details(global_embedding, beats, evidence_pairs, scores)
        losses = loss_components(
            model,
            details,
            labels,
            scores,
            classification_criterion,
            probability_criterion,
        )
        for name, loss in zip(sums, losses):
            sums[name] += float(loss.item()) * len(labels)
        samples += len(labels)
        labels_all.append(labels.cpu().numpy())
        logits_all.append(details["final_logits"].cpu().numpy())
        if collect_details:
            for key in detail_keys:
                collected.setdefault(key, []).append(details[key].cpu().numpy())
    labels_array = np.concatenate(labels_all)
    logits_array = np.concatenate(logits_all)
    probabilities = torch.sigmoid(torch.from_numpy(logits_array)).numpy()
    return {
        "losses": {key: value / samples for key, value in sums.items()},
        "labels": labels_array,
        "logits": logits_array,
        "probabilities": probabilities,
        "details": {
            key: np.concatenate(values).astype(np.float32)
            for key, values in collected.items()
        },
    }


def fixed_config(task: TaskDataV2, model_name: str, seed: int) -> dict[str, Any]:
    return {
        "experiment": "EG-MZF_v2_ablation",
        "task": task.task,
        "model_name": model_name,
        "seed": seed,
        "source_fusion_file": str(task.source_path.resolve()),
        "source_fusion_sha256": task.audit["source_sha256"],
        "class_names": task.class_names,
        "input_definition": [
            "melp_global_embedding",
            "melp_beat_embedding_14x256",
            "zeta_raw_positive_similarity",
            "zeta_raw_negative_similarity",
            "zeta_similarity_margin",
            "zeta_pairwise_positive_probability",
            "zeta_possibility_score",
            "zeta_evidence_mask",
        ],
        "architecture": {
            "hidden_dimension": 128,
            "classwise_beat_attention": model_name
            != "V2_without_classwise_beat",
            "pair_level_evidence_attention": model_name
            in (
                "V2_full",
                "V2_without_classwise_beat",
                "V2_without_reliability_gate",
            ),
            "zeta_score_only": model_name == "V2_zeta_score_only",
            "reliability_gate": model_name
            in (
                "V2_full",
                "V2_without_classwise_beat",
                "V2_zeta_score_only",
            ),
            "zeta_evidence": model_name != "V2_without_zeta_evidence",
            "fusion": "[ecg, q*evidence, ecg*(q*evidence)]",
        },
        "loss": {
            "classification": "BCEWithLogitsLoss_unweighted",
            "evidence_auxiliary": "0.2 * BCEWithLogitsLoss",
            "reliability_auxiliary": "0.1 * BCE(q, y*s+(1-y)*(1-s))",
        },
        "optimizer": "AdamW",
        "learning_rate": 3e-4,
        "weight_decay": 1e-4,
        "batch_size": 256,
        "max_epochs": 100,
        "patience": 12,
        "gradient_clip_norm": 5.0,
        "scheduler": None,
        "selection": [
            "validation Macro AUROC",
            "validation Macro AUPRC",
            "lower validation total loss",
            "earlier epoch",
        ],
        "threshold_selection": (
            "per-class maximum F1 on validation precision-recall thresholds"
        ),
        "test_evaluation_count": 1,
        "test_not_used_for_development_or_selection": True,
    }


def run_dir_for(task: str, model_name: str, seed: int) -> Path:
    if model_name in V2_ABLATIONS:
        return ROOT / task / "ablations" / model_name / f"seed_{seed}"
    return ROOT / task / model_name / f"seed_{seed}"


def completed_run(path: Path, config_hash: str) -> bool:
    config_path = path / "config.json"
    if not config_path.is_file():
        return False
    config = json.loads(config_path.read_text(encoding="utf-8"))
    return (
        config.get("status") == "completed"
        and config.get("config_hash") == config_hash
        and config.get("test_evaluation_count") == 1
        and all((path / name).is_file() for name in REQUIRED_RUN_FILES)
    )


def safe_run_dir(base: Path, config_hash: str) -> Path:
    if not base.exists() or not any(base.iterdir()):
        return base
    if completed_run(base, config_hash):
        return base
    alternative = base.with_name(base.name + "_config_" + config_hash[:8])
    if alternative.exists() and any(alternative.iterdir()):
        if completed_run(alternative, config_hash):
            return alternative
        raise RuntimeError(f"Existing incompatible run directory: {alternative}")
    return alternative


def train_one(
    task: TaskDataV2,
    model_name: str,
    seed: int,
    device: torch.device,
    validation_only: bool = False,
) -> dict[str, Any]:
    basis = fixed_config(task, model_name, seed)
    if validation_only:
        basis["development_validation_only"] = True
    config_hash = fingerprint(basis)
    base = run_dir_for(task.task, model_name, seed)
    if validation_only:
        base = ROOT / "development_validation_only" / task.task / model_name / f"seed_{seed}"
    run_dir = safe_run_dir(base, config_hash)
    if not validation_only and completed_run(run_dir, config_hash):
        print(f"SKIP validated-complete {task.task}/{model_name}/seed_{seed}")
        return json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    run_dir.mkdir(parents=True, exist_ok=True)
    logger = RunLogger(run_dir / "console.log")
    started = time.perf_counter()
    seed_everything(seed)
    rows = {split: task.indices(split) for split in ("train", "val", "test")}
    pin = device.type == "cuda"
    train_loader = make_loader(task, rows["train"], 256, True, seed, pin)
    val_loader = make_loader(task, rows["val"], 256, False, seed, pin)
    test_loader = None
    if not validation_only:
        test_loader = make_loader(task, rows["test"], 256, False, seed, pin)

    model = create_v2_model(
        model_name,
        len(task.class_names),
        torch.from_numpy(task.evidence_mask),
    ).to(device)
    parameters = sum(value.numel() for value in model.parameters() if value.requires_grad)
    classification_criterion = nn.BCEWithLogitsLoss()
    probability_criterion = nn.BCELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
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
        "sklearn": sklearn.__version__,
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
    rows_log: list[dict[str, Any]] = []
    epoch_times: list[float] = []
    checkpoint_path = run_dir / "best_model.pt"
    for epoch in range(1, 101):
        epoch_started = time.perf_counter()
        model.train()
        loss_sums = {"total": 0.0, "classification": 0.0, "evidence": 0.0, "gate": 0.0}
        samples = 0
        for batch in train_loader:
            global_embedding, beats, evidence_pairs, scores, labels = [
                value.to(device, non_blocking=True) for value in batch
            ]
            optimizer.zero_grad(set_to_none=True)
            details = model.details(global_embedding, beats, evidence_pairs, scores)
            losses = loss_components(
                model,
                details,
                labels,
                scores,
                classification_criterion,
                probability_criterion,
            )
            losses[0].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            for name, loss in zip(loss_sums, losses):
                loss_sums[name] += float(loss.item()) * len(labels)
            samples += len(labels)
        train_losses = {key: value / samples for key, value in loss_sums.items()}
        validation = evaluate_loader(model, val_loader, device)
        val_auroc, val_auprc = metric_free(
            validation["labels"], validation["probabilities"]
        )
        selection_key = (
            val_auroc,
            val_auprc,
            -validation["losses"]["total"],
            -epoch,
        )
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
                    "validation_total_loss": validation["losses"]["total"],
                },
                checkpoint_path,
            )
        else:
            stale += 1
        elapsed = time.perf_counter() - epoch_started
        epoch_times.append(elapsed)
        rows_log.append(
            {
                "epoch": epoch,
                "learning_rate": optimizer.param_groups[0]["lr"],
                **{f"train_{key}_loss": value for key, value in train_losses.items()},
                **{
                    f"validation_{key}_loss": value
                    for key, value in validation["losses"].items()
                },
                "validation_AUROC_macro": val_auroc,
                "validation_AUPRC_macro": val_auprc,
                "is_best": improved,
                "epoch_seconds": elapsed,
            }
        )
        if epoch == 1 or improved or epoch % 10 == 0:
            logger.log(
                f"epoch={epoch} train_total={train_losses['total']:.6f} "
                f"val_total={validation['losses']['total']:.6f} "
                f"val_AUROC={val_auroc:.6f} val_AUPRC={val_auprc:.6f} "
                f"best={improved}"
            )
        if stale >= 12:
            logger.log(f"early stopping epoch={epoch}, best_epoch={best_epoch}")
            break
    pd.DataFrame(rows_log).to_csv(run_dir / "train_log.csv", index=False)

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    validation = evaluate_loader(model, val_loader, device)
    val_auroc, val_auprc = metric_free(
        validation["labels"], validation["probabilities"]
    )
    thresholds, validation_f1 = select_thresholds(
        validation["labels"], validation["probabilities"]
    )
    pd.DataFrame(
        {
            "class_name": task.class_names,
            "threshold": thresholds,
            "validation_F1": validation_f1,
        }
    ).to_csv(run_dir / "validation_thresholds.csv", index=False)

    if validation_only:
        config.update(
            {
                "status": "validation_only_completed",
                "finished_at": datetime.now().astimezone().isoformat(),
                "completed_epochs": len(rows_log),
                "best_epoch": best_epoch,
                "best_validation_AUROC_macro": val_auroc,
                "best_validation_AUPRC_macro": val_auprc,
                "best_validation_total_loss": validation["losses"]["total"],
                "test_evaluation_count": 0,
                "total_training_seconds": time.perf_counter() - started,
            }
        )
        write_json(run_dir / "config.json", config)
        logger.log(
            f"VALIDATION-ONLY DONE best_epoch={best_epoch} "
            f"AUROC={val_auroc:.6f} AUPRC={val_auprc:.6f}; test not read"
        )
        logger.close()
        return config

    if test_loader is None:
        raise RuntimeError("test loader was not constructed")
    test_started = time.perf_counter()
    test = evaluate_loader(model, test_loader, device, collect_details=True)
    test_seconds = time.perf_counter() - test_started
    per_class, summary, predictions = evaluate_metrics(
        test["labels"],
        test["probabilities"],
        thresholds,
        task.class_names,
    )
    per_class.to_csv(run_dir / "per_class_results.csv", index=False)
    pd.DataFrame(
        [{"task": task.task, "model": model_name, "seed": seed, **summary}]
    ).to_csv(run_dir / "summary_results.csv", index=False)
    payload = {
        "ecg_id": task.ecg_id[rows["test"]],
        "labels": test["labels"].astype(np.float32),
        "probabilities": test["probabilities"].astype(np.float32),
        "logits": test["logits"].astype(np.float32),
        "predictions": predictions,
        "class_names": np.asarray(task.class_names),
        "thresholds": thresholds,
        "seed": np.asarray(seed, dtype=np.int64),
        "model_name": np.asarray(model_name),
        "test_evaluation_count": np.asarray(1, dtype=np.int64),
        **test["details"],
    }
    np.savez_compressed(run_dir / "test_predictions.npz", **payload)
    total_seconds = time.perf_counter() - started
    peak_memory = (
        int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
    )
    config.update(
        {
            "status": "completed",
            "finished_at": datetime.now().astimezone().isoformat(),
            "completed_epochs": len(rows_log),
            "best_epoch": best_epoch,
            "best_validation_AUROC_macro": val_auroc,
            "best_validation_AUPRC_macro": val_auprc,
            "best_validation_total_loss": validation["losses"]["total"],
            "test_evaluation_count": 1,
            "test_losses": test["losses"],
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
    return config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True, choices=TASKS)
    parser.add_argument("--model", required=True, choices=V2_MODELS)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--validation-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if Path(sys.prefix).name.lower() != "melp_fusion":
        raise RuntimeError(f"Required conda environment melp_fusion; got {sys.executable}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    ROOT.mkdir(parents=True, exist_ok=True)
    try:
        task = load_task_v2(args.task)
        write_json(ROOT / "input_audit.json", {args.task: task.audit})
        train_one(
            task,
            args.model,
            args.seed,
            torch.device("cuda"),
            validation_only=args.validation_only,
        )
    except Exception:
        failure = {
            "task": args.task,
            "model": args.model,
            "seed": args.seed,
            "error": traceback.format_exc(),
        }
        write_json(
            ROOT / f"failure_{args.task}_{args.model}_seed_{args.seed}.json",
            failure,
        )
        print(failure["error"], flush=True)
        raise


if __name__ == "__main__":
    main()

