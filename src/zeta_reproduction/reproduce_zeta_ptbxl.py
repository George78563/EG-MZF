"""Reproduce ZETA Expert-Reviewed zero-shot inference on PTB-XL WFDB data."""

from __future__ import annotations

import tempfile

import os

import argparse
import csv
import json
import logging
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
import transformers
from sklearn.metrics import roc_auc_score

from zeta_runtime import (
    PAPER_AUC,
    PROJECT_ROOT,
    TASKS,
    TEMPERATURE,
    encode_ecgs,
    encode_texts,
    load_ptbxl_record,
    load_zeta_offline,
    score_class,
    sha256_file,
)


def source_manifest_name(path: Path) -> str:
    """Return a stable label for upstream and release-copied source files."""
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(PROJECT_ROOT.resolve()))
    except ValueError:
        return str(resolved)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument(
        "--checkpoint", type=Path, default=PROJECT_ROOT / "checkpoints" / "best.pt"
    )
    parser.add_argument(
        "--ptbxl-root", type=Path, default=PROJECT_ROOT.parent / "ptbxl"
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "zeta_reproduction",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--text-batch-size", type=int, default=32)
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--repeatability-check", action="store_true")
    return parser.parse_args()


def configure_logging(path: Path) -> logging.Logger:
    logger = logging.getLogger("zeta_reproduction")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(formatter)
    file_handler = logging.FileHandler(path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(console)
    logger.addHandler(file_handler)
    return logger


def create_outputs(
    predictions_path: Path,
    evidence_path: Path,
    frame: pd.DataFrame,
    class_names: list[str],
    observations: dict,
) -> tuple[h5py.File, h5py.File]:
    string_dtype = h5py.string_dtype("utf-8")
    count = len(frame)
    predictions = h5py.File(predictions_path, "x")
    predictions.create_dataset("ecg_id", data=frame["ecg_id"].to_numpy())
    if "patient_id" in frame:
        predictions.create_dataset(
            "patient_id", data=frame["patient_id"].to_numpy()
        )
    predictions.create_dataset(
        "filename_hr",
        data=frame["filename_hr"].astype(str).to_numpy(dtype=object),
        dtype=string_dtype,
    )
    predictions.create_dataset(
        "labels", data=frame.iloc[:, 6:].to_numpy(dtype=np.int8)
    )
    predictions.create_dataset(
        "class_names",
        data=np.asarray(class_names, dtype=object),
        dtype=string_dtype,
    )
    predictions.create_dataset(
        "possibility_scores",
        shape=(count, len(class_names)),
        dtype=np.float32,
        fillvalue=np.nan,
    )
    predictions.create_dataset(
        "completed", shape=(count,), dtype=np.bool_, fillvalue=False
    )

    evidence = h5py.File(evidence_path, "x")
    evidence.attrs["temperature"] = TEMPERATURE
    evidence.create_dataset(
        "class_names",
        data=np.asarray(class_names, dtype=object),
        dtype=string_dtype,
    )
    for class_index, class_name in enumerate(class_names):
        group = evidence.create_group(f"class_{class_index:03d}")
        group.attrs["class_name"] = class_name
        positive = [text.lower() for text in observations[class_name]["P"]]
        negative = [text.lower() for text in observations[class_name]["N"]]
        group.create_dataset(
            "positive_observations",
            data=np.asarray(positive, dtype=object),
            dtype=string_dtype,
        )
        group.create_dataset(
            "negative_observations",
            data=np.asarray(negative, dtype=object),
            dtype=string_dtype,
        )
        for name in (
            "raw_positive_similarities",
            "raw_negative_similarities",
            "pairwise_positive_probabilities",
        ):
            group.create_dataset(
                name,
                shape=(count, len(positive)),
                dtype=np.float32,
                fillvalue=np.nan,
            )
        group.create_dataset(
            "aggregated_possibility_score",
            shape=(count,),
            dtype=np.float32,
            fillvalue=np.nan,
        )
    return predictions, evidence


def main() -> None:
    args = parse_args()
    if args.batch_size <= 0 or args.text_batch_size <= 0:
        raise ValueError("Batch sizes must be positive")

    checkpoint = args.checkpoint.resolve()
    ptbxl_root = args.ptbxl_root.resolve()
    output_root = args.output_root.resolve()
    output_dir = (
        args.output.resolve()
        if args.output
        else output_root / args.task
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    logger = configure_logging(output_dir / "console.log")
    started = datetime.now().astimezone()
    started_clock = time.perf_counter()
    logger.info("task=%s", args.task)
    if args.task == "sub_class":
        reason = (
            "Official Expert-Reviewed observations.json does not contain ISCA. "
            "ISCA is also absent from both author GitHub commits touching the "
            "observations file, the author Hugging Face repository contains no "
            "observations file, and the published paper points back to the same "
            "GitHub source. Generating or substituting ISCA is prohibited."
        )
        blocked = {
            "status": "blocked",
            "task": "sub_class",
            "reason": reason,
            "missing_class": "ISCA",
            "official_github": "https://github.com/Tang-Jia-Lu/Zeta",
            "official_github_head": "a731b60d2a10d44ed758be15564990eb6497f006",
            "official_huggingface": "https://huggingface.co/jialucode/ZETA",
            "paper": "https://pmc.ncbi.nlm.nih.gov/articles/PMC12912381/",
            "created_at": started.isoformat(),
        }
        (output_dir / "blocked_report.json").write_text(
            json.dumps(blocked, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        (output_dir / "run_config.json").write_text(
            json.dumps(blocked, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        with (output_dir / "failed_records.csv").open(
            "w", newline="", encoding="utf-8-sig"
        ) as handle:
            csv.DictWriter(
                handle,
                fieldnames=("ecg_id", "filename_hr", "error_type", "error"),
            ).writeheader()
        logger.error(reason)
        raise RuntimeError(f"sub_class blocked: {reason}")

    csv_path = (
        PROJECT_ROOT
        / "data_split"
        / "ptbxl"
        / args.task
        / f"ptbxl_{args.task}_test.csv"
    )
    frame = pd.read_csv(csv_path)
    if args.max_samples is not None:
        frame = frame.iloc[: args.max_samples].copy()
    frame.reset_index(drop=True, inplace=True)
    class_names = list(frame.columns[6:])
    labels = frame.iloc[:, 6:].to_numpy(dtype=np.int8)
    with (PROJECT_ROOT / "configs" / "observations.json").open(
        "r", encoding="utf-8"
    ) as handle:
        observations = json.load(handle)
    missing = [name for name in class_names if name not in observations]
    if missing:
        raise RuntimeError(f"Missing official observations: {missing}")
    for name in class_names:
        positive = observations[name].get("P")
        negative = observations[name].get("N")
        if not positive or not negative or len(positive) != len(negative):
            raise RuntimeError(f"Invalid P/N observations for {name}")

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    loaded = load_zeta_offline(
        checkpoint,
        PROJECT_ROOT / "configs" / "config.json",
        device=device,
    )
    logger.info(
        "checkpoint strict load passed; missing=%s unexpected=%s",
        loaded.checkpoint_metadata["missing_keys"],
        loaded.checkpoint_metadata["unexpected_keys"],
    )

    text_embeddings: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for class_name in class_names:
        positive_text = [
            text.lower() for text in observations[class_name]["P"]
        ]
        negative_text = [
            text.lower() for text in observations[class_name]["N"]
        ]
        positive_embedding = encode_texts(
            loaded, positive_text, device, args.text_batch_size
        )
        negative_embedding = encode_texts(
            loaded, negative_text, device, args.text_batch_size
        )
        text_embeddings[class_name] = (
            positive_embedding,
            negative_embedding,
        )
    logger.info(
        "text embeddings ready: %d classes, dimension=%d",
        len(class_names),
        next(iter(text_embeddings.values()))[0].shape[1],
    )

    predictions_path = output_dir / "predictions.h5"
    evidence_path = output_dir / "evidence.h5"
    if args.resume and predictions_path.is_file() and evidence_path.is_file():
        predictions = h5py.File(predictions_path, "r+")
        evidence = h5py.File(evidence_path, "r+")
        if predictions["labels"].shape != labels.shape:
            raise RuntimeError("Resume output shape does not match current CSV")
        if not np.array_equal(predictions["labels"][:], labels):
            raise RuntimeError("Resume labels do not match current CSV")
    else:
        if predictions_path.exists() or evidence_path.exists():
            raise FileExistsError(
                f"Output already exists; use --resume or another --output: {output_dir}"
            )
        predictions, evidence = create_outputs(
            predictions_path, evidence_path, frame, class_names, observations
        )

    failed_rows: list[dict[str, object]] = []
    preprocessing_audit_path = output_dir / "preprocessing_audit.json"
    preprocessing_audit: list[dict[str, object]] = []
    if args.resume and preprocessing_audit_path.is_file():
        preprocessing_audit = json.loads(
            preprocessing_audit_path.read_text(encoding="utf-8")
        )
    if args.resume and not preprocessing_audit:
        for audit_index in range(min(5, len(frame))):
            audit_row = frame.iloc[audit_index]
            _, audit = load_ptbxl_record(
                ptbxl_root, str(audit_row["filename_hr"])
            )
            preprocessing_audit.append(
                {
                    "ecg_id": int(audit_row["ecg_id"]),
                    "filename_hr": str(audit_row["filename_hr"]),
                    **audit,
                }
            )
    repeatability: dict[str, object] = {"requested": args.repeatability_check}
    completed = predictions["completed"][:]
    pending_indices = np.flatnonzero(~completed)
    logger.info(
        "samples=%d pending=%d already_completed=%d",
        len(frame),
        len(pending_indices),
        int(completed.sum()),
    )
    if args.repeatability_check and len(pending_indices) == 0:
        first_ecg, _ = load_ptbxl_record(
            ptbxl_root, str(frame.iloc[0]["filename_hr"])
        )
        first_batch = first_ecg[None, ...]
        first_embedding = encode_ecgs(loaded.model, first_batch, device)
        repeat_embedding = encode_ecgs(loaded.model, first_batch, device)
        max_difference = float(
            np.max(np.abs(first_embedding - repeat_embedding))
        )
        repeatability.update(
            {
                "passed": bool(
                    np.allclose(
                        first_embedding,
                        repeat_embedding,
                        rtol=1e-4,
                        atol=3e-5,
                    )
                ),
                "max_absolute_difference": max_difference,
                "rtol": 1e-4,
                "atol": 3e-5,
            }
        )

    try:
        for batch_start in range(0, len(pending_indices), args.batch_size):
            batch_indices = pending_indices[
                batch_start : batch_start + args.batch_size
            ]
            valid_indices: list[int] = []
            ecgs: list[np.ndarray] = []
            for index in batch_indices:
                row = frame.iloc[int(index)]
                try:
                    ecg, audit = load_ptbxl_record(
                        ptbxl_root, str(row["filename_hr"])
                    )
                    valid_indices.append(int(index))
                    ecgs.append(ecg)
                    if len(preprocessing_audit) < 5:
                        preprocessing_audit.append(
                            {
                                "ecg_id": int(row["ecg_id"]),
                                "filename_hr": str(row["filename_hr"]),
                                **audit,
                            }
                        )
                except Exception as error:
                    failed_rows.append(
                        {
                            "ecg_id": row["ecg_id"],
                            "filename_hr": row["filename_hr"],
                            "error_type": type(error).__name__,
                            "error": str(error),
                        }
                    )
                    logger.exception(
                        "record failed ecg_id=%s filename=%s",
                        row["ecg_id"],
                        row["filename_hr"],
                    )
            if not valid_indices:
                continue
            ecg_array = np.stack(ecgs).astype(np.float32, copy=False)
            ecg_embeddings = encode_ecgs(loaded.model, ecg_array, device)

            if args.repeatability_check and "passed" not in repeatability:
                first_embedding = encode_ecgs(
                    loaded.model, ecg_array[:1], device
                )
                repeat_embedding = encode_ecgs(
                    loaded.model, ecg_array[:1], device
                )
                max_difference = float(
                    np.max(np.abs(first_embedding - repeat_embedding))
                )
                repeatability.update(
                    {
                        "passed": bool(
                            np.allclose(
                                first_embedding,
                                repeat_embedding,
                                rtol=1e-4,
                                atol=3e-5,
                            )
                        ),
                        "max_absolute_difference": max_difference,
                        "rtol": 1e-4,
                        "atol": 3e-5,
                    }
                )
            for class_index, class_name in enumerate(class_names):
                positive_embedding, negative_embedding = text_embeddings[
                    class_name
                ]
                sim_pos, sim_neg, pair_prob, aggregate = score_class(
                    ecg_embeddings,
                    positive_embedding,
                    negative_embedding,
                )
                group = evidence[f"class_{class_index:03d}"]
                group["raw_positive_similarities"][valid_indices] = sim_pos
                group["raw_negative_similarities"][valid_indices] = sim_neg
                group["pairwise_positive_probabilities"][
                    valid_indices
                ] = pair_prob
                group["aggregated_possibility_score"][
                    valid_indices
                ] = aggregate
                predictions["possibility_scores"][
                    valid_indices, class_index
                ] = aggregate
            predictions["completed"][valid_indices] = True
            predictions.flush()
            evidence.flush()
            logger.info(
                "completed batch %d-%d (%d records)",
                batch_start,
                min(batch_start + args.batch_size, len(pending_indices)),
                len(valid_indices),
            )
    finally:
        completed_final = predictions["completed"][:]
        scores = predictions["possibility_scores"][:]
        predictions.close()
        evidence.close()

    failed_path = output_dir / "failed_records.csv"
    with failed_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("ecg_id", "filename_hr", "error_type", "error"),
        )
        writer.writeheader()
        writer.writerows(failed_rows)

    preprocessing_audit_path.write_text(
        json.dumps(preprocessing_audit, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    if not completed_final.all():
        raise RuntimeError(
            f"Inference incomplete: {int(completed_final.sum())}/{len(frame)} "
            f"completed, failures={len(failed_rows)}"
        )
    if not np.isfinite(scores).all():
        raise RuntimeError("Saved possibility scores contain NaN or Inf")
    if np.any(scores < 0.0) or np.any(scores > 1.0):
        raise RuntimeError("Possibility scores outside [0, 1]")
    if args.repeatability_check and not repeatability.get("passed", False):
        raise RuntimeError(f"Repeatability check failed: {repeatability}")

    per_class_rows = []
    aucs = []
    for index, class_name in enumerate(class_names):
        positive_support = int(labels[:, index].sum())
        negative_support = int(len(labels) - positive_support)
        if positive_support == 0 or negative_support == 0:
            if args.max_samples is not None:
                auc = np.nan
            else:
                raise RuntimeError(f"AUC undefined for {class_name}")
        else:
            auc = float(roc_auc_score(labels[:, index], scores[:, index]))
            aucs.append(auc)
        per_class_rows.append(
            {
                "task": args.task,
                "class_name": class_name,
                "positive_support": positive_support,
                "negative_support": negative_support,
                "auc": auc,
            }
        )
    pd.DataFrame(per_class_rows).to_csv(
        output_dir / "per_class_auc.csv", index=False
    )
    macro_auc = float(np.mean(aucs)) if len(aucs) == len(class_names) else np.nan
    summary = pd.DataFrame(
        [
            {
                "task": args.task,
                "n_samples": len(frame),
                "n_classes": len(class_names),
                "reproduced_macro_auc": macro_auc,
                "paper_macro_auc": PAPER_AUC[args.task],
                "absolute_difference": (
                    abs(macro_auc - PAPER_AUC[args.task])
                    if np.isfinite(macro_auc)
                    else np.nan
                ),
            }
        ]
    )
    summary.to_csv(output_dir / "summary_results.csv", index=False)

    ended = datetime.now().astimezone()
    run_config = {
        "status": "completed",
        "task": args.task,
        "checkpoint": str(checkpoint),
        "checkpoint_size_bytes": checkpoint.stat().st_size,
        "checkpoint_sha256": sha256_file(checkpoint),
        "checkpoint_load": loaded.checkpoint_metadata,
        "source_sha256": {
            source_manifest_name(path): sha256_file(path)
            for path in (
                PROJECT_ROOT / "main.py",
                PROJECT_ROOT / "data_load.py",
                PROJECT_ROOT / "models" / "cmelt.py",
                PROJECT_ROOT / "models" / "transformer.py",
                Path(__file__).resolve(),
                Path(__file__).with_name("zeta_runtime.py"),
            )
        },
        "observations_file": str(
            (PROJECT_ROOT / "configs" / "observations.json").resolve()
        ),
        "observations_sha256": sha256_file(
            PROJECT_ROOT / "configs" / "observations.json"
        ),
        "test_csv": str(csv_path.resolve()),
        "test_csv_sha256": sha256_file(csv_path),
        "ptbxl_root": str(ptbxl_root),
        "flan_t5": {
            "model_id": "google/flan-t5-base",
            "offline_only": True,
            "network_model_weight_download": False,
            "encoder_constructed_from_config": True,
            "encoder_weights_source": str(checkpoint),
            "transformers_version": transformers.__version__,
        },
        "python": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "pytorch": torch.__version__,
        "pytorch_cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "gpu": (
            torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        ),
        "batch_size": args.batch_size,
        "text_batch_size": args.text_batch_size,
        "temperature": TEMPERATURE,
        "preprocessing": [
            "read filename_hr with wfdb.rdsamp",
            "require fs == 500 Hz",
            "require 12 leads and at least 5000 samples",
            "take first 5000 points",
            "transpose [5000, 12] to [12, 5000]",
            "global min-max normalization with epsilon 1e-8",
            "swap lead indices 4 and 5 (aVL/aVF)",
            "cast float32 and reject NaN/Inf",
        ],
        "class_names": class_names,
        "observation_counts": {
            name: len(observations[name]["P"]) for name in class_names
        },
        "n_samples": len(frame),
        "n_classes": len(class_names),
        "max_samples": args.max_samples,
        "repeatability": repeatability,
        "successful_samples": int(completed_final.sum()),
        "failed_samples": len(failed_rows),
        "started_at": started.isoformat(),
        "ended_at": ended.isoformat(),
        "elapsed_seconds": time.perf_counter() - started_clock,
        "command": " ".join([sys.executable, *sys.argv]),
    }
    (output_dir / "run_config.json").write_text(
        json.dumps(run_config, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    logger.info(
        "finished task=%s samples=%d classes=%d macro_auc=%s elapsed=%.2fs",
        args.task,
        len(frame),
        len(class_names),
        macro_auc,
        run_config["elapsed_seconds"],
    )
    logger.info("output=%s", output_dir)


if __name__ == "__main__":
    main()
