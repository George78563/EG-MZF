"""Batch extraction of MELP global and beat embeddings for official PTB-XL splits.

The model loader and every ECG preprocessing step are imported from
extract_ptbxl_embeddings.py so that single-sample and batch inference follow
the same code path.
"""

from __future__ import annotations

import os

import argparse
import csv
import hashlib
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from extract_ptbxl_embeddings import (
    PROJECT_ROOT,
    load_encoder,
    load_ptbxl_record,
    select_device,
)


TASKS = ("super_class", "sub_class", "form", "rhythm")
SPLITS = ("train", "val", "test", "all")
H5_ROW_DATASETS = (
    "ecg_id",
    "patient_id",
    "filename_hr",
    "split",
    "labels",
    "global_embedding",
    "beat_embedding",
)
FAILURE_COLUMNS = (
    "timestamp",
    "stage",
    "ecg_id",
    "patient_id",
    "filename_hr",
    "split",
    "error",
)


def parse_args() -> argparse.Namespace:
    fusion_root = PROJECT_ROOT.parent
    parser = argparse.ArgumentParser(
        description="Batch extract MELP global and beat embeddings for PTB-XL."
    )
    parser.add_argument("--task", required=True, choices=TASKS)
    parser.add_argument("--split", required=True, choices=SPLITS)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Keep only the first N rows after loading the official split(s).",
    )
    parser.add_argument(
        "--device", choices=("auto", "cuda", "cpu"), default="auto"
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=fusion_root / "model.safetensors",
    )
    parser.add_argument(
        "--ptbxl-root",
        type=Path,
        default=fusion_root / "ptbxl",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output directory containing embeddings.h5 and sidecar logs.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Append missing ecg_id values to an existing compatible output.",
    )
    args = parser.parse_args()

    if args.batch_size <= 0:
        parser.error("--batch-size must be greater than zero.")
    if args.num_workers < 0:
        parser.error("--num-workers cannot be negative.")
    if args.max_samples is not None and args.max_samples <= 0:
        parser.error("--max-samples must be greater than zero when provided.")
    if args.output is None:
        args.output = (
            PROJECT_ROOT / "outputs" / f"melp_ptbxl_{args.task}_{args.split}"
        )
    return args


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


class PTBXLSplitDataset(Dataset):
    def __init__(self, records: list[dict[str, Any]], ptbxl_root: Path) -> None:
        self.records = records
        self.ptbxl_root = ptbxl_root

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self.records[index]
        record_path = self.ptbxl_root / record["filename_hr"]
        try:
            ecg, _, _ = load_ptbxl_record(record_path)
            return {**record, "success": True, "ecg": ecg}
        except Exception as error:
            return {
                **record,
                "success": False,
                "error": f"{type(error).__name__}: {error}",
            }


def collate_records(items: list[dict[str, Any]]) -> dict[str, Any]:
    successful = [item for item in items if item["success"]]
    failed = [item for item in items if not item["success"]]
    if not successful:
        return {"ecg": None, "records": [], "failures": failed}
    return {
        "ecg": torch.cat([item["ecg"] for item in successful], dim=0),
        "records": successful,
        "failures": failed,
    }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    with temporary_path.open("w", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    temporary_path.replace(path)


def read_official_splits(
    task: str,
    requested_split: str,
    max_samples: int | None,
) -> tuple[
    list[dict[str, Any]],
    list[str],
    dict[str, list[str]],
    dict[str, str],
]:
    split_dir = PROJECT_ROOT / "src" / "melp" / "data_split" / "ptbxl" / task
    selected_splits = (
        ("train", "val", "test") if requested_split == "all" else (requested_split,)
    )
    class_names: list[str] | None = None
    source_label_orders: dict[str, list[str]] = {}
    source_csvs: dict[str, str] = {}
    records: list[dict[str, Any]] = []

    for split_name in selected_splits:
        csv_path = split_dir / f"ptbxl_{task}_{split_name}.csv"
        frame = pd.read_csv(csv_path)
        required_columns = {"ecg_id", "patient_id", "filename_hr"}
        missing_columns = required_columns.difference(frame.columns)
        if missing_columns:
            raise ValueError(
                f"{csv_path} is missing columns: {sorted(missing_columns)}"
            )

        current_class_names = list(frame.columns[6:])
        if not current_class_names:
            raise ValueError(f"No label columns found from column 7 in {csv_path}.")
        source_label_orders[split_name] = current_class_names
        source_csvs[split_name] = str(csv_path.resolve())

        if class_names is None:
            class_names = current_class_names
        elif set(current_class_names) != set(class_names):
            raise ValueError(
                f"Label set mismatch in {csv_path}: {current_class_names} "
                f"versus canonical order {class_names}."
            )

        # Use the first selected CSV as the canonical HDF5 label order. This is
        # a no-op for matching CSVs and an explicit reorder for split=all when
        # source CSVs contain the same labels in a different column order.
        label_matrix = frame.loc[:, class_names].to_numpy(dtype=np.float32)
        if not np.isfinite(label_matrix).all():
            raise ValueError(f"NaN or Inf found in labels from {csv_path}.")

        for row_index, row in frame.iterrows():
            patient_id = float(row["patient_id"])
            if not patient_id.is_integer():
                raise ValueError(
                    f"Non-integral patient_id at row {row_index} in {csv_path}: "
                    f"{patient_id}"
                )
            records.append(
                {
                    "ecg_id": int(row["ecg_id"]),
                    "patient_id": int(patient_id),
                    "filename_hr": str(row["filename_hr"]),
                    "split": split_name,
                    "labels": label_matrix[row_index],
                }
            )

    assert class_names is not None
    if max_samples is not None:
        records = records[:max_samples]

    ecg_ids = [record["ecg_id"] for record in records]
    if len(ecg_ids) != len(set(ecg_ids)):
        raise ValueError("Duplicate ecg_id values found in the selected official rows.")
    return records, class_names, source_label_orders, source_csvs


def create_h5_layout(
    h5_file: h5py.File,
    class_names: list[str],
    batch_size: int,
    task: str,
    requested_split: str,
) -> None:
    string_type = h5py.string_dtype(encoding="utf-8")
    chunk_rows = max(1, min(256, batch_size))
    h5_file.create_dataset(
        "ecg_id", shape=(0,), maxshape=(None,), dtype=np.int64, chunks=(chunk_rows,)
    )
    h5_file.create_dataset(
        "patient_id",
        shape=(0,),
        maxshape=(None,),
        dtype=np.int64,
        chunks=(chunk_rows,),
    )
    h5_file.create_dataset(
        "filename_hr",
        shape=(0,),
        maxshape=(None,),
        dtype=string_type,
        chunks=(chunk_rows,),
    )
    h5_file.create_dataset(
        "split",
        shape=(0,),
        maxshape=(None,),
        dtype=string_type,
        chunks=(chunk_rows,),
    )
    h5_file.create_dataset(
        "labels",
        shape=(0, len(class_names)),
        maxshape=(None, len(class_names)),
        dtype=np.float32,
        chunks=(chunk_rows, len(class_names)),
        compression="lzf",
    )
    h5_file.create_dataset(
        "global_embedding",
        shape=(0, 256),
        maxshape=(None, 256),
        dtype=np.float32,
        chunks=(chunk_rows, 256),
        compression="lzf",
    )
    h5_file.create_dataset(
        "beat_embedding",
        shape=(0, 14, 256),
        maxshape=(None, 14, 256),
        dtype=np.float32,
        chunks=(chunk_rows, 14, 256),
        compression="lzf",
    )
    h5_file.create_dataset(
        "class_names",
        data=np.asarray(class_names, dtype=object),
        dtype=string_type,
    )
    h5_file.attrs["task"] = task
    h5_file.attrs["requested_split"] = requested_split
    h5_file.attrs["valid_count"] = 0
    h5_file.flush()


def validate_and_repair_h5(
    h5_file: h5py.File,
    class_names: list[str],
    task: str,
    requested_split: str,
) -> int:
    missing_datasets = set(H5_ROW_DATASETS).difference(h5_file.keys())
    if missing_datasets or "class_names" not in h5_file:
        raise ValueError(
            f"Existing HDF5 is missing datasets: {sorted(missing_datasets)}"
        )

    stored_class_names = [
        name.decode("utf-8") if isinstance(name, bytes) else str(name)
        for name in h5_file["class_names"][:]
    ]
    if stored_class_names != class_names:
        raise ValueError(
            f"Resume class_names mismatch: {stored_class_names} versus {class_names}."
        )
    if str(h5_file.attrs.get("task")) != task:
        raise ValueError("Resume task does not match the existing HDF5 file.")
    if str(h5_file.attrs.get("requested_split")) != requested_split:
        raise ValueError("Resume split does not match the existing HDF5 file.")

    valid_count = int(h5_file.attrs.get("valid_count", 0))
    for dataset_name in H5_ROW_DATASETS:
        dataset = h5_file[dataset_name]
        if dataset.shape[0] < valid_count:
            raise ValueError(
                f"{dataset_name} has {dataset.shape[0]} rows, below valid_count "
                f"{valid_count}."
            )
        if dataset.shape[0] != valid_count:
            dataset.resize(valid_count, axis=0)
    h5_file.flush()
    return valid_count


def append_h5_batch(
    h5_file: h5py.File,
    records: list[dict[str, Any]],
    global_embedding: np.ndarray,
    beat_embedding: np.ndarray,
) -> tuple[int, int]:
    count = len(records)
    start = int(h5_file.attrs["valid_count"])
    end = start + count
    values: dict[str, Any] = {
        "ecg_id": np.asarray([record["ecg_id"] for record in records], dtype=np.int64),
        "patient_id": np.asarray(
            [record["patient_id"] for record in records], dtype=np.int64
        ),
        "filename_hr": np.asarray(
            [record["filename_hr"] for record in records], dtype=object
        ),
        "split": np.asarray([record["split"] for record in records], dtype=object),
        "labels": np.stack([record["labels"] for record in records]).astype(
            np.float32, copy=False
        ),
        "global_embedding": global_embedding.astype(np.float32, copy=False),
        "beat_embedding": beat_embedding.astype(np.float32, copy=False),
    }

    for dataset_name in H5_ROW_DATASETS:
        h5_file[dataset_name].resize(end, axis=0)
        h5_file[dataset_name][start:end] = values[dataset_name]
    h5_file.flush()
    h5_file.attrs["valid_count"] = end
    h5_file.flush()
    return start, end


def write_failures(
    stream: Any,
    writer: csv.DictWriter,
    failures: list[dict[str, Any]],
    stage: str,
) -> None:
    timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
    for failure in failures:
        writer.writerow(
            {
                "timestamp": timestamp,
                "stage": stage,
                "ecg_id": failure["ecg_id"],
                "patient_id": failure["patient_id"],
                "filename_hr": failure["filename_hr"],
                "split": failure["split"],
                "error": failure["error"],
            }
        )
        print(
            f"FAILED [{stage}] ecg_id={failure['ecg_id']} "
            f"path={failure['filename_hr']} error={failure['error']}"
        )
    stream.flush()


@torch.inference_mode()
def infer_batch(
    model: torch.nn.Module,
    ecg: torch.Tensor,
    records: list[dict[str, Any]],
    device: torch.device,
) -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray, list[dict[str, Any]]]:
    try:
        global_tensor, beat_tensor, _ = model._encode_ecg(
            ecg.to(device, non_blocking=True)
        )
        global_array = global_tensor.float().cpu().numpy()
        beat_array = beat_tensor.float().cpu().numpy()
        expected_global_shape = (len(records), 256)
        expected_beat_shape = (len(records), 14, 256)
        if global_array.shape != expected_global_shape:
            raise ValueError(
                f"Global shape {global_array.shape}, expected {expected_global_shape}."
            )
        if beat_array.shape != expected_beat_shape:
            raise ValueError(
                f"Beat shape {beat_array.shape}, expected {expected_beat_shape}."
            )

        finite_mask = np.isfinite(global_array).all(axis=1)
        finite_mask &= np.isfinite(beat_array).all(axis=(1, 2))
        valid_indices = np.flatnonzero(finite_mask)
        failed_indices = np.flatnonzero(~finite_mask)
        failures = [
            {**records[index], "error": "Embedding contains NaN or Inf."}
            for index in failed_indices
        ]
        valid_records = [records[index] for index in valid_indices]
        return (
            valid_records,
            global_array[valid_indices],
            beat_array[valid_indices],
            failures,
        )
    except Exception as batch_error:
        valid_records: list[dict[str, Any]] = []
        global_arrays: list[np.ndarray] = []
        beat_arrays: list[np.ndarray] = []
        failures: list[dict[str, Any]] = []
        for index, record in enumerate(records):
            try:
                global_tensor, beat_tensor, _ = model._encode_ecg(
                    ecg[index : index + 1].to(device, non_blocking=True)
                )
                global_array = global_tensor.float().cpu().numpy()
                beat_array = beat_tensor.float().cpu().numpy()
                if global_array.shape != (1, 256):
                    raise ValueError(f"Unexpected global shape: {global_array.shape}")
                if beat_array.shape != (1, 14, 256):
                    raise ValueError(f"Unexpected beat shape: {beat_array.shape}")
                if not np.isfinite(global_array).all():
                    raise ValueError("Global embedding contains NaN or Inf.")
                if not np.isfinite(beat_array).all():
                    raise ValueError("Beat embedding contains NaN or Inf.")
                valid_records.append(record)
                global_arrays.append(global_array)
                beat_arrays.append(beat_array)
            except Exception as sample_error:
                failures.append(
                    {
                        **record,
                        "error": (
                            f"{type(sample_error).__name__}: {sample_error}; "
                            f"batch_error={type(batch_error).__name__}: {batch_error}"
                        ),
                    }
                )

        if global_arrays:
            return (
                valid_records,
                np.concatenate(global_arrays, axis=0),
                np.concatenate(beat_arrays, axis=0),
                failures,
            )
        return (
            [],
            np.empty((0, 256), dtype=np.float32),
            np.empty((0, 14, 256), dtype=np.float32),
            failures,
        )


def compare_first_record_with_single_sample(
    h5_file: h5py.File,
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    comparison_rtol = 1e-5
    comparison_atol = 2e-5
    result: dict[str, Any] = {
        "performed": False,
        "reference_path": None,
        "global_np_allclose": None,
        "beat_np_allclose": None,
        "rtol": comparison_rtol,
        "atol": comparison_atol,
    }
    if os.environ.get("EG_MZF_DISABLE_MELP_REFERENCE_COMPARISON") == "1":
        result["disabled_reason"] = (
            "Fresh Run isolation forbids reading historical computed outputs."
        )
        return result
    if not records or Path(records[0]["filename_hr"]).name != "00001_hr":
        return result

    reference_path = (
        PROJECT_ROOT / "outputs" / "melp_ptbxl_00001_embeddings.npz"
    ).resolve()
    result["reference_path"] = str(reference_path)
    if not reference_path.is_file():
        result["error"] = "Reference NPZ does not exist."
        return result

    ecg_ids = h5_file["ecg_id"][:]
    matches = np.flatnonzero(ecg_ids == records[0]["ecg_id"])
    if len(matches) != 1:
        result["error"] = (
            f"Expected one saved ecg_id={records[0]['ecg_id']}, found {len(matches)}."
        )
        return result

    index = int(matches[0])
    with np.load(reference_path) as reference:
        saved_global = h5_file["global_embedding"][index]
        reference_global = reference["global_ecg_embedding"][0]
        saved_beat = h5_file["beat_embedding"][index]
        reference_beat = reference["beat_embedding"][0]
        global_matches = bool(
            np.allclose(
                saved_global,
                reference_global,
                rtol=comparison_rtol,
                atol=comparison_atol,
            )
        )
        beat_matches = bool(
            np.allclose(
                saved_beat,
                reference_beat,
                rtol=comparison_rtol,
                atol=comparison_atol,
            )
        )
    result.update(
        {
            "performed": True,
            "global_np_allclose": global_matches,
            "beat_np_allclose": beat_matches,
            "global_default_np_allclose": bool(
                np.allclose(saved_global, reference_global)
            ),
            "beat_default_np_allclose": bool(
                np.allclose(saved_beat, reference_beat)
            ),
            "global_max_abs_error": float(
                np.max(np.abs(saved_global - reference_global))
            ),
            "beat_max_abs_error": float(
                np.max(np.abs(saved_beat - reference_beat))
            ),
        }
    )
    return result


def run(args: argparse.Namespace, output_dir: Path) -> None:
    run_start = time.perf_counter()
    weights_path = args.weights.resolve()
    ptbxl_root = args.ptbxl_root.resolve()
    h5_path = output_dir / "embeddings.h5"
    config_path = output_dir / "run_config.json"
    failed_path = output_dir / "failed_records.csv"

    if Path(sys.prefix).name.lower() != "melp_fusion":
        raise RuntimeError(
            "Use the melp_fusion interpreter. "
            f"Current interpreter is: {sys.executable}"
        )
    if not weights_path.is_file():
        raise FileNotFoundError(f"Weights not found: {weights_path}")
    if not ptbxl_root.is_dir():
        raise FileNotFoundError(f"PTB-XL root not found: {ptbxl_root}")

    records, class_names, source_label_orders, source_csvs = read_official_splits(
        task=args.task,
        requested_split=args.split,
        max_samples=args.max_samples,
    )
    device = select_device(args.device)
    torch.manual_seed(0)
    np.random.seed(0)

    run_config: dict[str, Any] = {
        "status": "running",
        "started_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "task": args.task,
        "split": args.split,
        "max_samples": args.max_samples,
        "weights_path": str(weights_path),
        "weights_sha256": sha256_file(weights_path),
        "ptbxl_root": str(ptbxl_root),
        "output_hdf5": str(h5_path.resolve()),
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "device": str(device),
        "python_version": sys.version.replace("\n", " "),
        "python_executable": sys.executable,
        "pytorch_version": torch.__version__,
        "pytorch_cuda_version": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": (
            torch.cuda.get_device_name(device) if device.type == "cuda" else None
        ),
        "class_names": class_names,
        "num_classes": len(class_names),
        "source_csvs": source_csvs,
        "source_label_orders": source_label_orders,
        "requested_sample_count": len(records),
        "weights_loaded_strictly": False,
        "weight_tensor_count": None,
        "global_embedding_shape": [0, 256],
        "beat_embedding_shape": [0, 14, 256],
        "successful_samples_this_run": 0,
        "successful_samples_in_file": 0,
        "skipped_samples": 0,
        "failed_samples_this_run": 0,
        "resume": args.resume,
        "command": subprocess.list2cmdline([sys.executable, *sys.argv]),
    }
    atomic_write_json(config_path, run_config)

    print(f"task: {args.task}")
    print(f"split: {args.split}")
    print(f"official_rows_selected: {len(records)}")
    print(f"class_names ({len(class_names)}): {class_names}")
    for split_name, order in source_label_orders.items():
        print(f"source_label_order[{split_name}]: {order}")
    print(f"weights_path: {weights_path}")
    print(f"weights_sha256: {run_config['weights_sha256']}")
    print(f"ptbxl_root: {ptbxl_root}")
    print(f"device: {device}")
    if device.type == "cuda":
        print(f"gpu: {run_config['gpu_name']}")

    model_load_start = time.perf_counter()
    model = load_encoder(weights_path).eval().to(device)
    model_state_count = len(model.state_dict())
    if model_state_count != 180:
        raise RuntimeError(
            f"Expected 180 loaded model tensors, found {model_state_count}."
        )
    run_config["weights_loaded_strictly"] = True
    run_config["weight_tensor_count"] = model_state_count
    run_config["model_load_seconds"] = time.perf_counter() - model_load_start
    atomic_write_json(config_path, run_config)
    print("weights_loaded_strictly: True (all 180 tensors matched)")

    h5_exists = h5_path.exists()
    h5_mode = "a" if h5_exists else "w"
    failure_mode = "a" if args.resume and failed_path.exists() else "w"
    with (
        h5py.File(h5_path, h5_mode) as h5_file,
        failed_path.open(failure_mode, newline="", encoding="utf-8") as failed_stream,
    ):
        if h5_exists:
            initial_valid_count = validate_and_repair_h5(
                h5_file, class_names, args.task, args.split
            )
        else:
            create_h5_layout(
                h5_file, class_names, args.batch_size, args.task, args.split
            )
            initial_valid_count = 0

        failure_writer = csv.DictWriter(
            failed_stream, fieldnames=FAILURE_COLUMNS, extrasaction="ignore"
        )
        if failure_mode == "w" or failed_path.stat().st_size == 0:
            failure_writer.writeheader()
            failed_stream.flush()

        existing_ids_array = h5_file["ecg_id"][:initial_valid_count]
        existing_ids = {int(ecg_id) for ecg_id in existing_ids_array}
        if len(existing_ids) != len(existing_ids_array):
            raise ValueError("Existing HDF5 contains duplicate ecg_id values.")
        pending_records = [
            record for record in records if record["ecg_id"] not in existing_ids
        ]
        skipped_count = len(records) - len(pending_records)
        run_config["skipped_samples"] = skipped_count
        run_config["successful_samples_in_file"] = initial_valid_count
        atomic_write_json(config_path, run_config)
        print(f"resume_existing_successes: {initial_valid_count}")
        print(f"skipped_completed_ecg_ids: {skipped_count}")
        print(f"pending_samples: {len(pending_records)}")

        dataset = PTBXLSplitDataset(pending_records, ptbxl_root)
        loader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            collate_fn=collate_records,
            pin_memory=device.type == "cuda",
        )

        successful_this_run = 0
        failed_this_run = 0
        processing_start = time.perf_counter()
        for batch_index, batch in enumerate(loader, start=1):
            read_failures = batch["failures"]
            if read_failures:
                write_failures(
                    failed_stream, failure_writer, read_failures, stage="read"
                )
                failed_this_run += len(read_failures)

            if batch["ecg"] is not None:
                (
                    valid_records,
                    global_embedding,
                    beat_embedding,
                    inference_failures,
                ) = infer_batch(model, batch["ecg"], batch["records"], device)
                if inference_failures:
                    write_failures(
                        failed_stream,
                        failure_writer,
                        inference_failures,
                        stage="inference",
                    )
                    failed_this_run += len(inference_failures)

                if valid_records:
                    append_h5_batch(
                        h5_file,
                        valid_records,
                        global_embedding,
                        beat_embedding,
                    )
                    successful_this_run += len(valid_records)
                    existing_ids.update(
                        record["ecg_id"] for record in valid_records
                    )

            current_valid_count = int(h5_file.attrs["valid_count"])
            run_config.update(
                {
                    "successful_samples_this_run": successful_this_run,
                    "successful_samples_in_file": current_valid_count,
                    "failed_samples_this_run": failed_this_run,
                    "global_embedding_shape": [current_valid_count, 256],
                    "beat_embedding_shape": [current_valid_count, 14, 256],
                    "processing_seconds": time.perf_counter() - processing_start,
                    "elapsed_seconds": time.perf_counter() - run_start,
                }
            )
            atomic_write_json(config_path, run_config)
            if batch_index == 1 or batch_index % 25 == 0:
                print(
                    f"progress: batch={batch_index}/{len(loader)} "
                    f"saved_this_run={successful_this_run} "
                    f"failed_this_run={failed_this_run}"
                )

        final_valid_count = int(h5_file.attrs["valid_count"])
        comparison = compare_first_record_with_single_sample(h5_file, records)
        run_config["single_sample_comparison"] = comparison
        print(f"single_sample_comparison: {comparison}")

        run_config.update(
            {
                "status": "completed",
                "finished_at": datetime.now()
                .astimezone()
                .isoformat(timespec="seconds"),
                "successful_samples_this_run": successful_this_run,
                "successful_samples_in_file": final_valid_count,
                "skipped_samples": skipped_count,
                "failed_samples_this_run": failed_this_run,
                "global_embedding_shape": [final_valid_count, 256],
                "beat_embedding_shape": [final_valid_count, 14, 256],
                "processing_seconds": time.perf_counter() - processing_start,
                "elapsed_seconds": time.perf_counter() - run_start,
            }
        )
        atomic_write_json(config_path, run_config)

    print(f"successful_samples_this_run: {successful_this_run}")
    print(f"successful_samples_in_file: {final_valid_count}")
    print(f"skipped_samples: {skipped_count}")
    print(f"failed_samples_this_run: {failed_this_run}")
    print(f"global_embedding_shape: ({final_valid_count}, 256)")
    print(f"beat_embedding_shape: ({final_valid_count}, 14, 256)")
    print(f"hdf5_path: {h5_path}")
    print(f"run_config_path: {config_path}")
    print(f"failed_records_path: {failed_path}")


def main() -> None:
    args = parse_args()
    output_dir = args.output.resolve()
    artifacts = (
        output_dir / "embeddings.h5",
        output_dir / "run_config.json",
        output_dir / "console.log",
        output_dir / "failed_records.csv",
    )
    if not args.resume and any(path.exists() for path in artifacts):
        existing = [str(path) for path in artifacts if path.exists()]
        raise FileExistsError(
            "Output artifacts already exist. Use a new --output directory or "
            f"--resume. Existing: {existing}"
        )
    output_dir.mkdir(parents=True, exist_ok=True)

    console_path = output_dir / "console.log"
    console_mode = "a" if args.resume else "w"
    original_stdout = sys.stdout
    original_stderr = sys.stderr
    with console_path.open(console_mode, encoding="utf-8") as console_stream:
        sys.stdout = Tee(original_stdout, console_stream)
        sys.stderr = Tee(original_stderr, console_stream)
        try:
            print(
                f"run_started: "
                f"{datetime.now().astimezone().isoformat(timespec='seconds')}"
            )
            print(
                "command: "
                + subprocess.list2cmdline([sys.executable, *sys.argv])
            )
            run(args, output_dir)
        finally:
            sys.stdout = original_stdout
            sys.stderr = original_stderr


if __name__ == "__main__":
    main()
