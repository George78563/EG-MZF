"""Generate frozen ZETA outputs for all PTB-XL splits without retraining."""

from __future__ import annotations

import tempfile

import argparse
import csv
import hashlib
import json
import logging
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from fusion_common import (
    BASE_TASK,
    FUSION_ROOT,
    PTBXL_ROOT,
    TASKS,
    ZETA_REPRODUCTION_ROOT,
    ZETA_ROOT,
    create_string_dataset,
    decode_strings,
    json_fingerprint,
    melp_file,
    sha256_file,
    split_csv,
    write_json,
)
from zeta_runtime import (
    TEMPERATURE,
    encode_ecgs,
    encode_texts,
    load_ptbxl_record,
    load_zeta_offline,
    score_class,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--text-batch-size", type=int, default=32)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def logger_for(path: Path) -> logging.Logger:
    logger = logging.getLogger(f"zeta_all_splits:{path.parent.name}")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    for handler in (
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(path, encoding="utf-8"),
    ):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


def tensor_group_sha256(model: torch.nn.Module) -> str:
    names = (
        "multi_modal_language_proj.weight",
        "multi_modal_language_proj.bias",
        "unimodal_language_pooler.dense.weight",
        "unimodal_language_pooler.dense.bias",
    )
    state = model.state_dict()
    digest = hashlib.sha256()
    for name in names:
        tensor = state[name].detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest().upper()


def tokenizer_small_files() -> dict[str, str]:
    snapshot_root = Path(os.environ.get(
        "EG_MZF_FLAN_T5_SNAPSHOT_ROOT",
        Path.home() / ".cache" / "huggingface" / "hub"
        / "models--google--flan-t5-base" / "snapshots",
    ))
    snapshots = sorted(snapshot_root.glob("*"))
    if not snapshots:
        raise FileNotFoundError("Local Flan-T5 tokenizer/config snapshot is missing")
    snapshot = snapshots[-1]
    required = (
        "config.json",
        "spiece.model",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "tokenizer.json",
    )
    result = {}
    for name in required:
        path = snapshot / name
        if not path.is_file():
            raise FileNotFoundError(path)
        result[name] = sha256_file(path)
    return result


def load_melp_metadata(task: str) -> dict:
    path = melp_file(task)
    with h5py.File(path, "r") as handle:
        keys = list(handle.keys())
        metadata = {
            "path": path,
            "keys": keys,
            "attrs": {key: str(value) for key, value in handle.attrs.items()},
            "ecg_id": handle["ecg_id"][:].astype(np.int64),
            "patient_id": handle["patient_id"][:],
            "filename_hr": decode_strings(handle["filename_hr"][:]),
            "split": decode_strings(handle["split"][:]),
            "labels": handle["labels"][:],
            "class_names": decode_strings(handle["class_names"][:]),
        }
    if len(np.unique(metadata["ecg_id"])) != len(metadata["ecg_id"]):
        raise RuntimeError(f"Duplicate MELP ecg_id for {task}")
    if not set(metadata["split"]) <= {"train", "val", "test"}:
        raise RuntimeError(f"Illegal split value for {task}")
    return metadata


def csv_metadata_by_id(task: str, class_names: list[str]) -> dict[int, dict]:
    rows: dict[int, dict] = {}
    for split in ("train", "val", "test"):
        frame = pd.read_csv(split_csv(task, split))
        source_classes = list(frame.columns[6:])
        indices = [source_classes.index(name) for name in class_names]
        for _, row in frame.iterrows():
            ecg_id = int(row["ecg_id"])
            if ecg_id in rows:
                raise RuntimeError(f"ecg_id {ecg_id} appears in multiple CSV splits")
            labels = row.iloc[6:].to_numpy(dtype=np.uint8)[indices]
            rows[ecg_id] = {
                "split": split,
                "filename_hr": str(row["filename_hr"]),
                "labels": labels,
            }
    return rows


def initialize_files(
    output_h5: Path,
    evidence_h5: Path,
    metadata: dict,
    class_names: list[str],
    observations: dict,
    fingerprint: str,
) -> tuple[h5py.File, h5py.File]:
    count = len(metadata["ecg_id"])
    class_count = len(class_names)
    pair_counts = np.asarray(
        [len(observations[name]["P"]) for name in class_names], dtype=np.int16
    )
    max_pairs = int(pair_counts.max())
    output = h5py.File(output_h5, "x")
    output.attrs["config_fingerprint"] = fingerprint
    output.attrs["temperature"] = TEMPERATURE
    output.create_dataset("ecg_id", data=metadata["ecg_id"], dtype=np.int64)
    output.create_dataset("patient_id", data=metadata["patient_id"])
    create_string_dataset(output, "filename_hr", metadata["filename_hr"])
    create_string_dataset(output, "split", metadata["split"])
    output.create_dataset(
        "labels", data=metadata["labels"].astype(np.uint8), dtype=np.uint8
    )
    create_string_dataset(output, "class_names", class_names)
    output.create_dataset(
        "possibility_scores",
        shape=(count, class_count),
        dtype=np.float32,
        fillvalue=np.nan,
        chunks=(min(1024, count), class_count),
    )
    output.create_dataset(
        "zeta_ecg_embedding",
        shape=(count, 768),
        dtype=np.float32,
        fillvalue=np.nan,
        chunks=(min(256, count), 768),
        compression="lzf",
    )
    output.create_dataset(
        "score_completed", shape=(count,), dtype=np.bool_, fillvalue=False
    )
    output.create_dataset(
        "embedding_completed", shape=(count,), dtype=np.bool_, fillvalue=False
    )

    evidence = h5py.File(evidence_h5, "x")
    evidence.attrs["config_fingerprint"] = fingerprint
    evidence.attrs["temperature"] = TEMPERATURE
    create_string_dataset(evidence, "class_names", class_names)
    evidence.create_dataset("observation_pair_count", data=pair_counts)
    mask = np.zeros((class_count, max_pairs), dtype=np.bool_)
    for class_index, pair_count in enumerate(pair_counts):
        mask[class_index, : int(pair_count)] = True
    evidence.create_dataset("evidence_mask", data=mask)
    shape = (count, class_count, max_pairs)
    chunks = (min(128, count), 1, max_pairs)
    for name in (
        "raw_positive_similarities",
        "raw_negative_similarities",
        "pairwise_positive_probabilities",
    ):
        evidence.create_dataset(
            name,
            shape=shape,
            dtype=np.float32,
            fillvalue=np.nan,
            chunks=chunks,
            compression="lzf",
        )
    evidence.create_dataset(
        "aggregated_possibility_score",
        shape=(count, class_count),
        dtype=np.float32,
        fillvalue=np.nan,
    )
    evidence.create_dataset(
        "evidence_completed", shape=(count,), dtype=np.bool_, fillvalue=False
    )
    return output, evidence


def copy_existing_test(
    task: str,
    output: h5py.File,
    evidence: h5py.File,
    class_names: list[str],
    logger: logging.Logger,
) -> dict:
    source_dir = ZETA_REPRODUCTION_ROOT / task
    source_predictions = source_dir / "predictions.h5"
    source_evidence = source_dir / "evidence.h5"
    target_ids = output["ecg_id"][:]
    target_index = {int(value): index for index, value in enumerate(target_ids)}
    with h5py.File(source_predictions, "r") as source:
        source_ids = source["ecg_id"][:]
        source_classes = decode_strings(source["class_names"][:])
        if source_classes != class_names:
            raise RuntimeError(f"Existing test class order mismatch for {task}")
        target_rows = np.asarray(
            [target_index[int(value)] for value in source_ids], dtype=np.int64
        )
        if not all(
            decode_strings(output["split"][target_rows])[
                index
            ] == "test"
            for index in range(len(target_rows))
        ):
            raise RuntimeError("Existing test IDs do not map exclusively to test")
        if not np.array_equal(
            output["labels"][target_rows], source["labels"][:].astype(np.uint8)
        ):
            raise RuntimeError("Existing test labels do not match MELP labels")
        source_scores = source["possibility_scores"][:]
        output["possibility_scores"][target_rows] = source_scores
        output["score_completed"][target_rows] = True
        source_prediction_sha = sha256_file(source_predictions)

    with h5py.File(source_evidence, "r") as source:
        for class_index, class_name in enumerate(class_names):
            source_group = source[f"class_{class_index:03d}"]
            if source_group.attrs["class_name"] != class_name:
                raise RuntimeError("Existing test evidence class mismatch")
            pair_count = int(evidence["observation_pair_count"][class_index])
            for name in (
                "raw_positive_similarities",
                "raw_negative_similarities",
                "pairwise_positive_probabilities",
            ):
                evidence[name][target_rows, class_index, :pair_count] = (
                    source_group[name][:]
                )
            evidence["aggregated_possibility_score"][
                target_rows, class_index
            ] = source_group["aggregated_possibility_score"][:]
        evidence["evidence_completed"][target_rows] = True
        source_evidence_sha = sha256_file(source_evidence)
    output.flush()
    evidence.flush()
    logger.info("copied existing test scores/evidence: %d rows", len(target_rows))
    return {
        "test_rows": target_rows,
        "source_prediction_file": str(source_predictions),
        "source_prediction_sha256_before": source_prediction_sha,
        "source_evidence_file": str(source_evidence),
        "source_evidence_sha256_before": source_evidence_sha,
    }


def main() -> None:
    args = parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    output_dir = FUSION_ROOT / "zeta_all_splits" / args.task
    output_dir.mkdir(parents=True, exist_ok=True)
    logger = logger_for(output_dir / "console.log")
    started = datetime.now().astimezone()
    clock = time.perf_counter()
    checkpoint = Path(os.environ.get(
        "EG_MZF_ZETA_CHECKPOINT", ZETA_ROOT / "checkpoints" / "best.pt"
    ))
    observations_path = ZETA_ROOT / "configs" / "observations.json"
    observations = json.loads(observations_path.read_text(encoding="utf-8"))
    melp = load_melp_metadata(args.task)
    original_classes = melp["class_names"]
    excluded_classes: list[str] = []
    if args.task == "sub_class_official22":
        excluded_classes = ["ISCA"]
        class_names = [name for name in original_classes if name != "ISCA"]
        indices = [original_classes.index(name) for name in class_names]
        melp["labels"] = melp["labels"][:, indices]
    else:
        class_names = original_classes
    missing = [name for name in class_names if name not in observations]
    if missing:
        raise RuntimeError(f"Missing official observations: {missing}")
    for name in class_names:
        if (
            not observations[name]["P"]
            or len(observations[name]["P"]) != len(observations[name]["N"])
        ):
            raise RuntimeError(f"Invalid official P/N pair structure for {name}")

    csv_rows = csv_metadata_by_id(args.task, class_names)
    if set(csv_rows) != set(map(int, melp["ecg_id"])):
        raise RuntimeError("CSV and MELP ecg_id sets differ")
    for index, ecg_id in enumerate(melp["ecg_id"]):
        csv_row = csv_rows[int(ecg_id)]
        if csv_row["split"] != melp["split"][index]:
            raise RuntimeError(f"Split mismatch for ecg_id={ecg_id}")
        if csv_row["filename_hr"] != melp["filename_hr"][index]:
            raise RuntimeError(f"filename_hr mismatch for ecg_id={ecg_id}")
        if not np.array_equal(
            csv_row["labels"], melp["labels"][index].astype(np.uint8)
        ):
            raise RuntimeError(f"Label mismatch for ecg_id={ecg_id}")

    tokenizer_hashes = tokenizer_small_files()
    config_basis = {
        "task": args.task,
        "checkpoint_sha256": sha256_file(checkpoint),
        "observations_sha256": sha256_file(observations_path),
        "melp_sha256": sha256_file(melp["path"]),
        "class_names": class_names,
        "observation_texts": {
            name: observations[name] for name in class_names
        },
        "tokenizer_small_file_sha256": tokenizer_hashes,
        "temperature": TEMPERATURE,
        "preprocessing_version": "wfdb500_first5000_global_minmax_swap_4_5_float32",
    }
    fingerprint = json_fingerprint(config_basis)
    output_path = output_dir / "zeta_all_splits.h5"
    evidence_path = output_dir / "evidence.h5"
    if args.resume and output_path.is_file() and evidence_path.is_file():
        output = h5py.File(output_path, "r+")
        evidence = h5py.File(evidence_path, "r+")
        if output.attrs["config_fingerprint"] != fingerprint:
            raise RuntimeError("Resume fingerprint mismatch")
        test_copy = json.loads(
            (output_dir / "test_copy_metadata.json").read_text(encoding="utf-8")
        )
        test_copy["test_rows"] = np.asarray(test_copy["test_rows"], dtype=np.int64)
    else:
        if output_path.exists() or evidence_path.exists():
            raise FileExistsError(f"Use --resume for existing output: {output_dir}")
        output, evidence = initialize_files(
            output_path,
            evidence_path,
            melp,
            class_names,
            observations,
            fingerprint,
        )
        if args.task != "sub_class_official22":
            test_copy = copy_existing_test(
                args.task, output, evidence, class_names, logger
            )
            serializable = {
                **test_copy,
                "test_rows": test_copy["test_rows"].tolist(),
            }
            write_json(output_dir / "test_copy_metadata.json", serializable)
        else:
            test_copy = {"test_rows": np.asarray([], dtype=np.int64)}

    device = torch.device(args.device)
    loaded = load_zeta_offline(
        checkpoint, ZETA_ROOT / "configs" / "config.json", device=device
    )
    projection_pooler_sha = tensor_group_sha256(loaded.model)
    text_cache_basis = {
        **config_basis,
        "language_projection_pooler_sha256": projection_pooler_sha,
        "t5_config": loaded.checkpoint_metadata["t5_config"],
    }
    text_cache_fingerprint = json_fingerprint(text_cache_basis)
    text_cache_path = output_dir / "text_embedding_cache.h5"
    text_embeddings: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    if text_cache_path.is_file():
        with h5py.File(text_cache_path, "r") as cache:
            if cache.attrs["fingerprint"] != text_cache_fingerprint:
                raise RuntimeError("Text embedding cache fingerprint mismatch")
            for class_index, name in enumerate(class_names):
                group = cache[f"class_{class_index:03d}"]
                text_embeddings[name] = (
                    group["positive_embedding"][:],
                    group["negative_embedding"][:],
                )
        logger.info("reused verified text embedding cache")
    else:
        with h5py.File(text_cache_path, "x") as cache:
            cache.attrs["fingerprint"] = text_cache_fingerprint
            create_string_dataset(cache, "class_names", class_names)
            for class_index, name in enumerate(class_names):
                positive_text = [text.lower() for text in observations[name]["P"]]
                negative_text = [text.lower() for text in observations[name]["N"]]
                positive = encode_texts(
                    loaded, positive_text, device, args.text_batch_size
                )
                negative = encode_texts(
                    loaded, negative_text, device, args.text_batch_size
                )
                text_embeddings[name] = (positive, negative)
                group = cache.create_group(f"class_{class_index:03d}")
                group.attrs["class_name"] = name
                create_string_dataset(group, "positive_observations", positive_text)
                create_string_dataset(group, "negative_observations", negative_text)
                group.create_dataset("positive_embedding", data=positive)
                group.create_dataset("negative_embedding", data=negative)
        logger.info("created fingerprinted text embedding cache")

    embedding_done = output["embedding_completed"][:]
    score_done = output["score_completed"][:]
    evidence_done = evidence["evidence_completed"][:]
    pending = np.flatnonzero(~embedding_done | ~score_done | ~evidence_done)
    failed: list[dict] = []
    test_score_consistency_max = 0.0
    logger.info(
        "task=%s total=%d pending=%d train=%d val=%d test=%d",
        args.task,
        len(melp["ecg_id"]),
        len(pending),
        melp["split"].count("train"),
        melp["split"].count("val"),
        melp["split"].count("test"),
    )
    try:
        for start in range(0, len(pending), args.batch_size):
            indices = pending[start : start + args.batch_size]
            valid_indices = []
            ecgs = []
            for index in indices:
                try:
                    ecg, _ = load_ptbxl_record(
                        PTBXL_ROOT, melp["filename_hr"][int(index)]
                    )
                    ecgs.append(ecg)
                    valid_indices.append(int(index))
                except Exception as error:
                    failed.append(
                        {
                            "ecg_id": int(melp["ecg_id"][index]),
                            "split": melp["split"][index],
                            "filename_hr": melp["filename_hr"][index],
                            "error_type": type(error).__name__,
                            "error": str(error),
                        }
                    )
                    logger.exception("WFDB read failed ecg_id=%s", melp["ecg_id"][index])
            if not valid_indices:
                continue
            embeddings = encode_ecgs(
                loaded.model, np.stack(ecgs).astype(np.float32), device
            )
            output["zeta_ecg_embedding"][valid_indices] = embeddings
            output["embedding_completed"][valid_indices] = True
            for class_index, name in enumerate(class_names):
                sim_pos, sim_neg, pair_prob, aggregate = score_class(
                    embeddings, *text_embeddings[name]
                )
                pair_count = pair_prob.shape[1]
                for local_index, target_index in enumerate(valid_indices):
                    if melp["split"][target_index] == "test" and args.task != "sub_class_official22":
                        official = float(
                            output["possibility_scores"][target_index, class_index]
                        )
                        test_score_consistency_max = max(
                            test_score_consistency_max,
                            abs(float(aggregate[local_index]) - official),
                        )
                        continue
                    evidence["raw_positive_similarities"][
                        target_index, class_index, :pair_count
                    ] = sim_pos[local_index]
                    evidence["raw_negative_similarities"][
                        target_index, class_index, :pair_count
                    ] = sim_neg[local_index]
                    evidence["pairwise_positive_probabilities"][
                        target_index, class_index, :pair_count
                    ] = pair_prob[local_index]
                    evidence["aggregated_possibility_score"][
                        target_index, class_index
                    ] = aggregate[local_index]
                    output["possibility_scores"][
                        target_index, class_index
                    ] = aggregate[local_index]
            non_test = [
                index
                for index in valid_indices
                if melp["split"][index] != "test"
                or args.task == "sub_class_official22"
            ]
            if non_test:
                output["score_completed"][non_test] = True
                evidence["evidence_completed"][non_test] = True
            output.flush()
            evidence.flush()
            logger.info("completed %d/%d", min(start + len(indices), len(pending)), len(pending))
    finally:
        embedding_done = output["embedding_completed"][:]
        score_done = output["score_completed"][:]
        evidence_done = evidence["evidence_completed"][:]
        scores = output["possibility_scores"][:]
        output.close()
        evidence.close()

    with (output_dir / "failed_records.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("ecg_id", "split", "filename_hr", "error_type", "error"),
        )
        writer.writeheader()
        writer.writerows(failed)
    if not embedding_done.all() or not score_done.all() or not evidence_done.all():
        raise RuntimeError(
            f"Incomplete task: embedding={embedding_done.sum()}/{len(embedding_done)}, "
            f"score={score_done.sum()}, evidence={evidence_done.sum()}"
        )
    if not np.isfinite(scores).all() or np.any(scores < 0) or np.any(scores > 1):
        raise RuntimeError("Invalid final possibility scores")

    test_mask = np.asarray(melp["split"]) == "test"
    test_metrics = {}
    if args.task == "sub_class_official22":
        aucs = [
            roc_auc_score(
                melp["labels"][test_mask, index],
                scores[test_mask, index],
            )
            for index in range(len(class_names))
        ]
        test_metrics = {
            "display_name": "PTB-XL Sub-class Official-Observation-22",
            "macro_auc": float(np.mean(aucs)),
            "per_class_auc": {
                name: float(auc) for name, auc in zip(class_names, aucs)
            },
            "not_a_23_class_reproduction": True,
        }
        write_json(
            output_dir / "sub_class_official22_config.json",
            {
                "original_class_count": 23,
                "current_class_count": 22,
                "excluded_class": "ISCA",
                "excluded_reason": "Official Expert-Reviewed observations are absent for ISCA.",
                "official_observation_evidence": str(
                    ZETA_REPRODUCTION_ROOT / "preflight_report.json"
                ),
                "display_name": "PTB-XL Sub-class Official-Observation-22",
                "cannot_be_presented_as_23_class_reproduction": True,
            },
        )

    if args.task != "sub_class_official22":
        source_prediction_sha_after = sha256_file(
            Path(test_copy["source_prediction_file"])
        )
        source_evidence_sha_after = sha256_file(
            Path(test_copy["source_evidence_file"])
        )
        if (
            source_prediction_sha_after
            != test_copy["source_prediction_sha256_before"]
            or source_evidence_sha_after
            != test_copy["source_evidence_sha256_before"]
        ):
            raise RuntimeError("Existing strict test outputs changed")
    else:
        source_prediction_sha_after = None
        source_evidence_sha_after = None

    config = {
        "status": "completed",
        "task": args.task,
        "base_task": BASE_TASK[args.task],
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": config_basis["checkpoint_sha256"],
        "strict_checkpoint_load": loaded.checkpoint_metadata,
        "melp_file": str(melp["path"]),
        "melp_sha256": config_basis["melp_sha256"],
        "melp_fields": melp["keys"],
        "observations_file": str(observations_path),
        "observations_sha256": config_basis["observations_sha256"],
        "tokenizer_small_file_sha256": tokenizer_hashes,
        "text_cache_fingerprint": text_cache_fingerprint,
        "language_projection_pooler_sha256": projection_pooler_sha,
        "config_fingerprint": fingerprint,
        "class_names": class_names,
        "original_class_names": original_classes,
        "excluded_classes": excluded_classes,
        "split_counts": {
            split: melp["split"].count(split)
            for split in ("train", "val", "test")
        },
        "shapes": {
            "possibility_scores": list(scores.shape),
            "zeta_ecg_embedding": [len(scores), 768],
        },
        "temperature": TEMPERATURE,
        "test_scores_copied_not_recomputed": args.task != "sub_class_official22",
        "test_copy_max_absolute_error": 0.0 if args.task != "sub_class_official22" else None,
        "test_recomputed_score_consistency_max_absolute_error": (
            test_score_consistency_max
            if args.task != "sub_class_official22"
            else None
        ),
        "source_test_prediction_sha256_after": source_prediction_sha_after,
        "source_test_evidence_sha256_after": source_evidence_sha_after,
        "failed_samples": len(failed),
        "test_metrics": test_metrics,
        "batch_size": args.batch_size,
        "started_at": started.isoformat(),
        "ended_at": datetime.now().astimezone().isoformat(),
        "elapsed_seconds": time.perf_counter() - clock,
        "offline_only": True,
        "downloads_performed": [],
        "command": " ".join([sys.executable, *sys.argv]),
    }
    write_json(output_dir / "run_config.json", config)
    logger.info(
        "DONE task=%s samples=%d consistency_max=%.9g elapsed=%.2fs",
        args.task,
        len(scores),
        test_score_consistency_max,
        config["elapsed_seconds"],
    )


if __name__ == "__main__":
    main()
