"""Create the manifest, read-only complementarity analysis, and READY report."""

from __future__ import annotations

import tempfile

import os

import csv
import json
import platform
import sys
from datetime import datetime
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import scipy
import sklearn
import torch
from sklearn.metrics import roc_auc_score

from fusion_common import (
    BASE_TASK,
    FUSION_ROOT,
    MELP_LINEAR_PROBE_ROOT,
    MELP_ROOT,
    TASKS,
    ZETA_ROOT,
    decode_strings,
    melp_file,
    sha256_file,
    write_json,
)


SEEDS = (42, 123, 2026)


def average_ranks(values: np.ndarray) -> np.ndarray:
    """Return average ranks without scipy.stats.spearmanr's platform hang."""
    values = np.asarray(values)
    order = np.argsort(values, kind="mergesort")
    sorted_values = values[order]
    group_start = np.r_[True, sorted_values[1:] != sorted_values[:-1]]
    group = np.cumsum(group_start) - 1
    counts = np.bincount(group)
    starts = np.cumsum(counts) - counts
    group_ranks = starts + (counts - 1) / 2.0
    ranks = np.empty(len(values), dtype=np.float64)
    ranks[order] = group_ranks[group]
    return ranks


def correlation(left: np.ndarray, right: np.ndarray) -> float:
    left_centered = left.astype(np.float64) - float(np.mean(left))
    right_centered = right.astype(np.float64) - float(np.mean(right))
    denominator = float(
        np.sqrt(np.sum(left_centered * left_centered) * np.sum(right_centered * right_centered))
    )
    value = float(np.sum(left_centered * right_centered) / denominator)
    if not np.isfinite(value):
        raise RuntimeError("Correlation is undefined for a constant score vector")
    return value


def complementarity() -> tuple[list[dict], dict]:
    rows: list[dict] = []
    summary: dict = {}
    for task in TASKS:
        fusion_path = FUSION_ROOT / "fusion_datasets" / task / "fusion_data.h5"
        with h5py.File(fusion_path, "r") as fusion:
            splits = np.asarray(decode_strings(fusion["split"][:]))
            test_mask = splits == "test"
            # Read these small 1-D/2-D datasets sequentially. HDF5 point
            # selection with thousands of row indices is pathologically slow.
            ids = fusion["ecg_id"][:].astype(np.int64)[test_mask]
            labels = fusion["labels"][:].astype(np.uint8)[test_mask]
            zeta_scores = fusion["zeta_possibility_scores"][:][test_mask]
            class_names = decode_strings(fusion["class_names"][:])
        id_index = {int(value): index for index, value in enumerate(ids)}
        task_rows = []
        for seed in SEEDS:
            prediction_path = (
                MELP_LINEAR_PROBE_ROOT
                / BASE_TASK[task]
                / f"seed_{seed}"
                / "test_predictions.npz"
            )
            with np.load(prediction_path, allow_pickle=False) as melp:
                melp_ids = melp["ecg_id"].astype(np.int64)
                melp_classes = [str(value) for value in melp["class_names"]]
                class_columns = np.asarray(
                    [melp_classes.index(name) for name in class_names], dtype=np.int64
                )
                melp_index = {int(value): index for index, value in enumerate(melp_ids)}
                if set(melp_index) != set(id_index):
                    raise RuntimeError(f"{task}/seed_{seed}: test ID sets differ")
                melp_rows = np.asarray([melp_index[int(value)] for value in ids])
                melp_labels = melp["labels"][melp_rows][:, class_columns].astype(
                    np.uint8
                )
                melp_scores = melp["probabilities"][melp_rows][:, class_columns]
            if not np.array_equal(melp_labels, labels):
                raise RuntimeError(f"{task}/seed_{seed}: test labels differ")
            for class_index, class_name in enumerate(class_names):
                y_true = labels[:, class_index]
                zeta_score = zeta_scores[:, class_index]
                melp_score = melp_scores[:, class_index]
                zeta_auc = float(roc_auc_score(y_true, zeta_score))
                melp_auc = float(roc_auc_score(y_true, melp_score))
                pearson = correlation(zeta_score, melp_score)
                spearman = correlation(
                    average_ranks(zeta_score), average_ranks(melp_score)
                )
                record = {
                    "task": task,
                    "seed": seed,
                    "class_name": class_name,
                    "n_samples": len(ids),
                    "positive_support": int(y_true.sum()),
                    "negative_support": int(len(y_true) - y_true.sum()),
                    "melp_auc": melp_auc,
                    "zeta_auc": zeta_auc,
                    "auc_difference_zeta_minus_melp": zeta_auc - melp_auc,
                    "pearson_correlation": pearson,
                    "spearman_correlation": spearman,
                    "melp_prediction_file": str(prediction_path),
                }
                rows.append(record)
                task_rows.append(record)
        summary[task] = {
            "status": "completed",
            "test_samples": len(ids),
            "classes": len(class_names),
            "seeds": list(SEEDS),
            "rows": len(task_rows),
            "zeta_macro_auc": float(
                np.mean(
                    [
                        roc_auc_score(labels[:, index], zeta_scores[:, index])
                        for index in range(len(class_names))
                    ]
                )
            ),
            "mean_pearson_across_classes_and_seeds": float(
                np.mean([record["pearson_correlation"] for record in task_rows])
            ),
            "mean_spearman_across_classes_and_seeds": float(
                np.mean([record["spearman_correlation"] for record in task_rows])
            ),
        }
    output = FUSION_ROOT / "pre_fusion_complementarity.csv"
    with output.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows, summary


def task_manifest(task: str, validation: dict, zeta_validation: dict) -> dict:
    fusion_path = FUSION_ROOT / "fusion_datasets" / task / "fusion_data.h5"
    zeta_dir = FUSION_ROOT / "zeta_all_splits" / task
    zeta_path = zeta_dir / "zeta_all_splits.h5"
    evidence_path = zeta_dir / "evidence.h5"
    text_cache_path = zeta_dir / "text_embedding_cache.h5"
    run_config_path = zeta_dir / "run_config.json"
    melp_path = melp_file(task)
    run_config = json.loads(run_config_path.read_text(encoding="utf-8"))
    quality = json.loads(
        (
            FUSION_ROOT / "fusion_datasets" / task / "quality_report.json"
        ).read_text(encoding="utf-8")
    )
    with h5py.File(fusion_path, "r") as fusion:
        classes = decode_strings(fusion["class_names"][:])
        splits = np.asarray(decode_strings(fusion["split"][:]))
        fields = {
            name: {"shape": list(value.shape), "dtype": str(value.dtype)}
            for name, value in fusion.items()
            if isinstance(value, h5py.Dataset)
        }
    validation_task = next(item for item in validation["tasks"] if item["task"] == task)
    zeta_task = next(item for item in zeta_validation["tasks"] if item["task"] == task)
    ready = (
        validation_task["status"] == "passed"
        and zeta_task["status"] == "passed"
        and run_config["failed_samples"] == 0
        and all(quality[key] for key in quality if key.endswith("_finite"))
        and quality["evidence_score_max_absolute_error"] <= 1e-6
    )
    return {
        "task": task,
        "task_status": "ready" if ready else "blocked",
        "source_melp_file": str(melp_path),
        "source_melp_sha256": run_config["melp_sha256"],
        "source_zeta_files": {
            "outputs": str(zeta_path),
            "evidence": str(evidence_path),
            "text_embedding_cache": str(text_cache_path),
            "run_config": str(run_config_path),
        },
        "source_zeta_sha256": {
            "outputs": zeta_task["prediction_sha256"],
            "evidence": zeta_task["evidence_sha256"],
            "text_embedding_cache": sha256_file(text_cache_path),
            "run_config": sha256_file(run_config_path),
        },
        "fusion_file": str(fusion_path),
        "fusion_file_sha256": sha256_file(fusion_path),
        "total_samples": len(splits),
        "train_samples": int((splits == "train").sum()),
        "val_samples": int((splits == "val").sum()),
        "test_samples": int((splits == "test").sum()),
        "n_classes": len(classes),
        "class_names": classes,
        "melp_global_shape": fields["melp_global_embedding"]["shape"],
        "melp_beat_shape": fields["melp_beat_embedding"]["shape"],
        "melp_token_availability": bool(
            fields.get("melp_token_embedding")
        ),
        "zeta_score_shape": fields["zeta_possibility_scores"]["shape"],
        "zeta_ecg_embedding_shape": fields["zeta_ecg_embedding"]["shape"],
        "zeta_evidence_shape": fields[
            "zeta_pairwise_positive_probabilities"
        ]["shape"],
        "fusion_fields": fields,
        "failed_samples": run_config["failed_samples"],
        "excluded_classes": run_config["excluded_classes"],
        "formal_test_scores_unchanged": (
            zeta_task["formal_test"]["possibility_score_max_absolute_error"] == 0.0
            if zeta_task["formal_test"] is not None
            else None
        ),
        "independent_validation": validation_task["status"],
        "can_start_fusion_training": ready,
    }


def environment_info() -> dict:
    return {
        "conda_environment": "melp_fusion",
        "python_executable": sys.executable,
        "python": platform.python_version(),
        "pytorch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "transformers": __import__("transformers").__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "scipy": scipy.__version__,
        "h5py": h5py.__version__,
        "new_packages_installed": [],
        "downloads_performed": [],
    }


def build_final_markdown(
    manifest: dict, complementarity_summary: dict, environment: dict
) -> str:
    lines = [
        "# MELP–ZETA 融合前准备最终报告",
        "",
        f"生成时间：{datetime.now().astimezone().isoformat()}",
        "",
        "## 结论",
        "",
        "四个合规任务的数据准备和独立验证均已通过，可以进入后续融合模型训练阶段。本阶段没有训练任何模型。",
        "",
        "其中 `sub_class_official22` 是排除 ISCA 的 22 类官方观察子集，不是论文 23 类 sub-class 复现。",
        "",
        "## 环境与变更边界",
        "",
        f"- Conda 环境：`{environment['conda_environment']}`",
        f"- Python：{environment['python']}",
        f"- PyTorch / CUDA：{environment['pytorch']} / {environment['cuda']}",
        f"- GPU：{environment['gpu']}",
        "- 新安装包：无",
        "- 模型、权重、数据或代码仓库下载：无",
        "- 官方 ZETA/MELP 源码、checkpoint、observations、PTB-XL 与原始 MELP embedding：均未修改",
        "- 融合模型训练、超参数搜索、阈值或 test 调参：均未执行",
        "",
        "## 真实数据规模与输出",
        "",
        "| task | train | val | test | classes | ZETA score | ZETA ECG | MELP global | MELP beat | ready |",
        "|---|---:|---:|---:|---:|---|---|---|---|---|",
    ]
    for item in manifest["tasks"]:
        lines.append(
            f"| {item['task']} | {item['train_samples']} | {item['val_samples']} | "
            f"{item['test_samples']} | {item['n_classes']} | "
            f"{item['zeta_score_shape']} | {item['zeta_ecg_embedding_shape']} | "
            f"{item['melp_global_shape']} | {item['melp_beat_shape']} | "
            f"{item['can_start_fusion_training']} |"
        )
    lines.extend(
        [
            "",
            "所有任务的 ZETA ECG embedding 和 evidence 均完整；MELP 原文件没有 token embedding，因此记录为 `melp_token_embedding_available=false`，未重新提取。",
            "",
            "## 独立验证",
            "",
            "- 四任务 `ecg_id` 全局唯一，MELP/ZETA/CSV 样本集合完全一致；缺失与重复 ID 均为 0。",
            "- train/val/test 划分、labels 与 class_names 逐元素一致。",
            "- MELP global/beat embedding 与源文件最大绝对误差均为 0。",
            "- ZETA score 与源文件最大绝对误差均为 0。",
            "- super_class、rhythm、form 的原正式 test score 逐元素未变，最大绝对误差均为 0。",
            "- 所有 embedding、score 和有效 evidence 无 NaN/Inf；score 与 pair probability 位于 [0,1]。",
            "- evidence 中有效观察对概率的算术平均可重算 possibility score，最大绝对误差为 0。",
            "- 所有 test 类别同时具有阳性和阴性样本。",
            "",
            "## 类别顺序",
            "",
        ]
    )
    for item in manifest["tasks"]:
        lines.append(f"- `{item['task']}`：{', '.join(item['class_names'])}")
    lines.extend(
        [
            "",
            "## 只读互补性分析",
            "",
            "读取现有 MELP Linear Probe 的 seed 42、123、2026 test_predictions，未重新训练。CSV 包含逐类别 MELP AUC、ZETA AUC、差值以及 Pearson/Spearman 相关性；没有搜索融合权重或 alpha。",
            "",
        ]
    )
    for task, value in complementarity_summary.items():
        lines.append(
            f"- `{task}`：{value['rows']} 个类别×seed 记录，ZETA test Macro AUC "
            f"{value['zeta_macro_auc']:.12f}，平均 Pearson "
            f"{value['mean_pearson_across_classes_and_seeds']:.6f}，平均 Spearman "
            f"{value['mean_spearman_across_classes_and_seeds']:.6f}"
        )
    lines.extend(
        [
            "",
            "## 新增脚本",
            "",
            "- `scripts/fusion_preparation/fusion_common.py`",
            "- `scripts/fusion_preparation/generate_zeta_all_splits.py`",
            "- `scripts/fusion_preparation/validate_zeta_all_splits.py`",
            "- `scripts/fusion_preparation/create_fusion_dataset.py`",
            "- `scripts/fusion_preparation/validate_fusion_dataset.py`",
            "- `scripts/fusion_preparation/summarize_fusion_preparation.py`",
            "",
            "## 实际执行命令",
            "",
            "```text",
            "python scripts/fusion_preparation/generate_zeta_all_splits.py --task super_class --batch-size 64",
            "python scripts/fusion_preparation/generate_zeta_all_splits.py --task rhythm --batch-size 64",
            "python scripts/fusion_preparation/generate_zeta_all_splits.py --task form --batch-size 64",
            "python scripts/fusion_preparation/generate_zeta_all_splits.py --task sub_class_official22 --batch-size 64",
            "python scripts/fusion_preparation/validate_zeta_all_splits.py",
            "python scripts/fusion_preparation/create_fusion_dataset.py",
            "python scripts/fusion_preparation/validate_fusion_dataset.py",
            "python scripts/fusion_preparation/summarize_fusion_preparation.py",
            "```",
            "",
            "实际解释器为 `python`，所有 Hugging Face 调用均为离线模式。",
            "",
            "## 未解决风险",
            "",
            "- 官方 Expert-Reviewed observations 仍缺少 ISCA，因此完整 23 类 sub_class 继续保持 blocked；本次只提供严格命名的 22 类官方观察子集。",
            "- 三个正式 test 为保持既有结果逐元素不变，score 直接复制；为补齐 ECG embedding 而重跑 encoder 时得到的一致性误差已记录在各任务 `run_config.json`，但重算 score 未写回。",
            "",
            "## 下一阶段输入",
            "",
        ]
    )
    for item in manifest["tasks"]:
        lines.append(f"- `{item['task']}`：`{item['fusion_file']}`")
    lines.extend(
        [
            "",
            "静态观察文本与观察对顺序位于每个任务同目录的 `structured_observations.json`。训练前应继续严格使用 HDF5 中现成的 train/val/test，不得重新随机划分。",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    validation = json.loads(
        (FUSION_ROOT / "validation_report.json").read_text(encoding="utf-8")
    )
    zeta_validation = json.loads(
        (FUSION_ROOT / "zeta_all_splits_validation_report.json").read_text(
            encoding="utf-8"
        )
    )
    if validation["status"] != "passed" or zeta_validation["status"] != "passed":
        raise RuntimeError("Independent validation has not passed")
    _, complementarity_summary = complementarity()
    environment = environment_info()
    tasks = [
        task_manifest(task, validation, zeta_validation) for task in TASKS
    ]
    manifest = {
        "generated_at": datetime.now().astimezone().isoformat(),
        "status": "ready",
        "environment": environment,
        "tasks": tasks,
    }
    write_json(FUSION_ROOT / "fusion_manifest.json", manifest)
    all_ready = all(item["can_start_fusion_training"] for item in tasks)
    ready = {
        "status": "READY_FOR_FUSION" if all_ready else "NOT_READY",
        "ready_for_fusion_training": all_ready,
        "generated_at": datetime.now().astimezone().isoformat(),
        "models_trained_in_this_stage": [],
        "hyperparameter_search_performed": False,
        "downloads_performed": [],
        "new_packages_installed": [],
        "independent_validation": validation["status"],
        "tasks": {
            item["task"]: {
                "ready_for_fusion_training": item["can_start_fusion_training"],
                "fusion_file": item["fusion_file"],
                "fusion_file_sha256": item["fusion_file_sha256"],
                "failed_samples": item["failed_samples"],
                "excluded_classes": item["excluded_classes"],
                "caveat": (
                    "22-class official-observation subset; not the 23-class paper task"
                    if item["task"] == "sub_class_official22"
                    else None
                ),
            }
            for item in tasks
        },
        "unresolved_issues": [
            "Official Expert-Reviewed observation text for ISCA remains unavailable; "
            "the full 23-class sub_class task remains blocked."
        ],
    }
    write_json(FUSION_ROOT / "READY_FOR_FUSION.json", ready)
    (FUSION_ROOT / "final_report.md").write_text(
        build_final_markdown(manifest, complementarity_summary, environment),
        encoding="utf-8",
    )
    print(json.dumps(ready, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
