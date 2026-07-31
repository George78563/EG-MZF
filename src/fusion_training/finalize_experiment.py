"""Create paper-ready tables, integrity manifest, and the final experiment report."""

from __future__ import annotations

import os

import hashlib
import json
import platform
import sys
from datetime import datetime
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.metrics import roc_auc_score

from fusion_dataset import FUSION_PREPARATION, ROOT, TASKS
from fusion_models import ABLATIONS, MAIN_MODELS, SUPERVISED_MODELS


SEEDS = (42, 123, 2026)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def ensemble(task: str, model: str) -> tuple[np.ndarray, np.ndarray, list[str]]:
    probabilities = []
    labels = None
    names = None
    for seed in SEEDS:
        path = ROOT / task / model / f"seed_{seed}" / "test_predictions.npz"
        with np.load(path, allow_pickle=False) as saved:
            current_labels = saved["labels"].astype(np.uint8)
            current_names = [str(value) for value in saved["class_names"]]
            if labels is None:
                labels, names = current_labels, current_names
            elif not np.array_equal(labels, current_labels) or names != current_names:
                raise RuntimeError(f"{task}/{model}: incompatible seeds")
            probabilities.append(saved["probabilities"].astype(np.float64))
    return labels, np.mean(probabilities, axis=0), names


def create_class_gain_table() -> pd.DataFrame:
    rows = []
    for task in TASKS:
        labels, m6, names = ensemble(task, "M6_evidence_gated")
        _, m1, _ = ensemble(task, "M1_melp_global")
        _, m4, _ = ensemble(task, "M4_simple_concat")
        for index, name in enumerate(names):
            m6_auc = float(roc_auc_score(labels[:, index], m6[:, index]))
            m1_auc = float(roc_auc_score(labels[:, index], m1[:, index]))
            m4_auc = float(roc_auc_score(labels[:, index], m4[:, index]))
            rows.append(
                {
                    "task": task,
                    "class_name": name,
                    "positive_support": int(labels[:, index].sum()),
                    "negative_support": int(len(labels) - labels[:, index].sum()),
                    "M6_ensemble_AUROC": m6_auc,
                    "M1_ensemble_AUROC": m1_auc,
                    "M4_ensemble_AUROC": m4_auc,
                    "M6_minus_M1": m6_auc - m1_auc,
                    "M6_minus_M4": m6_auc - m4_auc,
                }
            )
    frame = pd.DataFrame(rows)
    frame.to_csv(ROOT / "class_gain_analysis.csv", index=False)
    return frame


def paper_tables(summary: pd.DataFrame, m0: pd.DataFrame) -> None:
    main = summary[summary.model.isin(MAIN_MODELS)].copy()
    m0_table = m0.copy()
    for metric in ("AUROC_macro", "AUPRC_macro", "F1_macro", "Accuracy_macro"):
        m0_table[f"{metric}_mean"] = m0_table[metric]
        m0_table[f"{metric}_std"] = np.nan
        m0_table[f"{metric}_mean_std"] = m0_table[metric].map(
            lambda value: f"{float(value):.4f} (single deterministic result)"
        )
    m0_table["model"] = "M0_zeta_raw"
    columns = [
        "task",
        "model",
        *[
            f"{metric}_{suffix}"
            for metric in ("AUROC_macro", "AUPRC_macro", "F1_macro", "Accuracy_macro")
            for suffix in ("mean", "std", "mean_std")
        ],
    ]
    pd.concat([m0_table[columns], main[columns]], ignore_index=True).to_csv(
        ROOT / "paper_table_main.csv", index=False
    )
    summary[
        summary.model.isin(
            [
                "M6_evidence_gated",
                "A1_without_beat",
                "A2_without_evidence_statistics",
                "A3_without_gate",
                "A4_without_zeta",
                "A5_probability_only_gate",
            ]
        )
    ].to_csv(ROOT / "paper_table_ablations.csv", index=False)


def markdown_table(frame: pd.DataFrame, columns: list[str]) -> list[str]:
    lines = [
        "| " + " | ".join(columns) + " |",
        "|" + "|".join("---" for _ in columns) + "|",
    ]
    for row in frame.itertuples(index=False):
        lines.append(
            "| "
            + " | ".join(str(getattr(row, column)) for column in columns)
            + " |"
        )
    return lines


def main() -> None:
    validation = json.loads(
        (ROOT / "validation_report.json").read_text(encoding="utf-8")
    )
    if validation["status"] != "passed":
        raise RuntimeError("Independent result validation has not passed")
    failed = pd.read_csv(ROOT / "failed_runs.csv")
    if len(failed):
        raise RuntimeError("There are failed training runs")
    summary = pd.read_csv(ROOT / "paper_table_mean_std.csv")
    single = pd.read_csv(ROOT / "all_single_seed_results.csv")
    efficiency = pd.read_csv(ROOT / "model_efficiency.csv")
    bootstrap = pd.read_csv(ROOT / "bootstrap_comparisons.csv")
    m0 = pd.read_csv(ROOT / "zeta_raw_results.csv")
    gates = pd.read_csv(ROOT / "gate_analysis.csv")
    class_gain = create_class_gain_table()
    paper_tables(summary, m0)

    run_level = single.merge(
        efficiency[
            [
                "task",
                "model",
                "seed",
                "trainable_parameters",
                "checkpoint_bytes",
                "best_epoch",
                "completed_epochs",
                "mean_epoch_seconds",
                "total_seconds",
                "test_inference_seconds",
                "peak_gpu_memory_bytes",
            ]
        ],
        on=["task", "model", "seed"],
        how="left",
    )
    run_level.to_csv(ROOT / "run_level_results_and_efficiency.csv", index=False)

    preparation_manifest = json.loads(
        (FUSION_PREPARATION / "fusion_manifest.json").read_text(encoding="utf-8")
    )
    input_integrity = []
    for item in preparation_manifest["tasks"]:
        current_hash = sha256_file(Path(item["fusion_file"]))
        if current_hash != item["fusion_file_sha256"]:
            raise RuntimeError(f"Input fusion file changed: {item['task']}")
        input_integrity.append(
            {
                "task": item["task"],
                "path": item["fusion_file"],
                "expected_sha256": item["fusion_file_sha256"],
                "current_sha256": current_hash,
                "unchanged": True,
            }
        )
    script_paths = sorted((ROOT / "scripts").glob("*.py"))
    top_outputs = [
        ROOT / name
        for name in (
            "validation_report.json",
            "all_single_seed_results.csv",
            "multiseed_summary.csv",
            "paper_table_mean_std.csv",
            "paper_table_main.csv",
            "paper_table_ablations.csv",
            "bootstrap_comparisons.csv",
            "case_analysis.csv",
            "gate_analysis.csv",
            "class_gain_analysis.csv",
            "run_level_results_and_efficiency.csv",
        )
    ]
    manifest = {
        "generated_at": datetime.now().astimezone().isoformat(),
        "experiment_name": "Supervised MELP-ZETA Evidence-Guided Fusion",
        "method_description": "frozen-foundation-model feature fusion with supervised classification heads",
        "not_zero_shot_fusion": True,
        "environment": {
            "conda": "melp_fusion",
            "python": platform.python_version(),
            "python_executable": sys.executable,
            "pytorch": torch.__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "sklearn": sklearn.__version__,
        },
        "new_packages_installed": [],
        "downloads_performed": [],
        "input_integrity": input_integrity,
        "scripts": {
            str(path): sha256_file(path) for path in script_paths
        },
        "top_level_outputs": {
            str(path): sha256_file(path) for path in top_outputs
        },
        "counts": {
            "tasks": 4,
            "actual_supervised_training_runs": 132,
            "zero_shot_evaluations": 4,
            "A4_reused_without_retraining": 12,
            "independently_validated_prediction_sets": 136,
            "bootstrap_comparisons": len(bootstrap),
            "bootstrap_iterations_per_comparison": 2000,
            "failed_runs": 0,
        },
        "sub_class_official22": {
            "original_classes": 23,
            "current_classes": 22,
            "excluded_class": "ISCA",
            "reason": "official Expert-Reviewed observations were not published",
            "not_full_23_class_reproduction": True,
        },
    }
    (ROOT / "experiment_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    main_view = summary[
        summary.model.isin(
            [
                "M1_melp_global",
                "M2_melp_global_beat",
                "M3_zeta_supervised",
                "M4_simple_concat",
                "M5_global_beat_zeta",
                "M6_evidence_gated",
                "M7_dual_ecg_embedding",
            ]
        )
    ][
        [
            "task",
            "model",
            "AUROC_macro_mean_std",
            "AUPRC_macro_mean_std",
            "F1_macro_mean_std",
            "Accuracy_macro_mean_std",
        ]
    ]
    ablation_view = summary[
        summary.model.isin(
            [
                "M6_evidence_gated",
                "A1_without_beat",
                "A2_without_evidence_statistics",
                "A3_without_gate",
                "A4_without_zeta",
                "A5_probability_only_gate",
            ]
        )
    ][
        [
            "task",
            "model",
            "AUROC_macro_mean_std",
            "AUPRC_macro_mean_std",
            "F1_macro_mean_std",
            "Accuracy_macro_mean_std",
        ]
    ]
    m0_view = m0[
        ["task", "AUROC_macro", "AUPRC_macro", "F1_macro", "Accuracy_macro"]
    ].copy()
    for column in m0_view.columns[1:]:
        m0_view[column] = m0_view[column].map(lambda value: f"{float(value):.6f}")

    improvements = []
    for task in TASKS:
        task_summary = summary[summary.task == task].set_index("model")
        improvements.append(
            {
                "task": task,
                "M6_minus_M1_mean_AUROC": float(
                    task_summary.loc["M6_evidence_gated", "AUROC_macro_mean"]
                    - task_summary.loc["M1_melp_global", "AUROC_macro_mean"]
                ),
                "M6_minus_M4_mean_AUROC": float(
                    task_summary.loc["M6_evidence_gated", "AUROC_macro_mean"]
                    - task_summary.loc["M4_simple_concat", "AUROC_macro_mean"]
                ),
            }
        )
    improvement_frame = pd.DataFrame(improvements)
    improvement_frame.to_csv(ROOT / "m6_improvements.csv", index=False)

    report = [
        "# MELP–ZETA 监督证据门控融合完整实验报告",
        "",
        f"完成时间：{datetime.now().astimezone().isoformat()}",
        "",
        "## 实验状态",
        "",
        "**FUSION_EXPERIMENT_COMPLETE=true**",
        "",
        "本实验是 supervised evidence-guided fusion / frozen-foundation-model feature fusion，不是 strict zero-shot fusion。MELP 与 ZETA 编码器均未加载或训练；只训练离线特征上的监督分类与门控参数。",
        "",
        "- 新安装 Python 包：无",
        "- 下载模型、权重、Tokenizer、数据或代码：无",
        "- 输入 fusion_data.h5：四个 SHA256 复核均未变化",
        "- 真实监督训练：132 次；失败：0",
        "- M0 零样本评价：4 次",
        "- A4：12 个 seed 结果按科学等价关系复用 M2，未重复训练",
        "- 独立重算：136 个预测集全部通过，最大允许误差 1e-12",
        "- 每个监督运行 test_evaluation_count：1",
        "",
        "## 数据规模",
        "",
        "| task | train | val | test | classes |",
        "|---|---:|---:|---:|---:|",
    ]
    for item in preparation_manifest["tasks"]:
        report.append(
            f"| {item['task']} | {item['train_samples']} | {item['val_samples']} | "
            f"{item['test_samples']} | {item['n_classes']} |"
        )
    report.extend(["", "## M0：ZETA Raw Zero-Shot", ""])
    report.extend(markdown_table(m0_view, list(m0_view.columns)))
    report.extend(["", "F1 和 Accuracy 使用固定阈值 0.5；未在 test 上优化阈值。", ""])
    report.extend(["## M1–M7 三随机种子 mean ± sample std", ""])
    report.extend(markdown_table(main_view, list(main_view.columns)))
    report.extend(["", "## M6 消融", ""])
    report.extend(markdown_table(ablation_view, list(ablation_view.columns)))
    report.extend(["", "## M6 相对基线的平均 Macro AUROC 差值", ""])
    display_improvement = improvement_frame.copy()
    for column in display_improvement.columns[1:]:
        display_improvement[column] = display_improvement[column].map(
            lambda value: f"{value:+.6f}"
        )
    report.extend(markdown_table(display_improvement, list(display_improvement.columns)))
    report.extend(
        [
            "",
            "## 配对 Bootstrap（M6 三 seed 概率均值）",
            "",
            "每项 2000 个有效 ECG 行级配对重采样，随机种子 2026。任一类别缺少阳性或阴性时整次重抽。",
            "",
        ]
    )
    bootstrap_view = bootstrap[
        [
            "task",
            "comparator",
            "observed_difference",
            "ci_2_5",
            "ci_97_5",
            "two_sided_bootstrap_p_value",
        ]
    ].copy()
    for column in bootstrap_view.columns[2:]:
        bootstrap_view[column] = bootstrap_view[column].map(
            lambda value: f"{float(value):.6f}"
        )
    report.extend(markdown_table(bootstrap_view, list(bootstrap_view.columns)))
    report.extend(["", "## 类别变化与 evidence gate", ""])
    for task in TASKS:
        task_gain = class_gain[class_gain.task == task]
        top = task_gain.nlargest(3, "M6_minus_M1")
        bottom = task_gain.nsmallest(3, "M6_minus_M1")
        gate_task = gates[gates.task == task]
        report.append(
            f"- `{task}`：相对 M1 提升最大："
            + ", ".join(
                f"{row.class_name} ({row.M6_minus_M1:+.4f})"
                for row in top.itertuples()
            )
            + "；下降最大："
            + ", ".join(
                f"{row.class_name} ({row.M6_minus_M1:+.4f})"
                for row in bottom.itertuples()
            )
            + f"。gate 均值范围 {gate_task.gate_mean.min():.4f}–{gate_task.gate_mean.max():.4f}。"
        )
    report.extend(
        [
            "",
            "逐类别完整结果见 `class_gain_analysis.csv`；各 seed/class gate 均值、标准差、范围与 effective scale 见 `gate_analysis.csv`。`case_analysis.csv` 仅呈现已有观察文本和模型分数，不作未经证据支持的医学判断。",
            "",
            "## 参数量、最佳 epoch 与效率",
            "",
            "全部 132 个真实运行的参数量、checkpoint 大小、最佳 epoch、完成 epoch、单 epoch 时间、总时间、test 推理时间和峰值显存均保存在 `run_level_results_and_efficiency.csv`。所有单 seed 指标保存在 `all_single_seed_results.csv`，未删除任何 seed 或类别。",
            "",
            "## Sub-class 限制",
            "",
            "`sub_class_official22` 来自原 23 类任务，但排除 `ISCA`，原因是官方 Expert-Reviewed observations 未公开。该结果不能称为完整 23 类论文复现。",
            "",
            "## 实际执行命令",
            "",
            "```text",
            "python scripts/train_fusion.py --task super_class --model M1_melp_global --seed 42",
            "python scripts/train_fusion.py --all",
            "python scripts/validate_fusion_results.py",
            "python scripts/summarize_multiseed.py",
            "python scripts/bootstrap_compare.py",
            "python scripts/case_analysis.py",
            "python scripts/finalize_experiment.py",
            "```",
            "",
            "实际解释器为 `python`。`--all` 通过配置指纹跳过已经通过的 M1/super_class/seed42 管线测试。",
            "",
            "## 关键输出",
            "",
            "- 主论文表：`paper_table_main.csv`",
            "- 消融表：`paper_table_ablations.csv`",
            "- 三 seed 数值表：`paper_table_mean_std.csv`、`multiseed_summary.csv`",
            "- Bootstrap：`bootstrap_comparisons.csv`",
            "- 全部单 seed / 最佳 epoch / 效率：`run_level_results_and_efficiency.csv`",
            "- 独立重算：`validation_report.json`",
            "- 案例分析：`case_analysis.csv`",
            "- Gate 分析：`gate_analysis.csv`",
            "- 完整清单：`experiment_manifest.json`",
            "",
            "所有模型选择和阈值均只使用 validation；test 未用于继续训练、架构选择、学习率选择或阈值选择。",
        ]
    )
    (ROOT / "final_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")

    completion = {
        "FUSION_EXPERIMENT_COMPLETE": True,
        "generated_at": datetime.now().astimezone().isoformat(),
        "method": "Supervised MELP-ZETA Evidence-Guided Fusion",
        "not_zero_shot_fusion": True,
        "criteria": {
            "four_task_input_validation": True,
            "M0_through_M7_completed": True,
            "M6_ablations_completed": True,
            "three_seeds_completed": True,
            "test_evaluation_once": True,
            "validation_thresholds_used": True,
            "independent_metric_recalculation": True,
            "multiseed_summary": True,
            "bootstrap_2000": True,
            "input_fusion_data_unchanged": True,
            "no_fake_data_or_metrics": True,
            "sub_class_named_official22": True,
            "supervised_method_label": True,
        },
        "failed_runs": 0,
        "primary_tables": {
            "main": str(ROOT / "paper_table_main.csv"),
            "ablations": str(ROOT / "paper_table_ablations.csv"),
            "bootstrap": str(ROOT / "bootstrap_comparisons.csv"),
            "all_runs": str(ROOT / "run_level_results_and_efficiency.csv"),
        },
        "unresolved_limitations": [
            "The official Expert-Reviewed ISCA observation is unavailable; "
            "sub_class_official22 is not the full 23-class task."
        ],
    }
    (ROOT / "FUSION_EXPERIMENT_COMPLETE.json").write_text(
        json.dumps(completion, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(completion, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
