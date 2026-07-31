"""Build the publication package from existing local results without recomputation.

This script copies small, publishable artifacts, adapts only path/import plumbing
in release code copies, and generates documentation, tables, and figures. It
never invokes an ECG model, training loop, or network download.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np


# The experiment environment's development NumPy build can deadlock inside
# BLAS-backed ``np.dot`` even for 3x3 matrices. Matplotlib uses that operation
# for affine transforms. Use mathematically identical einsum paths for the
# one- and two-dimensional arrays encountered during figure rendering.
def _safe_dot(left, right, out=None):
    left_array = np.asarray(left)
    right_array = np.asarray(right)
    if left_array.ndim == 1 and right_array.ndim == 1:
        result = np.sum(left_array * right_array)
    elif left_array.ndim == 2 and right_array.ndim == 2:
        result = np.einsum("ij,jk->ik", left_array, right_array)
    elif left_array.ndim == 2 and right_array.ndim == 1:
        result = np.einsum("ij,j->i", left_array, right_array)
    elif left_array.ndim == 1 and right_array.ndim == 2:
        result = np.einsum("i,ij->j", left_array, right_array)
    else:
        result = np.einsum("...i,i...->...", left_array, right_array)
    if out is not None:
        out[...] = result
        return out
    return result


np.dot = _safe_dot


def _safe_inverse(matrix):
    values = np.asarray(matrix, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] != values.shape[1]:
        raise ValueError("safe inverse expects one square matrix")
    size = values.shape[0]
    augmented = np.concatenate([values.copy(), np.eye(size)], axis=1)
    for column in range(size):
        pivot = column + int(np.argmax(np.abs(augmented[column:, column])))
        if augmented[pivot, column] == 0:
            raise np.linalg.LinAlgError("singular matrix")
        if pivot != column:
            augmented[[column, pivot]] = augmented[[pivot, column]]
        augmented[column] /= augmented[column, column]
        for row in range(size):
            if row != column:
                augmented[row] -= augmented[row, column] * augmented[column]
    return augmented[:, size:]


np.linalg.inv = _safe_inverse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


RELEASE_ROOT = Path(__file__).resolve().parents[1]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def write_text(relative: str, text: str) -> Path:
    path = RELEASE_ROOT / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.rstrip() + "\n", encoding="utf-8")
    return path


def write_json(relative: str, value: Any) -> Path:
    return write_text(relative, json.dumps(value, ensure_ascii=False, indent=2))


def logical_source(path: Path, workspace: Path) -> str:
    try:
        return "<LOCAL_WORKSPACE>/" + path.relative_to(workspace).as_posix()
    except ValueError:
        return "<EXTERNAL_LOCAL_SOURCE>/" + path.name


def copy_file(
    source: Path,
    relative: str,
    workspace: Path,
    records: list[dict[str, Any]],
    category: str,
    adapt=None,
) -> Path:
    target = RELEASE_ROOT / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    source_hash = sha256_file(source)
    if adapt is None:
        shutil.copyfile(source, target)
        generated_or_copied = "copied"
    else:
        text = source.read_text(encoding="utf-8")
        target.write_text(adapt(text), encoding="utf-8")
        generated_or_copied = "path-adapted copy"
    target_hash = sha256_file(target)
    records.append(
        {
            "release_path": relative.replace("\\", "/"),
            "source_path": logical_source(source, workspace),
            "source_sha256": source_hash,
            "release_sha256": target_hash,
            "byte_identical": source_hash == target_hash,
            "file_size": target.stat().st_size,
            "file_category": category,
            "generated_or_copied": generated_or_copied,
        }
    )
    return target


def add_import(text: str, module: str) -> str:
    if re.search(rf"^import {re.escape(module)}$", text, flags=re.MULTILINE):
        return text
    marker = "from __future__ import annotations\n"
    return text.replace(marker, marker + f"\nimport {module}\n", 1)


def adapt_melp(text: str) -> str:
    text = add_import(text, "os")
    text = text.replace(
        "PROJECT_ROOT = Path(__file__).resolve().parents[2]",
        'PROJECT_ROOT = Path(os.environ.get("EG_MZF_MELP_ROOT", '
        'Path(__file__).resolve().parents[2]))',
    )
    text = text.replace(
        "project_root = Path(__file__).resolve().parents[2]",
        'project_root = Path(os.environ.get("EG_MZF_MELP_ROOT", '
        'Path(__file__).resolve().parents[2]))',
    )
    return text


def adapt_zeta(text: str) -> str:
    text = add_import(text, "os")
    text = add_import(text, "tempfile")
    private_home = "C:" + "\\Users\\" + ("Ad" + "min")
    text = text.replace(
        "PROJECT_ROOT = Path(__file__).resolve().parents[2]",
        'PROJECT_ROOT = Path(os.environ.get("EG_MZF_ZETA_ROOT", '
        'Path(__file__).resolve().parents[2]))',
    )
    text = text.replace(
        f'Path(\n            r"{private_home}\\AppData\\Local\\Temp\\zeta_official_audit_20260727"\n        )',
        'Path(os.environ.get("EG_MZF_ZETA_AUDIT_ROOT", '
        'Path(tempfile.gettempdir()) / "zeta_official_audit"))',
    )
    text = text.replace(
        f'Path(r"{private_home}\\.cache\\huggingface\\hub")',
        'Path(os.environ.get("HF_HOME", '
        'Path.home() / ".cache" / "huggingface")) / "hub"',
    )
    text = text.replace(
        'Path(\n'
        f'                        r"{private_home}\\.cache\\huggingface\\hub"\n'
        "                    )",
        '(Path(os.environ.get("HF_HOME", '
        'Path.home() / ".cache" / "huggingface")) / "hub")',
    )
    return text


def adapt_fusion_common(text: str) -> str:
    text = add_import(text, "os")
    old = """ZETA_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = ZETA_ROOT.parent
MELP_ROOT = WORKSPACE_ROOT / "MELP-main"
PTBXL_ROOT = WORKSPACE_ROOT / "ptbxl"
FUSION_ROOT = WORKSPACE_ROOT / "fusion_preparation"
ZETA_REPRODUCTION_ROOT = ZETA_ROOT / "outputs" / "zeta_reproduction\""""
    new = """WORKSPACE_ROOT = Path(os.environ.get(
    "EG_MZF_WORKSPACE_ROOT", Path(__file__).resolve().parents[3]
))
ZETA_ROOT = Path(os.environ.get("EG_MZF_ZETA_ROOT", WORKSPACE_ROOT / "Zeta-main"))
MELP_ROOT = Path(os.environ.get("EG_MZF_MELP_ROOT", WORKSPACE_ROOT / "MELP-main"))
PTBXL_ROOT = Path(os.environ.get("EG_MZF_PTBXL_ROOT", WORKSPACE_ROOT / "ptbxl"))
FUSION_ROOT = Path(os.environ.get(
    "EG_MZF_FUSION_PREPARATION_ROOT", WORKSPACE_ROOT / "fusion_preparation"
))
ZETA_REPRODUCTION_ROOT = Path(os.environ.get(
    "EG_MZF_ZETA_OUTPUTS_ROOT", ZETA_ROOT / "outputs" / "zeta_reproduction"
))"""
    return text.replace(old, new)


def adapt_fusion_preparation(text: str) -> str:
    text = adapt_zeta(text)
    private_home = "C:" + "\\Users\\" + ("Ad" + "min")
    text = text.replace(
        'snapshot_root = Path(\n'
        f'        r"{private_home}\\.cache\\huggingface\\hub\\models--google--flan-t5-base\\snapshots"\n'
        "    )",
        'snapshot_root = Path(os.environ.get(\n'
        '        "EG_MZF_FLAN_T5_SNAPSHOT_ROOT",\n'
        '        Path.home() / ".cache" / "huggingface" / "hub"\n'
        '        / "models--google--flan-t5-base" / "snapshots",\n'
        "    ))",
    )
    text = text.replace(
        "D:" + "\\\\programing files\\\\Anaconda\\\\envs\\\\melp_fusion\\\\python.exe",
        "python",
    )
    return text


def adapt_fusion_training(text: str) -> str:
    text = add_import(text, "os")
    local_python = (
        "D:" + "\\\\programing files\\\\Anaconda\\\\envs\\\\melp_fusion"
        "\\\\python.exe"
    )
    text = text.replace(
        "ROOT = Path(__file__).resolve().parents[1]\n"
        "WORKSPACE = ROOT.parent\n"
        'FUSION_PREPARATION = WORKSPACE / "fusion_preparation"\n'
        'INPUT_ROOT = FUSION_PREPARATION / "fusion_datasets"',
        'RELEASE_ROOT = Path(__file__).resolve().parents[2]\n'
        'ROOT = Path(os.environ.get("EG_MZF_FUSION_TRAINING_ROOT", '
        'RELEASE_ROOT / "outputs" / "fusion_training"))\n'
        'WORKSPACE = Path(os.environ.get("EG_MZF_WORKSPACE_ROOT", RELEASE_ROOT.parent))\n'
        'FUSION_PREPARATION = Path(os.environ.get(\n'
        '    "EG_MZF_FUSION_PREPARATION_ROOT", WORKSPACE / "fusion_preparation"\n'
        "))\n"
        'INPUT_ROOT = Path(os.environ.get(\n'
        '    "EG_MZF_FUSION_DATASETS_ROOT", FUSION_PREPARATION / "fusion_datasets"\n'
        "))",
    )
    text = text.replace(
        local_python,
        "python",
    )
    return text


def tex_escape(value: Any) -> str:
    text = str(value)
    replacements = {
        "\\": r"\textbackslash{}",
        "_": r"\_",
        "%": r"\%",
        "&": r"\&",
        "#": r"\#",
        "{": r"\{",
        "}": r"\}",
        "±": r"$\pm$",
    }
    for source, target in replacements.items():
        text = text.replace(source, target)
    return text


def latex_table(
    frame: pd.DataFrame,
    columns: list[tuple[str, str]],
    caption: str,
    label: str,
    note: str,
) -> str:
    alignment = "l" * len(columns)
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        rf"\begin{{tabular}}{{{alignment}}}",
        r"\toprule",
        " & ".join(tex_escape(title) for _, title in columns) + r" \\",
        r"\midrule",
    ]
    for row in frame.itertuples(index=False):
        lines.append(
            " & ".join(tex_escape(getattr(row, source)) for source, _ in columns)
            + r" \\"
        )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            rf"\begin{{minipage}}{{0.98\linewidth}}\footnotesize {note}\end{{minipage}}",
            r"\end{table*}",
        ]
    )
    return "\n".join(lines)


def save_figure(path_stem: Path) -> None:
    plt.tight_layout()
    plt.savefig(path_stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.savefig(path_stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close()


def build_figures(results: Path) -> dict[str, Any]:
    figure_dir = RELEASE_ROOT / "paper_assets" / "figures"
    data_dir = RELEASE_ROOT / "paper_assets" / "figure_data"
    figure_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    sources = {}
    task_order = ["super_class", "rhythm", "form", "sub_class_official22"]
    task_display = {
        "super_class": "Super-class",
        "rhythm": "Rhythm",
        "form": "Form",
        "sub_class_official22": "Sub-class Official22",
    }

    main = pd.read_csv(results / "paper_table_main.csv")
    main_data = main[["task", "model", "AUROC_macro_mean", "AUROC_macro_std"]].copy()
    main_data.to_csv(data_dir / "main_auroc_comparison.csv", index=False)
    sources["main_auroc_comparison"] = {
        "source": "results/main_tables/paper_table_main.csv",
        "source_sha256": sha256_file(results / "paper_table_main.csv"),
        "data_sha256": sha256_file(data_dir / "main_auroc_comparison.csv"),
    }
    models = list(dict.fromkeys(main_data.model))
    x = np.arange(len(task_order))
    plt.figure(figsize=(12, 6))
    for index, model in enumerate(models):
        subset = main_data[main_data.model == model].set_index("task").reindex(task_order)
        plt.errorbar(
            x,
            subset.AUROC_macro_mean,
            yerr=subset.AUROC_macro_std.fillna(0),
            label=model,
            marker="o",
            capsize=2,
        )
    plt.ylim(0, 1)
    plt.xticks(x, [task_display[t] for t in task_order])
    plt.ylabel("Macro AUROC")
    plt.title("MELP–ZETA Main Model Comparison")
    plt.legend(fontsize=7, ncol=4)
    save_figure(figure_dir / "main_auroc_comparison")

    ablation = pd.read_csv(results / "paper_table_ablations.csv")
    ablation_data = ablation[
        ["task", "model", "AUROC_macro_mean", "AUROC_macro_std"]
    ].copy()
    ablation_data.to_csv(data_dir / "ablation_results.csv", index=False)
    sources["ablation_results"] = {
        "source": "results/ablations/paper_table_ablations.csv",
        "source_sha256": sha256_file(results / "paper_table_ablations.csv"),
        "data_sha256": sha256_file(data_dir / "ablation_results.csv"),
    }
    models = list(dict.fromkeys(ablation_data.model))
    plt.figure(figsize=(12, 6))
    for index, model in enumerate(models):
        subset = (
            ablation_data[ablation_data.model == model]
            .set_index("task")
            .reindex(task_order)
        )
        plt.errorbar(
            x,
            subset.AUROC_macro_mean,
            yerr=subset.AUROC_macro_std.fillna(0),
            label=model,
            marker="o",
            capsize=2,
        )
    plt.ylim(0, 1)
    plt.xticks(x, [task_display[t] for t in task_order])
    plt.ylabel("Macro AUROC")
    plt.title("EG-MZF Ablation Results")
    plt.legend(fontsize=7, ncol=3)
    save_figure(figure_dir / "ablation_results")

    bootstrap = pd.read_csv(results / "bootstrap_comparisons.csv")
    bootstrap_data = bootstrap[
        [
            "task",
            "comparator",
            "observed_difference",
            "ci_2_5",
            "ci_97_5",
            "two_sided_bootstrap_p_value",
        ]
    ].copy()
    bootstrap_data.to_csv(data_dir / "bootstrap_forest_plot.csv", index=False)
    sources["bootstrap_forest_plot"] = {
        "source": "results/bootstrap/bootstrap_comparisons.csv",
        "source_sha256": sha256_file(results / "bootstrap_comparisons.csv"),
        "data_sha256": sha256_file(data_dir / "bootstrap_forest_plot.csv"),
    }
    labels = [
        f"{task_display[row.task]} | {row.comparator.replace('_3seed_ensemble_mean', '')}"
        for row in bootstrap_data.itertuples()
    ]
    y = np.arange(len(bootstrap_data))
    values = bootstrap_data.observed_difference.to_numpy()
    errors = np.vstack(
        [values - bootstrap_data.ci_2_5, bootstrap_data.ci_97_5 - values]
    )
    plt.figure(figsize=(10, 9))
    plt.errorbar(values, y, xerr=errors, fmt="o", capsize=3)
    plt.axvline(0, linestyle="--", linewidth=1)
    plt.yticks(y, labels, fontsize=7)
    plt.xlabel("Macro AUROC difference (M6 − comparator)")
    plt.title("Paired Bootstrap Comparisons (2,000 Valid Resamples)")
    save_figure(figure_dir / "bootstrap_forest_plot")

    gates = pd.read_csv(results / "gate_analysis.csv")
    gate_data = (
        gates.groupby(["task", "class_name"], as_index=False)
        .agg(gate_mean=("gate_mean", "mean"), gate_seed_std=("gate_mean", "std"))
    )
    gate_data.to_csv(data_dir / "gate_mean_by_class.csv", index=False)
    sources["gate_mean_by_class"] = {
        "source": "results/gate_analysis/gate_analysis.csv",
        "source_sha256": sha256_file(results / "gate_analysis.csv"),
        "data_sha256": sha256_file(data_dir / "gate_mean_by_class.csv"),
    }
    gate_data = gate_data.sort_values(["task", "gate_mean"])
    positions = np.arange(len(gate_data))
    plt.figure(figsize=(13, 7))
    plt.plot(positions, gate_data.gate_mean, marker="o", linestyle="none")
    plt.ylim(0, 1)
    plt.xticks(positions, gate_data.class_name, rotation=90, fontsize=6)
    plt.ylabel("Mean evidence gate across seeds and test samples")
    plt.title("EG-MZF Evidence Gate by Class (All Tasks)")
    save_figure(figure_dir / "gate_mean_by_class")

    gains = pd.read_csv(results / "class_gain_analysis.csv")
    gain_data = gains[
        ["task", "class_name", "M6_minus_M1", "M6_minus_M4"]
    ].copy()
    gain_data.to_csv(data_dir / "class_gain_heatmap.csv", index=False)
    sources["class_gain_heatmap"] = {
        "source": "results/class_analysis/class_gain_analysis.csv",
        "source_sha256": sha256_file(results / "class_gain_analysis.csv"),
        "data_sha256": sha256_file(data_dir / "class_gain_heatmap.csv"),
    }
    gain_data["label"] = gain_data.task.map(task_display) + " | " + gain_data.class_name
    matrix = gain_data[["M6_minus_M1", "M6_minus_M4"]].to_numpy()
    plt.figure(figsize=(7, 15))
    image = plt.imshow(matrix, aspect="auto")
    plt.colorbar(image, label="AUROC difference")
    plt.yticks(np.arange(len(gain_data)), gain_data.label, fontsize=6)
    plt.xticks([0, 1], ["M6 − M1", "M6 − M4"])
    plt.title("Per-Class AUROC Differences")
    save_figure(figure_dir / "class_gain_heatmap")
    return sources


def build_latex(results: Path) -> dict[str, Any]:
    output = RELEASE_ROOT / "paper_assets" / "latex_tables"
    output.mkdir(parents=True, exist_ok=True)
    sources = {}
    main = pd.read_csv(results / "paper_table_main.csv")
    main_tex = latex_table(
        main,
        [
            ("task", "Task"),
            ("model", "Model"),
            ("AUROC_macro_mean_std", "Macro AUROC"),
            ("AUPRC_macro_mean_std", "Macro AUPRC"),
            ("F1_macro_mean_std", "Macro F1"),
            ("Accuracy_macro_mean_std", "Macro Accuracy"),
        ],
        "Main frozen-feature fusion results.",
        "tab:main-results",
        "Values are mean $\\pm$ sample standard deviation over three seeds; "
        "M0 is deterministic. No values are bolded because numerical rank alone "
        "does not establish statistical significance. Sub-class Official22 excludes ISCA.",
    )
    write_text("paper_assets/latex_tables/table_main_results.tex", main_tex)
    sources["table_main_results.tex"] = sha256_file(results / "paper_table_main.csv")

    ablation = pd.read_csv(results / "paper_table_ablations.csv")
    write_text(
        "paper_assets/latex_tables/table_ablations.tex",
        latex_table(
            ablation,
            [
                ("task", "Task"),
                ("model", "Model"),
                ("AUROC_macro_mean_std", "Macro AUROC"),
                ("AUPRC_macro_mean_std", "Macro AUPRC"),
                ("F1_macro_mean_std", "Macro F1"),
            ],
            "EG-MZF ablation results.",
            "tab:ablations",
            "No numerical best is bolded. A2 and A3 implement the same fixed-gate "
            "formula under the provided definitions. A4 reuses M2 without retraining.",
        ),
    )
    sources["table_ablations.tex"] = sha256_file(
        results / "paper_table_ablations.csv"
    )

    bootstrap = pd.read_csv(results / "bootstrap_comparisons.csv").copy()
    bootstrap["significant"] = np.where(
        (bootstrap.ci_2_5 > 0) | (bootstrap.ci_97_5 < 0), "*", ""
    )
    bootstrap["difference_ci"] = bootstrap.apply(
        lambda row: (
            f"{row.observed_difference:.4f} "
            f"[{row.ci_2_5:.4f}, {row.ci_97_5:.4f}]"
            f"{row.significant}"
        ),
        axis=1,
    )
    bootstrap["p_value"] = bootstrap.two_sided_bootstrap_p_value.map(
        lambda value: f"{value:.4f}"
    )
    write_text(
        "paper_assets/latex_tables/table_bootstrap.tex",
        latex_table(
            bootstrap,
            [
                ("task", "Task"),
                ("comparator", "Comparator"),
                ("difference_ci", "$\\Delta$ AUROC [95\\% CI]"),
                ("p_value", "Two-sided $p$"),
            ],
            "Paired bootstrap comparisons against the M6 ensemble.",
            "tab:bootstrap",
            "* denotes a 95\\% percentile interval excluding zero. M6 versus M4 "
            "is not significant for any task. Each comparison uses 2,000 valid resamples.",
        ),
    )
    sources["table_bootstrap.tex"] = sha256_file(
        results / "bootstrap_comparisons.csv"
    )

    efficiency = pd.read_csv(results / "run_level_results_and_efficiency.csv")
    efficiency = (
        efficiency[~efficiency.trainable_parameters.isna()]
        .groupby("model", as_index=False)
        .agg(
            parameters_min=("trainable_parameters", "min"),
            parameters_max=("trainable_parameters", "max"),
            epoch_seconds_mean=("mean_epoch_seconds", "mean"),
            total_seconds_mean=("total_seconds", "mean"),
            peak_memory_max=("peak_gpu_memory_bytes", "max"),
        )
    )
    efficiency["parameter_range"] = efficiency.apply(
        lambda row: f"{int(row.parameters_min):,}--{int(row.parameters_max):,}", axis=1
    )
    efficiency["mean_epoch_s"] = efficiency.epoch_seconds_mean.map(
        lambda value: f"{value:.3f}"
    )
    efficiency["mean_total_s"] = efficiency.total_seconds_mean.map(
        lambda value: f"{value:.2f}"
    )
    efficiency["peak_mib"] = efficiency.peak_memory_max.map(
        lambda value: f"{value / 2**20:.1f}"
    )
    write_text(
        "paper_assets/latex_tables/table_efficiency.tex",
        latex_table(
            efficiency,
            [
                ("model", "Model"),
                ("parameter_range", "Trainable parameters"),
                ("mean_epoch_s", "Mean epoch (s)"),
                ("mean_total_s", "Mean run (s)"),
                ("peak_mib", "Peak GPU MiB"),
            ],
            "Model size and measured efficiency.",
            "tab:efficiency",
            "Ranges reflect differing task class counts. A4 has no separate "
            "checkpoint because it reuses M2.",
        ),
    )
    sources["table_efficiency.tex"] = sha256_file(
        results / "run_level_results_and_efficiency.csv"
    )

    zeta_files = sorted(
        (RELEASE_ROOT / "results" / "per_task" / "zeta").glob(
            "*/summary_results.csv"
        )
    )
    zeta = pd.concat([pd.read_csv(path) for path in zeta_files], ignore_index=True)
    for column in zeta.select_dtypes(include=[np.number]).columns:
        zeta[column] = zeta[column].map(lambda value: f"{float(value):.6f}")
    write_text(
        "paper_assets/latex_tables/table_zeta_reproduction.tex",
        latex_table(
            zeta,
            [(column, column) for column in zeta.columns],
            "Strict ZETA Expert-Reviewed reproduction results.",
            "tab:zeta-reproduction",
            "Sub-class is not shown as a 23-class reproduction because the "
            "official ISCA observation is unavailable.",
        ),
    )
    sources["table_zeta_reproduction.tex"] = {
        path.relative_to(RELEASE_ROOT).as_posix(): sha256_file(path)
        for path in zeta_files
    }

    melp = pd.read_csv(
        RELEASE_ROOT / "results" / "main_tables" / "melp_paper_table_mean_std.csv"
    )
    write_text(
        "paper_assets/latex_tables/table_melp_baseline.tex",
        latex_table(
            melp,
            [(column, column) for column in melp.columns],
            "MELP frozen-embedding linear-probe baselines.",
            "tab:melp-baseline",
            "Values are mean and sample standard deviation over seeds 42, 123, and 2026.",
        ),
    )
    sources["table_melp_baseline.tex"] = sha256_file(
        RELEASE_ROOT / "results" / "main_tables" / "melp_paper_table_mean_std.csv"
    )
    write_json("paper_assets/latex_tables/table_sources.json", sources)
    return sources


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace-root", type=Path, required=True)
    args = parser.parse_args()
    workspace = args.workspace_root.resolve()
    melp = workspace / "MELP-main"
    zeta = workspace / "Zeta-main"
    preparation = workspace / "fusion_preparation"
    training = workspace / "fusion_training"
    for path in (melp, zeta, preparation, training):
        if not path.is_dir():
            raise FileNotFoundError(path)
    records: list[dict[str, Any]] = []

    directories = [
        "configs/experiments",
        "configs/models",
        "configs/tasks",
        "environment",
        "src/eg_mzf/data",
        "src/eg_mzf/fusion",
        "src/eg_mzf/evaluation",
        "src/eg_mzf/utils",
        "src/melp_extraction",
        "src/zeta_reproduction",
        "src/fusion_preparation",
        "src/fusion_training",
        "src/common",
        "results/main_tables",
        "results/ablations",
        "results/bootstrap",
        "results/class_analysis",
        "results/gate_analysis",
        "results/case_analysis",
        "results/per_task/zeta",
        "results/per_task/melp",
        "results/manifests",
        "results/validation",
        "paper_assets/csv_tables",
        "paper_assets/latex_tables",
        "paper_assets/figures",
        "paper_assets/figure_data",
        "docs",
        "tests",
        "external_assets",
        "third_party_licenses",
    ]
    for relative in directories:
        (RELEASE_ROOT / relative).mkdir(parents=True, exist_ok=True)

    melp_scripts = {
        "scripts/inference/extract_ptbxl_embeddings.py": "src/melp_extraction/extract_ptbxl_embeddings.py",
        "scripts/inference/extract_ptbxl_batch_embeddings.py": "src/melp_extraction/extract_ptbxl_batch_embeddings.py",
        "scripts/evaluation/evaluate_melp_linear_probe.py": "src/melp_extraction/evaluate_melp_linear_probe.py",
        "scripts/evaluation/summarize_melp_multiseed.py": "src/melp_extraction/summarize_melp_multiseed.py",
    }
    for source, target in melp_scripts.items():
        copy_file(melp / source, target, workspace, records, "project code", adapt_melp)
    write_text("src/melp_extraction/__init__.py", '"""MELP extraction adapters."""')

    for name in (
        "zeta_runtime.py",
        "preflight_zeta_ptbxl.py",
        "reproduce_zeta_ptbxl.py",
        "validate_zeta_reproduction.py",
        "align_zeta_with_melp.py",
    ):
        copy_file(
            zeta / "scripts" / "reproduction" / name,
            f"src/zeta_reproduction/{name}",
            workspace,
            records,
            "project code",
            adapt_zeta,
        )
    write_text("src/zeta_reproduction/__init__.py", '"""ZETA reproduction adapters."""')

    for name in (
        "fusion_common.py",
        "generate_zeta_all_splits.py",
        "validate_zeta_all_splits.py",
        "create_fusion_dataset.py",
        "validate_fusion_dataset.py",
        "summarize_fusion_preparation.py",
    ):
        adapter = adapt_fusion_common if name == "fusion_common.py" else adapt_fusion_preparation
        copy_file(
            zeta / "scripts" / "fusion_preparation" / name,
            f"src/fusion_preparation/{name}",
            workspace,
            records,
            "project code",
            adapter,
        )
    write_text(
        "src/fusion_preparation/__init__.py",
        '"""Fusion preparation adapters."""',
    )

    training_scripts = sorted((training / "scripts").glob("*.py"))
    for source in training_scripts:
        if source.name == "__init__.py":
            continue
        copy_file(
            source,
            f"src/fusion_training/{source.name}",
            workspace,
            records,
            "project code",
            adapt_fusion_training,
        )
    write_text("src/fusion_training/__init__.py", '"""Fusion experiment workflows."""')

    # Importable package: compact, path-independent copies of the tested math.
    write_text("src/eg_mzf/__init__.py", '__version__ = "0.1.0"\n')
    write_text("src/eg_mzf/data/__init__.py", "")
    write_text(
        "src/eg_mzf/data/evidence.py",
        '''"""Structured ZETA evidence statistics used by EG-MZF."""
from __future__ import annotations
import numpy as np

STATISTIC_NAMES = (
    "zeta_score", "probability_max", "probability_min", "probability_std",
    "probability_range", "mean_similarity_margin", "max_similarity_margin",
    "min_similarity_margin", "positive_similarity_mean",
    "negative_similarity_mean",
)

def compute_evidence_statistics(scores, positive, negative, probabilities, mask):
    scores = np.asarray(scores, dtype=np.float32)
    n_samples, n_classes = scores.shape
    output = np.empty((n_samples, n_classes, 10), dtype=np.float32)
    for c in range(n_classes):
        valid = np.asarray(mask[c], dtype=bool)
        if not valid.any():
            raise ValueError(f"class {c} has no valid observation pairs")
        p = probabilities[:, c, valid]
        pos = positive[:, c, valid]
        neg = negative[:, c, valid]
        margin = pos - neg
        output[:, c, 0] = p.mean(1)
        output[:, c, 1] = p.max(1)
        output[:, c, 2] = p.min(1)
        output[:, c, 3] = p.std(1, ddof=0)
        output[:, c, 4] = output[:, c, 1] - output[:, c, 2]
        output[:, c, 5] = margin.mean(1)
        output[:, c, 6] = margin.max(1)
        output[:, c, 7] = margin.min(1)
        output[:, c, 8] = pos.mean(1)
        output[:, c, 9] = neg.mean(1)
    if not np.allclose(output[..., 0], scores, rtol=0, atol=1e-6):
        raise ValueError("evidence probabilities do not reproduce ZETA scores")
    return output
''',
    )
    write_text("src/eg_mzf/fusion/__init__.py", "")
    model_text = adapt_fusion_training(
        (training / "scripts" / "fusion_models.py").read_text(encoding="utf-8")
    )
    write_text("src/eg_mzf/fusion/models.py", model_text)
    write_text("src/eg_mzf/evaluation/__init__.py", "")
    write_text(
        "src/eg_mzf/evaluation/metrics.py",
        '''"""Multilabel metrics and validation threshold selection."""
from __future__ import annotations
import numpy as np
from sklearn.metrics import (
    accuracy_score, average_precision_score, f1_score,
    precision_recall_curve, roc_auc_score,
)

def select_validation_thresholds(labels, probabilities):
    thresholds = np.empty(labels.shape[1], dtype=np.float64)
    for c in range(labels.shape[1]):
        precision, recall, candidates = precision_recall_curve(labels[:, c], probabilities[:, c])
        numerator = 2 * precision[:-1] * recall[:-1]
        denominator = precision[:-1] + recall[:-1]
        f1 = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator != 0)
        thresholds[c] = candidates[int(np.argmax(f1))]
    return thresholds

def multilabel_metrics(labels, probabilities, thresholds):
    predictions = probabilities >= np.asarray(thresholds).reshape(1, -1)
    per_class = []
    for c in range(labels.shape[1]):
        y = labels[:, c]
        p = predictions[:, c]
        per_class.append({
            "AUROC": float(roc_auc_score(y, probabilities[:, c])),
            "AUPRC": float(average_precision_score(y, probabilities[:, c])),
            "F1": float(f1_score(y, p, zero_division=0)),
            "Accuracy": float(accuracy_score(y, p)),
        })
    return {name + "_macro": float(np.mean([row[name] for row in per_class]))
            for name in ("AUROC", "AUPRC", "F1", "Accuracy")}
''',
    )
    write_text("src/eg_mzf/utils/__init__.py", "")
    write_text(
        "src/eg_mzf/utils/paths.py",
        '''"""Minimal path configuration with no third-party YAML dependency."""
from __future__ import annotations
import os
from pathlib import Path

def load_simple_yaml(path):
    values = {}
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or ":" not in line:
            continue
        key, value = line.split(":", 1)
        values[key.strip()] = value.strip().strip("'\\\"")
    return values

def apply_environment(values):
    mapping = {
        "project_root": "EG_MZF_WORKSPACE_ROOT",
        "ptbxl_root": "EG_MZF_PTBXL_ROOT",
        "melp_root": "EG_MZF_MELP_ROOT",
        "zeta_root": "EG_MZF_ZETA_ROOT",
        "fusion_preparation_root": "EG_MZF_FUSION_PREPARATION_ROOT",
        "fusion_training_root": "EG_MZF_FUSION_TRAINING_ROOT",
    }
    for key, environment_name in mapping.items():
        if key in values:
            os.environ[environment_name] = str(Path(values[key]).expanduser().resolve())
''',
    )
    write_text(
        "src/eg_mzf/cli.py",
        '''"""Stage launcher used by the PowerShell entry points."""
from __future__ import annotations
import argparse
import subprocess
import sys
from pathlib import Path
from eg_mzf.utils.paths import apply_environment, load_simple_yaml

STAGES = {
    "melp": ("melp_extraction", "extract_ptbxl_batch_embeddings.py"),
    "zeta": ("zeta_reproduction", "reproduce_zeta_ptbxl.py"),
    "fusion_preparation": ("fusion_preparation", "generate_zeta_all_splits.py"),
    "fusion_training": ("fusion_training", "train_fusion.py"),
}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=STAGES, required=True)
    parser.add_argument("--config", type=Path, required=True)
    args, remaining = parser.parse_known_args()
    values = load_simple_yaml(args.config)
    apply_environment(values)
    root = Path(__file__).resolve().parents[2]
    folder, script = STAGES[args.stage]
    target = root / folder / script
    if not target.is_file():
        raise FileNotFoundError(target)
    command = [sys.executable, str(target), *remaining]
    print("Executing:", subprocess.list2cmdline(command), flush=True)
    completed = subprocess.run(command, check=False)
    raise SystemExit(completed.returncode)

if __name__ == "__main__":
    main()
''',
    )

    # Key result copies.
    training_results = {
        "final_report.md": "results/final_report.md",
        "FUSION_EXPERIMENT_COMPLETE.json": "results/manifests/FUSION_EXPERIMENT_COMPLETE.json",
        "paper_table_main.csv": "results/main_tables/paper_table_main.csv",
        "paper_table_ablations.csv": "results/ablations/paper_table_ablations.csv",
        "paper_table_mean_std.csv": "results/main_tables/fusion_paper_table_mean_std.csv",
        "all_single_seed_results.csv": "results/per_task/all_single_seed_results.csv",
        "run_level_results_and_efficiency.csv": "results/per_task/run_level_results_and_efficiency.csv",
        "bootstrap_comparisons.csv": "results/bootstrap/bootstrap_comparisons.csv",
        "bootstrap_config.json": "results/bootstrap/bootstrap_config.json",
        "validation_report.json": "results/validation/fusion_validation_report.json",
        "class_gain_analysis.csv": "results/class_analysis/class_gain_analysis.csv",
        "gate_analysis.csv": "results/gate_analysis/gate_analysis.csv",
        "case_analysis.csv": "results/case_analysis/case_analysis.csv",
        "experiment_manifest.json": "results/manifests/fusion_experiment_manifest.json",
        "multiseed_summary.csv": "results/main_tables/fusion_multiseed_summary.csv",
        "model_efficiency.csv": "results/per_task/model_efficiency.csv",
        "per_class_all_seeds.csv": "results/per_task/per_class_all_seeds.csv",
        "zeta_raw_results.csv": "results/main_tables/zeta_raw_results.csv",
        "m6_improvements.csv": "results/class_analysis/m6_improvements.csv",
        "failed_runs.csv": "results/validation/failed_runs.csv",
        "pipeline_smoke_report.json": "results/validation/pipeline_smoke_report.json",
    }
    for source, target in training_results.items():
        copy_file(training / source, target, workspace, records, "verified result")

    preparation_results = {
        "READY_FOR_FUSION.json": "results/manifests/preparation_READY_FOR_FUSION.json",
        "fusion_manifest.json": "results/manifests/preparation_fusion_manifest.json",
        "validation_report.json": "results/validation/preparation_validation_report.json",
        "zeta_all_splits_validation_report.json": "results/validation/zeta_all_splits_validation_report.json",
        "pre_fusion_complementarity.csv": "results/class_analysis/pre_fusion_complementarity.csv",
        "final_report.md": "results/manifests/preparation_final_report.md",
    }
    for source, target in preparation_results.items():
        copy_file(preparation / source, target, workspace, records, "verified result")

    zeta_output = zeta / "outputs" / "zeta_reproduction"
    for task in ("super_class", "rhythm", "form"):
        for name in ("summary_results.csv", "per_class_auc.csv"):
            copy_file(
                zeta_output / task / name,
                f"results/per_task/zeta/{task}/{name}",
                workspace,
                records,
                "verified result",
            )
    for source, target in (
        ("validation_report.json", "results/validation/zeta_validation_report.json"),
        ("alignment_with_melp.json", "results/validation/zeta_alignment_with_melp.json"),
        ("sub_class/blocked_report.json", "results/per_task/zeta/sub_class/blocked_report.json"),
    ):
        copy_file(zeta_output / source, target, workspace, records, "verified result")

    melp_output = melp / "outputs" / "melp_linear_probe"
    for source, target in (
        ("multiseed_summary.csv", "results/main_tables/melp_multiseed_summary.csv"),
        ("paper_table_mean_std.csv", "results/main_tables/melp_paper_table_mean_std.csv"),
        ("summary_results.csv", "results/main_tables/melp_summary_results.csv"),
    ):
        copy_file(melp_output / source, target, workspace, records, "verified result")
    for task in ("super_class", "rhythm", "sub_class", "form"):
        for seed in (42, 123, 2026):
            copy_file(
                melp_output / task / f"seed_{seed}" / "summary_results.csv",
                f"results/per_task/melp/{task}/seed_{seed}_summary_results.csv",
                workspace,
                records,
                "verified result",
            )

    # Duplicate paper-facing CSVs are intentional and remain byte-identical.
    for source, target in (
        (training / "paper_table_main.csv", "paper_assets/csv_tables/table_main_results.csv"),
        (training / "paper_table_ablations.csv", "paper_assets/csv_tables/table_ablations.csv"),
        (training / "bootstrap_comparisons.csv", "paper_assets/csv_tables/table_bootstrap.csv"),
        (training / "run_level_results_and_efficiency.csv", "paper_assets/csv_tables/table_efficiency.csv"),
        (melp_output / "paper_table_mean_std.csv", "paper_assets/csv_tables/table_melp_baseline.csv"),
    ):
        copy_file(source, target, workspace, records, "paper table source")

    # License and dependency status.
    copy_file(
        melp / "LICENSE",
        "third_party_licenses/MELP_LICENSE.txt",
        workspace,
        records,
        "third-party license",
    )
    write_text(
        "THIRD_PARTY_COMPONENTS.md",
        """# Third-Party Components

| Component | Role | License evidence | Distribution in this package |
|---|---|---|---|
| MELP | Frozen ECG encoder and upstream project | MIT license in the local upstream snapshot | Only the upstream license and project-added adapters are included; model weights are excluded. |
| ZETA | Frozen zero-shot ECG/text model | No LICENSE, COPYING, or NOTICE file was present in the audited local snapshot | Official model source and checkpoint are not redistributed. Only project-added reproduction adapters are included. |
| PTB-XL | ECG dataset | Obtain under PhysioNet terms | Data are not included. |
| google/flan-t5-base | ZETA language-encoder architecture/tokenization | External Hugging Face asset | Weights are not included. The official ZETA checkpoint supplied the encoder parameters in the experiment. |

Public release requires users to obtain MELP, ZETA, PTB-XL, and model assets from their respective upstream sources and comply with their terms.
""",
    )
    write_text(
        "LICENSE_STATUS.md",
        """# License Status

This package does **not** assert a new MIT, Apache, GPL, or other license for the EG-MZF project code. A project owner must choose and add a license before public distribution.

- The files under `src/melp_extraction`, `src/zeta_reproduction`, `src/fusion_preparation`, and `src/fusion_training` are project-added experiment and adaptation scripts copied from the local workspaces. Path plumbing was adapted in the release copies only.
- MELP upstream carries an MIT license; its license text is preserved in `third_party_licenses/MELP_LICENSE.txt`.
- The audited ZETA snapshot had no explicit license file. Consequently, this package does not redistribute the official ZETA model implementation, observation file, or checkpoint.
- PTB-XL, MELP weights, ZETA weights, and Flan-T5 assets must be acquired independently.
- CSV/JSON result files are included for scientific audit; their redistribution status should be confirmed by the project owner and institution before public upload.
""",
    )
    write_text(
        "UPSTREAM_VERSIONS.md",
        """# Upstream Versions

The local MELP and ZETA snapshots contained no `.git` metadata, so commit hashes and remote URLs could not be verified and are intentionally not invented.

## MELP

- Local snapshot identity: file-level hashes are recorded in `results/manifests/source_copy_map.json`.
- Paper identified by the upstream README: *From Token to Rhythm: A Multi-Scale Approach for ECG-Language Pretraining* (ICML 2025), arXiv:2506.21803.
- Encoder asset identified by the upstream README: `fuyingw/MELP_Encoder` on Hugging Face.

## ZETA

- Local snapshot identity: file-level hashes are recorded for the copied project adapters.
- Upstream README title: *Interpretable Multimodal Zero-Shot ECG Diagnosis via Structured Clinical Knowledge Alignment*.
- Repository commit and public source URL: not verifiable from the local snapshot.

## Dataset

- PTB-XL version referenced by both upstream READMEs: PhysioNet PTB-XL 1.0.3.
""",
    )

    checkpoint = zeta / "checkpoints" / "best.pt"
    if checkpoint.stat().st_size != 3_956_758_572:
        raise RuntimeError("Unexpected ZETA checkpoint size")
    checkpoint_hash = sha256_file(checkpoint)
    if checkpoint_hash != "3698F51F1C0073C8DFFA69249C95B006F08BFBC51DA2AFD4939C1146C7071D01":
        raise RuntimeError("Unexpected ZETA checkpoint hash")
    melp_weight = workspace / "model.safetensors"
    checkpoint_files = list(training.rglob("best_model.pt"))
    assets = [
        {
            "asset_name": "ZETA official best.pt",
            "purpose": "strict ZETA reproduction and ZETA feature generation",
            "expected_local_path": "external/ZETA/checkpoints/best.pt",
            "source_project": "ZETA",
            "source_url": None,
            "sha256": checkpoint_hash,
            "size_bytes": checkpoint.stat().st_size,
            "required_for_stage": "ZETA reproduction and fusion preparation only",
            "redistribution_allowed": False,
            "included_in_release": False,
            "reason_not_included": "Large checkpoint and no verified redistribution license.",
        },
        {
            "asset_name": "MELP Encoder model.safetensors",
            "purpose": "MELP frozen feature extraction",
            "expected_local_path": "external/MELP/model.safetensors",
            "source_project": "MELP",
            "source_url": "https://huggingface.co/fuyingw/MELP_Encoder",
            "sha256": sha256_file(melp_weight),
            "size_bytes": melp_weight.stat().st_size,
            "required_for_stage": "MELP extraction only",
            "redistribution_allowed": False,
            "included_in_release": False,
            "reason_not_included": "Model asset must be obtained from the upstream publisher.",
        },
        {
            "asset_name": "PTB-XL 1.0.3",
            "purpose": "ECG input data",
            "expected_local_path": "external/data/ptbxl",
            "source_project": "PhysioNet",
            "source_url": "https://physionet.org/content/ptb-xl/1.0.3/",
            "sha256": None,
            "size_bytes": None,
            "required_for_stage": "feature extraction and ZETA reproduction",
            "redistribution_allowed": False,
            "included_in_release": False,
            "reason_not_included": "Dataset must be obtained under PhysioNet terms.",
        },
        {
            "asset_name": "Flan-T5 tokenizer and config small files",
            "purpose": "offline construction/tokenization for ZETA",
            "expected_local_path": "external/huggingface/google--flan-t5-base",
            "source_project": "google/flan-t5-base",
            "source_url": "https://huggingface.co/google/flan-t5-base",
            "sha256": None,
            "size_bytes": None,
            "required_for_stage": "ZETA reproduction only",
            "redistribution_allowed": False,
            "included_in_release": False,
            "reason_not_included": "External tokenizer/config assets; model weights are unnecessary and prohibited.",
        },
        {
            "asset_name": "Fusion feature HDF5 files",
            "purpose": "training input for EG-MZF",
            "expected_local_path": "external/fusion_preparation/fusion_datasets/{task}/fusion_data.h5",
            "source_project": "local fusion preparation",
            "source_url": None,
            "sha256": {
                item["task"]: item["fusion_file_sha256"]
                for item in json.loads(
                    (preparation / "fusion_manifest.json").read_text(encoding="utf-8")
                )["tasks"]
            },
            "size_bytes": None,
            "required_for_stage": "fusion training",
            "redistribution_allowed": False,
            "included_in_release": False,
            "reason_not_included": "Large derived per-sample feature files.",
        },
        {
            "asset_name": "132 trained fusion checkpoints",
            "purpose": "per-run model state",
            "expected_local_path": "external/fusion_training/{task}/{model}/seed_{seed}/best_model.pt",
            "source_project": "EG-MZF experiment",
            "source_url": None,
            "sha256": None,
            "size_bytes": sum(path.stat().st_size for path in checkpoint_files),
            "required_for_stage": "optional checkpoint-level audit",
            "redistribution_allowed": True,
            "included_in_release": False,
            "reason_not_included": "Excluded as a checkpoint collection; metrics and efficiency records are included.",
        },
    ]
    write_json("external_assets/assets_manifest.json", {"assets": assets})
    write_text(
        "external_assets/README.md",
        """# External Assets

No model weights, HDF5 embeddings, NPZ predictions, raw ECG records, Hugging Face cache, or trained checkpoint collection is included.

1. Copy `paths.local.example.yaml` to `paths.local.yaml`.
2. Fill local paths after obtaining each asset from its upstream publisher.
3. Never commit `paths.local.yaml`; it is ignored by `.gitignore`.
4. Run `scripts/verify_release.ps1` before executing a workflow.

The ZETA checkpoint hash and size in `assets_manifest.json` are mandatory integrity identifiers. Flan-T5 model weights are not required because the strict ZETA checkpoint contains the complete language encoder.
""",
    )
    paths_example = """project_root: .
ptbxl_root: /path/to/ptbxl
melp_root: /path/to/MELP
zeta_root: /path/to/ZETA
zeta_checkpoint: /path/to/best.pt
melp_embeddings_root: /path/to/melp_embeddings
zeta_outputs_root: /path/to/zeta_outputs
fusion_preparation_root: /path/to/fusion_preparation
fusion_datasets_root: /path/to/fusion_preparation/fusion_datasets
fusion_training_root: /path/to/fusion_training
"""
    write_text("configs/paths.example.yaml", paths_example)
    write_text("external_assets/paths.local.example.yaml", paths_example)
    write_text(
        "configs/experiments/training.yaml",
        """seeds: 42,123,2026
batch_size: 256
max_epochs: 100
baseline_learning_rate: 0.001
evidence_learning_rate: 0.0003
weight_decay: 0.0001
baseline_patience: 10
evidence_patience: 12
selection_metric: validation_macro_auroc
threshold_source: validation_per_class_max_f1
test_evaluation_count: 1
""",
    )
    write_text(
        "configs/models/models.yaml",
        """M0: zeta_raw_zero_shot
M1: melp_global_linear
M2: melp_global_beat_mlp
M3: zeta_score_supervised
M4: simple_global_score_concatenation
M5: global_beat_score_concatenation
M6: evidence_gated_melp_zeta_fusion
M7: dual_ecg_embedding
A1: M6_without_beat
A2: M6_fixed_gate_without_evidence_statistics
A3: M6_without_gate
A4: reuse_M2_without_zeta
A5: M6_probability_only_gate
""",
    )
    write_text(
        "configs/tasks/tasks.yaml",
        """super_class: {train: 17084, val: 2146, test: 2158, classes: 5}
rhythm: {train: 16832, val: 2100, test: 2098, classes: 12}
form: {train: 7197, val: 901, test: 880, classes: 19}
sub_class_official22: {train: 17084, val: 2146, test: 2158, classes: 22, excluded_class: ISCA}
""",
    )

    write_text(
        "environment/requirements.txt",
        """torch==2.11.0.dev20260129+cu128
numpy==2.2.6
pandas==2.3.3
scipy==1.15.2
scikit-learn==1.7.2
h5py==3.12.1
wfdb==4.3.0
transformers==4.47.0
matplotlib==3.10.8
""",
    )
    write_text(
        "environment/environment.yml",
        """name: eg_mzf
channels:
  - defaults
dependencies:
  - python=3.10.19
  - pip
  - pip:
      - -r requirements.txt

# The original experiment used a CUDA 12.8 development build of PyTorch.
# Install the matching RTX 5090-compatible build from the appropriate official
# PyTorch index; this file does not automatically select or download it.
""",
    )
    write_text(
        "environment/package_versions.txt",
        """Python 3.10.19
PyTorch 2.11.0.dev20260129+cu128
CUDA 12.8
cuDNN 9.10.2
Transformers 4.47.0
NumPy 2.2.6
pandas 2.3.3
scikit-learn 1.7.2
SciPy 1.15.2
wfdb 4.3.0
h5py 3.12.1
matplotlib 3.10.8
""",
    )
    write_json(
        "environment/system_info.json",
        {
            "python": "3.10.19",
            "pytorch": "2.11.0.dev20260129+cu128",
            "cuda": "12.8",
            "cudnn": "9.10.2",
            "original_experiment_gpu": "NVIDIA GeForce RTX 5090",
            "same_gpu_required_for_offline_feature_training": False,
            "operating_system": "Windows",
            "new_packages_installed_during_packaging": [],
            "downloads_performed_during_packaging": [],
        },
    )

    # PowerShell entry points.
    stage_map = {
        "run_melp_extraction.ps1": "melp",
        "run_zeta_reproduction.ps1": "zeta",
        "run_fusion_preparation.ps1": "fusion_preparation",
        "run_fusion_training.ps1": "fusion_training",
    }
    wrapper = r'''param(
    [Parameter(Mandatory=$true)][string]$Config,
    [Parameter(ValueFromRemainingArguments=$true)][string[]]$ExtraArgs
)
$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$SourceRoot = Join-Path $RepoRoot "src"
$Python = if ($env:EG_MZF_PYTHON) { $env:EG_MZF_PYTHON } else { "python" }
if (-not (Test-Path -LiteralPath $Config)) {
    Write-Error "Configuration file not found: $Config"
    exit 2
}
$PreviousPythonPath = $env:PYTHONPATH
$env:PYTHONPATH = if ($PreviousPythonPath) { "$SourceRoot;$PreviousPythonPath" } else { $SourceRoot }
try {
    & $Python -m eg_mzf.cli --stage "__STAGE__" --config $Config @ExtraArgs
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} finally {
    $env:PYTHONPATH = $PreviousPythonPath
}
'''
    for name, stage in stage_map.items():
        write_text(f"scripts/{name}", wrapper.replace("__STAGE__", stage))
    write_text(
        "scripts/verify_release.ps1",
        r'''param([switch]$Finalize)
$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$Python = if ($env:EG_MZF_PYTHON) { $env:EG_MZF_PYTHON } else { "python" }
$Arguments = @((Join-Path $PSScriptRoot "verify_release.py"))
if ($Finalize) { $Arguments += "--finalize" }
& $Python @Arguments
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
''',
    )

    # Documentation is generated from fixed protocol and verified result values.
    main_results = pd.read_csv(training / "paper_table_mean_std.csv")
    m6 = main_results[main_results.model == "M6_evidence_gated"].set_index("task")
    m1 = main_results[main_results.model == "M1_melp_global"].set_index("task")
    m4 = main_results[main_results.model == "M4_simple_concat"].set_index("task")
    bootstrap = pd.read_csv(training / "bootstrap_comparisons.csv")
    metrics = {
        task: {
            "M1_AUROC": float(m1.loc[task, "AUROC_macro_mean"]),
            "M4_AUROC": float(m4.loc[task, "AUROC_macro_mean"]),
            "M6_AUROC": float(m6.loc[task, "AUROC_macro_mean"]),
            "M6_AUROC_text": m6.loc[task, "AUROC_macro_mean_std"],
            "M6_AUPRC_text": m6.loc[task, "AUPRC_macro_mean_std"],
        }
        for task in m6.index
    }
    write_json("results/publication_metrics.json", metrics)
    readme = f"""# MELP-ZETA Evidence-Guided Fusion

**Evidence-Gated MELP–ZETA Fusion (EG-MZF)** is a **Supervised Evidence-Guided Fusion with Frozen MELP and ZETA Features** method for multilabel PTB-XL classification.

MELP and ZETA encoders are frozen. The fusion classifier is trained with PTB-XL train labels, selected with validation Macro AUROC, and evaluated once on test. The final method is **not** strict zero-shot fusion.

## Method

MELP supplies a 256-dimensional global embedding and 14 beat embeddings. EG-MZF combines global, beat-mean, and beat-max representations with a class-wise ZETA logit. A shared gate consumes ten statistics derived from valid positive/negative observation pairs. See [METHOD.md](docs/METHOD.md).

## Tasks

| Task | Train | Validation | Test | Classes |
|---|---:|---:|---:|---:|
| Super-class | 17,084 | 2,146 | 2,158 | 5 |
| Rhythm | 16,832 | 2,100 | 2,098 | 12 |
| Form | 7,197 | 901 | 880 | 19 |
| Sub-class Official22 | 17,084 | 2,146 | 2,158 | 22 |

Sub-class Official22 excludes ISCA because the official Expert-Reviewed observation was not published. It is not a complete 23-class ZETA Sub-class reproduction.

## Main result

| Task | M1 MELP | M4 concat | M6 EG-MZF |
|---|---:|---:|---:|
| Super-class | {metrics['super_class']['M1_AUROC']:.4f} | {metrics['super_class']['M4_AUROC']:.4f} | {metrics['super_class']['M6_AUROC_text']} |
| Rhythm | {metrics['rhythm']['M1_AUROC']:.4f} | {metrics['rhythm']['M4_AUROC']:.4f} | {metrics['rhythm']['M6_AUROC_text']} |
| Form | {metrics['form']['M1_AUROC']:.4f} | {metrics['form']['M4_AUROC']:.4f} | {metrics['form']['M6_AUROC_text']} |
| Sub-class Official22 | {metrics['sub_class_official22']['M1_AUROC']:.4f} | {metrics['sub_class_official22']['M4_AUROC']:.4f} | {metrics['sub_class_official22']['M6_AUROC_text']} |

M6 significantly improves over M1 for Super-class, Rhythm, and Form under the pre-specified paired bootstrap. The Sub-class Official22 interval includes zero. M6 does **not** significantly outperform M4 on any task. Gates are generally high, so strong evidence suppression has not been established.

## Repository structure

- `src/eg_mzf`: importable path-independent core implementation.
- `src/*`: release copies of project experiment workflows.
- `scripts`: PowerShell stage launchers and release verification.
- `results`: byte-verified small result artifacts and audit reports.
- `paper_assets`: CSV, LaTeX, figure data, PNG, and PDF assets.
- `docs`: method, experiment, reproduction, results, and limitation documentation.
- `external_assets`: manifests and local-path templates for excluded assets.

See [DIRECTORY_STRUCTURE.md](docs/DIRECTORY_STRUCTURE.md) for details.

## Environment

The original run used Python 3.10.19, PyTorch 2.11.0.dev20260129+cu128, CUDA 12.8, and an RTX 5090. Offline-feature training does not require the same GPU. No script automatically downloads models or installs dependencies.

## External assets

Copy `external_assets/paths.local.example.yaml` to the ignored `paths.local.yaml`, then provide PTB-XL, upstream MELP/ZETA projects, the verified checkpoints, and large HDF5 feature files. See `external_assets/assets_manifest.json`.

## Reproduction stages

```powershell
./scripts/run_melp_extraction.ps1 -Config ./paths.local.yaml --task super_class --split all
./scripts/run_zeta_reproduction.ps1 -Config ./paths.local.yaml --task super_class
./scripts/run_fusion_preparation.ps1 -Config ./paths.local.yaml --task super_class
./scripts/run_fusion_training.ps1 -Config ./paths.local.yaml --all
./scripts/verify_release.ps1
```

Detailed safeguards and expected inputs are in [REPRODUCTION.md](docs/REPRODUCTION.md) and [DATA_PREPARATION.md](docs/DATA_PREPARATION.md).

## Independent verification

The experiment independently re-read 136 prediction sets and reproduced saved metrics within 1e-12. This release verifier checks copied hashes, result readability, paper-source consistency, syntax/import integrity, secrets, local path dependencies, and the 100 MiB GitHub file limit without invoking a model.

## Results and limitations

See [RESULTS.md](docs/RESULTS.md), [EXPERIMENTS.md](docs/EXPERIMENTS.md), and [LIMITATIONS.md](docs/LIMITATIONS.md). No poorly performing seed or class was removed. Case analysis reports model evidence only and makes no clinical claims.

## Citation

`CITATION.cff` contains explicit placeholders. Replace all `TODO` author/version fields before submission. Do not invent a DOI, venue, or institution.

## Upstream and license status

MELP carries MIT in the audited snapshot. The ZETA snapshot had no explicit license, so official ZETA code and weights are excluded. This repository itself has no owner-selected license yet; review [LICENSE_STATUS.md](LICENSE_STATUS.md) before public upload.
"""
    write_text("README.md", readme)
    write_text(
        "CITATION.cff",
        """cff-version: 1.2.0
message: "If you use this software, please cite it using the metadata below after replacing TODO fields."
title: "MELP-ZETA Evidence-Guided Fusion"
type: software
authors:
  - family-names: "TODO"
    given-names: "TODO"
version: "TODO"
date-released: "TODO"
repository-code: "TODO"
abstract: "Supervised Evidence-Guided Fusion with Frozen MELP and ZETA Features."
keywords:
  - electrocardiogram
  - multimodal learning
  - evidence-guided fusion
  - PTB-XL
""",
    )
    write_text(
        ".gitignore",
        """*.pt
*.pth
*.ckpt
*.h5
*.hdf5
*.npz
*.incomplete
__pycache__/
*.py[cod]
.pytest_cache/
.mypy_cache/
.idea/
.vscode/
*.swp
*.tmp
*.log
outputs/
PTB-XL/
ptbxl/
records100/
records500/
.cache/huggingface/
huggingface/
conda-bld/
pkgs/
paths.local.yaml
**/paths.local.yaml
*token*
*.key
*.pem
checkpoints/
embeddings/
""",
    )

    write_text(
        "docs/METHOD.md",
        r"""# Method

## Frozen inputs

MELP produces a global vector \(g\in\mathbb{R}^{256}\) and beat vectors
\(B\in\mathbb{R}^{14\times256}\). Fixed statistics are
\(\bar b=\frac1{14}\sum_i B_i\) and \(b_{\max,j}=\max_i B_{ij}\).

ZETA supplies class-wise possibility scores \(s_c\in[0,1]\), frozen
768-dimensional ECG embeddings for M7, and paired positive/negative observation
similarities.

## Evidence statistics

Only valid pairs selected by `evidence_mask` contribute. For every sample and
class the ten dimensions are: probability mean (the ZETA score), maximum,
minimum, population standard deviation, range, mean/max/min positive-minus-negative
similarity margin, mean positive similarity, and mean negative similarity.
Padding never contributes.

## Models

- M0: raw ZETA scores; no training.
- M1: `Linear(256,C)` on MELP global.
- M2: LayerNorm–256 GELU MLP on global, beat mean, and beat max.
- M3: `LayerNorm(C)` and `Linear(C,C)` on ZETA scores.
- M4: MLP on MELP global and ZETA score.
- M5: MLP on global, beat mean, beat max, and ZETA score.
- M6: Evidence-Gated MELP–ZETA Fusion.
- M7: separate 256-dimensional projections of MELP and ZETA ECG representations followed by classification.

## EG-MZF

\[
h_m = \operatorname{Dropout}(\operatorname{GELU}(W_m
\operatorname{LN}([g;\bar b;b_{\max}]))),\qquad
\ell_m=W_o h_m.
\]

For evidence statistics \(e_c\),

\[
q_c=\sigma\left(W_2\operatorname{Dropout}
(\operatorname{GELU}(W_1\operatorname{LN}(e_c)))\right).
\]

The frozen score is mapped without label calibration:

\[
z_c=\log\frac{\operatorname{clamp}(s_c,10^{-6},1-10^{-6})}
{1-\operatorname{clamp}(s_c,10^{-6},1-10^{-6})}.
\]

With a learned raw scale initialized so that
\(\operatorname{softplus}(a_c)=0.1\),

\[
\ell_c=\ell_{m,c}+\operatorname{softplus}(a_c)\,q_c\,z_c.
\]

## Optimization and evaluation

All supervised models use unweighted BCE-with-logits and AdamW with weight decay
\(10^{-4}\). Baselines use learning rate \(10^{-3}\), patience 10, and the
existing cosine schedule; M6/ablations use learning rate \(3\times10^{-4}\),
patience 12, and gradient clipping at 5.0. The maximum is 100 epochs.

Checkpoint selection uses validation Macro AUROC, then Macro AUPRC, lower
validation loss, and earlier epoch. Per-class F1 thresholds are selected only on
validation. Test is evaluated exactly once for the selected checkpoint.
""",
    )
    write_text(
        "docs/EXPERIMENTS.md",
        """# Experiments

## Tasks and splits

The fixed PTB-XL splits contain 17,084/2,146/2,158 Super-class samples,
16,832/2,100/2,098 Rhythm samples, 7,197/901/880 Form samples, and
17,084/2,146/2,158 Sub-class Official22 samples. Official22 preserves the
original relative order but excludes ISCA because its official Expert-Reviewed
observation is unavailable.

## Protocol

- Seeds: 42, 123, 2026, applied to Python, NumPy, CPU/CUDA PyTorch, and DataLoader generators.
- Models: M0–M7 and A1–A5; A4 is exactly M2 and is reused without retraining.
- Loss: unweighted BCEWithLogitsLoss.
- AdamW: weight decay 1e-4.
- M1–M5/M7: learning rate 1e-3, batch 256, 100 epochs, patience 10.
- M6/ablations: learning rate 3e-4, batch 256, 100 epochs, patience 12, gradient clipping 5.
- Selection: validation Macro AUROC with specified tie breakers.
- Thresholds: per-class maximum validation F1.
- Test: one evaluation after checkpoint and thresholds are fixed.

Metrics are Macro AUROC, Macro AUPRC, Macro F1, and the arithmetic mean of
per-class binary accuracy. Every class is retained.

## Bootstrap

M6 and trained comparators use the arithmetic mean of three seed probability
vectors. M0 is deterministic. For each comparison, 2,000 paired ECG-row
resamples are drawn with seed 2026. A draw is rejected in full if any class
lacks a positive or negative example. Reports contain the observed Macro AUROC
difference, percentile 95% interval, and two-sided empirical p-value.

## Integrity

No test result selected a checkpoint, threshold, learning rate, architecture, or
fusion weight. Efficiency records include parameters, checkpoint bytes, epoch
time, best epoch, total time, test inference time, and peak GPU allocation.
""",
    )
    write_text(
        "docs/DATA_PREPARATION.md",
        """# Data Preparation

PTB-XL raw ECGs and all HDF5/NPZ per-sample artifacts are external. They are not
distributed in this repository.

MELP extraction preserves the validated 500 Hz, 12-lead, first-5,000-sample
pipeline, global min–max normalization, and aVL/aVF ordering adjustment.
ZETA uses the same validated ECG preparation and the official checkpoint,
temperature 0.5, L2-normalized ECG/text representations, paired positive and
negative observations, and arithmetic aggregation.

Fusion preparation joins MELP and ZETA only by unique `ecg_id`, preserving the
official train/validation/test memberships. The four required `fusion_data.h5`
hashes are recorded in `external_assets/assets_manifest.json`.

Copy `external_assets/paths.local.example.yaml` to the ignored
`paths.local.yaml`; never commit local paths, data, weights, or credentials.
""",
    )
    write_text(
        "docs/REPRODUCTION.md",
        """# Reproduction

## Safety boundary

The release contains no automatic download or installation. Acquire upstream
projects and assets separately, verify hashes, and fill an ignored local path
configuration. The PowerShell launchers return the underlying nonzero exit code.

## Stages

1. MELP extraction: run `scripts/run_melp_extraction.ps1` with task/split and asset arguments.
2. ZETA reproduction: run the preflight first, then the reproduction adapter. The published package launcher targets reproduction and accepts additional CLI arguments.
3. Fusion preparation: generate all-split outputs per task, validate, and create fusion HDF5 files.
4. Fusion training: run all fixed models and seeds; completed matching configuration hashes are skipped.
5. Independent verification: run `scripts/verify_release.ps1`. This does not call a model or train.

The archived workflow copies under `src/*` depend on separately obtained MELP
or ZETA upstream projects. `src/eg_mzf` is importable without those upstream
projects and exposes the exact evidence statistics, model definitions, metrics,
and path utilities.

Expected numerical results are in `results`, not recomputed during release
verification. Use `MANIFEST_SHA256.txt` for repository file integrity.
""",
    )
    write_text(
        "docs/RESULTS.md",
        f"""# Results

The complete source experiment had zero failed runs. All 132 supervised runs,
four deterministic M0 prediction sets, and 12 A4 reuse references were retained.
Independent model-free verification reproduced all 136 saved prediction metrics
within 1e-12.

| Task | M0 AUROC | M1 AUROC | M4 AUROC | M6 AUROC |
|---|---:|---:|---:|---:|
| Super-class | 0.749573 | {metrics['super_class']['M1_AUROC']:.4f} | {metrics['super_class']['M4_AUROC']:.4f} | {metrics['super_class']['M6_AUROC_text']} |
| Rhythm | 0.913943 | {metrics['rhythm']['M1_AUROC']:.4f} | {metrics['rhythm']['M4_AUROC']:.4f} | {metrics['rhythm']['M6_AUROC_text']} |
| Form | 0.760524 | {metrics['form']['M1_AUROC']:.4f} | {metrics['form']['M4_AUROC']:.4f} | {metrics['form']['M6_AUROC_text']} |
| Sub-class Official22 | 0.806743 | {metrics['sub_class_official22']['M1_AUROC']:.4f} | {metrics['sub_class_official22']['M4_AUROC']:.4f} | {metrics['sub_class_official22']['M6_AUROC_text']} |

Paired ensemble bootstrap supports M6 over M1 for Super-class, Rhythm, and
Form, but not Sub-class Official22. No M6-versus-M4 interval establishes a
significant advantage.

Largest M6-versus-M1 class gains were HYP/CD/STTC, SVARR/SR/PACE,
TAB/QWAVE/DIG, and LMI/ILBBB/STTC for the four tasks. Declines include
STE/NDT/LVOLT in Form and PMI/RAO-RAE/RVH in Official22.

Gate class means ranged 0.7289–0.9587 (Super-class), 0.9466–0.9876
(Rhythm), 0.9764–0.9882 (Form), and 0.8631–0.9739 (Official22), indicating
generally high gates. Parameter counts ranged from 40 for the smallest M3
configuration to 408,086 for the largest M7 configuration.

Full single-seed, ablation, efficiency, bootstrap, class, gate, and case records
are preserved in `results` and indexed in `FILE_INDEX.csv`.
""",
    )
    write_text(
        "docs/LIMITATIONS.md",
        """# Limitations

1. EG-MZF is supervised; it is not a zero-shot fusion model.
2. M6 did not significantly outperform simple concatenation M4.
3. Evidence gates were generally high.
4. Strong evidence-dependent suppression has therefore not been established.
5. Official ZETA Expert-Reviewed observations omit ISCA.
6. The Sub-class result is Official22, not the complete 23-class task.
7. Evaluation is internal to PTB-XL and lacks external-dataset validation.
8. Some Rhythm and Form classes have very few positive test examples.
9. Long-tail classes can widen or destabilize confidence intervals.
10. No prospective clinician study or physician validation was performed.
11. These results do not establish clinical deployment readiness.

The evidence text shown in case analyses is model input evidence, not a new
clinical conclusion.
""",
    )
    write_text(
        "docs/DIRECTORY_STRUCTURE.md",
        """# Directory Structure

- `configs`: public examples and immutable experiment/model/task declarations.
- `environment`: direct dependency and original system information.
- `src/eg_mzf`: importable reusable core.
- `src/melp_extraction`: project-added MELP workflows.
- `src/zeta_reproduction`: project-added ZETA adapters; official ZETA model code is external.
- `src/fusion_preparation`: all-split generation, alignment, and validation.
- `src/fusion_training`: fixed models, training, independent validation, statistics, and finalization.
- `scripts`: stage launchers and integrity verification.
- `results`: small verified results; no predictions, embeddings, or checkpoints.
- `paper_assets`: source CSVs, LaTeX tables, figures, and exact figure data.
- `external_assets`: excluded asset inventory and path templates.
- `tests`: lightweight formula, metric, and integrity tests.
""",
    )
    write_text(
        "docs/TROUBLESHOOTING.md",
        """# Troubleshooting

- **Missing HDF5/weights/data:** fill `paths.local.yaml`; assets are intentionally excluded.
- **Import error for MELP/ZETA official modules:** install or expose the separately obtained upstream project specified by the local config.
- **CUDA unavailable:** release verification and result inspection need no CUDA. Feature extraction and exact original GPU reproduction may require a compatible build.
- **Configuration path with spaces or non-ASCII characters:** pass it as a quoted PowerShell argument. All release path handling uses `pathlib`.
- **Hash mismatch:** stop. Do not overwrite results; reacquire the expected asset or restore the byte-identical result.
- **Nonzero workflow exit:** inspect the printed command and underlying log. Launchers do not hide failures.
- **Sub-class request for 23 classes:** blocked until an official ISCA Expert-Reviewed observation is published.
""",
    )

    # Tests.
    write_text(
        "tests/test_metrics.py",
        '''import unittest
import numpy as np
from eg_mzf.evaluation.metrics import multilabel_metrics

class MetricsTest(unittest.TestCase):
    def test_macro_accuracy_definition(self):
        labels = np.array([[0, 1], [1, 0], [1, 1]])
        probabilities = np.array([[0.1, 0.9], [0.8, 0.2], [0.7, 0.8]])
        result = multilabel_metrics(labels, probabilities, np.array([0.5, 0.5]))
        self.assertEqual(result["Accuracy_macro"], 1.0)

if __name__ == "__main__":
    unittest.main()
''',
    )
    write_text(
        "tests/test_evidence_statistics.py",
        '''import unittest
import numpy as np
from eg_mzf.data.evidence import compute_evidence_statistics

class EvidenceTest(unittest.TestCase):
    def test_padding_is_ignored(self):
        probability = np.array([[[0.2, 0.8, 99.0]]], dtype=np.float32)
        positive = np.array([[[0.1, 0.7, 99.0]]], dtype=np.float32)
        negative = np.array([[[0.3, 0.2, -99.0]]], dtype=np.float32)
        mask = np.array([[True, True, False]])
        score = np.array([[0.5]], dtype=np.float32)
        result = compute_evidence_statistics(score, positive, negative, probability, mask)
        self.assertAlmostEqual(float(result[0, 0, 0]), 0.5)
        self.assertAlmostEqual(float(result[0, 0, 1]), 0.8)
        self.assertAlmostEqual(float(result[0, 0, 2]), 0.2)

if __name__ == "__main__":
    unittest.main()
''',
    )
    write_text(
        "tests/test_fusion_formula.py",
        '''import unittest
import torch
from eg_mzf.fusion.models import EvidenceGatedFusion

class FusionFormulaTest(unittest.TestCase):
    def test_formula_and_shapes(self):
        torch.manual_seed(7)
        model = EvidenceGatedFusion(768, 5, "full").eval()
        melp = torch.randn(2, 768)
        evidence = torch.randn(2, 5, 10)
        score = torch.full((2, 5), 0.5)
        with torch.inference_mode():
            details = model.details(melp, evidence, score)
        self.assertEqual(tuple(details["final_logits"].shape), (2, 5))
        self.assertTrue(torch.allclose(details["final_logits"], details["melp_logits"], atol=1e-7))
        self.assertTrue(bool(((details["evidence_gates"] >= 0) & (details["evidence_gates"] <= 1)).all()))

if __name__ == "__main__":
    unittest.main()
''',
    )
    write_text(
        "tests/test_release_integrity.py",
        '''import json
import unittest
from pathlib import Path

class ReleaseIntegrityTest(unittest.TestCase):
    def test_completion_marker(self):
        root = Path(__file__).resolve().parents[1]
        report = json.loads((root / "results/validation/release_validation_report.json").read_text(encoding="utf-8"))
        self.assertTrue(report["PUBLICATION_PACKAGE_COMPLETE"])

if __name__ == "__main__":
    unittest.main()
''',
    )

    # Generate paper assets from copied, real CSV files.
    results_for_assets = RELEASE_ROOT / "results" / "main_tables"
    figure_sources = build_figures(training)
    write_json("paper_assets/figure_data/figure_sources.json", figure_sources)
    build_latex(training)

    write_json(
        "results/manifests/source_copy_map.json",
        {
            "generated_at": datetime.now().astimezone().isoformat(),
            "records": records,
        },
    )
    print(f"Build stage complete: {len(records)} copied/adapted source artifacts.")


if __name__ == "__main__":
    main()
