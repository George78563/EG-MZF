"""Single Python entry point for the complete MELP-ZETA EG-MZF pipeline.

This orchestrator never downloads data/models or installs packages.  It runs
the existing project scripts with one interpreter, validates real completion
conditions before resuming, and records every decision in an atomic state
file.  All heavy scientific work remains implemented by the audited stage
scripts under ``src/``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence


REPOSITORY_ROOT = Path(__file__).resolve().parent
STAGES = (
    "preflight",
    "melp",
    "zeta",
    "fusion_preparation",
    "fusion_training",
    "verify",
)
MELP_TASKS = ("super_class", "rhythm", "form", "sub_class")
ZETA_COMPLETE_TASKS = ("super_class", "rhythm", "form")
FUSION_TASKS = (
    "super_class",
    "rhythm",
    "form",
    "sub_class_official22",
)
SEEDS = (42, 123, 2026)
EXPECTED_COUNTS = {
    "super_class": {"train": 17084, "val": 2146, "test": 2158, "classes": 5},
    "rhythm": {"train": 16832, "val": 2100, "test": 2098, "classes": 12},
    "form": {"train": 7197, "val": 901, "test": 880, "classes": 19},
    "sub_class": {"train": 17084, "val": 2146, "test": 2158, "classes": 23},
    "sub_class_official22": {
        "train": 17084,
        "val": 2146,
        "test": 2158,
        "classes": 22,
    },
}
REQUIRED_CONFIG_FIELDS = (
    "project_root",
    "release_root",
    "ptbxl_root",
    "melp_root",
    "melp_weights",
    "melp_embeddings_root",
    "melp_linear_probe_root",
    "zeta_root",
    "zeta_checkpoint",
    "zeta_outputs_root",
    "fusion_preparation_root",
    "fusion_datasets_root",
    "fusion_training_root",
    "flan_t5_snapshot_root",
    "pipeline_log_root",
    "temporary_root",
    "reproduction_runs_root",
    "conda_env",
    "device",
    "num_workers",
    "melp_batch_size",
    "zeta_batch_size",
    "zeta_text_batch_size",
    "fusion_batch_size",
)
PATH_FIELDS = {
    field
    for field in REQUIRED_CONFIG_FIELDS
    if field.endswith("_root")
    or field
    in {
        "project_root",
        "release_root",
        "melp_weights",
        "zeta_checkpoint",
    }
}
DEPENDENCIES = {
    "torch": "torch",
    "numpy": "numpy",
    "pandas": "pandas",
    "scipy": "scipy",
    "scikit-learn": "sklearn",
    "h5py": "h5py",
    "wfdb": "wfdb",
    "transformers": "transformers",
    "sentencepiece": "sentencepiece",
    "safetensors": "safetensors",
}
OPTIONAL_DEPENDENCIES = {"sentencepiece"}
OFFLINE_ENVIRONMENT = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_DATASETS_OFFLINE": "1",
    "TOKENIZERS_PARALLELISM": "false",
    "PYTHONUTF8": "1",
    "PYTHONUNBUFFERED": "1",
}
MELP_WEIGHT_SHA256 = (
    "EBD02D76E12C9740C32D596F3341FC04F4B6277D2BB7483302B47533DD00F10F"
)
ZETA_WEIGHT_SHA256 = (
    "3698F51F1C0073C8DFFA69249C95B006F08BFBC51DA2AFD4939C1146C7071D01"
)


class PipelineError(RuntimeError):
    """A user-facing pipeline failure with a non-zero exit status."""


@dataclass(frozen=True)
class CommandSpec:
    command_id: str
    stage: str
    command: tuple[str, ...]
    cwd: str
    task: str | None = None
    model: str | None = None
    seed: int | None = None
    expected_nonzero: bool = False


def now_iso() -> str:
    return datetime.now().astimezone().isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def stable_hash(value: Any) -> str:
    payload = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest().upper()


def atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def atomic_write_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(value, encoding="utf-8")
    os.replace(temporary, path)


def parse_scalar(raw: str) -> Any:
    value = raw.strip()
    if (
        len(value) >= 2
        and value[0] == value[-1]
        and value[0] in {"'", '"'}
    ):
        value = value[1:-1]
    lowered = value.lower()
    if lowered in {"true", "false"}:
        return lowered == "true"
    if lowered in {"null", "none", "~"}:
        return None
    try:
        return int(value)
    except ValueError:
        try:
            return float(value)
        except ValueError:
            return os.path.expandvars(value)


def load_config(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise PipelineError(f"Configuration file not found: {path}")
    values: dict[str, Any] = {}
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8-sig").splitlines(), start=1
    ):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if ":" not in line:
            raise PipelineError(
                f"Invalid configuration line {line_number}: {line!r}"
            )
        key, raw_value = line.split(":", 1)
        key = key.strip()
        if not key:
            raise PipelineError(
                f"Empty configuration key on line {line_number}"
            )
        values[key] = parse_scalar(raw_value)
    missing = [
        field
        for field in REQUIRED_CONFIG_FIELDS
        if field not in values or values[field] in {None, ""}
    ]
    if missing:
        raise PipelineError(
            "Missing required configuration fields: " + ", ".join(missing)
        )
    for field in PATH_FIELDS:
        candidate = Path(str(values[field])).expanduser()
        if not candidate.is_absolute():
            candidate = REPOSITORY_ROOT / candidate
        values[field] = candidate.resolve()
    for integer_field in (
        "num_workers",
        "melp_batch_size",
        "zeta_batch_size",
        "zeta_text_batch_size",
        "fusion_batch_size",
    ):
        values[integer_field] = int(values[integer_field])
        if values[integer_field] < (0 if integer_field == "num_workers" else 1):
            raise PipelineError(f"Invalid {integer_field}: {values[integer_field]}")
    return values


def is_within(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def validate_run_id(run_id: str) -> str:
    import re

    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", run_id):
        raise PipelineError(
            "run_id must contain only letters, digits, '.', '_' or '-', "
            "must start with a letter/digit, and be at most 128 characters."
        )
    if run_id in {".", ".."}:
        raise PipelineError("Invalid run_id")
    return run_id


def fresh_mode(args: argparse.Namespace) -> bool:
    return bool(args.fresh_run or args.resume_run)


def prepare_execution_config(
    args: argparse.Namespace, config: dict[str, Any]
) -> tuple[dict[str, Any], Path | None]:
    if not fresh_mode(args):
        setattr(args, "fresh_context", False)
        return config, None
    run_id = validate_run_id(args.run_id or args.resume_run)
    reproduction_root = (
        args.reproduction_root.expanduser().resolve()
        if args.reproduction_root
        else Path(config["reproduction_runs_root"]).resolve()
    )
    run_root = (reproduction_root / run_id).resolve()
    if not is_within(run_root, reproduction_root):
        raise PipelineError("Fresh Run directory escapes reproduction root")
    if args.fresh_run and run_root.exists():
        raise PipelineError(
            f"Fresh Run directory already exists and will not be overwritten: "
            f"{run_root}. Use a new --run-id or --resume-run {run_id}."
        )
    if args.resume_run and not run_root.is_dir():
        raise PipelineError(
            f"Fresh Run to resume does not exist: {run_root}"
        )
    if args.fresh_run:
        for relative in (
            "melp/embeddings",
            "melp/linear_probe",
            "melp/reports",
            "zeta/reproduction",
            "zeta/reports",
            "fusion_preparation/zeta_all_splits",
            "fusion_preparation/fusion_datasets",
            "fusion_preparation/reports",
            "fusion_training/super_class",
            "fusion_training/rhythm",
            "fusion_training/form",
            "fusion_training/sub_class_official22",
            "fusion_training/reports",
            "logs",
            "temporary",
        ):
            (run_root / relative).mkdir(parents=True, exist_ok=True)
    updated = dict(config)
    updated.update(
        {
            "fresh_run": True,
            "fresh_run_root": run_root,
            "historical_melp_embeddings_root": config["melp_embeddings_root"],
            "historical_melp_linear_probe_root": config[
                "melp_linear_probe_root"
            ],
            "historical_zeta_outputs_root": config["zeta_outputs_root"],
            "historical_fusion_preparation_root": config[
                "fusion_preparation_root"
            ],
            "historical_fusion_training_root": config[
                "fusion_training_root"
            ],
            "reproduction_runs_root": reproduction_root,
            "melp_embeddings_root": run_root / "melp" / "embeddings",
            "melp_linear_probe_root": run_root / "melp" / "linear_probe",
            "zeta_outputs_root": run_root / "zeta" / "reproduction",
            "fusion_preparation_root": run_root / "fusion_preparation",
            "fusion_datasets_root": (
                run_root / "fusion_preparation" / "fusion_datasets"
            ),
            "fusion_training_root": run_root / "fusion_training",
            "pipeline_log_root": run_root,
            "temporary_root": run_root / "temporary",
        }
    )
    args.run_id = run_id
    if args.resume_run:
        args.resume = True
    setattr(args, "fresh_context", True)
    validate_fresh_output_isolation(updated)
    return updated, run_root


def validate_fresh_output_isolation(config: dict[str, Any]) -> dict[str, Any]:
    run_root = Path(config["fresh_run_root"]).resolve()
    output_fields = (
        "melp_embeddings_root",
        "melp_linear_probe_root",
        "zeta_outputs_root",
        "fusion_preparation_root",
        "fusion_datasets_root",
        "fusion_training_root",
        "pipeline_log_root",
        "temporary_root",
    )
    outside = [
        f"{field}={config[field]}"
        for field in output_fields
        if not is_within(Path(config[field]), run_root)
    ]
    if outside:
        raise PipelineError(
            "Fresh Run output escaped its isolated directory: "
            + ", ".join(outside)
        )
    forbidden = (
        Path(config["melp_root"]) / "outputs",
        Path(config["zeta_root"]) / "outputs",
        Path(config["project_root"]) / "fusion_preparation",
        Path(config["project_root"]) / "fusion_training",
    )
    collisions = [
        str(Path(config[field]))
        for field in output_fields
        if any(
            Path(config[field]).resolve() == path.resolve()
            for path in forbidden
        )
    ]
    if collisions:
        raise PipelineError(
            "Fresh Run output collides with historical output: "
            + ", ".join(collisions)
        )
    return {
        "status": "passed",
        "run_root": str(run_root),
        "output_fields": {
            field: str(config[field]) for field in output_fields
        },
        "old_computed_outputs_allowed": False,
    }


def validate_fresh_command_isolation(
    commands: Sequence[CommandSpec], config: dict[str, Any]
) -> dict[str, Any]:
    forbidden_roots = [
        Path(config[field]).resolve()
        for field in (
            "historical_melp_embeddings_root",
            "historical_melp_linear_probe_root",
            "historical_zeta_outputs_root",
            "historical_fusion_preparation_root",
            "historical_fusion_training_root",
        )
    ]
    violations: list[dict[str, str]] = []
    for spec in commands:
        rendered = "\n".join(spec.command)
        for forbidden in forbidden_roots:
            if str(forbidden).lower() in rendered.lower():
                violations.append(
                    {
                        "command_id": spec.command_id,
                        "forbidden_computed_root": str(forbidden),
                    }
                )
    if violations:
        raise PipelineError(
            "Fresh Run command references historical computed output: "
            + json.dumps(violations, ensure_ascii=False)
        )
    return {
        "status": "passed",
        "commands_checked": len(commands),
        "historical_computed_output_references": 0,
    }


def file_identity(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"path": str(path), "exists": False}
    stat = path.stat()
    return {
        "path": str(path.resolve()),
        "exists": True,
        "size_bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "sha256": sha256_file(path),
    }


def legacy_result_sentinels(config: dict[str, Any]) -> dict[str, Path]:
    return {
        "melp_multiseed_summary": (
            Path(config["historical_melp_linear_probe_root"])
            / "multiseed_summary.csv"
        ),
        "zeta_validation_report": (
            Path(config["historical_zeta_outputs_root"])
            / "validation_report.json"
        ),
        "fusion_preparation_complete": (
            Path(config["historical_fusion_preparation_root"])
            / "READY_FOR_FUSION.json"
        ),
        "fusion_training_complete": (
            Path(config["historical_fusion_training_root"])
            / "FUSION_EXPERIMENT_COMPLETE.json"
        ),
    }


def code_manifest(config: dict[str, Any]) -> dict[str, Any]:
    roots = (
        REPOSITORY_ROOT / "run_all.py",
        REPOSITORY_ROOT / "src",
        Path(config["melp_root"]) / "src" / "melp",
        Path(config["zeta_root"]) / "models",
        Path(config["zeta_root"]) / "main.py",
        Path(config["zeta_root"]) / "data_load.py",
    )
    paths: list[Path] = []
    for root in roots:
        if root.is_file():
            paths.append(root)
        elif root.is_dir():
            paths.extend(sorted(root.rglob("*.py")))
    files = [
        {
            "path": str(path.resolve()),
            "sha256": sha256_file(path),
        }
        for path in paths
    ]
    return {"files": files, "combined_sha256": stable_hash(files)}


def build_input_manifest(
    config: dict[str, Any], args: argparse.Namespace
) -> dict[str, Any]:
    if not config.get("fresh_run"):
        raise PipelineError("Input manifest is only defined for Fresh Run")
    split_files: dict[str, dict[str, Any]] = {}
    zeta_root = Path(config["zeta_root"])
    for task in MELP_TASKS:
        for split in ("train", "val", "test"):
            path = (
                zeta_root
                / "data_split"
                / "ptbxl"
                / task
                / f"ptbxl_{task}_{split}.csv"
            )
            split_files[f"{task}.{split}"] = file_identity(path)
    observations = Path(config["zeta_root"]) / "configs" / "observations.json"
    environment = {
        "python": platform.python_version(),
        "python_executable": sys.executable,
        "conda_environment": current_environment_name(),
        "device": resolved_device(args.device or str(config["device"])),
    }
    try:
        import torch

        environment.update(
            {
                "pytorch": torch.__version__,
                "cuda_runtime": torch.version.cuda,
                "cuda_available": torch.cuda.is_available(),
                "gpu": (
                    torch.cuda.get_device_name(0)
                    if torch.cuda.is_available()
                    else None
                ),
            }
        )
    except Exception as error:
        environment["torch_error"] = f"{type(error).__name__}: {error}"
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "created_at": now_iso(),
        "run_id": args.run_id,
        "fresh_run": True,
        "old_computed_outputs_allowed": False,
        "allowed_external_inputs": [
            "raw PTB-XL signals and official split CSV files",
            "released MELP encoder checkpoint",
            "released ZETA checkpoint",
            "official ZETA observations",
            "local Flan-T5 tokenizer and configuration small files",
            "source code and fixed experiment configuration",
        ],
        "ptbxl": {
            "root": str(Path(config["ptbxl_root"]).resolve()),
            "split_csvs": split_files,
        },
        "pretrained_inputs": {
            "melp_weights": file_identity(Path(config["melp_weights"])),
            "zeta_checkpoint": file_identity(Path(config["zeta_checkpoint"])),
            "observations": file_identity(observations),
            "flan_t5_snapshot_root": str(
                Path(config["flan_t5_snapshot_root"]).resolve()
            ),
        },
        "code": code_manifest(config),
        "configuration": file_identity(args.config.resolve()),
        "environment": environment,
        "seeds": list(SEEDS),
        "legacy_result_sentinels_before": {
            name: file_identity(path)
            for name, path in legacy_result_sentinels(config).items()
        },
    }
    manifest["input_fingerprint"] = stable_hash(
        {
            key: value
            for key, value in manifest.items()
            if key not in {"created_at", "input_fingerprint"}
        }
    )
    return manifest


def ensure_input_manifest(
    run_root: Path,
    config: dict[str, Any],
    args: argparse.Namespace,
) -> dict[str, Any]:
    path = run_root / "input_manifest.json"
    current = build_input_manifest(config, args)
    if args.resume_run:
        if not path.is_file():
            raise PipelineError(
                f"Cannot resume Fresh Run without input_manifest.json: {path}"
            )
        previous = json.loads(path.read_text(encoding="utf-8"))
        if previous.get("input_fingerprint") != current["input_fingerprint"]:
            previous_immutable = {
                key: value
                for key, value in previous.items()
                if key not in {
                    "created_at",
                    "input_fingerprint",
                    "code",
                    "code_revisions",
                }
            }
            current_immutable = {
                key: value
                for key, value in current.items()
                if key not in {
                    "created_at",
                    "input_fingerprint",
                    "code",
                    "code_revisions",
                }
            }
            only_code_changed = previous_immutable == current_immutable
            if not (args.allow_code_revision and only_code_changed):
                raise PipelineError(
                    "Fresh Run input fingerprint changed; refusing to mix "
                    "different data, checkpoints, code, configuration, or "
                    "environment. If and only if an audited source-code fix "
                    "was made after a failed command, resume with "
                    "--allow-code-revision."
                )
            revisions = list(previous.get("code_revisions", []))
            revisions.append(
                {
                    "accepted_at": now_iso(),
                    "previous_input_fingerprint": previous.get(
                        "input_fingerprint"
                    ),
                    "previous_code_sha256": previous.get("code", {}).get(
                        "combined_sha256"
                    ),
                    "new_code_sha256": current["code"]["combined_sha256"],
                    "scope": "source_code_only",
                    "explicit_cli_authorization": "--allow-code-revision",
                }
            )
            current["created_at"] = previous.get(
                "created_at", current["created_at"]
            )
            current["code_revisions"] = revisions
            atomic_write_json(path, current)
            return current
        return previous
    atomic_write_json(path, current)
    return current


def assert_legacy_sentinels_unchanged(
    config: dict[str, Any], input_manifest: dict[str, Any]
) -> None:
    before = input_manifest["legacy_result_sentinels_before"]
    after = {
        name: file_identity(path)
        for name, path in legacy_result_sentinels(config).items()
    }
    if before != after:
        changed = [name for name in before if before[name] != after.get(name)]
        raise PipelineError(
            "Historical experiment outputs changed during Fresh Run: "
            + ", ".join(changed)
        )


def classify_output(path: Path) -> str:
    name = path.name.lower()
    if name.endswith(".h5") and "embedding" in name:
        return "embedding"
    if name == "test_predictions.npz" or "prediction" in name:
        return "prediction"
    if name in {"best_model.pt", "best_model.pth"}:
        return "checkpoint"
    if "bootstrap" in name:
        return "bootstrap"
    if "summary" in name:
        return "summary"
    if name.startswith("paper_table") or name.startswith("final_reproduction"):
        return "final_table_or_report"
    if name.endswith(".log"):
        return "log"
    return "other"


def build_output_manifest(run_root: Path) -> dict[str, Any]:
    run_root = run_root.resolve()
    files: list[dict[str, Any]] = []
    for path in sorted(run_root.rglob("*")):
        if (
            not path.is_file()
            or path.name in {"output_manifest.json", "pipeline_state.json"}
        ):
            continue
        if not is_within(path, run_root):
            raise PipelineError(f"Output escaped Fresh Run root: {path}")
        files.append(
            {
                "relative_path": path.relative_to(run_root).as_posix(),
                "category": classify_output(path),
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    return {
        "schema_version": 1,
        "generated_at": now_iso(),
        "run_root": str(run_root),
        "all_outputs_within_run_root": True,
        "files": files,
        "file_count": len(files),
        "category_counts": dict(
            Counter(item["category"] for item in files)
        ),
        "combined_sha256": stable_hash(files),
    }


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise PipelineError(f"Required result table not found: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def print_core_results(training_root: Path) -> None:
    main_rows = read_csv_rows(training_root / "paper_table_main.csv")
    read_csv_rows(training_root / "paper_table_mean_std.csv")
    bootstrap_rows = read_csv_rows(
        training_root / "bootstrap_comparisons.csv"
    )
    wanted_models = (
        "M0_zeta_raw",
        "M1_melp_global",
        "M4_simple_concat",
        "M6_evidence_gated",
    )
    metrics = (
        "AUROC_macro",
        "AUPRC_macro",
        "F1_macro",
        "Accuracy_macro",
    )
    print("\nCURRENT RUN RESULTS", flush=True)
    for task in FUSION_TASKS:
        print(f"\n[{task}]", flush=True)
        task_rows = {
            row["model"]: row
            for row in main_rows
            if row["task"] == task and row["model"] in wanted_models
        }
        for model in wanted_models:
            row = task_rows.get(model)
            if row is None:
                raise PipelineError(
                    f"Missing {task}/{model} in paper_table_main.csv"
                )
            values = []
            for metric in metrics:
                mean = float(row[f"{metric}_mean"])
                raw_std = row.get(f"{metric}_std", "")
                values.append(
                    f"{metric}={mean:.6f}"
                    + (
                        f"±{float(raw_std):.6f}"
                        if raw_std not in {"", None}
                        else " (deterministic)"
                    )
                )
            print(f"  {model}: " + "; ".join(values), flush=True)
        difference = (
            float(task_rows["M6_evidence_gated"]["AUROC_macro_mean"])
            - float(task_rows["M1_melp_global"]["AUROC_macro_mean"])
        )
        comparison = next(
            (
                row
                for row in bootstrap_rows
                if row["task"] == task
                and row["comparator"].startswith("M1_melp_global")
            ),
            None,
        )
        if comparison is None:
            raise PipelineError(
                f"Missing M6-vs-M1 Bootstrap comparison for {task}"
            )
        print(
            "  M6-M1 AUROC="
            f"{difference:.6f}; 95% CI "
            f"[{float(comparison['ci_2_5']):.6f}, "
            f"{float(comparison['ci_97_5']):.6f}]; "
            f"p={float(comparison['two_sided_bootstrap_p_value']):.6g}",
            flush=True,
        )
    print(f"\nOutput directory: {training_root.parent}", flush=True)


def finalize_fresh_reproduction(
    config: dict[str, Any],
    args: argparse.Namespace,
    validation: dict[str, Any],
    input_manifest: dict[str, Any],
) -> dict[str, Any]:
    run_root = Path(config["fresh_run_root"]).resolve()
    training_root = Path(config["fusion_training_root"])
    source_results = training_root / "paper_table_main.csv"
    final_results = run_root / "FINAL_REPRODUCTION_RESULTS.csv"
    shutil.copyfile(source_results, final_results)
    report = (
        "# Final MELP-ZETA EG-MZF Reproduction Report\n\n"
        f"- Run ID: `{args.run_id}`\n"
        f"- Completed: `{now_iso()}`\n"
        "- Mode: fresh isolated reproduction\n"
        "- Historical computed outputs reused: `false`\n"
        "- Released pretrained MELP and ZETA checkpoints reused: `true`\n"
        "- Supervised classifiers and fusion models retrained: `true`\n"
        "- Metrics and paired Bootstrap recomputed: `true`\n"
        f"- Results table: `{final_results.name}`\n"
        f"- Validation status: `{validation.get('status')}`\n\n"
        "This is an end-to-end experimental reproduction from raw PTB-XL "
        "signals using released pretrained MELP and ZETA checkpoints. It does "
        "not train the MELP or ZETA foundation models from random initialization.\n"
    )
    atomic_write_text(run_root / "FINAL_REPRODUCTION_REPORT.md", report)
    assert_legacy_sentinels_unchanged(config, input_manifest)
    completion = {
        "ONE_CLICK_FRESH_REPRODUCTION_COMPLETE": True,
        "completed_at": now_iso(),
        "run_id": args.run_id,
        "fresh_run": True,
        "old_outputs_reused": False,
        "pretrained_weights_reused": True,
        "all_supervised_models_retrained": True,
        "all_metrics_recomputed": True,
        "all_outputs_within_run_root": True,
        "run_root": str(run_root),
        "input_fingerprint": input_manifest["input_fingerprint"],
        "output_manifest": str(run_root / "output_manifest.json"),
        "validation_status": validation.get("status"),
    }
    atomic_write_json(
        run_root / "ONE_CLICK_FRESH_REPRODUCTION_COMPLETE.json",
        completion,
    )
    output_manifest = build_output_manifest(run_root)
    atomic_write_json(run_root / "output_manifest.json", output_manifest)
    return completion


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run or validate the complete MELP-ZETA EG-MZF pipeline without "
            "downloading assets or installing packages."
        )
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--conda-env", default="melp_fusion")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--fresh-run", action="store_true")
    parser.add_argument("--resume-run")
    parser.add_argument("--allow-code-revision", action="store_true")
    parser.add_argument("--reproduction-root", type=Path)
    parser.add_argument("--print-results", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--from-stage", choices=STAGES)
    parser.add_argument("--to-stage", choices=STAGES)
    parser.add_argument(
        "--force-stage", choices=STAGES, action="append", default=[]
    )
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"))
    parser.add_argument("--run-id")
    parser.add_argument("--log-root", type=Path)
    parser.add_argument("--no-conda-reexec", action="store_true")
    return parser


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = build_parser()
    args = parser.parse_args(argv)
    exclusive = sum(
        bool(value)
        for value in (args.dry_run, args.validate_only, args.smoke_only)
    )
    if exclusive > 1:
        parser.error(
            "--dry-run, --validate-only, and --smoke-only are mutually exclusive"
        )
    if args.fresh_run and args.resume:
        parser.error("--fresh-run and --resume are mutually exclusive")
    if args.fresh_run and args.resume_run:
        parser.error("--fresh-run and --resume-run are mutually exclusive")
    if args.resume and args.resume_run:
        parser.error("--resume and --resume-run are mutually exclusive")
    if args.fresh_run and not args.run_id:
        parser.error("--fresh-run requires --run-id")
    if args.resume_run and args.run_id:
        parser.error("--resume-run supplies the run id; do not also use --run-id")
    if args.allow_code_revision and not args.resume_run:
        parser.error("--allow-code-revision is only valid with --resume-run")
    if args.reproduction_root and not (args.fresh_run or args.resume_run):
        parser.error(
            "--reproduction-root is only valid with --fresh-run or --resume-run"
        )
    if (
        args.from_stage
        and args.to_stage
        and STAGES.index(args.from_stage) > STAGES.index(args.to_stage)
    ):
        parser.error("--from-stage must not follow --to-stage")
    selected = selected_stages(args.from_stage, args.to_stage)
    invalid_force = [
        stage for stage in args.force_stage if stage not in selected
    ]
    if invalid_force:
        parser.error(
            "--force-stage must be within the selected stage range: "
            + ", ".join(invalid_force)
        )
    return args


def selected_stages(
    from_stage: str | None, to_stage: str | None
) -> tuple[str, ...]:
    start = STAGES.index(from_stage) if from_stage else 0
    end = STAGES.index(to_stage) if to_stage else len(STAGES) - 1
    if start > end:
        raise ValueError("from-stage follows to-stage")
    return STAGES[start : end + 1]


def current_environment_name() -> str:
    return (
        os.environ.get("CONDA_DEFAULT_ENV")
        or Path(sys.prefix).name
        or ""
    )


def dependency_capable() -> bool:
    return all(
        importlib.util.find_spec(module_name) is not None
        for display_name, module_name in DEPENDENCIES.items()
        if display_name not in OPTIONAL_DEPENDENCIES
    )


def should_reexec(
    target_env: str,
    current_env: str,
    capable: bool,
    reexecuted: bool,
    disabled: bool,
) -> bool:
    if disabled:
        return False
    if current_env.lower() == target_env.lower() or capable:
        return False
    if reexecuted:
        raise PipelineError(
            "Conda re-execution completed but required dependencies remain "
            f"unavailable in environment {target_env!r}."
        )
    return True


def build_reexec_command(
    conda_executable: str,
    target_env: str,
    original_argv: Sequence[str],
) -> list[str]:
    return [
        conda_executable,
        "run",
        "--no-capture-output",
        "-n",
        target_env,
        "python",
        str(Path(__file__).resolve()),
        *original_argv,
    ]


def conda_environment_exists(
    conda_executable: str, target_env: str
) -> bool:
    completed = subprocess.run(
        [conda_executable, "env", "list", "--json"],
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        return False
    try:
        environments = json.loads(completed.stdout).get("envs", [])
    except json.JSONDecodeError:
        return False
    return any(
        Path(environment).name.lower() == target_env.lower()
        for environment in environments
    )


def maybe_reexecute(args: argparse.Namespace, argv: Sequence[str]) -> int | None:
    reexecuted = os.environ.get("EG_MZF_REEXECUTED") == "1"
    if not should_reexec(
        args.conda_env,
        current_environment_name(),
        dependency_capable(),
        reexecuted,
        args.no_conda_reexec,
    ):
        return None
    conda_executable = shutil.which("conda")
    if not conda_executable:
        raise PipelineError(
            "Required dependencies are unavailable and conda was not found. "
            "No environment was created and no package was installed."
        )
    if not conda_environment_exists(conda_executable, args.conda_env):
        raise PipelineError(
            f"Conda environment {args.conda_env!r} does not exist. "
            "The orchestrator will not create it automatically."
        )
    environment = os.environ.copy()
    environment["EG_MZF_REEXECUTED"] = "1"
    command = build_reexec_command(
        conda_executable, args.conda_env, argv
    )
    completed = subprocess.run(
        command,
        check=False,
        cwd=str(REPOSITORY_ROOT),
        env=environment,
        text=True,
    )
    return completed.returncode


def pipeline_environment(config: dict[str, Any]) -> dict[str, str]:
    environment = os.environ.copy()
    environment.update(OFFLINE_ENVIRONMENT)
    snapshot = Path(config["flan_t5_snapshot_root"])
    environment.update(
        {
            "EG_MZF_WORKSPACE_ROOT": str(config["project_root"]),
            "EG_MZF_MELP_ROOT": str(config["melp_root"]),
            "EG_MZF_MELP_OUTPUTS_ROOT": str(
                config["melp_embeddings_root"]
            ),
            "EG_MZF_MELP_LINEAR_PROBE_ROOT": str(
                config["melp_linear_probe_root"]
            ),
            "EG_MZF_ZETA_ROOT": str(config["zeta_root"]),
            "EG_MZF_ZETA_CHECKPOINT": str(config["zeta_checkpoint"]),
            "EG_MZF_PTBXL_ROOT": str(config["ptbxl_root"]),
            "EG_MZF_ZETA_OUTPUTS_ROOT": str(config["zeta_outputs_root"]),
            "EG_MZF_FUSION_PREPARATION_ROOT": str(
                config["fusion_preparation_root"]
            ),
            "EG_MZF_FUSION_DATASETS_ROOT": str(
                config["fusion_datasets_root"]
            ),
            "EG_MZF_FUSION_TRAINING_ROOT": str(
                config["fusion_training_root"]
            ),
            "EG_MZF_FLAN_T5_SNAPSHOT_ROOT": str(snapshot.parent),
        }
    )
    if len(snapshot.parents) >= 4:
        environment.setdefault("HF_HOME", str(snapshot.parents[3]))
    if config.get("fresh_run"):
        environment["EG_MZF_DISABLE_MELP_REFERENCE_COMPARISON"] = "1"
    return environment


def process_is_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


class PipelineLock:
    def __init__(self, path: Path, run_id: str, argv: Sequence[str]) -> None:
        self.path = path
        self.run_id = run_id
        self.argv = list(argv)
        self.owned = False

    def acquire(self) -> None:
        if self.path.exists():
            try:
                existing = json.loads(self.path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                existing = {}
            pid = int(existing.get("pid", -1))
            if process_is_alive(pid):
                raise PipelineError(
                    "Another pipeline is running: "
                    f"pid={pid}, run_id={existing.get('run_id')}"
                )
            archive = self.path.with_name(
                f"{self.path.name}.stale.{datetime.now():%Y%m%d_%H%M%S}"
            )
            os.replace(self.path, archive)
        payload = {
            "pid": os.getpid(),
            "run_id": self.run_id,
            "started_at": now_iso(),
            "command_line": [sys.executable, str(Path(__file__).resolve()), *self.argv],
        }
        atomic_write_json(self.path, payload)
        self.owned = True

    def release(self) -> None:
        if not self.owned or not self.path.exists():
            return
        try:
            current = json.loads(self.path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            current = {}
        if int(current.get("pid", -1)) == os.getpid():
            self.path.unlink()
        self.owned = False

    def __enter__(self) -> "PipelineLock":
        self.acquire()
        return self

    def __exit__(self, *_: Any) -> None:
        self.release()


def ensure_imports() -> tuple[dict[str, str], list[str], list[str]]:
    versions: dict[str, str] = {}
    missing: list[str] = []
    optional_missing: list[str] = []
    for display_name, module_name in DEPENDENCIES.items():
        try:
            module = importlib.import_module(module_name)
            versions[display_name] = str(
                getattr(module, "__version__", "available")
            )
        except Exception as error:
            message = f"{display_name}: {type(error).__name__}: {error}"
            if display_name in OPTIONAL_DEPENDENCIES:
                optional_missing.append(message)
            else:
                missing.append(message)
    return versions, missing, optional_missing


def json_value(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise AssertionError(f"Missing JSON: {path}")
    return json.loads(path.read_text(encoding="utf-8-sig"))


def decode_strings(values: Any) -> list[str]:
    return [
        value.decode("utf-8") if isinstance(value, bytes) else str(value)
        for value in values
    ]


def finite_dataset(dataset: Any, deep: bool, chunk_rows: int = 512) -> None:
    import numpy as np

    if not np.issubdtype(dataset.dtype, np.number):
        return
    if dataset.shape == ():
        values = np.asarray(dataset[()])
        if not np.isfinite(values).all():
            raise AssertionError(f"Non-finite scalar dataset: {dataset.name}")
        return
    row_count = dataset.shape[0]
    ranges = (
        range(0, row_count, chunk_rows)
        if deep
        else sorted({0, max(0, row_count - min(chunk_rows, row_count))})
    )
    for start in ranges:
        values = dataset[start : min(start + chunk_rows, row_count)]
        if not np.isfinite(values).all():
            raise AssertionError(
                f"NaN/Inf in {dataset.file.filename}:{dataset.name}"
            )


def validate_melp_embedding(
    path: Path, task: str, deep: bool = False
) -> dict[str, Any]:
    import h5py
    import numpy as np

    expected = EXPECTED_COUNTS[task]
    required = {
        "ecg_id",
        "patient_id",
        "filename_hr",
        "split",
        "labels",
        "class_names",
        "global_embedding",
        "beat_embedding",
    }
    if not path.is_file():
        raise AssertionError(f"Missing MELP HDF5: {path}")
    with h5py.File(path, "r") as handle:
        missing = sorted(required - set(handle.keys()))
        if missing:
            raise AssertionError(f"{path}: missing datasets {missing}")
        ids = handle["ecg_id"][:].astype(np.int64)
        if len(ids) != len(set(ids.tolist())):
            raise AssertionError(f"{path}: duplicate ecg_id")
        splits = Counter(decode_strings(handle["split"][:]))
        for split in ("train", "val", "test"):
            if splits[split] != expected[split]:
                raise AssertionError(
                    f"{path}: {split}={splits[split]}, expected={expected[split]}"
                )
        n_samples = sum(expected[split] for split in ("train", "val", "test"))
        n_classes = expected["classes"]
        expected_shapes = {
            "labels": (n_samples, n_classes),
            "global_embedding": (n_samples, 256),
            "beat_embedding": (n_samples, 14, 256),
            "class_names": (n_classes,),
        }
        for name, shape in expected_shapes.items():
            if tuple(handle[name].shape) != shape:
                raise AssertionError(
                    f"{path}:{name}={handle[name].shape}, expected={shape}"
                )
        finite_dataset(handle["global_embedding"], deep)
        finite_dataset(handle["beat_embedding"], deep)
        finite_dataset(handle["labels"], deep)
    return {
        "status": "passed",
        "path": str(path),
        "samples": n_samples,
        "classes": n_classes,
        "split_counts": dict(splits),
    }


def validate_npz(path: Path, required: Iterable[str]) -> dict[str, Any]:
    import numpy as np

    if not path.is_file():
        raise AssertionError(f"Missing NPZ: {path}")
    with np.load(path, allow_pickle=False) as values:
        missing = sorted(set(required) - set(values.files))
        if missing:
            raise AssertionError(f"{path}: missing arrays {missing}")
        for name in values.files:
            value = values[name]
            if np.issubdtype(value.dtype, np.number) and not np.isfinite(value).all():
                raise AssertionError(f"{path}:{name} contains NaN/Inf")
        samples = int(values["labels"].shape[0]) if "labels" in values else None
    return {"status": "passed", "samples": samples, "size_bytes": path.stat().st_size}


def validate_melp_probe(
    root: Path, task: str, seed: int
) -> dict[str, Any]:
    run_dir = root / task / f"seed_{seed}"
    config = json_value(run_dir / "config.json")
    if (
        config.get("status") != "completed"
        or config.get("task") != task
        or int(config.get("seed", -1)) != seed
        or int(config.get("test_evaluation_count", -1)) != 1
    ):
        raise AssertionError(f"Incomplete MELP probe: {run_dir}")
    required_files = (
        "best_classifier.pt",
        "summary_results.csv",
        "per_class_results.csv",
        "train_log.csv",
        "validation_thresholds.csv",
        "test_predictions.npz",
    )
    for name in required_files:
        if not (run_dir / name).is_file():
            raise AssertionError(f"Missing MELP probe artifact: {run_dir / name}")
    validate_npz(
        run_dir / "test_predictions.npz",
        (
            "ecg_id",
            "labels",
            "probabilities",
            "class_names",
            "validation_thresholds",
        ),
    )
    return {"status": "passed", "task": task, "seed": seed}


def validate_melp_stage(
    config: dict[str, Any], deep: bool = False
) -> dict[str, Any]:
    embedding_root = Path(config["melp_embeddings_root"])
    probe_root = Path(config["melp_linear_probe_root"])
    embeddings = {}
    probes = []
    for task in MELP_TASKS:
        path = embedding_root / f"melp_ptbxl_{task}_all" / "embeddings.h5"
        embeddings[task] = validate_melp_embedding(path, task, deep)
        for seed in SEEDS:
            probes.append(validate_melp_probe(probe_root, task, seed))
    for name in ("multiseed_summary.csv", "paper_table_mean_std.csv"):
        path = probe_root / name
        if not path.is_file():
            raise AssertionError(f"Missing MELP summary: {path}")
    return {
        "status": "passed",
        "embeddings": embeddings,
        "linear_probe_runs": len(probes),
        "seeds": list(SEEDS),
    }


def validate_zeta_prediction(
    path: Path, task: str, deep: bool = False
) -> dict[str, Any]:
    import h5py
    import numpy as np

    expected = EXPECTED_COUNTS[task]
    required = {
        "ecg_id",
        "patient_id",
        "filename_hr",
        "labels",
        "class_names",
        "possibility_scores",
        "completed",
    }
    if not path.is_file():
        raise AssertionError(f"Missing ZETA prediction: {path}")
    with h5py.File(path, "r") as handle:
        missing = sorted(required - set(handle.keys()))
        if missing:
            raise AssertionError(f"{path}: missing datasets {missing}")
        n_samples = expected["test"]
        n_classes = expected["classes"]
        if tuple(handle["labels"].shape) != (n_samples, n_classes):
            raise AssertionError(f"{path}: invalid labels shape")
        if tuple(handle["possibility_scores"].shape) != (n_samples, n_classes):
            raise AssertionError(f"{path}: invalid score shape")
        ids = handle["ecg_id"][:].astype(np.int64)
        if len(ids) != len(set(ids.tolist())):
            raise AssertionError(f"{path}: duplicate ecg_id")
        if not bool(handle["completed"][:].all()):
            raise AssertionError(f"{path}: incomplete rows")
        finite_dataset(handle["labels"], deep)
        finite_dataset(handle["possibility_scores"], deep)
        if (
            np.min(handle["possibility_scores"][:]) < 0
            or np.max(handle["possibility_scores"][:]) > 1
        ):
            raise AssertionError(f"{path}: score outside [0, 1]")
    return {"status": "passed", "samples": n_samples, "classes": n_classes}


def validate_zeta_stage(
    config: dict[str, Any], deep: bool = False
) -> dict[str, Any]:
    root = Path(config["zeta_outputs_root"])
    predictions = {}
    for task in ZETA_COMPLETE_TASKS:
        predictions[task] = validate_zeta_prediction(
            root / task / "predictions.h5", task, deep
        )
    blocked = json_value(root / "sub_class" / "blocked_report.json")
    if (
        blocked.get("status") != "blocked"
        or blocked.get("missing_class") != "ISCA"
    ):
        raise AssertionError("ZETA sub_class is not blocked_expected for ISCA")
    preflight = json_value(root / "preflight_report.json")
    if preflight.get("status") != "passed_with_sub_class_blocked":
        raise AssertionError("ZETA preflight did not pass with expected block")
    validation = json_value(root / "validation_report.json")
    if validation.get("status") != "passed":
        raise AssertionError("ZETA independent validation did not pass")
    alignment = json_value(root / "alignment_with_melp.json")
    if alignment.get("status") != "passed_for_all_available_zeta_tasks":
        raise AssertionError("ZETA/MELP alignment did not pass")
    return {
        "status": "passed",
        "predictions": predictions,
        "sub_class": "blocked_expected",
        "independent_validation": "passed",
        "alignment": "passed",
    }


def validate_fusion_h5(
    path: Path, task: str, deep: bool = False
) -> dict[str, Any]:
    import h5py
    import numpy as np

    expected = EXPECTED_COUNTS[task]
    required = {
        "ecg_id",
        "patient_id",
        "filename_hr",
        "split",
        "labels",
        "class_names",
        "melp_global_embedding",
        "melp_beat_embedding",
        "zeta_ecg_embedding",
        "zeta_possibility_scores",
        "zeta_evidence_mask",
        "zeta_pairwise_positive_probabilities",
        "zeta_raw_negative_similarities",
        "zeta_raw_positive_similarities",
    }
    if not path.is_file():
        raise AssertionError(f"Missing fusion HDF5: {path}")
    with h5py.File(path, "r") as handle:
        missing = sorted(required - set(handle.keys()))
        if missing:
            raise AssertionError(f"{path}: missing datasets {missing}")
        n_samples = sum(expected[name] for name in ("train", "val", "test"))
        n_classes = expected["classes"]
        if tuple(handle["labels"].shape) != (n_samples, n_classes):
            raise AssertionError(f"{path}: invalid labels shape")
        ids = handle["ecg_id"][:].astype(np.int64)
        if len(ids) != len(set(ids.tolist())):
            raise AssertionError(f"{path}: duplicate ecg_id")
        splits = Counter(decode_strings(handle["split"][:]))
        for split in ("train", "val", "test"):
            if splits[split] != expected[split]:
                raise AssertionError(f"{path}: invalid {split} count")
        for name in (
            "labels",
            "melp_global_embedding",
            "melp_beat_embedding",
            "zeta_ecg_embedding",
            "zeta_possibility_scores",
            "zeta_pairwise_positive_probabilities",
            "zeta_raw_negative_similarities",
            "zeta_raw_positive_similarities",
        ):
            finite_dataset(handle[name], deep)
        if (
            np.min(handle["zeta_possibility_scores"][:]) < 0
            or np.max(handle["zeta_possibility_scores"][:]) > 1
        ):
            raise AssertionError(f"{path}: invalid ZETA probability")
    return {
        "status": "passed",
        "samples": n_samples,
        "classes": n_classes,
        "split_counts": dict(splits),
    }


def validate_fusion_preparation_stage(
    config: dict[str, Any], deep: bool = False
) -> dict[str, Any]:
    root = Path(config["fusion_preparation_root"])
    dataset_root = Path(config["fusion_datasets_root"])
    ready = json_value(root / "READY_FOR_FUSION.json")
    if (
        ready.get("status") != "READY_FOR_FUSION"
        or ready.get("ready_for_fusion_training") is not True
    ):
        raise AssertionError("READY_FOR_FUSION is not true")
    datasets = {}
    for task in FUSION_TASKS:
        item = ready.get("tasks", {}).get(task, {})
        if item.get("ready_for_fusion_training") is not True:
            raise AssertionError(f"{task} is not ready for fusion training")
        datasets[task] = validate_fusion_h5(
            dataset_root / task / "fusion_data.h5", task, deep
        )
    for name in (
        "validation_report.json",
        "zeta_all_splits_validation_report.json",
        "fusion_manifest.json",
    ):
        if not (root / name).is_file():
            raise AssertionError(f"Missing fusion preparation report: {name}")
    return {"status": "passed", "datasets": datasets}


def validate_fusion_training_stage(
    config: dict[str, Any], deep: bool = False
) -> dict[str, Any]:
    root = Path(config["fusion_training_root"])
    completion = json_value(root / "FUSION_EXPERIMENT_COMPLETE.json")
    if completion.get("FUSION_EXPERIMENT_COMPLETE") is not True:
        raise AssertionError("FUSION_EXPERIMENT_COMPLETE is not true")
    validation = json_value(root / "validation_report.json")
    expected_counts = {
        "status": "passed",
        "runs_validated": 136,
        "supervised_runs_validated": 132,
        "zero_shot_runs_validated": 4,
        "A4_reused_runs_validated": 12,
    }
    for key, expected in expected_counts.items():
        if validation.get(key) != expected:
            raise AssertionError(
                f"Fusion validation {key}={validation.get(key)!r}, "
                f"expected={expected!r}"
            )
    prediction_paths = sorted(root.rglob("test_predictions.npz"))
    if len(prediction_paths) != 136:
        raise AssertionError(
            f"Expected 136 prediction sets, found {len(prediction_paths)}"
        )
    if deep:
        for path in prediction_paths:
            validate_npz(
                path,
                (
                    "labels",
                    "probabilities",
                    "class_names",
                    "test_evaluation_count",
                ),
            )
    reuse_paths = sorted(root.glob("*/ablations/A4_without_zeta/seed_*/reuse.json"))
    if len(reuse_paths) != 12:
        raise AssertionError(f"Expected 12 A4 reuse records, found {len(reuse_paths)}")
    required = (
        "paper_table_main.csv",
        "paper_table_ablations.csv",
        "paper_table_mean_std.csv",
        "bootstrap_comparisons.csv",
        "case_analysis.csv",
        "class_gain_analysis.csv",
        "gate_analysis.csv",
        "final_report.md",
        "experiment_manifest.json",
    )
    for name in required:
        if not (root / name).is_file():
            raise AssertionError(f"Missing fusion result: {root / name}")
    return {
        "status": "passed",
        "supervised_runs": 132,
        "zero_shot_runs": 4,
        "prediction_sets": 136,
        "a4_reuse_records": 12,
        "failed_runs": completion.get("failed_runs"),
    }


def full_sha256_audit(config: dict[str, Any]) -> dict[str, Any]:
    paths: dict[str, Path] = {
        "melp_weights": Path(config["melp_weights"]),
        "zeta_checkpoint": Path(config["zeta_checkpoint"]),
    }
    for task in MELP_TASKS:
        paths[f"melp_embedding_{task}"] = (
            Path(config["melp_embeddings_root"])
            / f"melp_ptbxl_{task}_all"
            / "embeddings.h5"
        )
    for task in FUSION_TASKS:
        paths[f"fusion_data_{task}"] = (
            Path(config["fusion_datasets_root"]) / task / "fusion_data.h5"
        )
    hashes = {
        name: {
            "path": str(path),
            "size_bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
        for name, path in paths.items()
    }
    if hashes["melp_weights"]["sha256"] != MELP_WEIGHT_SHA256:
        raise AssertionError("MELP weight SHA256 mismatch")
    if hashes["zeta_checkpoint"]["sha256"] != ZETA_WEIGHT_SHA256:
        raise AssertionError("ZETA checkpoint SHA256 mismatch")
    prediction_paths = sorted(
        Path(config["fusion_training_root"]).rglob("test_predictions.npz")
    )
    hashes["fusion_prediction_collection"] = {
        "files": len(prediction_paths),
        "combined_sha256": stable_hash(
            [
                {
                    "relative": path.relative_to(
                        Path(config["fusion_training_root"])
                    ).as_posix(),
                    "sha256": sha256_file(path),
                }
                for path in prediction_paths
            ]
        ),
    }
    return hashes


def preflight(
    config: dict[str, Any], full_hash: bool = False
) -> dict[str, Any]:
    versions, dependency_errors, optional_dependency_errors = ensure_imports()
    missing: list[str] = list(dependency_errors)
    required_paths = {
        "release_root": Path(config["release_root"]),
        "ptbxl_metadata": Path(config["ptbxl_root"]) / "ptbxl_database.csv",
        "records500": Path(config["ptbxl_root"]) / "records500",
        "melp_root": Path(config["melp_root"]),
        "melp_weights": Path(config["melp_weights"]),
        "zeta_root": Path(config["zeta_root"]),
        "zeta_checkpoint": Path(config["zeta_checkpoint"]),
        "observations": Path(config["zeta_root"]) / "configs" / "observations.json",
        "flan_snapshot": Path(config["flan_t5_snapshot_root"]),
        "melp_outputs": Path(config["melp_embeddings_root"]),
        "zeta_outputs": Path(config["zeta_outputs_root"]),
        "fusion_preparation": Path(config["fusion_preparation_root"]),
        "fusion_training": Path(config["fusion_training_root"]),
    }
    for name, path in required_paths.items():
        if not path.exists():
            missing.append(f"{name}: {path}")
    small_files = (
        "config.json",
        "spiece.model",
        "tokenizer_config.json",
        "special_tokens_map.json",
    )
    snapshot = Path(config["flan_t5_snapshot_root"])
    for name in small_files:
        if not (snapshot / name).is_file():
            missing.append(f"Flan-T5 small file: {snapshot / name}")
    try:
        from transformers import T5Config, T5TokenizerFast

        T5Config.from_pretrained(snapshot, local_files_only=True)
        T5TokenizerFast.from_pretrained(snapshot, local_files_only=True)
    except Exception as error:
        missing.append(
            "Flan-T5 offline config/tokenizer load: "
            f"{type(error).__name__}: {error}"
        )
    for task in MELP_TASKS:
        for split in ("train", "val", "test"):
            for project in ("melp_root", "zeta_root"):
                path = (
                    Path(config[project])
                    / "src"
                    / "melp"
                    / "data_split"
                    / "ptbxl"
                    / task
                    / f"ptbxl_{task}_{split}.csv"
                    if project == "melp_root"
                    else Path(config[project])
                    / "data_split"
                    / "ptbxl"
                    / task
                    / f"ptbxl_{task}_{split}.csv"
                )
                if not path.is_file():
                    missing.append(f"{project} task CSV: {path}")
    cuda: dict[str, Any] = {}
    if "torch" not in dependency_errors:
        try:
            import torch

            cuda = {
                "torch": torch.__version__,
                "cuda_runtime": torch.version.cuda,
                "cuda_available": torch.cuda.is_available(),
                "gpu": (
                    torch.cuda.get_device_name(0)
                    if torch.cuda.is_available()
                    else None
                ),
            }
            requested = str(config["device"])
            if requested == "cuda" and not torch.cuda.is_available():
                missing.append("device=cuda but torch.cuda.is_available() is false")
        except Exception as error:
            missing.append(f"torch capability check: {error}")
    fresh_disk: dict[str, Any] | None = None
    if config.get("fresh_run"):
        run_root = Path(config["fresh_run_root"])
        usage = shutil.disk_usage(run_root)
        minimum_free_bytes = 20 * 1024**3
        fresh_disk = {
            "free_bytes": usage.free,
            "total_bytes": usage.total,
            "free_gib": round(usage.free / (1024**3), 2),
            "minimum_required_free_bytes": minimum_free_bytes,
            "minimum_required_free_gib": 20,
            "status": (
                "passed" if usage.free >= minimum_free_bytes else "failed"
            ),
        }
        if usage.free < minimum_free_bytes:
            missing.append(
                "Fresh Run output disk has less than 20 GiB free: "
                f"{run_root}"
            )
    if missing:
        raise PipelineError(
            "Preflight hard blockers:\n- " + "\n- ".join(missing)
        )
    report: dict[str, Any] = {
        "status": "passed",
        "checked_at": now_iso(),
        "python": platform.python_version(),
        "python_executable": sys.executable,
        "conda_environment": current_environment_name(),
        "versions": versions,
        "optional_dependency_notes": optional_dependency_errors,
        "sentencepiece_capability": (
            "standalone package available"
            if not optional_dependency_errors
            else (
                "standalone package absent; not required because the verified "
                "local tokenizer.json loads through T5TokenizerFast"
            )
        ),
        "cuda": cuda,
        "offline_environment": OFFLINE_ENVIRONMENT,
        "paths": {name: str(path) for name, path in required_paths.items()},
        "downloads_performed": [],
        "packages_installed": [],
    }
    if config.get("fresh_run"):
        isolation = validate_fresh_output_isolation(config)
        run_root = Path(config["fresh_run_root"])
        report["fresh_run"] = {
            "run_id": run_root.name,
            "run_root": str(run_root),
            "isolation": isolation,
            "disk_space": fresh_disk,
            "old_computed_outputs_allowed": False,
        }
    if full_hash:
        report["sha256_audit"] = full_sha256_audit(config)
    return report


def python_command(script: Path, *arguments: str) -> tuple[str, ...]:
    return (sys.executable, str(script), *map(str, arguments))


def resolved_device(requested: str) -> str:
    if requested != "auto":
        return requested
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def build_commands(
    config: dict[str, Any], args: argparse.Namespace
) -> list[CommandSpec]:
    source = REPOSITORY_ROOT / "src"
    commands: list[CommandSpec] = []
    device = resolved_device(args.device or str(config["device"]))
    melp_script = source / "melp_extraction" / "extract_ptbxl_batch_embeddings.py"
    probe_script = source / "melp_extraction" / "evaluate_melp_linear_probe.py"
    summary_script = source / "melp_extraction" / "summarize_melp_multiseed.py"
    for task in MELP_TASKS:
        arguments = [
            "--task",
            task,
            "--split",
            "all",
            "--batch-size",
            str(config["melp_batch_size"]),
            "--num-workers",
            str(config["num_workers"]),
            "--device",
            device,
            "--weights",
            str(config["melp_weights"]),
            "--ptbxl-root",
            str(config["ptbxl_root"]),
            "--output",
            str(
                Path(config["melp_embeddings_root"])
                / f"melp_ptbxl_{task}_all"
            ),
        ]
        if args.resume:
            arguments.append("--resume")
        commands.append(
            CommandSpec(
                f"melp.embedding.{task}",
                "melp",
                python_command(melp_script, *arguments),
                str(melp_script.parent),
                task=task,
            )
        )
    for task in MELP_TASKS:
        embedding = (
            Path(config["melp_embeddings_root"])
            / f"melp_ptbxl_{task}_all"
            / "embeddings.h5"
        )
        for seed in SEEDS:
            commands.append(
                CommandSpec(
                    f"melp.linear_probe.{task}.seed_{seed}",
                    "melp",
                    python_command(
                        probe_script,
                        "--task",
                        task,
                        "--embedding-file",
                        str(embedding),
                        "--output-root",
                        str(config["melp_linear_probe_root"]),
                        "--seed",
                        str(seed),
                        "--batch-size",
                        str(config["fusion_batch_size"]),
                        "--num-workers",
                        str(config["num_workers"]),
                        "--max-epochs",
                        "100",
                        "--patience",
                        "10",
                        "--learning-rate",
                        "0.001",
                        "--weight-decay",
                        "0.0001",
                        "--device",
                        device,
                    ),
                    str(probe_script.parent),
                    task=task,
                    model="Linear(256,num_classes)",
                    seed=seed,
                )
            )
    commands.append(
        CommandSpec(
            "melp.multiseed_summary",
            "melp",
            python_command(
                summary_script,
                "--output-root",
                str(config["melp_linear_probe_root"]),
            ),
            str(summary_script.parent),
        )
    )

    zeta_source = source / "zeta_reproduction"
    zeta_preflight = zeta_source / "preflight_zeta_ptbxl.py"
    zeta_reproduce = zeta_source / "reproduce_zeta_ptbxl.py"
    zeta_validate = zeta_source / "validate_zeta_reproduction.py"
    zeta_align = zeta_source / "align_zeta_with_melp.py"
    commands.append(
        CommandSpec(
            "zeta.preflight",
            "zeta",
            python_command(
                zeta_preflight,
                "--checkpoint",
                str(config["zeta_checkpoint"]),
                "--ptbxl-root",
                str(config["ptbxl_root"]),
                "--output-root",
                str(config["zeta_outputs_root"]),
            ),
            str(zeta_source),
        )
    )
    smoke_output = (
        Path(config["zeta_outputs_root"]) / "smoke_super_10"
    )
    commands.append(
        CommandSpec(
            "zeta.smoke.super_class.10",
            "zeta",
            python_command(
                zeta_reproduce,
                "--task",
                "super_class",
                "--checkpoint",
                str(config["zeta_checkpoint"]),
                "--ptbxl-root",
                str(config["ptbxl_root"]),
                "--output",
                str(smoke_output),
                "--batch-size",
                str(config["zeta_batch_size"]),
                "--text-batch-size",
                str(config["zeta_text_batch_size"]),
                "--max-samples",
                "10",
                "--device",
                device,
                "--repeatability-check",
                *(("--resume",) if args.resume else ()),
            ),
            str(zeta_source),
            task="super_class",
        )
    )
    for task in (*ZETA_COMPLETE_TASKS, "sub_class"):
        arguments = [
            "--task",
            task,
            "--checkpoint",
            str(config["zeta_checkpoint"]),
            "--ptbxl-root",
            str(config["ptbxl_root"]),
            "--output-root",
            str(config["zeta_outputs_root"]),
            "--batch-size",
            str(config["zeta_batch_size"]),
            "--text-batch-size",
            str(config["zeta_text_batch_size"]),
            "--device",
            device,
        ]
        if args.resume:
            arguments.append("--resume")
        commands.append(
            CommandSpec(
                f"zeta.inference.{task}",
                "zeta",
                python_command(zeta_reproduce, *arguments),
                str(zeta_source),
                task=task,
                expected_nonzero=task == "sub_class",
            )
        )
    commands.extend(
        [
            CommandSpec(
                "zeta.independent_validation",
                "zeta",
                python_command(
                    zeta_validate,
                    "--task",
                    "all",
                    "--output-root",
                    str(config["zeta_outputs_root"]),
                ),
                str(zeta_source),
            ),
            CommandSpec(
                "zeta.melp_alignment",
                "zeta",
                python_command(
                    zeta_align,
                    "--zeta-output",
                    str(config["zeta_outputs_root"]),
                    "--melp-output",
                    str(Path(config["melp_embeddings_root"])),
                ),
                str(zeta_source),
            ),
        ]
    )

    prep = source / "fusion_preparation"
    generation_script = prep / "generate_zeta_all_splits.py"
    for task in FUSION_TASKS:
        arguments = [
            "--task",
            task,
            "--batch-size",
            str(config["zeta_batch_size"]),
            "--text-batch-size",
            str(config["zeta_text_batch_size"]),
            "--device",
            device,
        ]
        if args.resume:
            arguments.append("--resume")
        commands.append(
            CommandSpec(
                f"fusion_preparation.zeta_all_splits.{task}",
                "fusion_preparation",
                python_command(generation_script, *arguments),
                str(prep),
                task=task,
            )
        )
    for command_id, script_name in (
        ("fusion_preparation.validate_zeta", "validate_zeta_all_splits.py"),
        ("fusion_preparation.create_datasets", "create_fusion_dataset.py"),
        ("fusion_preparation.validate_datasets", "validate_fusion_dataset.py"),
        ("fusion_preparation.summarize", "summarize_fusion_preparation.py"),
    ):
        script = prep / script_name
        commands.append(
            CommandSpec(
                command_id,
                "fusion_preparation",
                python_command(script),
                str(prep),
            )
        )

    training = source / "fusion_training"
    for command_id, script_name, extra in (
        ("fusion_training.train_all", "train_fusion.py", ("--all",)),
        ("fusion_training.validate", "validate_fusion_results.py", ()),
        ("fusion_training.summarize", "summarize_multiseed.py", ()),
        ("fusion_training.bootstrap", "bootstrap_compare.py", ()),
        ("fusion_training.case_analysis", "case_analysis.py", ()),
        ("fusion_training.finalize", "finalize_experiment.py", ()),
    ):
        script = training / script_name
        commands.append(
            CommandSpec(
                command_id,
                "fusion_training",
                python_command(script, *extra),
                str(training),
            )
        )
    return commands


def stage_input_fingerprint(
    stage: str, config: dict[str, Any], commands: list[CommandSpec]
) -> str:
    scripts = []
    for spec in commands:
        if spec.stage == stage and len(spec.command) >= 2:
            script = Path(spec.command[1])
            if script.is_file():
                scripts.append(
                    {
                        "path": script.relative_to(REPOSITORY_ROOT).as_posix(),
                        "sha256": sha256_file(script),
                    }
                )
    values = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in config.items()
    }
    return stable_hash(
        {
            "stage": stage,
            "config": values,
            "scripts": scripts,
            "melp_weight_sha256": MELP_WEIGHT_SHA256,
            "zeta_weight_sha256": ZETA_WEIGHT_SHA256,
        }
    )


def stage_output_fingerprint(
    stage: str, config: dict[str, Any]
) -> str:
    sentinels: dict[str, list[Path]] = {
        "preflight": [],
        "melp": [
            Path(config["melp_linear_probe_root"]) / "multiseed_summary.csv",
            *[
                Path(config["melp_embeddings_root"])
                / f"melp_ptbxl_{task}_all"
                / "embeddings.h5"
                for task in MELP_TASKS
            ],
        ],
        "zeta": [
            Path(config["zeta_outputs_root"]) / "validation_report.json",
            Path(config["zeta_outputs_root"]) / "alignment_with_melp.json",
            Path(config["zeta_outputs_root"])
            / "sub_class"
            / "blocked_report.json",
        ],
        "fusion_preparation": [
            Path(config["fusion_preparation_root"]) / "READY_FOR_FUSION.json",
            *[
                Path(config["fusion_datasets_root"])
                / task
                / "fusion_data.h5"
                for task in FUSION_TASKS
            ],
        ],
        "fusion_training": [
            Path(config["fusion_training_root"])
            / "FUSION_EXPERIMENT_COMPLETE.json",
            Path(config["fusion_training_root"]) / "validation_report.json",
            Path(config["fusion_training_root"]) / "paper_table_main.csv",
        ],
        "verify": [],
    }
    identities = []
    for path in sentinels[stage]:
        identities.append(
            {
                "path": str(path),
                "exists": path.is_file(),
                "size": path.stat().st_size if path.is_file() else None,
                "sha256": (
                    sha256_file(path)
                    if path.is_file() and path.stat().st_size < 64 * 1024 * 1024
                    else None
                ),
            }
        )
    return stable_hash(identities)


def validate_stage(
    stage: str, config: dict[str, Any], deep: bool = False
) -> dict[str, Any]:
    if stage == "preflight":
        return preflight(config, full_hash=False)
    if stage == "melp":
        return validate_melp_stage(config, deep)
    if stage == "zeta":
        return validate_zeta_stage(config, deep)
    if stage == "fusion_preparation":
        return validate_fusion_preparation_stage(config, deep)
    if stage == "fusion_training":
        return validate_fusion_training_stage(config, deep)
    if stage == "verify":
        return validate_all(config, deep)
    raise ValueError(stage)


def validate_all(
    config: dict[str, Any],
    deep: bool = False,
    full_hash: bool = False,
) -> dict[str, Any]:
    report = {
        "status": "passed",
        "validated_at": now_iso(),
        "preflight": preflight(config, full_hash=False),
        "melp": validate_melp_stage(config, deep),
        "zeta": validate_zeta_stage(config, deep),
        "fusion_preparation": validate_fusion_preparation_stage(config, deep),
        "fusion_training": validate_fusion_training_stage(config, deep),
    }
    if full_hash:
        report["sha256_audit"] = full_sha256_audit(config)
    return report


def stage_is_valid(
    stage: str, config: dict[str, Any], deep: bool = False
) -> tuple[bool, str, dict[str, Any] | None]:
    try:
        report = validate_stage(stage, config, deep)
        return True, "validated completion conditions", report
    except Exception as error:
        return False, f"{type(error).__name__}: {error}", None


def command_is_valid(
    spec: CommandSpec, config: dict[str, Any]
) -> bool:
    try:
        if spec.command_id.startswith("melp.embedding."):
            task = str(spec.task)
            validate_melp_embedding(
                Path(config["melp_embeddings_root"])
                / f"melp_ptbxl_{task}_all"
                / "embeddings.h5",
                task,
            )
            return True
        if spec.command_id.startswith("melp.linear_probe."):
            validate_melp_probe(
                Path(config["melp_linear_probe_root"]),
                str(spec.task),
                int(spec.seed),
            )
            return True
        if spec.command_id == "melp.multiseed_summary":
            return all(
                (
                    Path(config["melp_linear_probe_root"]) / name
                ).is_file()
                for name in ("multiseed_summary.csv", "paper_table_mean_std.csv")
            )
        if spec.command_id == "zeta.preflight":
            return (
                json_value(
                    Path(config["zeta_outputs_root"]) / "preflight_report.json"
                ).get("status")
                == "passed_with_sub_class_blocked"
            )
        if spec.command_id == "zeta.smoke.super_class.10":
            root = (
                Path(config["zeta_outputs_root"])
                / "smoke_super_10"
            )
            path = root / "predictions.h5"
            if not path.is_file():
                return False
            import h5py

            with h5py.File(path, "r") as handle:
                h5_valid = (
                    tuple(handle["possibility_scores"].shape) == (10, 5)
                    and bool(handle["completed"][:].all())
                )
            run_config = json_value(root / "run_config.json")
            return (
                h5_valid
                and run_config.get("status") == "completed"
                and run_config.get("repeatability", {}).get("requested") is True
                and run_config.get("repeatability", {}).get("passed") is True
            )
        if spec.command_id.startswith("zeta.inference."):
            if spec.task == "sub_class":
                blocked = json_value(
                    Path(config["zeta_outputs_root"])
                    / "sub_class"
                    / "blocked_report.json"
                )
                return (
                    blocked.get("status") == "blocked"
                    and blocked.get("missing_class") == "ISCA"
                )
            validate_zeta_prediction(
                Path(config["zeta_outputs_root"])
                / str(spec.task)
                / "predictions.h5",
                str(spec.task),
            )
            return True
        if spec.command_id == "zeta.independent_validation":
            return (
                json_value(
                    Path(config["zeta_outputs_root"]) / "validation_report.json"
                ).get("status")
                == "passed"
            )
        if spec.command_id == "zeta.melp_alignment":
            return (
                json_value(
                    Path(config["zeta_outputs_root"])
                    / "alignment_with_melp.json"
                ).get("status")
                == "passed_for_all_available_zeta_tasks"
            )
        if spec.command_id.startswith(
            "fusion_preparation.zeta_all_splits."
        ):
            task = str(spec.task)
            root = (
                Path(config["fusion_preparation_root"])
                / "zeta_all_splits"
                / task
            )
            return all(
                (root / name).is_file()
                for name in ("zeta_all_splits.h5", "evidence.h5", "run_config.json")
            )
        if spec.command_id == "fusion_preparation.validate_zeta":
            return (
                json_value(
                    Path(config["fusion_preparation_root"])
                    / "zeta_all_splits_validation_report.json"
                ).get("status")
                == "passed"
            )
        if spec.command_id == "fusion_preparation.create_datasets":
            return all(
                (
                    Path(config["fusion_datasets_root"])
                    / task
                    / "fusion_data.h5"
                ).is_file()
                for task in FUSION_TASKS
            )
        if spec.command_id == "fusion_preparation.validate_datasets":
            return (
                json_value(
                    Path(config["fusion_preparation_root"])
                    / "validation_report.json"
                ).get("status")
                == "passed"
            )
        if spec.command_id == "fusion_preparation.summarize":
            return (
                json_value(
                    Path(config["fusion_preparation_root"])
                    / "READY_FOR_FUSION.json"
                ).get("ready_for_fusion_training")
                is True
            )
        if spec.command_id == "fusion_training.train_all":
            validate_fusion_training_stage(config, deep=False)
            return True
        if spec.command_id.startswith("fusion_training."):
            return validate_fusion_training_stage(config, deep=False)["status"] == "passed"
    except Exception:
        return False
    return False


def execute_command(
    spec: CommandSpec,
    environment: dict[str, str],
    log_path: Path,
) -> tuple[int, float]:
    started = time.perf_counter()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    stop_tail = threading.Event()

    def tail_log() -> None:
        position = 0
        while not stop_tail.is_set():
            if log_path.is_file():
                with log_path.open(
                    "r", encoding="utf-8", errors="replace"
                ) as reader:
                    reader.seek(position)
                    chunk = reader.read()
                    position = reader.tell()
                if chunk:
                    print(chunk, end="", flush=True)
            stop_tail.wait(0.1)
        if log_path.is_file():
            with log_path.open(
                "r", encoding="utf-8", errors="replace"
            ) as reader:
                reader.seek(position)
                chunk = reader.read()
            if chunk:
                print(chunk, end="", flush=True)

    tail_thread = threading.Thread(
        target=tail_log,
        name=f"log-tail-{spec.command_id}",
        daemon=True,
    )
    tail_thread.start()
    try:
        with log_path.open("w", encoding="utf-8", newline="") as log_handle:
            completed = subprocess.run(
                list(spec.command),
                check=False,
                cwd=spec.cwd,
                env=environment,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
    finally:
        stop_tail.set()
        tail_thread.join(timeout=5)
    return completed.returncode, time.perf_counter() - started


def command_record(
    spec: CommandSpec,
    status: str,
    input_fingerprint: str,
    output_fingerprint: str,
    started_at: str,
    finished_at: str,
    duration: float,
    exit_code: int | None,
    log_path: Path | None,
    skipped_reason: str | None = None,
) -> dict[str, Any]:
    return {
        "command_id": spec.command_id,
        "stage": spec.stage,
        "task": spec.task,
        "model": spec.model,
        "seed": spec.seed,
        "status": status,
        "started_at": started_at,
        "finished_at": finished_at,
        "duration": duration,
        "exit_code": exit_code,
        "command": list(spec.command),
        "cwd": spec.cwd,
        "log_path": str(log_path) if log_path else None,
        "input_fingerprint": input_fingerprint,
        "output_fingerprint": output_fingerprint,
        "skipped_reason": skipped_reason,
    }


def markdown_report(title: str, payload: dict[str, Any]) -> str:
    return (
        f"# {title}\n\n"
        f"- Status: `{payload.get('status', 'unknown')}`\n"
        f"- Generated: `{payload.get('generated_at') or payload.get('validated_at')}`\n"
        "\n```json\n"
        + json.dumps(payload, ensure_ascii=False, indent=2)
        + "\n```\n"
    )


def write_stage_marker(
    run_dir: Path,
    stage: str,
    report: dict[str, Any],
    input_fingerprint: str,
    output_fingerprint: str,
) -> Path:
    names = {
        "preflight": "PREFLIGHT_STAGE_COMPLETE.json",
        "melp": "MELP_STAGE_COMPLETE.json",
        "zeta": "ZETA_STAGE_COMPLETE.json",
        "fusion_preparation": "FUSION_PREPARATION_STAGE_COMPLETE.json",
        "fusion_training": "FUSION_TRAINING_STAGE_COMPLETE.json",
        "verify": "PIPELINE_VERIFICATION_COMPLETE.json",
    }
    marker = {
        "stage": stage,
        "status": "complete",
        "completed_at": now_iso(),
        "input_fingerprint": input_fingerprint,
        "output_fingerprint": output_fingerprint,
        "validation": report,
    }
    path = run_dir / names[stage]
    atomic_write_json(path, marker)
    return path


class Pipeline:
    def __init__(
        self,
        args: argparse.Namespace,
        config: dict[str, Any],
        argv: Sequence[str],
    ) -> None:
        self.args = args
        self.config = dict(config)
        if args.device:
            self.config["device"] = args.device
        self.argv = list(argv)
        self.run_id = args.run_id or "default"
        log_root = (
            args.log_root.resolve()
            if args.log_root
            else Path(self.config["pipeline_log_root"])
        )
        self.run_dir = (
            Path(self.config["fresh_run_root"])
            if self.config.get("fresh_run")
            else log_root / self.run_id
        )
        self.state_path = self.run_dir / "pipeline_state.json"
        self.commands = build_commands(self.config, args)
        self.command_isolation = (
            validate_fresh_command_isolation(self.commands, self.config)
            if self.config.get("fresh_run")
            else None
        )
        self.environment = pipeline_environment(self.config)
        self.state: dict[str, Any] = {
            "run_id": self.run_id,
            "created_at": now_iso(),
            "updated_at": now_iso(),
            "repository_root": str(REPOSITORY_ROOT),
            "config_path": str(args.config.resolve()),
            "config_fingerprint": stable_hash(
                {
                    key: str(value) if isinstance(value, Path) else value
                    for key, value in self.config.items()
                }
            ),
            "mode": (
                "dry_run"
                if args.dry_run
                else "validate_only"
                if args.validate_only
                else "smoke_only"
                if args.smoke_only
                else "pipeline"
            ),
            "fresh_run": bool(self.config.get("fresh_run")),
            "old_outputs_reused": False if self.config.get("fresh_run") else None,
            "command_isolation": self.command_isolation,
            "commands": [],
            "stages": {},
        }
        if args.resume and self.state_path.is_file():
            previous = json_value(self.state_path)
            if previous.get("config_fingerprint") == self.state["config_fingerprint"]:
                self.state["previous_commands"] = previous.get("commands", [])
                self.state["resumed_from"] = previous.get("updated_at")
        self.input_manifest: dict[str, Any] | None = None

    def prepare_fresh_provenance(self) -> None:
        if not self.config.get("fresh_run"):
            return
        self.input_manifest = ensure_input_manifest(
            self.run_dir, self.config, self.args
        )
        isolation = validate_fresh_output_isolation(self.config)
        print(
            json.dumps(
                {
                    "run_id": self.run_id,
                    "fresh_run": True,
                    "input_root": str(self.config["ptbxl_root"]),
                    "output_root": str(self.run_dir),
                    "reuse_old_computed_outputs": False,
                    "pretrained_checkpoints_reused": True,
                    "output_isolation": isolation["status"],
                },
                ensure_ascii=False,
                indent=2,
            ),
            flush=True,
        )

    def save_state(self) -> None:
        self.state["updated_at"] = now_iso()
        atomic_write_json(self.state_path, self.state)

    def dry_run(self) -> int:
        basic_preflight = preflight(self.config, full_hash=False)
        selected = selected_stages(
            self.args.from_stage, self.args.to_stage
        )
        plan_commands = []
        for spec in self.commands:
            if spec.stage not in selected:
                continue
            valid = command_is_valid(spec, self.config)
            decision = (
                "execute"
                if spec.stage in self.args.force_stage
                else "skip"
                if self.args.resume and valid
                else "resume"
                if self.args.resume
                else "execute"
            )
            plan_commands.append(
                {
                    **asdict(spec),
                    "command": list(spec.command),
                    "decision": decision,
                    "completion_valid": valid,
                }
            )
        plan = {
            "status": "passed",
            "generated_at": now_iso(),
            "dry_run": True,
            "subprocesses_executed": 0,
            "selected_stages": list(selected),
            "stage_order": list(STAGES),
            "preflight": basic_preflight,
            "fresh_run": bool(self.config.get("fresh_run")),
            "run_id": self.run_id,
            "input_path": str(self.config["ptbxl_root"]),
            "output_path": str(self.run_dir),
            "old_computed_outputs_reused": False
            if self.config.get("fresh_run")
            else None,
            "commands": plan_commands,
        }
        atomic_write_json(self.run_dir / "dry_run_plan.json", plan)
        atomic_write_text(
            self.run_dir / "dry_run_plan.md",
            markdown_report("EG-MZF Dry Run Plan", plan),
        )
        self.state["dry_run"] = plan
        self.save_state()
        if self.input_manifest is not None:
            assert_legacy_sentinels_unchanged(
                self.config, self.input_manifest
            )
        print(json.dumps(
            {
                "status": "passed",
                "subprocesses_executed": 0,
                "commands_planned": len(plan_commands),
                "skip": sum(item["decision"] == "skip" for item in plan_commands),
                "resume": sum(item["decision"] == "resume" for item in plan_commands),
                "execute": sum(item["decision"] == "execute" for item in plan_commands),
                "plan": str(self.run_dir / "dry_run_plan.json"),
            },
            ensure_ascii=False,
            indent=2,
        ))
        return 0

    def validate_only(self) -> int:
        report = validate_all(self.config, deep=True, full_hash=True)
        report.update(
            {
                "generated_at": now_iso(),
                "validate_only": True,
                "training_executed": False,
                "model_inference_executed": False,
                "downloads_performed": [],
                "packages_installed": [],
            }
        )
        atomic_write_json(self.run_dir / "validate_only_report.json", report)
        atomic_write_text(
            self.run_dir / "validate_only_report.md",
            markdown_report("EG-MZF Validate-Only Report", report),
        )
        self.state["validate_only"] = report
        self.save_state()
        if self.args.print_results:
            print_core_results(Path(self.config["fusion_training_root"]))
        print(json.dumps(
            {
                "status": report["status"],
                "prediction_sets": report["fusion_training"]["prediction_sets"],
                "report": str(self.run_dir / "validate_only_report.json"),
            },
            ensure_ascii=False,
            indent=2,
        ))
        return 0

    def smoke_only(self) -> int:
        smoke_root = Path(self.config["temporary_root"]) / (
            f"eg_mzf_smoke_{self.run_id}"
        )
        smoke_root.mkdir(parents=True, exist_ok=True)
        source = REPOSITORY_ROOT / "src"
        device = resolved_device(
            self.args.device or str(self.config["device"])
        )
        specs = [
            CommandSpec(
                "smoke.melp.one_sample",
                "melp",
                python_command(
                    source
                    / "melp_extraction"
                    / "extract_ptbxl_batch_embeddings.py",
                    "--task",
                    "super_class",
                    "--split",
                    "train",
                    "--max-samples",
                    "1",
                    "--batch-size",
                    "1",
                    "--num-workers",
                    "0",
                    "--device",
                    device,
                    "--weights",
                    str(self.config["melp_weights"]),
                    "--ptbxl-root",
                    str(self.config["ptbxl_root"]),
                    "--output",
                    str(smoke_root / "melp"),
                ),
                str(source / "melp_extraction"),
            ),
            CommandSpec(
                "smoke.zeta.one_sample",
                "zeta",
                python_command(
                    source / "zeta_reproduction" / "reproduce_zeta_ptbxl.py",
                    "--task",
                    "super_class",
                    "--checkpoint",
                    str(self.config["zeta_checkpoint"]),
                    "--ptbxl-root",
                    str(self.config["ptbxl_root"]),
                    "--output",
                    str(smoke_root / "zeta"),
                    "--max-samples",
                    "1",
                    "--batch-size",
                    "1",
                    "--text-batch-size",
                    str(self.config["zeta_text_batch_size"]),
                    "--device",
                    device,
                ),
                str(source / "zeta_reproduction"),
            ),
        ]
        for spec in specs:
            log_path = self.run_dir / "logs" / f"{spec.command_id}.log"
            exit_code, duration = execute_command(
                spec, self.environment, log_path
            )
            if exit_code != 0:
                raise PipelineError(
                    f"Smoke command failed: {spec.command_id}; see {log_path}"
                )
            self.state["commands"].append(
                command_record(
                    spec,
                    "completed",
                    stable_hash(list(spec.command)),
                    stable_hash({"exit_code": exit_code}),
                    now_iso(),
                    now_iso(),
                    duration,
                    exit_code,
                    log_path,
                )
            )
            self.save_state()
        self._smoke_fusion_training(smoke_root)
        report = {
            "status": "passed",
            "generated_at": now_iso(),
            "temporary_output": str(smoke_root),
            "formal_outputs_modified": False,
            "checks": [
                "MELP one-sample model load and ECG encoding",
                "ZETA strict load and one-sample inference",
                "fresh MELP embedding read without historical fusion_data",
                "one optimizer step with the released model factory",
                "post-processing module imports",
            ],
        }
        atomic_write_json(self.run_dir / "smoke_only_report.json", report)
        self.state["smoke_only"] = report
        self.save_state()
        if self.input_manifest is not None:
            assert_legacy_sentinels_unchanged(
                self.config, self.input_manifest
            )
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0

    def _smoke_fusion_training(self, smoke_root: Path) -> None:
        import h5py
        import numpy as np
        import torch

        training_source = REPOSITORY_ROOT / "src" / "fusion_training"
        sys.path.insert(0, str(training_source))
        try:
            models = importlib.import_module("fusion_models")
            for name in (
                "validate_fusion_results",
                "summarize_multiseed",
                "bootstrap_compare",
                "case_analysis",
                "finalize_experiment",
            ):
                source_path = training_source / f"{name}.py"
                compile(source_path.read_bytes(), str(source_path), "exec")
            path = (
                smoke_root / "melp" / "embeddings.h5"
                if self.config.get("fresh_run")
                else Path(self.config["fusion_datasets_root"])
                / "super_class"
                / "fusion_data.h5"
            )
            with h5py.File(path, "r") as handle:
                feature_key = (
                    "global_embedding"
                    if self.config.get("fresh_run")
                    else "melp_global_embedding"
                )
                features = torch.from_numpy(
                    handle[feature_key][:2].astype(np.float32)
                )
                labels = torch.from_numpy(
                    handle["labels"][:2].astype(np.float32)
                )
            model = models.create_model("M1_melp_global", labels.shape[1])
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=1e-3, weight_decay=1e-4
            )
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                model(features), labels
            )
            loss.backward()
            optimizer.step()
            atomic_write_json(
                smoke_root / "fusion_training_smoke.json",
                {
                    "status": "passed",
                    "samples": int(features.shape[0]),
                    "source": str(path),
                    "old_computed_outputs_reused": False
                    if self.config.get("fresh_run")
                    else None,
                    "loss": float(loss.item()),
                    "formal_checkpoint_saved": False,
                },
            )
        finally:
            if str(training_source) in sys.path:
                sys.path.remove(str(training_source))

    def run_pipeline(self) -> int:
        selected = selected_stages(
            self.args.from_stage, self.args.to_stage
        )
        self.run_dir.mkdir(parents=True, exist_ok=True)
        progress_labels = {
            "preflight": "[0/6] Preflight",
            "melp": "[1/6] MELP extraction and baseline",
            "zeta": "[2/6] ZETA reproduction",
            "fusion_preparation": "[3/6] Fusion preparation",
            "fusion_training": "[4/6] Fusion training",
            "verify": "[6/6] Final verification",
        }
        for stage in selected:
            if self.config.get("fresh_run"):
                print(f"\n{progress_labels[stage]}", flush=True)
            input_fingerprint = stage_input_fingerprint(
                stage, self.config, self.commands
            )
            valid_before, reason, report_before = stage_is_valid(
                stage, self.config, deep=False
            )
            forced = stage in self.args.force_stage
            stage_specs = [
                spec for spec in self.commands if spec.stage == stage
            ]
            commands_valid_before = all(
                command_is_valid(spec, self.config) for spec in stage_specs
            )
            if (
                stage != "verify"
                and self.args.resume
                and valid_before
                and commands_valid_before
                and not forced
            ):
                output_fingerprint = stage_output_fingerprint(
                    stage, self.config
                )
                for spec in stage_specs:
                    timestamp = now_iso()
                    record = command_record(
                        spec,
                        "skipped",
                        input_fingerprint,
                        output_fingerprint,
                        timestamp,
                        timestamp,
                        0.0,
                        None,
                        None,
                        "resume: stage outputs passed content and completion validation",
                    )
                    self.state["commands"].append(record)
                report = report_before or {"status": "passed"}
                marker = write_stage_marker(
                    self.run_dir,
                    stage,
                    report,
                    input_fingerprint,
                    output_fingerprint,
                )
                self.state["stages"][stage] = {
                    "status": "skipped_validated",
                    "reason": reason,
                    "marker": str(marker),
                }
                self.save_state()
                print(f"[{stage}] SKIP: validated existing outputs", flush=True)
                continue

            if stage == "preflight":
                report = preflight(self.config, full_hash=False)
            elif stage == "verify":
                report = validate_all(self.config, deep=True, full_hash=False)
            else:
                upstream_executed = False
                statistical_progress_printed = False
                for index, spec in enumerate(stage_specs):
                    individually_valid = command_is_valid(spec, self.config)
                    if (
                        self.args.resume
                        and individually_valid
                        and not forced
                        and not upstream_executed
                    ):
                        timestamp = now_iso()
                        self.state["commands"].append(
                            command_record(
                                spec,
                                "skipped",
                                input_fingerprint,
                                stage_output_fingerprint(stage, self.config),
                                timestamp,
                                timestamp,
                                0.0,
                                None,
                                None,
                                "resume: command output validated",
                            )
                        )
                        self.save_state()
                        print(
                            f"[{stage}] SKIP {spec.command_id}: validated",
                            flush=True,
                        )
                        continue
                    if (
                        self.config.get("fresh_run")
                        and stage == "fusion_training"
                        and spec.command_id != "fusion_training.train_all"
                        and not statistical_progress_printed
                    ):
                        print("\n[5/6] Statistical analysis", flush=True)
                        statistical_progress_printed = True
                    started_at = now_iso()
                    log_path = (
                        self.run_dir
                        / "logs"
                        / f"{index:02d}_{spec.command_id}.log"
                    )
                    print(
                        f"[{stage}] RUN {spec.command_id}\n"
                        + " ".join(spec.command),
                        flush=True,
                    )
                    if self.config.get("fresh_run") and spec.task:
                        if spec.command_id.startswith("melp.embedding."):
                            print(
                                f"[MELP][{spec.task}] extracting...",
                                flush=True,
                            )
                        elif spec.command_id.startswith("zeta.inference."):
                            print(
                                f"[ZETA][{spec.task}] inferring...",
                                flush=True,
                            )
                        elif spec.command_id.startswith(
                            "fusion_preparation.zeta_all_splits."
                        ):
                            print(
                                f"[FUSION PREP][{spec.task}] generating...",
                                flush=True,
                            )
                    exit_code, duration = execute_command(
                        spec, self.environment, log_path
                    )
                    finished_at = now_iso()
                    expected_block = (
                        spec.expected_nonzero
                        and exit_code != 0
                        and command_is_valid(spec, self.config)
                    )
                    success = exit_code == 0 or expected_block
                    self.state["commands"].append(
                        command_record(
                            spec,
                            "completed_expected_block"
                            if expected_block
                            else "completed"
                            if success
                            else "failed",
                            input_fingerprint,
                            stage_output_fingerprint(stage, self.config),
                            started_at,
                            finished_at,
                            duration,
                            exit_code,
                            log_path,
                            "ISCA blocked_expected"
                            if expected_block
                            else None,
                        )
                    )
                    self.save_state()
                    if not success:
                        self.state["stages"][stage] = {
                            "status": "failed",
                            "command_id": spec.command_id,
                            "exit_code": exit_code,
                            "log_path": str(log_path),
                        }
                        self.save_state()
                        raise PipelineError(
                            f"{spec.command_id} failed with exit code "
                            f"{exit_code}; dependent stages were not run. "
                            f"See {log_path}"
                        )
                    if self.config.get("fresh_run") and spec.task:
                        if spec.command_id.startswith("melp.embedding."):
                            print(
                                f"[MELP][{spec.task}] completed",
                                flush=True,
                            )
                        elif spec.command_id.startswith("zeta.inference."):
                            print(
                                f"[ZETA][{spec.task}] completed",
                                flush=True,
                            )
                        elif spec.command_id.startswith(
                            "fusion_preparation.zeta_all_splits."
                        ):
                            print(
                                f"[FUSION PREP][{spec.task}] completed",
                                flush=True,
                            )
                    upstream_executed = True
                report = validate_stage(stage, self.config, deep=False)

            output_fingerprint = stage_output_fingerprint(stage, self.config)
            marker = write_stage_marker(
                self.run_dir,
                stage,
                report,
                input_fingerprint,
                output_fingerprint,
            )
            self.state["stages"][stage] = {
                "status": "completed",
                "marker": str(marker),
                "forced": forced,
            }
            self.save_state()
            print(f"[{stage}] COMPLETE", flush=True)

        if "verify" in selected:
            final_report = validate_all(
                self.config, deep=True, full_hash=False
            )
            if self.config.get("fresh_run"):
                if self.input_manifest is None:
                    raise PipelineError("Fresh Run input manifest was not prepared")
                completion = finalize_fresh_reproduction(
                    self.config,
                    self.args,
                    final_report,
                    self.input_manifest,
                )
                self.state["ONE_CLICK_FRESH_REPRODUCTION_COMPLETE"] = True
                self.state["fresh_completion"] = completion
                self.save_state()
                print_core_results(Path(self.config["fusion_training_root"]))
                print(
                    "ONE_CLICK_FRESH_REPRODUCTION_COMPLETE=true",
                    flush=True,
                )
            else:
                one_click = {
                    "ONE_CLICK_PIPELINE_COMPLETE": True,
                    "completed_at": now_iso(),
                    "run_id": self.run_id,
                    "config_fingerprint": self.state["config_fingerprint"],
                    "selected_stages": list(selected),
                    "training_reexecuted": any(
                        item["command_id"] == "fusion_training.train_all"
                        and item["status"] == "completed"
                        for item in self.state["commands"]
                    ),
                    "melp_or_zeta_full_inference_reexecuted": any(
                        (
                            item["command_id"].startswith("melp.embedding.")
                            or item["command_id"].startswith("zeta.inference.")
                        )
                        and item["status"].startswith("completed")
                        for item in self.state["commands"]
                    ),
                    "validation": final_report,
                }
                atomic_write_json(
                    self.run_dir / "ONE_CLICK_PIPELINE_COMPLETE.json", one_click
                )
                atomic_write_json(
                    REPOSITORY_ROOT / "ONE_CLICK_PIPELINE_COMPLETE.json",
                    one_click,
                )
                self.state["ONE_CLICK_PIPELINE_COMPLETE"] = True
                self.save_state()
                if self.args.print_results:
                    print_core_results(
                        Path(self.config["fusion_training_root"])
                    )
                print("ONE_CLICK_PIPELINE_COMPLETE=true", flush=True)
        print("ONE_CLICK_PYTHON_ENTRY_COMPLETE=true", flush=True)
        return 0


def main(argv: Sequence[str] | None = None) -> int:
    effective_argv = list(sys.argv[1:] if argv is None else argv)
    try:
        args = parse_args(effective_argv)
        reexec_result = maybe_reexecute(args, effective_argv)
        if reexec_result is not None:
            return reexec_result
        config = load_config(args.config.resolve())
        if args.conda_env:
            config["conda_env"] = args.conda_env
        config, _ = prepare_execution_config(args, config)
        pipeline = Pipeline(args, config, effective_argv)
        lock = PipelineLock(
            REPOSITORY_ROOT / "pipeline.lock",
            pipeline.run_id,
            effective_argv,
        )
        with lock:
            pipeline.run_dir.mkdir(parents=True, exist_ok=True)
            pipeline.prepare_fresh_provenance()
            if args.dry_run:
                return pipeline.dry_run()
            if args.validate_only:
                return pipeline.validate_only()
            if args.smoke_only:
                return pipeline.smoke_only()
            return pipeline.run_pipeline()
    except KeyboardInterrupt:
        print("Pipeline interrupted by user.", file=sys.stderr)
        return 130
    except (PipelineError, AssertionError, OSError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
