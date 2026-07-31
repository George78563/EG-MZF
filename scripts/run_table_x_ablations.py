"""Run the compact Table-X ablation set sequentially with isolated outputs."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path


RELEASE_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = RELEASE_ROOT.parent
RUN_ROOT = WORKSPACE / "reproduction_runs" / "ablation_table_x_001"
TRAINING_ROOT = RUN_ROOT / "fusion_training"
LOG_ROOT = RUN_ROOT / "logs"
PREPARATION_ROOT = (
    WORKSPACE
    / "reproduction_runs"
    / "full_reproduction_002"
    / "fusion_preparation"
)
DATASETS_ROOT = PREPARATION_ROOT / "fusion_datasets"
TRAIN_SCRIPT = RELEASE_ROOT / "src" / "fusion_training" / "train_fusion.py"

TASKS = ("super_class", "rhythm", "form", "sub_class_official22")
SEEDS = (42, 123, 2026)
STAGES = (
    ("00_reference_m6", "M6_evidence_gated", "EG-MZF full reference"),
    ("01_without_beat", "A1_without_beat", "w/o Beat"),
    (
        "02_probability_only_evidence",
        "A5_probability_only_gate",
        "Probability-only Evidence",
    ),
    ("03_without_evidence_gate", "A3_without_gate", "w/o Evidence Gate"),
    ("04_without_zeta", "A4_without_zeta_strict", "w/o ZETA"),
)


def now() -> str:
    return datetime.now().astimezone().isoformat()


def write_json(path: Path, value: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def append(path: Path, text: str) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(text)
        handle.flush()


def main() -> None:
    if Path(sys.prefix).name.lower() != "melp_fusion":
        raise RuntimeError(f"melp_fusion is required; got {sys.executable}")
    for required in (TRAIN_SCRIPT, PREPARATION_ROOT, DATASETS_ROOT):
        if not required.exists():
            raise FileNotFoundError(required)

    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    TRAINING_ROOT.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment.update(
        {
            "EG_MZF_FUSION_TRAINING_ROOT": str(TRAINING_ROOT),
            "EG_MZF_FUSION_PREPARATION_ROOT": str(PREPARATION_ROOT),
            "EG_MZF_FUSION_DATASETS_ROOT": str(DATASETS_ROOT),
            "EG_MZF_DISABLE_A4_LEGACY_REUSE": "1",
            "PYTHONUTF8": "1",
            "PYTHONUNBUFFERED": "1",
        }
    )
    config = {
        "status": "running",
        "started_at": now(),
        "python": sys.executable,
        "release_root": str(RELEASE_ROOT),
        "source_preparation_root": str(PREPARATION_ROOT),
        "output_root": str(RUN_ROOT),
        "tasks": TASKS,
        "seeds": SEEDS,
        "stages": [
            {"stage": stage, "model": model, "paper_label": label}
            for stage, model, label in STAGES
        ],
        "scientific_control": (
            "All four ablations use the M6 evidence-model training protocol; "
            "A4 is trained strictly rather than reusing M2."
        ),
    }
    write_json(RUN_ROOT / "run_config.json", config)

    failures: list[dict[str, object]] = []
    stage_reports = []
    overall_log = LOG_ROOT / "00_overall.log"
    append(overall_log, f"{now()} | START Table-X ablation experiment\n")

    for stage_index, (stage_name, model, paper_label) in enumerate(STAGES):
        stage_log = LOG_ROOT / f"{stage_index + 1:02d}_{stage_name}.log"
        stage_started = now()
        append(
            stage_log,
            f"{stage_started} | START {paper_label} ({model})\n",
        )
        completed = 0
        stage_failures = 0
        for task in TASKS:
            for seed in SEEDS:
                command = [
                    sys.executable,
                    str(TRAIN_SCRIPT),
                    "--task",
                    task,
                    "--model",
                    model,
                    "--seed",
                    str(seed),
                ]
                append(
                    stage_log,
                    f"{now()} | RUN task={task} seed={seed}\n"
                    + subprocess.list2cmdline(command)
                    + "\n",
                )
                succeeded = False
                last_return_code = None
                for attempt in range(1, 4):
                    process = subprocess.run(
                        command,
                        cwd=str(TRAIN_SCRIPT.parent),
                        env=environment,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                    )
                    last_return_code = process.returncode
                    append(
                        stage_log,
                        f"{now()} | ATTEMPT {attempt} exit={process.returncode}\n"
                        + process.stdout
                        + "\n",
                    )
                    if process.returncode == 0:
                        succeeded = True
                        completed += 1
                        break
                if not succeeded:
                    stage_failures += 1
                    failures.append(
                        {
                            "stage": stage_name,
                            "paper_label": paper_label,
                            "model": model,
                            "task": task,
                            "seed": seed,
                            "return_code": last_return_code,
                            "stage_log": str(stage_log),
                        }
                    )
        stage_report = {
            "stage": stage_name,
            "paper_label": paper_label,
            "model": model,
            "started_at": stage_started,
            "finished_at": now(),
            "expected_runs": len(TASKS) * len(SEEDS),
            "completed_runs": completed,
            "failed_runs": stage_failures,
            "log": str(stage_log),
            "status": "completed" if stage_failures == 0 else "completed_with_failures",
        }
        stage_reports.append(stage_report)
        write_json(RUN_ROOT / f"{stage_name}_complete.json", stage_report)
        append(
            stage_log,
            f"{now()} | END status={stage_report['status']} "
            f"completed={completed} failed={stage_failures}\n",
        )
        append(
            overall_log,
            f"{now()} | STAGE {paper_label} status={stage_report['status']} "
            f"completed={completed} failed={stage_failures}\n",
        )

    config.update(
        {
            "status": "completed" if not failures else "completed_with_failures",
            "finished_at": now(),
            "stage_reports": stage_reports,
            "failures": failures,
        }
    )
    write_json(RUN_ROOT / "run_config.json", config)
    write_json(
        RUN_ROOT / "TABLE_X_ABLATION_TRAINING_COMPLETE.json",
        {
            "status": config["status"],
            "finished_at": config["finished_at"],
            "expected_runs": len(STAGES) * len(TASKS) * len(SEEDS),
            "completed_runs": sum(x["completed_runs"] for x in stage_reports),
            "failed_runs": len(failures),
            "stage_reports": stage_reports,
        },
    )
    append(
        overall_log,
        f"{now()} | END status={config['status']} failures={len(failures)}\n",
    )
    if failures:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
