"""Run the complete EG-MZF v2 Table-X experiment with isolated outputs."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path


RELEASE_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = RELEASE_ROOT.parent
RUN_ROOT = WORKSPACE / "reproduction_runs" / "ablation_table_x_v2_001"
TRAINING_ROOT = RUN_ROOT / "fusion_training"
LOG_ROOT = RUN_ROOT / "logs"
PREPARATION_ROOT = (
    WORKSPACE / "reproduction_runs" / "full_reproduction_002" / "fusion_preparation"
)
DATASETS_ROOT = PREPARATION_ROOT / "fusion_datasets"
TRAIN_SCRIPT = (
    RELEASE_ROOT / "src" / "fusion_training_v2" / "train_fusion_v2.py"
)

TASKS = ("super_class", "rhythm", "form", "sub_class_official22")
SEEDS = (42, 123, 2026)
STAGES = (
    ("00_full", "V2_full", "EG-MZF v2 (Full)"),
    (
        "01_without_classwise_beat",
        "V2_without_classwise_beat",
        "w/o Class-wise Beat Attention",
    ),
    ("02_zeta_score_only", "V2_zeta_score_only", "ZETA Score Only"),
    (
        "03_without_reliability_gate",
        "V2_without_reliability_gate",
        "w/o Reliability Gate",
    ),
    (
        "04_without_zeta_evidence",
        "V2_without_zeta_evidence",
        "w/o ZETA Evidence",
    ),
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
            "EG_MZF_V2_TRAINING_ROOT": str(TRAINING_ROOT),
            "EG_MZF_FUSION_PREPARATION_ROOT": str(PREPARATION_ROOT),
            "EG_MZF_FUSION_DATASETS_ROOT": str(DATASETS_ROOT),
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
        "development_policy": (
            "Architecture was checked using train/validation only. Formal test is "
            "evaluated exactly once per task/model/seed after checkpoint and "
            "validation thresholds are fixed."
        ),
        "planned_target_values_are_not_used_as_optimization_constraints": True,
    }
    write_json(RUN_ROOT / "run_config.json", config)
    overall_log = LOG_ROOT / "00_overall.log"
    append(overall_log, f"{now()} | START EG-MZF v2 Table-X experiment\n")
    failures: list[dict[str, object]] = []
    stage_reports: list[dict[str, object]] = []

    for stage_index, (stage_name, model, paper_label) in enumerate(STAGES):
        stage_log = LOG_ROOT / f"{stage_index + 1:02d}_{stage_name}.log"
        stage_started = now()
        append(stage_log, f"{stage_started} | START {paper_label} ({model})\n")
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
        report = {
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
        stage_reports.append(report)
        write_json(RUN_ROOT / f"{stage_name}_complete.json", report)
        append(
            stage_log,
            f"{now()} | END status={report['status']} completed={completed} "
            f"failed={stage_failures}\n",
        )
        append(
            overall_log,
            f"{now()} | STAGE {paper_label} status={report['status']} "
            f"completed={completed} failed={stage_failures}\n",
        )

    final_status = "completed" if not failures else "completed_with_failures"
    config.update(
        {
            "status": final_status,
            "finished_at": now(),
            "stage_reports": stage_reports,
            "failures": failures,
        }
    )
    write_json(RUN_ROOT / "run_config.json", config)
    write_json(
        RUN_ROOT / "TABLE_X_V2_TRAINING_COMPLETE.json",
        {
            "status": final_status,
            "finished_at": config["finished_at"],
            "expected_runs": len(STAGES) * len(TASKS) * len(SEEDS),
            "completed_runs": sum(x["completed_runs"] for x in stage_reports),
            "failed_runs": len(failures),
            "stage_reports": stage_reports,
        },
    )
    append(
        overall_log,
        f"{now()} | END status={final_status} failures={len(failures)}\n",
    )
    if failures:
        raise SystemExit(2)


if __name__ == "__main__":
    main()

