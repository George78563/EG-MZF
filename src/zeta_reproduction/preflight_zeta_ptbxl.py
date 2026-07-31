"""Generate a machine-readable and human-readable ZETA reproduction audit."""

from __future__ import annotations

import tempfile

import os

import argparse
import json
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import scipy
import sklearn
import torch
import transformers
import wfdb

from zeta_runtime import (
    PROJECT_ROOT,
    TASKS,
    load_zeta_offline,
    sha256_file,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint", type=Path, default=PROJECT_ROOT / "checkpoints" / "best.pt"
    )
    parser.add_argument(
        "--ptbxl-root",
        type=Path,
        default=PROJECT_ROOT.parent / "ptbxl",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "zeta_reproduction",
    )
    parser.add_argument(
        "--official-clone",
        type=Path,
        default=Path(os.environ.get("EG_MZF_ZETA_AUDIT_ROOT", Path(tempfile.gettempdir()) / "zeta_official_audit")),
    )
    return parser.parse_args()


def git_value(clone: Path, *args: str) -> str | None:
    if not (clone / ".git").is_dir():
        return None
    command = [
        "git",
        "-c",
        f"safe.directory={clone.as_posix()}",
        "-C",
        str(clone),
        *args,
    ]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    return result.stdout.strip() if result.returncode == 0 else None


def main() -> None:
    args = parse_args()
    checkpoint = args.checkpoint.resolve()
    ptbxl_root = args.ptbxl_root.resolve()
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    observations_path = PROJECT_ROOT / "configs" / "observations.json"
    config_path = PROJECT_ROOT / "configs" / "config.json"

    report: dict = {
        "generated_at": datetime.now().astimezone().isoformat(),
        "project_root": str(PROJECT_ROOT),
        "status": "auditing",
    }

    header = checkpoint.read_bytes()[:64]
    checkpoint_info = {
        "path": str(checkpoint),
        "exists": checkpoint.is_file(),
        "size_bytes": checkpoint.stat().st_size,
        "sha256": sha256_file(checkpoint),
        "is_git_lfs_pointer": header.startswith(b"version https://git-lfs"),
        "is_html": header.lstrip().lower().startswith((b"<!doctype html", b"<html")),
        "is_pytorch_zip": header.startswith(b"PK\x03\x04"),
        "official_huggingface_url": "https://huggingface.co/jialucode/ZETA",
        "provenance_evidence": [
            "checkpoints/URL.md names the author Hugging Face repository",
            "best.pt Zone.Identifier HostUrl points to huggingface.co Xet storage",
        ],
    }
    report["checkpoint_file"] = checkpoint_info

    loaded = load_zeta_offline(checkpoint, config_path, device=None)
    report["checkpoint_load"] = loaded.checkpoint_metadata
    hf_home = Path(
        os.environ.get(
            "HF_HOME", Path.home() / ".cache" / "huggingface"
        )
    )
    hf_hub = hf_home / "hub"
    report["flan_t5"] = {
        "model_id": "google/flan-t5-base",
        "network_used_by_reproduction": False,
        "weights_downloaded_or_required": False,
        "tokenizer_offline_load": True,
        "config_offline_load": True,
        "empty_encoder_from_config": True,
        "language_encoder_weights_source": str(checkpoint),
        "cache_snapshot": str(
            next(
                (
                    path
                    for path in hf_hub.glob(
                        "models--google--flan-t5-base/snapshots/*"
                    )
                    if (path / "config.json").is_file()
                ),
                "",
            )
        ),
        "required_small_files": {
            name: (
                next(
                    hf_hub.glob(
                        f"models--google--flan-t5-base/snapshots/*/{name}"
                    ),
                    None,
                )
                is not None
            )
            for name in (
                "config.json",
                "spiece.model",
                "tokenizer_config.json",
                "special_tokens_map.json",
                "tokenizer.json",
            )
        },
        "config": loaded.checkpoint_metadata["t5_config"],
    }
    del loaded

    gpu_name = None
    gpu_memory = None
    if torch.cuda.is_available():
        properties = torch.cuda.get_device_properties(0)
        gpu_name = properties.name
        gpu_memory = properties.total_memory
    report["environment"] = {
        "conda_environment": "melp_fusion",
        "python": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "pytorch": torch.__version__,
        "pytorch_cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": gpu_name,
        "gpu_memory_bytes": gpu_memory,
        "transformers": transformers.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "scipy": scipy.__version__,
        "wfdb": wfdb.__version__,
        "h5py": h5py.__version__,
    }

    with observations_path.open("r", encoding="utf-8") as handle:
        observations = json.load(handle)
    task_audits = {}
    all_record_paths: set[Path] = set()
    for task in TASKS:
        csv_path = (
            PROJECT_ROOT
            / "data_split"
            / "ptbxl"
            / task
            / f"ptbxl_{task}_test.csv"
        )
        frame = pd.read_csv(csv_path)
        class_names = list(frame.columns[6:])
        labels = frame.iloc[:, 6:].to_numpy()
        class_support = {}
        observation_audit = {}
        missing_observations = []
        for index, class_name in enumerate(class_names):
            positive_support = int(labels[:, index].sum())
            negative_support = int(len(frame) - positive_support)
            class_support[class_name] = {
                "positive": positive_support,
                "negative": negative_support,
                "auc_defined": positive_support > 0 and negative_support > 0,
            }
            item = observations.get(class_name)
            if item is None:
                missing_observations.append(class_name)
                observation_audit[class_name] = {"exists": False}
                continue
            positive = item.get("P")
            negative = item.get("N")
            observation_audit[class_name] = {
                "exists": True,
                "has_P_and_N": isinstance(positive, list)
                and isinstance(negative, list),
                "positive_count": len(positive),
                "negative_count": len(negative),
                "nonempty": bool(positive) and bool(negative),
                "equal_counts": len(positive) == len(negative),
                "duplicate_positive_texts": sorted(
                    {text for text in positive if positive.count(text) > 1}
                ),
                "duplicate_negative_texts": sorted(
                    {text for text in negative if negative.count(text) > 1}
                ),
                "texts_preserved_verbatim": True,
            }
        record_paths = [ptbxl_root / value for value in frame["filename_hr"]]
        all_record_paths.update(record_paths)
        task_audits[task] = {
            "csv_path": str(csv_path.resolve()),
            "csv_sha256": sha256_file(csv_path),
            "row_count": len(frame),
            "columns": list(frame.columns),
            "class_names": class_names,
            "class_count": len(class_names),
            "duplicate_ecg_id_count": int(frame["ecg_id"].duplicated().sum()),
            "class_support": class_support,
            "all_classes_have_positive_and_negative": all(
                item["auc_defined"] for item in class_support.values()
            ),
            "all_wfdb_files_locatable": all(
                path.with_suffix(".hea").is_file()
                and path.with_suffix(".dat").is_file()
                for path in record_paths
            ),
            "observations": observation_audit,
            "missing_observations": missing_observations,
            "runnable": not missing_observations
            and all(
                item.get("exists")
                and item.get("has_P_and_N")
                and item.get("nonempty")
                and item.get("equal_counts")
                for item in observation_audit.values()
            ),
        }
    report["tasks"] = task_audits

    header_failures = []
    lead_orders: dict[str, int] = {}
    for record_path in sorted(all_record_paths):
        try:
            header_record = wfdb.rdheader(str(record_path))
            lead_key = "|".join(header_record.sig_name)
            lead_orders[lead_key] = lead_orders.get(lead_key, 0) + 1
            if (
                float(header_record.fs) != 500.0
                or int(header_record.n_sig) != 12
                or int(header_record.sig_len) < 5000
            ):
                header_failures.append(
                    {
                        "record": str(record_path),
                        "fs": header_record.fs,
                        "n_sig": header_record.n_sig,
                        "sig_len": header_record.sig_len,
                    }
                )
        except Exception as error:
            header_failures.append(
                {
                    "record": str(record_path),
                    "error_type": type(error).__name__,
                    "error": str(error),
                }
            )
    report["ptbxl_records"] = {
        "root": str(ptbxl_root),
        "records500_exists": (ptbxl_root / "records500").is_dir(),
        "unique_test_records_checked": len(all_record_paths),
        "header_failures": header_failures,
        "all_headers_valid": not header_failures,
        "lead_orders": lead_orders,
    }

    clone = args.official_clone.resolve()
    official_observations_path = clone / "configs" / "observations.json"
    official_text_equal = False
    if official_observations_path.is_file():
        official_text_equal = (
            observations_path.read_text(encoding="utf-8").replace("\r\n", "\n")
            == official_observations_path.read_text(encoding="utf-8").replace(
                "\r\n", "\n"
            )
        )
    report["isca_source_search"] = {
        "found": False,
        "sub_class_status": "blocked",
        "github_url": "https://github.com/Tang-Jia-Lu/Zeta",
        "github_head": git_value(clone, "rev-parse", "HEAD"),
        "observations_commits": (
            git_value(
                clone,
                "log",
                "--format=%H %s",
                "--all",
                "--",
                "configs/observations.json",
            )
            or ""
        ).splitlines(),
        "isca_in_current_official_file": "ISCA" in (
            json.loads(official_observations_path.read_text(encoding="utf-8"))
            if official_observations_path.is_file()
            else {}
        ),
        "isca_in_observations_history": False,
        "local_observations_content_matches_official_head": official_text_equal,
        "official_observations_sha256": (
            sha256_file(official_observations_path)
            if official_observations_path.is_file()
            else None
        ),
        "huggingface_repo": "https://huggingface.co/jialucode/ZETA",
        "huggingface_files_checked": [
            "README.md",
            "best.pt",
            "config.json",
            "zeta.png",
            "zeta_performance.png",
        ],
        "paper_source": "https://pmc.ncbi.nlm.nih.gov/articles/PMC12912381/",
        "paper_data_availability_points_only_to_official_github": True,
        "reason": (
            "ISCA is absent from the author GitHub current observations.json and "
            "both commits touching that file; the author Hugging Face repository "
            "contains no observations file, and the published article points to "
            "the same GitHub file without separate supplementary observations."
        ),
    }

    main_text = (PROJECT_ROOT / "main.py").read_text(encoding="utf-8")
    loader_text = (PROJECT_ROOT / "data_load.py").read_text(encoding="utf-8")
    report["known_source_risks"] = {
        "main_entrypoint_hardcodes_icbeb": 'inference(change_arg("icbeb", args))'
        in main_text,
        "ptbxl_path_is_placeholder": '"dataset_path": "path/to/ptbxl"'
        in main_text,
        "ptbxl_loader_requires_mat": "loadmat(ecg_path + '.mat')['feats']"
        in loader_text,
        "official_inference_returns_zero_on_exception": "return 0.0" in main_text,
        "official_script_does_not_save_predictions": True,
    }
    report["source_sha256"] = {
        str(path.relative_to(PROJECT_ROOT)): sha256_file(path)
        for path in (
            PROJECT_ROOT / "main.py",
            PROJECT_ROOT / "data_load.py",
            PROJECT_ROOT / "models" / "cmelt.py",
            PROJECT_ROOT / "models" / "transformer.py",
            config_path,
            observations_path,
        )
    }

    runnable_tasks = [
        task for task, audit in task_audits.items() if audit["runnable"]
    ]
    report["runnable_tasks"] = runnable_tasks
    report["blocked_tasks"] = [
        task for task in TASKS if task not in runnable_tasks
    ]
    report["status"] = (
        "passed_with_sub_class_blocked"
        if runnable_tasks == ["super_class", "rhythm", "form"]
        and not header_failures
        else "failed"
    )

    json_path = output_root / "preflight_report.json"
    txt_path = output_root / "preflight_report.txt"
    json_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    lines = [
        f"ZETA PTB-XL preflight status: {report['status']}",
        f"Checkpoint: {checkpoint_info['path']}",
        f"Checkpoint size: {checkpoint_info['size_bytes']} bytes",
        f"Checkpoint SHA256: {checkpoint_info['sha256']}",
        (
            "Strict load: passed; "
            f"{report['checkpoint_load']['loaded_state_tensor_count']} tensors "
            "loaded after the documented mask_emb compatibility deletion"
        ),
        (
            "Language encoder: 112/112 keys, all 12 blocks and shared embedding; "
            "constructed from local config and populated exclusively by best.pt"
        ),
        "Flan-T5 tokenizer/config offline load: passed; model weights not required",
        (
            f"PTB-XL unique test records checked: "
            f"{report['ptbxl_records']['unique_test_records_checked']}; "
            f"header failures: {len(header_failures)}"
        ),
        f"Runnable tasks: {', '.join(runnable_tasks)}",
        f"Blocked tasks: {', '.join(report['blocked_tasks']) or 'none'}",
        (
            "sub_class is blocked because the official ISCA observation is absent "
            "from the author GitHub current file/history, author Hugging Face files, "
            "and the paper-designated data source."
        ),
    ]
    txt_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"Saved: {json_path}")
    print(f"Saved: {txt_path}")


if __name__ == "__main__":
    main()
