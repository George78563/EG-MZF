"""Shared constants and I/O helpers for MELP-ZETA fusion preparation."""

from __future__ import annotations

import os

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import h5py
import numpy as np


WORKSPACE_ROOT = Path(os.environ.get(
    "EG_MZF_WORKSPACE_ROOT", Path(__file__).resolve().parents[3]
))
ZETA_ROOT = Path(os.environ.get("EG_MZF_ZETA_ROOT", WORKSPACE_ROOT / "Zeta-main"))
MELP_ROOT = Path(os.environ.get("EG_MZF_MELP_ROOT", WORKSPACE_ROOT / "MELP-main"))
MELP_OUTPUTS_ROOT = Path(os.environ.get(
    "EG_MZF_MELP_OUTPUTS_ROOT", MELP_ROOT / "outputs"
))
MELP_LINEAR_PROBE_ROOT = Path(os.environ.get(
    "EG_MZF_MELP_LINEAR_PROBE_ROOT",
    MELP_OUTPUTS_ROOT / "melp_linear_probe",
))
PTBXL_ROOT = Path(os.environ.get("EG_MZF_PTBXL_ROOT", WORKSPACE_ROOT / "ptbxl"))
FUSION_ROOT = Path(os.environ.get(
    "EG_MZF_FUSION_PREPARATION_ROOT", WORKSPACE_ROOT / "fusion_preparation"
))
ZETA_REPRODUCTION_ROOT = Path(os.environ.get(
    "EG_MZF_ZETA_OUTPUTS_ROOT", ZETA_ROOT / "outputs" / "zeta_reproduction"
))
TASKS = ("super_class", "rhythm", "form", "sub_class_official22")
BASE_TASK = {
    "super_class": "super_class",
    "rhythm": "rhythm",
    "form": "form",
    "sub_class_official22": "sub_class",
}

REPRODUCTION_DIR = ZETA_ROOT / "scripts" / "reproduction"
if str(REPRODUCTION_DIR) not in sys.path:
    sys.path.insert(0, str(REPRODUCTION_DIR))


def decode_strings(values: np.ndarray) -> list[str]:
    return [
        value.decode("utf-8") if isinstance(value, bytes) else str(value)
        for value in values
    ]


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def json_fingerprint(value: Any) -> str:
    payload = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest().upper()


def write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def create_string_dataset(
    handle: h5py.Group, name: str, values: list[str] | np.ndarray
) -> h5py.Dataset:
    return handle.create_dataset(
        name,
        data=np.asarray(values, dtype=object),
        dtype=h5py.string_dtype("utf-8"),
    )


def melp_file(task: str) -> Path:
    base_task = BASE_TASK[task]
    return (
        MELP_OUTPUTS_ROOT
        / f"melp_ptbxl_{base_task}_all"
        / "embeddings.h5"
    )


def split_csv(task: str, split: str) -> Path:
    base_task = BASE_TASK[task]
    return (
        ZETA_ROOT
        / "data_split"
        / "ptbxl"
        / base_task
        / f"ptbxl_{base_task}_{split}.csv"
    )
