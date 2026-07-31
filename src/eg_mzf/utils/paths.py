"""Minimal path configuration with no third-party YAML dependency."""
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
        values[key.strip()] = value.strip().strip("'\"")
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
