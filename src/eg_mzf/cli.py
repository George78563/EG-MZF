"""Stage launcher used by the PowerShell entry points."""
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
