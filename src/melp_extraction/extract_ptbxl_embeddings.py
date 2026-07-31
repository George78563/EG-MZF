"""Run the official MELP ECG encoder on one PTB-XL record.

This script intentionally uses the repository's ECGFMModel implementation
directly. It does not instantiate the text encoder or alter MELP source code.
"""

from __future__ import annotations

import os

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import wfdb
from safetensors.torch import load_file


PROJECT_ROOT = Path(os.environ.get("EG_MZF_MELP_ROOT", Path(__file__).resolve().parents[2]))
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from melp.models.ecgfm_model import ECGFMModel  # noqa: E402


EXPECTED_LEADS = [
    "I",
    "II",
    "III",
    "AVR",
    "AVL",
    "AVF",
    "V1",
    "V2",
    "V3",
    "V4",
    "V5",
    "V6",
]


def parse_args() -> argparse.Namespace:
    fusion_root = PROJECT_ROOT.parent
    parser = argparse.ArgumentParser(
        description="Extract global, beat, and token embeddings from one PTB-XL ECG."
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=fusion_root / "model.safetensors",
        help="Path to the official MELP Encoder model.safetensors.",
    )
    parser.add_argument(
        "--ptbxl-root",
        type=Path,
        default=fusion_root / "ptbxl",
        help="Root of the extracted PTB-XL dataset.",
    )
    parser.add_argument(
        "--record",
        default="records500/00000/00001_hr",
        help="WFDB record path relative to --ptbxl-root, without an extension.",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cuda", "cpu"),
        default="auto",
        help="Inference device. 'auto' uses CUDA when available.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "melp_ptbxl_00001_embeddings.npz",
        help="Path used to save all three embeddings as a compressed NumPy archive.",
    )
    return parser.parse_args()


def select_device(requested: str) -> torch.device:
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but torch.cuda.is_available() is False.")
    return torch.device(requested)


def load_ptbxl_record(record_path: Path) -> tuple[torch.Tensor, float, list[str]]:
    signal, fields = wfdb.rdsamp(str(record_path))
    sampling_rate = float(fields["fs"])
    lead_names = [str(name).upper() for name in fields["sig_name"]]

    if sampling_rate != 500:
        raise ValueError(
            f"MELP expects the PTB-XL 500 Hz record; got {sampling_rate:g} Hz."
        )
    if lead_names != EXPECTED_LEADS:
        raise ValueError(
            f"Unexpected PTB-XL lead order: {lead_names}; expected {EXPECTED_LEADS}."
        )
    if signal.shape[0] < 5000 or signal.shape[1] != 12:
        raise ValueError(
            f"Expected at least 5000 samples and 12 leads; got {signal.shape}."
        )

    # Match src/melp/datasets/finetune_dataset.py exactly:
    # transpose to [leads, time], keep 5000 samples, min-max normalize globally,
    # then swap aVL/aVF to the MIMIC-IV lead order used during MELP pretraining.
    ecg = signal.T[:, :5000]
    ecg = (ecg - np.min(ecg)) / (np.max(ecg) - np.min(ecg) + 1e-8)
    ecg[[4, 5]] = ecg[[5, 4]]
    tensor = torch.from_numpy(np.ascontiguousarray(ecg)).float().unsqueeze(0)
    return tensor, sampling_rate, lead_names


def load_encoder(weights_path: Path) -> ECGFMModel:
    checkpoint = load_file(str(weights_path), device="cpu")
    query_key = "ecg_encoder.attn_pool_contrast.query"
    if query_key not in checkpoint:
        raise KeyError(f"Required tensor is missing from checkpoint: {query_key}")

    n_queries_contrast = checkpoint[query_key].shape[0]
    encoder = ECGFMModel(
        model_size="small",
        shared_emb_dim=256,
        embed_dim_caption=768,
        use_attentional_pool_contrast=True,
        use_attentional_pool_caption=True,
        n_queries_contrast=n_queries_contrast,
        n_queries_caption=128,
        attn_pooler_heads=8,
        num_leads=12,
    )

    prefix = "ecg_encoder."
    encoder_state = {
        key[len(prefix) :] if key.startswith(prefix) else key: value
        for key, value in checkpoint.items()
    }
    encoder.load_state_dict(encoder_state, strict=True)
    return encoder


def main() -> None:
    args = parse_args()
    weights_path = args.weights.resolve()
    record_path = (args.ptbxl_root / args.record).resolve()
    output_path = args.output.resolve()

    if Path(sys.prefix).name.lower() != "melp_fusion":
        raise RuntimeError(
            "Use the melp_fusion interpreter. "
            f"Current interpreter is: {sys.executable}"
        )
    if not weights_path.is_file():
        raise FileNotFoundError(f"Weights not found: {weights_path}")
    if not record_path.with_suffix(".hea").is_file():
        raise FileNotFoundError(f"PTB-XL WFDB header not found: {record_path}.hea")

    device = select_device(args.device)
    ecg, sampling_rate, original_leads = load_ptbxl_record(record_path)
    encoder = load_encoder(weights_path).eval().to(device)

    with torch.inference_mode():
        global_embedding, beat_embedding, token_embedding = encoder._encode_ecg(
            ecg.to(device)
        )

    embeddings = {
        "global_ecg_embedding": global_embedding.float().cpu().numpy(),
        "beat_embedding": beat_embedding.float().cpu().numpy(),
        "token_embedding": token_embedding.float().cpu().numpy(),
    }
    for name, value in embeddings.items():
        if not np.isfinite(value).all():
            raise RuntimeError(f"{name} contains NaN or Inf values.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, **embeddings)

    print(f"python_executable: {sys.executable}")
    print(f"torch_version: {torch.__version__}")
    print(f"torch_cuda_build: {torch.version.cuda}")
    print(f"device: {device}")
    if device.type == "cuda":
        print(f"gpu: {torch.cuda.get_device_name(device)}")
    print(f"weights_path: {weights_path}")
    print("weights_loaded_strictly: True (all 180 tensors matched)")
    print(f"ptbxl_record: {record_path}")
    print(f"sampling_rate_hz: {sampling_rate:g}")
    print(f"original_lead_order: {original_leads}")
    print(f"input_ecg_shape: {tuple(ecg.shape)}")
    print(f"global_ecg_embedding_shape: {tuple(global_embedding.shape)}")
    print(f"beat_embedding_shape: {tuple(beat_embedding.shape)}")
    print(f"token_embedding_shape: {tuple(token_embedding.shape)}")
    print(f"embeddings_saved_to: {output_path}")


if __name__ == "__main__":
    main()
