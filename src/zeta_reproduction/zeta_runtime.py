"""Shared, offline-only runtime helpers for the ZETA PTB-XL reproduction."""

from __future__ import annotations

import tempfile

import hashlib
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import wfdb
from transformers import T5Config, T5EncoderModel, T5TokenizerFast
from transformers.models.bert.modeling_bert import BertConfig


PROJECT_ROOT = Path(os.environ.get("EG_MZF_ZETA_ROOT", Path(__file__).resolve().parents[2]))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.base import PretrainingModel  # noqa: E402
from models.cmelt import (  # noqa: E402
    ITMHead,
    M3AEModel,
    MIMHead,
    MLMHead,
    Pooler,
    init_weights,
)
from models.cross_layer import BertCrossLayer  # noqa: E402
from models.transformer import ECGTransformerModel  # noqa: E402


TASKS = ("super_class", "rhythm", "form", "sub_class")
PAPER_AUC = {
    "super_class": 0.740,
    "rhythm": 0.902,
    "form": 0.739,
    "sub_class": 0.810,
}
TEMPERATURE = 0.5
FINAL_LEADS = ("I", "II", "III", "aVR", "aVF", "aVL", "V1", "V2", "V3", "V4", "V5", "V6")


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def load_model_config(path: Path) -> SimpleNamespace:
    with path.open("r", encoding="utf-8") as handle:
        return SimpleNamespace(**json.load(handle)["model"])


class OfflineM3AEModel(M3AEModel):
    """Exact ZETA architecture with Flan-T5 constructed from config only.

    The official M3AEModel constructor calls ``from_pretrained``. This
    reproduction-specific subclass mirrors that constructor but creates the
    T5 encoder from its small local config. All learned values are then loaded
    from the official ZETA checkpoint with strict=True.
    """

    def __init__(self, cfg: SimpleNamespace, t5_config: T5Config):
        PretrainingModel.__init__(self, cfg)
        self.cfg = cfg
        self.vocab_size = cfg.vocab_size
        self.mim_prob = cfg.mim_prob
        self.mim_layer = cfg.mim_layer

        self.ecg_encoder = ECGTransformerModel(cfg)
        self.class_embedding = nn.Parameter(
            torch.FloatTensor(cfg.encoder_embed_dim).uniform_()
        )
        self.language_encoder = T5EncoderModel(t5_config)
        self.language_encoder.pooler = None

        self.multi_modal_language_proj = nn.Linear(
            cfg.encoder_embed_dim, cfg.hidden_dim
        )
        self.multi_modal_language_proj.apply(init_weights)
        self.multi_modal_ecg_proj = nn.Linear(cfg.encoder_embed_dim, cfg.hidden_dim)
        self.multi_modal_ecg_proj.apply(init_weights)

        self.modality_type_embeddings = nn.Embedding(2, cfg.hidden_dim)
        self.modality_type_embeddings.apply(init_weights)

        bert_config = BertConfig(
            vocab_size=cfg.vocab_size,
            hidden_size=cfg.hidden_dim,
            num_hidden_layers=cfg.num_layers,
            num_attention_heads=cfg.num_heads,
            intermediate_size=cfg.hidden_dim * 4,
            max_position_embeddings=cfg.max_text_size,
            hidden_dropout_prob=cfg.drop_rate,
            attention_probs_dropout_prob=cfg.drop_rate,
        )
        self.multi_modal_ecg_layers = nn.ModuleList(
            [BertCrossLayer(bert_config) for _ in range(cfg.num_top_layer)]
        )
        self.multi_modal_ecg_layers.apply(init_weights)
        self.multi_modal_language_layers = nn.ModuleList(
            [BertCrossLayer(bert_config) for _ in range(cfg.num_top_layer)]
        )
        self.multi_modal_language_layers.apply(init_weights)

        self.multi_modal_ecg_pooler = Pooler(cfg.hidden_dim)
        self.multi_modal_ecg_pooler.apply(init_weights)
        self.multi_modal_language_pooler = Pooler(cfg.hidden_dim)
        self.multi_modal_language_pooler.apply(init_weights)
        self.unimodal_ecg_pooler = Pooler(cfg.hidden_dim)
        self.unimodal_ecg_pooler.apply(init_weights)
        self.unimodal_language_pooler = Pooler(cfg.hidden_dim)
        self.unimodal_language_pooler.apply(init_weights)

        self.mlm_head = MLMHead(bert_config)
        self.mlm_head.apply(init_weights)
        self.mim_head = MIMHead(cfg)
        self.mim_head.apply(init_weights)
        self.itm_head = ITMHead(cfg.hidden_dim * 2)
        self.itm_head.apply(init_weights)


@dataclass
class LoadedZeta:
    model: OfflineM3AEModel
    tokenizer: T5TokenizerFast
    checkpoint_metadata: dict[str, Any]


def load_zeta_offline(
    checkpoint_path: Path,
    config_path: Path,
    flan_name: str = "google/flan-t5-base",
    device: torch.device | None = None,
) -> LoadedZeta:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    t5_config = T5Config.from_pretrained(flan_name, local_files_only=True)
    tokenizer = T5TokenizerFast.from_pretrained(flan_name, local_files_only=True)
    cfg = load_model_config(config_path)
    model = OfflineM3AEModel(cfg, t5_config)

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
        mmap=True,
    )
    if not isinstance(checkpoint, dict) or "model" not in checkpoint:
        raise RuntimeError("Checkpoint is not a mapping with checkpoint['model'].")
    state = dict(checkpoint["model"])
    original_tensor_count = sum(torch.is_tensor(value) for value in state.values())

    removed_keys: list[str] = []
    if "ecg_encoder.mask_emb" in state:
        if hasattr(model.ecg_encoder, "mask_emb"):
            raise RuntimeError(
                "Checkpoint contains ecg_encoder.mask_emb but the model also expects it; "
                "the documented compatibility deletion is not applicable."
            )
        del state["ecg_encoder.mask_emb"]
        removed_keys.append("ecg_encoder.mask_emb")

    language_keys = [
        key for key in state if key.startswith("language_encoder.")
    ]
    expected_language = {
        f"language_encoder.{key}" for key in model.language_encoder.state_dict()
    }
    if set(language_keys) != expected_language:
        missing = sorted(expected_language - set(language_keys))
        unexpected = sorted(set(language_keys) - expected_language)
        raise RuntimeError(
            f"Incomplete language encoder in checkpoint: missing={missing}, "
            f"unexpected={unexpected}"
        )

    incompatible = model.load_state_dict(state, strict=True, assign=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(
            f"Strict load failed: missing={incompatible.missing_keys}, "
            f"unexpected={incompatible.unexpected_keys}"
        )
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    if device is not None:
        model.to(device)

    metadata = {
        "safe_load": "torch.load(weights_only=True, mmap=True, map_location='cpu')",
        "checkpoint_top_level_type": type(checkpoint).__name__,
        "checkpoint_keys": list(checkpoint.keys()),
        "checkpoint_model_tensor_count_before_compatibility_deletion": original_tensor_count,
        "loaded_state_tensor_count": len(state),
        "removed_compatibility_keys": removed_keys,
        "removed_key_reason": (
            "configs/config.json has apply_mask=false, so ECGTransformerModel does "
            "not construct mask_emb; official main.py deletes this checkpoint-only "
            "pretraining key before strict loading."
            if removed_keys
            else None
        ),
        "strict_load": True,
        "missing_keys": list(incompatible.missing_keys),
        "unexpected_keys": list(incompatible.unexpected_keys),
        "language_encoder_key_count": len(language_keys),
        "language_encoder_first_key": language_keys[0],
        "language_encoder_last_key": language_keys[-1],
        "language_encoder_from_checkpoint": True,
        "t5_constructed_from_config_without_pretrained_weights": True,
        "t5_config": {
            "model_type": t5_config.model_type,
            "d_model": t5_config.d_model,
            "num_layers": t5_config.num_layers,
            "num_heads": t5_config.num_heads,
            "vocab_size": t5_config.vocab_size,
        },
    }
    return LoadedZeta(model=model, tokenizer=tokenizer, checkpoint_metadata=metadata)


def load_ptbxl_record(
    ptbxl_root: Path, filename_hr: str
) -> tuple[np.ndarray, dict[str, Any]]:
    record_path = ptbxl_root / filename_hr
    signal, fields = wfdb.rdsamp(str(record_path))
    raw_shape = tuple(signal.shape)
    raw_leads = tuple(fields["sig_name"])
    fs = float(fields["fs"])
    if fs != 500.0:
        raise ValueError(f"Expected 500 Hz, got {fs}")
    if signal.ndim != 2 or signal.shape[1] != 12:
        raise ValueError(f"Expected [time, 12], got {signal.shape}")
    if signal.shape[0] < 5000:
        raise ValueError(f"Expected at least 5000 samples, got {signal.shape[0]}")
    if len(raw_leads) != 12:
        raise ValueError(f"Expected 12 lead names, got {raw_leads}")

    ecg = signal[:5000].T
    before_min = float(np.min(ecg))
    before_max = float(np.max(ecg))
    ecg = (ecg - before_min) / (before_max - before_min + 1e-8)
    ecg[[4, 5]] = ecg[[5, 4]]
    ecg = np.asarray(ecg, dtype=np.float32)
    if not np.isfinite(ecg).all():
        raise ValueError("ECG contains NaN or Inf after preprocessing")

    audit = {
        "raw_shape": list(raw_shape),
        "input_shape": list(ecg.shape),
        "sampling_rate_hz": fs,
        "raw_lead_order": list(raw_leads),
        "final_lead_order": list(FINAL_LEADS),
        "pre_normalization_min": before_min,
        "pre_normalization_max": before_max,
        "post_normalization_min": float(ecg.min()),
        "post_normalization_max": float(ecg.max()),
    }
    return ecg, audit


@torch.inference_mode()
def encode_texts(
    loaded: LoadedZeta,
    texts: list[str],
    device: torch.device,
    batch_size: int = 32,
) -> np.ndarray:
    outputs: list[np.ndarray] = []
    model = loaded.model
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        encoded = loaded.tokenizer(
            batch,
            padding=True,
            truncation=True,
            return_tensors="pt",
        ).to(device)
        hidden = model.language_encoder(**encoded)[0]
        projected = model.multi_modal_language_proj(hidden)
        pooled = model.unimodal_language_pooler(projected)
        outputs.append(pooled.float().cpu().numpy())
    result = np.concatenate(outputs, axis=0)
    if result.shape[1] != 768 or not np.isfinite(result).all():
        raise RuntimeError(f"Invalid text embeddings: shape={result.shape}")
    return result


@torch.inference_mode()
def encode_ecgs(
    model: OfflineM3AEModel,
    ecgs: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    tensor = torch.from_numpy(ecgs).to(device=device, dtype=torch.float32)
    features, padding_mask = model.ecg_encoder.get_embeddings(
        tensor, padding_mask=None
    )
    cls_embedding = model.class_embedding.repeat((features.shape[0], 1, 1))
    features = torch.cat([cls_embedding, features], dim=1)
    features = model.ecg_encoder.get_output(features, padding_mask)
    features = model.multi_modal_ecg_proj(features)
    pooled = model.unimodal_ecg_pooler(features)
    result = pooled.float().cpu().numpy()
    if result.shape[1] != 768 or not np.isfinite(result).all():
        raise RuntimeError(f"Invalid ECG embeddings: shape={result.shape}")
    return result


def score_class(
    ecg_embeddings: np.ndarray,
    positive_embeddings: np.ndarray,
    negative_embeddings: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if positive_embeddings.shape != negative_embeddings.shape:
        raise ValueError("Positive and negative observation counts/shapes differ")
    ecg = F.normalize(torch.from_numpy(ecg_embeddings), dim=1)
    positive = F.normalize(torch.from_numpy(positive_embeddings), dim=1)
    negative = F.normalize(torch.from_numpy(negative_embeddings), dim=1)
    sim_pos = (ecg @ positive.T).numpy()
    sim_neg = (ecg @ negative.T).numpy()
    logits = np.stack([sim_pos, sim_neg], axis=-1) / TEMPERATURE
    logits -= logits.max(axis=-1, keepdims=True)
    exponentials = np.exp(logits)
    pair_probabilities = exponentials[..., 0] / exponentials.sum(axis=-1)
    aggregate = pair_probabilities.mean(axis=1)
    return (
        sim_pos.astype(np.float32),
        sim_neg.astype(np.float32),
        pair_probabilities.astype(np.float32),
        aggregate.astype(np.float32),
    )
