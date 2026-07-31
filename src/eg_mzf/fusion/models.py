"""Fixed model definitions for the supervised MELP-ZETA fusion experiment."""

from __future__ import annotations

import os

import math

import torch
import torch.nn as nn
import torch.nn.functional as functional


SUPERVISED_MODELS = (
    "M1_melp_global",
    "M2_melp_global_beat",
    "M3_zeta_supervised",
    "M4_simple_concat",
    "M5_global_beat_zeta",
    "M6_evidence_gated",
    "M7_dual_ecg_embedding",
    "A1_without_beat",
    "A2_without_evidence_statistics",
    "A3_without_gate",
    "A4_without_zeta_strict",
    "A5_probability_only_gate",
)
MAIN_MODELS = SUPERVISED_MODELS[:7]
ABLATIONS = SUPERVISED_MODELS[7:]


class LinearModel(nn.Module):
    def __init__(self, input_dim: int, classes: int) -> None:
        super().__init__()
        self.classifier = nn.Linear(input_dim, classes)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.classifier(features)


class MLPModel(nn.Module):
    def __init__(self, input_dim: int, classes: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, 256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, classes),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.network(features)


class ZetaSupervised(nn.Module):
    def __init__(self, classes: int) -> None:
        super().__init__()
        self.network = nn.Sequential(nn.LayerNorm(classes), nn.Linear(classes, classes))

    def forward(self, scores: torch.Tensor) -> torch.Tensor:
        return self.network(scores)


class DualECGModel(nn.Module):
    def __init__(self, classes: int) -> None:
        super().__init__()
        self.melp = nn.Sequential(
            nn.LayerNorm(768), nn.Linear(768, 256), nn.GELU()
        )
        self.zeta = nn.Sequential(
            nn.LayerNorm(768), nn.Linear(768, 256), nn.GELU()
        )
        self.output = nn.Sequential(nn.Dropout(0.1), nn.Linear(512, classes))

    def forward(self, melp: torch.Tensor, zeta: torch.Tensor) -> torch.Tensor:
        return self.output(torch.cat([self.melp(melp), self.zeta(zeta)], dim=1))


class EvidenceGatedFusion(nn.Module):
    def __init__(
        self,
        melp_input_dim: int,
        classes: int,
        gate_mode: str,
    ) -> None:
        super().__init__()
        self.classes = classes
        self.gate_mode = gate_mode
        self.melp_encoder = nn.Sequential(
            nn.LayerNorm(melp_input_dim),
            nn.Linear(melp_input_dim, 256),
            nn.GELU(),
            nn.Dropout(0.1),
        )
        self.melp_output = nn.Linear(256, classes)
        if gate_mode == "full":
            gate_dim = 10
        elif gate_mode == "probability_only":
            gate_dim = 5
        elif gate_mode == "fixed_one":
            gate_dim = 0
        else:
            raise ValueError(gate_mode)
        self.gate_dim = gate_dim
        if gate_dim:
            self.gate = nn.Sequential(
                nn.LayerNorm(gate_dim),
                nn.Linear(gate_dim, 32),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(32, 1),
                nn.Sigmoid(),
            )
        initial_raw = math.log(math.expm1(0.1))
        self.raw_scale = nn.Parameter(torch.full((classes,), initial_raw))

    def details(
        self,
        melp: torch.Tensor,
        evidence: torch.Tensor,
        scores: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        melp_logits = self.melp_output(self.melp_encoder(melp))
        if self.gate_dim:
            gate_input = evidence[..., : self.gate_dim]
            evidence_gates = self.gate(gate_input).squeeze(-1)
        else:
            evidence_gates = torch.ones_like(scores)
        clamped = scores.clamp(1e-6, 1.0 - 1e-6)
        zeta_logits = torch.log(clamped / (1.0 - clamped))
        effective_scales = functional.softplus(self.raw_scale)
        final_logits = (
            melp_logits
            + effective_scales.unsqueeze(0) * evidence_gates * zeta_logits
        )
        return {
            "melp_logits": melp_logits,
            "zeta_logits": zeta_logits,
            "evidence_gates": evidence_gates,
            "effective_scales": effective_scales,
            "final_logits": final_logits,
        }

    def forward(
        self,
        melp: torch.Tensor,
        evidence: torch.Tensor,
        scores: torch.Tensor,
    ) -> torch.Tensor:
        return self.details(melp, evidence, scores)["final_logits"]


def create_model(name: str, classes: int) -> nn.Module:
    if name == "M1_melp_global":
        return LinearModel(256, classes)
    if name == "M2_melp_global_beat":
        return MLPModel(768, classes)
    if name == "M3_zeta_supervised":
        return ZetaSupervised(classes)
    if name == "M4_simple_concat":
        return MLPModel(256 + classes, classes)
    if name == "M5_global_beat_zeta":
        return MLPModel(768 + classes, classes)
    if name == "M7_dual_ecg_embedding":
        return DualECGModel(classes)
    if name == "M6_evidence_gated":
        return EvidenceGatedFusion(768, classes, "full")
    if name == "A1_without_beat":
        return EvidenceGatedFusion(256, classes, "full")
    if name == "A4_without_zeta_strict":
        return MLPModel(768, classes)
    if name in ("A2_without_evidence_statistics", "A3_without_gate"):
        return EvidenceGatedFusion(768, classes, "fixed_one")
    if name == "A5_probability_only_gate":
        return EvidenceGatedFusion(768, classes, "probability_only")
    raise KeyError(name)


def is_evidence_model(name: str) -> bool:
    return name == "M6_evidence_gated" or name.startswith("A")
