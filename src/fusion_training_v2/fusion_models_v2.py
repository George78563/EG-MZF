"""EG-MZF v2 and the four pre-specified component ablations."""

from __future__ import annotations

import math

import torch
import torch.nn as nn


V2_MODELS = (
    "V2_full",
    "V2_without_classwise_beat",
    "V2_zeta_score_only",
    "V2_without_reliability_gate",
    "V2_without_zeta_evidence",
)
V2_ABLATIONS = V2_MODELS[1:]


class EGMZFV2(nn.Module):
    """Class-wise beat/evidence attention with a supervised reliability gate."""

    def __init__(
        self,
        classes: int,
        evidence_mask: torch.Tensor,
        variant: str,
        hidden_dim: int = 128,
    ) -> None:
        super().__init__()
        if variant not in V2_MODELS:
            raise ValueError(variant)
        if evidence_mask.ndim != 2 or evidence_mask.shape[0] != classes:
            raise ValueError("evidence_mask must have shape [classes, pairs]")
        if not evidence_mask.any(dim=1).all():
            raise ValueError("every class must have at least one evidence pair")
        self.classes = classes
        self.variant = variant
        self.hidden_dim = hidden_dim
        self.use_classwise_beat = variant != "V2_without_classwise_beat"
        self.use_pair_evidence = variant in (
            "V2_full",
            "V2_without_classwise_beat",
            "V2_without_reliability_gate",
        )
        self.use_score_evidence = variant == "V2_zeta_score_only"
        self.use_zeta = variant != "V2_without_zeta_evidence"
        self.use_gate = variant in (
            "V2_full",
            "V2_without_classwise_beat",
            "V2_zeta_score_only",
        )
        self.register_buffer("evidence_mask", evidence_mask.to(torch.bool))

        self.class_embedding = nn.Parameter(torch.empty(classes, hidden_dim))
        nn.init.normal_(self.class_embedding, std=0.02)
        self.global_encoder = nn.Sequential(
            nn.LayerNorm(256),
            nn.Linear(256, hidden_dim),
            nn.GELU(),
        )
        self.beat_encoder = nn.Sequential(
            nn.LayerNorm(256),
            nn.Linear(256, hidden_dim),
            nn.GELU(),
        )
        self.ecg_norm = nn.LayerNorm(hidden_dim)

        self.pair_encoder = nn.Sequential(
            nn.LayerNorm(4),
            nn.Linear(4, 64),
            nn.GELU(),
            nn.Linear(64, hidden_dim),
            nn.GELU(),
        )
        self.score_encoder = nn.Sequential(
            nn.Linear(1, 64),
            nn.GELU(),
            nn.Linear(64, hidden_dim),
            nn.GELU(),
        )
        self.evidence_norm = nn.LayerNorm(hidden_dim)
        self.evidence_head = nn.Linear(hidden_dim, 1)
        self.gate = nn.Sequential(
            nn.LayerNorm(hidden_dim + 2),
            nn.Linear(hidden_dim + 2, 64),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden_dim * 3),
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, 1),
        )
        self.ecg_only_classifier = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, 1),
        )

    def _ecg_representation(
        self, global_embedding: torch.Tensor, beats: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        global_representation = self.global_encoder(global_embedding)
        class_context = self.class_embedding.unsqueeze(0)
        if self.use_classwise_beat:
            beat_values = self.beat_encoder(beats)
            attention_logits = torch.einsum(
                "bth,ch->bct", beat_values, self.class_embedding
            ) / math.sqrt(self.hidden_dim)
            beat_attention = torch.softmax(attention_logits, dim=-1)
            beat_representation = torch.einsum(
                "bct,bth->bch", beat_attention, beat_values
            )
        else:
            beat_attention = torch.zeros(
                global_embedding.shape[0],
                self.classes,
                beats.shape[1],
                device=global_embedding.device,
                dtype=global_embedding.dtype,
            )
            beat_representation = torch.zeros(
                global_embedding.shape[0],
                self.classes,
                self.hidden_dim,
                device=global_embedding.device,
                dtype=global_embedding.dtype,
            )
        ecg = self.ecg_norm(
            global_representation.unsqueeze(1) + beat_representation + class_context
        )
        return ecg, beat_attention

    def _pair_evidence(
        self, evidence_pairs: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pair_values = self.pair_encoder(evidence_pairs)
        attention_logits = torch.einsum(
            "bcph,ch->bcp", pair_values, self.class_embedding
        ) / math.sqrt(self.hidden_dim)
        attention_logits = attention_logits.masked_fill(
            ~self.evidence_mask.unsqueeze(0), torch.finfo(attention_logits.dtype).min
        )
        attention = torch.softmax(attention_logits, dim=-1)
        representation = torch.einsum("bcp,bcph->bch", attention, pair_values)
        return representation, attention

    def details(
        self,
        global_embedding: torch.Tensor,
        beats: torch.Tensor,
        evidence_pairs: torch.Tensor,
        scores: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        ecg, beat_attention = self._ecg_representation(global_embedding, beats)
        batch = global_embedding.shape[0]
        if self.use_pair_evidence:
            pair_evidence, evidence_attention = self._pair_evidence(evidence_pairs)
            score_evidence = self.score_encoder(scores.unsqueeze(-1))
            evidence = self.evidence_norm(
                pair_evidence + score_evidence + self.class_embedding.unsqueeze(0)
            )
        elif self.use_score_evidence:
            evidence_attention = torch.zeros(
                batch,
                self.classes,
                self.evidence_mask.shape[1],
                device=global_embedding.device,
                dtype=global_embedding.dtype,
            )
            evidence = self.evidence_norm(
                self.score_encoder(scores.unsqueeze(-1))
                + self.class_embedding.unsqueeze(0)
            )
        else:
            evidence_attention = torch.zeros(
                batch,
                self.classes,
                self.evidence_mask.shape[1],
                device=global_embedding.device,
                dtype=global_embedding.dtype,
            )
            evidence = torch.zeros_like(ecg)

        evidence_logits = self.evidence_head(evidence).squeeze(-1)
        valid_mask = self.evidence_mask.unsqueeze(0).to(evidence_pairs.dtype)
        pair_probability = evidence_pairs[..., 3]
        count = valid_mask.sum(dim=-1).clamp_min(1.0)
        disagreement = (
            ((pair_probability - scores.unsqueeze(-1)) ** 2 * valid_mask).sum(dim=-1)
            / count
        ).sqrt()
        if self.use_gate:
            gate_input = torch.cat(
                (evidence, scores.unsqueeze(-1), disagreement.unsqueeze(-1)), dim=-1
            )
            reliability = self.gate(gate_input).squeeze(-1)
        elif self.use_zeta:
            reliability = torch.ones_like(scores)
        else:
            reliability = torch.zeros_like(scores)

        if self.use_zeta:
            gated_evidence = reliability.unsqueeze(-1) * evidence
            interaction = ecg * gated_evidence
            final_logits = self.classifier(
                torch.cat((ecg, gated_evidence, interaction), dim=-1)
            ).squeeze(-1)
        else:
            final_logits = self.ecg_only_classifier(ecg).squeeze(-1)
        return {
            "final_logits": final_logits,
            "evidence_logits": evidence_logits,
            "reliability": reliability,
            "beat_attention": beat_attention,
            "evidence_attention": evidence_attention,
            "evidence_representation": evidence,
        }

    def forward(
        self,
        global_embedding: torch.Tensor,
        beats: torch.Tensor,
        evidence_pairs: torch.Tensor,
        scores: torch.Tensor,
    ) -> torch.Tensor:
        return self.details(
            global_embedding, beats, evidence_pairs, scores
        )["final_logits"]


def create_v2_model(
    name: str, classes: int, evidence_mask: torch.Tensor
) -> EGMZFV2:
    return EGMZFV2(classes, evidence_mask, name)
