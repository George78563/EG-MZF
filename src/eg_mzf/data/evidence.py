"""Structured ZETA evidence statistics used by EG-MZF."""
from __future__ import annotations
import numpy as np

STATISTIC_NAMES = (
    "zeta_score", "probability_max", "probability_min", "probability_std",
    "probability_range", "mean_similarity_margin", "max_similarity_margin",
    "min_similarity_margin", "positive_similarity_mean",
    "negative_similarity_mean",
)

def compute_evidence_statistics(scores, positive, negative, probabilities, mask):
    scores = np.asarray(scores, dtype=np.float32)
    n_samples, n_classes = scores.shape
    output = np.empty((n_samples, n_classes, 10), dtype=np.float32)
    for c in range(n_classes):
        valid = np.asarray(mask[c], dtype=bool)
        if not valid.any():
            raise ValueError(f"class {c} has no valid observation pairs")
        p = probabilities[:, c, valid]
        pos = positive[:, c, valid]
        neg = negative[:, c, valid]
        margin = pos - neg
        output[:, c, 0] = p.mean(1)
        output[:, c, 1] = p.max(1)
        output[:, c, 2] = p.min(1)
        output[:, c, 3] = p.std(1, ddof=0)
        output[:, c, 4] = output[:, c, 1] - output[:, c, 2]
        output[:, c, 5] = margin.mean(1)
        output[:, c, 6] = margin.max(1)
        output[:, c, 7] = margin.min(1)
        output[:, c, 8] = pos.mean(1)
        output[:, c, 9] = neg.mean(1)
    if not np.allclose(output[..., 0], scores, rtol=0, atol=1e-6):
        raise ValueError("evidence probabilities do not reproduce ZETA scores")
    return output
