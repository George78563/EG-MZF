# Method

## Frozen inputs

MELP produces a global vector \(g\in\mathbb{R}^{256}\) and beat vectors
\(B\in\mathbb{R}^{14\times256}\). Fixed statistics are
\(\bar b=\frac1{14}\sum_i B_i\) and \(b_{\max,j}=\max_i B_{ij}\).

ZETA supplies class-wise possibility scores \(s_c\in[0,1]\), frozen
768-dimensional ECG embeddings for M7, and paired positive/negative observation
similarities.

## Evidence statistics

Only valid pairs selected by `evidence_mask` contribute. For every sample and
class the ten dimensions are: probability mean (the ZETA score), maximum,
minimum, population standard deviation, range, mean/max/min positive-minus-negative
similarity margin, mean positive similarity, and mean negative similarity.
Padding never contributes.

## Models

- M0: raw ZETA scores; no training.
- M1: `Linear(256,C)` on MELP global.
- M2: LayerNorm–256 GELU MLP on global, beat mean, and beat max.
- M3: `LayerNorm(C)` and `Linear(C,C)` on ZETA scores.
- M4: MLP on MELP global and ZETA score.
- M5: MLP on global, beat mean, beat max, and ZETA score.
- M6: Evidence-Gated MELP–ZETA Fusion.
- M7: separate 256-dimensional projections of MELP and ZETA ECG representations followed by classification.

## EG-MZF

\[
h_m = \operatorname{Dropout}(\operatorname{GELU}(W_m
\operatorname{LN}([g;\bar b;b_{\max}]))),\qquad
\ell_m=W_o h_m.
\]

For evidence statistics \(e_c\),

\[
q_c=\sigma\left(W_2\operatorname{Dropout}
(\operatorname{GELU}(W_1\operatorname{LN}(e_c)))\right).
\]

The frozen score is mapped without label calibration:

\[
z_c=\log\frac{\operatorname{clamp}(s_c,10^{-6},1-10^{-6})}
{1-\operatorname{clamp}(s_c,10^{-6},1-10^{-6})}.
\]

With a learned raw scale initialized so that
\(\operatorname{softplus}(a_c)=0.1\),

\[
\ell_c=\ell_{m,c}+\operatorname{softplus}(a_c)\,q_c\,z_c.
\]

## Optimization and evaluation

All supervised models use unweighted BCE-with-logits and AdamW with weight decay
\(10^{-4}\). Baselines use learning rate \(10^{-3}\), patience 10, and the
existing cosine schedule; M6/ablations use learning rate \(3\times10^{-4}\),
patience 12, and gradient clipping at 5.0. The maximum is 100 epochs.

Checkpoint selection uses validation Macro AUROC, then Macro AUPRC, lower
validation loss, and earlier epoch. Per-class F1 thresholds are selected only on
validation. Test is evaluated exactly once for the selected checkpoint.
