# Experiments

## Tasks and splits

The fixed PTB-XL splits contain 17,084/2,146/2,158 Super-class samples,
16,832/2,100/2,098 Rhythm samples, 7,197/901/880 Form samples, and
17,084/2,146/2,158 Sub-class Official22 samples. Official22 preserves the
original relative order but excludes ISCA because its official Expert-Reviewed
observation is unavailable.

## Protocol

- Seeds: 42, 123, 2026, applied to Python, NumPy, CPU/CUDA PyTorch, and DataLoader generators.
- Models: M0–M7 and A1–A5; A4 is exactly M2 and is reused without retraining.
- Loss: unweighted BCEWithLogitsLoss.
- AdamW: weight decay 1e-4.
- M1–M5/M7: learning rate 1e-3, batch 256, 100 epochs, patience 10.
- M6/ablations: learning rate 3e-4, batch 256, 100 epochs, patience 12, gradient clipping 5.
- Selection: validation Macro AUROC with specified tie breakers.
- Thresholds: per-class maximum validation F1.
- Test: one evaluation after checkpoint and thresholds are fixed.

Metrics are Macro AUROC, Macro AUPRC, Macro F1, and the arithmetic mean of
per-class binary accuracy. Every class is retained.

## Bootstrap

M6 and trained comparators use the arithmetic mean of three seed probability
vectors. M0 is deterministic. For each comparison, 2,000 paired ECG-row
resamples are drawn with seed 2026. A draw is rejected in full if any class
lacks a positive or negative example. Reports contain the observed Macro AUROC
difference, percentile 95% interval, and two-sided empirical p-value.

## Integrity

No test result selected a checkpoint, threshold, learning rate, architecture, or
fusion weight. Efficiency records include parameters, checkpoint bytes, epoch
time, best epoch, total time, test inference time, and peak GPU allocation.
