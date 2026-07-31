# Data Preparation

PTB-XL raw ECGs and all HDF5/NPZ per-sample artifacts are external. They are not
distributed in this repository.

MELP extraction preserves the validated 500 Hz, 12-lead, first-5,000-sample
pipeline, global min–max normalization, and aVL/aVF ordering adjustment.
ZETA uses the same validated ECG preparation and the official checkpoint,
temperature 0.5, L2-normalized ECG/text representations, paired positive and
negative observations, and arithmetic aggregation.

Fusion preparation joins MELP and ZETA only by unique `ecg_id`, preserving the
official train/validation/test memberships. The four required `fusion_data.h5`
hashes are recorded in `external_assets/assets_manifest.json`.

Copy `external_assets/paths.local.example.yaml` to the ignored
`paths.local.yaml`; never commit local paths, data, weights, or credentials.
