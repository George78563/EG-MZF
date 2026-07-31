# MELP-ZETA Evidence-Guided Fusion

**Evidence-Gated MELP–ZETA Fusion (EG-MZF)** is a **Supervised Evidence-Guided Fusion with Frozen MELP and ZETA Features** method for multilabel PTB-XL classification.

MELP and ZETA encoders are frozen. The fusion classifier is trained with PTB-XL train labels, selected with validation Macro AUROC, and evaluated once on test. The final method is **not** strict zero-shot fusion.

## Method

MELP supplies a 256-dimensional global embedding and 14 beat embeddings. EG-MZF combines global, beat-mean, and beat-max representations with a class-wise ZETA logit. A shared gate consumes ten statistics derived from valid positive/negative observation pairs. See [METHOD.md](docs/METHOD.md).

## Tasks

| Task | Train | Validation | Test | Classes |
|---|---:|---:|---:|---:|
| Super-class | 17,084 | 2,146 | 2,158 | 5 |
| Rhythm | 16,832 | 2,100 | 2,098 | 12 |
| Form | 7,197 | 901 | 880 | 19 |
| Sub-class Official22 | 17,084 | 2,146 | 2,158 | 22 |

Sub-class Official22 excludes ISCA because the official Expert-Reviewed observation was not published. It is not a complete 23-class ZETA Sub-class reproduction.

## Main result

| Task | M1 MELP | M4 concat | M6 EG-MZF |
|---|---:|---:|---:|
| Super-class | 0.8998 | 0.9115 | 0.9116 ± 0.0005 |
| Rhythm | 0.9681 | 0.9764 | 0.9758 ± 0.0023 |
| Form | 0.8522 | 0.8609 | 0.8632 ± 0.0056 |
| Sub-class Official22 | 0.9218 | 0.9249 | 0.9251 ± 0.0006 |

M6 significantly improves over M1 for Super-class, Rhythm, and Form under the pre-specified paired bootstrap. The Sub-class Official22 interval includes zero. M6 does **not** significantly outperform M4 on any task. Gates are generally high, so strong evidence suppression has not been established.

## Repository structure

- `src/eg_mzf`: importable path-independent core implementation.
- `src/*`: release copies of project experiment workflows.
- `scripts`: PowerShell stage launchers and release verification.
- `results`: byte-verified small result artifacts and audit reports.
- `paper_assets`: CSV, LaTeX, figure data, PNG, and PDF assets.
- `docs`: method, experiment, reproduction, results, and limitation documentation.
- `external_assets`: manifests and local-path templates for excluded assets.

See [DIRECTORY_STRUCTURE.md](docs/DIRECTORY_STRUCTURE.md) for details.

## Environment

The original run used Python 3.10.19, PyTorch 2.11.0.dev20260129+cu128, CUDA 12.8, and an RTX 5090. Offline-feature training does not require the same GPU. No script automatically downloads models or installs dependencies.

## External assets

Copy `external_assets/paths.local.example.yaml` to the ignored `paths.local.yaml`, then provide PTB-XL, upstream MELP/ZETA projects, the verified checkpoints, and large HDF5 feature files. See `external_assets/assets_manifest.json`.

## One-command reproduction

### A. Third-party complete reproduction from raw PTB-XL

```powershell
python run_all.py `
  --config configs/paths.local.yaml `
  --fresh-run `
  --run-id reproduction_001
```

This is the primary command for a new independent reproduction. It re-extracts
MELP features, reruns ZETA, rebuilds fusion data, retrains every supervised
run, and recomputes metrics and Bootstrap results. Every computed output is
written below `reproduction_runs/reproduction_001`; historical author outputs
are neither reused nor overwritten.

### B. Resume that same interrupted Fresh Run

```powershell
python run_all.py `
  --config configs/paths.local.yaml `
  --resume-run reproduction_001
```

### C. Validate/resume the author's existing results

```powershell
python run_all.py `
  --config configs/paths.local.yaml `
  --resume
```

`--resume` deliberately reuses valid author results. It is not a clean
third-party reproduction. `--fresh-run` and `--resume` are mutually exclusive.

No PowerShell launcher is required. `run_all.py` locates the repository,
validates the local configuration, re-executes itself through the configured
`melp_fusion` Conda environment when necessary, enforces offline mode, and
orchestrates:

`preflight → melp → zeta → fusion_preparation → fusion_training → verify`

For a no-compute inspection of a new run, use:

```powershell
python run_all.py --config configs/paths.local.yaml --fresh-run --run-id dry_run_test --dry-run
python run_all.py --config configs/paths.local.yaml --validate-only
```

Resume validates content, configuration fingerprints, stage markers, HDF5/NPZ
structure, and completion reports before skipping work. Existing valid MELP,
ZETA, and 132 supervised training runs are not repeated. The orchestrator never
downloads a model or dataset and never installs or replaces PyTorch.

Fresh Run means: **End-to-end experimental reproduction from raw PTB-XL
signals using released pretrained MELP and ZETA checkpoints.** It does not
train either foundation model from random initialization; both released
encoders remain frozen.

The scripts under `scripts/*.ps1` are optional compatibility wrappers only.
See [ONE_CLICK_RUN.md](docs/ONE_CLICK_RUN.md),
[REPRODUCTION.md](docs/REPRODUCTION.md), and
[DATA_PREPARATION.md](docs/DATA_PREPARATION.md).

## Independent verification

The experiment independently re-read 136 prediction sets and reproduced saved metrics within 1e-12. This release verifier checks copied hashes, result readability, paper-source consistency, syntax/import integrity, secrets, local path dependencies, and the 100 MiB GitHub file limit without invoking a model.

## Results and limitations

See [RESULTS.md](docs/RESULTS.md), [EXPERIMENTS.md](docs/EXPERIMENTS.md), and [LIMITATIONS.md](docs/LIMITATIONS.md). No poorly performing seed or class was removed. Case analysis reports model evidence only and makes no clinical claims.

## Citation

`CITATION.cff` contains explicit placeholders. Replace all `TODO` author/version fields before submission. Do not invent a DOI, venue, or institution.

## Upstream and license status

MELP carries MIT in the audited snapshot. The ZETA snapshot had no explicit license, so official ZETA code and weights are excluded. This repository itself has no owner-selected license yet; review [LICENSE_STATUS.md](LICENSE_STATUS.md) before public upload.
