# One-Click Python Entry

## Fresh Run: new isolated reproduction

```powershell
python run_all.py `
  --config configs/paths.local.yaml `
  --fresh-run `
  --run-id reproduction_001
```

This starts from raw PTB-XL signals and released pretrained checkpoints. It
does not consume author-generated embeddings, predictions, checkpoints,
thresholds, Bootstrap files, result tables, or completion markers. All new
outputs go to `reproduction_runs/reproduction_001`.

Resume only this isolated run with:

```powershell
python run_all.py `
  --config configs/paths.local.yaml `
  --resume-run reproduction_001
```

To validate and resume the author's existing result directories instead:

```powershell
python run_all.py --config configs/paths.local.yaml --resume
```

The single Python file is the primary interface. PowerShell wrappers are
optional compatibility conveniences and are never called by `run_all.py`.

## Modes

```powershell
python run_all.py --config configs/paths.local.yaml --dry-run
python run_all.py --config configs/paths.local.yaml --validate-only
python run_all.py --config configs/paths.local.yaml --smoke-only
python run_all.py --config configs/paths.local.yaml --fresh-run --run-id dry_run_test --dry-run
python run_all.py --config configs/paths.local.yaml --fresh-run --run-id smoke_test --smoke-only
python run_all.py --config configs/paths.local.yaml --resume --from-stage fusion_preparation
python run_all.py --config configs/paths.local.yaml --resume --to-stage zeta
```

- `--dry-run` creates `dry_run_plan.json` and `.md` without child processes.
- `--validate-only` deeply validates existing artifacts and their hashes without
  model inference or training.
- `--smoke-only` loads MELP and ZETA on one sample and performs one isolated
  optimizer step below the configured temporary directory.
- `--resume` validates before skipping. A missing, malformed, non-finite,
  duplicate, incorrectly shaped, or configuration-incompatible output is not
  accepted as complete.

Additional options are `--conda-env`, `--from-stage`, `--to-stage`,
`--force-stage`, `--device`, `--run-id`, `--log-root`, and the debugging-only
`--no-conda-reexec`.

`--fresh-run` requires a new `--run-id`. An existing directory is rejected.
`--resume-run NAME` can only continue that named isolated run. The optional
`--reproduction-root PATH` overrides the configured root for those two modes.
`--print-results` prints the current run's M0, M1, M4, and M6 metrics plus the
M6-minus-M1 paired Bootstrap result. Fresh Run prints these automatically.

`--allow-code-revision` is an audited recovery option used only with
`--resume-run` after a failed command has required a source-code fix. It accepts
the recovery only when data, checkpoints, configuration, environment, and
historical-output sentinels are unchanged, and records old/new code hashes in
`input_manifest.json`.

## Completion

Successful full verification writes:

- `pipeline_logs/<run_id>/PIPELINE_VERIFICATION_COMPLETE.json`
- `pipeline_logs/<run_id>/ONE_CLICK_PIPELINE_COMPLETE.json`
- repository-root `ONE_CLICK_PIPELINE_COMPLETE.json`

The terminal prints:

```text
ONE_CLICK_PIPELINE_COMPLETE=true
ONE_CLICK_PYTHON_ENTRY_COMPLETE=true
```

A complete Fresh Run instead writes, inside its run directory:

- `input_manifest.json` and `output_manifest.json`
- `FINAL_REPRODUCTION_RESULTS.csv`
- `FINAL_REPRODUCTION_REPORT.md`
- `ONE_CLICK_FRESH_REPRODUCTION_COMPLETE.json`

and prints `ONE_CLICK_FRESH_REPRODUCTION_COMPLETE=true`.

## PyCharm

- Script: `run_all.py`
- Working directory: the cloned `MELP_ZETA_EG_MZF_release` repository root
- Interpreter: the Python executable from the existing `melp_fusion` Conda
  environment
- Fresh parameters:
  `--config configs\paths.local.yaml --fresh-run --run-id reproduction_001`
- Resume parameters:
  `--config configs\paths.local.yaml --resume-run reproduction_001`
