# Reproduction

## Primary entry for a new third-party reproduction

The complete experiment is orchestrated by one Python file:

```powershell
python run_all.py `
  --config configs/paths.local.yaml `
  --fresh-run `
  --run-id reproduction_001
```

Users do not need to activate Conda manually, invoke PowerShell, or run four
separate launchers. If the current interpreter lacks the required capabilities,
`run_all.py` checks that Conda and `melp_fusion` exist and re-executes itself
with `conda run --no-capture-output`. It uses `EG_MZF_REEXECUTED=1` to prevent
recursion. It never creates an environment or installs a package.

Fresh Run creates an isolated directory below `reproduction_runs_root`. From
raw PTB-XL, it recomputes frozen MELP embeddings and linear probes, frozen ZETA
inference, fusion features, 132 supervised runs, independent metrics,
multi-seed summaries, paired Bootstrap, analyses, and final tables. It may
reuse only raw data, released pretrained checkpoints, official observations,
the offline Flan-T5 tokenizer/configuration, source code, and fixed
configuration.

To resume that same run:

```powershell
python run_all.py --config configs/paths.local.yaml --resume-run reproduction_001
```

To inspect and reuse the author's existing computed outputs:

```powershell
python run_all.py --config configs/paths.local.yaml --resume
```

## Safe first run

```powershell
python run_all.py --config configs/paths.local.yaml --fresh-run --run-id dry_run_test --dry-run
python run_all.py --config configs/paths.local.yaml --fresh-run --run-id smoke_test --smoke-only
python run_all.py --config configs/paths.local.yaml --validate-only
python run_all.py --config configs/paths.local.yaml --resume
```

Dry Run checks imports and paths, enumerates every Python child command, and
writes a plan without starting inference or training. Validate Only performs
read-only HDF5, NPZ, CSV, JSON, completion-marker, finiteness, uniqueness, and
SHA256 checks. Resume verifies actual outputs before skipping them.

## Stage order

1. `preflight`: dependency, CUDA, asset, tokenizer/config, dataset, split, and
   offline-capability checks.
2. `melp`: four all-split embeddings, twelve frozen-embedding linear probes,
   multi-seed summary, and independent structural validation.
3. `zeta`: official preflight, 10-sample smoke, three complete zero-shot tasks,
   expected ISCA block, independent validation, and MELP alignment.
4. `fusion_preparation`: four all-split ZETA feature sets, validation, four
   fusion datasets, validation, and READY summary.
5. `fusion_training`: 132 supervised runs, four M0 records, A4 reuse, independent
   validation, summaries, Bootstrap, case analysis, and finalization.
6. `verify`: model-free validation of the complete existing computation chain.

Use `--from-stage` and `--to-stage` to select a contiguous stage range.
`--force-stage` bypasses orchestrator-level skipping only for an explicitly
selected stage; scientific scripts retain their own safe resume checks.

## State and locking

Author-result runtime records are written below `pipeline_logs/<run_id>/`.
Fresh runtime records are written directly below
`reproduction_runs_root/<run_id>/`. The atomic
`pipeline_state.json` contains command, stage, task, model, seed, timestamps,
duration, exit code, log path, configuration/input/output fingerprints, and
skip reason. A repository-level `pipeline.lock` blocks overlapping pipelines.
A dead-process lock is archived as stale and replaced.

The final marker is `ONE_CLICK_PIPELINE_COMPLETE.json`. It is written only
after the Verify stage passes. Logs, locks, local paths, temporary smoke
outputs, and runtime markers are ignored by Git.

For Fresh Run, the final marker is
`ONE_CLICK_FRESH_REPRODUCTION_COMPLETE.json`. Its input manifest identifies raw
data, checkpoints, observations, code, configuration, environment, GPU, and
seeds. Its output manifest hashes newly generated embeddings, predictions,
checkpoints, summaries, Bootstrap files, and tables. Historical author result
sentinels are checked before and after the run.

## Safety boundary

- Offline variables are forced for Hugging Face, Transformers, and datasets.
- Child commands use `sys.executable`, argument lists, `shell=False` behavior,
  explicit working directories, and inherited offline/path environment values.
- A non-expected nonzero exit immediately stops dependent stages.
- Missing official ISCA observations are `blocked_expected`, not fabricated.
- No script downloads models or data, installs packages, changes thresholds,
  or modifies completed results merely because the one-click entry was used.
- Fresh outputs are rejected if any configured output root escapes the current
  isolated run directory.

The accurate scope is: **End-to-end experimental reproduction from raw PTB-XL
signals using released pretrained MELP and ZETA checkpoints.** MELP and ZETA
foundation models are not trained from scratch.

The archival code under `src/*` still requires separately obtained upstream
MELP/ZETA projects and excluded assets listed in
`external_assets/assets_manifest.json`.
