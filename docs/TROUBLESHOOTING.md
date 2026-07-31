# Troubleshooting

- **Conda is not found:** install/configure Conda or invoke the correct Python
  explicitly. `run_all.py` does not create environments.
- **`melp_fusion` is missing:** restore the verified environment. The
  orchestrator will not install or replace PyTorch/CUDA.
- **Conda recursion protection error:** the target environment still lacks a
  required import after re-execution. Inspect the printed missing capability.
- **Standalone `sentencepiece` is absent:** this is acceptable when the local
  `tokenizer.json` is present and `T5TokenizerFast` loads offline; Preflight
  records this distinction.
- **Missing HDF5, weight, tokenizer, or data:** correct the ignored
  `configs/paths.local.yaml`. Nothing is downloaded automatically.
- **CUDA unavailable:** use `--device cpu` only for stages that support it.
  Exact original large-scale reproduction used an RTX 5090-compatible build.
- **Path contains spaces or Chinese characters:** pass it normally as a single
  command argument. Python argument lists and `pathlib` are used throughout.
- **Active `pipeline.lock`:** another process is running. Do not delete a live
  lock. Dead-process locks are archived automatically.
- **Hash mismatch:** stop and restore the verified asset; Resume will not accept
  the damaged output.
- **Fresh Run directory already exists:** choose a new `--run-id`, or continue
  it explicitly with `--resume-run EXISTING_ID`. Fresh Run never overwrites it.
- **Fresh input fingerprint changed:** restore the exact data, checkpoint,
  observations, code, configuration, and environment used to start that run,
  or begin a new run ID. Mixed-provenance continuation is intentionally
  refused. If the only change is an audited source fix made after a failed
  command, use `--resume-run NAME --allow-code-revision`; the code revision is
  recorded in the input manifest.
- **Need a clean reproduction rather than author-result validation:** use
  `--fresh-run --run-id NAME`; plain `--resume` intentionally uses the
  configured historical outputs.
- **Unexpected nonzero child exit:** inspect
  `pipeline_logs/<run_id>/logs/<command>.log` for author mode or
  `reproduction_runs/<run_id>/logs/<command>.log` for Fresh Run. Dependent
  stages are stopped.
- **Sub-class 23 requested:** official ZETA ISCA Expert-Reviewed observations
  remain unavailable. The expected status is blocked; fusion uses
  Sub-class Official22.
- **Need only one stage:** use matching `--from-stage` and `--to-stage`.
  PowerShell wrappers are optional and add no functionality.
