# Directory Structure

- `run_all.py`: primary single-Python orchestrator for all six stages.
- `configs`: public examples and immutable experiment/model/task declarations.
- `environment`: direct dependency and original system information.
- `src/eg_mzf`: importable reusable core.
- `src/melp_extraction`: project-added MELP workflows.
- `src/zeta_reproduction`: project-added ZETA adapters; official ZETA model code is external.
- `src/fusion_preparation`: all-split generation, alignment, and validation.
- `src/fusion_training`: fixed models, training, independent validation, statistics, and finalization.
- `scripts`: optional PowerShell compatibility wrappers and integrity
  verification; `run_all.py` does not depend on them.
- `results`: small verified results; no predictions, embeddings, or checkpoints.
- `paper_assets`: source CSVs, LaTeX tables, figures, and exact figure data.
- `external_assets`: excluded asset inventory and path templates.
- `tests`: lightweight formula, metric, and integrity tests.
