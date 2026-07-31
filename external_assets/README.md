# External Assets

No model weights, HDF5 embeddings, NPZ predictions, raw ECG records, Hugging Face cache, or trained checkpoint collection is included.

1. Copy `paths.local.example.yaml` to `paths.local.yaml`.
2. Fill local paths after obtaining each asset from its upstream publisher.
3. Never commit `paths.local.yaml`; it is ignored by `.gitignore`.
4. Run `scripts/verify_release.ps1` before executing a workflow.

The ZETA checkpoint hash and size in `assets_manifest.json` are mandatory integrity identifiers. Flan-T5 model weights are not required because the strict ZETA checkpoint contains the complete language encoder.
