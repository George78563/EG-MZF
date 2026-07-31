# License Status

This package does **not** assert a new MIT, Apache, GPL, or other license for the EG-MZF project code. A project owner must choose and add a license before public distribution.

- The files under `src/melp_extraction`, `src/zeta_reproduction`, `src/fusion_preparation`, and `src/fusion_training` are project-added experiment and adaptation scripts copied from the local workspaces. Path plumbing was adapted in the release copies only.
- MELP upstream carries an MIT license; its license text is preserved in `third_party_licenses/MELP_LICENSE.txt`.
- The audited ZETA snapshot had no explicit license file. Consequently, this package does not redistribute the official ZETA model implementation, observation file, or checkpoint.
- PTB-XL, MELP weights, ZETA weights, and Flan-T5 assets must be acquired independently.
- CSV/JSON result files are included for scientific audit; their redistribution status should be confirmed by the project owner and institution before public upload.
