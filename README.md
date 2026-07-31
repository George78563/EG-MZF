EG-MZF: Evidence-Gated MELP–ZETA Fusion
EG-MZF is a supervised fusion framework for multi-label ECG classification on PTB-XL. It combines frozen MELP ECG representations with ZETA structured clinical evidence through a class-wise residual gate. MELP and ZETA checkpoints remain frozen; only downstream classifiers and fusion modules are trained.
> This project is for research use only. It is not a medical device and must not be used for clinical diagnosis.
Results
Macro AUROC (mean ± sample SD over seeds 42, 123, and 2026):
Task	MELP global (M1)	Simple fusion (M4)	EG-MZF (M6)
Super-class	0.8998	0.9115	0.9116 ± 0.0005
Rhythm	0.9681	0.9764	0.9758 ± 0.0023
Form	0.8522	0.8609	0.8632 ± 0.0056
Sub-class Official22	0.9218	0.9249	0.9251 ± 0.0006
M6 significantly improved over M1 on Super-class, Rhythm, and Form in the pre-specified paired bootstrap. It did not significantly outperform M4. `Sub-class Official22` excludes ISCA because the official expert-reviewed ZETA observation is unavailable; it is not the full 23-class task.
Required checkpoints
Download the two frozen upstream checkpoints before running the full pipeline:
Checkpoint	Size	SHA-256	Download
MELP `model.safetensors`	131,213,666 bytes	`EBD02D76E12C9740C32D596F3341FC04F4B6277D2BB7483302B47533DD00F10F`	Direct download：https://huggingface.co/fuyingw/MELP_Encoder/resolve/main/model.safetensors?download=true
ZETA `best.pt`	3,956,758,572 bytes	`3698F51F1C0073C8DFFA69249C95B006F08BFBC51DA2AFD4939C1146C7071D01`	Direct download：https://huggingface.co/jialucode/ZETA/resolve/main/best.pt?download=true
ZETA is a gated Hugging Face repository. Sign in and accept its access conditions before the direct link can download `best.pt`.
Upstream projects:
MELP: https://github.com/HKU-MedAI/MELP
ZETA: https://github.com/Tang-Jia-Lu/Zeta
PTB-XL 1.0.3: https://physionet.org/content/ptb-xl/1.0.3/
The ZETA workflow also requires the official observation files and local Flan-T5 tokenizer/config files. Flan-T5 model weights are not required because the ZETA checkpoint contains the language encoder used by this reproduction.
Installation
The original experiment used Windows, Python 3.10.19, PyTorch `2.11.0.dev20260129+cu128`, CUDA 12.8, and an RTX 5090.
```bash
conda env create -f environment/environment.yml
conda activate eg\_mzf
```
The exact exported Windows environment is retained at `environment/melp\_fusion\_environment.yaml` for auditing. Install a PyTorch build compatible with your GPU and CUDA before running GPU inference.
Configuration
Copy the example configuration and replace every placeholder with a local path:
```bash
cp configs/paths.example.yaml configs/paths.local.yaml
```
At minimum, configure:
```yaml
ptbxl\_root: /path/to/ptbxl
melp\_root: /path/to/MELP
melp\_weights: /path/to/model.safetensors
zeta\_root: /path/to/ZETA
zeta\_checkpoint: /path/to/best.pt
flan\_t5\_snapshot\_root: /path/to/flan-t5-base/snapshot
reproduction\_runs\_root: /path/to/reproduction\_runs
conda\_env: melp\_fusion
```
`configs/paths.local.yaml`, raw ECG data, model weights, HDF5 files, and trained checkpoints are ignored by Git.
One-command reproduction
Start a clean reproduction from raw PTB-XL signals:
```bash
python run\_all.py --config configs/paths.local.yaml --fresh-run --run-id reproduction\_001
```
Resume the same interrupted run:
```bash
python run\_all.py --config configs/paths.local.yaml --resume-run reproduction\_001
```
Inspect the complete plan without executing model inference or training:
```bash
python run\_all.py --config configs/paths.local.yaml --fresh-run --run-id dry\_run\_test --dry-run
```
The pipeline runs:
```text
preflight → MELP extraction/linear probe → ZETA reproduction
→ fusion preparation → fusion training/statistics → verification
```
A Fresh Run recomputes embeddings, predictions, downstream training, metrics, and bootstrap statistics. It does not train the MELP or ZETA foundation models from random initialization.
Repository contents
`run\_all.py`: single Python entry point.
`src/`: extraction, ZETA reproduction, fusion preparation, training, and evaluation code.
`configs/`: task, model, training, and local-path templates.
`results/`: verified result tables and audit reports.
`paper\_assets/`: publication tables, figure data, PNG, and PDF figures.
`docs/`: method, experiments, reproduction, limitations, and troubleshooting.
`external\_assets/`: required external-asset manifest and integrity hashes.
Reproducibility notes
Four tasks: Super-class, Rhythm, Form, and Sub-class Official22.
Three seeds: 42, 123, and 2026.
Model selection and class thresholds use the validation split only.
The test split is evaluated once after model and threshold selection.
Statistical comparisons use 2,000 valid paired bootstrap samples.
The release independently re-read 136 prediction sets and reproduced stored metrics within `1e-12`.
Citation and license
Update the placeholders in `CITATION.cff` with the repository URL, authors, version, and release date before publishing a formal release.
This repository does not yet declare an owner-selected license. Review `LICENSE\_STATUS.md` and add an appropriate project license. Upstream code, checkpoints, datasets, and observation files remain subject to their original terms.
