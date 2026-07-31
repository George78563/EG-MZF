# Third-Party Components

| Component | Role | License evidence | Distribution in this package |
|---|---|---|---|
| MELP | Frozen ECG encoder and upstream project | MIT license in the local upstream snapshot | Only the upstream license and project-added adapters are included; model weights are excluded. |
| ZETA | Frozen zero-shot ECG/text model | No LICENSE, COPYING, or NOTICE file was present in the audited local snapshot | Official model source and checkpoint are not redistributed. Only project-added reproduction adapters are included. |
| PTB-XL | ECG dataset | Obtain under PhysioNet terms | Data are not included. |
| google/flan-t5-base | ZETA language-encoder architecture/tokenization | External Hugging Face asset | Weights are not included. The official ZETA checkpoint supplied the encoder parameters in the experiment. |

Public release requires users to obtain MELP, ZETA, PTB-XL, and model assets from their respective upstream sources and comply with their terms.
