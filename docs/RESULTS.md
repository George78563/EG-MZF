# Results

The complete source experiment had zero failed runs. All 132 supervised runs,
four deterministic M0 prediction sets, and 12 A4 reuse references were retained.
Independent model-free verification reproduced all 136 saved prediction metrics
within 1e-12.

| Task | M0 AUROC | M1 AUROC | M4 AUROC | M6 AUROC |
|---|---:|---:|---:|---:|
| Super-class | 0.749573 | 0.8998 | 0.9115 | 0.9116 ± 0.0005 |
| Rhythm | 0.913943 | 0.9681 | 0.9764 | 0.9758 ± 0.0023 |
| Form | 0.760524 | 0.8522 | 0.8609 | 0.8632 ± 0.0056 |
| Sub-class Official22 | 0.806743 | 0.9218 | 0.9249 | 0.9251 ± 0.0006 |

Paired ensemble bootstrap supports M6 over M1 for Super-class, Rhythm, and
Form, but not Sub-class Official22. No M6-versus-M4 interval establishes a
significant advantage.

Largest M6-versus-M1 class gains were HYP/CD/STTC, SVARR/SR/PACE,
TAB/QWAVE/DIG, and LMI/ILBBB/STTC for the four tasks. Declines include
STE/NDT/LVOLT in Form and PMI/RAO-RAE/RVH in Official22.

Gate class means ranged 0.7289–0.9587 (Super-class), 0.9466–0.9876
(Rhythm), 0.9764–0.9882 (Form), and 0.8631–0.9739 (Official22), indicating
generally high gates. Parameter counts ranged from 40 for the smallest M3
configuration to 408,086 for the largest M7 configuration.

Full single-seed, ablation, efficiency, bootstrap, class, gate, and case records
are preserved in `results` and indexed in `FILE_INDEX.csv`.
