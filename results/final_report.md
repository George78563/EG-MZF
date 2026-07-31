# MELP–ZETA 监督证据门控融合完整实验报告

完成时间：2026-07-28T00:00:54.224390+08:00

## 实验状态

**FUSION_EXPERIMENT_COMPLETE=true**

本实验是 supervised evidence-guided fusion / frozen-foundation-model feature fusion，不是 strict zero-shot fusion。MELP 与 ZETA 编码器均未加载或训练；只训练离线特征上的监督分类与门控参数。

- 新安装 Python 包：无
- 下载模型、权重、Tokenizer、数据或代码：无
- 输入 fusion_data.h5：四个 SHA256 复核均未变化
- 真实监督训练：132 次；失败：0
- M0 零样本评价：4 次
- A4：12 个 seed 结果按科学等价关系复用 M2，未重复训练
- 独立重算：136 个预测集全部通过，最大允许误差 1e-12
- 每个监督运行 test_evaluation_count：1

## 数据规模

| task | train | val | test | classes |
|---|---:|---:|---:|---:|
| super_class | 17084 | 2146 | 2158 | 5 |
| rhythm | 16832 | 2100 | 2098 | 12 |
| form | 7197 | 901 | 880 | 19 |
| sub_class_official22 | 17084 | 2146 | 2158 | 22 |

## M0：ZETA Raw Zero-Shot

| task | AUROC_macro | AUPRC_macro | F1_macro | Accuracy_macro |
|---|---|---|---|---|
| super_class | 0.749573 | 0.479803 | 0.482743 | 0.680445 |
| rhythm | 0.913943 | 0.273712 | 0.145701 | 0.553742 |
| form | 0.760524 | 0.188146 | 0.162141 | 0.505742 |
| sub_class_official22 | 0.806743 | 0.203460 | 0.152600 | 0.508573 |

F1 和 Accuracy 使用固定阈值 0.5；未在 test 上优化阈值。

## M1–M7 三随机种子 mean ± sample std

| task | model | AUROC_macro_mean_std | AUPRC_macro_mean_std | F1_macro_mean_std | Accuracy_macro_mean_std |
|---|---|---|---|---|---|
| super_class | M1_melp_global | 0.8998 ± 0.0002 | 0.7639 ± 0.0003 | 0.7071 ± 0.0005 | 0.8627 ± 0.0016 |
| super_class | M2_melp_global_beat | 0.9111 ± 0.0003 | 0.7876 ± 0.0024 | 0.7185 ± 0.0043 | 0.8710 ± 0.0014 |
| super_class | M3_zeta_supervised | 0.7932 ± 0.0006 | 0.5399 ± 0.0018 | 0.5650 ± 0.0005 | 0.7531 ± 0.0022 |
| super_class | M4_simple_concat | 0.9115 ± 0.0006 | 0.7881 ± 0.0010 | 0.7210 ± 0.0024 | 0.8725 ± 0.0032 |
| super_class | M5_global_beat_zeta | 0.9105 ± 0.0012 | 0.7856 ± 0.0029 | 0.7173 ± 0.0042 | 0.8712 ± 0.0002 |
| super_class | M6_evidence_gated | 0.9116 ± 0.0005 | 0.7875 ± 0.0010 | 0.7197 ± 0.0013 | 0.8741 ± 0.0043 |
| super_class | M7_dual_ecg_embedding | 0.9134 ± 0.0004 | 0.7915 ± 0.0022 | 0.7197 ± 0.0026 | 0.8746 ± 0.0008 |
| rhythm | M1_melp_global | 0.9681 ± 0.0003 | 0.5788 ± 0.0039 | 0.5075 ± 0.0064 | 0.9826 ± 0.0004 |
| rhythm | M2_melp_global_beat | 0.9745 ± 0.0042 | 0.6464 ± 0.0040 | 0.5234 ± 0.0105 | 0.9836 ± 0.0009 |
| rhythm | M3_zeta_supervised | 0.9155 ± 0.0028 | 0.3799 ± 0.0380 | 0.3644 ± 0.0224 | 0.9552 ± 0.0082 |
| rhythm | M4_simple_concat | 0.9764 ± 0.0011 | 0.6429 ± 0.0153 | 0.5380 ± 0.0192 | 0.9838 ± 0.0003 |
| rhythm | M5_global_beat_zeta | 0.9741 ± 0.0016 | 0.6522 ± 0.0045 | 0.5301 ± 0.0170 | 0.9835 ± 0.0015 |
| rhythm | M6_evidence_gated | 0.9758 ± 0.0023 | 0.6413 ± 0.0079 | 0.4958 ± 0.0231 | 0.9843 ± 0.0003 |
| rhythm | M7_dual_ecg_embedding | 0.9775 ± 0.0009 | 0.6641 ± 0.0112 | 0.5733 ± 0.0299 | 0.9856 ± 0.0007 |
| form | M1_melp_global | 0.8522 ± 0.0010 | 0.3248 ± 0.0037 | 0.3395 ± 0.0059 | 0.8919 ± 0.0008 |
| form | M2_melp_global_beat | 0.8615 ± 0.0025 | 0.3383 ± 0.0055 | 0.3265 ± 0.0125 | 0.8990 ± 0.0140 |
| form | M3_zeta_supervised | 0.7357 ± 0.0100 | 0.2364 ± 0.0024 | 0.2509 ± 0.0087 | 0.8079 ± 0.0042 |
| form | M4_simple_concat | 0.8609 ± 0.0001 | 0.3425 ± 0.0020 | 0.3371 ± 0.0162 | 0.8980 ± 0.0118 |
| form | M5_global_beat_zeta | 0.8581 ± 0.0120 | 0.3402 ± 0.0095 | 0.3320 ± 0.0129 | 0.8932 ± 0.0053 |
| form | M6_evidence_gated | 0.8632 ± 0.0056 | 0.3432 ± 0.0051 | 0.3426 ± 0.0205 | 0.8852 ± 0.0070 |
| form | M7_dual_ecg_embedding | 0.8672 ± 0.0016 | 0.3461 ± 0.0058 | 0.3357 ± 0.0138 | 0.9046 ± 0.0086 |
| sub_class_official22 | M1_melp_global | 0.9218 ± 0.0010 | 0.4486 ± 0.0023 | 0.4198 ± 0.0023 | 0.9535 ± 0.0013 |
| sub_class_official22 | M2_melp_global_beat | 0.9236 ± 0.0031 | 0.4721 ± 0.0022 | 0.4528 ± 0.0098 | 0.9537 ± 0.0026 |
| sub_class_official22 | M3_zeta_supervised | 0.8431 ± 0.0077 | 0.3449 ± 0.0006 | 0.3423 ± 0.0029 | 0.9211 ± 0.0069 |
| sub_class_official22 | M4_simple_concat | 0.9249 ± 0.0032 | 0.4720 ± 0.0172 | 0.4547 ± 0.0280 | 0.9549 ± 0.0015 |
| sub_class_official22 | M5_global_beat_zeta | 0.9246 ± 0.0029 | 0.4707 ± 0.0146 | 0.4472 ± 0.0230 | 0.9552 ± 0.0021 |
| sub_class_official22 | M6_evidence_gated | 0.9251 ± 0.0006 | 0.4792 ± 0.0110 | 0.4521 ± 0.0056 | 0.9545 ± 0.0021 |
| sub_class_official22 | M7_dual_ecg_embedding | 0.9242 ± 0.0030 | 0.4744 ± 0.0028 | 0.4558 ± 0.0059 | 0.9559 ± 0.0004 |

## M6 消融

| task | model | AUROC_macro_mean_std | AUPRC_macro_mean_std | F1_macro_mean_std | Accuracy_macro_mean_std |
|---|---|---|---|---|---|
| super_class | M6_evidence_gated | 0.9116 ± 0.0005 | 0.7875 ± 0.0010 | 0.7197 ± 0.0013 | 0.8741 ± 0.0043 |
| super_class | A1_without_beat | 0.9125 ± 0.0005 | 0.7888 ± 0.0011 | 0.7209 ± 0.0023 | 0.8749 ± 0.0008 |
| super_class | A2_without_evidence_statistics | 0.9122 ± 0.0003 | 0.7878 ± 0.0005 | 0.7192 ± 0.0007 | 0.8741 ± 0.0037 |
| super_class | A3_without_gate | 0.9122 ± 0.0003 | 0.7878 ± 0.0005 | 0.7192 ± 0.0007 | 0.8741 ± 0.0037 |
| super_class | A5_probability_only_gate | 0.9116 ± 0.0005 | 0.7875 ± 0.0010 | 0.7196 ± 0.0013 | 0.8744 ± 0.0040 |
| super_class | A4_without_zeta | 0.9111 ± 0.0003 | 0.7876 ± 0.0024 | 0.7185 ± 0.0043 | 0.8710 ± 0.0014 |
| rhythm | M6_evidence_gated | 0.9758 ± 0.0023 | 0.6413 ± 0.0079 | 0.4958 ± 0.0231 | 0.9843 ± 0.0003 |
| rhythm | A1_without_beat | 0.9767 ± 0.0008 | 0.6438 ± 0.0063 | 0.5326 ± 0.0142 | 0.9838 ± 0.0008 |
| rhythm | A2_without_evidence_statistics | 0.9764 ± 0.0014 | 0.6402 ± 0.0109 | 0.5211 ± 0.0223 | 0.9845 ± 0.0005 |
| rhythm | A3_without_gate | 0.9764 ± 0.0014 | 0.6402 ± 0.0109 | 0.5211 ± 0.0223 | 0.9845 ± 0.0005 |
| rhythm | A5_probability_only_gate | 0.9758 ± 0.0023 | 0.6413 ± 0.0079 | 0.4958 ± 0.0231 | 0.9843 ± 0.0003 |
| rhythm | A4_without_zeta | 0.9745 ± 0.0042 | 0.6464 ± 0.0040 | 0.5234 ± 0.0105 | 0.9836 ± 0.0009 |
| form | M6_evidence_gated | 0.8632 ± 0.0056 | 0.3432 ± 0.0051 | 0.3426 ± 0.0205 | 0.8852 ± 0.0070 |
| form | A1_without_beat | 0.8581 ± 0.0029 | 0.3429 ± 0.0039 | 0.3473 ± 0.0141 | 0.8902 ± 0.0058 |
| form | A2_without_evidence_statistics | 0.8628 ± 0.0032 | 0.3397 ± 0.0021 | 0.3341 ± 0.0085 | 0.8785 ± 0.0046 |
| form | A3_without_gate | 0.8628 ± 0.0032 | 0.3397 ± 0.0021 | 0.3341 ± 0.0085 | 0.8785 ± 0.0046 |
| form | A5_probability_only_gate | 0.8632 ± 0.0056 | 0.3432 ± 0.0051 | 0.3433 ± 0.0210 | 0.8841 ± 0.0052 |
| form | A4_without_zeta | 0.8615 ± 0.0025 | 0.3383 ± 0.0055 | 0.3265 ± 0.0125 | 0.8990 ± 0.0140 |
| sub_class_official22 | M6_evidence_gated | 0.9251 ± 0.0006 | 0.4792 ± 0.0110 | 0.4521 ± 0.0056 | 0.9545 ± 0.0021 |
| sub_class_official22 | A1_without_beat | 0.9261 ± 0.0018 | 0.4875 ± 0.0163 | 0.4574 ± 0.0157 | 0.9555 ± 0.0014 |
| sub_class_official22 | A2_without_evidence_statistics | 0.9265 ± 0.0022 | 0.4832 ± 0.0107 | 0.4614 ± 0.0123 | 0.9536 ± 0.0019 |
| sub_class_official22 | A3_without_gate | 0.9265 ± 0.0022 | 0.4832 ± 0.0107 | 0.4614 ± 0.0123 | 0.9536 ± 0.0019 |
| sub_class_official22 | A5_probability_only_gate | 0.9251 ± 0.0006 | 0.4793 ± 0.0111 | 0.4523 ± 0.0055 | 0.9547 ± 0.0021 |
| sub_class_official22 | A4_without_zeta | 0.9236 ± 0.0031 | 0.4721 ± 0.0022 | 0.4528 ± 0.0098 | 0.9537 ± 0.0026 |

## M6 相对基线的平均 Macro AUROC 差值

| task | M6_minus_M1_mean_AUROC | M6_minus_M4_mean_AUROC |
|---|---|---|
| super_class | +0.011852 | +0.000153 |
| rhythm | +0.007686 | -0.000646 |
| form | +0.010920 | +0.002269 |
| sub_class_official22 | +0.003285 | +0.000191 |

## 配对 Bootstrap（M6 三 seed 概率均值）

每项 2000 个有效 ECG 行级配对重采样，随机种子 2026。任一类别缺少阳性或阴性时整次重抽。

| task | comparator | observed_difference | ci_2_5 | ci_97_5 | two_sided_bootstrap_p_value |
|---|---|---|---|---|---|
| super_class | M1_melp_global_3seed_ensemble_mean | 0.013068 | 0.009473 | 0.016970 | 0.001000 |
| super_class | M2_melp_global_beat_3seed_ensemble_mean | 0.000170 | -0.000988 | 0.001376 | 0.767616 |
| super_class | M4_simple_concat_3seed_ensemble_mean | 0.000099 | -0.000889 | 0.001160 | 0.832584 |
| super_class | M5_global_beat_zeta_3seed_ensemble_mean | -0.000071 | -0.001411 | 0.001306 | 0.918541 |
| super_class | M0_zeta_raw | 0.163277 | 0.151819 | 0.175935 | 0.001000 |
| rhythm | M1_melp_global_3seed_ensemble_mean | 0.009119 | 0.005991 | 0.012563 | 0.001000 |
| rhythm | M2_melp_global_beat_3seed_ensemble_mean | 0.000173 | -0.001528 | 0.002415 | 0.939530 |
| rhythm | M4_simple_concat_3seed_ensemble_mean | 0.000143 | -0.001677 | 0.002583 | 0.983508 |
| rhythm | M5_global_beat_zeta_3seed_ensemble_mean | 0.001690 | -0.001512 | 0.007148 | 0.595702 |
| rhythm | M0_zeta_raw | 0.063184 | 0.048797 | 0.078855 | 0.001000 |
| form | M1_melp_global_3seed_ensemble_mean | 0.016772 | 0.002283 | 0.029932 | 0.024988 |
| form | M2_melp_global_beat_3seed_ensemble_mean | 0.001654 | -0.006349 | 0.011281 | 0.768616 |
| form | M4_simple_concat_3seed_ensemble_mean | 0.005184 | -0.001638 | 0.013287 | 0.153923 |
| form | M5_global_beat_zeta_3seed_ensemble_mean | 0.004767 | -0.002099 | 0.012193 | 0.182909 |
| form | M0_zeta_raw | 0.108318 | 0.075460 | 0.141791 | 0.001000 |
| sub_class_official22 | M1_melp_global_3seed_ensemble_mean | 0.004866 | -0.001769 | 0.011249 | 0.162919 |
| sub_class_official22 | M2_melp_global_beat_3seed_ensemble_mean | -0.001736 | -0.005184 | 0.001412 | 0.277861 |
| sub_class_official22 | M4_simple_concat_3seed_ensemble_mean | -0.000528 | -0.002799 | 0.001764 | 0.667666 |
| sub_class_official22 | M5_global_beat_zeta_3seed_ensemble_mean | -0.001989 | -0.005206 | 0.001697 | 0.271864 |
| sub_class_official22 | M0_zeta_raw | 0.120077 | 0.102763 | 0.137279 | 0.001000 |

## 类别变化与 evidence gate

- `super_class`：相对 M1 提升最大：HYP (+0.0234), CD (+0.0138), STTC (+0.0137)；下降最大：NORM (+0.0064), MI (+0.0081), STTC (+0.0137)。gate 均值范围 0.7289–0.9587。
- `rhythm`：相对 M1 提升最大：SVARR (+0.0205), SR (+0.0186), PACE (+0.0164)；下降最大：PSVT (+0.0005), STACH (+0.0010), SVTAC (+0.0021)。gate 均值范围 0.9466–0.9876。
- `form`：相对 M1 提升最大：TAB (+0.1809), QWAVE (+0.0468), DIG (+0.0315)；下降最大：STE (-0.0205), NDT (-0.0099), LVOLT (-0.0046)。gate 均值范围 0.9764–0.9882。
- `sub_class_official22`：相对 M1 提升最大：LMI (+0.0379), ILBBB (+0.0290), STTC (+0.0182)；下降最大：PMI (-0.0642), RAO/RAE (-0.0150), RVH (-0.0130)。gate 均值范围 0.8631–0.9739。

逐类别完整结果见 `class_gain_analysis.csv`；各 seed/class gate 均值、标准差、范围与 effective scale 见 `gate_analysis.csv`。`case_analysis.csv` 仅呈现已有观察文本和模型分数，不作未经证据支持的医学判断。

## 参数量、最佳 epoch 与效率

全部 132 个真实运行的参数量、checkpoint 大小、最佳 epoch、完成 epoch、单 epoch 时间、总时间、test 推理时间和峰值显存均保存在 `run_level_results_and_efficiency.csv`。所有单 seed 指标保存在 `all_single_seed_results.csv`，未删除任何 seed 或类别。

## Sub-class 限制

`sub_class_official22` 来自原 23 类任务，但排除 `ISCA`，原因是官方 Expert-Reviewed observations 未公开。该结果不能称为完整 23 类论文复现。

## 实际执行命令

```text
python scripts/train_fusion.py --task super_class --model M1_melp_global --seed 42
python scripts/train_fusion.py --all
python scripts/validate_fusion_results.py
python scripts/summarize_multiseed.py
python scripts/bootstrap_compare.py
python scripts/case_analysis.py
python scripts/finalize_experiment.py
```

实际解释器为 `D:\programing files\Anaconda\envs\melp_fusion\python.exe`。`--all` 通过配置指纹跳过已经通过的 M1/super_class/seed42 管线测试。

## 关键输出

- 主论文表：`paper_table_main.csv`
- 消融表：`paper_table_ablations.csv`
- 三 seed 数值表：`paper_table_mean_std.csv`、`multiseed_summary.csv`
- Bootstrap：`bootstrap_comparisons.csv`
- 全部单 seed / 最佳 epoch / 效率：`run_level_results_and_efficiency.csv`
- 独立重算：`validation_report.json`
- 案例分析：`case_analysis.csv`
- Gate 分析：`gate_analysis.csv`
- 完整清单：`experiment_manifest.json`

所有模型选择和阈值均只使用 validation；test 未用于继续训练、架构选择、学习率选择或阈值选择。
