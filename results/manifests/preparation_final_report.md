# MELP–ZETA 融合前准备最终报告

生成时间：2026-07-27T18:11:50.180506+08:00

## 结论

四个合规任务的数据准备和独立验证均已通过，可以进入后续融合模型训练阶段。本阶段没有训练任何模型。

其中 `sub_class_official22` 是排除 ISCA 的 22 类官方观察子集，不是论文 23 类 sub-class 复现。

## 环境与变更边界

- Conda 环境：`melp_fusion`
- Python：3.10.19
- PyTorch / CUDA：2.11.0.dev20260129+cu128 / 12.8
- GPU：NVIDIA GeForce RTX 5090
- 新安装包：无
- 模型、权重、数据或代码仓库下载：无
- 官方 ZETA/MELP 源码、checkpoint、observations、PTB-XL 与原始 MELP embedding：均未修改
- 融合模型训练、超参数搜索、阈值或 test 调参：均未执行

## 真实数据规模与输出

| task | train | val | test | classes | ZETA score | ZETA ECG | MELP global | MELP beat | ready |
|---|---:|---:|---:|---:|---|---|---|---|---|
| super_class | 17084 | 2146 | 2158 | 5 | [21388, 5] | [21388, 768] | [21388, 256] | [21388, 14, 256] | True |
| rhythm | 16832 | 2100 | 2098 | 12 | [21030, 12] | [21030, 768] | [21030, 256] | [21030, 14, 256] | True |
| form | 7197 | 901 | 880 | 19 | [8978, 19] | [8978, 768] | [8978, 256] | [8978, 14, 256] | True |
| sub_class_official22 | 17084 | 2146 | 2158 | 22 | [21388, 22] | [21388, 768] | [21388, 256] | [21388, 14, 256] | True |

所有任务的 ZETA ECG embedding 和 evidence 均完整；MELP 原文件没有 token embedding，因此记录为 `melp_token_embedding_available=false`，未重新提取。

## 独立验证

- 四任务 `ecg_id` 全局唯一，MELP/ZETA/CSV 样本集合完全一致；缺失与重复 ID 均为 0。
- train/val/test 划分、labels 与 class_names 逐元素一致。
- MELP global/beat embedding 与源文件最大绝对误差均为 0。
- ZETA score 与源文件最大绝对误差均为 0。
- super_class、rhythm、form 的原正式 test score 逐元素未变，最大绝对误差均为 0。
- 所有 embedding、score 和有效 evidence 无 NaN/Inf；score 与 pair probability 位于 [0,1]。
- evidence 中有效观察对概率的算术平均可重算 possibility score，最大绝对误差为 0。
- 所有 test 类别同时具有阳性和阴性样本。

## 类别顺序

- `super_class`：HYP, NORM, MI, CD, STTC
- `rhythm`：SVARR, BIGU, STACH, SARRH, SBRAD, TRIGU, AFIB, SR, SVTAC, PSVT, AFLT, PACE
- `form`：PAC, DIG, HVOLT, STD, LPR, QWAVE, VCLVH, NDT, TAB, LOWT, ABQRS, LNGQT, PRC(S), NT, STE, NST, PVC, INVT, LVOLT
- `sub_class_official22`：AMI, LAFB/LPFB, LVH, STTC, IMI, SEHYP, CRBBB, WPW, LAO/LAE, NORM, AVB, RAO/RAE, ISC, LMI, ISCI, NST, CLBBB, ILBBB, IRBBB, PMI, RVH, IVCD

## 只读互补性分析

读取现有 MELP Linear Probe 的 seed 42、123、2026 test_predictions，未重新训练。CSV 包含逐类别 MELP AUC、ZETA AUC、差值以及 Pearson/Spearman 相关性；没有搜索融合权重或 alpha。

- `super_class`：15 个类别×seed 记录，ZETA test Macro AUC 0.749572634396，平均 Pearson 0.524862，平均 Spearman 0.529306
- `rhythm`：36 个类别×seed 记录，ZETA test Macro AUC 0.913942519502，平均 Pearson 0.307952，平均 Spearman 0.364820
- `form`：57 个类别×seed 记录，ZETA test Macro AUC 0.760523568290，平均 Pearson 0.346835，平均 Spearman 0.428189
- `sub_class_official22`：66 个类别×seed 记录，ZETA test Macro AUC 0.806742790099，平均 Pearson 0.343094，平均 Spearman 0.420254

## 新增脚本

- `scripts/fusion_preparation/fusion_common.py`
- `scripts/fusion_preparation/generate_zeta_all_splits.py`
- `scripts/fusion_preparation/validate_zeta_all_splits.py`
- `scripts/fusion_preparation/create_fusion_dataset.py`
- `scripts/fusion_preparation/validate_fusion_dataset.py`
- `scripts/fusion_preparation/summarize_fusion_preparation.py`

## 实际执行命令

```text
python scripts/fusion_preparation/generate_zeta_all_splits.py --task super_class --batch-size 64
python scripts/fusion_preparation/generate_zeta_all_splits.py --task rhythm --batch-size 64
python scripts/fusion_preparation/generate_zeta_all_splits.py --task form --batch-size 64
python scripts/fusion_preparation/generate_zeta_all_splits.py --task sub_class_official22 --batch-size 64
python scripts/fusion_preparation/validate_zeta_all_splits.py
python scripts/fusion_preparation/create_fusion_dataset.py
python scripts/fusion_preparation/validate_fusion_dataset.py
python scripts/fusion_preparation/summarize_fusion_preparation.py
```

实际解释器为 `D:\programing files\Anaconda\envs\melp_fusion\python.exe`，所有 Hugging Face 调用均为离线模式。

## 未解决风险

- 官方 Expert-Reviewed observations 仍缺少 ISCA，因此完整 23 类 sub_class 继续保持 blocked；本次只提供严格命名的 22 类官方观察子集。
- 三个正式 test 为保持既有结果逐元素不变，score 直接复制；为补齐 ECG embedding 而重跑 encoder 时得到的一致性误差已记录在各任务 `run_config.json`，但重算 score 未写回。

## 下一阶段输入

- `super_class`：`D:\programing files\模型融合\fusion_preparation\fusion_datasets\super_class\fusion_data.h5`
- `rhythm`：`D:\programing files\模型融合\fusion_preparation\fusion_datasets\rhythm\fusion_data.h5`
- `form`：`D:\programing files\模型融合\fusion_preparation\fusion_datasets\form\fusion_data.h5`
- `sub_class_official22`：`D:\programing files\模型融合\fusion_preparation\fusion_datasets\sub_class_official22\fusion_data.h5`

静态观察文本与观察对顺序位于每个任务同目录的 `structured_observations.json`。训练前应继续严格使用 HDF5 中现成的 train/val/test，不得重新随机划分。
