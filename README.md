# 多组学融合的乳腺癌病理分型：三分支神经网络与传统模型对比

吉林大学人工智能学院《生物医学信息学课程设计》第 5 题（基因组＋转录组＋蛋白组疾病预测）。本项目围绕 **Problem → Data → Model → Benchmark → Biological interpretation** 五个核心环节，基于 TCGA-BRCA 同患者对齐三组学数据构建三分支拼接神经网络（约 39.2 万参数），并在严格防泄露的患者级 5×3 嵌套交叉验证协议下与单/双组学网络、门控融合网络及传统机器学习基线（逻辑回归、XGBoost）进行客观对比。

## 汇报与结果文件导航

- **完整实验报告（含统计检验、模态遮蔽与归因）：** [实验报告.md](results/deep_runs/course_refine_20261115_a/report_release/实验报告.md)
- **全部模型同协议对比表：** [comparison.csv](results/deep_runs/course_refine_20261115_a/report_release/comparison.csv)
- **实验图表：** [benchmark.png](results/deep_runs/course_refine_20261115_a/report_release/figures/benchmark.png) · [confusion.png](results/deep_runs/course_refine_20261115_a/report_release/figures/confusion.png) · [modality_masking.png](results/deep_runs/course_refine_20261115_a/report_release/figures/modality_masking.png) · [stability_and_gap.png](results/deep_runs/course_refine_20261115_a/report_release/figures/stability_and_gap.png)
- **项目文档：** [课程要求核对](docs/COURSE_REQUIREMENTS.md) · [数据来源与防泄露说明](docs/DATA_SOURCES.md) · [数据取舍记录](docs/DATA_DECISIONS.md)

## 仓库目录结构

```text
.
├── configs/                 # 实验协议与超参配置（冻结实验设置）
├── data/                    # 公开数据下载清单与 Reactome 2022 通路参考库（不含患者原始数据）
├── deliverables/            # 课程答辩最终版 PPT / PDF
├── docs/                    # 课程核对表、数据来源、取舍说明与上游数据许可
├── results/                 # 最终实验聚合报告、指标表与可视化图表（不含模型权重与患者级明细）
├── scripts/                 # Windows PowerShell 环境配置、测试与一键复现脚本
├── src/                     # 数据下载校验、防泄露预处理、三分支网络、归因与报告源码
├── tests/                   # 37 项防数据泄露、标签一致性与模型保存/重载单元测试
└── .github/workflows/       # GitHub Actions 自动化单元测试配置
```

## 研究设计与主要结果（628 例患者级 5×3 嵌套交叉验证）

- **数据与标签：** cBioPortal TCGA-BRCA PanCancer Atlas 同患者配对的体细胞非同义突变（14,390 基因）、mRNA 表达（20,512 基因）和 RPPA 蛋白丰度（198 抗体测量）；临床病理标签来自 ONCOTREE_CODE（511 例 IDC、117 例 ILC），不由输入表达矩阵计算生成。预先封存的 158 例留出集全程隔离。
- **训练折内防泄露预处理：** 仅在当前外层/内层训练患者上拟合特征筛选（mRNA ANOVA Top-1,024、高频非恒定突变最多 256 基因、缺失率合格 RPPA 独立保留）与 Z-score 标准化，并拼接二值观测掩码以区分缺失与真实零值。
- **模型结构：** 三路独立轻量编码器（输入 → 128 → 32）分别压缩异构组学表征，在 96 维空间直接拼接保留各分支通道，再经分类头（96 → 16 → 2）联合分类（共 391,890 个可训练参数）。
- **同协议对比结果（628 例外层 OOF 预测，神经网络取 3 个固定随机种子概率平均）：**

| 方法 | Macro-F1 | Balanced Accuracy | Accuracy | ILC Precision | ILC Recall | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RNA 单组学网络 | 0.8189 | 0.8284 | 0.8869 | 0.6825 | 0.7350 | 0.8979 |
| RNA＋蛋白双组学网络 | 0.8271 | 0.8379 | 0.8917 | 0.6929 | 0.7521 | 0.8921 |
| 原门控三组学网络（32 维加权和） | 0.8322 | 0.8488 | 0.8933 | 0.6894 | 0.7778 | 0.8954 |
| **三分支拼接网络（96 维主模型）** | **0.8424** | **0.8481** | **0.9029** | **0.7295** | **0.7607** | **0.9144** |
| 拼接＋模态遮蔽训练（20%） | 0.8424 | 0.8424 | 0.9045 | 0.7436 | 0.7436 | 0.9213 |
| 早期融合逻辑回归（同输入） | 0.8600 | 0.8648 | 0.9140 | 0.7603 | 0.7863 | 0.9367 |
| 后期融合逻辑回归（同输入） | 0.8717 | 0.8730 | 0.9220 | 0.7881 | 0.7949 | 0.9367 |
| 早期融合 XGBoost（同输入） | 0.8844 | 0.8755 | 0.9315 | 0.8364 | 0.7863 | 0.9578 |

- **抗缺失鲁棒性与生物学解释：**
  - **打破单模态塌缩**：固定模型隐藏最强模态 mRNA 时，原门控网络 Macro-F1 骤降至 0.4425，而三分支拼接网络仍维持在 0.7971（高出 +0.3546）；隐藏 RPPA 后拼接网络降至 0.8094，证实蛋白组真正参与联合决策。
  - **跨组学标志物互证**：主模型在全部 5 个外层折均稳定将 CDH1（mRNA/突变）、CDH1 / E-Cadherin（RPPA）及 CTNNB1 / beta-Catenin（RPPA）排在各组学前列，与浸润性小叶癌（ILC）经典的细胞黏附复合体失活机制一致。
  - **客观边界**：在 N=628 的高维小样本表格任务上，同输入 XGBoost（0.8844）仍显著强于深度网络，且当前结果属于单队列探索性研究，未宣称替代临床诊断。

## 从零完整复现指南

系统要求：Windows 10/11 + Python 3.11 + 支持 CUDA 的 NVIDIA GPU（PublicTests 仅需 CPU）。在仓库根目录打开 PowerShell：

```powershell
# 1. 自动创建 .venv-deep 并安装锁定依赖
.\scripts\reproduce_course_full.ps1 -Mode EnvOnly

# 2. 运行单元与 GPU 拟合/回放测试（纯 CPU 环境可改为 -Mode PublicTests）
.\scripts\reproduce_course_full.ps1 -Mode AllTests

# 3. 仅下载并校验匹配公开 TCGA-BRCA 三组学数据（约 104.6 MB，仅保存在本地忽略目录）
.\scripts\reproduce_course_full.ps1 -Mode PrepareData

# 4. 一键从零完整复现（准备数据 -> 训练参照与拼接模型 -> 回放生成报告 -> 运行全套测试）
.\scripts\reproduce_course_full.ps1 -Mode FullReproduce -RunPrefix course_repro_new
```

## 数据隐私与许可说明

- 本仓库仅包含源码、实验配置、公开参考通路库（Reactome 2022）及聚合统计结果，**不包含** TCGA 原始/处理后患者级矩阵、模型检查点（checkpoints/）及逐患者预测明细（private/）。
- 代码采用 [MIT License](LICENSE)；上游 TCGA 数据遵守 docs/UPSTREAM_DATA_LICENSE.txt 及 GDC 数据访问政策。
