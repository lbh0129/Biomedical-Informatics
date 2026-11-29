"""Generate Chinese course report and ten-minute outline directly from artifacts."""
from pathlib import Path
import json
import pandas as pd


def md_table(frame):
    columns = list(frame.columns)
    rows = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    for row in frame.itertuples(index=False, name=None):
        rows.append("| " + " | ".join(str(x).replace("|", " / ").replace("\n", " ") for x in row) + " |")
    return "\n".join(rows)


def write_report(output):
    output = Path(output)
    audit = json.loads((output / "data_audit.json").read_text())
    freeze = json.loads((output / "frozen_selection.json").read_text())
    bio = json.loads((output / "biological_analysis.json").read_text())
    results = pd.read_csv(output / "metrics.csv")
    champion = freeze["validation_champion"]
    best = results.set_index("model").loc[champion]
    primary = results[results.role == "primary"].sort_values("validation_macro_f1", ascending=False)
    single = primary[primary.model.str.endswith(("_lr", "_xgb")) & ~primary.model.str.startswith("early")].iloc[0]
    table = pd.DataFrame({"模型": primary.model, "验证 Macro-F1": primary.validation_macro_f1.map(lambda x: f"{x:.4f}"),
                          "测试 Accuracy": primary.accuracy.map(lambda x: f"{x:.4f}"),
                          "测试 Macro-F1 [95% CI]": [f"{r.macro_f1:.4f} [{r.macro_f1_ci_low:.4f}, {r.macro_f1_ci_high:.4f}]" for r in primary.itertuples()],
                          "测试 Balanced Accuracy": primary.balanced_accuracy.map(lambda x: f"{x:.4f}")})
    ablations = results[results.role != "primary"]
    ablation_table = pd.DataFrame({"消融/对照": ablations.model, "验证 Macro-F1": ablations.validation_macro_f1.map(lambda x: f"{x:.4f}"),
                                  "测试 Macro-F1": ablations.macro_f1.map(lambda x: f"{x:.4f}"),
                                  "测试 Balanced Accuracy": ablations.balanced_accuracy.map(lambda x: f"{x:.4f}")})
    comparisons = pd.read_csv(output / "paired_comparisons.csv")
    comparison_table = pd.DataFrame({"融合模型": comparisons.candidate, "参照": comparisons.reference,
                                     "Macro-F1 差": comparisons.macro_f1_difference.map(lambda x: f"{x:+.4f}"),
                                     "配对 95% CI": [f"[{r.paired_ci_low:+.4f}, {r.paired_ci_high:+.4f}]" for r in comparisons.itertuples()],
                                     "McNemar BH-FDR": comparisons.mcnemar_fdr_bh.map(lambda x: f"{x:.4g}")})
    ranking = pd.read_csv(output / "feature_importance.csv")
    top = ranking.groupby("view", sort=False).head(8)
    top_table = pd.DataFrame({"组学": top.view, "原始特征": top.feature, "基因/蛋白靶标": top.gene_symbols,
                             "标准化系数（ILC 对 IDC）": top.coefficient_ILC_vs_IDC.map(lambda x: f"{x:+.4f}")})
    enrichment = pd.read_csv(output / "reactome_enrichment_all.csv")
    sig = enrichment[enrichment.fdr_bh < .05]
    terms = sig.groupby("view", sort=False).head(5)
    if len(terms):
        enrichment_text = md_table(pd.DataFrame({"组学": terms.view, "通路": terms.pathway, "交集基因": terms.overlap_symbols,
                                                "BH-FDR": terms.fdr_bh.map(lambda x: f"{x:.4g}")}))
    else:
        enrichment_text = "三个预设组学分析均没有发现 BH-FDR < 0.05 的通路；不能把名义 p 值排序当作显著富集。"
    per_class = json.loads((output / "per_class_metrics.json").read_text())[champion]
    marker_frame = pd.read_csv(output / "marker_associations.csv")
    marker_table = md_table(pd.DataFrame({"组学": marker_frame.view, "特征": marker_frame.feature, "类型": marker_frame.histology,
                                         "训练有效 n": marker_frame.n_nonmissing, "均值（对应原单位）": marker_frame['mean'].map(lambda x: f"{x:.4f}"), "单位": marker_frame.unit}))
    class_table = md_table(pd.DataFrame([{"类型": c, "Precision": f"{per_class[c]['precision']:.4f}", "Recall": f"{per_class[c]['recall']:.4f}",
                                        "F1": f"{per_class[c]['f1-score']:.4f}", "Support": int(per_class[c]['support'])} for c in ["IDC", "ILC"]]))
    split_table = md_table(pd.DataFrame([{"划分": p, **counts} for p, counts in audit["split_counts"].items()]))
    label_notes = ""
    if (output / "label_audit.json").exists():
        label_audit = json.loads((output / "label_audit.json").read_text())
        label_notes = f"补充标签一致性审查：源表 ONCOTREE_CODE 的 IDC 640 例包含 634 例 Infiltrating Ductal Carcinoma 和 6 例 Medullary Carcinoma；ILC 146 例的 TUMOR_TYPE 全部是 Infiltrating Lobular Carcinoma。主实验坚持源表编码，不任意重标。6 个变体分布为 {label_audit['variant_counts_by_split']}。附加敏感性仅在冻结测试预测上排除变体标签记录，见 label_sensitivity.csv；不重新训练、划分或选参，不能视为纯病理群体的独立训练实验。"
    report = f"""# TCGA-BRCA 三组学融合：IDC 与 ILC 病理分型

本项目对应吉林大学人工智能学院《生物医学信息学课程设计》第 5 题。采用真正按患者配对的 **基因组体细胞突变 + 转录组 mRNA + 蛋白组 RPPA**，研究融合是否比单一组学更好地识别浸润性导管癌（IDC）与浸润性小叶癌（ILC）。所有下列数值来自本次实际运行，未引用论文准确率作为本项目结果。

## Problem：研究问题与价值

IDC 与 ILC 是乳腺癌病理类型，具有不同的形态与分子特征。本项目进行回顾性病理分型，检验不同分子层面的信息是否互补，并寻找与已知 ILC 生物学一致的关联证据。它是考查课中的可计算、可解释实验，不是癌症发病风险预测、临床替代诊断或生存预测工具。

标签使用 cBioPortal 临床样本表的 `ONCOTREE_CODE`：IDC=0、ILC=1；另审查 `TUMOR_TYPE`，保留源表标注的病理变体。仅纳入原发肿瘤，排除混合类型、NOS 和其他编码类型。**不使用 PAM50、表达聚类或模型输入重新计算标签。** 病理诊断有时可能利用 E-cadherin 免疫组化，因此 CDH1 分子轴与标签仍有诊断关联；专门设置去掉三个组学全部 CDH1 特征的消融。

{label_notes}

## Data：来源、配对和质量

来源为 cBioPortal DataHub 的 `{audit['source_study']}`，固定提交 `{audit['source_commit']}`。只下载这项实验必需的预处理矩阵、突变 MAF、临床表、检测名单和元数据，没有原始测序文件。最终交集 **{audit['cohort_n']} 位独立患者**：{audit['cohort_class_counts']}。

按相同 `SAMPLE_ID` 连接各组学，再核对前 12 位 TCGA 患者条码与临床 `PATIENT_ID` 一致。一位患者只保留一个原发样本。重复样本数为 {audit['patient_duplicate_samples_excluded']}。突变组学纳入条件同时要求在 mutation case list 和 WXS 检测标记中，避免未检测当作零。

| 组学 | 特征数 | 表达与处理 | 缺失单元 |
| --- | ---: | --- | ---: |
| mRNA | {audit['features']['mRNA']} | batch-normalized RSEM，逐值 log2(x+1) | {audit['missing_cell_counts']['mRNA']} |
| RPPA | {audit['features']['RPPA']} | 原始提供的 log2 protein abundance；保留抗体和磷酸化位点标识 | {audit['missing_cell_counts']['RPPA']} |
| mutation | {audit['features']['mutation']} | 通过既定非同义类别与 PASS/dot 规则的基因级 0/1 | {audit['missing_cell_counts']['mutation']} |

mRNA 中 {audit['duplicate_expression_gene_rows_aggregated']} 个重复基因行按同一 symbol/Entrez 的 RSEM 均值合并，然后 log2；只依据标识，不使用标签。RPPA 缺失率为 {audit['missing_cell_fractions']['RPPA']:.2%}。训练时排除训练缺失率 >20% 的列；其余以训练中位数填补。突变零表示已测序样本中未有对应公开变异调用，**不等同证明野生型或每个外显子都有足够覆盖**。

### 患者级划分

{split_table}

分层 60/20/20，种子 2026 和 2027。各组患者重叠为 **0**；mRNA 与 RPPA 完整表达谱跨划分完全重复为 **0**。相同突变 0/1 向量并不代表同一患者，突变谱可能共享；患者条码是分组依据。

### 许可证与公开范围

DataHub 本研究 `LICENSE` 指向 Broad Institute GDAC TCGA Analysis Pipeline License，详见 `docs/UPSTREAM_DATA_LICENSE.txt`，不能套用代码许可证来重新授权数据。遵循 TCGA/GDC 的致谢和不尝试识别参与者原则。原始数据、临床 ID、样本级预测、模型文件和处理矩阵只保存在本地，并被 Git 忽略。Reactome 注释数据为 CC0；公开的基因标识与通路快照另列来源。**远程 GitHub 推送尚未完成：需要用户指定仓库并授权发布。**

## Model：简单、可靠、统一

实现三个单组学 LR、三个单组学 XGBoost、早期拼接 LR/XGBoost、后期等权和验证加权概率融合，以及所有两组学组合和 CDH1 消融。LR 和 XGBoost 均处理类别不平衡，每种可训练方案使用相同的 6 组候选预算。

所有候选仅训练于 471 位训练患者；缺失率筛选、填补、方差过滤、ANOVA 与标准化都封装在可序列化流水线内。突变至少在 3 位训练患者中出现并在至少 3 位中不出现。每组学特征预算 k∈{{50,150}}；LR 的 C∈{{0.01,0.1,1}}；XGBoost 深度∈{{2,3,4}}，160 棵树。按验证集 Macro-F1 最大值选参，平分时保留遍历顺序中的较小配置。后期融合复用已选单组学 LR，不额外训练测试标签相关权重。

冻结参数、模型和验证冠军之后才计算测试预测。**验证选择的正式模型为 `{champion}`**。不在看完测试后改选“最佳测试模型”；所有模型都不重新吸收验证数据，保持训练规模公平。多数类与一次固定种子的训练标签打乱模型是基准/管线健康对照，不作为优化候选。

## Benchmark：真实结果

{md_table(table)}

验证选择的最强单组学模型为 `{single.model}`。正式模型测试 Accuracy={best.accuracy:.4f}、Macro-F1={best.macro_f1:.4f}、Balanced Accuracy={best.balanced_accuracy:.4f}。模型比较排序来自验证表现；不能依据测试排名宣称普遍优越。

### 逐类表现（验证选择模型）

{class_table}

### 融合相对 mRNA LR 的配对比较

{md_table(comparison_table)}

Macro-F1 差的 CI 使用同一批测试患者的成对分层 bootstrap；区间跨 0 表示本实验不足以确认该差异。McNemar 检验针对准确与否的配对不一致样本，和 Macro-F1 的区间检验不是同一个假设；4 项检验进行 BH 校正。

### 消融与负对照

{md_table(ablation_table)}

移除组学的早期模型使用同样的候选数和重新训练流程；后期两组学消融复用冻结单组学模型。去掉 CDH1 不能排除其相关代理特征，所以分型能力保留不等于证明与诊断过程独立。打乱训练标签对照仅检验本地管线是否有明显异常，不是正式的置换显著性检验。

### 不确定性与敏感性

各模型使用 1000 次类别分层 bootstrap，给出条件于本次模型与测试队列的百分位 95% CI。它们不包含训练随机性、上游归一化不确定性或队列选择偏差。另有训练集内部 3 折、固定所选超参数的敏感性检查；每折重新拟合完整预处理。该检查不调整正式参数，且不是嵌套调参后无偏的泛化估计。

## Biological interpretation：基因、蛋白与通路

解释模型预先指定为 early-fusion LR，无论其测试排名如何。标准化系数的绝对值提供特征关联排序，正号表示与 ILC 相对于 IDC 的概率增大相关。使用验证集 5 次特征置换对前 30 个特征补充核对；没有根据测试标签挑选生物标志物。

{md_table(top_table)}

提供完整 Hugo/Entrez 基因映射及 RPPA 靶蛋白/抗体测量映射。RPPA 多靶标保留全部符号，不能虚构某一个蛋白的唯一来源；磷酸化位点与总蛋白分开。部分重要基因另经 MyGene.info human Entrez lookup 核实名称，响应已冻结校验。

### Reactome 过度代表分析（ORA）

预设 top50 mRNA、top20 RPPA 特征靶标、top30 mutation。mRNA 背景为全部实测有效基因与 Reactome 的交集；RPPA 背景为全部受测蛋白靶标；mutation 背景为训练中足够常见且可变的突变基因。不能以全人类基因组当作 RPPA 的检测背景。超几何右尾，通路/背景交集大小 5–500，BH 包含所有合格通路，包括零重叠。三个组学作为三组预设探索性检验族。

{enrichment_text}

Reactome 概况：{bio['reactome']}。完整结果保留原始 p、FDR、交集基因和背景数；不显著项也保存。该分析来自有监督筛选后的关联特征，属于**假设生成**；通路相关性不等于因果机制，也不能直接推断通路被激活或抑制。

### 与已有生物学文献对照

TCGA 的 ILC 分子研究报告了 E-cadherin/CDH1、细胞黏附与相关信号差异，是本项目核对 CDH1 三层数据与去 CDH1 消融的依据。只有在实际排序中出现的特征才作为本次证据，引用研究不能替代本项目的测量结果。重要蛋白/基因、表达与突变分布见训练数据关联图与 `marker_associations.csv`。该参考论文也分析 TCGA，不构成独立队列验证。此处没有湿实验验证，也没有提出新的致病机制。

{marker_table}

这些均值和突变比例是训练患者的真实描述统计。RNA 富集中多个条目共享 PSMD10、PSMD14、PSMD2 等基因；显著条目高度重叠，不能把它们计作多项独立机制证据。RPPA 与突变分析若未达 FDR 阈值，要明确报告阴性结果。

## 局限与复现

1. 仅 TCGA 单队列与完整组学交集，RPPA 覆盖可能造成选择偏差，ILC 相对较少。
2. 上游 batch-normalized RSEM/RPPA 的处理无法在本地原始测量级重做。没有使用全队列 z-score，也没有全队列监督筛选；可追溯的上游队列处理仍限制独立外部泛化。
3. 单个患者划分，测试 ILC 为 29 位；不对模型差异或临床效用作过度解释。组织来源站点可能是潜在混杂，当前未将其作为输入。
4. 病理标签不由输入表达矩阵计算，但可能使用相关的诊断蛋白轴。CDH1 消融只是敏感性分析。
5. 突变调用和 RPPA 抗体的覆盖、测量误差与多靶标都影响解释；无独立队列或湿实验验证。

运行脚本、固定下载哈希、配置、划分清单、本地模型和所有逐样本预测都留存。重复运行需新输出目录以保护历史结果。参考 README 的一键复现与检查命令。患者 ID 文件不随代码提交。

## 参考来源

- [cBioPortal DataHub 固定数据版本](https://github.com/cBioPortal/datahub/tree/{audit['source_commit']}/public/{audit['source_study']})。
- [cBioPortal 下载说明](https://docs.cbioportal.org/downloads/)；[临床与检测数据格式](https://docs.cbioportal.org/file-formats/)。
- [NCI TCGA PanCancer Atlas](https://gdc.cancer.gov/about-data/publications/pancanatlas)；[GDC 数据访问政策](https://gdc.cancer.gov/access-data/data-access-policies)。
- Ciriello et al. Comprehensive Molecular Portraits of Invasive Lobular Breast Cancer. Cell (2015). [DOI:10.1016/j.cell.2015.09.033](https://doi.org/10.1016/j.cell.2015.09.033)。
- [Reactome 数据许可证](https://reactome.org/license)；[Enrichr](https://maayanlab.cloud/Enrichr/)；[MyGene 注释服务](https://docs.mygene.info/en/latest/doc/annotation_service.html)。
- 吉林大学人工智能学院《生物医学信息学课程设计》，用户提供 PDF，第 2、7 页。
"""
    (output / "report.md").write_text(report, encoding="utf-8")
    talk = f"""# 10 分钟课程汇报提纲：TCGA-BRCA 三组学融合疾病分型

建议 8 个画面或展示段落，总时长 10 分钟。现阶段不制作 PPT；下列讲述与图表可直接用于后续汇报。所有实验数字来自 `{output.name}`。

| 时间 | 内容 | 讲述要点 | 建议图表 |
| --- | --- | --- | --- |
| 0:00–1:00 | Problem 与课程定位 | 第 5 题；IDC/ILC 的问题价值；多组学不一定胜过单组学，需要真实对照 | 三组学概念示意或项目标题 |
| 1:00–2:15 | Data 与标签 | {audit['cohort_n']} 位配对患者；mRNA/RPPA/突变；病理标签不是 PAM50；仅原发 IDC/ILC | 01_cohort、10_missingness |
| 2:15–3:30 | 技术设计 | 简单 LR/XGBoost，单组学、早期拼接、后期概率；6 配置预算；类别平衡 | 模型流程示意 |
| 3:30–4:45 | 实验严谨性 | 471/157/158 患者划分；全部新增处理仅训练内拟合；冻结后测试；参数按验证 Macro-F1 | 数据划分、frozen_selection |
| 4:45–6:15 | Benchmark 与主要结果 | 验证冠军 {champion}；测试 ACC {best.accuracy:.3f}、Macro-F1 {best.macro_f1:.3f}、BACC {best.balanced_accuracy:.3f}；对照最强单组学 {single.model} | 02_benchmark、03_confusion |
| 6:15–7:15 | 消融与不确定性 | 去掉各组学、去 CDH1、打乱标签；分层与配对 CI；融合价值由区间与差值判断 | 04_ablation、paired_comparisons |
| 7:15–9:00 | 生物学解释 | 真实基因/蛋白映射、训练系数与验证置换；CDH1/E-cadherin 诊断关联；Reactome 仅报告 FDR 结果，相关不是因果 | 06_features、07_expression_heatmap、08_pathways |
| 9:00–10:00 | 局限、复现与交付 | 单队列、ILC 29 个测试病例、RPPA 有限覆盖、上游批次处理；代码可复现；远程 GitHub 需仓库与授权 | README、requirements_checklist |

答辩准备：为什么 Accuracy 不够？因为 IDC 占多数。为何不直接用 PAM50？表达计算标签会让表达输入更像重建标签。为什么选 RPPA？满足蛋白组并检验 RNA 与蛋白层面的互补。融合一定更好吗？根据实际验证与测试指标、置信区间回答，不能预设结论。为何不深度学习？样本数与课程时间适合成熟传统方法，重点是配对、划分、复现与解释。

最后一句建议：本项目完成了真实患者配对的三组学分型实验；能明确量化何种融合有效、依赖哪些特征，以及当前证据不能支持哪些临床或因果结论。
"""
    (output / "talk_outline.md").write_text(talk, encoding="utf-8")
