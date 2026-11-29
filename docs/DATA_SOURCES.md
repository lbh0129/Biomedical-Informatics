# 数据来源、标签、许可证和泄漏风险

主数据：[cBioPortal DataHub / TCGA BRCA PanCancer Atlas](https://github.com/cBioPortal/datahub/tree/18763f8eee86d4886d7210068f745f1e509498ee/public/brca_tcga_pan_can_atlas_2018)。固定 commit 和每个 Git LFS 内容 SHA256 见 `data/cbioportal_manifest.json`。只有该版本满足本项目所有下载校验。

| 文件 | 用途 |
| --- | --- |
| data_mrna_seq_v2_rsem.txt | batch-normalized RSEM gene expression；不使用全队列 z-score |
| data_rppa.txt | RPPA log2 protein abundance；Composite.Element.REF 明确基因、抗体和位点 |
| data_mutations.txt | 公共 somatic MAF；选非同义 PASS/dot 调用，聚合基因 0/1 |
| data_clinical_sample.txt | PATIENT_ID、SAMPLE_ID、ONCOTREE_CODE、TUMOR_TYPE、Primary 状态 |
| data_clinical_patient.txt | 核对患者存在，PAM50/Subtype 等字段不作为输入或标签 |
| data_gene_panel_matrix.txt、cases_sequenced.txt | 确认 WXS 和 mutation profiling 覆盖；无调用不能用于未检测样本 |
| meta_*、LICENSE、README | 保存平台、来源、原始条款与版本信息 |

下载不需要受控数据凭据；某些大文件在 GitHub media 404，脚本按仓库 `.lfsconfig` 的公共官方 LFS 后端下载同一 SHA256 对象，不更换文件/版本。带签名的临时 URL 不写进可提交清单。

标签为临床病理 IDC/ILC；混合、NOS、其他类型与非原发样本均不纳入。优先相同 SAMPLE_ID，而不是仅截取患者条码混合不同肿瘤样本；再用 PATIENT_ID 防止患者重复跨划分。一位患者一个样本。保留纳入/排除审查文件，患者数据仅本地。

原始 mRNA 6 个重复基因行按标识独立均值合并。RNA log2(x+1) 无拟合参数。RPPA 缺失率约 3.44%，未在全数据中筛列或填补。新模型的缺失排除/填补/方差/ANOVA/标准化都在训练内拟合。 mutation 基因 schema 可包含只在测试中出现的列，但其训练方差为 0，因此进入特征选择前即剔除。

上游 RSEM 与 RPPA 含批次处理；不能用当前预处理矩阵独立重做。已避免使用供给的全队列 z-score 与监督预筛后的 MOGONET panel。WXS 提供的是检测标记，不能保证每个基因每个位点足够覆盖；mutation 0 不等于证明 wild type。病理可能使用 E-cadherin IHC，CDH1 与标签可能共享诊断信息轴；通过去 CDH1 消融检查依赖，不夸大临床意义。

DataHub 本研究 LICENSE 指向 Broad Institute GDAC TCGA Analysis Pipeline License，已完整复制到 `UPSTREAM_DATA_LICENSE.txt`。它不是本项目的 MIT 代码许可证。遵循 [GDC 数据访问政策](https://gdc.cancer.gov/access-data/data-access-policies) 的数据致谢与不尝试识别参与者要求。原始、处理数据和病例级结果不上传。

Reactome_2022 从 [Enrichr geneSetLibrary](https://maayanlab.cloud/Enrichr/geneSetLibrary?mode=text&libraryName=Reactome_2022) 获取，1,818 sets、778,913 bytes，冻结文件与 SHA256 位于 `data/reference`。它是 2022 注释快照，不能表述为最新数据库。Reactome 数据 [CC0](https://reactome.org/license)。

部分训练重要特征的 gene name 经 [MyGene.info human Entrez annotation](https://docs.mygene.info/en/latest/doc/annotation_service.html) 核实。只发送基因标识，不发送样本/患者/测量值。保留响应哈希；MyGene 汇集的底层源有各自条款，不给全部聚合数据宣称统一 MIT/CC0。

参考研究：[Ciriello et al., Cell 2015](https://pmc.ncbi.nlm.nih.gov/articles/PMC4603750/)。该论文也研究 TCGA，支持已知 CDH1/E-cadherin 生物学背景，但 **不是独立样本验证**，不能用论文的结果替代本项目数据。
