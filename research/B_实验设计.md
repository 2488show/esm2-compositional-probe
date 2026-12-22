# B — 实验设计与方法论调研手册

**项目一句话**：用冻结的 ESM-2 embedding 训线性探针（逻辑回归），训练集只给"只有特征 A"和"只有特征 B"的蛋白，测试集给"同时有 A+B"的蛋白，看探针能否在组合体上认出 A（和 B），以此判断 PLM 表示里的规律是"可组合的"还是"记住的"。

**本文件的定位**：不是综述，是"每一步会踩什么坑 + 怎么提前堵住"的执行手册。每节末尾有「写进手册的规则」，是祈使句、可直接执行。

**引用纪律**：下文每条文献结论都附 URL 或 DOI，且都是本次实际抓取页面后写的。抓不到或页面没讲的，明确写「未查到」，不编造。注意少数 2026 年的预印本/会议页在本次检索中出现，引用时请自行二次核对其状态（预印本 vs 正式发表）。

---

## 0. 给执行者（人或 AI）的三条前置铁律

1. **测试集（A+B 组）在"最终评估"阶段之前，一次都不许被 `fit` 或被看见指标。** 任何"先看一眼效果"都算污染。
2. **任何字段名、层号、模型名、阈值，只能来自本文件或官方文档的原文**，不许凭印象写。本文件末尾附了已核实的 UniProt 字段名与 ESM-2 checkpoint 名。
3. **每一步产出一个带行数/样本数的日志**，下一步开头先校验行数。静默丢数据是本项目最大的隐形杀手。

---

## 1. 文献调研

### 1.1 线性探针与"哪一层信息最多"

| # | 文献 | 来源 | 对本项目的启示 |
|---|---|---|---|
| 1 | Joeres, Senatorov, Kolchina, Klakow, Kalinina. *Task- and dataset-specific information in protein language models* | arXiv:2608.12090 <https://arxiv.org/pdf/2608.12090> | **最关键的一篇。** 在 186 组线性探针实验里，最后一层只在约 21% 的情况下是最优层（k-NN 探针下约 16%）。整体蛋白级任务（我们就是这类）的性能通常在模型深度的 10%–90% 分位之间达峰，然后下降；而残基级任务才随深度单调上升。→ **不要默认用最后一层。** 该文还给了省钱做法：抽 15% 数据做层扫描，就足以找到达到最优性能 95% 的层。另外它直接点名 Meltome Atlas 的早期层优势来自"熔点与物种、氨基酸组成相关"——这正是我们第 3 节要防的混杂。 |
| 2 | Kumar & Jha. *Layer Probing Improves Kinase Functional Prediction with Protein Language Models* | arXiv:2512.00376 <https://arxiv.org/abs/2512.00376v1> | 在激酶功能预测上，ESM-2 的中后层（33 层里的第 20–33 层）优于最终层，无监督 ARI 高出 32%；作者认为早期层编码了最终层丢失的功能信号。→ 支持"扫层"而不是"取最后一层"。注意：摘要页没写用的是哪个尺寸、是否严格线性探针，引用时需看正文。 |
| 3 | Li, Amini, Yue, Yang, Lu. *Feature Reuse and Scaling: Understanding Transfer Learning with Protein Language Models* | ICML 2024, PMLR 235:27351–27375 <https://proceedings.mlr.press/v235/li24a.html>（预印本 doi:10.1101/2024.02.05.578959） | 370 组实验：几乎所有下游任务都比朴素序列表示好，但**多数任务的性能并不随预训练规模/时长提升**，而是依赖预训练早期学到的低层次特征。→ 直接给我们"为什么要跑多个尺寸"的论据，也预先回应审稿人"你为什么不用最大模型"：更大不一定更好，而且这本身是一个可报告的发现。 |
| 4 | Krishnan, Sarkar, Eddy. *Evaluating out of distribution generalization of protein language models* | ICML 2026 workshop spotlight <https://icml.cc/virtual/2026/70726> | 构造了跨集无可检测同源的 split，只改变"预训练数据与测试集的重叠度"：重叠越多，测试集上的结构域注释敏感度显著越高，**但训练 loss、验证困惑度、验证集下游性能几乎不变**。→ 对我们是双重警告：(a) 预训练语料的重叠会抬高分数且验证集看不出来；(b) 因此必须报告测试蛋白与 UniRef 的关系（至少报告它们是否在 UniRef50 里），否则"学到规律"的结论站不住。 |
| 5 | Detlefsen, Hauberg, Boomsma. *Learning meaningful representations of protein sequences* | Nat Commun 13:1914 (2022), doi:10.1038/s41467-022-29443-w <https://pmc.ncbi.nlm.nih.gov/articles/PMC8993921> | "有意义"取决于用途，没有普适最优表示；微调方式、局部特征如何聚合成全局特征、预处理、架构、超参都会改变结论；重建精度不能预测下游表现；在欧氏平面上画 latent 空间**可能严重误导**。→ 我们的结论必须写成"在这套 pooling/层/探针设定下"，并且 **t-SNE/UMAP 图只能当插图，不能当证据**。 |
| 6 | Hewitt & Liang. *Designing and Interpreting Probes with Control Tasks* | arXiv:1909.03368 <https://arxiv.org/pdf/1909.03368.pdf> | NLP 侧的探针方法论奠基文。提出 **control task**（把标签随机指派给词型，只有靠记忆才能学会）与 **selectivity = 真任务准确率 − control 任务准确率**。结论：线性/双线性探针最具选择性，MLP 多那点准确率但选择性下降；比较不同层时要看 selectivity 而不只看准确率。→ 我们用逻辑回归是对的；并且"打乱标签基线"应该被当成 control task 来设计和报告（见第 4 节）。 |
| 7 | Belinkov. *Probing Classifiers: Promises, Shortcomings, and Advances* | arXiv:2102.12452 <https://arxiv.org/abs/2102.12452> | 摘要页只说"综述了探针分类器框架的承诺、缺陷与进展"，**具体缺陷清单本次未从摘要页抓到**（需读全文 PDF）。先占位，写作时必引，作为"线性探针能否代表'学到'"这一质疑的标准参考。 |

### 1.2 平均池化 vs `<cls>`/BOS

| # | 文献 | 来源 | 启示 |
|---|---|---|---|
| 8 | **ESM 官方 README** | <https://github.com/facebookresearch/esm> | `esm-extract` 的 `--include` 可取 `mean / per_tok / bos / contacts`；README 对 `bos` 明确注明 **"Don't use with the pre-trained models"**，理由是预训练时 BOS token 没有受监督。→ **本项目默认用 mean pooling（对真实残基取平均），`<cls>`/BOS 只能作为附加的敏感性分析，并在文中注明官方不推荐。** 另注意：token 0 是 BOS，手写平均时第一个残基是 token 1，别把 BOS 和 EOS 算进平均。 |
| 9 | Tartici, Nayar, Altman. *Pool PaRTI* | Bioinformatics 41(6):btaf330 (2025), doi:10.1093/bioinformatics/btaf330 <https://pmc.ncbi.nlm.nih.gov/articles/PMC12203179/> | 对 ESM2-650M 同时比了 CLS / mean / max / sum。蛋白级任务上 mean 多数指标优于 CLS：EC level-1 检索 P@10% mean 0.420 vs CLS 0.373；PPI 准确率 0.642 vs 0.627、MCC 0.285 vs 0.260；亚细胞定位 MCC 0.306 vs 0.256、AUPRC 0.415 vs 0.330。只有 SCOP level-2 的 P@10% 是 CLS 略高（0.496 vs 0.474）。→ 经验上也支持 mean 作为默认。 |
| 10 | NaderiAlizadeh & Singh. *Aggregating residue-level protein language model embeddings with optimal transport* | Bioinform Adv, doi:10.1093/bioadv/vbaf060 <https://pmc.ncbi.nlm.nih.gov/articles/PMC11961220/> | 提出 sliced-Wasserstein 池化，在 DTI、亚细胞定位、EC 上一致优于平均池化；**增益在小模型和长序列上最大**，小 PLM + SWE 可追平大 PLM + mean。用的是 ESM-2 的 8M/35M/150M/650M/3B 五档，5 个随机种子。→ 两点：(a) "平均池化不是最优"是已知事实，我们要在局限里承认；(b) 它的"长序列上平均池化更吃亏"提示 **序列长度会通过 pooling 这个环节影响探针**——是第 3 节长度混杂的机制之一。 |

### 1.3 ESM-2 尺寸差异

- 官方 checkpoint 与规格（<https://github.com/facebookresearch/esm>）：`esm2_t6_8M_UR50D`（6 层/320 维）、`esm2_t12_35M_UR50D`（12/480）、`esm2_t30_150M_UR50D`（30/640）、`esm2_t33_650M_UR50D`（33/1280）、`esm2_t36_3B_UR50D`（36/2560）、`esm2_t48_15B_UR50D`（48/5120）。
- 尺寸与下游性能的关系：见上文 #3（多数任务不随规模提升）与 #10（小模型更依赖池化方式）。**未查到**专门针对"ESM-2 尺寸 × 线性探针 × 组合泛化"的论文——这正是本项目的空白点，可以在 introduction 里这样写。

### 1.4 组合泛化（compositional generalization）的评估范式

| # | 文献 | 来源 | 启示 |
|---|---|---|---|
| 11 | Sinha, Premsri, Kordjamshidi. *A Survey on Compositional Learning of AI Models* | arXiv:2406.08787 <https://arxiv.org/html/2406.08787v2> | 沿用 Hupkes et al. (2020) 的五个维度：systematicity、productivity、substitutivity、localism、overgeneralization。**我们的实验正是 systematicity**（"红"和"车"分别学过，要求处理"红车"）。该综述还点名 Dziri et al. (2023)：transformer 常靠记忆子图模式而非真组合来解题；Sainz et al. (2023)：数据污染使"组合推理"与"记忆"难以分离。→ 写作时应把我们的设定明确定位成 systematicity split，并引用"记忆而非组合"的既有发现作为动机。 |
| 12 | Keysers et al. (2020), CFQ 的 **maximum compound divergence** 划分思想（经 #11 转述） | 同上 | 原则：**让 train/test 的"原子"分布尽量一致，只让"组合"分布不同**。→ 对我们是可直接执行的设计准则：A+B 测试集里 A 的出现方式（结构域家族、长度、物种）应尽量与训练集里"只有 A"那组匹配，差别只在"多了 B"。这就是第 3 节残差化/匹配的理论依据。 |
| 13 | Bashar & Rahman. *Disentangling Protein Family Signals in Protein Language Models: Composition or Motifs?* | NeurIPS 2025 workshop <https://neurips.cc/virtual/2025/130747> | 用"保持氨基酸组成的打乱序列"作对照，发现**打乱序列常常和真序列一样好甚至更好**（ProtXLNet、ProtBERT 的中层峰值被打乱序列复现），说明家族级可分性很大程度由氨基酸组成解释。→ **必须加这个基线**：composition-preserving shuffle。这是本项目最便宜、最有说服力的对照之一。 |
| 14 | 蛋白领域专门的 compositional generalization 探针研究 | — | **未查到**。检索到的最近似工作是 #4（OOD 泛化）和 #13（组成 vs motif）。这是本项目的新意来源，但也意味着**没有现成范式可抄，必须自己把定义写死在预注册里**。 |

### 1.5 同源泄漏（homology leakage）

| # | 文献 | 来源 | 启示 |
|---|---|---|---|
| 15 | Kapoor & Narayanan. *Leakage and the reproducibility crisis in machine-learning-based science* | Patterns 4(9):100804 (2023), doi:10.1016/j.patter.2023.100804 <https://pmc.ncbi.nlm.nih.gov/articles/PMC10499856> | 泄漏分类法：L1 训练/测试未干净分离（L1.1 无测试集、L1.2 在全量数据上做预处理如插补/重采样、L1.3 在全量数据上做特征选择、L1.4 重复记录两边都有）；L2 非法特征（结局的代理）；L3 测试集不来自科学上关心的分布（L3.1 时间泄漏、L3.2 训练测试间非独立如同一病人两边都有、L3.3 测试集抽样偏差如剔除边缘样本）。并提出 21 问的 **model info sheet** 作为"无泄漏"举证清单，建议作为补充材料发表。→ **直接照抄这个清单做我们的自查表**。我们的同源泄漏属于 L3.2；"标准化/PCA 在全量数据上做"属于 L1.2，是 AI 最容易犯的那一条。 |
| 16 | Teufel, Gíslason, Almagro Armenteros, Johansen, Winther, Nielsen. *GraphPart: homology partitioning for biological sequence analysis* | NAR Genom Bioinform 5(4):lqad088 (2023), doi:10.1093/nargab/lqad088 <https://pmc.ncbi.nlm.nih.gov/articles/PMC10578201/> | 把同源序列强制留在同一分区，同时**尽量不丢样本**（不像传统做法那样直接删同源序列）。默认用 EMBOSS `needleall` 的全局 Needleman–Wunsch 穷举比对，也支持更快的 MMseqs2。阈值由用户设：其基准里 DNA/RNA 用 80%，多数蛋白数据集用 **30%**，NetSurfP 用 25%；作者提醒**阈值太低时 GraphPart 可能失败**。→ 工具与阈值的首选方案。我们按 30% 划分簇，并把"簇"作为统计单位（第 4 节）。 |
| 17 | Thumuluri, Almagro Armenteros, Johansen, Nielsen, Winther. *DeepLoc 2.0* | NAR 50(W1):W228–W234 (2022), doi:10.1093/nar/gkac278 <https://pmc.ncbi.nlm.nih.gov/articles/PMC9252801> | SwissProt 交叉验证集用 homology-based partitioning 划分；独立测试集（Human Protein Atlas）与 SwissProt 集**任意序列的全局一致性都不超过 30%**。多标签定位：10 类各自一个概率头、weighted focal loss 按标签平均、每个标签的判定阈值用训练集上最大化 MCC 来定。→ (a) 30% 是本领域公认门槛的又一例证；(b) **多标签方案的现成做法**（每标签独立阈值、按 MCC 定阈值）可直接搬到第 2 节的方案 C。 |
| 18 | *Revealing Data Leakage in Protein Interaction Benchmarks* | arXiv:2404.10457 <https://arxiv.org/html/2404.10457v1> | 常用划分泄漏率惊人：按 PPI 标识符划分约 86% 的测试交互在训练集里有结构近重复，按 PDB code 约 65%，按时间约 61%；**即使按序列簇划分仍有约 30%（MMseqs2，30% 一致性）或 37%（Linclust）**。→ 关键警告：**30% 序列一致性聚类不是零泄漏的保证**。我们必须额外报告测试蛋白与训练蛋白的最近邻一致性分布，而不是只说"我们按 30% 划分了"。 |
| 19 | Dallago et al. *FLIP: Benchmark tasks in fitness landscape inference for proteins* | bioRxiv 2021.11.09.467890 <https://www.biorxiv.org/content/10.1101/2021.11.09.467890v1.full.pdf> | 明确主张不用随机划分：蛋白序列通过演化历史相关、不是独立抽样，随机划分测的是"生物学家不关心的那种泛化"，且在 GB1 和 AAV 上随机抽样会抬高结果。设计了 1-vs-rest / 2-vs-rest / 3-vs-rest / low-vs-high 等 split，并把随机 split 单独列为"乐观对照"。基线含 BLOSUM62、mut-mean、ridge、CNN、未训练 ESM embedding。→ **"把随机划分作为乐观上界单独报告"这个做法值得照抄**：我们可以同时报告 random split 和 cluster split，差值本身就是泄漏量的度量。注意：抓到的页面没列作者与 DOI，引用前请核对。 |
| 20 | Khan. *SafeBench-Seq* | arXiv:2512.17527 <https://arxiv.org/html/2512.17527> | 用 CD-HIT v4.8.1 在 **≤40%** 一致性聚类并整簇留出。随机划分 → 簇划分的 AUROC：随机森林 0.953→0.919，逻辑回归 0.901→0.871，线性 SVM 0.898→0.865；TPR@1%FPR 随机森林从 0.267 掉到 0.121。→ 两点：(a) 40% 也是在用的阈值，30%/40% 都可辩护，**但必须预注册选哪个**；(b) 低 FPR 区的指标比 AUROC 掉得狠得多——如果我们关心"高精度下能否认出 A"，要同时报 AUPRC 或 TPR@固定 FPR。注意该文正文说掉 4–8 个点而表里只掉约 3 个点，**以表为准**，这也提醒我们别让自己的正文和表打架。 |

### 写进手册的规则（第 1 节）

1. 用 `mean` pooling 作为主设定；**不要**用 `bos`/`<cls>` 作为主设定，官方 README 明确不推荐。若报告 CLS，仅作敏感性分析并在文中注明此点。
2. 手写池化时，排除 BOS（token 0）与 EOS、并按 attention mask 排除 padding；对每条序列断言 `pooled.shape == (hidden_dim,)` 且参与平均的 token 数 == 真实序列长度。
3. 不要默认用最后一层。预注册一个**层扫描**：对 ESM2-650M 扫 {0, 1/4, 1/2, 3/4, 最后} 共 5 个层位；层的选择**只允许在训练/验证集上做**。
4. 主模型固定 `esm2_t33_650M_UR50D`；稳健性再跑 `esm2_t12_35M_UR50D` 与 `esm2_t30_150M_UR50D`（小模型跑得起，且文献说更大不一定更好）。
5. 用 GraphPart（`needleall` 或 MMseqs2 后端）在 **30%** 序列一致性下做同源分区；写死阈值，不事后改。
6. 除簇划分外，**额外报告**每条测试序列对训练集的最高序列一致性的分布（直方图 + 中位数 + 90 分位），因为 30% 聚类仍可能残留约 30% 泄漏。
7. 同时报告 random split 的结果，并明确标注为"乐观上界/泄漏量估计"，不作为主结论。
8. 把 Kapoor & Narayanan 的泄漏清单做成 `leakage_checklist.md`，每次最终评估前逐条打勾，随论文作为补充材料。
9. 在 introduction 里把本实验定位为 systematicity 型组合泛化测试，并引用"transformer 靠记忆子图模式"的既有发现作为动机。

---

## 2. 评估设计：训练"A vs B"≠ 训练"A vs 非A"

### 2.1 问题的本质（先用大白话）

你手上只有两堆蛋白：只有 A 的、只有 B 的。你给前者打 1、后者打 0，训一个逻辑回归。它学会的那条分界线，是"把这两堆分开"的线，**不是"有没有 A"的线**。

差在哪？举个极端例子：如果"只有 A"的蛋白恰好都很长、"只有 B"的都很短，那模型完全可以只学"长度"，照样 100% 分开。这时你拿一个 A+B 的蛋白去问它"有 A 吗"，它回答的其实是"你长不长"。

更隐蔽的一层：在"A vs B"这个训练分布里，**"非A" 恒等于 "B"**。模型没有任何机会学到"A 的存在"与"B 的存在"是两件可以各自为真的事。所以它完全可能学成一个**单一的 A↔B 轴**：A 端 vs B 端。A+B 的蛋白在这个轴上会落在中间——于是它既不像 A 也不像 B，分数接近 0.5。**这个结果不能解释成"没学到可组合的规律"，它也可以仅仅是"训练分布里从来没有同时为真的情形"这个设计缺陷的产物。** 这是本项目最致命的可证伪性问题。

### 2.2 四个候选方案（预注册时选一个为主，其余为附属）

#### 方案 A：四象限设计（强烈推荐作为主方案）

把蛋白分成四组：**A-only、B-only、A+B、Neither**（两个都没有）。
- 训练集：A-only、B-only、**Neither**（三组）。
- A 探针：正例 = A-only，负例 = Neither。
- B 探针：正例 = B-only，负例 = Neither。
- 测试：在 A+B 组上，看 A 探针与 B 探针**各自**是否判为正。

**优点**：A 探针学的真的是"A vs 非A"，不再混淆成"A vs B"；两个探针独立训练，不存在单一 A↔B 轴的退化；A+B 组完全没进训练，是干净的组合泛化测试。
**缺点 / 陷阱**：
- Neither 组最难构造。"两个都没有"的蛋白集合在序列空间里可能与前两组分布完全不同（比如都是短的、无注释的、来自冷门物种），这会把"A vs Neither"变成"有注释 vs 无注释"。**必须对 Neither 组做长度/物种/长度匹配**（见第 3 节）。
- 需要约定"没有 A"的证据标准。InterPro/Pfam 的无注释不等于确实没有该结构域（注释不完整问题）。预注释里必须写清楚："A 缺失"定义为 InterPro 匹配集中不含 A 对应条目，并承认这是 open-world 假设下的近似。

#### 方案 B：两个独立的一对多探针，不要 Neither（退而求其次）

- A 探针：正例 = A-only，负例 = B-only。
- B 探针：正例 = B-only，负例 = A-only。
- 测试：A+B 组上两个探针都应为正。

注意 **在二分类逻辑回归下这两个探针是同一个模型的镜像**（权重符号相反），所以"两个都为正"在数学上不可能同时成立——A+B 样本的 A 探针分数 p 和 B 探针分数就是 1−p。**这个方案在严格二分类下是空的，除非给两个探针不同的负例集。** 如果只有两组数据而不想造 Neither，唯一可辩护的读法是：报告 A+B 组的分数分布，并检验其是否**显著偏向 A 端或 B 端**，而不是检验"能否认出 A"。
**结论：方案 B 不要作为主方案。** 把它列在这里，是因为它看起来最自然、最容易被 AI 或合作者默认实现，必须明确否掉。

#### 方案 C：多标签（两个 sigmoid 头 / 两个独立二分类器，带 Neither）

把 A、B 当两个独立标签，每个蛋白是一个二维 0/1 向量。训练集含 A-only(1,0)、B-only(0,1)、Neither(0,0)；测试 A+B 应预测 (1,1)。
实现上就是方案 A 的两个探针，但框架上更自然，也便于用 DeepLoc 2.0 的现成做法：**每个标签独立概率头，每个标签的判定阈值由训练集上最大化 MCC 决定**（doi:10.1093/nar/gkac278）。
**陷阱 — 标签相关性**：在训练分布里，A=1 和 B=1 **互斥**（因为没有 A+B 样本）。也就是说训练集中两个标签的相关系数是强负相关，而测试集中是 (1,1)。这是一个教科书式的 **label dependence shift**。两个标签各自独立训练的二分类器不会直接继承这个相关性（它们不共享参数），但只要特征本身编码了"互斥性"（比如 embedding 空间里 A 方向和 B 方向近似反向），互斥性就通过特征偷渡进来。
→ **必须诊断**：计算 A 探针权重向量 w_A 与 B 探针权重向量 w_B 的余弦相似度。若 cos(w_A, w_B) ≈ −1，说明两个探针学的就是同一个轴的两端，A+B 必然落中间，结果不可解释。**这个诊断量应该预注册为"设计失效的判据"。**

#### 方案 D：留一组合（leave-one-combination-out，作为推广）

如果有多于两个特征（A、B、C…），则对每一对 (X,Y) 做一次方案 A，报告跨多个特征对的分布。
**优点**：单一特征对的结论极易被审稿人指为"挑出来的"（第 7 节），多对能大幅加强。
**缺点**：工作量 × N；且不同对的样本量差异大，需要按对报告而不是合并平均。
→ 建议：主结果用 1 对做到位，稳健性至少补 **2–3 对**（见第 6 节阶段 2）。

### 2.3 分布偏移的清单（A+B 组天然不同于训练组）

A+B 的蛋白几乎必然：**更长**（两个结构域而非一个）、**结构域架构更复杂**、**物种分布不同**（多结构域蛋白在真核里更常见）、**可能注释更完整**（研究得更多的蛋白更可能被标两个域）。这些都不是"组合规律"，但都会改变探针分数。第 3 节逐一给对策。

### 写进手册的规则（第 2 节）

10. 主方案用**方案 A（四象限）**：训练用 A-only / B-only / Neither，测试用 A+B；A 探针与 B 探针分别训练，负例都是 Neither。
11. **禁止**把 "A-only vs B-only" 的二分类器直接拿去评 A+B 并宣称"测的是能否认出 A"。若要报告该分析，只能表述为"A+B 落在 A↔B 轴上的位置"。
12. 预注册 `cos(w_A, w_B)` 作为**设计失效判据**：若 |cos| > 0.8（阈值在预注册里写死），则声明本设计无法区分"组合"与"单轴"，结果列为无结论。
13. 每个探针的判定阈值在**训练集**上按最大化 MCC 确定（DeepLoc 2.0 做法），确定后冻结；测试集只套用，不再调。
14. 在预注册里明文定义"不含 A"：InterPro 匹配集中不含指定条目，并声明这是 open-world 近似、可能有漏注释。
15. 主报告指标用 AUROC **与** AUPRC 两者；另报 TPR@1%FPR（低 FPR 区对划分方式最敏感）。
16. 稳健性阶段至少再做 2–3 个特征对，按对分别报告，不合并求平均。

---

## 3. 混杂因素与基线

### 3.1 混杂怎么进来的

| 混杂 | 它怎么制造虚假分数 | 已有证据 |
|---|---|---|
| **序列长度** | A+B 必然比 A-only 长；长度本身就被 embedding 编码（平均池化下，长序列的平均会被"稀释"，所以长度直接改变 embedding 的范数与方向）。且平均池化在长序列上表现更差，增益空间最大 → 长度通过池化环节进入。 | doi:10.1093/bioadv/vbaf060 <https://pmc.ncbi.nlm.nih.gov/articles/PMC11961220/> |
| **氨基酸组成** | 家族级可分性很大程度由组成解释——保持组成的打乱序列常常和真序列一样好。若 A-only 与 B-only 的组成不同，探针可以只学组成。 | NeurIPS 2025 workshop <https://neurips.cc/virtual/2025/130747> |
| **物种 / 分类学** | ESM-2 的伪似然有明显物种偏好：真核里动物最高、动物里哺乳最高；ESM2-15B 在物种第 25 与第 75 百分位之间有约 220 Elo 的差距。多结构域蛋白在真核里更常见 → A+B 组的物种分布系统性偏移。 | bioRxiv 2024.03.07.584001 <https://www.biorxiv.org/content/10.1101/2024.03.07.584001.full.pdf>（注：该文研究的是 likelihood，不是 embedding；作者把"embedding 是否有同样偏差"列为 future work——所以我们只能把它当机制假设，不能当已证事实） |
| **亚细胞定位** | 定位与氨基酸组成、信号肽、跨膜段强相关，而这些又与结构域组合相关；定位本身可从 ESM embedding 高准确预测。 | doi:10.1093/nar/gkac278 <https://pmc.ncbi.nlm.nih.gov/articles/PMC9252801> |
| **预训练语料重叠** | 测试蛋白若在预训练数据里见得多，下游敏感度显著更高，而验证集指标看不出来。 | ICML 2026 workshop <https://icml.cc/virtual/2026/70726> |
| **注释偏差** | 被标注两个结构域的蛋白是"研究得多"的蛋白，天然更保守、更接近模式生物。 | 未查到专门文献；作为假设声明。 |

### 3.2 基线阶梯（每个都必须跑，每个都有明确的解释）

按"信息量从零到满"排列。所有基线用**完全相同的 split、相同的交叉验证、相同的逻辑回归超参搜索范围**。

| 基线 | 特征 | 怎么解释 |
|---|---|---|
| **B0 多数类 / 随机** | 无 | AUROC 的理论 0.5 线。用来发现"分数算错了"这种低级 bug（比如 0.5 以下说明标签接反了）。 |
| **B1 仅长度** | `[len, log len]` | **如果 B1 的 AUROC 接近主模型，整个结论作废。** 这是最便宜也最致命的检查。 |
| **B2 氨基酸组成** | 20 维频率（+ 可选二肽频率 400 维） | 对应 #13 的组成假说。若 B2 ≈ 主模型，则"ESM-2 学到了可组合规律"降级为"组成就够了"。 |
| **B3 组成保持打乱 + ESM-2** | 把每条序列的残基随机打乱后再过 ESM-2、再 mean pool | 比 B2 更强：保留组成、销毁顺序与 motif，但仍走完整 PLM 管线。主模型减 B3 = **顺序/motif 的净贡献**。这是本项目最有说服力的单个对照。 |
| **B4 one-hot / k-mer** | 固定长度的 one-hot 不现实；用 3-mer 频率（8000 维，稀疏）或 BLOSUM62 编码后的聚合 | 代表"无预训练的序列特征"。FLIP 用 BLOSUM62 与 mut-mean 做 parameter-free 基线可参照（<https://www.biorxiv.org/content/10.1101/2021.11.09.467890v1.full.pdf>）。 |
| **B5 随机初始化的 ESM-2** | 同架构、同 pooling，但权重随机（不加载 checkpoint） | 分离"预训练学到的"与"架构 + 高维投影本身带来的"。FLIP 里的"untrained ESM embeddings"就是这个角色。**注意**：随机初始化的高维非线性投影本身就能带来可观的线性可分性（随机特征效应），所以 B5 常常比直觉高，**不要因为 B5 > 0.5 就恐慌**，要看主模型 − B5 的差。 |
| **B6 打乱标签** | 真特征 + 打乱的 y | 见第 4 节。它测的是"整条管线有没有泄漏/过拟合"，不是"特征有没有信息"。 |
| **B7 混杂变量直接当特征** | `[len, 20 维组成, 物种 one-hot（或域：真核/细菌/古菌/病毒）, 亚细胞定位 one-hot]` | "只用已知混杂能走多远"。这是审稿人最会问的那条线。 |

### 3.3 残差化与匹配（三种做法，建议同时用前两种）

1. **匹配采样（首选，最易解释）**：构造 Neither 组与 A-only/B-only 组时，按长度分箱（如按十分位）+ 分类学域 + （可选）亚细胞定位做 **1:1 或 1:k 匹配抽样**，使四组在这些变量上的边际分布接近。报告匹配前后的标准化均值差（SMD），目标 |SMD| < 0.1。这正是 #12 的 "minimize atom divergence, maximize compound divergence" 原则的落地。
2. **协变量调整（在探针里做）**：把混杂作为额外特征加入**所有**模型，比较"ESM + 混杂" vs "仅混杂"。增量 AUROC 就是 embedding 的净贡献。比"先回归掉再训"更不容易出错，也更好解释。
3. **残差化 embedding（谨慎使用）**：对每一维 embedding 回归掉长度/组成（只在训练集上拟合回归，再 `transform` 到测试集），用残差训探针。
   **陷阱**：(a) 回归器必须只在训练集上 fit——这是 Kapoor & Narayanan 的 L1.2（在全量数据上做预处理）最常见的形式；(b) 残差化会连带抹掉与长度真实相关的生物信号，可能让主模型掉分却**不是**因为它原来只会看长度；所以残差化结果只能作为**下界**报告，不能替代主结果。

### 写进手册的规则（第 3 节）

17. B0–B7 **全部**跑，缺一不可，且与主模型共用同一 split 文件、同一 CV 折、同一超参网格。
18. 结果表里主模型必须与 **B1（长度）、B2（组成）、B3（打乱+ESM）、B5（随机初始化 ESM）** 并排呈现，不许只放主模型。
19. 预注册**结论失效条件**：若主模型 AUROC − B1 < 0.05 或 主模型 − B2 < 0.05（阈值写死），宣布无法区分，不报告正面结论。
20. 任何 scaler / PCA / 残差化回归器，**只能 `fit` 在训练折上**，再 `transform` 到验证与测试。代码里用 `sklearn.pipeline.Pipeline` 包起来，禁止手写"先全量标准化再划分"。
21. Neither 组按长度十分位 + 分类学域匹配抽样；报告匹配前后四组的长度中位数、20 维组成的前几主成分、物种域比例，以及 SMD 表。
22. 报告测试蛋白是否出现在 UniRef50（或至少报告其 UniRef50 簇是否与训练集共享），以回应预训练重叠问题。
23. 物种混杂只按**分类学域**（真核/细菌/古菌/病毒）编码，不要按物种 one-hot——后者维度爆炸且等价于记忆。若要更细，用门（phylum）级别。

---

## 4. 统计

### 4.1 Bootstrap：按蛋白还是按簇？

**按簇。** 理由：同源序列不独立，簇内样本近似重复，按蛋白重采样会把"有效样本量"虚报为实际蛋白数，置信区间会窄得离谱。这是标准的聚类数据问题（scikit-learn 文档对分组划分给的理由也是同一个：生成过程产出成组的依赖样本，i.i.d. 假设不成立，<https://scikit-learn.org/stable/modules/cross_validation.html>）。

做法（cluster bootstrap）：
1. 用 GraphPart/MMseqs2 在 30% 一致性下得到簇标签（与划分用同一套）。
2. 每次重采样：从测试集的**簇列表**里有放回抽 N_cluster 个簇，把抽中簇的全部成员拼成一个重采样测试集。
3. 在该重采样集上算 AUROC/AUPRC，重复 2000 次（B ≥ 2000），取 2.5/97.5 分位作为 95% CI（percentile bootstrap）。
4. 同时报告按蛋白重采样的 CI 作为对照——**两者的宽度差本身就是"有效样本量被高估了多少"的量化**，审稿人会喜欢这个。

**注意**：抓到的聚类稳健推断文献（arXiv:2205.03285 *Cluster-Robust Inference: A Guide to Empirical Practice*，<https://arxiv.org/pdf/2205.03285>）是计量经济学视角，本次未逐条核读其对 bootstrap 变体（pairs cluster vs wild cluster）的具体建议；若要在论文里引用方法学依据，请核读后再引。**"cluster bootstrap 在小簇数（<30）时 CI 偏窄"是常见警告，但本次未查到可直接引用的原始出处，标为未查到。**

### 4.2 成对比较（主模型 vs 基线）

用**配对**检验，不要把两个独立 CI 是否重叠当作检验。
- 做法：在同一轮 bootstrap 重采样里**同时**算主模型和基线的指标，记录差值 Δ_b = AUROC_main,b − AUROC_base,b；用 Δ 的 2.5/97.5 分位作为差值的 95% CI，看是否含 0。这叫 paired cluster bootstrap，同时解决了"配对"和"聚类"两个问题。
- 替代：DeLong 检验用于两条配对 ROC 曲线的 AUC 比较（pROC 默认用 DeLong 方差，<https://search.r-project.org/CRAN/refmans/pROC/html/power.roc.test.html>）。**但 DeLong 假设观测独立**，对同源聚类数据会偏乐观。→ **以 paired cluster bootstrap 为主，DeLong 仅作参照并注明其独立性假设被违反。**
- 多重比较：我们会做约 7 个基线比较 × 若干层 × 若干模型尺寸。预注册**一个**主比较（主模型 vs B3），其余全部标为探索性；或对主要比较族用 Holm–Bonferroni 校正。

### 4.3 多种子汇总

随机性来源：CV 折划分、逻辑回归的 solver 随机性（通常很小）、Neither 组的匹配抽样、B3 的打乱。
- 跑 **≥ 5 个种子**（#10 的 SWE 论文就用 5 个种子）。
- **报告均值 ± 标准差，并同时报告每个种子的单值**（表里一行一个种子，或附图）。**不要只报 best seed**，也不要把 seed 间方差当作置信区间——它们量的是不同的东西（seed 方差 = 流程不稳定性；bootstrap CI = 抽样不确定性）。
- 若 seed 间标准差 > 组间差值的一半，结论就是"噪声淹没信号"，如实写。

### 4.4 打乱标签基线的正确做法

**定义**：把训练标签 y 随机置换后重跑**整条管线**（含划分、标准化、超参搜索、阈值选择），得到零分布。scikit-learn 的 `permutation_test_score` 正是这个（<https://scikit-learn.org/stable/modules/cross_validation.html>）：每轮打乱 y，建立零分布，p 值 = 零分布中不劣于真实分数的比例；文档建议 `n_permutations` 通常 > 100、`cv` 在 3–10 之间，并提醒该检验只说明"模型是否可靠地优于随机猜测"，而且即使结构很弱也可能给出低 p 值。

**常见错误（必须避免）**：
- ❌ 只打乱**测试**标签 → 测的是指标计算有没有 bug，不是过拟合。
- ❌ 打乱后**复用**真标签下选出的超参/层/阈值 → 零分布被真实流程"污染"，会偏低，p 值偏小。
- ❌ 打乱时**不尊重簇结构** → 如果按簇划分，打乱应在保持簇-标签对应（即打乱簇的标签，而非单个蛋白的标签）下进行，否则会人为打散簇内一致性，零分布偏低。
- ✅ 正确：**整簇打乱标签**，重跑完整管线（含所有调参），≥ 1000 次（算力不够时 ≥ 200 次并声明）。

另外，按 Hewitt & Liang 的 control task 思路（<https://arxiv.org/pdf/1909.03368.pdf>），还可以加一个**结构化的** control：给每个**簇**随机指派一个固定标签（同簇同标签），探针只能靠"记住这个簇长什么样"来学会。真任务分数 − control 分数 = **selectivity**，这是比打乱标签更贴合"记忆 vs 规律"命题的量。**强烈建议把 selectivity 作为论文的一个主要量。**

### 4.5 要多大样本才能区分 0.05 的 AUC 差异？

**最直接的可引用数字**：BMC Medical Research Methodology 2026;26:43（doi:10.1186/s12874-026-02768-6，<https://pmc.ncbi.nlm.nih.gov/articles/PMC12924612/>）评估了 Obuchowski–McClish 与 Hanley–McNeil 两种方法。该文**没有**报 ΔAUC = 0.05，最近的两档是：
- ΔAUC = 0.04，80% power：离散/评分型数据约需 **474–919 每组**；连续型数据约需 **225–693 每组**。
- ΔAUC = 0.06，80% power：离散约 **211–404 每组**；连续约 **100–304 每组**。
该文对两法不作统一推荐，而是按 PASS 的指引：离散/评分数据用 Obuchowski–McClish，连续数据用 Hanley–McNeil；并发现连续模型所需样本更少。

**插值到 0.05**：介于上面两档之间，连续型数据约 **150–450 每组**（即每组正例、每组负例各这么多）量级。**这是粗略插值，不是该文的报告值，论文里不要写成引用值。**

**可自己算的粗略方法**（写进手册，便于 AI 执行而不乱编）：
1. 用 R 的 `pROC::power.roc.test`：两条配对曲线时它用 Obuchowski & McClish (1997)，方差默认用 DeLong；给 `auc`、`sig.level`、`power`、`kappa`（control:case 比），留空要解的那个参数即可反解样本量（<https://search.r-project.org/CRAN/refmans/pROC/html/power.roc.test.html>）。
2. 或者直接用 **bootstrap 做功率模拟**（本项目更推荐，因为它能把聚类结构算进去）：假设一个真实效应，按簇重采样生成 M 个模拟数据集，统计 Δ 的 95% CI 不含 0 的比例，就是 power。
3. **关键修正**：上面所有公式假定观测独立。我们的有效样本量约为 **簇数**而非蛋白数。所以报样本量时要同时报 **N_protein 和 N_cluster**，并用 N_cluster 对照功率要求。若 A+B 组只有几十个簇，就直接在预注册里承认"本研究只有能力检出 ΔAUC ≳ 0.1 的效应"，而不是事后解释。

### 写进手册的规则（第 4 节）

24. 置信区间一律用 **cluster bootstrap**（按 30% 一致性簇有放回重采样），B = 2000，percentile 法；同时报按蛋白的 CI 作为对照。
25. 主模型 vs 基线用 **paired cluster bootstrap 的差值 CI**，不用"CI 是否重叠"。DeLong 可附，但必须注明其独立性假设在同源数据下被违反。
26. 预注册**一个**主比较（主模型 vs B3 组成保持打乱），其余为探索性；若要多个确证性比较，用 Holm–Bonferroni。
27. 跑 ≥ 5 个种子，表里逐种子列出，报均值 ± 标准差；禁止只报最好种子；seed 方差与 bootstrap CI 分开呈现、分别解释。
28. 打乱标签基线必须**整簇打乱** + **重跑完整管线（含调参与阈值选择）**，≥ 1000 次（算力不足时 ≥ 200 次并声明）。
29. 额外报告 **selectivity**：真任务分数 − "同簇同随机标签"的 control 任务分数。
30. 在预注册里写死 N_protein 与 **N_cluster**，并据 N_cluster 声明本研究可检出的最小效应（MDE）。若 N_cluster < 30，明确声明统计推断偏弱、CI 可能偏窄。
31. 所有指标点估计后面必须跟 CI；正文里出现的每个数字都要能在结果表里找到同一个值（避免正文与表打架，见 #20 的教训）。

---

## 5. 预注册

### 5.1 模板来源

- **OSF 的 Preregistration Template for Secondary Data Analysis**（van den Akker, Weston, Campbell, Chopik, Damian, Davis-Kean, Hall, Kosie, Kruse, Olsen, Ritchie, Valentine, van 't Veer, Bakker），*Meta-Psychology* 5 (2021)，**doi:10.15626/MP.2020.2625**，<https://open.lnu.se/index.php/metapsychology/article/view/2625>。COS 的说明页（<https://www.cos.io/blog/preregistering-secondary-data-analyses-yes-you-can>）指出它基于 OSF prereg 模板，额外加了若干问题以**确认研究者在预注册前对数据的既有了解程度**，并给出注册入口 <https://osf.io/registries/osf/new>、教程 <https://psyarxiv.com/hvfmr>。
  → **这正是我们需要的类型**：我们用的是已有数据库（UniProt/InterPro），不是新采数据，所以"我对这份数据已经知道多少"必须交代。
- 可机读版本：R 包 `preregr` 的 `prereg2D_v1` 表单（<https://search.r-project.org/CRAN/packages/preregr/vignettes/form_prereg2D_v1.html>），可直接当字段清单用。
- **注意**：本次抓取中，期刊页与 COS 页都没有逐条列出该模板的小节标题，**模板的精确字段列表未查到**。下面 5.2 的清单是我按本项目需要拟的，不是对该模板的逐字复制——写预注册时请去上面的 `preregr` vignette 或 OSF 注册表单核对官方字段名。
- 另加一份：Kapoor & Narayanan 的 **model info sheet**（21 问，doi:10.1016/j.patter.2023.100804）作为预注册的附件 B。

### 5.2 本项目的预注册字段清单

**A. 背景与既有知识（secondary data 专有）**
1. 数据来源与版本（UniProt release 号、InterPro release 号、ESM 权重 commit/版本）。
2. 我在预注册前对这份数据已经做过什么？（例如：是否已看过 A/B 两组的样本量？是否已跑过任何探针？）**逐条如实列**。
3. 是否已看过任何 A+B 组上的结果？（答案必须是"否"，否则本研究降级为探索性。）

**B. 假设**
4. H1（可组合性假设）：在 A+B 组上，A 探针的 AUROC 显著高于 0.5，且显著高于 B3（组成保持打乱）基线。
5. H0 / 替代解释：探针仅捕捉长度、组成或物种，故 A+B 上的表现可由 B1/B2/B7 复现。
6. 预期效应方向与大小（写一个数，例如"预期 ΔAUROC(main − B3) ≥ 0.10"）。

**C. 数据与样本**
7. 特征 A、B 的精确定义（InterPro 条目号 / Pfam 号，列全）。
8. 四组（A-only / B-only / A+B / Neither）的纳入与排除标准：长度范围、是否仅 reviewed（Swiss-Prot）、是否排除片段、是否去重。
9. Neither 组的匹配策略与匹配变量。
10. 预期样本量：每组 N_protein 与 **N_cluster**。
11. 最小可检出效应（MDE），按 N_cluster 算。

**D. 特征与表示**
12. 模型 checkpoint 名（精确到 `esm2_t33_650M_UR50D`）、层扫描范围、pooling 方式、是否排除 BOS/EOS/padding。
13. 层与超参的选择规程：只在训练/验证上做，用哪种 CV，网格是什么。

**E. 划分**
14. 同源划分工具、后端、一致性阈值（30%）、划分脚本的随机种子。
15. 是否额外报告 random split 作为乐观上界。

**F. 分析**
16. 探针模型（逻辑回归）、正则化类型与 C 的网格、class_weight、是否标准化、管线结构。
17. 主指标（AUROC、AUPRC、TPR@1%FPR）、阈值选择规则（训练集上最大化 MCC）。
18. 基线清单 B0–B7，全部必跑。
19. 统计推断：cluster bootstrap（B=2000）、paired 差值 CI、多重比较处理、种子数。
20. 打乱标签与 control task 的实现细节。

**G. 推断标准（最重要的一节，见 5.3）**
21. 什么算支持 H1。
22. 什么算推翻 H1。
23. 什么算无结论 / 设计失效。

**H. 探索性分析**
24. 明确列出哪些分析是探索性的（层扫描的全貌、其他特征对、其他模型尺寸、可视化），并承诺在论文中以"探索性"标注。

**I. 偏离记录**
25. 承诺：任何偏离预注册的改动，写进 `deviations.md`，含日期、改了什么、为什么、对结果的影响方向。

### 5.3 "什么算推翻、什么算无结论"的例句（可直接抄进预注册）

**支持 H1（可组合性）**：
> 若在 A+B 测试组上，A 探针的 AUROC 点估计 ≥ 0.70 且其 95% cluster-bootstrap CI 下界 > 0.60，**且** 主模型与 B3（组成保持打乱 + ESM-2）的配对差值 ΔAUROC 的 95% CI 下界 > 0.05，**且** 主模型与 B1（仅长度）、B2（氨基酸组成）的配对差值 CI 下界均 > 0.05，**且** |cos(w_A, w_B)| ≤ 0.8，则我们认为 ESM-2 表示中与特征 A 相关的信息在未见过的 A+B 组合上仍可被线性读出，支持"可组合规律"假设。

**推翻 H1（支持"记忆"解释）**：
> 若 A 探针在 A+B 组上的 AUROC 的 95% CI 上界 < 0.60，而同一探针在**同源外的 A-only 留出集**上 AUROC 的 CI 下界 > 0.75，则探针确实学到了可迁移的 A 信号，但该信号在 A+B 组合上失效；我们将此解释为对"可组合规律"假设的否证，并报告为"组合失败"。
>
> 或：若主模型与 B2（氨基酸组成）的配对差值 ΔAUROC 的 95% CI 包含 0 且点估计 < 0.03，则我们判定 ESM-2 在本任务上未提供超出氨基酸组成的信息，H1 不成立。

**无结论 / 设计失效**：
> 以下任一条成立时，我们宣布本设计无法回答该问题，不报告正面或负面结论，只报告诊断量：
> (a) |cos(w_A, w_B)| > 0.8，说明两个探针学到的是同一个轴的两端，A+B 必然落在中间，无法区分"组合失败"与"设计退化"；
> (b) B1（仅长度）在 A+B 组上的 AUROC ≥ 主模型 AUROC − 0.05；
> (c) 打乱标签基线（整簇打乱、重跑完整管线）的 AUROC 的 95% CI 上界 > 0.60，说明管线本身存在泄漏；
> (d) 五个种子之间 AUROC 的标准差 > 主模型与 B3 差值的一半；
> (e) A+B 组的 N_cluster < 预注册的最小簇数（填一个数，例如 20）。

**偏离与数据污染的兜底**：
> 若在最终评估前任何时点我们已看过 A+B 组上的任何指标，本研究整体降级为探索性研究，所有 p 值与 CI 仅作描述性报告，并在摘要中明示。

### 写进手册的规则（第 5 节）

32. 在动手取数据之前完成预注册并取得时间戳（OSF），注册入口 <https://osf.io/registries/osf/new>，模板选 secondary data analysis。
33. 预注册里必须有 5.3 的三段判据（支持 / 推翻 / 无结论），且**所有阈值都填成具体数字**，不留"显著"这种词。
34. 预注册附 Kapoor & Narayanan 的 21 问 model info sheet 作为附件。
35. 建 `deviations.md`，从第一天起记录每一次偏离；论文方法节引用它。
36. 预注册里明确"我在注册前对数据知道什么"，包括"是否已看过任何 A+B 结果"。

---

## 6. 分阶段风险表（每阶段：最可能出的错 → 怎么提前防 → 出了怎么判断）

> 贯穿所有阶段的 AI 特有失败模式：**编造字段名 / 静默截断 / 标签错位 / 测试集参与调参 / 出结果后改设计**。每阶段下都标出它们的具体形态。

### 阶段 1：复现参考项目

| 风险 | 预防 | 事后判断 |
|---|---|---|
| 环境漂移：`fair-esm` / `transformers` 版本不同导致 embedding 数值不同 | 第一天就冻结 `requirements.txt` + `pip freeze > env.lock`；记录 torch/CUDA 版本；embedding 抽取用固定随机种子且 `model.eval()` + `torch.no_grad()` | 对同一条测试序列重算 embedding，与首次结果比 `np.allclose(..., atol=1e-5)`；不一致就停下查版本 |
| **AI 编造 API**：写出 `model.get_embeddings()` 这种不存在的方法 | 只用官方 README 的两条路径：`esm-extract` CLI 或 `scripts/extract.py`（参数 `--repr_layers`、`--include mean per_tok bos contacts`），<https://github.com/facebookresearch/esm> | 代码里出现任何不在官方文档里的方法名 → 立刻 grep 官方 repo 核对；跑不通时先怀疑方法名，不要自己"修" |
| 复现结果对不上但被当成"差不多" | 预先定义"复现成功"的数值容差（如主指标相差 < 0.02） | 超出容差就记入 `deviations.md`，不要继续往前走 |

### 阶段 2：定特征对（A、B）

| 风险 | 预防 | 事后判断 |
|---|---|---|
| **挑出来的特征对**：选了一对正好能出好结果的 | 在预注册里写死选对规则（如"A、B 均为 InterPro 结构域，各自 Swiss-Prot 中 A-only/B-only/A+B 三组均 ≥ 200 条、且 A 与 B 在 Pfam clan 上不同"），**先定规则再看结果** | 若最终选的对不符合预注册规则，记入偏离并降级为探索性 |
| A 与 B 本身相关（同一超家族/常共现的域） | 排除同 clan、同 InterPro 父条目；计算 A、B 在全库的共现比（odds ratio），预注册一个上限 | 共现 OR 过高 → 换对 |
| Neither 组造不出来或分布完全不同 | 定对时就检查 Neither 组可匹配性（长度/物种分布的重叠度） | 匹配后 |SMD| > 0.1 的变量 ≥ 2 个 → 换对或扩大候选池 |
| 四组样本量严重不均 | 预注册每组最小 N_protein **与 N_cluster** | 任一组 N_cluster 低于下限 → 换对 |

### 阶段 3：预注册

| 风险 | 预防 | 事后判断 |
|---|---|---|
| **出结果后改设计（HARKing）** | 预注册时间戳在取数据之前；判据写成具体数字 | 对照 OSF 时间戳与第一次 embedding 文件的 mtime；若后者更早，全文声明为探索性 |
| 阈值写成"显著"这类空话，事后可随意解释 | 5.3 的每个阈值都填数字 | review 预注册时搜 "显著""较好""明显"，有一个就改掉 |
| 预注册里漏掉基线，事后"补"一个最有利的 | B0–B7 清单一次写全 | 出现未预注册的基线 → 标为探索性 |

### 阶段 4：数据与 embedding

**这一阶段 AI 犯错最多，也最隐蔽。**

| 风险 | 预防 | 事后判断 |
|---|---|---|
| **编造字段名**：写 `subcellular`、`taxonomy`、`interpro` 这类不存在的 UniProt 字段 | 只用已核实的字段名（见文末附录），或先 `GET https://rest.uniprot.org/configure/uniprotkb/result-fields` 取合法列表再拼查询 | 返回的 TSV 列数 ≠ 请求字段数，或出现空列 → 字段名错了 |
| **静默截断**：UniProt REST 默认分页，只拿回第一页（通常 500 条）却以为是全部 | 大结果集用 `stream` 端点或按 `Link` header 的 cursor 翻页；下载后**断言行数 == 查询返回的 `x-total-results`** | 行数恰好是 25/50/500/1000 这种整数 → 几乎肯定被截断。**把"行数是整百整千"列为红旗** |
| **静默截断（ESM 侧）**：ESM-2 对超长序列截断（位置编码/显存限制），长蛋白只过了前 N 个残基 | 预注册长度上限（如 ≤ 1022 残基），超长的**显式排除并计数**，不要让它被静默截断；A+B 更长，这条尤其重要 | 对每条序列断言 `len(tokens) - 2 == len(sequence)`；统计被排除条数并在论文报告 |
| **标签错位**：embedding 按文件名排序、标签按原 FASTA 顺序，两者 join 错位 | **一律用 accession 做 key 的显式 merge（`pd.merge(..., on='accession', validate='one_to_one')`）**，禁止依赖顺序/索引对齐 | merge 后断言 `len(merged) == len(labels)` 且 `merged['accession'].is_unique`；再抽 5 条手工核对序列与标签 |
| 序列里有非标准残基（U、O、B、Z、X）导致 tokenizer 行为不一 | 预注册处理规则（排除 / 映射为 X） | 统计含非标准残基的条数并报告 |
| 同一蛋白多条 isoform 造成隐性重复 | 只取 canonical；去重按序列 MD5 | 去重前后条数都记录 |
| embedding 文件损坏/缺失被当成 0 | 加载后断言无 NaN、无全零行、范数分布合理 | `np.isnan(X).any()` 或 `(X==0).all(axis=1).any()` 为真 → 停 |
| 预处理在全量数据上做（L1.2） | 全部放进 `sklearn.pipeline.Pipeline` | 搜代码里有没有在 split 之前出现的 `.fit_transform(` |

### 阶段 5：探针与基线

| 风险 | 预防 | 事后判断 |
|---|---|---|
| **测试集参与调参** | 物理隔离：A+B 的 embedding 存在单独目录，直到阶段 6 之前**脚本里不 import 它**；在 CI 式的检查里 grep 测试集路径 | 任何在阶段 6 之前读过 `test_AB/` 的日志 → 声明污染 |
| 类不平衡导致 AUROC 虚高/阈值失真 | `class_weight='balanced'`，同时报 AUPRC | 正例比例 < 10% 时 AUROC 会掩盖问题，必须看 AUPRC |
| 基线用了不同的 split / 不同的 CV / 不同的网格 → 比较不公平 | 所有模型共用同一个 `splits.json` 与同一个 `run_probe()` 函数，只换特征矩阵 | diff 各次运行的 split hash，必须一致 |
| 随机初始化 ESM（B5）其实加载了权重 | 显式构造架构后断言权重与官方 checkpoint 的某层参数 **不**相等 | `torch.allclose(w_random, w_pretrained)` 为 True → 没真的随机化 |
| B3（组成保持打乱）打乱了但没重新过模型 | 打乱序列 → 重新跑 ESM-2 → 重新池化（不是打乱 embedding 维度！） | 打乱后的 embedding 与原 embedding 的余弦相似度若 > 0.99 → 根本没重算 |
| 超参搜索在 CV 外层泄漏 | 用嵌套 CV，或"内层选参、外层评估"；sklearn 文档明确：调参知识会泄漏到模型，必须另留测试集（<https://scikit-learn.org/stable/modules/cross_validation.html>） | 内外层用了同一批样本 → 返工 |

### 阶段 6：最终评估

| 风险 | 预防 | 事后判断 |
|---|---|---|
| 看了结果不满意，回去改设计 | **一次性评估**：写一个 `final_eval.py`，运行前 git commit + tag，运行后结果直接写入只追加的 `results/final/`；改设计必须重新预注册 | git log 显示评估脚本在出结果后被改过 → 记入偏离 |
| 多次"最终"评估 | 预注册规定最终评估只跑一次；需要重跑必须记录原因 | `results/final/` 里有多份 → 全部列出并说明 |
| 指标算错方向（标签 0/1 接反） | B0 检查：AUROC 系统性 < 0.5 是接反的信号 | AUROC ≈ 1 − 期望值 → 查标签编码 |
| 正文数字与表不符 | 所有正文数字从结果 JSON 用脚本插入，不手打 | 抽查 3 个数字与 JSON 比对（#20 的教训） |

### 阶段 7：稳健性

| 风险 | 预防 | 事后判断 |
|---|---|---|
| 稳健性做成"找一个能支持结论的设定" | 预注册稳健性清单（层、尺寸、pooling、阈值 30% vs 40%、2–3 个额外特征对），**全部报告，不挑** | 论文里报告的稳健性项少于预注册清单 → 补齐或说明 |
| 把稳健性结果与主结果混在一张表，读者分不清确证性与探索性 | 分表、分节，探索性结果一律标注 | — |
| 层扫描做成"挑最好的层"然后当主结果 | 层在训练/验证上选定后冻结，主结果只有一个层 | 主结果的层 ≠ 预注册流程选出的层 → 偏离 |

### 阶段 8：写作

| 风险 | 预防 | 事后判断 |
|---|---|---|
| **编造引用**（AI 最高频） | 每条引用必须有本人点开过的 URL/DOI；建 `refs.bib` 并逐条核验 | 用 citation-check 类流程全量核对；凡无法打开的引用一律删除 |
| 因果话术（"ESM-2 学会了组合规则"） | 用词表（第 7 节）统一替换 | grep "learns""understands""因为""导致" |
| 局限节写成客套话 | 局限节逐条对应第 3 节的混杂与第 7 节的质疑，每条给出我们做了什么、还差什么 | 局限节少于 6 条 → 不够 |
| 结果与预注册不一致却不声明 | 方法节放一段 "Deviations from preregistration" | — |

### 写进手册的规则（第 6 节）

37. 每个阶段开始前跑一次 `assert_data_integrity.py`：校验行数、accession 唯一性、无 NaN、无全零向量、split hash 未变。
38. 所有表连接用 `pd.merge(..., on='accession', how='inner', validate='one_to_one')`，**禁止**按顺序或索引对齐。
39. 下载任何数据后立刻断言总行数等于服务端声明的总数；**行数为整百/整千视为截断红旗**，必须排查。
40. 序列长度上限写死（如 1022），超长者显式排除并计数，禁止依赖模型静默截断。
41. 测试集（A+B）的 embedding 存放在单独目录，阶段 6 之前任何脚本不得读取；读取行为写入日志以便审计。
42. `final_eval.py` 运行前 `git tag`，结果写只追加目录；最终评估原则上只跑一次。
43. 正文里的每个数字由脚本从结果 JSON 注入，不手工录入。
44. 每条文献引用必须附本人打开过的 URL 或 DOI；无法打开的一律删除，不靠记忆补。

---

## 7. 论文写作：审稿人会打哪几处，以及怎么措辞

### 7.1 "线性探针能代表'模型学到了'吗？"

**他们会说**：探针高 ≠ 模型使用了这些信息；探针低 ≠ 信息不在里面（可能是非线性编码）。
**怎么回应（在 Discussion 里主动写，别等问）**：
- 明确把线性可读性当作**操作性定义**而非等同于"学到"。引用 Belinkov 的探针方法论综述（arXiv:2102.12452）与 Hewitt & Liang 的 selectivity（arXiv:1909.03368）。
- 报告 selectivity（第 4.4 节），并说明选线性探针正是因为它选择性最高、容量最小，不容易把"探针自己学会的"误当成"表示里有的"。
- 做一个**非线性对照**（小 MLP 或 RBF 核）作为上界：若 MLP 也不行，则"信息不在里面"的解释更强；若 MLP 行而线性不行，如实写"该信息存在但非线性编码"。
- **措辞**：写 "linearly decodable from"、"is linearly separable in the frozen representation"，**不写** "the model has learned"、"ESM-2 understands"。中文里写"在冻结表示中可被线性读出"，不写"模型学会了"。

### 7.2 "一个特征对能说明什么？"

**他们会说**：结论可能是这一对的特殊性质。
**怎么回应**：
- 阶段 7 补 2–3 个特征对，按对分别报告（第 2 节方案 D）。
- 在预注册里写死选对规则，并在论文里明示"选对规则先于看结果确定"。
- 把单对结果的标题措辞限定化："for the domain pair (A, B) studied here"。
- 如果只能做一对，**在标题和摘要里就限定**，不要在摘要里写成一般性结论。

### 7.3 "只有一个模型家族（ESM-2）"

**他们会说**：ESM-2 的结论未必推广到 ProtT5、ESM-C、Ankh。
**怎么回应**：
- 跑 ESM-2 的多个尺寸（8M/35M/150M/650M）已经是一个维度的推广，并引用"性能多数不随预训练规模提升"（PMLR 235:27351）说明尺寸本身是有信息量的变量。
- 若算力允许，至少加一个**不同预训练目标**的模型（如 ProtT5），哪怕只在主设定上跑一次。做不到就在局限里写明。
- **措辞**：标题与结论限定为 "in ESM-2"，不写 "in protein language models"。

### 7.4 "相关 vs 因果"

**他们会说**：你只是发现 embedding 和标签相关，没证明模型"用"这个信息。
**怎么回应**：
- 坦白这是关联性证据。可做的最接近因果的事：**干预**。例如把 A 结构域从 A+B 序列中删除后重算 embedding，看 A 探针分数是否下降（序列层面的消融）；或在 embedding 空间沿 w_A 方向做加减。把这些标为探索性。
- 引用"transformer 常靠匹配记忆的子图模式而非真组合"（综述 arXiv:2406.08787 转述 Dziri et al. 2023）来框定"记忆 vs 组合"的既有讨论。
- **措辞**：用 "is associated with"、"co-varies with"；不用 "causes"、"drives"、"enables"。

### 7.5 "你的结果会不会就是同源泄漏/预训练重叠？"

**怎么回应**：把第 1.5 节与第 3 节的全套证据直接放进 Results 的一个小节（不是补充材料）：30% 簇划分 + 最近邻一致性分布 + random split 对照 + UniRef50 重叠报告。引用"即便按 30% 聚类仍残留约 30% 泄漏"（arXiv:2404.10457）说明我们知道聚类不是万能的，所以才额外报告最近邻分布。

### 7.6 局限节的骨架（至少写满这 8 条）

1. 线性探针是"可线性读出"的操作性定义，不等于模型内部使用该信息（引 arXiv:2102.12452）。
2. 平均池化不是最优聚合方式，已有更好的方法（doi:10.1093/bioadv/vbaf060），池化选择可能影响结论。
3. 只用了 ESM-2 一个家族。
4. 特征对数量有限；选对规则虽预注册，覆盖面仍窄。
5. "不含某结构域"是基于注释的 open-world 近似，可能存在漏注释。
6. 30% 序列一致性聚类不能保证零泄漏（引 arXiv:2404.10457）；预训练语料的重叠无法完全控制（引 ICML 2026 workshop）。
7. 有效样本量是簇数而非蛋白数，统计功率受限；报告 MDE。
8. 结果是关联性的；因果性需要干预实验，本文只做了探索性消融。

### 7.7 不要写的句子（黑名单）

- ❌ "ESM-2 学会了可组合的生物学规律"
- ❌ "这证明模型理解了结构域语法"
- ❌ "探针准确率 0.85，说明信息被编码在第 X 层"（应为"在第 X 层的表示上线性可读，AUROC 0.85 [95% CI ...]"）
- ❌ "结果具有显著性"（给数字）
- ❌ 任何在摘要里出现但结果表里找不到对应数字的说法

### 写进手册的规则（第 7 节）

45. 全文统一用 "linearly decodable / 线性可读出" 一类表述；提交前 grep 掉 "learn(s/ed)"、"understand"、"知道"、"理解"、"证明"。
46. 标题、摘要、结论的适用范围限定到 "ESM-2" 与 "the domain pairs studied here"。
47. Results 里单设一节报告泄漏控制（簇划分、最近邻一致性分布、random split 对照、UniRef50 重叠）。
48. 局限节至少覆盖 7.6 的 8 条，每条写"我们做了什么 / 还差什么"。
49. 加一个非线性对照（小 MLP）作为"信息是否存在"的上界，并报告 selectivity。
50. 摘要里的每个数字都必须能在主表里逐字找到。

---

## 附录：已核实的字段名与标识（防止 AI 编造）

**UniProtKB REST 返回字段（取自 <https://rest.uniprot.org/configure/uniprotkb/result-fields>，本次实际请求确认）**：
`accession`、`id`、`sequence`、`length`、`organism_name`、`organism_id`、`cc_subcellular_location`、`go`、`xref_interpro`、`xref_pfam`、`protein_existence`、`reviewed`、`keyword`、`protein_families`

> 注：本项目的数据抓取建议走已授权的 `sci-bio-gene-protein-lookup` 插件通道（本环境中对 `rest.uniprot.org` 的直接 curl 被限制为该插件允许的路径）；若在本地环境执行则无此限制。合法字段列表以上面那个 endpoint 的实时返回为准。

**ESM-2 checkpoint（取自 <https://github.com/facebookresearch/esm>）**：
`esm2_t6_8M_UR50D`(6 层/320)、`esm2_t12_35M_UR50D`(12/480)、`esm2_t30_150M_UR50D`(30/640)、`esm2_t33_650M_UR50D`(33/1280)、`esm2_t36_3B_UR50D`(36/2560)、`esm2_t48_15B_UR50D`(48/5120)
抽取命令形如：`esm-extract esm2_t33_650M_UR50D <fasta> <out_dir> --repr_layers 0 32 33 --include mean per_tok`
官方提示：`bos` 不要与预训练模型一起用；token 0 是 BOS，第一个残基是 token 1。

**工具**：GraphPart（<https://github.com/graph-part/graph-part>，doi:10.1093/nargab/lqad088），后端为 EMBOSS `needleall`（默认，全局 NW 穷举）或 MMseqs2（更快）；CD-HIT v4.8.1 是另一常见选择（arXiv:2512.17527 用它在 40% 下聚类）。

---

## 本次调研中"未查到"的事项（不要在论文里当作有据可依）

1. 蛋白语言模型领域**专门的组合泛化探针研究**：未查到。最接近的是 OOD 泛化（ICML 2026 workshop）与组成 vs motif（NeurIPS 2025 workshop）。
2. `van den Akker et al.` secondary-data 预注册模板的**逐条官方字段名**：期刊页与 COS 页都未列出；请以 `preregr` 的 `prereg2D_v1` vignette 或 OSF 注册表单为准。
3. Belinkov 探针综述的**具体缺陷清单**：只抓到摘要页，正文未读。
4. ΔAUC **恰为 0.05** 的样本量：BMC Med Res Methodol 2026;26:43 只给了 0.04 与 0.06 两档；0.05 为插值，不可当引用值。
5. "cluster bootstrap 在簇数 < 30 时 CI 偏窄"的**原始出处**：未查到可直接引用的文献。
6. ESM-2 **embedding**（而非 likelihood）是否同样带物种偏差：原文把这列为 future work，未查到后续证据。
7. ESM-2 **尺寸 × 线性探针 × 组合泛化**的专门比较：未查到——这是本项目的空白点。
