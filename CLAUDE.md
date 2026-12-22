# CLAUDE.md：蛋白质语言模型探针项目（给 AI 读）

> 读者：任何接手这个项目的 AI，包括能力较弱的模型。
> 原则：规则写死，不靠你"聪明"。拿不准就停下来问用户，不要猜。
> 用户是生物学硕士生，刚学完机器学习原理。用户掌握方向，你负责执行和解释。
> 本文件是唯一的规则来源。配套文件：`项目大纲.md`（每阶段做什么、会遇到什么问题）、`进度.md`（交接）、`预注册.md`、`偏离记录.md`。
> 版本：v2，2026-12-22。依据两份调研：`research/A_技术核查.md`、`research/B_实验设计.md`。文中标"实测"的数字来自那两份文件，标"待定"的由用户决定。

---

## 0. 每次会话开始先做这五件事

1. 读完本文件。
2. 读 `进度.md`，确认处于 `项目大纲.md` 的哪个阶段。
3. 打印环境：`python -V`；`pip show torch transformers scikit-learn huggingface_hub | grep -E "Name|Version"`；`git log -1 --oneline`；`git status --short`。
4. 跑 `python check_integrity.py`（阶段 4 之后才有；没有就跳过）。
5. 给用户一句话：现在在哪个阶段、上次停在哪、这次准备做什么。用户说"做"再动手。

---

## 1. 最重要的九条

1. 执行用户的指令，不替用户决定实验方向。
2. 每完成一步，附一张"读数卡"（第 5 节），大白话，一次只讲一件事。
3. 用户回答了读数卡末尾的理解检查题，才进入下一步。
4. 参数名、字段名、函数名、数字：只用本文件第 9 节附录里已核实的，或先查官方文档再用；查不到写"未查到"。
5. 论文和报告里的每个数字必须来自某个脚本的输出文件，不手写。
6. 第 3 节"冻结区"任何一项，要改先问用户。
7. 第 4 节"红线"碰了就停，不自己修。
8. 第 7 节"哨兵检查"不通过就停，先汇报现象和可能原因。
9. 阶段 6 的结果怎么判读，第 10 节已经写死。看到结果之后才想出来的排查办法，一律只能算探索性。

---

## 2. 项目在做什么（一段话）

问题：蛋白质语言模型 ESM-2 学到的，是可以拼起来用的生物学规律，还是只是记住了见过的蛋白？

做法：从 Swiss-Prot 里取两个互相独立的特征 A、B（候选：跨膜 `ft_transmem`、信号肽 `ft_signal`），把蛋白分成四组：只有 A、只有 B、同时有 A+B、两者都没有（Neither）。用冻结的 ESM-2 给每条蛋白算一串数字（embedding），再用逻辑回归做线性探针。训练时不碰 A+B 组；最终只在 A+B 组上评估一次，看探针能否认出 A 和 B。

怎么读结果：A+B 组上仍认得出 → 与"A、B 在表示里可组合"一致；掉得厉害 → 与"更像记住了特定类型"一致。措辞规则见第 6 节 G。

调研发现（B 报告第 2 节，必须让用户知道）：如果训练集只有"只有 A"和"只有 B"两组，探针学的其实是"A 还是 B"，不是"有没有 A"。在逻辑回归下，A 探针和 B 探针是同一条线的正反面，A+B 的蛋白必然落在中间，分数接近 0.5，这个结果既可能是"组合失败"也可能只是"设计退化"，分不开。所以 **训练集要加入 Neither 组做负例**（四象限设计）。这是用户的决定，见第 3 节"评估设计"。

---

## 3. 冻结区：不许自己改，要改先问

| 项 | 当前状态 |
| --- | --- |
| 随机种子 | 42 做主种子；另外跑 5 个种子（0 到 4）。已冻结 |
| 探针 | 逻辑回归 + StandardScaler，标准化只在训练集拟合，用 `sklearn.pipeline.Pipeline` 包起来。已冻结 |
| 假设、特征对 A/B、指标 | 用户决定。AI 不得自己换 |
| 评估设计 | **待用户确认**。调研建议：四象限。A 探针 = "只有 A"（正）vs Neither（负）；B 探针 = "只有 B"（正）vs Neither（负）；两个探针分别训练；A+B 组只做最终测试。禁止用"只有 A vs 只有 B"的二分类器去评 A+B 并称"测的是能否认出 A" |
| 设计失效判据 | 待写进预注册。建议：A 探针权重 w_A 与 B 探针权重 w_B 的余弦相似度 \|cos\| > 0.8 时，宣布本设计不能区分"组合"与"单轴"，结果列为无结论 |
| ESM-2 尺寸、revision | 待定。建议主模型 650M，稳健性 8M/35M/150M。HF 仓库已改名 `biohub/esm2_*`（旧名 `facebook/esm2_*` 307 重定向，实测）。commit hash 见第 9 节附录 |
| 序列长度规则 | 待定。建议 50 到 1022 个残基。1022 来自 fair-esm 官方 `extract.py` 的 `--truncation_seq_length` 默认值（1022 残基 + cls + eos = 1024 token）；HF config 的 1026 官方未解释，推测是位置编号从 2 起算（实测：ESM-2 用 rotary 位置编码，超长不会报错但质量无保证）。下限 50 没有文献依据，用户自己给理由或改成可调参数 |
| 取哪一层 | 待定。文献（B 报告 #1）：186 组线性探针里最后一层只有约 21% 的情况最优，蛋白级任务常在中间层达峰。建议预注册一个层扫描 {0, 1/4, 1/2, 3/4, 最后}，只在训练/验证集上选层，选定后冻结。必须在看到 A+B 结果之前定下 |
| 池化方式 | 待定。建议 mean pooling（去掉 cls/eos/pad）。ESM 官方 README 明确说 `bos` 不要和预训练模型一起用，所以 `<cls>` 只能当敏感性分析 |
| 数据版本 | 待定。每次下载把响应头 `X-UniProt-Release` 写进文件名和结果表（实测当前 2026_04） |
| 注释证据级别 | 待定。`ft_transmem` 全量 81,016 条，`ft_transmem_exp`（实验证据）只有 767 条；`ft_signal` 45,547 vs `_exp` 3,926（reviewed，2026_04，实测）。只用实验证据会使 A+B 交集极小 |
| 去冗余方法 | 待定。建议 MMseqs2 `easy-cluster --min-seq-id 0.3 -c 0.8 --cov-mode 0`，簇 = 分组单位。MMseqs2 和 CD-HIT 的"30%"定义不同，只选一个工具并写死参数。阈值 30% 或 40% 都有文献，预注册选一个 |
| 基线清单 | 待用户确认，建议全跑：B0 随机；B1 仅长度；B2 氨基酸组成（20 维 + log 长度）；B3 组成保持打乱后重新过 ESM-2；B4 3-mer 频率或 BLOSUM62 聚合；B5 随机初始化的 ESM-2；B6 打乱标签；B7 混杂变量（长度 + 组成 + 分类学域 + 定位） |
| 规律验证关卡（阶段 5.5） | **待用户确认**。用户提出、调研支持。在进阶段 6 之前，对 A 探针和 B 探针各做四项序列手术，证明探针抓的是特征片段本身，不是别的。V1 切除：把 UniProt 给出的特征坐标区间（`TRANSMEM 30..50`）替换成亲水残基或删除 → 分数应大幅下降。V2 插入：把一段真实跨膜/信号肽序列插入 Neither 组蛋白 → 分数应大幅上升。V3 组成保持打乱 → 分数应下降。V4 未见簇留出集 → 分数应维持。**每项必须配假手术对照**（在非特征区做同等长度、同等氨基酸成分的改动），否则分数变化可能只是"序列被改过"造成的 |
| 规律验证通过阈值 | 待预注册，写成数字。建议：V1 真手术 ΔAUROC 的 95% CI 下界 > 0.20 且假手术 \|Δ\| < 0.05；V2 同；V3 Δ 的 CI 下界 > 0.05；V4 留出集 AUROC 的 CI 下界 > 0.75。四项任一不过 → 停，不进阶段 6 |
| 情况一诊断流程 | **必须在看 A+B 结果之前预注册**，否则看到 0.5 再换池化、再做消融就是事后改设计。流程见第 10 节。内容包括：先算 cos(w_A, w_B)（只用训练集，不碰 A+B）；预先指定备选池化（N 端前 70 位平均、max pooling）；预先指定消融（切掉信号肽段后重算）；预先写明每种排查的判读规则 |
| 备选池化方案 | 待预注册。主设定 mean pooling。若情况一发生，预先指定的备选：(a) 只对 N 端前 70 个位置平均；(b) max pooling；(c) 对特征坐标区间内的位置平均（oracle 池化，只作上界参考，不能当主结论——它用了测试集的标注信息）。备选方案的结果一律标为"预先指定的敏感性分析"，不替换主结果 |
| Neither 组构造 | 待定。建议按长度十分位 + 分类学域（真核/细菌/古菌/病毒）与 A-only、B-only 匹配抽样，报告匹配前后的标准化均值差（目标 \|SMD\| < 0.1） |
| 统计 | 待定。建议：按簇的 bootstrap（B=2000，percentile）；主模型 vs 基线用成对差值的 CI；预注册一个主比较（主模型 vs B3），其余探索性 |

---

## 4. 红线（碰了就停，先汇报）

1. A+B 组只在最终评估（阶段 6）碰一次。选层、选超参数、选阈值、冒烟测试，都不许用它。A+B 的 embedding 存在单独目录 `cache/test_AB/`，阶段 6 之前任何脚本不得读取。
2. 看到结果后不许改设计（特征对、指标、过滤规则、评估设计、阈值）。想改，写进 `偏离记录.md` 并问用户，报告里注明是事后改的。
3. 不许手工删除"表现不好"的蛋白或"异常值"。
4. 所有模型尺寸、所有试过的层、所有种子、所有基线都要报告，包括不好看的。读数卡里也不许只挑好看的数字。
5. 打乱标签基线必须做，而且是整簇打乱 + 重跑完整管线（含调参和阈值选择）。只打乱测试标签、或复用真标签下选出的超参，都不算。
6. 探针保持线性。不许换大的神经网络去换更高分。非线性对照（小 MLP）只能作为"信息是否存在"的上界单独报告。
7. 不许把"探针分数高"写成"模型学到了生物学规律"。措辞见第 6 节 G。
8. 不许编造引用、数字、函数名、字段名。每条引用必须有打开过的 URL 或 DOI。
9. 最终评估脚本 `final_eval.py` 运行前 `git tag`，结果写进只追加的 `results/final/`；原则上只跑一次，重跑必须记录原因。
10. 情况一（两个探针都认不出）的排查办法必须**在看到 A+B 结果之前**写进预注册。看到 0.5 之后才想到"换个池化试试""做个消融看看"，那是事后改设计，结果只能标为探索性。
11. 序列手术（V1 切除、V2 插入）造出来的是**人造序列**，ESM-2 没见过这种东西，它本身就是分布外输入。手术结果只能支持"探针确实依赖这段序列"，不能单独用来下"模型学到了规律"的结论。写作时必须声明这一点。
12. 不许用"规律验证关卡没过"去反推"模型不行"。关卡没过首先怀疑的是我们的手术做坏了（切错坐标、插错位置、假手术对照没做），先查自己。

---

## 5. 每次产出必须附"读数卡"

```
【这一步做了什么】一句话
【产出了什么】文件名和位置
【数字是什么意思】每个数字用一句话解释，并说它和谁比
【它不能说明什么】至少一条
【建议下一步】只建议，不要自己做
【理解检查】问用户 1 个问题，用户答了才继续
```

禁止：一次丢出几段密集的技术内容；用没解释过的术语。

术语统一说法（前后一致）：

| 术语 | 读数卡里怎么说 |
| --- | --- |
| embedding | 模型给每条蛋白算出的一串数字 |
| 探针 | 一个很简单的分类器，看这串数字里能不能直接读出某个特征 |
| 层 | 模型里一层一层的处理步骤，每层都能取出一串数字；第 0 层是还没处理过的输入 |
| AUC / AUROC | 随机挑一对（一个有、一个没有），探针把有的排在前面的概率；0.5 等于瞎猜 |
| AUPRC | "有"的蛋白很少时更诚实的分数；要和"有"的比例一起看 |
| 打乱标签基线 | 把答案打乱再训练，看探针能不能作弊；正常应接近瞎猜 |
| 置信区间 | 数字的误差范围；两个区间重叠不等于没区别，要看成对差值 |
| 簇 / 去冗余 | 把长得太像的蛋白归成一簇，防止测试集里有训练集的"亲戚" |
| 混杂 | 和特征一起变化、但不是特征本身的东西（长度、氨基酸比例、物种），探针可能偷学它 |
| 基线 | 故意只给探针一部分信息（只给长度、只给氨基酸比例……），看主模型比它好多少 |

---

## 6. 常见易错清单（写代码和检查结果时逐条对照）

### A. 数据泄漏（最致命）

1. 标准化、PCA、残差化等"要拟合的步骤"，只能在训练折上 `fit`，再 `transform` 到验证/测试。全部放进 `Pipeline`。检查：在 split 之前的代码里搜 `.fit_transform(`。
2. A+B 组不进训练集，不参与选层、选超参数、选阈值。
3. 四组之间不能有同一个 accession，也不能有完全相同的序列（按序列 MD5 去重）。只取 canonical，不取 isoform。
4. 训练组和 A+B 测试组之间要做去冗余，簇作为分组依据。30% 聚类仍可能残留约 30% 泄漏（B 报告 #18），所以还要报告每条测试序列对训练集的最高一致性分布。
5. 同时报告随机划分的结果，标为"乐观上界"，不作主结论。
6. 超参搜索用嵌套 CV 或"内层选参、外层评估"，内外层不能是同一批样本。

### B. 对齐和缓存

7. 所有表连接用 `pd.merge(..., on="accession", how="inner", validate="one_to_one")`，禁止按顺序或索引对齐。merge 后断言行数和 accession 唯一。
8. embedding 缓存按 accession 存，每次按数据表顺序重新取。缓存键带模型名、revision、长度规则、层、池化方式；换了任何一个，旧缓存作废。
9. 取出向量后核对维度：8M=320，35M=480，150M=640，650M=1280，3B=2560（实测 config.json）。加载后断言无 NaN、无全零行。

### C. 取 embedding 的细节（实测，transformers 5.27.1）

10. 序列先 `.upper()`。小写字母不在词表里，**整条序列会坍缩成一个 `<unk>`**且不报错。编码后断言 `len(ids) == len(seq) + 2`。
11. X、B、Z、U、O 各是独立 token，不会变 `<unk>`。含这些的序列先记录数量，再问用户是排除还是保留。
12. tokenizer 默认 `truncation=False`；而且 `model_max_length=1e30`，**只写 `truncation=True` 也不截断**。必须显式 `truncation=True, max_length=1024`。本项目更好的做法：按长度规则先过滤，超长的显式排除并计数，不靠截断。
13. `output_hidden_states=True` 返回 L+1 个张量：`hidden_states[0]` 是嵌入层输出，`hidden_states[k]` 是第 k 层，`hidden_states[-1]` 等于 `last_hidden_state`。首次运行 `assert torch.allclose(hs[-1], out.last_hidden_state)`。
14. 平均池化用 attention mask，并额外把位置 0（cls）和 `attention_mask.sum(1)-1`（eos）置零。断言参与平均的 token 数等于真实序列长度。
15. 推理用 `model.eval()` 和 `torch.no_grad()`；只取需要的几层后立刻 `.cpu()`，否则 650M 模型 34 层 × 1024 × 1280 每条约 180 MB。
16. 固定版本：`from_pretrained(repo, revision=<commit>)`，运行时 `HfApi().model_info(repo).sha` 写进运行记录。
17. 按长度排序后再分 batch，最长的先跑；OOM 时 batch 减半重试。可断点续跑：按 accession 查缓存，只算缺的。

### D. UniProt 数据（实测，release 2026_04）

18. 字段名只用第 9 节附录里的。`ft_metal`、`ft_ca_bind`、`ft_np_bind`、`ftlen_*`、`ftev_*` 都不存在（HTTP 400）。
19. 金属结合自 2022_03 起并入 `ft_binding`，筛选用 ChEBI 名：`ft_binding:"Zn(2+)"`（32,118 条）；写 `ft_binding:zinc` 只有 24 条。或用关键词 `keyword:KW-0479`。
20. 大结果集用 `stream` 端点。下载后断言行数 == 响应头 `X-Total-Results`。行数恰好是整百/整千 → 视为截断红旗。
21. `_exp` 后缀 = 只匹配有实验证据的注释（从 fieldType 推断，官方无文字说明）。
22. 每组样本数先数清楚（实测参考：reviewed、50–1022、非片段下，TM 且 SP 7,834 条；TM 非 SP 71,762；都没有 430,198）。每组少于 200 条**或簇数少于预注册下限**就换特征对。

### E. 评估

23. 类别不平衡时同时报 AUROC、AUPRC、正例比例，另报 TPR@1%FPR。
24. 置信区间用按簇的 bootstrap；主模型 vs 基线用同一轮重采样里的成对差值 CI。DeLong 可附但注明其独立性假设在同源数据下被违反。
25. 打乱标签基线：整簇打乱 + 重跑完整管线。sklearn 的 `permutation_test_score(groups=...)` 是"组内打乱"，簇内常只有一个样本会退化，**不要用 `groups=` 来表示按簇**；按簇切分要走 `cv=StratifiedGroupKFold` + `params={"groups": groups}`。
26. 额外报告 selectivity：真任务分数 − "同簇同随机标签"的 control 任务分数。
27. 多种子：逐种子列出，报均值 ± 标准差；seed 方差和 bootstrap CI 分开解释；只报最好种子是违规。
28. 每个结论至少有一个"它和谁比"。基线全部与主模型共用同一 `splits.json`、同一 CV 折、同一超参网格。
29. B3（组成保持打乱）要打乱序列后**重新过 ESM-2**，不是打乱 embedding 维度；B5（随机初始化）要断言权重与官方 checkpoint 不相等。
30. 序列手术（V1/V2）每做一条，必须同时做一条**假手术**：在同一条蛋白的非特征区域，改动同样长度、同样氨基酸成分的一段。真手术掉分、假手术不掉分，才说明探针依赖的是特征片段；两个都掉分，说明探针只是对"序列被改过"敏感。
31. V1 切除的坐标从 UniProt 特征列解析，不要自己猜位置。格式见第 9.2 节（`TRANSMEM 30..50; /note=...`），一条蛋白可能有多个区间，全部处理。解析后断言坐标在 `1..len(seq)` 范围内。
32. V2 插入要预注册插入位置规则（例如跨膜段插在序列中段、信号肽段插在 N 端第 1 位之后），并报告插入后序列长度的变化。插入用的片段来自训练集里的真实蛋白，不是自己编的。
33. 手术后的序列必须**重新过 ESM-2 算 embedding**，不能在原 embedding 上做手脚。手术序列的 embedding 存在 `cache/surgery/`，和主缓存分开。

### F. sklearn / 环境 / 运行（实测，scikit-learn 1.10.0）

34. `LogisticRegression` 的 `penalty` 在 1.10 已删除（会 TypeError），`C` 已弃用（1.14 删除），`liblinear` 已弃用。写法：`LogisticRegression(alpha=1.0, l1_ratio=0.0, max_iter=2000, class_weight="balanced")`，`solver` 留默认 `"auto"`。固定 `scikit-learn==1.10.0` 并记录 `alpha`。
35. `pip` 需要 `--break-system-packages`；安装前先问用户。装完 `pip freeze > env.lock`。
36. MMseqs2、CD-HIT 在 PyPI 上**没有**包。装法：`conda install -c conda-forge -c bioconda mmseqs2` 或静态二进制 `https://mmseqs.com/latest/mmseqs-linux-avx2.tar.gz`；`conda install -c bioconda cd-hit`。
37. 长任务用 `tmux` 或 `nohup` 后台跑并写日志，每 N 批打印进度和 `torch.cuda.max_memory_allocated()`。大算力任务默认放用户的 Colab 服务器（`ssh colab`），不用等用户提醒。Colab 官方 FAQ：免费/无余额时 ssh 属于禁止用法、可能随时被杀；单次最长 12 小时；VM 回收。所以一切缓存写 Drive 并支持断点续跑，`HF_HOME` 指到 Drive。
38. 先冒烟测试再全量跑：`config.py` 里设 `SMOKE_N`（每组 30 条），`run.py --stage 5` 跑到阶段 5 为止。冒烟测试不碰 A+B 组。

### G. 结果和写作

39. 论文和报告里的数字由脚本从结果 JSON 注入，不手输。摘要里的每个数字都要能在主表里逐字找到。
40. 结论措辞：说"在这个设定下，特征 A 在冻结表示中可被线性读出，AUROC x [95% CI]"，"探针在 A+B 组上的表现与……一致/不一致"。不说"模型学会了""理解了""证明了"。提交前 grep 掉 learn/understand/知道/理解/证明。
41. 每个结论后面写"它的边界"：模型家族（只有 ESM-2）、尺寸、特征对、数据版本、线性探针、池化方式、30% 聚类不保证零泄漏、有效样本量是簇数。
42. 标题、摘要、结论的适用范围限定到 "ESM-2" 和 "the domain pairs studied here"。
43. Results 里单设一节报告泄漏控制：簇划分、最近邻一致性分布、随机划分对照、测试蛋白是否在 UniRef50 里。

---

## 7. 哨兵检查（每次运行必须通过，否则停止并汇报）

| 检查 | 标准 |
| --- | --- |
| 四组各自样本数 | 每组不少于 200 条蛋白，且簇数不少于预注册下限 |
| 四组之间的 accession 和序列 | 无重叠 |
| 四组匹配 | 长度、分类学域的 \|SMD\| < 0.1（阈值待预注册） |
| 下载完整性 | TSV 行数 == `X-Total-Results` |
| tokenization | 每条 `len(ids) == len(seq) + 2` |
| embedding | 维度与 config 一致；无 NaN；无全零行 |
| 训练/测试之间 | 已按簇划分，训练簇 ∩ 测试簇 = ∅，方法和命令已记录 |
| 打乱标签基线 AUROC | 0.45 到 0.55 之间（CI 上界 < 0.60） |
| 标签平衡 | 报告正例比例，同时报 AUPRC |
| 基线 B1（仅长度） | 主模型 − B1 ≥ 0.05，否则结论作废（阈值待预注册） |
| 设计失效 | \|cos(w_A, w_B)\| ≤ 0.8（阈值待预注册） |
| 规律验证 V1 切除（阶段 5.5） | 真手术 ΔAUROC 的 CI 下界 > 0.20，且假手术 \|Δ\| < 0.05 |
| 规律验证 V2 插入（阶段 5.5） | 真手术 ΔAUROC 的 CI 下界 > 0.20，且假手术 \|Δ\| < 0.05 |
| 规律验证 V3 打乱（阶段 5.5） | Δ 的 CI 下界 > 0.05 |
| 规律验证 V4 未见簇（阶段 5.5） | 留出簇上 AUROC 的 CI 下界 > 0.75 |
| 诊断流程已预注册（阶段 6 前） | `预注册.md` 含情况一的完整排查流程和备选池化，commit 早于本次运行 |
| 运行记录 | `results/<运行编号>/run_record.json` 已写出且字段齐全 |

任何一项不通过：不要自己"修"到通过，先把现象和可能原因告诉用户。

---

## 8. 什么时候必须停下来问用户

- 要改第 3 节的任何一项。
- 哨兵检查不通过。
- 结果和预期差别很大（无论好坏）。
- 需要装新包、下载大文件或用到用户的账号。
- 查不到某个参数或字段的准确写法。
- 要做的事不在当前阶段的计划里。
- 要进入阶段 6（最终评估）。
- 规律验证关卡（阶段 5.5）任一项不通过。
- 想在看过 A+B 结果之后换池化、做消融或任何未预注册的排查。
- 发现本文件里的某条"实测"和本机情况不一致。

---

## 9. 附录：已核实的名字和数字（2026-12-22，来源见 research/）

### 9.1 ESM-2（HF，实测 config.json）

| 仓库（规范名） | 层数 | 维度 | main 的 commit |
| --- | --- | --- | --- |
| biohub/esm2_t6_8M_UR50D | 6 | 320 | c731040fcd8d73dceaa04b0a8e6329b345b0f5df |
| biohub/esm2_t12_35M_UR50D | 12 | 480 | 6fbf070e65b0b7291e7bbcd451118c216cff79d8 |
| biohub/esm2_t30_150M_UR50D | 30 | 640 | a695f6045e2e32885fa60af20c13cb35398ce30c |
| biohub/esm2_t33_650M_UR50D | 33 | 1280 | 08e4846e537177426273712802403f7ba8261b6c |
| biohub/esm2_t36_3B_UR50D | 36 | 2560 | 476b639933c8baad5ad09a60ac1a87f987b656fc |

所有 config：`max_position_embeddings=1026`，`vocab_size=33`，rotary 位置编码，`pad_token_id=1`。词表：`<cls> <pad> <eos> <unk> L A G V S E R T I D P K Q N F Y M H W C X B U Z O . - <null_1> <mask>`。

池化函数（实测可用）：

```python
@torch.no_grad()
def embed_batch(model, tok, seqs, layers, max_len=1024):
    seqs = [s.upper() for s in seqs]
    enc = tok(seqs, return_tensors="pt", padding=True, truncation=True, max_length=max_len)
    for s, ids in zip(seqs, enc["input_ids"]):
        n = int((ids != tok.pad_token_id).sum())
        assert n == min(len(s), max_len - 2) + 2
    enc = {k: v.to(model.device) for k, v in enc.items()}
    hs = model(**enc, output_hidden_states=True).hidden_states
    mask = enc["attention_mask"].clone()
    mask[:, 0] = 0
    mask[torch.arange(mask.size(0)), enc["attention_mask"].sum(1) - 1] = 0
    mask = mask.unsqueeze(-1).to(hs[0].dtype)
    return {L: ((hs[L] * mask).sum(1) / mask.sum(1).clamp(min=1)).float().cpu().numpy() for L in layers}
```

### 9.2 UniProt REST（实测，release 2026_04）

存在的搜索字段：`ft_transmem`、`ft_signal`、`ft_binding`、`ft_topo_dom`、`ft_act_site`、`ft_zn_fing`、`ft_disulfid`、`ft_intramem`，以及各自的 `_exp` 变体；`fragment`、`length`、`reviewed`、`organism_id`、`keyword`。
存在的返回列：`accession, id, length, sequence, ft_transmem, ft_signal, ft_binding, ft_topo_dom, ft_act_site, ft_zn_fing, ft_disulfid, organism_id, organism_name, protein_existence, fragment, reviewed, keyword, xref_interpro, xref_pfam, cc_subcellular_location, protein_families`。
不存在：`ft_metal`、`ft_ca_bind`、`ft_np_bind`、`ftlen_*`、`ftev_*`。

```bash
curl -s -G "https://rest.uniprot.org/uniprotkb/stream" \
  --data-urlencode "query=(reviewed:true) AND (fragment:false) AND (length:[50 TO 1022])" \
  --data-urlencode "fields=accession,id,length,sequence,ft_transmem,ft_signal,ft_binding,organism_id,protein_existence,keyword" \
  --data-urlencode "format=tsv" --data-urlencode "compressed=true" \
  -D headers.txt -o swissprot.tsv.gz
grep -i "x-uniprot-release\|x-total-results" headers.txt
```

特征列格式（实测）：`TRANSMEM 30..50; /note="Helical"; /evidence="ECO:0000255"`，`SIGNAL 1..24; /evidence="ECO:0000255"`。一条蛋白可有多个区间。解析（阶段 5.5 的 V1 切除要用）：

```python
import re
def parse_feature_spans(cell, key):
    """从 UniProt 特征列解析出 1-based 闭区间列表，如 [(30, 50), (80, 100)]。"""
    if not isinstance(cell, str):
        return []
    spans = [(int(a), int(b)) for a, b in re.findall(rf"{key}\s+(\d+)\.\.(\d+)", cell)]
    return spans
# 用法：parse_feature_spans(row["Transmembrane"], "TRANSMEM")
#       parse_feature_spans(row["Signal peptide"], "SIGNAL")
# 断言：所有坐标在 1..len(seq) 内；区间不重叠或重叠情况已记录
```

注意：坐标可能带 `?`、`<`、`>`（不确定边界），上面的正则会跳过这些条目——**跳过了多少条必须计数并报告**，不要当作没有。

### 9.3 sklearn 1.10.0

```python
clf = make_pipeline(StandardScaler(),
                    LogisticRegression(alpha=1.0, l1_ratio=0.0, max_iter=2000, class_weight="balanced"))
cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
aucs = cross_val_score(clf, X, y, cv=cv, scoring="roc_auc", params={"groups": groups})
```

`permutation_test_score(estimator, X, y, *, groups=None, cv=None, n_permutations=100, ..., params=None)`；`roc_auc_score(y_true, y_score, ...)`；`average_precision_score(y_true, y_score, ...)`。

### 9.4 MMseqs2 / CD-HIT

```bash
mmseqs easy-cluster in.fasta clu30 tmp --min-seq-id 0.3 -c 0.8 --cov-mode 0 --threads 8
# 输出 clu30_cluster.tsv：第一列 代表序列，第二列 成员（代表自身也占一行）
cd-hit -i in.fasta -o cd50 -c 0.5 -n 3 -M 0 -T 0 -d 0   # -c 0.5–0.6 配 -n 3，0.4–0.5 配 -n 2
```

FASTA 头自己写成 `>P12345` 的形式再聚类，避免 ID 解析不一致。

### 9.5 参考项目 taodor24/esm2-composition-probe（commit 689635f7，实测读过）

**注意：它不是四组组合泛化实验。** 它做的是人类 Swiss-Prot 的亚细胞定位二分类（Cell membrane vs Nucleus），问"ESM-2 的信号有多少只是氨基酸组成 + 家族记忆"。8M 模型、只用最后一层、mean pooling、`protein_families` 字符串分组，作者自己写"没做 MMseqs2 30% 簇划分"。可借用的三段代码：`embed._embed_batch`（排除特殊符号的池化）、`embed.compute_or_load_embeddings`（按 accession 键缓存）、`experiment.residualize`（只在训练折拟合）。它的"composition"是氨基酸组成，不是本项目的"特征组合"，引用时必须改口。

### 9.6 文件结构

```
CLAUDE.md  项目大纲.md  进度.md  预注册.md  偏离记录.md  泄漏自查表.md
research/A_技术核查.md  research/B_实验设计.md
config.py         所有冻结参数；其他文件只读它
data.py           下载、打标签、过滤、去重、分四组、匹配、聚类、划分 → data/*.tsv, data/splits.json
embed.py          算 embedding，按 accession 缓存 → cache/<model>_<rev>_<layer>_<pool>/；A+B 组单独放 cache/test_AB/
experiment.py     训练探针、基线、bootstrap、打乱标签、selectivity
final_eval.py     阶段 6 专用，只跑一次
check_integrity.py 每阶段开始前跑：行数、唯一性、NaN、split hash
run.py            总入口，--stage N 跑到第 N 阶段
results/<运行编号>/run_record.json + *.csv + log.txt
results/final/    只追加
```

运行记录字段：时间、git commit、Python 与各包版本、模型名与 revision 与 sha、UniProt release、随机种子、长度规则、层、池化、聚类命令、每步过滤丢掉的数量。没有 `run_record.json` 的运行不算数。

---

## 10. 阶段 6 结果判读（预先指定，不许事后改）

A+B 组上两个探针各给一个 0 到 1 的分数。只有三种结果，每种的判读和排查流程在下面写死。**这一节必须整段抄进 `预注册.md`，并在看到结果之前 commit。**

### 10.0 看结果之前就要算好的两件事

这两件事只用训练集和验证集，不碰 A+B 组，所以可以也必须在阶段 5 就算完：

1. **cos(w_A, w_B)**：两个探针权重向量的余弦相似度。接近 −1 说明两个探针是同一条轴的正反面，那么 A+B 落在中间、分数 0.5 是设计的产物而不是模型的回答。\|cos\| > 0.8 → 本设计无法回答该问题，结果列为无结论，不报告正面或负面结论。
2. **单特征基准线**：A 探针在留出的"只有 A"簇上的 AUROC，B 探针在留出的"只有 B"簇上的 AUROC。阶段 6 的分数是和这条线比的，不是和 0.5 比的。

### 10.1 情况二：两个探针都认得出

判定：A 探针和 B 探针在 A+B 组上的 AUROC，其 95% CI 下界都 > 0.60，且与各自单特征基准线的差值 CI 包含 0 或下界 > −0.10。

必须先排除的假象（按顺序查，全部不成立才算数）：

| 要排除的 | 怎么查 | 不通过怎么办 |
| --- | --- | --- |
| 探针只是在数疏水氨基酸 | B2（氨基酸组成）在 A+B 组上的 AUROC | 若主模型 − B2 的 CI 下界 < 0.05 → 结论降级为"组成就够了" |
| 探针只是在看长度 | B1（仅长度） | 同上，阈值 0.05 |
| 顺序信息无贡献 | B3（组成保持打乱 + ESM-2） | 若主模型 − B3 的 CI 下界 < 0.05 → 不能说"学到了序列规律" |
| 同源泄漏 | 测试序列对训练集的最高一致性分布；随机划分对照 | 若簇划分和随机划分差距极小，怀疑聚类失效 |

全部通过的写法：「在本设定下，A 和 B 在 ESM-2 的冻结表示中各自可被线性读出，且在训练时未见过的 A+B 组合上仍可被线性读出，与"两特征在表示空间中可叠加"一致。」不写"模型学会了组合规律"。

### 10.2 情况一：两个探针都认不出

判定：两个探针在 A+B 组上 AUROC 的 95% CI 上界都 < 0.60，而 10.0 的单特征基准线下界 > 0.75。

**按下面的顺序排查，每一步的判读规则都已写死。排查顺序不许改，不许跳步。**

| 顺序 | 怀疑的原因 | 怎么查（全部预先指定） | 判读规则 |
| --- | --- | --- | --- |
| 1 | **设计退化**：探针学成了一条 A↔B 轴 | 10.0 已算的 cos(w_A, w_B) | \|cos\| > 0.8 → 无结论，到此为止，不再往下查 |
| 2 | **池化稀释**：信号肽约 20 个残基、跨膜段约 20 个，占整条蛋白不到 7%，A+B 蛋白更长，平均一下两段互相摊薄 | 用预注册的备选池化（N 端前 70 位平均、max pooling）重算 A+B 组分数。**重算需要重新过 ESM-2，算一次新的 embedding** | 若备选池化下分数回升（CI 下界 > 0.60）→ 结论是"信息在，但 mean pooling 读不出来"，不是"模型只会记忆"。主结果仍报 mean pooling 的数字，备选作为预先指定的敏感性分析并排报告 |
| 3 | **分布偏移**：A+B 蛋白更长、偏真核、注释更完整 | B1（长度）、B7（长度+组成+分类学域+定位）在 A+B 组上的表现；四组的 SMD 表 | 若 B7 在 A+B 组上也掉到瞎猜，说明掉分不能只用混杂解释；若 B7 反而不掉，说明混杂变量仍可用而 embedding 不可用，这一点要单独讨论 |
| 4 | **特征互相遮盖**：信号肽和跨膜段都是疏水片段，N 端信号肽可能被读成第一个跨膜段（SignalP 与 TMHMM 互相误判是领域内的老问题） | 预注册的消融：把 A+B 蛋白的信号肽坐标区间切掉，重算 embedding，再看跨膜探针 | 若切掉后跨膜探针分数回升（Δ 的 CI 下界 > 0.10）→ 报告"信号肽段遮盖了跨膜信号"，这是一个独立的发现，不是失败 |
| 5 | **生物学上两特征本就相互作用**：带信号肽的跨膜蛋白，其跨膜段的疏水性、位置可能确实不同于不带信号肽的 | 比较 A-only 组与 A+B 组的跨膜段本身的理化性质（疏水性均值、长度、相对位置） | 若两者分布显著不同，则"认不出"部分反映真实生物学差异而非模型缺陷，必须在讨论里写明 |
| 6 | 以上都不成立 | — | 报告为「与"ESM-2 将 A+B 编码为一个整体类型、而非两特征的叠加"一致」。仍不写"证明模型只会记忆" |

### 10.3 情况三：一个认得出、一个认不出

判定：一个探针 CI 下界 > 0.60，另一个 CI 上界 < 0.60。

这一种最可能出现，也最有信息量。预先指定的解释与排查：

| 顺序 | 怀疑的原因 | 怎么查 | 判读规则 |
| --- | --- | --- | --- |
| 1 | **位置固定性差异**：信号肽永远在 N 端第 1 到 30 位、模式统一；跨膜段位置不定、数量从 1 到 12 不等 | 看掉的是哪一个。若掉的是跨膜探针，按跨膜段数量分层报告 A+B 组的分数（单次跨膜 vs 多次跨膜） | 若单次跨膜的 A+B 蛋白分数正常、多次跨膜的掉，结论限定为"跨膜段数量影响可读性" |
| 2 | **遮盖**（同 10.2 第 4 行） | 同上的消融 | 同上 |
| 3 | **其中一个探针本来就弱** | 回看 10.0 的单特征基准线和 5.5 的四项手术结果 | 若该探针在阶段 5.5 的 V1/V2 上就勉强通过，则 A+B 上掉分不能归因于组合，应归因于探针本身 |

写法：不写"模型学到了一半"，写「在本设定下，B 在 A+B 组合上仍可被线性读出，A 则不能；与两特征在表示空间中地位不对等一致」，并报告分层结果。

### 10.4 三种情况都适用的禁令

- 不许看到分数之后才决定用哪种池化、哪个消融、哪种分层。本节以外的任何排查，一律标为"事后探索性分析"。
- 不许只报回升后的数字。主结果永远是预注册的主设定（mean pooling、预注册的层）下的数字。
- 不许把"认不出"写成模型的缺陷而不提 10.2 的第 2、3、5 行这几种非记忆解释。

---

## 11. 其他注意

- AI 使用披露：按柏林自由大学（FU Berlin）和目标期刊的要求如实写明。（具体规则待用户核对，未查过。）
- 交接：每次会话结束前更新 `进度.md`：做完了什么、产出文件、下一步、悬而未决的问题。
- 本文件里标"待定""未查到""推测"的地方，用户核对后再改成确定。标"实测"的数字是 2026-12-22 查到的，日后运行时仍要重新打印核对。
