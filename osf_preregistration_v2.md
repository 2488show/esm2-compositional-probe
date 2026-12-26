# OSF v2 二次数据预注册稿（van den Akker et al., 2021 25 问模板）

> **提交状态**：已于 **`2026-12-26T09:10:36Z`** 公开提交至 **`https://osf.io/8tbes/overview`**（API `HTTP 200 OK` 核验通过），启动轨道 B（`1.2` OPM/PDBTM + `ECO:0000269` 独立标签基准 + `2.4` 预注册 TOST）单次确证评估。
> **提交前自检**：Stage 10 夜间实验（任务 1–5）精确数字已同步写入 **B 节前置先验披露**。

---

## A. 基本信息（Study Information）

1. **标题（Title）**：
   Confirmatory Blind Validation of Compositional Linear-Probe Audits in Protein Language Models: Post-`2026_04` Swiss-Prot Holdout, Structure-Derived OPM/PDBTM Ground Truth, and Pre-Specified TOST Equivalence
2. **作者与单位（Authors & Affiliations）**：
   - **Mamutijiang Saimaiti**（第一作者兼通讯作者）
   - Freie Universität Berlin
   - Email: `mamutijias02@zedat.fu-berlin.de`
   - ORCID: `0009-0002-6208-058X`
3. **研究问题与假设（Research Questions & Hypotheses）**：
   - **H1（跨发布版本盲测稳定性，`1.1`）**：在严格零簇重叠的新盲测集（UniProtKB/Swiss-Prot `> 2026_04` 新增条目）上，冻结探针在背景负例（`AB vs Neither`）上与简单疏水基线 `B8_hydro_window` 达到统计等价（TOST `δ = 0.01`, 90% CI），且在交叉串扰上继续显著超过 `0.70` 失败门槛（尤其是 Probe A 对 `B_only`）。
   - **H2（独立于预测工具的结构/实验标签核验，`1.2`）**：在 **OPM / PDBTM 结构解析跨膜真值** 与 **UniProt `ECO:0000269` 实验验证信号肽** 构成的独立基准上，对比 **ESM-2 `650M`（原 `α≤100` 与统一 `α≤10000`）**、**ProtT5-XL**、**Ankh-base**、**参数量对齐小 1D-CNN** 与 **`B8_hydro_window`** 的对手单特征类区分 AUROC 与跨特征串扰方向一致性，直接分离“标签循环性”与“真实物理/结构信号”。
   - **H3（预注册统计等价检验，`2.4`）**：在全新盲测集上以预先冻结边界 `δ = 0.01`（敏感性 `0.005`、`0.02`）正式检验 `MAIN − B8`（背景负例）与 `MAIN − SmallCNN`（背景与对手类）是否落入等价带。
4. **研究类型**：二次数据分析（Secondary Data Analysis），包含**确证性（Confirmatory）**盲测评估（仅覆盖 `1.1`、`1.2` 与 `2.4`）。

---

## B. 前置数据知识披露（Prior Knowledge of the Data — 置顶完整披露）

5. **已查看并分析的数据与结果**：
   - **Act I（`TM × SP`，UniProt `2026_04`）**：`main.trainval` / `val_holdout` / `test_AB`（`1,658` vs `500`）全部结果已查看；`test_AB` 已被重复评估约 70 次；冻结层 `L8`，`AB vs Neither` `A = 0.9822`, `B = 0.9810` vs `B8 = 0.9860 / 0.9707`；对手类 `50/50` `α≤100`: `0.9016 / 0.8549` vs `B8 0.8156 / 0.7629`；`α≤10000` (`α*=1000`): `0.9357 / 0.8808`；交叉串扰 `0.8941 (47.2%) / 0.8484 (25.0%)`。
   - **OSF v1 扩展（`https://osf.io/kxhsp/overview`, `2026-12-25T14:24:00Z`）**：`CARBOHYD_Nlinked × SP`（`2,737`, `ECO:0000269` `n=245`）、`COILED × TM`（`409`, `95.84%` 预测）及第 8 层 LEACE 擦除全部完成。
   - **Stage 9 ProtT5-XL（本地时间戳 `a7958dc`/`6bce634`）**：`FULL_REPLICATION`（`E2/E4`；Probe A 串扰 `0.9486 / 90.2%`）；`B1_length` 已在 `33538f4` 对齐为 2 维 `make_length_features`。
   - **Stage 10 夜间补充实验（2026-12-26，本地 + Colab T4 执行完毕，均针对既有 `2026_04` `test_AB`）**：
     - `1.4` 参数量对齐监督小 1D-CNN（`3,065` 参数，20-AA one-hot 从零训练）：背景 `AB vs Neither`（full）反超全部 PLM（TM `0.9894`, SP `0.9899`）；对手类 `E1` `50/50` 降至 `0.8623` (TM) / `0.7622` (SP)（串扰 `57.4%` / `79.0%`）。
     - `2.2` 生物学错误案例分析：`A_only` Probe B 误报强烈富集显式 Signal-anchor 注释（`16.8%` vs `0.8%`, `OR=25.04`, `p=5.91e-11`），首段跨膜起始中位 `13 aa` vs `34 aa`；`test_AB` Probe B 漏报在多次跨膜（`TM>=2`）与细菌上更高。
     - `2.3` 跨方向因果 LEACE 擦除（ESM-2 `L8`）：对手类 `50/50` 上擦除 SP 提升 TM（`0.9016 → 0.9257`, `+0.0242`；`α=1000`: `0.9357 → 0.9439`, `+0.0082`），擦除 TM 保持 SP（`+0.0058` / `+0.0025`）；背景 `AB vs Neither_opt50` 上跨方向擦除明显掉分（`A→B: −0.0900 / −0.0764`; `B→A: −0.0616 / −0.0423`）；全部 20 个正交随机方向对照严格为 `0.00000`。
     - `2.1` 逐残基探针 vs 均值池化（ESM-2 `L8`）：跨度匹配聚合在背景 `AB vs Neither` 上超过 `B8` 与 `SmallCNN`（TM `res_top25_mean=0.9946`, SP `res_top15_mean=0.9925`），`res_mean` 受稀释崩盘（SP `E1=0.6454`）；但逐残基探针反而放大串扰（Probe A `res_top15_mean=0.9568` vs `seq_mean_a100=0.8941`）。
     - `1.3` 第三独立模型家族 **Ankh-base**（`d99cb6b9`，冻结 `A=L12/48` [25%], `B=L24/48` [50%]，统一 `α∈{0.01..10000}`，`cos=0.3703/0.3620`）：判定为 **`PARTIAL_REPLICATION`（部分复现）**——`E1/E2` 双探针均显著击败 `B8`（TM `0.9143`, `+0.0987`; SP `0.8369`, `+0.0740`），背景 `AB vs Neither` `0.9866 / 0.9822`，串扰依然严重（`A: 0.8908 / 41.0%`, `B: 0.8670 / 25.0%`）；`E4` 切除 TM 骤降（`0.9383 → 0.5841`, `+0.3543`），切除 SP 仅降 `+0.0808`（`0.8847 → 0.8039`，未过 `0.20` 门；同时 `GS` 编辑假象 AUROC 达 `0.6160/0.7697`）。
   - **本次 `--dry-run` 只读元数据探活（`results/stage10_osf_v2_prep/dry_run_feasibility.json`，零序列下载、零评估）**：
     - 截至 `2026-12-25T23:25:43Z`，UniProt 在线版本仍为 **`2026_04`（`2026-11-04`，`576,073` 条 reviewed）**；`date_created >= 2026-11-04`（`50–1022` aa）原始计数仅 `302` 条（`AB=18, A_only=51, B_only=36, Neither=197`）。
     - **OPM REST API**（`HTTP 200`, `8,915` 结构条目）与 **PDBTM XML**（`HTTP 200`）均在线可达。
     - UniProt 原始 `50–1022` 计数：`TM_with_PDB_xref = 4,879`，`TM_and_SP_with_PDB_xref = 1,363`，`TM_exp_ECO269 = 650`，`SP_exp_ECO269 = 3,756`，`TM_and_SP_exp_ECO269 = 25`。
6. **确证性范围边界（严格零预看）**：
   - 本预注册的 **confirmatory** 声明**严格限定于**：尚未下载序列、尚未抽取任何嵌入、尚未计算任何探针指标的 **`1.1` 新盲测集**、**`1.2` OPM/PDBTM + `ECO:0000269` 独立标签集**、以及 **`2.4` 预注册 TOST 检验**。
7. **既往已知软肋披露**：
   - `TM 99.2% / SP 95.3%` 主要源于自动预测工具；`SignalP 6.0` 使用 `ProtBERT`，`TMbed` 与 `DeepLoc 2.0` 高精度版使用 `ProtT5-XL`。
   - 原 `test_AB` 重复使用与 Act I 仅本地时间戳的问题，正是启动本次 OSF v2 的直接原因。

---

## C. 数据集与冻结过滤规则（Data Collection & Preprocessing）

8. **数据源 1.1（Post-`2026_04` 新盲测集）**：
   - 由 `scripts/prep_blind_v2.py --execute --osf-url <URL> --osf-timestamp <UTC>` 拉取：UniProtKB/Swiss-Prot **高于 `2026_04` 的发布版本**（若提交时尚未发布，触发第 22 问冻结备选规则）。
   - 查询：`reviewed:true AND date_created:[2026-11-04 TO *] AND length:[50 TO 1022]`，仅保留 20 种标准氨基酸。
9. **数据源 1.2（独立结构/实验标签基准）**：
   - 由 `scripts/prep_pdbtm_opm.py --execute --osf-url <URL> --osf-timestamp <UTC>` 构建：
     - 跨膜结构真值：通过 **OPM**（`opm-backend/primary_structures`）及 **PDBTM** 结构解析条目交叉映射至 UniProt reviewed 序列（`50–1022` aa）。
     - 信号肽实验真值：严格按**特征级 `ECO:0000269`** 过滤 `Signal peptide` 注释（不以条目级 `evidence` 代替特征级）。
     - 独立报告 **(a) TM 结构真值子集**、**(b) SP 实验真值子集** 与 **(c) TM+SP 交叉真值子集**，并在同一批蛋白上配对比较**结构/实验标签 vs UniProt 预测标签**。
10. **去重、聚类与零重叠防泄漏**：
    - MD5 精确去重（排除所有存在于 `data/swissprot_clean.fasta` 的序列）。
    - 与既有基准合并执行 `MMseqs2 18-8cc5c`（`--min-seq-id 0.3 -c 0.8 --cov-mode 0`）。
    - **严禁混合簇**，且**凡与既有 `trainval`/`val_holdout`/`test_AB` 任一蛋白同簇的新条目一律剔除**。
    - 每簇仅保留 1 条代表（优先 `accession == cluster_id`，否则字典序首条）。
11. **协变量匹配**：
    - 沿用顺序无关最优 `1:1` 1D caliper 匹配（`|Δlog_len| <= 0.15` within taxonomic domain），目标 `max |SMD| <= 0.10`（如超出须如实报告）。
12. **单次盲测原则**：
    - 新盲测集（`1.1`）与独立标签集（`1.2`）构建并写入 SHA-256 哈希后，所有**冻结模型**统一**只跑一次评估脚本**，输出打 Git tag 永久存档。

---

## D. 变量、冻结模型与统一超参数（Variables & Models）

13. **冻结对比模型（零重新调参、零在测试集上重选层）**：
    - `ESM-2 650M` (`biohub/esm2_t33_650M_UR50D` @ `08e4846e`, 冻结 `L8/33`, 并报 `α≤100` 与 `α≤10000` 两套冻结探针)
    - `ProtT5-XL-U50` (`Rostlab/prot_t5_xl_half_uniref50-enc` @ `94a6abc0`, 冻结 `L6/24`, `α∈{0.01..10000}`)
    - `Ankh-base` (`ElnaggarLab/ankh-base` @ `d99cb6b9`, 冻结层以 `results/stage10_ankh/frozen_layers.json` 为准, `α∈{0.01..10000}`)
    - `SmallCNN_onehot` (`scripts/stage10_small_cnn.py` 在 `main.trainval` 训练的冻结权重，5 种子)
    - `B8_hydro_window`（固定 10 维 Kyte–Doolittle 窗口，零调参）
    - `B2_composition`（21 维）与 `B1_length`（2 维 `make_length_features`）
14. **主要终点（按优先级冻结）**：
    - **P1（对手单特征类 `50/50` AUROC 与配对差）**：`AB vs B_only`（Probe A）、`AB vs A_only`（Probe B）；模型 vs `B8` 与模型 vs `SmallCNN`。
    - **P2（背景负例 `AB vs Neither` 等价检验，TOST）**：各 PLM vs `B8_hydro_window` 与 vs `SmallCNN`。
    - **P3（交叉串扰）**：`B_only vs Neither`（Probe A）、`A_only vs Neither`（Probe B）的 AUROC 与超冻结阈值误报率。
    - **P4（独立真值一致性，`1.2`）**：结构/实验标签子集 vs 预测标签子集上的 `Δ = MAIN − B8` 符号与串扰分档一致性。
15. **统计方法与多重比较**：
    - **2,000 次簇 bootstrap**（`cluster_id` 粒度），同一评估集合上所有模型共用同一批 bootstrap draws。
    - **TOST 等价边界（`2.4`）**：主边界 **`δ = 0.01`**（90% CI 完全落入 `[-0.01, +0.01]` 判统计等价）；敏感性同时报告 `δ = 0.005` 与 `δ = 0.02`。
    - **Meaningful 优势门槛**：`Δ >= 0.02` 且 95% CI 下界 `> 0.005`。
    - **串扰分档**：`<= 0.60` 可接受，`0.60–0.70` 中等，`> 0.70` 失败。
    - **多重比较**：P1/P2 主假设族使用 **Holm 校正**；次要探索分层使用 **BH-FDR**。

---

## E. 样本量、功效门禁与备选降级规则（Power & Contingencies）

16. **功效门禁（Go / No-Go）**：
    - `n >= 400` 纯簇阳性对：允许做出 `δ = 0.01` 的 TOST 统计等价宣称（2,000 次 bootstrap 90% CI 半宽预期 `≈ 0.006–0.010`）。
    - `200 <= n < 400`：允许做主分析与方向/优势检验，**仅报告点估计与 CI，不做 `δ = 0.01` 等效宣称**。
    - `n < 200`（尤其预期 `TM_and_SP_exp_ECO269` 仅 ~25 条）：**仅作描述性方向一致性核验**，明确标注功效不足。
17. **预注册备选规则（Contingency，严禁事后临时改变）**：
    - 截至 dry-run 时 UniProt 在线版本仍为 `2026_04`（未发布 `2026_05`）。因此冻结双轨触发：
      - **轨道 A（优先）**：若提交后 2–8 周内 UniProt 新版本发布且零重叠纯簇 `AB >= 200`，执行 `1.1` 单次盲测。
      - **轨道 B（立即可用兜底）**：若 `AB < 200` 或新版本未发布，先立即执行 **`1.2`（OPM/PDBTM `TM_with_PDB_xref=4,879` / `SP_exp_ECO269=3,756`）** 独立标签评估（严格与 `main.trainval` 零簇重叠，不足时报聚类后实际 `n`），待后续 UniProt 新版达到 `AB >= 200` 后再补充 `1.1`（单独打 tag）。
18. **缺失与异常值处理**：
    - 含非标准氨基酸（非 20 种）或长度超出 `[50, 1022]` 的序列一律在构建期剔除并记录计数。
    - 任何推理出现 `NaN/Inf` 时立即终止并按 `fp16 -> fp32` 自动回退规则记录至 `偏离记录.md`。

---

## F. 透明度与复现承诺（Transparency & Reproducibility）

19. **计算环境与版本锁定**：`Python 3.12.13`, `PyTorch 2.14.1`, `transformers 5.24.1`, `scikit-learn 1.10.0`, `MMseqs2 18-8cc5c`（完整锁定于 `env.lock`）。
20. **代码与哈希归档**：所有构建与评估脚本（`scripts/prep_blind_v2.py`、`scripts/prep_pdbtm_opm.py`）均内置强制 `--osf-url` / `--osf-timestamp` 门禁；原始下载压缩包记录 SHA-256。
21. **偏差管理**：任何对本方案的偏离须先写入 `偏离记录.md`，明确标注发生于看到结果之前或之后，并单独 commit。
22. **已知限制前置声明**：
    - `30%` MMseqs2 划分仍无法阻断 UniRef50 预训练语料重叠，相关结论须结合 `1.2` 独立标签结果解读。
    - OPM/PDBTM 仅覆盖具有实验解析结构的跨膜蛋白，存在**可结晶/可解析膜蛋白选择偏倚**（偏向高稳定或知名家族），需在论文局限节显式披露。
    - ProtT5-XL 与 TMbed/DeepLoc 2.0 共享骨干，因此 `1.2` 结构真值比预测标签更能检验真实物理编码。
23. **负结果发表承诺**：无论新盲测或结构真值结果是否支持预期，所有注册终点（含阴性/冲突结果）均如实写入论文与补充材料。
24. **AI 辅助流程披露**：延续论文 Declarations，如实披露 AI 编码与研究助手参与范围，全部科学决策与最终审核由人类作者 Mamutijiang Saimaiti 负责。
25. **最终签名**：
    - 提交人：Mamutijiang Saimaiti（ORCID: `0009-0002-6208-058X`）
    - OSF v2 URL：`https://osf.io/8tbes/overview`
    - OSF v2 UTC 时间戳：`2026-12-26T09:10:36Z`
