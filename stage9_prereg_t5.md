# Stage 9 预注册附录：ProtT5-XL-U50 跨模型家族复现分析

- **文档版本**：v1（冻结于读取任何 ProtT5 `test_AB` 嵌入或指标之前）
- **日期**：2026-12-25
- **作者**：Mamutijiang Saimaiti（Freie Universität Berlin；ORCID: `0009-0002-6208-058X`）
- **OSF 登记 URL**：无分析前外部 OSF 时间戳（仅本地 Git commit `a7958dc` / `6bce634` 留痕；若后续补登 OSF，须标注为“分析完成后事后归档 / post-analysis archive”）
- **OSF 时间戳（UTC）**：无分析前外部 OSF 时间戳（若后续补登 OSF，须标注为“分析完成后事后归档 / post-analysis archive”）

---

## 1. 前置先验声明（Prior-Knowledge Disclosure）

ESM-2 650M 在 `data/splits.json`（含 `test_AB`）上的全部主实验、事后诊断（`B8_hydro_window`、交叉串扰、对手单特征类对照、双特征 `GS` 切除）及扩展实验（OSF `https://osf.io/kxhsp/overview`）均已完成并分析。因此，本阶段（Stage 9）是**预先指定终点的跨模型家族复现（pre-specified-endpoint replication）**，**不是**对 `test_AB` 的首次确证性盲测。本附录在**任何 ProtT5 嵌入抽取及任何 `cache/t5/test_AB/` 读取之前**冻结并提交 Git。

---

## 2. 冻结模型、环境与分词规范

- **模型仓库**：`Rostlab/prot_t5_xl_half_uniref50-enc`
- **完整 revision SHA**：`94a6abc029ae13029317b140b7424e012bf8dfbf`（运行时强制断言 `HfApi().model_info(repo).sha == revision`）
- **架构规格**：`num_layers = 24`（`hidden_states` 共 `25` 项，`0..24`），`hidden_size = 1024`
- **权重与推理精度（dtype）**：
  - 本地 M2 MPS / CPU 默认使用 **`float32`**（将 HF `fp16` 权重显式转为 `fp32` 推理）。
  - 若 100 条冒烟吞吐评估后用户批准切换至 Colab GPU（`cuda`），则 `fp16` 或 `fp32` 选择与平台变更将在全量运行前单独追加至 `偏离记录.md` 及本文件末尾“修订”节。
- **软件环境版本**（锁定于 `env.lock`）：
  - `torch == 2.14.1`
  - `transformers == 5.24.1`
  - `scikit-learn == 1.10.0`
  - `sentencepiece == 0.2.3`（记录于偏离记录 #8）
- **分词规范（`T5Tokenizer`）**：
  - 显式固定 `legacy=True`
  - 序列转大写 `.upper()`
  - 稀有/模糊残基 `U`, `Z`, `O`, `B` 统一映射为 `X`
  - 残基间以单个空格分隔（`" ".join(seq)`）
  - 截断 `max_length=1024`；仅含末尾 `</s>`，无 `<cls>`；运行时断言每条序列有效 token 数 `== len(seq) + 1`

---

## 3. 层网格、池化、划分与探针配置

- **层网格**：`{0, 6, 12, 18, 24}`（严禁沿用 ESM-2 的 `L8`）。
  - 说明：`hidden_states[0]` 为词嵌入输出；`hidden_states[1..23]` 为前 `k` 个 `encoder.block` 输出（**不含** `final_layer_norm`）；`hidden_states[24]` 为完整 24 层**经 `final_layer_norm` 后**的输出。
  - 选层规则：仅在 `main.trainval`（`7,500` 条，复用 `data/splits.json`）上用 5 折 `StratifiedGroupKFold` 分别选出 Probe A（TM）与 Probe B（SP）最优层，写入 `results/stage9_t5/layer_scan.csv` 与 `results/stage9_t5/frozen_layers.json` 并 **commit 冻结后再读取 `test_AB`**。
- **池化方式**：仅对真实残基 token（排除末尾 `</s>` 与 `<pad>`）做均值池化（`mean`），运行时断言每条序列参与平均的 token 数 `== len(seq)`。
- **数据划分与种子**：严格复用 `data/splits.json`（`main.trainval` / `val_holdout` / `test_AB`，零重划）；`MAIN_SEED = 42`，`SEEDS = [0, 1, 2, 3, 4]`。
- **物理隔离路径**：`cache/t5/`（开发集）与 `cache/t5/test_AB/`（终测集，在本附录 commit 前严禁加载或评估）。
- **探针与正则化**：沿用 `experiment.run_probe`（`StandardScaler` + L2 `LogisticRegression`，`class_weight="balanced"`），`alpha` 网格扩展为 **`{0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0}`**（`sklearn 1.10.0` 中 `alpha` 乘 L2 惩罚项，越大正则越强）。
  - 同步在既有 ESM-2 650M L8 缓存上补充同一扩展 `alpha` 网格的敏感性分析，明确标注为**探索性**（不修改 `results/final/`）。
- **基线对比（共用同一 `run_probe` 与划分）**：
  - `B1_length`、`B2_composition`（20-D 氨基酸组成 + `log(length)`）
  - `B3_shuffle_T5`（使用与 `scripts/prep_b3.py` 完全相同的组成保持打乱序列，rng 种子 42，重经 ProtT5 编码）
  - `B8_hydro_window`（固定 10 维 Kyte–Doolittle 疏水窗口基线，零调参）
  - `B5_random_init`（可选 Tier 2：随机初始化 ProtT5-XL 编码器）

---

## 4. 主要与次要终点（按优先级）

所有 AUROC 置信区间均使用 **2,000 次簇 bootstrap**（`cluster_id` 粒度）；所有配对差值 ΔAUROC 共用同一批 bootstrap draws。

1. **E1（主要终点）— 对方单特征类区分 AUROC**：
   - Probe A（TM）：`AB` vs `B_only_val`
   - Probe B（SP）：`AB` vs `A_only_val`
   - 同时报告未匹配与**顺序无关最优 1:1 50/50 caliper 匹配**（`caliper=0.15` within domain，复用 `stage8_wave5_polish._optimal_1d_caliper_match`）；**以最优 50/50 作为判定规则主口径**。
2. **E2（主要终点）— E1 上的配对优势 ΔAUROC [95% CI]**：
   - `MAIN − B8_hydro_window`
   - `MAIN − B2_composition`
   - `MAIN − B3_shuffle_T5`
   - （同步报告 `MAIN − B1_length` 及 `B5` 若运行 Tier 2。）
3. **E3（探索性延续性终点）**：
   - `AB` vs `Neither_final_neg`（全量 1,658 vs 500 + 最优 50/50）
   - 交叉串扰（A 探针对 `B_only_val` vs `Neither_val`；B 探针对 `A_only_val` vs `Neither_val` 的 AUROC 与超冻结阈值比例）
   - 探针方向余弦 `cos(w_A, w_B)`
4. **E4（Tier 1 主要因果终点）— `AB` 蛋白双特征 `GS` 切除**：
   - 复用 `stage8_wave5_ab_ablation.build_ab_ablation_inputs`（`1,631` 条有效 `AB`）与 `stage8_wave5_polish.build_neither_gs_inputs`（`500` 条对称编辑 `Neither`），仅运行冻结层截断前向。
   - Probe A（vs `B_only_val`）：`excise_TM_gs`（目标）vs `excise_SP_gs`（非目标）vs `sham_ab_gs`（假手术）
   - Probe B（vs `A_only_val`）：`excise_SP_gs`（目标）vs `excise_TM_gs`（非目标）vs `sham_ab_gs`（假手术）
   - 同时报告对对称编辑 `Neither` 的对照。

---

## 5. 数值判定规则（冻结，严禁事后修改）

设 E2 最优 50/50 配对差值的 95% CI 下界为 `CI_lo(MAIN−B8)` 与 `CI_lo(MAIN−B2)`；设 E4 目标片段切除造成的 AUROC 下降 `Δ = AUROC(orig_AB) − AUROC(target_excised)` 的 95% CI 下界为 `CI_lo(Δ_E4)`，并同时报告假手术变化 `Δ_sham = AUROC(orig_AB) − AUROC(sham_ab_gs)`（参考阈值 `|Δ_sham| <= 0.05`）：

- **复现成立（Full Replication）**：
  对 **A 和 B 两个探针同时满足**：
  `CI_lo(MAIN−B8) > 0` **AND** `CI_lo(MAIN−B2) > 0` **AND** `CI_lo(Δ_E4) > 0.20`。
- **部分复现（Partial Replication）**：
  不满足“复现成立”，但满足以下任一：
  - 至少一个探针同时满足 `CI_lo(MAIN−B8) > 0`、`CI_lo(MAIN−B2) > 0` 与 `CI_lo(Δ_E4) > 0.20`；**OR**
  - 两个探针均满足 `CI_lo(MAIN−B8) > 0` 与 `CI_lo(MAIN−B2) > 0`，且至少一个探针满足 `CI_lo(Δ_E4) > 0.10`。
- **未复现（Non-Replication）**：
  两个探针均未同时满足 `CI_lo(MAIN−B8) > 0` 与 `CI_lo(MAIN−B2) > 0`；**OR** 两个探针均未满足 `CI_lo(Δ_E4) > 0.10`。

---

## 6. 标签循环论证解释说明

**ProtT5-XL 是 SignalP 6.0、TMbed 等蛋白注释工具的骨干编码器之一**。因此，若 ProtT5 在 E3（`AB vs Neither`）或 E1 上得分高于 ESM-2，不能直接解释为“更深的生物学理解”，必须结合 `ECO:0000255` 自动预测标签占比（TM `99.2%`、SP `95.3%`）讨论**标签循环论证风险**。

---

## 7. 修订记录

- **修订 #1（2026-12-25，全量抽取前，对应 `偏离记录.md` #9）**：
  1. **平台与精度**：经用户批准（“直接用 colab”），全量 ProtT5-XL 抽取由本地 M2 MPS（`fp32`，实测 `1.29 seq/s`）切换至 **Colab NVIDIA T4**，优先使用模型原生 **`fp16`** 权重；运行前先对 10 条 `trainval` 序列与本地 MPS `fp32` 参考做一致性与 NaN 校验（`min_cos_sim >= 0.999` 且无 NaN），若不通过则自动退回 T4 `fp32`。校验结果存入 `results/stage9_t5/parity_t4_vs_mps_fp32.json`。
  2. **T5 回归确认**：用户确认认可 T5 跨设备（本地 Apple M2 CPU fp32 vs Colab T4 缓存）浮点舍入差异（`L0=1.490e-08`，`L8–L33 <= 1.984e-04`，`min_cos >= 0.99999964`），原 `atol=1e-5` 断言记录于 `results/stage9_t5/tests.txt` 未做放宽。
  3. **OSF 登记时间说明**：本附录 Git 冻结提交（`a7958dc`）已严格早于任何 ProtT5 全量抽取；OSF 在线登记由用户于次日早上补办并单独 commit 回填 URL 与 UTC 时间戳。
  4. 层网格、池化、划分、`alpha` 网格、E1–E4 终点与数值判定规则**均未做任何变更**。
- **修订 #2（2026-12-25，报告与透明度校准）**：
  1. **无分析前外部 OSF 时间戳**：Stage 9 仅依赖本地 Git 提交（`a7958dc` → `6bce634`）留痕，无分析前外部 OSF 注册时间戳；论文中统一表述为“本地时间戳的预先指定终点复现（locally timestamped pre-specified endpoints）”。如后续补登 OSF，须明确标注为“分析完成后事后归档（post-analysis archive）”。
  2. **T5 回归措辞校准**：T1–T4 为 `PASS`；T5 在严格 `atol=1e-5` 阈值下于 `L8–L33` 未通过（`FAIL`，仅 `L0=1.490e-08` 通过；`L8–L33 max_abs_diff = 1.192e-05` 至 `1.984e-04`，`min_cos >= 0.99999964`），经跨设备 CPU-vs-CUDA `fp32` 余弦核验后被用户明确**接受（accepted，非 passed）**（`偏离记录.md` #9）。后续跨设备回归测试应在预注册阶段预先将容差设为 `1e-3` 或余弦阈值。
  3. **5 种子稳定性口径**：第 5 节冻结判定规则仅检验 E2 与 E4 下界，不包含 `5-seed SD <= 0.008`；论文中将 5 种子 `test_AB` SD（`E3: A=0.0003, B=0.0019`；`E1: A=0.0076, B=0.0034`）独立列为**事后报告（post-hoc）**。
  4. **等网格跨模型比较与 `FULL_REPLICATION` 解释**：主表 Table 1 与正文 3.4 节并列展示 ESM-2 原网格（`alpha <= 100`）与对齐 ProtT5-XL 的扩展网格（`alpha <= 10000`），明确指出在相同扩展网格下 ESM-2 在两个对手类终点上均优于 ProtT5-XL（TM `0.9357` vs `0.8990`；SP `0.8808` vs `0.8712`），且 `FULL_REPLICATION` 仅检验 E2/E4（不含特异性），复现的是审计发现（包括 Probe A 上更高的串扰 `90.2%` vs `47.2%`）。
- **修订 #3（2026-12-26，SignalP 6.0 骨干事实更正与 `B1_length` 特征对齐）**：
  1. **SignalP 6.0 骨干勘误（对应第 6 节）**：经文献核查，**ProtT5-XL** 是 **TMbed**（Bernhofer & Rost, 2022）及 **DeepLoc 2.0 高精度模型**（Thumuluri et al., 2022；快速版使用 `ESM-1b`）的骨干编码器；而 **SignalP 6.0**（Teufel et al., 2022）采用的是同属 ProtTrans 家族的 BERT 架构编码器（**ProtBERT**，UniRef100 预训练），**并非 ProtT5-XL**。标签循环论证的核心结论不受影响（`ECO:0000255` 预测标签与相关 PLM 骨干仍高度耦合），但正文 3.4 节与 `run_record.json` 均已据此修正。
  2. **`B1_length` 特征定义对齐**：原 `stage9_t5_main.py` 将 `B1_length` 误写为 1 维 `[log(length)]`，与主实验 `experiment.py` / `final_eval.py` 的 2 维 `[length, log(length)]` 不一致。现已统一改为调用 `exp.make_length_features(df)` 并重跑 `stage9_t5_main.py`，使 `E3 full B1_length` 与 Act I `final_metrics.csv`（Probe A `0.6304`、Probe B `0.3222`）对齐；该修改不影响任何非 `B1_length` 指标、E2/E4 或 `FULL_REPLICATION` 判定。
