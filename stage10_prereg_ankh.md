# Stage 10 预注册附录：Ankh-base 第三独立模型家族复现分析

- **文档版本**：v1（冻结于下载任何 Ankh 权重、抽取任何嵌入或读取任何 `test_AB` 指标之前）
- **日期**：2026-12-26
- **作者**：Mamutijiang Saimaiti（Freie Universität Berlin；ORCID: `0009-0002-6208-058X`）
- **时间戳性质**：**本地 Git 时间戳的预先指定终点复现（locally timestamped pre-specified endpoints）**，无分析前外部 OSF 时间戳（若后续补登 OSF，须明确标注为“分析完成后事后归档 / post-analysis archive”）。

---

## 1. 前置先验声明（Prior-Knowledge Disclosure）

ESM-2 `650M` 主实验与扩展实验（OSF `https://osf.io/kxhsp/overview`）、ProtT5-XL 跨家族复现（`stage9_prereg_t5.md`）以及 Stage 10 本地补充分析（小 1D-CNN、生物学错误案例分析、跨方向 LEACE 擦除）均已完成或已启动。因此，本阶段（Stage 10 Ankh-base）是**本地时间戳的预先指定终点跨家族复现**，**不是**对 `test_AB` 的首次盲测确证。

---

## 2. 冻结模型、分词与跨设备容差

- **模型仓库**：`ElnaggarLab/ankh-base`
- **完整 revision SHA**：`d99cb6b966530dfc2ae96bc69d9255c2a07308b0`（运行时强制断言 `HfApi().model_info(repo).sha == revision`）
- **架构规格**：`T5EncoderModel`，`num_layers = 48`（`hidden_states` 共 `49` 项，`0..48`），`hidden_size = 768`
- **推理精度**：优先 Colab T4 `float16`（运行前对 10 条 `trainval` 序列与本地 M2 MPS `float32` 做 NaN/Inf 与余弦核验；若任一层存在 NaN/Inf 或 `min_cos < 0.9999`，自动回退至 `float32` 并记账）。
- **分词规范**：使用 `AutoTokenizer.from_pretrained(repo, revision=...)`，序列转大写、`[UZOB] -> X`，以字符列表形式传参 `is_split_into_words=True`（官方 Ankh 推荐用法）；无 `<cls>`，仅含末尾 `</s>`；运行时断言有效残基 token 数 `== len(seq)` 且末尾为 `</s>`。
- **事前冻结的跨设备回归容差**（吸取 Stage 9 T5 教训）：
  - 同一模型跨设备（CPU vs MPS / CUDA，同 `fp32`）容差：**`max_abs_diff <= 1e-3` AND `min_cos_sim >= 0.9999`**。
  - 层截断前向与完整前向一致性容差：**`max_abs_diff <= 1e-5`**。

---

## 3. 层网格、池化、划分与统一正则网格

- **层网格**：`{0, 12, 24, 36, 48}`（严禁直接沿用 ESM-2 `L8` 或 ProtT5 `L6`）。
  - 仅在 `main.trainval`（`7,500` 条）上通过 5 折 `StratifiedGroupKFold` 为 Probe A（TM）与 Probe B（SP）各自选层，写入 `results/stage10_ankh/layer_scan.csv` 与 `frozen_layers.json` 并 **commit 冻结后再读取 `cache/ankh/test_AB/`**。
- **池化方式**：仅对真实残基 token（排除末尾 `</s>` 与 `<pad>`）做均值池化。
- **数据划分与种子**：严格复用 `data/splits.json`；`MAIN_SEED = 42`，`SEEDS = [0, 1, 2, 3, 4]`。
- **统一正则网格**：`alpha ∈ {0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0}`（与 ProtT5-XL 及 ESM-2 扩展敏感性网格完全一致；`sklearn 1.10.0` 中 `alpha` 乘 L2 惩罚项）。
- **物理隔离路径**：`cache/ankh/`（开发集）、`cache/ankh/test_AB/`（终测集）、`cache/ankh/surgery/`（E4 切除）。

---

## 4. 终点与数值判定规则（与 Stage 9 完全一致，冻结）

所有区间采用 **2,000 次簇 bootstrap**，配对差共用同一批 draws：

1. **E1（主要）**：对手单特征类区分 AUROC（Probe A: `AB vs B_only_val`；Probe B: `AB vs A_only_val`），同时报告未匹配与顺序无关最优 `1:1` `50/50` caliper 匹配（主口径）。
2. **E2（主要）**：E1 最优 `50/50` 上 `MAIN_ankh − B8_hydro_window`、`MAIN_ankh − B2_composition`、`MAIN_ankh − B3_shuffle_Ankh`、`MAIN_ankh − B1_length`（2 维 `exp.make_length_features`）配对差值 `[95% CI]`。
3. **E3（探索性）**：`AB vs Neither_final_neg`（全量 + 最优 `50/50`）、交叉串扰（对方单特征类 vs `Neither_val` 的 AUROC 与超冻结阈值比例）、`cos(w_A, w_B)`。
4. **E4（Tier 1 因果）**：`1,631` 条 `AB` 双特征 `GS` 切除 vs 对手单特征类与对称编辑 `Neither`（仅冻结层截断前向）。
5. **事后报告**：5 种子 `test_AB` `E3` 与 `E1` 稳定性（**不纳入**下方冻结判定规则）。

**判定规则**（只检验 E2 与 E4，不含特异性——须在报告中明说“复现的是审计发现，包括串扰”）：
- **复现成立（`FULL_REPLICATION`）**：A 和 B 两个探针同时满足 `CI_lo(MAIN−B8) > 0` AND `CI_lo(MAIN−B2) > 0` AND `CI_lo(Δ_E4) > 0.20`。
- **部分复现（`PARTIAL_REPLICATION`）**：不满足全成立，但至少一个探针同时满足上述三条，或双探针满足 E2 且至少一探针 `CI_lo(Δ_E4) > 0.10`。
- **未复现（`NON_REPLICATION`）**：双探针均未同时满足 E2 两条，或双探针均未满足 `CI_lo(Δ_E4) > 0.10`。

---

## 5. 修订记录

- **修订 #1（2026-12-26，权重抽取前）**：在 `transformers 5.24.1` 中，`AutoTokenizer.from_pretrained("ElnaggarLab/ankh-base")` 会包装为 `T5Tokenizer` 并在每个字符前插入映射为 `<unk>`（id=`2`）的 `▁` token（长度变为 `2L+1`）。经直接核查官方 `tokenizer.json`（`pre_tokenizer=None, normalizer=None`），改为 `PreTrainedTokenizerFast(tokenizer_file=hf_hub_download(..., "tokenizer.json"), pad_token="<pad>", eos_token="</s>", unk_token="<unk>")`，确保 `"MACDEF"` 编码为精确 `[19, 3, 22, 10, 9, 15, 1]`（零 `<unk>`，有效长度严格为 `len(seq)+1`）。层网格、池化、正则网格与 E1–E4 判据均未变更。
- **修订 #2（2026-12-26，T3 核验后、全量抽取前）**：Ankh-base 未归一化中间层激活幅值极大（`L12=61,280`, `L24=81,581`, **`L36=406,842`**, 远超 `fp16` 上限 `65,504`）。因此：(1) 全量抽取**强制使用 `float32`**；(2) T3 绝对阈值 `max_abs_diff <= 1e-3` 在 `L12/L24/L36` 为 `FAIL`（`1.17e-2 / 7.81e-3 / 3.44e-1`），但相对误差 **`rel_diff <= 1.53e-6`**、**`min_cos >= 0.99999982`**，按 `float32` 数值精度明确**接受（accepted，非 passed）**。不修改任何层网格或 E1–E4 判据。
