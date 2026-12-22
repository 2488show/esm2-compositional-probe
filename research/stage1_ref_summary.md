# 阶段 1 总结：参考项目 `taodor24/esm2-composition-probe`（@`689635f7`）复现与对比

> 复现日期：2026-12-22
> 复现环境：本机 `.venv`（`Python 3.12.13`、`torch 2.14.1`、`transformers 5.24.1`、`scikit-learn 1.10.0`）；原仓库 `embed.py` 本身只用 CPU，故未改动其核心代码。因 `.venv` 未经批准安装 `matplotlib`，复现入口跳过两张 PNG 绘图，其余下载、embedding 计算、探针训练与全部 CSV 输出均从零重跑。
> 原始结果：`ref/esm2-composition-probe/results/*.csv`（不入库）
> 本次复现结果：`results/stage1_ref_repro/*.csv`、`results/stage1_ref_repro/comparison.csv`

---

## 1. 它在问什么、怎么答

- **问题**：ESM-2 在蛋白亚细胞定位分类上的高分，有多少只是“氨基酸组成”或“蛋白家族记忆”造成的？
- **数据**：UniProt Swiss-Prot（`reviewed:true`）人类蛋白（`organism_id:9606`），长度 `50–1022`，仅保留 20 种标准氨基酸并按完全相同序列去重。
- **正负例**（二分类，无 A+B 组，无 Neither 组）：
  - `0` = `Nucleus`（仅提及核定位）
  - `1` = `Cell membrane` 或 `Plasma membrane`（仅提及膜定位）
  - 同时提及两者或两者均无的蛋白丢弃。
- **模型**：仅用最小模型 `facebook/esm2_t6_8M_UR50D`（320 维），**只取最后一层**，排除 `<cls>/<eos>/<pad>` 后平均池化。
- **分类器**：`StandardScaler`（仅训练折 fit）+ `LogisticRegression(max_iter=2000)`，5 个随机种子（`0–4`），两种 80/20 划分（随机分层 `random` vs 按 UniProt `protein_families` 字符串分组 `family`）。
- **五种表示**：
  - **A**：氨基酸组成（20 维频率 + `log(length)`，共 21 维）
  - **B**：ESM-2 embedding（320 维）
  - **C**：ESM-2 残差化（每维 ESM 对 A 做线性回归，**仅在训练折 fit**，两侧减去预测值，320 维）
  - **D**：仅 `log(length)`（1 维）
  - **E**：A + C 拼接（341 维）
- **为什么 E 不会超过 B**：C 是 B 在训练折上线性投影掉 A 后的残差，因此 `span(A, C) = span(A, B)`；对线性分类器而言，在 `[A, C]` 上拟合能表达与 `[A, B]` 相同的函数族，所以 E 基本不可能带来额外信息，只能说明 ESM-2 已经包含了氨基酸组成的线性信号。

---

## 2. 复现结果对比（容差 `< 0.02`）

### 2.1 数据集与家族统计变化

UniProt 为动态数据库，本次下载（2026-12-22）与作者运行（2026-08）之间有少量新增/修订条目：

| 指标 | 原仓库 (`results/dataset_stats.csv`) | 本次复现 (`results/stage1_ref_repro/dataset_stats.csv`) | 变化 |
| --- | ---: | ---: | ---: |
| `n_raw_total` | 20,431 | 20,429 | -2 |
| `n_dropped_ambiguous` | 321 | 320 | -1 |
| `n_dropped_neither` | 11,201 | 11,179 | -22 |
| `n_dropped_length_or_nonstandard_aa` | 1,084 | 1,088 | +4 |
| `n_dropped_duplicate_sequence` | 23 | 23 | 0 |
| `n_kept_final` | 7,802 | 7,819 | +17 |
| `n_nucleus` / `n_membrane` | 4,730 / 3,072 | 4,741 / 3,078 | +11 / +6 |
| `majority_class_fraction` | 0.6063 | 0.6063 | 0.0000 |
| `n_distinct_families` | 4,393 | 4,405 | +12 |
| `frac_proteins_in_family_size_ge2` | 0.5328 | 0.5325 | -0.0003 |
| `mean_frac_test_with_same_family_in_train_random_split` | 0.5153 | 0.5139 | -0.0014 |
| `residual_r2` 中位数（`> 0.5` 占比） | 0.4664（40.00%） | 0.4789（41.88%） | +0.0125 |

### 2.2 十组主指标对比（5 种子均值 ROC-AUC，`comparison.csv`）

| split | representation | 原均值 AUC `[min, max]` | 复现均值 AUC `[min, max]` | 差值 (`repro - orig`) | `abs_diff` | `< 0.02` |
| --- | --- | --- | --- | ---: | ---: | :---: |
| family | `A_composition` | 0.8842 [0.8610, 0.9140] | 0.8648 [0.8501, 0.8795] | -0.019448 | 0.019448 | 通过 |
| family | `B_esm` | 0.9522 [0.9385, 0.9648] | 0.9375 [0.9251, 0.9547] | -0.014695 | 0.014695 | 通过 |
| family | `C_esm_residualized` | 0.8286 [0.8082, 0.8504] | 0.8173 [0.8005, 0.8443] | -0.011364 | 0.011364 | 通过 |
| family | `D_length_only` | 0.5106 [0.4505, 0.5576] | 0.4976 [0.4793, 0.5113] | -0.012984 | 0.012984 | 通过 |
| family | `E_composition_plus_residual` | 0.9520 [0.9365, 0.9606] | 0.9367 [0.9219, 0.9520] | -0.015291 | 0.015291 | 通过 |
| random | `A_composition` | 0.9009 [0.8899, 0.9131] | 0.9019 [0.8958, 0.9132] | +0.001021 | 0.001021 | 通过 |
| random | `B_esm` | 0.9739 [0.9730, 0.9761] | 0.9729 [0.9695, 0.9755] | -0.001049 | 0.001049 | 通过 |
| random | `C_esm_residualized` | 0.8360 [0.8241, 0.8408] | 0.8390 [0.8261, 0.8554] | +0.002937 | 0.002937 | 通过 |
| random | `D_length_only` | 0.5475 [0.5306, 0.5580] | 0.5408 [0.5252, 0.5545] | -0.006667 | 0.006667 | 通过 |
| random | `E_composition_plus_residual` | 0.9740 [0.9722, 0.9770] | 0.9735 [0.9713, 0.9756] | -0.000482 | 0.000482 | 通过 |

- **全局最大绝对差**：`0.019448`（10 组**全部 `< 0.02`**，复现通过）。
- **差值来源观察**：`random` 划分下 5 组差值均在 `0.0005–0.0067` 之间，高度吻合；`family` 划分下整体下移约 `0.011–0.019`，主要因为 UniProt 增加了 17 条蛋白 / 12 个家族，`GroupShuffleSplit` 的家族分折发生了变化（大族 GPCR/KRAB 等是否落入测试集对 AUC 影响明显）。

### 2.3 配对差值对比（`representation_diffs.csv`，5 种子均值）

| split | 对比 | 原均值差值 `[95% CI]` | 复现均值差值 `[95% CI]` | `abs_diff` |
| --- | --- | --- | --- | ---: |
| family | `B - A` | 0.068 [0.049, 0.087] | 0.073 [0.053, 0.094] | 0.004914 |
| family | `B - C` | 0.123 [0.104, 0.143] | 0.120 [0.100, 0.141] | 0.003143 |
| family | `C - D` | 0.318 [0.278, 0.358] | 0.320 [0.278, 0.360] | 0.001275 |
| random | `B - A` | 0.073 [0.059, 0.089] | 0.071 [0.057, 0.086] | 0.001951 |
| random | `B - C` | 0.138 [0.120, 0.157] | 0.134 [0.116, 0.153] | 0.003840 |
| random | `C - D` | 0.288 [0.252, 0.325] | 0.298 [0.261, 0.335] | 0.009842 |

结论方向完全复现：去除线性可由氨基酸组成预测的部分后，C 仍远高于仅长度基线 D，且 B 优于 A 的差值在两种划分下 CI 均不含 0。

---

## 3. 它的结论、不能说明什么、和我们项目的本质差别

- **它的结论**：在人类核 vs 膜定位任务上，ESM-2（8M）除了氨基酸组成外，还带有明显的非组成线性信号（`C = 0.836` 远高于 `D = 0.548`）。
- **它不能说明什么（作者自写局限）**：
  1. 家族分组只用了 UniProt 的 `protein_families` 字符串，**没做 MMseqs2 30% 序列一致性聚类**；
  2. 只跑了最小模型 8M 的最后一层；
  3. 只做了线性残差化，无法去掉组成与 embedding 之间的非线性关系；
  4. 单一任务（核 vs 膜）、单一物种（人类）；
  5. UniProt 注释本身部分来自计算预测。
- **和我们项目的本质差别**：
  - 它的“composition”是 **氨基酸组成（amino-acid composition）**，不是我们的 **特征组合泛化（compositional generalization）**。
  - 它是普通的二分类（核 vs 膜），**没有**四象限（A-only / B-only / A+B / Neither），也没有未见组合测试集 `A+B`，更没有跨膜/信号肽标签。

---

## 4. 可借用 vs 绝对不能借用的部分

- **可直接借用的三段代码思路**：
  1. `embed.py::_embed_batch`：排除 `<cls>/<eos>/<pad>` 特殊符号的平均池化（本项目改用 `CLAUDE.md` 9.1 已核实的显式 mask 写法，并加 `.upper()` 与长度断言）。
  2. `embed.py::compute_or_load_embeddings`：以 `accession` 为键缓存并按 DataFrame 顺序重排，杜绝错位。
  3. `experiment.py::residualize`：只在训练折 `fit` 回归器再 `transform` 两侧（杜绝 L1.2 预处理泄漏）。
- **绝对不能借用的部分**：
  1. 它的实验设计（二分类无 Neither 组、无 A+B 测试集）；
  2. 默认只用 `8M` 和最后一层（本项目模型尺寸与层扫描均为待用户确认的冻结区项，`config.py` 保持未改）；
  3. 用 `protein_families` 字符串代替序列一致性聚类（本项目计划用 MMseqs2 按簇划分）。
