"""项目唯一配置入口（冻结参数与待定占位符）。

规则：
- 本文件只放 `CLAUDE.md` 第 3 节已冻结的参数，以及已核实的只读参考表。
- 所有标“待用户确认”的项保持 `None`，不得由 AI 自行决定。
- 其他脚本只允许读取本文件，不得在脚本内硬编码冻结参数。
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# 路径常量
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
CACHE_DIR = PROJECT_ROOT / "cache"
TEST_AB_CACHE_DIR = CACHE_DIR / "test_AB"
SURGERY_CACHE_DIR = CACHE_DIR / "surgery"
RESULTS_DIR = PROJECT_ROOT / "results"
FINAL_RESULTS_DIR = RESULTS_DIR / "final"

# ---------------------------------------------------------------------------
# 已冻结参数（依据 CLAUDE.md 第 3 节、第 6 节 F）
# ---------------------------------------------------------------------------
MAIN_SEED = 42
SEEDS = [0, 1, 2, 3, 4]
SMOKE_N = 30

# sklearn 1.10.0 LogisticRegression 写法（penalty 已移除，C 已弃用）
PROBE_ALPHA = 1.0
PROBE_L1_RATIO = 0.0
PROBE_MAX_ITER = 2000
PROBE_CLASS_WEIGHT = "balanced"

MIN_GROUP_PROTEINS = 200

# ---------------------------------------------------------------------------
# 只读参考表：已核实的 ESM-2 仓库与 commit hash（2026-12-22，见 CLAUDE.md 9.1）
# ---------------------------------------------------------------------------
ESM2_MODELS = {
    "8M": {
        "repo": "biohub/esm2_t6_8M_UR50D",
        "num_layers": 6,
        "hidden_size": 320,
        "revision": "c731040fcd8d73dceaa04b0a8e6329b345b0f5df",
    },
    "35M": {
        "repo": "biohub/esm2_t12_35M_UR50D",
        "num_layers": 12,
        "hidden_size": 480,
        "revision": "6fbf070e65b0b7291e7bbcd451118c216cff79d8",
    },
    "150M": {
        "repo": "biohub/esm2_t30_150M_UR50D",
        "num_layers": 30,
        "hidden_size": 640,
        "revision": "a695f6045e2e32885fa60af20c13cb35398ce30c",
    },
    "650M": {
        "repo": "biohub/esm2_t33_650M_UR50D",
        "num_layers": 33,
        "hidden_size": 1280,
        "revision": "08e4846e537177426273712802403f7ba8261b6c",
    },
    "3B": {
        "repo": "biohub/esm2_t36_3B_UR50D",
        "num_layers": 36,
        "hidden_size": 2560,
        "revision": "476b639933c8baad5ad09a60ac1a87f987b656fc",
    },
}

# ---------------------------------------------------------------------------
# 待定冻结项（待用户确认；不得自行填写默认值）
# ---------------------------------------------------------------------------
EVAL_DESIGN = None  # 待用户确认（调研建议：四象限）
FEATURE_PAIR = None  # 待用户确认（候选：ft_transmem x ft_signal 或结构域对）
EVIDENCE_LEVEL = None  # 待用户确认（全量 vs _exp）
MODEL_KEY = None  # 待用户确认（ESM2_MODELS 的键，调研建议主模型 "650M"）
MIN_SEQ_LEN = None  # 待用户确认（建议 50，需用户给出理由）
MAX_SEQ_LEN = None  # 待用户确认（建议 1022，来自 fair-esm extract.py）
LAYER_SCAN_FRACTIONS = None  # 待用户确认（调研建议 [0, 0.25, 0.5, 0.75, 1.0]）
FROZEN_LAYER = None  # 待阶段 5 在训练/验证集选定后冻结
POOLING = None  # 待用户确认（调研建议 "mean"，排除 cls/eos/pad）
ALT_POOLINGS = None  # 待用户确认（情况一预注册备选池化）
CLUSTER_TOOL = None  # 待用户确认（调研建议 "mmseqs2"）
CLUSTER_MIN_SEQ_ID = None  # 待用户确认（调研建议 0.3 或 0.4）
CLUSTER_COV = None  # 待用户确认（调研建议 0.8）
CLUSTER_COV_MODE = None  # 待用户确认（调研建议 0）
COS_FAILURE_THRESHOLD = None  # 待用户确认（调研建议 0.8）
MIN_GROUP_CLUSTERS = None  # 待用户确认
N_BOOTSTRAP = None  # 待用户确认（调研建议 2000）
