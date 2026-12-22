"""项目唯一配置入口（冻结参数与待定占位符）。

规则：
- 本文件只放 `CLAUDE.md` 第 3 节与 `预注册.md` 已冻结的参数，以及已核实的只读参考表。
- 其他脚本只允许读取本文件，不得在脚本内硬编码冻结参数。
- 2026-12-22 用户“全部授权”并完成阶段 3 预注册后冻结；仅 `FROZEN_LAYER` 留待阶段 5 层扫描在训练/验证集选定后写入。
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
# 已冻结参数（依据 CLAUDE.md 第 3 节、第 6 节 F 与 预注册.md）
# ---------------------------------------------------------------------------
MAIN_SEED = 42
SEEDS = [0, 1, 2, 3, 4]
SMOKE_N = 30

# sklearn 1.10.0 LogisticRegression 写法（penalty 已移除，C 已弃用）
PROBE_ALPHA = 1.0
PROBE_L1_RATIO = 0.0
PROBE_MAX_ITER = 2000
PROBE_CLASS_WEIGHT = "balanced"
ALPHA_GRID = [0.01, 0.1, 1.0, 10.0, 100.0]

MIN_GROUP_PROTEINS = 200
MIN_GROUP_CLUSTERS = 50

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
# 阶段 3 预注册已冻结项（对应 预注册.md v1，2026-12-22）
# ---------------------------------------------------------------------------
EVAL_DESIGN = "four_quadrant"
FEATURE_PAIR = ("ft_transmem", "ft_signal")
FEATURE_PAIR_NAME = "TM_x_SP"
EVIDENCE_LEVEL = "full_swissprot"
UNIPROT_RELEASE = "2026_04"

MODEL_KEY = "650M"
MIN_SEQ_LEN = 50
MAX_SEQ_LEN = 1022
MAX_TOKEN_LEN = 1024

LAYER_SCAN_LAYERS = [0, 8, 16, 25, 33]
FROZEN_LAYER = {"A": 8, "B": 8}  # 阶段 5 层扫描选定（A CV=0.97954, B CV=0.98629）并冻结

POOLING = "mean"
ALT_POOLINGS = ["n_term_70", "max", "oracle_span"]

CLUSTER_TOOL = "mmseqs2"
CLUSTER_MIN_SEQ_ID = 0.3
CLUSTER_COV = 0.8
CLUSTER_COV_MODE = 0

GROUP_SAMPLE_SIZES = {
    "A_only": 2500,
    "B_only": 2500,
    "Neither": 3000,
    "AB": None,  # 取全部纯簇代表（1658）
}
NEITHER_FINAL_NEG_N = 500
VAL_HOLDOUT_FRAC = 0.2

COS_FAILURE_THRESHOLD = 0.8
N_BOOTSTRAP = 2000
N_PERMUTATIONS = 200

SURGERY_THRESHOLDS = {
    "v1_real_ci_lo": 0.20,
    "v1_sham_abs": 0.05,
    "v2_real_ci_lo": 0.20,
    "v2_sham_abs": 0.05,
    "v3_ci_lo": 0.05,
    "v4_ci_lo": 0.75,
}
