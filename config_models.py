"""Stage 9 external model configuration (kept strictly separate from frozen config.py).

Does NOT modify config.py. Re-exports shared split/seed/bootstrap constants read-only.
"""

from __future__ import annotations

import config

MAIN_SEED = config.MAIN_SEED
SEEDS = list(config.SEEDS)
N_BOOTSTRAP = config.N_BOOTSTRAP
MIN_SEQ_LEN = config.MIN_SEQ_LEN
MAX_SEQ_LEN = config.MAX_SEQ_LEN
MAX_TOKEN_LEN = config.MAX_TOKEN_LEN

PROTT5_MODEL = {
    "key": "prot_t5_xl_u50",
    "repo": "Rostlab/prot_t5_xl_half_uniref50-enc",
    "revision": "94a6abc029ae13029317b140b7424e012bf8dfbf",
    "num_layers": 24,
    "hidden_size": 1024,
    "tokenizer_legacy": True,
    "default_dtype": "float32",
}

T5_LAYER_GRID = [0, 6, 12, 18, 24]
T5_ALPHA_GRID = [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0]

T5_CACHE_DIR = config.CACHE_DIR / "t5"
T5_TEST_AB_CACHE_DIR = T5_CACHE_DIR / "test_AB"
T5_SURGERY_CACHE_DIR = T5_CACHE_DIR / "surgery"
T5_RESULTS_DIR = config.RESULTS_DIR / "stage9_t5"

# Exact frozen SHA-256 of ESM-2 reference files read-only
ESM2_REF_DEV_H5 = (
    config.CACHE_DIR
    / f"esm2_t33_650M_UR50D_{config.ESM2_MODELS['650M']['revision'][:8]}_len50-1022_mean_trainval.h5"
)

# Stage 10 third model family: Ankh-base (Elnaggar et al., 2023; T5 encoder, 48 layers, d=768)
ANKH_MODEL = {
    "key": "ankh_base",
    "repo": "ElnaggarLab/ankh-base",
    "revision": "d99cb6b966530dfc2ae96bc69d9255c2a07308b0",
    "num_layers": 48,
    "hidden_size": 768,
    "default_dtype": "float32",
}

ANKH_LAYER_GRID = [0, 12, 24, 36, 48]
ANKH_ALPHA_GRID = [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0]

ANKH_CACHE_DIR = config.CACHE_DIR / "ankh"
ANKH_TEST_AB_CACHE_DIR = ANKH_CACHE_DIR / "test_AB"
ANKH_SURGERY_CACHE_DIR = ANKH_CACHE_DIR / "surgery"
ANKH_RESULTS_DIR = config.RESULTS_DIR / "stage10_ankh"
