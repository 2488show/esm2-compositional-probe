"""Stage 10 Task 1 [1.4]: Parameter-Matched Supervised Small 1D-CNN Baseline (from scratch on 20-AA one-hot).

Architectural discipline:
  - Input: 20-AA one-hot (B, 20, L) with boolean residue mask (strictly excluding pad).
  - Model: Conv1d(20, C, kernel_size=19, padding=9) -> ReLU -> masked global (mean || max) -> Dropout(0.1) -> Linear(2C, 1)
    Exact parameter counts:
      * C=4 -> 20*4*19 + 4 + 8*1 + 1 = 1,533 params (~1.2x ESM-2 650M linear probe's 1,281 params)
      * C=8 -> 20*8*19 + 8 + 16*1 + 1 = 3,065 params (~2.4x ESM-2 650M linear probe's 1,281 params)
  - Selection: STRICTLY 5-fold StratifiedGroupKFold on main.trainval (4,000 seqs per probe; zero test_AB access).
    Grid: C in {4, 8}, weight_decay in {1e-4, 1e-3, 1e-2}; AdamW(lr=3e-3, cosine, 25 epochs, batch_size=64).
  - Threshold: MCC-optimal on 5-fold OOF probabilities (exact same rule as experiment.py).
  - Evaluation (2,000 shared cluster-bootstrap draws):
    * E1: opposing single-feature class (unmatched + optimal 50/50) with paired delta vs
          ESM2_L8_a100, ESM2_L8_a1000, ProtT5_L6, and B8_hydro_window.
    * E3: AB vs Neither_final_neg (full + optimal 50/50) + cross-feature bleed (other_1feat vs Nval).
    * E4: AB dual-feature GS excision (1,631) vs opposing class & untouched / symmetric GS-edited Neither.
    * Five-seed stability (seeds 0..4) on E3 and E1.

Outputs under results/stage10_small_cnn/.
"""

from __future__ import annotations

import datetime
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, matthews_corrcoef, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
import config_models as cm
import experiment as exp
from embed import load_h5_aligned
from stage8_wave1_diagnostics import _load_all_splits, _main_h5_paths, make_hydro_window_features
from stage8_wave5_ab_ablation import build_ab_ablation_inputs
from stage8_wave5_polish import _optimal_1d_caliper_match, build_neither_gs_inputs

OUT_DIR = config.RESULTS_DIR / "stage10_small_cnn"
S5_PROBES = config.RESULTS_DIR / "stage5_probes" / "frozen_probes.joblib"
S9_PROBES = cm.T5_RESULTS_DIR / "frozen_probes_t5.joblib"
T5_DEV_H5 = cm.T5_CACHE_DIR / "t5_trainval.h5"
T5_TEST_H5 = cm.T5_TEST_AB_CACHE_DIR / "t5_test_AB.h5"

AA_LIST = "ACDEFGHIKLMNPQRSTVWY"
AA2IDX = {c: i for i, c in enumerate(AA_LIST)}
KERNEL_SIZE = 19
EPOCHS = 25
BATCH_SIZE = 64
LR = 3e-3
C_GRID = [4, 8]
WD_GRID = [1e-4, 1e-3, 1e-2]


def _pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class SmallOneHotCNN(nn.Module):
    def __init__(self, channels: int = 4, kernel_size: int = KERNEL_SIZE, dropout: float = 0.1):
        super().__init__()
        self.conv = nn.Conv1d(20, channels, kernel_size=kernel_size, padding=kernel_size // 2)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(2 * channels, 1)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # x: (B, 20, L), mask: (B, L) bool True for valid residues
        h = F.relu(self.conv(x))  # (B, C, L)
        m = mask.unsqueeze(1).to(h.dtype)
        h_mean = (h * m).sum(dim=2) / m.sum(dim=2).clamp(min=1.0)
        h_masked = h.masked_fill(~mask.unsqueeze(1), -1e9)
        h_max = h_masked.max(dim=2).values
        feat = self.drop(torch.cat([h_mean, h_max], dim=1))
        return self.head(feat).squeeze(-1)


def _count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _encode_batch(seqs: list[str], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    B = len(seqs)
    max_len = max(len(s) for s in seqs)
    # Pad tensor in numpy for speed on MPS/CPU
    X = np.zeros((B, 20, max_len), dtype=np.float32)
    M = np.zeros((B, max_len), dtype=bool)
    for i, s_raw in enumerate(seqs):
        s = str(s_raw).upper()
        n = len(s)
        M[i, :n] = True
        for j, ch in enumerate(s):
            idx = AA2IDX.get(ch)
            if idx is not None:
                X[i, idx, j] = 1.0
    return torch.from_numpy(X).to(device), torch.from_numpy(M).to(device)


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _train_one(
    seqs_tr: list[str],
    y_tr: np.ndarray,
    channels: int,
    weight_decay: float,
    seed: int,
    device: torch.device,
    epochs: int = EPOCHS,
) -> SmallOneHotCNN:
    _set_seed(seed)
    model = SmallOneHotCNN(channels=channels).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.BCEWithLogitsLoss()

    n = len(seqs_tr)
    order_rng = np.random.default_rng(seed)
    model.train()
    for _ in range(epochs):
        perm = order_rng.permutation(n)
        for st in range(0, n, BATCH_SIZE):
            idx = perm[st : st + BATCH_SIZE]
            b_seqs = [seqs_tr[i] for i in idx]
            xb, mb = _encode_batch(b_seqs, device)
            yb = torch.from_numpy(y_tr[idx].astype(np.float32)).to(device)
            opt.zero_grad(set_to_none=True)
            logits = model(xb, mb)
            loss = loss_fn(logits, yb)
            loss.backward()
            opt.step()
        sched.step()
    model.eval()
    return model


@torch.no_grad()
def _predict_probs(model: SmallOneHotCNN, seqs: list[str], device: torch.device, bs: int = 128) -> np.ndarray:
    model.eval()
    out = np.zeros(len(seqs), dtype=np.float64)
    # Sort by length for minimal padding
    order = np.argsort([len(s) for s in seqs])
    for st in range(0, len(seqs), bs):
        idx = order[st : st + bs]
        b_seqs = [seqs[i] for i in idx]
        xb, mb = _encode_batch(b_seqs, device)
        probs = torch.sigmoid(model(xb, mb)).float().cpu().numpy()
        out[idx] = probs
    return out


def _select_mcc_threshold(y: np.ndarray, probs: np.ndarray) -> float:
    best_t, best_m = 0.5, -2.0
    for t in np.linspace(0.05, 0.95, 181):
        m = float(matthews_corrcoef(y, (probs >= t).astype(int)))
        if m > best_m:
            best_m = m
            best_t = float(t)
    return best_t


def _paired_summary(y: np.ndarray, s_ref: np.ndarray, s_other: np.ndarray, draws: list[np.ndarray]) -> dict:
    a0 = float(roc_auc_score(y, s_ref))
    a1 = float(roc_auc_score(y, s_other))
    b0 = exp.boot_metrics(y, s_ref, draws)
    b1 = exp.boot_metrics(y, s_other, draws)
    diff = b1 - b0  # other minus SmallCNN
    return {
        "cnn_auroc": round(a0, 4),
        "other_auroc": round(a1, 4),
        "other_ci_lo": round(float(np.percentile(b1, 2.5)), 4),
        "other_ci_hi": round(float(np.percentile(b1, 97.5)), 4),
        "other_minus_cnn": round(a1 - a0, 4),
        "diff_ci_lo": round(float(np.percentile(diff, 2.5)), 4),
        "diff_ci_hi": round(float(np.percentile(diff, 97.5)), 4),
    }


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = _pick_device()
    print(f"[INFO] Stage 10 Small 1D-CNN running on device={device}")

    dev_df, te_df, splits = _load_all_splits()
    tr_set = set(splits["splits"]["main"]["trainval"])
    va_set = set(splits["splits"]["main"]["val_holdout"])
    te_ab_accs = list(splits["test_AB"]["AB"])
    te_neg_accs = list(splits["test_AB"]["Neither_final_neg"])
    by_te = te_df.set_index("accession")

    ab_df = by_te.loc[te_ab_accs].reset_index()
    nte_df = by_te.loc[te_neg_accs].reset_index()
    nva_df = dev_df[(dev_df["accession"].isin(va_set)) & (dev_df["group"] == "Neither")].sort_values("accession").reset_index(drop=True)
    opp_dfs = {
        "A": dev_df[(dev_df["accession"].isin(va_set)) & (dev_df["group"] == "B_only")].sort_values("accession").reset_index(drop=True),
        "B": dev_df[(dev_df["accession"].isin(va_set)) & (dev_df["group"] == "A_only")].sort_values("accession").reset_index(drop=True),
    }

    # Reference frozen models
    esm_dev_h5, esm_te_h5, _, _ = _main_h5_paths()
    p_esm100 = joblib.load(S5_PROBES)
    p_t5 = joblib.load(S9_PROBES)
    p_esm1000: dict[str, object] = {}
    p_b8: dict[str, object] = {}

    cv_rows = []
    best_cfg: dict[str, dict] = {}
    cnn_main: dict[str, SmallOneHotCNN] = {}
    cnn_seeds: dict[str, list[SmallOneHotCNN]] = {"A": [], "B": []}

    for probe, pos_grp in (("A", "A_only"), ("B", "B_only")):
        sub = dev_df[(dev_df["accession"].isin(tr_set)) & (dev_df["group"].isin([pos_grp, "Neither"]))].sort_values("accession").reset_index(drop=True)
        seqs_tr = sub["sequence"].tolist()
        y_tr = (sub["group"] == pos_grp).astype(int).to_numpy()
        g_tr = sub["cluster_id"].to_numpy()

        # Fit comparator ESM2 alpha=1000 and B8 strictly on main.trainval
        X_e = load_h5_aligned(esm_dev_h5, sub["accession"].tolist(), 8)
        p_esm1000[probe] = exp.run_probe(X_e, y_tr, g_tr, X_e[:10], y_tr[:10], alpha_grid=[1000.0], seed=config.MAIN_SEED)["pipe"]
        X_b8 = make_hydro_window_features(seqs_tr)
        p_b8[probe] = exp.run_probe(X_b8, y_tr, g_tr, X_b8[:10], y_tr[:10], alpha_grid=list(config.ALPHA_GRID), seed=config.MAIN_SEED)["pipe"]

        # 5-fold StratifiedGroupKFold CV for SmallOneHotCNN
        sgkf = StratifiedGroupKFold(n_splits=5)
        folds = list(sgkf.split(np.zeros(len(y_tr)), y_tr, g_tr))
        best_auc = -1.0
        for C in C_GRID:
            n_params = _count_params(SmallOneHotCNN(channels=C))
            for wd in WD_GRID:
                oof = np.zeros(len(y_tr), dtype=np.float64)
                for fi, (itr, iva) in enumerate(folds):
                    m_fold = _train_one(
                        [seqs_tr[i] for i in itr], y_tr[itr], C, wd,
                        seed=config.MAIN_SEED + fi, device=device,
                    )
                    oof[iva] = _predict_probs(m_fold, [seqs_tr[i] for i in iva], device)
                cv_auc = float(roc_auc_score(y_tr, oof))
                thr = _select_mcc_threshold(y_tr, oof)
                cv_rows.append({
                    "probe": probe, "channels": C, "n_params": n_params,
                    "weight_decay": wd, "cv_oof_auroc": round(cv_auc, 6), "oof_mcc_thr": round(thr, 4),
                })
                print(f"[CV] Probe {probe} C={C} ({n_params}p) wd={wd:g} | OOF AUROC={cv_auc:.5f} | thr={thr:.3f}")
                if cv_auc > best_auc:
                    best_auc = cv_auc
                    best_cfg[probe] = {"channels": C, "n_params": n_params, "weight_decay": wd, "cv_oof_auroc": round(cv_auc, 6), "threshold": round(thr, 4)}

        bc = best_cfg[probe]
        print(f"[BEST] Probe {probe}: {bc}")
        cnn_main[probe] = _train_one(seqs_tr, y_tr, bc["channels"], bc["weight_decay"], seed=config.MAIN_SEED, device=device)
        for s in config.SEEDS:
            cnn_seeds[probe].append(_train_one(seqs_tr, y_tr, bc["channels"], bc["weight_decay"], seed=s, device=device))

    pd.DataFrame(cv_rows).to_csv(OUT_DIR / "cv_selection.csv", index=False)

    # Helper scorers for comparators
    def _score_comparator(probe: str, key: str, df_sub: pd.DataFrame, is_test: bool) -> np.ndarray:
        if key == "SmallCNN_onehot":
            return _predict_probs(cnn_main[probe], df_sub["sequence"].tolist(), device)
        if key == "ESM2_L8_a100":
            X = load_h5_aligned(esm_te_h5 if is_test else esm_dev_h5, df_sub["accession"].tolist(), 8)
            return p_esm100[probe]["pipe"].predict_proba(X)[:, 1]
        if key == "ESM2_L8_a1000":
            X = load_h5_aligned(esm_te_h5 if is_test else esm_dev_h5, df_sub["accession"].tolist(), 8)
            return p_esm1000[probe].predict_proba(X)[:, 1]
        if key == "ProtT5_L6":
            X = load_h5_aligned(T5_TEST_H5 if is_test else T5_DEV_H5, df_sub["accession"].tolist(), 6)
            return p_t5[probe]["pipe"].predict_proba(X)[:, 1]
        if key == "B8_hydro_window":
            X = make_hydro_window_features(df_sub["sequence"].tolist())
            return p_b8[probe].predict_proba(X)[:, 1]
        raise ValueError(key)

    # ---------- E1: Opposing single-feature class ----------
    e1_rows = []
    for probe, other_lbl in (("A", "B_only_val"), ("B", "A_only_val")):
        opp_df = opp_dfs[probe]
        mp, mn, mm = _optimal_1d_caliper_match(ab_df, opp_df, 0.15)
        for regime, p_df, n_df, smd_val in (("unmatched", ab_df, opp_df, np.nan), ("optimal_50_50", mp, mn, mm["max_abs_smd_after"])):
            y_e = np.concatenate([np.ones(len(p_df), dtype=int), np.zeros(len(n_df), dtype=int)])
            g_e = np.concatenate([p_df["cluster_id"].to_numpy(), n_df["cluster_id"].to_numpy()])
            draws_e = exp.cluster_bootstrap_indices(g_e, y_e, config.N_BOOTSTRAP, config.MAIN_SEED)
            s_cnn = np.concatenate([_score_comparator(probe, "SmallCNN_onehot", p_df, True), _score_comparator(probe, "SmallCNN_onehot", n_df, False)])
            bc_arr = exp.boot_metrics(y_e, s_cnn, draws_e)
            e1_rows.append({
                "probe": probe, "comparison": f"AB_vs_{other_lbl}", "regime": regime,
                "n_pos": len(p_df), "n_neg": len(n_df), "max_abs_smd": smd_val,
                "model": "SmallCNN_onehot", "auroc": round(float(roc_auc_score(y_e, s_cnn)), 4),
                "ci_lo": round(float(np.percentile(bc_arr, 2.5)), 4),
                "ci_hi": round(float(np.percentile(bc_arr, 97.5)), 4),
                "auprc": round(float(average_precision_score(y_e, s_cnn)), 4),
                "other_minus_cnn": np.nan, "diff_ci_lo": np.nan, "diff_ci_hi": np.nan,
            })
            for mk in ("ESM2_L8_a100", "ESM2_L8_a1000", "ProtT5_L6", "B8_hydro_window"):
                s_o = np.concatenate([_score_comparator(probe, mk, p_df, True), _score_comparator(probe, mk, n_df, False)])
                ps = _paired_summary(y_e, s_cnn, s_o, draws_e)
                e1_rows.append({
                    "probe": probe, "comparison": f"AB_vs_{other_lbl}", "regime": regime,
                    "n_pos": len(p_df), "n_neg": len(n_df), "max_abs_smd": smd_val,
                    "model": mk, "auroc": ps["other_auroc"],
                    "ci_lo": ps["other_ci_lo"], "ci_hi": ps["other_ci_hi"],
                    "auprc": round(float(average_precision_score(y_e, s_o)), 4),
                    "other_minus_cnn": ps["other_minus_cnn"],
                    "diff_ci_lo": ps["diff_ci_lo"], "diff_ci_hi": ps["diff_ci_hi"],
                })
                if regime == "optimal_50_50":
                    print(f"[E1] Probe {probe} opt50 {mk:15s} vs SmallCNN: {ps['other_auroc']:.4f} vs {ps['cnn_auroc']:.4f} | Δ={ps['other_minus_cnn']:+.4f} [{ps['diff_ci_lo']:+.4f}, {ps['diff_ci_hi']:+.4f}]")
    pd.DataFrame(e1_rows).to_csv(OUT_DIR / "e1_e2_vs_models.csv", index=False)

    # ---------- E3 & Bleed ----------
    e3_rows = []
    mp_n, mn_n, _ = _optimal_1d_caliper_match(ab_df, nte_df, 0.15)
    for probe in ("A", "B"):
        thr = float(best_cfg[probe]["threshold"])
        for regime, p_df, n_df in (("full", ab_df, nte_df), ("optimal_50_50", mp_n, mn_n)):
            y_e = np.concatenate([np.ones(len(p_df), dtype=int), np.zeros(len(n_df), dtype=int)])
            g_e = np.concatenate([p_df["cluster_id"].to_numpy(), n_df["cluster_id"].to_numpy()])
            draws_e = exp.cluster_bootstrap_indices(g_e, y_e, config.N_BOOTSTRAP, config.MAIN_SEED)
            s_cnn = np.concatenate([_score_comparator(probe, "SmallCNN_onehot", p_df, True), _score_comparator(probe, "SmallCNN_onehot", n_df, True)])
            bc_arr = exp.boot_metrics(y_e, s_cnn, draws_e)
            e3_rows.append({
                "probe": probe, "endpoint": "E3_AB_vs_Neither", "regime": regime,
                "n_pos": len(p_df), "n_neg": len(n_df), "model": "SmallCNN_onehot",
                "auroc": round(float(roc_auc_score(y_e, s_cnn)), 4),
                "ci_lo": round(float(np.percentile(bc_arr, 2.5)), 4),
                "ci_hi": round(float(np.percentile(bc_arr, 97.5)), 4),
                "auprc": round(float(average_precision_score(y_e, s_cnn)), 4),
                "pos_gt_thr_pct": round(100.0 * float(np.mean(s_cnn[: len(p_df)] >= thr)), 2),
                "other_minus_cnn": np.nan, "diff_ci_lo": np.nan, "diff_ci_hi": np.nan,
            })
            for mk in ("ESM2_L8_a100", "ESM2_L8_a1000", "ProtT5_L6", "B8_hydro_window"):
                s_o = np.concatenate([_score_comparator(probe, mk, p_df, True), _score_comparator(probe, mk, n_df, True)])
                ps = _paired_summary(y_e, s_cnn, s_o, draws_e)
                e3_rows.append({
                    "probe": probe, "endpoint": "E3_AB_vs_Neither", "regime": regime,
                    "n_pos": len(p_df), "n_neg": len(n_df), "model": mk,
                    "auroc": ps["other_auroc"], "ci_lo": ps["other_ci_lo"], "ci_hi": ps["other_ci_hi"],
                    "auprc": round(float(average_precision_score(y_e, s_o)), 4),
                    "pos_gt_thr_pct": np.nan,
                    "other_minus_cnn": ps["other_minus_cnn"], "diff_ci_lo": ps["diff_ci_lo"], "diff_ci_hi": ps["diff_ci_hi"],
                })
        # Bleed: opposing 1-feature val vs Neither_val
        opp_df = opp_dfs[probe]
        y_bl = np.concatenate([np.ones(len(opp_df), dtype=int), np.zeros(len(nva_df), dtype=int)])
        g_bl = np.concatenate([opp_df["cluster_id"].to_numpy(), nva_df["cluster_id"].to_numpy()])
        draws_bl = exp.cluster_bootstrap_indices(g_bl, y_bl, config.N_BOOTSTRAP, config.MAIN_SEED)
        s_ov = _score_comparator(probe, "SmallCNN_onehot", opp_df, False)
        s_nv = _score_comparator(probe, "SmallCNN_onehot", nva_df, False)
        s_bl = np.concatenate([s_ov, s_nv])
        bbl = exp.boot_metrics(y_bl, s_bl, draws_bl)
        e3_rows.append({
            "probe": probe, "endpoint": "E3_bleed_other_vs_Nval", "regime": "val_50_50",
            "n_pos": len(opp_df), "n_neg": len(nva_df), "model": "SmallCNN_onehot",
            "auroc": round(float(roc_auc_score(y_bl, s_bl)), 4),
            "ci_lo": round(float(np.percentile(bbl, 2.5)), 4),
            "ci_hi": round(float(np.percentile(bbl, 97.5)), 4),
            "auprc": round(float(average_precision_score(y_bl, s_bl)), 4),
            "pos_gt_thr_pct": round(100.0 * float(np.mean(s_ov >= thr)), 2),
            "other_minus_cnn": np.nan, "diff_ci_lo": np.nan, "diff_ci_hi": np.nan,
        })
        print(f"[BLEED] SmallCNN Probe {probe} other_1feat vs Nval: AUROC={roc_auc_score(y_bl, s_bl):.4f} | >thr={100*np.mean(s_ov>=thr):.1f}%")
    pd.DataFrame(e3_rows).to_csv(OUT_DIR / "e3_and_bleed.csv", index=False)

    # ---------- E4: Dual-feature GS excision on AB (1,631) ----------
    _, ab_meta, ab_stats = build_ab_ablation_inputs(ab_df)
    _, neg_meta, neg_stats = build_neither_gs_inputs(nte_df, ab_df)
    kept_accs = sorted(ab_meta["orig_accession"].unique().tolist())
    ab_kept = by_te.loc[kept_accs].reset_index()
    ab_seqs_by_arm = {"orig_AB": ab_kept["sequence"].tolist()}
    ab_clu = ab_kept["cluster_id"].to_numpy()
    for arm in ("excise_SP_gs", "excise_TM_gs", "excise_BOTH_gs", "sham_ab_gs"):
        sub_m = ab_meta[ab_meta["arm"] == arm].set_index("orig_accession").loc[kept_accs]
        ab_seqs_by_arm[arm] = sub_m["sequence"].tolist()
    neg_accs_s = sorted(nte_df["accession"].tolist())
    neg_sub = by_te.loc[neg_accs_s].reset_index()
    neg_seqs_by_arm = {"Neither_untouched": neg_sub["sequence"].tolist()}
    for arm in ("neither_gs_sp_len", "neither_gs_both_len"):
        sub_m = neg_meta[neg_meta["arm"] == arm].set_index("orig_accession").loc[neg_accs_s]
        neg_seqs_by_arm[arm] = sub_m["sequence"].tolist()
    neg_clu = neg_sub["cluster_id"].to_numpy()

    e4_rows = []
    for probe, opp_lbl in (("A", "B_only_val"), ("B", "A_only_val")):
        opp_df = opp_dfs[probe]
        s_arms = {a: _predict_probs(cnn_main[probe], sqs, device) for a, sqs in ab_seqs_by_arm.items()}
        s_negs = {
            opp_lbl: _predict_probs(cnn_main[probe], opp_df["sequence"].tolist(), device),
            "Neither_untouched": _predict_probs(cnn_main[probe], neg_seqs_by_arm["Neither_untouched"], device),
            "Neither_gs_both_len": _predict_probs(cnn_main[probe], neg_seqs_by_arm["neither_gs_both_len"], device),
        }
        neg_clus = {opp_lbl: opp_df["cluster_id"].to_numpy(), "Neither_untouched": neg_clu, "Neither_gs_both_len": neg_clu}
        for nlbl in (opp_lbl, "Neither_untouched", "Neither_gs_both_len"):
            sn = s_negs[nlbl]
            yn = np.concatenate([np.ones(len(ab_kept), dtype=int), np.zeros(len(sn), dtype=int)])
            gn = np.concatenate([ab_clu, neg_clus[nlbl]])
            dn = exp.cluster_bootstrap_indices(gn, yn, config.N_BOOTSTRAP, config.MAIN_SEED)
            s_orig = np.concatenate([s_arms["orig_AB"], sn])
            b_orig = exp.boot_metrics(yn, s_orig, dn)
            a_orig = float(roc_auc_score(yn, s_orig))
            for arm in ("orig_AB", "sham_ab_gs", "excise_SP_gs", "excise_TM_gs", "excise_BOTH_gs"):
                sa = np.concatenate([s_arms[arm], sn])
                ba = exp.boot_metrics(yn, sa, dn)
                drop = b_orig - ba
                e4_rows.append({
                    "probe": probe, "neg_group": nlbl, "arm": arm,
                    "n_pos": len(ab_kept), "n_neg": len(sn),
                    "auroc": round(float(roc_auc_score(yn, sa)), 4),
                    "ci_lo": round(float(np.percentile(ba, 2.5)), 4),
                    "ci_hi": round(float(np.percentile(ba, 97.5)), 4),
                    "delta_orig_minus_arm": np.nan if arm == "orig_AB" else round(a_orig - float(roc_auc_score(yn, sa)), 4),
                    "delta_ci_lo": np.nan if arm == "orig_AB" else round(float(np.percentile(drop, 2.5)), 4),
                    "delta_ci_hi": np.nan if arm == "orig_AB" else round(float(np.percentile(drop, 97.5)), 4),
                })
        # Artifact check on Neither alone
        s_nu = s_negs["Neither_untouched"]
        s_nb = s_negs["Neither_gs_both_len"]
        art_auc = float(roc_auc_score(np.concatenate([np.ones(len(s_nb)), np.zeros(len(s_nu))]), np.concatenate([s_nb, s_nu])))
        e4_rows.append({
            "probe": probe, "neg_group": "Neither_untouched", "arm": "artifact_neither_gs_both",
            "n_pos": len(s_nb), "n_neg": len(s_nu),
            "auroc": round(art_auc, 4), "ci_lo": np.nan, "ci_hi": np.nan,
            "delta_orig_minus_arm": np.nan, "delta_ci_lo": np.nan, "delta_ci_hi": np.nan,
        })
    pd.DataFrame(e4_rows).to_csv(OUT_DIR / "e4_ab_excision.csv", index=False)

    # ---------- Five-seed stability ----------
    seed_rows = []
    for probe in ("A", "B"):
        opp_df = opp_dfs[probe]
        mp, mn, _ = _optimal_1d_caliper_match(ab_df, opp_df, 0.15)
        y_e3 = np.concatenate([np.ones(len(ab_df)), np.zeros(len(nte_df))])
        y_e1 = np.concatenate([np.ones(len(mp)), np.zeros(len(mn))])
        for s_idx, smod in zip(config.SEEDS, cnn_seeds[probe]):
            e3_a = float(roc_auc_score(y_e3, np.concatenate([_predict_probs(smod, ab_df["sequence"].tolist(), device), _predict_probs(smod, nte_df["sequence"].tolist(), device)])))
            e1_a = float(roc_auc_score(y_e1, np.concatenate([_predict_probs(smod, mp["sequence"].tolist(), device), _predict_probs(smod, mn["sequence"].tolist(), device)])))
            seed_rows.append({"probe": probe, "seed": s_idx, "e3_full_auroc": round(e3_a, 4), "e1_opt50_auroc": round(e1_a, 4)})
    sdf = pd.DataFrame(seed_rows)
    sdf.to_csv(OUT_DIR / "five_seed.csv", index=False)

    rec = {
        "analysis": "stage10_small_1d_cnn_baseline",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "device": str(device),
        "elapsed_sec": round(time.time() - t0, 1),
        "architecture": "Conv1d(20, C, k=19, pad=9) -> ReLU -> masked (mean||max) -> Dropout(0.1) -> Linear(2C, 1)",
        "param_count_reference": {"ESM2_650M_linear_probe": 1281, "ProtT5_XL_linear_probe": 1025},
        "best_config": best_cfg,
        "ab_excision_stats": ab_stats,
        "neither_gs_stats": neg_stats,
        "five_seed_summary": {
            p: {
                "e3_mean": round(float(sdf[sdf["probe"] == p]["e3_full_auroc"].mean()), 4),
                "e3_sd": round(float(sdf[sdf["probe"] == p]["e3_full_auroc"].std(ddof=1)), 4),
                "e1_opt50_mean": round(float(sdf[sdf["probe"] == p]["e1_opt50_auroc"].mean()), 4),
                "e1_opt50_sd": round(float(sdf[sdf["probe"] == p]["e1_opt50_auroc"].std(ddof=1)), 4),
            }
            for p in ("A", "B")
        },
        "note": "Post-hoc parameter-matched supervised one-hot 1D-CNN baseline trained from scratch on main.trainval.",
    }
    (OUT_DIR / "run_record.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    print(f"[OK] Task 1 Small 1D-CNN finished in {rec['elapsed_sec']}s -> {OUT_DIR}")


if __name__ == "__main__":
    main()
