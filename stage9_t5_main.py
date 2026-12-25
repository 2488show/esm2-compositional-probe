"""Stage 9 Step 4: ProtT5-XL-U50 layer selection, frozen probing, and E1-E4 evaluation.

Strictly honors stage9_prereg_t5.md:
  - `--select-layers-only`: reads ONLY main.trainval (cache/t5/t5_trainval.h5), NEVER touches test_AB.
    Writes results/stage9_t5/layer_scan.csv and results/stage9_t5/frozen_layers.json.
  - Full mode (run ONLY after frozen_layers.json is committed):
    * Trains frozen ProtT5 probes A & B + B1/B2/B3_shuffle_T5/B8_hydro_window baselines
      using experiment.run_probe and expanded alpha grid {0.01..10000}.
    * E1 & E2: opposing single-feature class (unmatched + order-invariant optimal 1:1 50/50 caliper matching)
      with 2,000 shared cluster-bootstrap draws & paired ΔAUROC [95% CI].
    * E3 (exploratory): AB vs Neither_final_neg (full + optimal 50/50), cross-feature bleed,
      cos(w_A, w_B), and 5-seed stability on test_AB & E1.
    * E4 (Tier 1 causal): dual-feature GS excision on AB (1,631) vs opposing class & Neither
      (untouched + symmetric GS-edited Neither).
    * Exploratory ESM-2 L8 expanded alpha-grid sensitivity (read-only from existing ESM-2 caches).
    * Pre-specified numeric replication verdict (复现成立 / 部分复现 / 未复现) & run_record.json.

NEVER modifies any frozen main-experiment files.
"""

from __future__ import annotations

import argparse
import datetime
import json
import platform
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import torch
import transformers
from sklearn.metrics import average_precision_score, matthews_corrcoef, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

import config
import config_models as cm
import experiment as exp
from embed import load_h5_aligned
from stage8_wave1_diagnostics import _load_all_splits, _main_h5_paths, make_hydro_window_features
from stage8_wave5_ab_ablation import build_ab_ablation_inputs
from stage8_wave5_polish import _b2_features, _optimal_1d_caliper_match, build_neither_gs_inputs

T5_DEV_H5 = cm.T5_CACHE_DIR / "t5_trainval.h5"
T5_B3_DEV_H5 = cm.T5_CACHE_DIR / "t5_b3_trainval.h5"
T5_TEST_H5 = cm.T5_TEST_AB_CACHE_DIR / "t5_test_AB.h5"
T5_B3_TEST_H5 = cm.T5_TEST_AB_CACHE_DIR / "t5_b3_test_AB.h5"
T5_AB_ABL_H5 = cm.T5_SURGERY_CACHE_DIR / "t5_ab_ablation.h5"
T5_NEG_GS_H5 = cm.T5_SURGERY_CACHE_DIR / "t5_neither_gs.h5"

OUT_DIR = cm.T5_RESULTS_DIR
FROZEN_LAYERS_JSON = OUT_DIR / "frozen_layers.json"
LAYER_SCAN_CSV = OUT_DIR / "layer_scan.csv"
FROZEN_PROBES_PATH = OUT_DIR / "frozen_probes_t5.joblib"


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / max(1e-12, np.linalg.norm(a) * np.linalg.norm(b)))


def _probe_vec_orig_space(pipe) -> np.ndarray:
    return (pipe.named_steps["clf"].coef_[0] / pipe.named_steps["scaler"].scale_).astype(np.float64)


def _boot_ci(arr: np.ndarray) -> tuple[float, float]:
    return float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))


def _paired_summary(y: np.ndarray, s_main: np.ndarray, s_base: np.ndarray, draws: list[np.ndarray]) -> dict:
    a_m = float(roc_auc_score(y, s_main))
    a_b = float(roc_auc_score(y, s_base))
    bm = exp.boot_metrics(y, s_main, draws)
    bb = exp.boot_metrics(y, s_base, draws)
    diff = bm - bb
    ml, mh = _boot_ci(bm)
    bl, bh = _boot_ci(bb)
    dl, dh = _boot_ci(diff)
    return {
        "main_auroc": round(a_m, 4),
        "main_ci_lo": round(ml, 4),
        "main_ci_hi": round(mh, 4),
        "base_auroc": round(a_b, 4),
        "base_ci_lo": round(bl, 4),
        "base_ci_hi": round(bh, 4),
        "diff": round(a_m - a_b, 4),
        "diff_ci_lo": round(dl, 4),
        "diff_ci_hi": round(dh, 4),
    }


def _select_layers_only() -> dict:
    """Strictly reads ONLY main.trainval (cache/t5/t5_trainval.h5) — zero test_AB access."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dev_df, _, splits = _load_all_splits()
    tr_set = set(splits["splits"]["main"]["trainval"])
    tr_df = dev_df[dev_df["accession"].isin(tr_set)].sort_values("accession").reset_index(drop=True)
    by_acc = tr_df.set_index("accession")

    scan_rows = []
    frozen: dict[str, int] = {}
    best_details: dict[str, dict] = {}

    for probe, pos_grp in (("A", "A_only"), ("B", "B_only")):
        sub = tr_df[tr_df["group"].isin([pos_grp, "Neither"])].reset_index(drop=True)
        accs = sub["accession"].tolist()
        y = (sub["group"] == pos_grp).astype(int).to_numpy()
        g = sub["cluster_id"].to_numpy()
        best_cv = -1.0
        best_L = None
        for L in cm.T5_LAYER_GRID:
            X = load_h5_aligned(T5_DEV_H5, accs, L)
            alpha, cv_auc, _, _ = exp._select_alpha_and_oof(X, y, g, list(cm.T5_ALPHA_GRID), seed=cm.MAIN_SEED)
            scan_rows.append({
                "probe": probe,
                "layer": int(L),
                "n_trainval": int(len(sub)),
                "best_alpha": float(alpha),
                "cv_mean_auroc": round(float(cv_auc), 6),
            })
            print(f"[SCAN] Probe {probe} L{L:2d} | alpha={alpha:g} | 5-fold CV AUROC={cv_auc:.6f}")
            if cv_auc > best_cv:
                best_cv = float(cv_auc)
                best_L = int(L)
                best_details[probe] = {"layer": int(L), "best_alpha": float(alpha), "cv_mean_auroc": round(float(cv_auc), 6)}
        frozen[probe] = int(best_L)

    pd.DataFrame(scan_rows).to_csv(LAYER_SCAN_CSV, index=False)
    payload = {
        "model": cm.PROTT5_MODEL["repo"],
        "revision": cm.PROTT5_MODEL["revision"],
        "layer_grid": list(cm.T5_LAYER_GRID),
        "alpha_grid": list(cm.T5_ALPHA_GRID),
        "frozen_layer": frozen,
        "details": best_details,
        "selected_on": "main.trainval only (5-fold StratifiedGroupKFold; zero test_AB access)",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    FROZEN_LAYERS_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[OK] Froze ProtT5 layers: {frozen} -> {FROZEN_LAYERS_JSON}")
    return payload


def _build_feature_matrices(df: pd.DataFrame, model_key: str, t5_h5: Path | None = None, t5_b3_h5: Path | None = None, layer: int | None = None) -> np.ndarray:
    if model_key == "MAIN_prott5":
        return load_h5_aligned(t5_h5, df["accession"].tolist(), layer)
    if model_key == "B3_shuffle_T5":
        return load_h5_aligned(t5_b3_h5, df["accession"].tolist(), layer)
    if model_key == "B8_hydro_window":
        return make_hydro_window_features(df["sequence"].tolist())
    if model_key == "B2_composition":
        return _b2_features(df["sequence"].tolist())
    if model_key == "B1_length":
        return np.log(df["length"].astype(float).to_numpy())[:, None]
    raise ValueError(f"Unknown model_key: {model_key}")


def _esm2_expanded_alpha_sensitivity(dev_df: pd.DataFrame, te_df: pd.DataFrame, splits: dict) -> list[dict]:
    """Exploratory sensitivity: re-fit ESM-2 L8 probes with expanded alpha grid {0.01..10000}."""
    esm_dev_h5, esm_test_h5 = _main_h5_paths()
    tr_set = set(splits["splits"]["main"]["trainval"])
    va_set = set(splits["splits"]["main"]["val_holdout"])
    te_ab_accs = list(splits["test_AB"]["AB"])
    te_neg_accs = list(splits["test_AB"]["Neither_final_neg"])
    by_te = te_df.set_index("accession")
    by_dev = dev_df.set_index("accession")
    te_eval_df = pd.concat([by_te.loc[te_ab_accs], by_te.loc[te_neg_accs]]).reset_index()
    y_te = np.concatenate([np.ones(len(te_ab_accs), dtype=int), np.zeros(len(te_neg_accs), dtype=int)])
    g_te = te_eval_df["cluster_id"].to_numpy()
    draws_te = exp.cluster_bootstrap_indices(g_te, y_te, cm.N_BOOTSTRAP, cm.MAIN_SEED)
    X_te = load_h5_aligned(esm_test_h5, te_eval_df["accession"].tolist(), 8)

    rows = []
    for probe, pos_grp, opp_grp in (("A", "A_only", "B_only"), ("B", "B_only", "A_only")):
        tr_sub = dev_df[(dev_df["accession"].isin(tr_set)) & (dev_df["group"].isin([pos_grp, "Neither"]))].sort_values("accession").reset_index(drop=True)
        y_tr = (tr_sub["group"] == pos_grp).astype(int).to_numpy()
        g_tr = tr_sub["cluster_id"].to_numpy()
        X_tr = load_h5_aligned(esm_dev_h5, tr_sub["accession"].tolist(), 8)
        r_old = exp.run_probe(X_tr, y_tr, g_tr, X_te, y_te, alpha_grid=list(config.ALPHA_GRID), seed=cm.MAIN_SEED, draws=draws_te)
        r_new = exp.run_probe(X_tr, y_tr, g_tr, X_te, y_te, alpha_grid=list(cm.T5_ALPHA_GRID), seed=cm.MAIN_SEED, draws=draws_te)

        # Also optimal 50/50 opposing class
        ab_df = by_te.loc[te_ab_accs].reset_index()
        opp_df = dev_df[(dev_df["accession"].isin(va_set)) & (dev_df["group"] == opp_grp)].reset_index(drop=True)
        mp, mn, mm = _optimal_1d_caliper_match(ab_df, opp_df, 0.15)
        Xp = load_h5_aligned(esm_test_h5, mp["accession"].tolist(), 8)
        Xn = load_h5_aligned(esm_dev_h5, mn["accession"].tolist(), 8)
        yo = np.concatenate([np.ones(len(mp), dtype=int), np.zeros(len(mn), dtype=int)])
        au_old_opp = float(roc_auc_score(yo, np.concatenate([r_old["pipe"].predict_proba(Xp)[:, 1], r_old["pipe"].predict_proba(Xn)[:, 1]])))
        au_new_opp = float(roc_auc_score(yo, np.concatenate([r_new["pipe"].predict_proba(Xp)[:, 1], r_new["pipe"].predict_proba(Xn)[:, 1]])))

        for tag, rr, a_opp in (("orig_0.01_100", r_old, au_old_opp), ("expanded_0.01_10000", r_new, au_new_opp)):
            rows.append({
                "probe": probe,
                "alpha_grid": tag,
                "best_alpha": float(rr["best_alpha"]),
                "cv_mean_auroc": round(float(rr["cv_mean_auroc"]), 6),
                "test_AB_vs_Neither_auroc": round(float(rr["auroc"]), 4),
                "test_ci_lo": round(float(rr["ci_low"]), 4),
                "test_ci_hi": round(float(rr["ci_high"]), 4),
                "opposing_opt50_n_pairs": int(mm["n_pairs"]),
                "opposing_opt50_auroc": round(a_opp, 4),
            })
        print(f"[ESM2-ALPHA] Probe {probe}: orig alpha={r_old['best_alpha']:g} ({r_old['auroc']:.4f}, opp={au_old_opp:.4f}) vs exp alpha={r_new['best_alpha']:g} ({r_new['auroc']:.4f}, opp={au_new_opp:.4f})")
    return rows


def run_full_eval() -> None:
    assert FROZEN_LAYERS_JSON.is_file(), f"Missing {FROZEN_LAYERS_JSON}! Run --select-layers-only and commit first."
    frozen_meta = json.loads(FROZEN_LAYERS_JSON.read_text(encoding="utf-8"))
    frozen_L = {k: int(v) for k, v in frozen_meta["frozen_layer"].items()}
    print(f"[INFO] Loaded frozen ProtT5 layers: {frozen_L}")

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

    # Train frozen MAIN ProtT5 probes + matched baselines on main.trainval
    models_to_fit = ["MAIN_prott5", "B8_hydro_window", "B2_composition", "B3_shuffle_T5", "B1_length"]
    trained: dict[str, dict[str, dict]] = {"A": {}, "B": {}}
    saved_joblib = {}

    for probe, pos_grp in (("A", "A_only"), ("B", "B_only")):
        L = frozen_L[probe]
        tr_sub = dev_df[(dev_df["accession"].isin(tr_set)) & (dev_df["group"].isin([pos_grp, "Neither"]))].sort_values("accession").reset_index(drop=True)
        y_tr = (tr_sub["group"] == pos_grp).astype(int).to_numpy()
        g_tr = tr_sub["cluster_id"].to_numpy()
        # Dummy eval slice during fit; real bootstrap draws computed per endpoint
        for mk in models_to_fit:
            X_tr = _build_feature_matrices(tr_sub, mk, t5_h5=T5_DEV_H5, t5_b3_h5=T5_B3_DEV_H5, layer=L)
            res = exp.run_probe(X_tr, y_tr, g_tr, X_tr[:10], y_tr[:10], alpha_grid=list(cm.T5_ALPHA_GRID), seed=cm.MAIN_SEED)
            trained[probe][mk] = {
                "pipe": res["pipe"],
                "best_alpha": float(res["best_alpha"]),
                "threshold": float(res["threshold"]),
                "cv_mean_auroc": float(res["cv_mean_auroc"]),
                "layer": L,
            }
            if mk == "MAIN_prott5":
                saved_joblib[probe] = {
                    "pipe": res["pipe"],
                    "layer": L,
                    "best_alpha": float(res["best_alpha"]),
                    "threshold": float(res["threshold"]),
                    "cv_mean_auroc": float(res["cv_mean_auroc"]),
                }
                print(f"[FIT] MAIN_prott5 Probe {probe} L{L} | alpha={res['best_alpha']:g} | CV={res['cv_mean_auroc']:.5f} | thr={res['threshold']:.3f}")

    joblib.dump(saved_joblib, FROZEN_PROBES_PATH)

    # cos(w_A, w_B): direct if L_A == L_B, else also compute on both L_A and L_B shared space
    cos_info: dict = {"L_A": frozen_L["A"], "L_B": frozen_L["B"]}
    if frozen_L["A"] == frozen_L["B"]:
        cos_info["cos_wA_wB_shared"] = round(_cos(_probe_vec_orig_space(trained["A"]["MAIN_prott5"]["pipe"]), _probe_vec_orig_space(trained["B"]["MAIN_prott5"]["pipe"])), 4)
    else:
        for Ls in sorted(set([frozen_L["A"], frozen_L["B"]])):
            vecs = {}
            for probe, pos_grp in (("A", "A_only"), ("B", "B_only")):
                tr_sub = dev_df[(dev_df["accession"].isin(tr_set)) & (dev_df["group"].isin([pos_grp, "Neither"]))].sort_values("accession").reset_index(drop=True)
                y_tr = (tr_sub["group"] == pos_grp).astype(int).to_numpy()
                g_tr = tr_sub["cluster_id"].to_numpy()
                Xs = load_h5_aligned(T5_DEV_H5, tr_sub["accession"].tolist(), Ls)
                rr = exp.run_probe(Xs, y_tr, g_tr, Xs[:10], y_tr[:10], alpha_grid=[trained[probe]["MAIN_prott5"]["best_alpha"]], seed=cm.MAIN_SEED)
                vecs[probe] = _probe_vec_orig_space(rr["pipe"])
            cos_info[f"cos_wA_wB_shared_L{Ls}"] = round(_cos(vecs["A"], vecs["B"]), 4)
    print(f"[INFO] cos(w_A, w_B): {cos_info}")

    def _score_df(probe: str, mk: str, df_sub: pd.DataFrame, is_test: bool) -> np.ndarray:
        L = frozen_L[probe]
        X = _build_feature_matrices(
            df_sub, mk,
            t5_h5=(T5_TEST_H5 if is_test else T5_DEV_H5),
            t5_b3_h5=(T5_B3_TEST_H5 if is_test else T5_B3_DEV_H5),
            layer=L,
        )
        return trained[probe][mk]["pipe"].predict_proba(X)[:, 1]

    # ---------- E1 & E2: Opposing single-feature class (unmatched + optimal 1:1 50/50) ----------
    e12_rows = []
    e2_verdict_map: dict[str, dict] = {}
    for probe, other_lbl in (("A", "B_only_val"), ("B", "A_only_val")):
        opp_df = opp_dfs[probe]
        mp, mn, mm = _optimal_1d_caliper_match(ab_df, opp_df, 0.15)
        for regime, p_df, n_df, smd_val in (
            ("unmatched", ab_df, opp_df, np.nan),
            ("optimal_50_50", mp, mn, mm["max_abs_smd_after"]),
        ):
            y_e = np.concatenate([np.ones(len(p_df), dtype=int), np.zeros(len(n_df), dtype=int)])
            g_e = np.concatenate([p_df["cluster_id"].to_numpy(), n_df["cluster_id"].to_numpy()])
            draws_e = exp.cluster_bootstrap_indices(g_e, y_e, cm.N_BOOTSTRAP, cm.MAIN_SEED)
            s_main = np.concatenate([_score_df(probe, "MAIN_prott5", p_df, True), _score_df(probe, "MAIN_prott5", n_df, False)])
            bm = exp.boot_metrics(y_e, s_main, draws_e)
            ml, mh = _boot_ci(bm)
            e12_rows.append({
                "probe": probe, "comparison": f"AB_vs_{other_lbl}", "regime": regime,
                "n_pos": len(p_df), "n_neg": len(n_df), "max_abs_smd": smd_val,
                "model": "MAIN_prott5", "auroc": round(float(roc_auc_score(y_e, s_main)), 4),
                "ci_lo": round(ml, 4), "ci_hi": round(mh, 4),
                "auprc": round(float(average_precision_score(y_e, s_main)), 4),
                "diff_main_minus_base": np.nan, "diff_ci_lo": np.nan, "diff_ci_hi": np.nan,
            })
            if regime == "optimal_50_50":
                e2_verdict_map[probe] = {}
            for base_k in ("B8_hydro_window", "B2_composition", "B3_shuffle_T5", "B1_length"):
                s_b = np.concatenate([_score_df(probe, base_k, p_df, True), _score_df(probe, base_k, n_df, False)])
                ps = _paired_summary(y_e, s_main, s_b, draws_e)
                e12_rows.append({
                    "probe": probe, "comparison": f"AB_vs_{other_lbl}", "regime": regime,
                    "n_pos": len(p_df), "n_neg": len(n_df), "max_abs_smd": smd_val,
                    "model": base_k, "auroc": ps["base_auroc"],
                    "ci_lo": ps["base_ci_lo"], "ci_hi": ps["base_ci_hi"],
                    "auprc": round(float(average_precision_score(y_e, s_b)), 4),
                    "diff_main_minus_base": ps["diff"], "diff_ci_lo": ps["diff_ci_lo"], "diff_ci_hi": ps["diff_ci_hi"],
                })
                if regime == "optimal_50_50" and base_k in ("B8_hydro_window", "B2_composition", "B3_shuffle_T5"):
                    e2_verdict_map[probe][base_k] = {"diff": ps["diff"], "ci_lo": ps["diff_ci_lo"], "ci_hi": ps["diff_ci_hi"]}
                    print(f"[E2] Probe {probe} opt50 MAIN-{base_k:15s}: {ps['main_auroc']:.4f} vs {ps['base_auroc']:.4f} | Δ={ps['diff']:+.4f} [{ps['diff_ci_lo']:+.4f}, {ps['diff_ci_hi']:+.4f}]")

    pd.DataFrame(e12_rows).to_csv(OUT_DIR / "e1_e2_opposing.csv", index=False)

    # ---------- E3: AB vs Neither (full + opt 50/50) + cross-feature bleed + 5-seed stability ----------
    e3_rows = []
    mp_n, mn_n, mm_n = _optimal_1d_caliper_match(ab_df, nte_df, 0.15)
    for probe in ("A", "B"):
        thr = trained[probe]["MAIN_prott5"]["threshold"]
        for regime, p_df, n_df, smd_val in (
            ("full", ab_df, nte_df, np.nan),
            ("optimal_50_50", mp_n, mn_n, mm_n["max_abs_smd_after"]),
        ):
            y_e = np.concatenate([np.ones(len(p_df), dtype=int), np.zeros(len(n_df), dtype=int)])
            g_e = np.concatenate([p_df["cluster_id"].to_numpy(), n_df["cluster_id"].to_numpy()])
            draws_e = exp.cluster_bootstrap_indices(g_e, y_e, cm.N_BOOTSTRAP, cm.MAIN_SEED)
            s_main = np.concatenate([_score_df(probe, "MAIN_prott5", p_df, True), _score_df(probe, "MAIN_prott5", n_df, True)])
            bm = exp.boot_metrics(y_e, s_main, draws_e)
            ml, mh = _boot_ci(bm)
            e3_rows.append({
                "probe": probe, "endpoint": "E3_AB_vs_Neither", "regime": regime,
                "n_pos": len(p_df), "n_neg": len(n_df), "model": "MAIN_prott5",
                "auroc": round(float(roc_auc_score(y_e, s_main)), 4),
                "ci_lo": round(ml, 4), "ci_hi": round(mh, 4),
                "auprc": round(float(average_precision_score(y_e, s_main)), 4),
                "pos_gt_thr_pct": round(100.0 * float(np.mean(s_main[: len(p_df)] >= thr)), 2),
                "diff_main_minus_base": np.nan, "diff_ci_lo": np.nan, "diff_ci_hi": np.nan,
            })
            for base_k in ("B8_hydro_window", "B2_composition", "B3_shuffle_T5", "B1_length"):
                s_b = np.concatenate([_score_df(probe, base_k, p_df, True), _score_df(probe, base_k, n_df, True)])
                ps = _paired_summary(y_e, s_main, s_b, draws_e)
                e3_rows.append({
                    "probe": probe, "endpoint": "E3_AB_vs_Neither", "regime": regime,
                    "n_pos": len(p_df), "n_neg": len(n_df), "model": base_k,
                    "auroc": ps["base_auroc"], "ci_lo": ps["base_ci_lo"], "ci_hi": ps["base_ci_hi"],
                    "auprc": round(float(average_precision_score(y_e, s_b)), 4),
                    "pos_gt_thr_pct": np.nan,
                    "diff_main_minus_base": ps["diff"], "diff_ci_lo": ps["diff_ci_lo"], "diff_ci_hi": ps["diff_ci_hi"],
                })

        # Cross-feature bleed: other single-feature val vs Neither_val
        opp_df = opp_dfs[probe]
        y_bl = np.concatenate([np.ones(len(opp_df), dtype=int), np.zeros(len(nva_df), dtype=int)])
        g_bl = np.concatenate([opp_df["cluster_id"].to_numpy(), nva_df["cluster_id"].to_numpy()])
        draws_bl = exp.cluster_bootstrap_indices(g_bl, y_bl, cm.N_BOOTSTRAP, cm.MAIN_SEED)
        s_ov = _score_df(probe, "MAIN_prott5", opp_df, False)
        s_nv = _score_df(probe, "MAIN_prott5", nva_df, False)
        s_bl = np.concatenate([s_ov, s_nv])
        bbl = exp.boot_metrics(y_bl, s_bl, draws_bl)
        bl_lo, bl_hi = _boot_ci(bbl)
        e3_rows.append({
            "probe": probe, "endpoint": "E3_bleed_other_vs_Nval", "regime": "val_50_50",
            "n_pos": len(opp_df), "n_neg": len(nva_df), "model": "MAIN_prott5",
            "auroc": round(float(roc_auc_score(y_bl, s_bl)), 4),
            "ci_lo": round(bl_lo, 4), "ci_hi": round(bl_hi, 4),
            "auprc": round(float(average_precision_score(y_bl, s_bl)), 4),
            "pos_gt_thr_pct": round(100.0 * float(np.mean(s_ov >= thr)), 2),
            "diff_main_minus_base": np.nan, "diff_ci_lo": np.nan, "diff_ci_hi": np.nan,
        })
        print(f"[BLEED] Probe {probe} other_1feat vs Nval: AUROC={roc_auc_score(y_bl, s_bl):.4f} [{bl_lo:.4f}, {bl_hi:.4f}] | >thr={100*np.mean(s_ov>=thr):.1f}%")

    pd.DataFrame(e3_rows).to_csv(OUT_DIR / "e3_continuity_and_bleed.csv", index=False)

    # 5-seed stability on E3 (test_AB) and E1 (unmatched opposing)
    seed_rows = []
    for probe, pos_grp in (("A", "A_only"), ("B", "B_only")):
        L = frozen_L[probe]
        alpha_f = trained[probe]["MAIN_prott5"]["best_alpha"]
        X_ab = load_h5_aligned(T5_TEST_H5, ab_df["accession"].tolist(), L)
        X_nt = load_h5_aligned(T5_TEST_H5, nte_df["accession"].tolist(), L)
        X_op = load_h5_aligned(T5_DEV_H5, opp_dfs[probe]["accession"].tolist(), L)
        y_e3 = np.concatenate([np.ones(len(ab_df), dtype=int), np.zeros(len(nte_df), dtype=int)])
        y_e1 = np.concatenate([np.ones(len(ab_df), dtype=int), np.zeros(len(opp_dfs[probe]), dtype=int)])
        for s in cm.SEEDS:
            tr_s = set(splits["splits"][f"seed_{s}"]["trainval"])
            sub_s = dev_df[(dev_df["accession"].isin(tr_s)) & (dev_df["group"].isin([pos_grp, "Neither"]))].sort_values("accession").reset_index(drop=True)
            Xs = load_h5_aligned(T5_DEV_H5, sub_s["accession"].tolist(), L)
            ys = (sub_s["group"] == pos_grp).astype(int).to_numpy()
            gs = sub_s["cluster_id"].to_numpy()
            rs = exp.run_probe(Xs, ys, gs, Xs[:10], ys[:10], alpha_grid=[alpha_f], seed=s)
            p_ab = rs["pipe"].predict_proba(X_ab)[:, 1]
            p_nt = rs["pipe"].predict_proba(X_nt)[:, 1]
            p_op = rs["pipe"].predict_proba(X_op)[:, 1]
            seed_rows.append({
                "probe": probe, "seed": int(s), "layer": L, "alpha": alpha_f,
                "e3_test_auroc": round(float(roc_auc_score(y_e3, np.concatenate([p_ab, p_nt]))), 4),
                "e1_opposing_auroc": round(float(roc_auc_score(y_e1, np.concatenate([p_ab, p_op]))), 4),
            })
    pd.DataFrame(seed_rows).to_csv(OUT_DIR / "five_seed_stability.csv", index=False)

    # ---------- E4 (Tier 1): Dual-feature GS excision on AB (1,631) ----------
    e4_rows = []
    e4_verdict_map: dict[str, dict] = {}
    if T5_AB_ABL_H5.is_file() and T5_NEG_GS_H5.is_file():
        _, ab_meta, ab_stats = build_ab_ablation_inputs(ab_df)
        _, neg_meta, neg_stats = build_neither_gs_inputs(nte_df, ab_df)
        kept_accs = sorted(ab_meta["orig_accession"].unique())
        ab_kept = by_te.loc[kept_accs].reset_index()

        for probe, target_arm, non_tgt_arm in (("A", "excise_TM_gs", "excise_SP_gs"), ("B", "excise_SP_gs", "excise_TM_gs")):
            L = frozen_L[probe]
            pipe = trained[probe]["MAIN_prott5"]["pipe"]
            opp_df = opp_dfs[probe]
            neg_label = "B_only_val" if probe == "A" else "A_only_val"

            s_orig_ab = pipe.predict_proba(load_h5_aligned(T5_TEST_H5, kept_accs, L))[:, 1]
            s_arms = {"orig_AB": s_orig_ab}
            for arm in ("sham_ab_gs", "excise_SP_gs", "excise_TM_gs", "excise_BOTH_gs"):
                sids = [f"{a}__{arm}" for a in kept_accs]
                s_arms[arm] = pipe.predict_proba(load_h5_aligned(T5_AB_ABL_H5, sids, L))[:, 1]

            s_opp = pipe.predict_proba(load_h5_aligned(T5_DEV_H5, opp_df["accession"].tolist(), L))[:, 1]
            s_neg_unt = pipe.predict_proba(load_h5_aligned(T5_TEST_H5, nte_df["accession"].tolist(), L))[:, 1]
            s_neg_sp = pipe.predict_proba(load_h5_aligned(T5_NEG_GS_H5, [f"{a}__neither_gs_sp_len" for a in nte_df["accession"].tolist()], L))[:, 1]
            s_neg_both = pipe.predict_proba(load_h5_aligned(T5_NEG_GS_H5, [f"{a}__neither_gs_both_len" for a in nte_df["accession"].tolist()], L))[:, 1]

            # Evaluate vs opposing class + untouched Neither + symmetric edited Neither
            eval_sets = [
                (neg_label, opp_df, s_opp, ("orig_AB", "sham_ab_gs", "excise_SP_gs", "excise_TM_gs", "excise_BOTH_gs")),
                ("Neither_untouched", nte_df, s_neg_unt, ("orig_AB", "sham_ab_gs", "excise_SP_gs", "excise_TM_gs", "excise_BOTH_gs")),
                ("Neither_gs_sp_len", nte_df, s_neg_sp, ("sham_ab_gs", "excise_SP_gs")),
                ("Neither_gs_both_len", nte_df, s_neg_both, ("excise_BOTH_gs",)),
            ]
            for neg_name, n_df, s_neg, arms in eval_sets:
                ye = np.concatenate([np.ones(len(ab_kept), dtype=int), np.zeros(len(n_df), dtype=int)])
                ge = np.concatenate([ab_kept["cluster_id"].to_numpy(), n_df["cluster_id"].to_numpy()])
                dre = exp.cluster_bootstrap_indices(ge, ye, cm.N_BOOTSTRAP, cm.MAIN_SEED)
                b_orig = exp.boot_metrics(ye, np.concatenate([s_arms["orig_AB"], s_neg]), dre)
                a_orig = float(roc_auc_score(ye, np.concatenate([s_arms["orig_AB"], s_neg])))
                for arm in arms:
                    ba = exp.boot_metrics(ye, np.concatenate([s_arms[arm], s_neg]), dre)
                    aa = float(roc_auc_score(ye, np.concatenate([s_arms[arm], s_neg])))
                    al, ah = _boot_ci(ba)
                    d_drop = a_orig - aa
                    dl, dh = _boot_ci(b_orig - ba)
                    e4_rows.append({
                        "probe": probe, "neg_group": neg_name, "arm": arm,
                        "n_pos": len(ab_kept), "n_neg": len(n_df),
                        "auroc": round(aa, 4), "ci_lo": round(al, 4), "ci_hi": round(ah, 4),
                        "delta_orig_minus_arm": round(d_drop, 4), "delta_ci_lo": round(dl, 4), "delta_ci_hi": round(dh, 4),
                    })
                    if neg_name == neg_label:
                        if arm == target_arm:
                            e4_verdict_map.setdefault(probe, {})["target"] = {"arm": arm, "orig": round(a_orig, 4), "excised": round(aa, 4), "drop": round(d_drop, 4), "ci_lo": round(dl, 4), "ci_hi": round(dh, 4)}
                            print(f"[E4] Probe {probe} vs {neg_name} {arm}: {a_orig:.4f} -> {aa:.4f} | drop={d_drop:+.4f} [{dl:+.4f}, {dh:+.4f}]")
                        elif arm == "sham_ab_gs":
                            e4_verdict_map.setdefault(probe, {})["sham"] = {"drop": round(d_drop, 4), "ci_lo": round(dl, 4), "ci_hi": round(dh, 4)}

        # Also record direct edit artifact AUROC on Neither alone
        ye_n = np.concatenate([np.ones(len(nte_df), dtype=int), np.zeros(len(nte_df), dtype=int)])
        for probe in ("A", "B"):
            L = frozen_L[probe]
            pipe = trained[probe]["MAIN_prott5"]["pipe"]
            su = pipe.predict_proba(load_h5_aligned(T5_TEST_H5, nte_df["accession"].tolist(), L))[:, 1]
            for garm in ("neither_gs_sp_len", "neither_gs_both_len"):
                se = pipe.predict_proba(load_h5_aligned(T5_NEG_GS_H5, [f"{a}__{garm}" for a in nte_df["accession"].tolist()], L))[:, 1]
                e4_rows.append({
                    "probe": probe, "neg_group": "Neither_untouched", "arm": f"ARTIFACT_{garm}",
                    "n_pos": len(nte_df), "n_neg": len(nte_df),
                    "auroc": round(float(roc_auc_score(ye_n, np.concatenate([se, su]))), 4),
                    "ci_lo": np.nan, "ci_hi": np.nan,
                    "delta_orig_minus_arm": np.nan, "delta_ci_lo": np.nan, "delta_ci_hi": np.nan,
                })
        pd.DataFrame(e4_rows).to_csv(OUT_DIR / "e4_ab_excision.csv", index=False)

    # ---------- Exploratory ESM-2 expanded alpha grid sensitivity ----------
    esm_sens_rows = _esm2_expanded_alpha_sensitivity(dev_df, te_df, splits)
    pd.DataFrame(esm_sens_rows).to_csv(OUT_DIR / "esm2_alpha_grid_sensitivity.csv", index=False)

    # ---------- Pre-specified Numeric Replication Verdict (stage9_prereg_t5.md §5) ----------
    probe_checks = {}
    for p in ("A", "B"):
        e2_ok = (e2_verdict_map[p]["B8_hydro_window"]["ci_lo"] > 0.0) and (e2_verdict_map[p]["B2_composition"]["ci_lo"] > 0.0)
        e4_lo = e4_verdict_map[p]["target"]["ci_lo"] if p in e4_verdict_map else float("nan")
        probe_checks[p] = {
            "e2_pass_b8_and_b2": bool(e2_ok),
            "e2_b8_ci_lo": e2_verdict_map[p]["B8_hydro_window"]["ci_lo"],
            "e2_b2_ci_lo": e2_verdict_map[p]["B2_composition"]["ci_lo"],
            "e4_drop_ci_lo": e4_lo,
            "e4_pass_gt_020": bool(e4_lo > 0.20) if not np.isnan(e4_lo) else False,
            "e4_pass_gt_010": bool(e4_lo > 0.10) if not np.isnan(e4_lo) else False,
            "sham_abs_drop": abs(e4_verdict_map[p]["sham"]["drop"]) if p in e4_verdict_map else None,
        }
    if all(v["e2_pass_b8_and_b2"] and v["e4_pass_gt_020"] for v in probe_checks.values()):
        verdict = "FULL_REPLICATION"
        verdict_zh = "复现成立"
    elif (
        any(v["e2_pass_b8_and_b2"] and v["e4_pass_gt_020"] for v in probe_checks.values())
        or (all(v["e2_pass_b8_and_b2"] for v in probe_checks.values()) and any(v["e4_pass_gt_010"] for v in probe_checks.values()))
    ):
        verdict = "PARTIAL_REPLICATION"
        verdict_zh = "部分复现"
    else:
        verdict = "NON_REPLICATION"
        verdict_zh = "未复现"

    git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(config.PROJECT_ROOT), text=True).strip()
    parity_path = OUT_DIR / "parity_t4_vs_mps_fp32.json"
    parity_t4 = json.loads(parity_path.read_text(encoding="utf-8")) if parity_path.is_file() else None

    rec = {
        "stage": "stage9_prott5_xl_replication",
        "model": cm.PROTT5_MODEL["repo"],
        "revision": cm.PROTT5_MODEL["revision"],
        "frozen_layers": frozen_L,
        "alpha_grid": list(cm.T5_ALPHA_GRID),
        "cos_wA_wB": cos_info,
        "e2_summary": e2_verdict_map,
        "e4_summary": e4_verdict_map,
        "probe_checks": probe_checks,
        "verdict": verdict,
        "verdict_zh": verdict_zh,
        "parity_t4_vs_mps_fp32": parity_t4,
        "git_commit": git_commit,
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "env": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "sklearn": sklearn.__version__,
        },
        "circularity_note": "ProtT5-XL is a backbone of SignalP 6.0, TMbed, and DeepLoc 2.0; interpret alongside ECO:0000255 predictor-derived label fractions.",
    }
    (OUT_DIR / "run_record.json").write_text(json.dumps(rec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\n=== STAGE 9 PROTT5-XL VERDICT: {verdict_zh} ({verdict}) ===")
    print(json.dumps(probe_checks, indent=2))
    print(f"[OK] All Stage 9 outputs saved under {OUT_DIR}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 9 ProtT5-XL analysis")
    ap.add_argument("--select-layers-only", action="store_true")
    args = ap.parse_args()
    if args.select_layers_only:
        _select_layers_only()
    else:
        run_full_eval()


if __name__ == "__main__":
    main()
