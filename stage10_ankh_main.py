"""Stage 10 Step 4: Ankh-base layer selection, frozen probing, and E1-E4 evaluation.

Strictly honors stage10_prereg_ankh.md:
  - `--select-layers-only`: reads ONLY main.trainval (cache/ankh/ankh_trainval.h5), NEVER touches test_AB.
    Writes results/stage10_ankh/layer_scan.csv and results/stage10_ankh/frozen_layers.json.
  - Full mode (run ONLY after frozen_layers.json is committed):
    * Trains frozen Ankh-base probes A & B + B1_length (2D make_length_features) / B2_composition /
      B3_shuffle_Ankh / B8_hydro_window baselines with unified alpha grid {0.01..10000}.
    * E1 & E2: opposing single-feature class (unmatched + optimal 1:1 50/50) with 2,000 shared cluster draws.
    * E3 (exploratory): AB vs Neither_final_neg (full + optimal 50/50), cross-feature bleed, cos(w_A, w_B).
    * E4 (Tier 1 causal): dual-feature GS excision on AB (1,631) vs opposing class & Neither (untouched + GS-edited).
    * Post-hoc 5-seed stability on E3 and E1 (explicitly NOT part of frozen replication rule).
"""

from __future__ import annotations

import argparse
import datetime
import json
import platform
import subprocess
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import torch
import transformers
from sklearn.metrics import average_precision_score, roc_auc_score

import config_models as cm
import experiment as exp
from embed import load_h5_aligned
from stage8_wave1_diagnostics import _load_all_splits, make_hydro_window_features
from stage8_wave5_ab_ablation import build_ab_ablation_inputs
from stage8_wave5_polish import _b2_features, _optimal_1d_caliper_match, build_neither_gs_inputs

ANKH_DEV_H5 = cm.ANKH_CACHE_DIR / "ankh_trainval.h5"
ANKH_B3_DEV_H5 = cm.ANKH_CACHE_DIR / "ankh_b3_trainval.h5"
ANKH_TEST_H5 = cm.ANKH_TEST_AB_CACHE_DIR / "ankh_test_AB.h5"
ANKH_B3_TEST_H5 = cm.ANKH_TEST_AB_CACHE_DIR / "ankh_b3_test_AB.h5"
ANKH_AB_ABL_H5 = cm.ANKH_SURGERY_CACHE_DIR / "ankh_ab_ablation.h5"
ANKH_NEG_GS_H5 = cm.ANKH_SURGERY_CACHE_DIR / "ankh_neither_gs.h5"

OUT_DIR = cm.ANKH_RESULTS_DIR
FROZEN_LAYERS_JSON = OUT_DIR / "frozen_layers.json"
LAYER_SCAN_CSV = OUT_DIR / "layer_scan.csv"
FROZEN_PROBES_PATH = OUT_DIR / "frozen_probes_ankh.joblib"


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / max(1e-12, np.linalg.norm(a) * np.linalg.norm(b)))


def _probe_vec_orig(pipe) -> np.ndarray:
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
        "main_auroc": round(a_m, 4), "main_ci_lo": round(ml, 4), "main_ci_hi": round(mh, 4),
        "base_auroc": round(a_b, 4), "base_ci_lo": round(bl, 4), "base_ci_hi": round(bh, 4),
        "diff": round(a_m - a_b, 4), "diff_ci_lo": round(dl, 4), "diff_ci_hi": round(dh, 4),
    }


def _select_layers_only() -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dev_df, _, splits = _load_all_splits()
    tr_set = set(splits["splits"]["main"]["trainval"])
    tr_df = dev_df[dev_df["accession"].isin(tr_set)].sort_values("accession").reset_index(drop=True)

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
        for L in cm.ANKH_LAYER_GRID:
            X = load_h5_aligned(ANKH_DEV_H5, accs, L)
            alpha, cv_auc, _, _ = exp._select_alpha_and_oof(X, y, g, list(cm.ANKH_ALPHA_GRID), seed=cm.MAIN_SEED)
            scan_rows.append({"probe": probe, "layer": int(L), "n_trainval": int(len(sub)), "best_alpha": float(alpha), "cv_mean_auroc": round(float(cv_auc), 6)})
            print(f"[SCAN] Ankh Probe {probe} L{L:2d} | alpha={alpha:g} | 5-fold CV AUROC={cv_auc:.6f}")
            if cv_auc > best_cv:
                best_cv = float(cv_auc)
                best_L = int(L)
                best_details[probe] = {"layer": int(L), "best_alpha": float(alpha), "cv_auc": round(float(cv_auc), 6)}
        frozen[probe] = int(best_L)

    pd.DataFrame(scan_rows).to_csv(LAYER_SCAN_CSV, index=False)
    payload = {
        "model": cm.ANKH_MODEL["repo"],
        "revision": cm.ANKH_MODEL["revision"],
        "layer_grid": list(cm.ANKH_LAYER_GRID),
        "alpha_grid": list(cm.ANKH_ALPHA_GRID),
        "frozen_layer": frozen,
        "details": best_details,
        "selected_on": "main.trainval only (5-fold StratifiedGroupKFold; zero test_AB access)",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    FROZEN_LAYERS_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[OK] Froze Ankh layers: {frozen} -> {FROZEN_LAYERS_JSON}")
    return payload


def _build_X(df: pd.DataFrame, mk: str, ankh_h5: Path | None = None, b3_h5: Path | None = None, layer: int | None = None) -> np.ndarray:
    if mk == "MAIN_ankh":
        return load_h5_aligned(ankh_h5, df["accession"].tolist(), layer)
    if mk == "B3_shuffle_Ankh":
        return load_h5_aligned(b3_h5, df["accession"].tolist(), layer)
    if mk == "B8_hydro_window":
        return make_hydro_window_features(df["sequence"].tolist())
    if mk == "B2_composition":
        return _b2_features(df["sequence"].tolist())
    if mk == "B1_length":
        return exp.make_length_features(df)
    raise ValueError(mk)


def run_full_eval() -> None:
    assert FROZEN_LAYERS_JSON.is_file(), f"Missing {FROZEN_LAYERS_JSON}!"
    frozen_meta = json.loads(FROZEN_LAYERS_JSON.read_text(encoding="utf-8"))
    frozen_L = {k: int(v) for k, v in frozen_meta["frozen_layer"].items()}
    print(f"[INFO] Loaded frozen Ankh layers: {frozen_L}")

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

    models_to_fit = ["MAIN_ankh", "B8_hydro_window", "B2_composition", "B3_shuffle_Ankh", "B1_length"]
    trained: dict[str, dict[str, dict]] = {"A": {}, "B": {}}
    saved_joblib = {}
    for probe, pos_grp in (("A", "A_only"), ("B", "B_only")):
        L = frozen_L[probe]
        tr_sub = dev_df[(dev_df["accession"].isin(tr_set)) & (dev_df["group"].isin([pos_grp, "Neither"]))].sort_values("accession").reset_index(drop=True)
        y_tr = (tr_sub["group"] == pos_grp).astype(int).to_numpy()
        g_tr = tr_sub["cluster_id"].to_numpy()
        for mk in models_to_fit:
            X_tr = _build_X(tr_sub, mk, ankh_h5=ANKH_DEV_H5, b3_h5=ANKH_B3_DEV_H5, layer=L)
            res = exp.run_probe(X_tr, y_tr, g_tr, X_tr[:10], y_tr[:10], alpha_grid=list(cm.ANKH_ALPHA_GRID), seed=cm.MAIN_SEED)
            trained[probe][mk] = {"pipe": res["pipe"], "best_alpha": float(res["best_alpha"]), "threshold": float(res["threshold"]), "cv_auc": float(res["cv_auc"]), "layer": L}
            if mk == "MAIN_ankh":
                saved_joblib[probe] = {k: res[k] for k in ("pipe", "best_alpha", "threshold", "cv_auc")} | {"layer": L}
                print(f"[FIT] MAIN_ankh Probe {probe} L{L} | alpha={res['best_alpha']:g} | CV={res['cv_auc']:.5f} | thr={res['threshold']:.3f}")
    joblib.dump(saved_joblib, FROZEN_PROBES_PATH)

    # cos(w_A, w_B)
    cos_info: dict = {"L_A": frozen_L["A"], "L_B": frozen_L["B"]}
    if frozen_L["A"] == frozen_L["B"]:
        cos_info["cos_wA_wB_shared"] = round(_cos(_probe_vec_orig(trained["A"]["MAIN_ankh"]["pipe"]), _probe_vec_orig(trained["B"]["MAIN_ankh"]["pipe"])), 4)
    else:
        for Ls in sorted({frozen_L["A"], frozen_L["B"]}):
            vecs = {}
            for probe, pos_grp in (("A", "A_only"), ("B", "B_only")):
                tr_sub = dev_df[(dev_df["accession"].isin(tr_set)) & (dev_df["group"].isin([pos_grp, "Neither"]))].sort_values("accession").reset_index(drop=True)
                Xs = load_h5_aligned(ANKH_DEV_H5, tr_sub["accession"].tolist(), Ls)
                y_tr = (tr_sub["group"] == pos_grp).astype(int).to_numpy()
                g_tr = tr_sub["cluster_id"].to_numpy()
                rr = exp.run_probe(Xs, y_tr, g_tr, Xs[:10], y_tr[:10], alpha_grid=[trained[probe]["MAIN_ankh"]["best_alpha"]], seed=cm.MAIN_SEED)
                vecs[probe] = _probe_vec_orig(rr["pipe"])
            cos_info[f"cos_wA_wB_shared_L{Ls}"] = round(_cos(vecs["A"], vecs["B"]), 4)

    def _score_df(probe: str, mk: str, df_sub: pd.DataFrame, is_test: bool) -> np.ndarray:
        X = _build_X(df_sub, mk, ankh_h5=(ANKH_TEST_H5 if is_test else ANKH_DEV_H5), b3_h5=(ANKH_B3_TEST_H5 if is_test else ANKH_B3_DEV_H5), layer=frozen_L[probe])
        return trained[probe][mk]["pipe"].predict_proba(X)[:, 1]

    # E1 & E2
    e12_rows = []
    e2_summary: dict[str, dict] = {}
    for probe, other_lbl in (("A", "B_only_val"), ("B", "A_only_val")):
        opp_df = opp_dfs[probe]
        mp, mn, mm = _optimal_1d_caliper_match(ab_df, opp_df, 0.15)
        for regime, p_df, n_df, smd_val in (("unmatched", ab_df, opp_df, np.nan), ("optimal_50_50", mp, mn, mm["max_abs_smd_after"])):
            y_e = np.concatenate([np.ones(len(p_df), dtype=int), np.zeros(len(n_df), dtype=int)])
            g_e = np.concatenate([p_df["cluster_id"].to_numpy(), n_df["cluster_id"].to_numpy()])
            draws_e = exp.cluster_bootstrap_indices(g_e, y_e, cm.N_BOOTSTRAP, cm.MAIN_SEED)
            s_main = np.concatenate([_score_df(probe, "MAIN_ankh", p_df, True), _score_df(probe, "MAIN_ankh", n_df, False)])
            bm = exp.boot_metrics(y_e, s_main, draws_e)
            ml, mh = _boot_ci(bm)
            e12_rows.append({"probe": probe, "comparison": f"AB_vs_{other_lbl}", "regime": regime, "n_pos": len(p_df), "n_neg": len(n_df), "max_abs_smd": smd_val, "model": "MAIN_ankh", "auroc": round(float(roc_auc_score(y_e, s_main)), 4), "ci_lo": round(ml, 4), "ci_hi": round(mh, 4), "auprc": round(float(average_precision_score(y_e, s_main)), 4), "diff_main_minus_base": np.nan, "diff_ci_lo": np.nan, "diff_ci_hi": np.nan})
            if regime == "optimal_50_50":
                e2_summary[probe] = {}
            for base_k in ("B8_hydro_window", "B2_composition", "B3_shuffle_Ankh", "B1_length"):
                s_b = np.concatenate([_score_df(probe, base_k, p_df, True), _score_df(probe, base_k, n_df, False)])
                ps = _paired_summary(y_e, s_main, s_b, draws_e)
                e12_rows.append({"probe": probe, "comparison": f"AB_vs_{other_lbl}", "regime": regime, "n_pos": len(p_df), "n_neg": len(n_df), "max_abs_smd": smd_val, "model": base_k, "auroc": ps["base_auroc"], "ci_lo": ps["base_ci_lo"], "ci_hi": ps["base_ci_hi"], "auprc": round(float(average_precision_score(y_e, s_b)), 4), "diff_main_minus_base": ps["diff"], "diff_ci_lo": ps["diff_ci_lo"], "diff_ci_hi": ps["diff_ci_hi"]})
                if regime == "optimal_50_50" and base_k in ("B8_hydro_window", "B2_composition", "B3_shuffle_Ankh"):
                    e2_summary[probe][base_k] = {"diff": ps["diff"], "ci_lo": ps["diff_ci_lo"], "ci_hi": ps["diff_ci_hi"]}
                    print(f"[E2] Ankh Probe {probe} opt50 MAIN-{base_k:15s}: {ps['main_auroc']:.4f} vs {ps['base_auroc']:.4f} | Δ={ps['diff']:+.4f} [{ps['diff_ci_lo']:+.4f}, {ps['diff_ci_hi']:+.4f}]")
    pd.DataFrame(e12_rows).to_csv(OUT_DIR / "e1_e2_opposing.csv", index=False)

    # E3 & Bleed
    e3_rows = []
    mp_n, mn_n, _ = _optimal_1d_caliper_match(ab_df, nte_df, 0.15)
    for probe in ("A", "B"):
        thr = trained[probe]["MAIN_ankh"]["threshold"]
        for regime, p_df, n_df in (("full", ab_df, nte_df), ("optimal_50_50", mp_n, mn_n)):
            y_e = np.concatenate([np.ones(len(p_df), dtype=int), np.zeros(len(n_df), dtype=int)])
            g_e = np.concatenate([p_df["cluster_id"].to_numpy(), n_df["cluster_id"].to_numpy()])
            draws_e = exp.cluster_bootstrap_indices(g_e, y_e, cm.N_BOOTSTRAP, cm.MAIN_SEED)
            s_main = np.concatenate([_score_df(probe, "MAIN_ankh", p_df, True), _score_df(probe, "MAIN_ankh", n_df, True)])
            bm = exp.boot_metrics(y_e, s_main, draws_e)
            ml, mh = _boot_ci(bm)
            e3_rows.append({"probe": probe, "endpoint": "E3_AB_vs_Neither", "regime": regime, "n_pos": len(p_df), "n_neg": len(n_df), "model": "MAIN_ankh", "auroc": round(float(roc_auc_score(y_e, s_main)), 4), "ci_lo": round(ml, 4), "ci_hi": round(mh, 4), "auprc": round(float(average_precision_score(y_e, s_main)), 4), "pos_gt_thr_pct": round(100.0 * float(np.mean(s_main[: len(p_df)] >= thr)), 2), "diff_main_minus_base": np.nan, "diff_ci_lo": np.nan, "diff_ci_hi": np.nan})
            for base_k in ("B8_hydro_window", "B2_composition", "B3_shuffle_Ankh", "B1_length"):
                s_b = np.concatenate([_score_df(probe, base_k, p_df, True), _score_df(probe, base_k, n_df, True)])
                ps = _paired_summary(y_e, s_main, s_b, draws_e)
                e3_rows.append({"probe": probe, "endpoint": "E3_AB_vs_Neither", "regime": regime, "n_pos": len(p_df), "n_neg": len(n_df), "model": base_k, "auroc": ps["base_auroc"], "ci_lo": ps["base_ci_lo"], "ci_hi": ps["base_ci_hi"], "auprc": round(float(average_precision_score(y_e, s_b)), 4), "pos_gt_thr_pct": np.nan, "diff_main_minus_base": ps["diff"], "diff_ci_lo": ps["diff_ci_lo"], "diff_ci_hi": ps["diff_ci_hi"]})
        opp_df = opp_dfs[probe]
        y_bl = np.concatenate([np.ones(len(opp_df), dtype=int), np.zeros(len(nva_df), dtype=int)])
        g_bl = np.concatenate([opp_df["cluster_id"].to_numpy(), nva_df["cluster_id"].to_numpy()])
        draws_bl = exp.cluster_bootstrap_indices(g_bl, y_bl, cm.N_BOOTSTRAP, cm.MAIN_SEED)
        s_ov = _score_df(probe, "MAIN_ankh", opp_df, False)
        s_nv = _score_df(probe, "MAIN_ankh", nva_df, False)
        s_bl = np.concatenate([s_ov, s_nv])
        bbl = exp.boot_metrics(y_bl, s_bl, draws_bl)
        bl_lo, bl_hi = _boot_ci(bbl)
        e3_rows.append({"probe": probe, "endpoint": "E3_bleed_other_vs_Nval", "regime": "val_50_50", "n_pos": len(opp_df), "n_neg": len(nva_df), "model": "MAIN_ankh", "auroc": round(float(roc_auc_score(y_bl, s_bl)), 4), "ci_lo": round(bl_lo, 4), "ci_hi": round(bl_hi, 4), "auprc": round(float(average_precision_score(y_bl, s_bl)), 4), "pos_gt_thr_pct": round(100.0 * float(np.mean(s_ov >= thr)), 2), "diff_main_minus_base": np.nan, "diff_ci_lo": np.nan, "diff_ci_hi": np.nan})
        print(f"[BLEED] Ankh Probe {probe} other_1feat vs Nval: AUROC={roc_auc_score(y_bl, s_bl):.4f} [{bl_lo:.4f}, {bl_hi:.4f}] | >thr={100*np.mean(s_ov>=thr):.1f}%")
    pd.DataFrame(e3_rows).to_csv(OUT_DIR / "e3_continuity_and_bleed.csv", index=False)

    # Post-hoc 5-seed stability
    seed_rows = []
    for probe, pos_grp in (("A", "A_only"), ("B", "B_only")):
        L = frozen_L[probe]
        alpha_f = trained[probe]["MAIN_ankh"]["best_alpha"]
        X_ab = load_h5_aligned(ANKH_TEST_H5, ab_df["accession"].tolist(), L)
        X_nt = load_h5_aligned(ANKH_TEST_H5, nte_df["accession"].tolist(), L)
        opp_df = opp_dfs[probe]
        X_ov = load_h5_aligned(ANKH_DEV_H5, opp_df["accession"].tolist(), L)
        y_e3 = np.concatenate([np.ones(len(ab_df)), np.zeros(len(nte_df))])
        y_e1 = np.concatenate([np.ones(len(ab_df)), np.zeros(len(opp_df))])
        for s in cm.SEEDS:
            sp = splits["splits"][f"seed_{s}"]
            tr_sub = dev_df[(dev_df["accession"].isin(set(sp["trainval"]))) & (dev_df["group"].isin([pos_grp, "Neither"]))].sort_values("accession").reset_index(drop=True)
            Xs = load_h5_aligned(ANKH_DEV_H5, tr_sub["accession"].tolist(), L)
            ys = (tr_sub["group"] == pos_grp).astype(int).to_numpy()
            gs = tr_sub["cluster_id"].to_numpy()
            rr = exp.run_probe(Xs, ys, gs, Xs[:10], ys[:10], alpha_grid=[alpha_f], seed=s)
            pp = rr["pipe"]
            e3_a = float(roc_auc_score(y_e3, np.concatenate([pp.predict_proba(X_ab)[:, 1], pp.predict_proba(X_nt)[:, 1]])))
            e1_a = float(roc_auc_score(y_e1, np.concatenate([pp.predict_proba(X_ab)[:, 1], pp.predict_proba(X_ov)[:, 1]])))
            seed_rows.append({"probe": probe, "seed": s, "layer": L, "alpha": alpha_f, "e3_test_auroc": round(e3_a, 4), "e1_opposing_auroc": round(e1_a, 4)})
    sdf = pd.DataFrame(seed_rows)
    sdf.to_csv(OUT_DIR / "five_seed_stability.csv", index=False)

    # E4: AB dual-feature GS excision (if Tier 1 HDF5s exist)
    e4_summary: dict = {}
    if ANKH_AB_ABL_H5.is_file() and ANKH_NEG_GS_H5.is_file():
        _, ab_meta, _ = build_ab_ablation_inputs(ab_df)
        _, neg_meta, _ = build_neither_gs_inputs(nte_df, ab_df)
        kept_accs = sorted(ab_meta["orig_accession"].unique().tolist())
        ab_kept = by_te.loc[kept_accs].reset_index()
        neg_accs_s = sorted(nte_df["accession"].tolist())
        neg_clu = by_te.loc[neg_accs_s]["cluster_id"].to_numpy()
        ab_clu = ab_kept["cluster_id"].to_numpy()

        e4_rows = []
        for probe, opp_lbl, target_arm in (("A", "B_only_val", "excise_TM_gs"), ("B", "A_only_val", "excise_SP_gs")):
            L = frozen_L[probe]
            pipe = trained[probe]["MAIN_ankh"]["pipe"]
            opp_df = opp_dfs[probe]
            s_arms = {"orig_AB": pipe.predict_proba(load_h5_aligned(ANKH_TEST_H5, kept_accs, L))[:, 1]}
            for arm in ("excise_SP_gs", "excise_TM_gs", "excise_BOTH_gs", "sham_ab_gs"):
                ids = ab_meta[ab_meta["arm"] == arm].set_index("orig_accession").loc[kept_accs]["ablation_id"].tolist()
                s_arms[arm] = pipe.predict_proba(load_h5_aligned(ANKH_AB_ABL_H5, ids, L))[:, 1]
            s_opp = pipe.predict_proba(load_h5_aligned(ANKH_DEV_H5, opp_df["accession"].tolist(), L))[:, 1]
            s_nu = pipe.predict_proba(load_h5_aligned(ANKH_TEST_H5, neg_accs_s, L))[:, 1]
            neg_sp_ids = neg_meta[neg_meta["arm"] == "neither_gs_sp_len"].set_index("orig_accession").loc[neg_accs_s]["edit_id"].tolist()
            neg_both_ids = neg_meta[neg_meta["arm"] == "neither_gs_both_len"].set_index("orig_accession").loc[neg_accs_s]["edit_id"].tolist()
            s_nsp = pipe.predict_proba(load_h5_aligned(ANKH_NEG_GS_H5, neg_sp_ids, L))[:, 1]
            s_nboth = pipe.predict_proba(load_h5_aligned(ANKH_NEG_GS_H5, neg_both_ids, L))[:, 1]

            e4_summary[probe] = {}
            for nlbl, sn, nc in ((opp_lbl, s_opp, opp_df["cluster_id"].to_numpy()), ("Neither_untouched", s_nu, neg_clu), ("Neither_gs_both_len", s_nboth, neg_clu)):
                yn = np.concatenate([np.ones(len(ab_kept), dtype=int), np.zeros(len(sn), dtype=int)])
                gn = np.concatenate([ab_clu, nc])
                dn = exp.cluster_bootstrap_indices(gn, yn, cm.N_BOOTSTRAP, cm.MAIN_SEED)
                s_orig = np.concatenate([s_arms["orig_AB"], sn])
                b_orig = exp.boot_metrics(yn, s_orig, dn)
                a_orig = float(roc_auc_score(yn, s_orig))
                for arm in ("orig_AB", "sham_ab_gs", "excise_SP_gs", "excise_TM_gs", "excise_BOTH_gs"):
                    sa = np.concatenate([s_arms[arm], sn])
                    ba = exp.boot_metrics(yn, sa, dn)
                    drop = b_orig - ba
                    a_arm = float(roc_auc_score(yn, sa))
                    e4_rows.append({"probe": probe, "neg_group": nlbl, "arm": arm, "n_pos": len(ab_kept), "n_neg": len(sn), "auroc": round(a_arm, 4), "ci_lo": round(float(np.percentile(ba, 2.5)), 4), "ci_hi": round(float(np.percentile(ba, 97.5)), 4), "delta_orig_minus_arm": np.nan if arm == "orig_AB" else round(a_orig - a_arm, 4), "delta_ci_lo": np.nan if arm == "orig_AB" else round(float(np.percentile(drop, 2.5)), 4), "delta_ci_hi": np.nan if arm == "orig_AB" else round(float(np.percentile(drop, 97.5)), 4)})
                    if nlbl == opp_lbl and arm in (target_arm, "sham_ab_gs"):
                        key = "target" if arm == target_arm else "sham"
                        e4_summary[probe][key] = {"orig": round(a_orig, 4), "excised": round(a_arm, 4), "drop": round(a_orig - a_arm, 4), "ci_lo": round(float(np.percentile(drop, 2.5)), 4), "ci_hi": round(float(np.percentile(drop, 97.5)), 4)}
            # Direct GS artifact check on Neither
            art_sp = float(roc_auc_score(np.concatenate([np.ones(len(s_nsp)), np.zeros(len(s_nu))]), np.concatenate([s_nsp, s_nu])))
            art_bo = float(roc_auc_score(np.concatenate([np.ones(len(s_nboth)), np.zeros(len(s_nu))]), np.concatenate([s_nboth, s_nu])))
            e4_summary[probe]["artifact_neither_gs_sp"] = round(art_sp, 4)
            e4_summary[probe]["artifact_neither_gs_both"] = round(art_bo, 4)
            print(f"[E4] Ankh Probe {probe} vs {opp_lbl} {target_arm}: {e4_summary[probe]['target']['orig']:.4f} -> {e4_summary[probe]['target']['excised']:.4f} | drop=+{e4_summary[probe]['target']['drop']:.4f} [{e4_summary[probe]['target']['ci_lo']:+.4f}, {e4_summary[probe]['target']['ci_hi']:+.4f}]")
        pd.DataFrame(e4_rows).to_csv(OUT_DIR / "e4_ab_excision.csv", index=False)

    # Pre-specified replication verdict (E2 and E4 ONLY; NOT specificity)
    probe_checks = {}
    for p in ("A", "B"):
        b8_lo = e2_summary[p]["B8_hydro_window"]["ci_lo"]
        b2_lo = e2_summary[p]["B2_composition"]["ci_lo"]
        e4_lo = e4_summary[p]["target"]["ci_lo"] if p in e4_summary else -1.0
        probe_checks[p] = {
            "e2_pass_b8_and_b2": bool(b8_lo > 0 and b2_lo > 0),
            "e2_b8_ci_lo": b8_lo, "e2_b2_ci_lo": b2_lo,
            "e4_drop_ci_lo": e4_lo, "e4_pass_gt_020": bool(e4_lo > 0.20), "e4_pass_gt_010": bool(e4_lo > 0.10),
        }
    if probe_checks["A"]["e2_pass_b8_and_b2"] and probe_checks["B"]["e2_pass_b8_and_b2"] and probe_checks["A"]["e4_pass_gt_020"] and probe_checks["B"]["e4_pass_gt_020"]:
        verdict, verdict_zh = "FULL_REPLICATION", "复现成立"
    elif (not (probe_checks["A"]["e2_pass_b8_and_b2"] or probe_checks["B"]["e2_pass_b8_and_b2"])) or (not (probe_checks["A"]["e4_pass_gt_010"] or probe_checks["B"]["e4_pass_gt_010"])):
        verdict, verdict_zh = "NON_REPLICATION", "未复现"
    else:
        verdict, verdict_zh = "PARTIAL_REPLICATION", "部分复现"

    git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    parity_p = OUT_DIR / "parity_t4_vs_mps.json"
    rec = {
        "model": cm.ANKH_MODEL["repo"], "revision": cm.ANKH_MODEL["revision"],
        "frozen_layers": frozen_L, "cos_wA_wB": cos_info,
        "alpha_grid": list(cm.ANKH_ALPHA_GRID),
        "best_alpha": {p: trained[p]["MAIN_ankh"]["best_alpha"] for p in ("A", "B")},
        "e2_summary": e2_summary, "e4_summary": e4_summary,
        "probe_checks": probe_checks, "verdict": verdict, "verdict_zh": verdict_zh,
        "post_hoc_5seed_sd": {
            p: {
                "e3_sd": round(float(sdf[sdf["probe"] == p]["e3_test_auroc"].std(ddof=1)), 4),
                "e1_sd": round(float(sdf[sdf["probe"] == p]["e1_opposing_auroc"].std(ddof=1)), 4),
            } for p in ("A", "B")
        },
        "parity_t4_vs_mps": json.loads(parity_p.read_text(encoding="utf-8")) if parity_p.is_file() else None,
        "git_commit": git_commit,
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "env": {"python": platform.python_version(), "torch": torch.__version__, "transformers": transformers.__version__, "sklearn": sklearn.__version__},
        "note": "Locally timestamped pre-specified endpoints (no prior external OSF). FULL_REPLICATION checks E2 & E4 only (not bleed/specificity).",
    }
    (OUT_DIR / "run_record.json").write_text(json.dumps(rec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\n=== STAGE 10 ANKH-BASE VERDICT: {verdict_zh} ({verdict}) ===")
    print(json.dumps(probe_checks, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--select-layers-only", action="store_true")
    args = ap.parse_args()
    if args.select_layers_only:
        _select_layers_only()
    else:
        run_full_eval()


if __name__ == "__main__":
    main()
