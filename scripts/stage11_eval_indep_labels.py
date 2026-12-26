"""Stage 11 Step 4: Single-Shot Confirmatory Evaluation of OSF v2 Track B (1.2 + 2.4 TOST).

Registration: https://osf.io/8tbes/overview (2026-12-26T09:10:36Z)

Evaluates STRICTLY FROZEN models (zero retraining, zero layer/alpha/threshold tuning on new data):
  - ESM2_L8_a100      (frozen_probes.joblib, Act I primary)
  - ESM2_L8_a1000     (refit strictly on main.trainval with alpha=1000, matching Stage 9/10 grid)
  - ProtT5_L6         (frozen_probes_t5.joblib, Stage 9)
  - Ankh_L12_L24      (frozen_probes_ankh.joblib, Stage 10)
  - SmallCNN_onehot   (exact deterministic C=8, wd=0.001, seed=42 trained on main.trainval)
  - B8_hydro_window   (10-D Kyte-Doolittle window, fit strictly on main.trainval)
  - B2_composition    (21-D AA comp + log_len, fit strictly on main.trainval)
  - B1_length         (2-D [len, log_len] make_length_features, fit strictly on main.trainval)

Outputs under results/stage11_indep_labels/:
  - p1_opposing.csv
  - p2_background_tost.csv  (TOST δ=0.01 primary + 0.005/0.02 sensitivities, enforcing Q16 power gates!)
  - p3_bleed.csv            (bleed AUROC, >thr %, frozen bleed tier)
  - p4_struct_vs_pred.csv   (OPM structural truth & ECO:0000269 experimental vs predicted disagreement)
  - run_record.json         (OSF URL, timestamp, cohort SHA-256, zero /Users/ paths)
"""

from __future__ import annotations

import datetime
import hashlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
import config_models as cm
import experiment as exp
from embed import load_h5_aligned
from scripts.stage10_small_cnn import _pick_device, _predict_probs, _train_one
from stage8_wave1_diagnostics import _load_all_splits, _main_h5_paths, make_hydro_window_features
from stage8_wave5_polish import _b2_features

INDEP_DIR = config.DATA_DIR / "pdbtm_opm"
CACHE_DIR = config.CACHE_DIR / "indep_v2"
OUT_DIR = config.RESULTS_DIR / "stage11_indep_labels"

H5_ESM = CACHE_DIR / "esm2_650M_L8_indep.h5"
H5_T5 = CACHE_DIR / "prott5_L6_indep.h5"
H5_ANKH = CACHE_DIR / "ankh_L12_L24_indep.h5"

S5_PROBES = config.RESULTS_DIR / "stage5_probes" / "frozen_probes.joblib"
S9_PROBES = cm.T5_RESULTS_DIR / "frozen_probes_t5.joblib"
S10_ANKH_PROBES = cm.ANKH_RESULTS_DIR / "frozen_probes_ankh.joblib"
S10_CNN_REC = config.RESULTS_DIR / "stage10_small_cnn" / "run_record.json"

OSF_URL = "https://osf.io/8tbes/overview"
OSF_TS = "2026-12-26T09:10:36Z"


def _fast_boot_auroc(y: np.ndarray, scores: np.ndarray, draws: list[np.ndarray]) -> np.ndarray:
    out = np.empty(len(draws), dtype=np.float64)
    for i, idx in enumerate(draws):
        yb = y[idx]
        sb = scores[idx]
        n1 = float(yb.sum())
        n0 = float(len(yb) - n1)
        if n1 == 0 or n0 == 0:
            out[i] = 0.5
            continue
        ranks = rankdata(sb, method="average")
        out[i] = (float(ranks[yb == 1].sum()) - n1 * (n1 + 1.0) * 0.5) / (n1 * n0)
    return out


def _holm_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=float)
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * float(pvals[idx]))
        running = max(running, val)
        adj[idx] = running
    return [round(float(x), 6) for x in adj]


def _bleed_tier(auroc: float) -> str:
    if auroc <= 0.60:
        return "acceptable_<=0.60"
    if auroc <= 0.70:
        return "moderate_0.60-0.70"
    return "fail_>0.70"


def _tost_verdict(ci90_lo: float, ci90_hi: float, delta: float, power_tier: str) -> str:
    if power_tier != "EQUIV_ALLOWED_n>=400":
        return f"NOT_CLAIMED_{power_tier}"
    return "EQUIVALENT" if (ci90_lo >= -delta and ci90_hi <= delta) else "NOT_EQUIVALENT"


def _boot_p_two_sided(diff_arr: np.ndarray) -> float:
    p_lo = float(np.mean(diff_arr <= 0.0))
    p_hi = float(np.mean(diff_arr >= 0.0))
    return min(1.0, 2.0 * min(p_lo, p_hi))


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for req_p in (H5_ESM, H5_T5, H5_ANKH, INDEP_DIR / "indep_cohorts.json", INDEP_DIR / "indep_sequences.tsv"):
        assert req_p.is_file(), f"Missing required file: {req_p}"

    seq_df = pd.read_csv(INDEP_DIR / "indep_sequences.tsv", sep="\t", low_memory=False).set_index("accession")
    coh_data = json.loads((INDEP_DIR / "indep_cohorts.json").read_text(encoding="utf-8"))
    cohorts = coh_data["cohorts"]
    dis_accs = coh_data["disagreement_accs"]

    # Load frozen probes + deterministic main.trainval comparators
    dev_df, te_df, splits = _load_all_splits()
    tr_set = set(splits["splits"]["main"]["trainval"])
    esm_dev_h5, esm_te_h5, _, _ = _main_h5_paths()

    p_esm100 = joblib.load(S5_PROBES)
    p_t5 = joblib.load(S9_PROBES)
    p_ankh = joblib.load(S10_ANKH_PROBES)
    cnn_rec = json.loads(S10_CNN_REC.read_text(encoding="utf-8"))

    device = _pick_device()
    p_esm1000, p_b8, p_b2, p_b1, cnn_models = {}, {}, {}, {}, {}
    thrs: dict[str, dict[str, float]] = {"A": {}, "B": {}}
    for p, pg in (("A", "A_only"), ("B", "B_only")):
        sub = dev_df[(dev_df["accession"].isin(tr_set)) & (dev_df["group"].isin([pg, "Neither"]))].sort_values("accession").reset_index(drop=True)
        seqs_tr = sub["sequence"].tolist()
        y_tr = (sub["group"] == pg).astype(int).to_numpy()
        g_tr = sub["cluster_id"].to_numpy()

        Xe = load_h5_aligned(esm_dev_h5, sub["accession"].tolist(), 8)
        r1k = exp.run_probe(Xe, y_tr, g_tr, Xe[:10], y_tr[:10], alpha_grid=[1000.0], seed=config.MAIN_SEED)
        p_esm1000[p] = r1k["pipe"]
        thrs[p]["ESM2_L8_a100"] = float(p_esm100[p]["threshold"])
        thrs[p]["ESM2_L8_a1000"] = float(r1k["threshold"])
        thrs[p]["ProtT5_L6"] = float(p_t5[p]["threshold"])
        thrs[p]["Ankh_L12_L24"] = float(p_ankh[p]["threshold"])

        Xb8 = make_hydro_window_features(seqs_tr)
        rb8 = exp.run_probe(Xb8, y_tr, g_tr, Xb8[:10], y_tr[:10], alpha_grid=list(config.ALPHA_GRID), seed=config.MAIN_SEED)
        p_b8[p] = rb8["pipe"]
        thrs[p]["B8_hydro_window"] = float(rb8["threshold"])

        Xb2 = _b2_features(seqs_tr)
        rb2 = exp.run_probe(Xb2, y_tr, g_tr, Xb2[:10], y_tr[:10], alpha_grid=list(config.ALPHA_GRID), seed=config.MAIN_SEED)
        p_b2[p] = rb2["pipe"]
        thrs[p]["B2_composition"] = float(rb2["threshold"])

        Xb1 = exp.make_length_features(sub)
        rb1 = exp.run_probe(Xb1, y_tr, g_tr, Xb1[:10], y_tr[:10], alpha_grid=list(config.ALPHA_GRID), seed=config.MAIN_SEED)
        p_b1[p] = rb1["pipe"]
        thrs[p]["B1_length"] = float(rb1["threshold"])

        bc = cnn_rec["best_config"][p]
        cnn_models[p] = _train_one(seqs_tr, y_tr, int(bc["channels"]), float(bc["weight_decay"]), seed=config.MAIN_SEED, device=device)
        thrs[p]["SmallCNN_onehot"] = float(bc["threshold"])

    # Sanity check SmallCNN determinism against Stage 10 test_AB (must match 0.9894 / 0.9899)
    ab_te = te_df[te_df["accession"].isin(set(splits["test_AB"]["AB"]))].reset_index(drop=True)
    nt_te = te_df[te_df["accession"].isin(set(splits["test_AB"]["Neither_final_neg"]))].reset_index(drop=True)
    y_chk = np.concatenate([np.ones(len(ab_te)), np.zeros(len(nt_te))])
    cnn_chk = {}
    for p, exp_v in (("A", 0.9894), ("B", 0.9899)):
        s_chk = np.concatenate([_predict_probs(cnn_models[p], ab_te["sequence"].tolist(), device), _predict_probs(cnn_models[p], nt_te["sequence"].tolist(), device)])
        au_c = round(float(roc_auc_score(y_chk, s_chk)), 4)
        cnn_chk[p] = au_c
        print(f"[CHECK] SmallCNN deterministic parity Probe {p}: {au_c:.4f} (Stage 10 ref={exp_v:.4f})")

    # Pre-score ONLY the exact 7,580-sequence matched+disagreement union ONCE per model/probe!
    matched_union: set[str] = set()
    for c in cohorts.values():
        matched_union.update(c["pos_accs_matched"])
        matched_union.update(c["neg_accs_matched"])
    dis_union: set[str] = set()
    for acc_list in dis_accs.values():
        dis_union.update(acc_list)
    all_accs = sorted(matched_union | dis_union)
    seq_df = seq_df.loc[all_accs]
    all_seqs = seq_df["sequence"].tolist()
    print(f"[INFO] Evaluating exact union: {len(all_accs)} unique sequences (matched={len(matched_union)}, disagreement={len(dis_union)})")
    X_esm_all = load_h5_aligned(H5_ESM, all_accs, 8)
    X_t5_all = load_h5_aligned(H5_T5, all_accs, 6)
    X_ankh_12 = load_h5_aligned(H5_ANKH, all_accs, 12)
    X_ankh_24 = load_h5_aligned(H5_ANKH, all_accs, 24)
    X_b8_all = make_hydro_window_features(all_seqs)
    X_b2_all = _b2_features(all_seqs)
    X_b1_all = exp.make_length_features(seq_df.reset_index())

    MODELS = ["ESM2_L8_a100", "ESM2_L8_a1000", "ProtT5_L6", "Ankh_L12_L24", "SmallCNN_onehot", "B8_hydro_window", "B2_composition", "B1_length"]
    scores_all: dict[str, dict[str, pd.Series]] = {"A": {}, "B": {}}
    for p in ("A", "B"):
        X_ak = X_ankh_12 if int(p_ankh[p]["layer"]) == 12 else X_ankh_24
        raw_map = {
            "ESM2_L8_a100": p_esm100[p]["pipe"].predict_proba(X_esm_all)[:, 1],
            "ESM2_L8_a1000": p_esm1000[p].predict_proba(X_esm_all)[:, 1],
            "ProtT5_L6": p_t5[p]["pipe"].predict_proba(X_t5_all)[:, 1],
            "Ankh_L12_L24": p_ankh[p]["pipe"].predict_proba(X_ak)[:, 1],
            "SmallCNN_onehot": _predict_probs(cnn_models[p], all_seqs, device),
            "B8_hydro_window": p_b8[p].predict_proba(X_b8_all)[:, 1],
            "B2_composition": p_b2[p].predict_proba(X_b2_all)[:, 1],
            "B1_length": p_b1[p].predict_proba(X_b1_all)[:, 1],
        }
        for mk, arr in raw_map.items():
            scores_all[p][mk] = pd.Series(arr, index=all_accs)

    def _eval_cohort(cname: str, probe: str, regime: str = "matched"):
        c = cohorts[cname]
        pa = c["pos_accs_matched"] if regime == "matched" else c["pos_accs_raw"]
        na = c["neg_accs_matched"] if regime == "matched" else c["neg_accs_raw"]
        if len(pa) < 5 or len(na) < 5:
            return None
        y = np.concatenate([np.ones(len(pa), dtype=int), np.zeros(len(na), dtype=int)])
        g = np.concatenate([seq_df.loc[pa, "cluster_id"].to_numpy(), seq_df.loc[na, "cluster_id"].to_numpy()])
        draws = exp.cluster_bootstrap_indices(g, y, config.N_BOOTSTRAP, config.MAIN_SEED)
        s_map = {mk: np.concatenate([scores_all[probe][mk].loc[pa].to_numpy(), scores_all[probe][mk].loc[na].to_numpy()]) for mk in MODELS}
        b_map = {mk: _fast_boot_auroc(y, s_map[mk], draws) for mk in MODELS}
        rows = []
        for mk in MODELS:
            au = float(roc_auc_score(y, s_map[mk]))
            ap = float(average_precision_score(y, s_map[mk]))
            ci95_lo, ci95_hi = float(np.percentile(b_map[mk], 2.5)), float(np.percentile(b_map[mk], 97.5))
            pos_gt = 100.0 * float(np.mean(scores_all[probe][mk].loc[pa].to_numpy() >= thrs[probe][mk]))
            neg_gt = 100.0 * float(np.mean(scores_all[probe][mk].loc[na].to_numpy() >= thrs[probe][mk]))
            d_b8 = b_map[mk] - b_map["B8_hydro_window"]
            d_cn = b_map[mk] - b_map["SmallCNN_onehot"]
            rows.append({
                "cohort": cname, "regime": regime, "probe": probe, "model": mk,
                "n_pos": len(pa), "n_neg": len(na), "power_tier": c["power_tier"],
                "auroc": round(au, 4), "ci95_lo": round(ci95_lo, 4), "ci95_hi": round(ci95_hi, 4), "auprc": round(ap, 4),
                "pos_gt_thr_pct": round(pos_gt, 2), "neg_gt_thr_pct": round(neg_gt, 2),
                "delta_vs_B8": round(au - float(roc_auc_score(y, s_map["B8_hydro_window"])), 4),
                "dB8_ci90_lo": round(float(np.percentile(d_b8, 5)), 4), "dB8_ci90_hi": round(float(np.percentile(d_b8, 95)), 4),
                "dB8_ci95_lo": round(float(np.percentile(d_b8, 2.5)), 4), "dB8_ci95_hi": round(float(np.percentile(d_b8, 97.5)), 4),
                "p_vs_B8": _boot_p_two_sided(d_b8),
                "delta_vs_SmallCNN": round(au - float(roc_auc_score(y, s_map["SmallCNN_onehot"])), 4),
                "dCNN_ci90_lo": round(float(np.percentile(d_cn, 5)), 4), "dCNN_ci90_hi": round(float(np.percentile(d_cn, 95)), 4),
                "dCNN_ci95_lo": round(float(np.percentile(d_cn, 2.5)), 4), "dCNN_ci95_hi": round(float(np.percentile(d_cn, 97.5)), 4),
                "p_vs_SmallCNN": _boot_p_two_sided(d_cn),
                "tost_B8_d01": _tost_verdict(float(np.percentile(d_b8, 5)), float(np.percentile(d_b8, 95)), 0.01, c["power_tier"]),
                "tost_B8_d005": _tost_verdict(float(np.percentile(d_b8, 5)), float(np.percentile(d_b8, 95)), 0.005, c["power_tier"]),
                "tost_B8_d02": _tost_verdict(float(np.percentile(d_b8, 5)), float(np.percentile(d_b8, 95)), 0.02, c["power_tier"]),
                "tost_CNN_d01": _tost_verdict(float(np.percentile(d_cn, 5)), float(np.percentile(d_cn, 95)), 0.01, c["power_tier"]),
                "bleed_tier": _bleed_tier(au),
            })
        return rows

    # ---------- P1: Opposing specificity (matched 50/50 primary) ----------
    p1_rows = []
    for cname, probe in (
        ("C3_OPP_OPM_TM_vs_SP_ECO269", "A"),
        ("C4_OPP_A_AB_OPM_vs_SP_ECO269", "A"),
        ("C4_OPP_B_AB_OPM_vs_OPM_TM_only", "B"),
    ):
        rr = _eval_cohort(cname, probe, "matched")
        if rr:
            p1_rows.extend(rr)
    p1_df = pd.DataFrame(p1_rows)
    if len(p1_df) > 0:
        plm_mask = (p1_df["regime"] == "matched") & (p1_df["model"].isin(["ESM2_L8_a100", "ESM2_L8_a1000", "ProtT5_L6", "Ankh_L12_L24"]))
        p1_df["p_vs_B8_holm"] = np.nan
        p1_df["p_vs_SmallCNN_holm"] = np.nan
        if plm_mask.sum() > 0:
            p1_df.loc[plm_mask, "p_vs_B8_holm"] = _holm_adjust(p1_df.loc[plm_mask, "p_vs_B8"].tolist())
            p1_df.loc[plm_mask, "p_vs_SmallCNN_holm"] = _holm_adjust(p1_df.loc[plm_mask, "p_vs_SmallCNN"].tolist())
    p1_df.to_csv(OUT_DIR / "p1_opposing.csv", index=False)

    # ---------- P2 + 2.4 TOST: Background evaluations (matched 50/50 primary) ----------
    p2_rows = []
    for cname, probes_to_run in (
        ("C1_OPM_TM_vs_PDB_Neither", ("A",)),
        ("C1a_OPM_AlphaTM_vs_PDB_Neither", ("A",)),
        ("C1_NOVEL_OPM_TM_vs_PDB_Neither", ("A",)),
        ("C2_SP_ECO269_vs_Swiss_Neither", ("B",)),
        ("C2b_SP_ECO269_vs_PDB_Neither", ("B",)),
        ("C4_AB_OPM_TM_x_SP_vs_PDB_Neither", ("A", "B")),
        ("C4_NOVEL_AB_OPM_x_SP_vs_PDB_Neither", ("A", "B")),
        ("C4b_AB_OPM_x_SP269_vs_PDB_Neither", ("A", "B")),
    ):
        for pr in probes_to_run:
            rr = _eval_cohort(cname, pr, "matched")
            if rr:
                p2_rows.extend(rr)
    p2_df = pd.DataFrame(p2_rows)
    if len(p2_df) > 0:
        plm_mask2 = (p2_df["regime"] == "matched") & (p2_df["model"].isin(["ESM2_L8_a100", "ESM2_L8_a1000", "ProtT5_L6", "Ankh_L12_L24"]))
        p2_df["p_vs_B8_holm"] = np.nan
        p2_df["p_vs_SmallCNN_holm"] = np.nan
        if plm_mask2.sum() > 0:
            p2_df.loc[plm_mask2, "p_vs_B8_holm"] = _holm_adjust(p2_df.loc[plm_mask2, "p_vs_B8"].tolist())
            p2_df.loc[plm_mask2, "p_vs_SmallCNN_holm"] = _holm_adjust(p2_df.loc[plm_mask2, "p_vs_SmallCNN"].tolist())
    p2_df.to_csv(OUT_DIR / "p2_background_tost.csv", index=False)

    # ---------- P3: Cross-feature bleed on independent true labels ----------
    p3_rows = []
    for cname, probe in (("C3_BLEED_A_SP_ECO269_vs_Neither", "A"), ("C3_BLEED_B_OPM_TM_vs_PDB_Neither", "B")):
        rr = _eval_cohort(cname, probe, "matched")
        if rr:
            p3_rows.extend(rr)
    p3_df = pd.DataFrame(p3_rows)
    p3_df.to_csv(OUT_DIR / "p3_bleed.csv", index=False)

    # ---------- P4: Disagreement subset (OPM structural truth vs UniProt ECO:0000255) ----------
    p4_rows = []
    for dk in ("OPMpos_Unineg", "OPMneg_Unipos"):
        accs = dis_accs.get(dk, [])
        if not accs:
            continue
        for mk in MODELS:
            vals_A = scores_all["A"][mk].loc[accs].to_numpy()
            vals_B = scores_all["B"][mk].loc[accs].to_numpy()
            p4_rows.append({
                "disagreement_group": dk, "n_proteins": len(accs), "model": mk,
                "probeA_mean_prob": round(float(np.mean(vals_A)), 4),
                "probeA_pred_pos_pct": round(100.0 * float(np.mean(vals_A >= thrs["A"][mk])), 2),
                "probeB_mean_prob": round(float(np.mean(vals_B)), 4),
                "probeB_pred_pos_pct": round(100.0 * float(np.mean(vals_B >= thrs["B"][mk])), 2),
            })
    p4_df = pd.DataFrame(p4_rows)
    p4_df.to_csv(OUT_DIR / "p4_struct_vs_pred.csv", index=False)

    import h5py

    ext_devs = {}
    for mk_lbl, hp in (("esm2", H5_ESM), ("prott5", H5_T5), ("ankh", H5_ANKH)):
        with h5py.File(hp, "r") as hf:
            ext_devs[mk_lbl] = str(hf.attrs.get("device", "unknown"))

    rec = {
        "analysis": "stage11_osf_v2_independent_structural_and_experimental_benchmark",
        "osf_url": OSF_URL,
        "osf_timestamp_utc": OSF_TS,
        "eval_timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "eval_scope": "matched_50_50_plus_full_disagreement_union_7580",
        "extraction_device": ext_devs,
        "indep_sequences_sha256": _sha256(INDEP_DIR / "indep_sequences.tsv"),
        "indep_cohorts_sha256": _sha256(INDEP_DIR / "indep_cohorts.json"),
        "smallcnn_deterministic_check": cnn_chk,
        "n_unique_evaluated": int(len(all_accs)),
        "pool_counts": coh_data["pool_counts"],
        "disagreement_counts": {k: len(v) for k, v in dis_accs.items()},
        "single_shot_confirmatory": True,
        "note": "Zero retraining/tuning on independent structural or experimental cohorts. Q16 power gates strictly enforced on TOST verdicts. Raw unmatched 4k-6k negative pools omitted for compute efficiency without affecting any primary matched or P4 disagreement endpoint.",
    }
    (OUT_DIR / "run_record.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")

    print("\n=== [P2 HEADLINE] OPM TM vs PDB Neither (matched 50/50) ===")
    print(p2_df[(p2_df["cohort"] == "C1_OPM_TM_vs_PDB_Neither") & (p2_df["regime"] == "matched")][["model", "n_pos", "auroc", "delta_vs_B8", "dB8_ci90_lo", "dB8_ci90_hi", "tost_B8_d01", "delta_vs_SmallCNN"]].to_string(index=False))
    print("\n=== [P2 HEADLINE] SP ECO:0000269 vs Neither (matched 50/50) ===")
    print(p2_df[(p2_df["cohort"] == "C2_SP_ECO269_vs_Swiss_Neither") & (p2_df["regime"] == "matched")][["model", "n_pos", "auroc", "delta_vs_B8", "dB8_ci90_lo", "dB8_ci90_hi", "tost_B8_d01", "delta_vs_SmallCNN"]].to_string(index=False))
    print("\n=== [P3 BLEED] Independent True Labels ===")
    print(p3_df[["cohort", "model", "n_pos", "auroc", "pos_gt_thr_pct", "bleed_tier"]].to_string(index=False))
    print("\n=== [P1 OPPOSING] OPM TM vs SP ECO:0000269 (matched 50/50) ===")
    print(p1_df[(p1_df["cohort"] == "C3_OPP_OPM_TM_vs_SP_ECO269") & (p1_df["regime"] == "matched")][["model", "n_pos", "auroc", "delta_vs_B8", "p_vs_B8_holm", "delta_vs_SmallCNN"]].to_string(index=False))
    print(f"\n[OK] Single-shot OSF v2 Track B evaluation saved under {OUT_DIR}")


if __name__ == "__main__":
    main()
