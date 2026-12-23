"""Wave 5A — Cross-feature specificity, prevalence-balanced 50/50 metrics, and full B3 cosine audit.

CPU-only, zero mutation of frozen Stage 6 artifacts (results/final/, final_eval.py, experiment.py, config.py).
Outputs:
  - results/stage8_revision/wave5_specificity.csv
  - results/stage8_revision/wave5_specificity.json
"""

from __future__ import annotations

import datetime
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, balanced_accuracy_score, matthews_corrcoef, roc_auc_score

import config
from embed import load_h5_aligned
import experiment as exp
from stage8_wave1_diagnostics import _load_all_splits, _main_h5_paths, make_hydro_window_features

OUT_DIR = config.RESULTS_DIR / "stage8_revision"
S5_PROBES = config.RESULTS_DIR / "stage5_probes" / "frozen_probes.joblib"
DOMAINS = ("Eukaryota", "Bacteria", "Archaea", "Viruses", "Other")


def _tax_domain(df: pd.DataFrame) -> np.ndarray:
    col = "Taxonomic lineage"
    if col not in df.columns:
        col = next(c for c in df.columns if "lineage" in c.lower() or "domain" in c.lower())
    out = []
    for v in df[col].fillna("").astype(str):
        vl = v.lower()
        if "eukaryota" in vl:
            out.append("Eukaryota")
        elif "bacteria" in vl:
            out.append("Bacteria")
        elif "archaea" in vl:
            out.append("Archaea")
        elif "viruses" in vl:
            out.append("Viruses")
        else:
            out.append("Other")
    return np.array(out)


def _greedy_match_within_domain(pos_df: pd.DataFrame, neg_df: pd.DataFrame, caliper: float = 0.15) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Deterministic 1:1 greedy nearest-neighbor caliper matching within taxonomic domain on log(length)."""
    p = pos_df.copy().reset_index(drop=True)
    n = neg_df.copy().reset_index(drop=True)
    p["_dom"] = _tax_domain(p)
    n["_dom"] = _tax_domain(n)
    p["_loglen"] = np.log(p["length"].astype(float))
    n["_loglen"] = np.log(n["length"].astype(float))

    sel_p, sel_n = [], []
    for dom in DOMAINS:
        pd_ = p[p["_dom"] == dom].sort_values(["_loglen", "accession"])
        nd_ = n[n["_dom"] == dom].sort_values(["_loglen", "accession"])
        if len(pd_) == 0 or len(nd_) == 0:
            continue
        p_vals = pd_["_loglen"].to_numpy()
        n_vals = nd_["_loglen"].to_numpy()
        p_idx = pd_.index.to_numpy()
        n_idx = nd_.index.to_numpy()
        used = np.zeros(len(nd_), dtype=bool)
        # Match from smaller side so every possible pair within caliper is explored deterministically
        for i in range(len(pd_)):
            diffs = np.abs(n_vals - p_vals[i])
            diffs[used] = np.inf
            j = int(np.argmin(diffs))
            if diffs[j] <= caliper:
                used[j] = True
                sel_p.append(int(p_idx[i]))
                sel_n.append(int(n_idx[j]))

    mp = p.loc[sel_p].drop(columns=["_dom", "_loglen"]).reset_index(drop=True)
    mn = n.loc[sel_n].drop(columns=["_dom", "_loglen"]).reset_index(drop=True)

    # SMD diagnostics
    def _smd(df1, df2):
        res = {}
        for col, vals1, vals2 in (
            ("length", df1["length"].astype(float).to_numpy(), df2["length"].astype(float).to_numpy()),
            ("log_length", np.log(df1["length"].astype(float).to_numpy()), np.log(df2["length"].astype(float).to_numpy())),
        ):
            sd = float(np.sqrt(0.5 * (vals1.var(ddof=1) + vals2.var(ddof=1))))
            res[col] = round((float(vals1.mean() - vals2.mean()) / sd) if sd > 0 else 0.0, 4)
        d1, d2 = _tax_domain(df1), _tax_domain(df2)
        for dom in DOMAINS:
            p1, p2 = float((d1 == dom).mean()), float((d2 == dom).mean())
            sd = float(np.sqrt(0.5 * (p1 * (1 - p1) + p2 * (1 - p2))))
            res[f"dom_{dom}"] = round(((p1 - p2) / sd) if sd > 0 else 0.0, 4)
        return res

    smd_before = _smd(pos_df, neg_df)
    smd_after = _smd(mp, mn)
    meta = {
        "n_pairs": len(mp),
        "n_pos_before": len(pos_df),
        "n_neg_before": len(neg_df),
        "caliper_abs_dloglen": caliper,
        "smd_before": smd_before,
        "smd_after": smd_after,
        "max_abs_smd_after": round(max(abs(v) for v in smd_after.values()), 4),
    }
    return mp, mn, meta


def _eval_pair(
    name: str,
    probe: str,
    model: str,
    pos_scores: np.ndarray,
    neg_scores: np.ndarray,
    pos_clu: np.ndarray,
    neg_clu: np.ndarray,
    thr: float,
    draws=None,
) -> tuple[dict, np.ndarray]:
    y = np.concatenate([np.ones(len(pos_scores), dtype=int), np.zeros(len(neg_scores), dtype=int)])
    s = np.concatenate([pos_scores, neg_scores])
    g = np.concatenate([pos_clu, neg_clu])
    if draws is None:
        draws = exp.cluster_bootstrap_indices(g, y, config.N_BOOTSTRAP, config.MAIN_SEED)
    boots = exp.boot_metrics(y, s, draws)
    pred = (s >= thr).astype(int)
    pos_rate = float(y.mean())
    row = {
        "comparison": name,
        "probe": probe,
        "model": model,
        "n_pos": int(len(pos_scores)),
        "n_neg": int(len(neg_scores)),
        "prevalence": round(pos_rate, 4),
        "threshold": round(float(thr), 4),
        "auroc": round(float(roc_auc_score(y, s)), 6),
        "ci_low": round(float(np.percentile(boots, 2.5)), 6),
        "ci_high": round(float(np.percentile(boots, 97.5)), 6),
        "auprc": round(float(average_precision_score(y, s)), 6),
        "mcc": round(float(matthews_corrcoef(y, pred)), 6),
        "bal_acc": round(float(balanced_accuracy_score(y, pred)), 6),
        "tpr_1fpr": round(float(exp.tpr_at_fpr(y, s)), 6),
        "pos_frac_gt_thr": round(float((pos_scores >= thr).mean()), 6),
        "neg_frac_gt_thr": round(float((neg_scores >= thr).mean()), 6),
        "pos_mean_prob": round(float(pos_scores.mean()), 6),
        "neg_mean_prob": round(float(neg_scores.mean()), 6),
    }
    return row, boots


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dev_df, test_df, splits = _load_all_splits()
    h_tr, h_te, b3_tr, b3_te = _main_h5_paths()
    frozen = joblib.load(S5_PROBES)

    tr_accs = splits["splits"]["main"]["trainval"]
    va_accs = splits["splits"]["main"]["val_holdout"]
    val_df = dev_df[dev_df["accession"].isin(set(va_accs))].copy()

    a_val = val_df[val_df["group"] == "A_only"].sort_values("accession").reset_index(drop=True)
    b_val = val_df[val_df["group"] == "B_only"].sort_values("accession").reset_index(drop=True)
    n_val = val_df[val_df["group"] == "Neither"].sort_values("accession").reset_index(drop=True)
    ab_te = test_df[test_df["y"] == 1].sort_values("accession").reset_index(drop=True)
    neg_te = test_df[test_df["y"] == 0].sort_values("accession").reset_index(drop=True)

    # Fit B8_hydro_window strictly on main.trainval (identical protocol to Wave 1)
    b8_pipes = {}
    b8_thrs = {}
    for p_name, pos_g in (("A", "A_only"), ("B", "B_only")):
        sub_tr, y_tr, g_tr = exp._subset_binary(dev_df, tr_accs, pos_g)
        sub_va, y_va, g_va = exp._subset_binary(dev_df, va_accs, pos_g)
        X_tr = make_hydro_window_features(sub_tr["sequence"].tolist())
        X_va = make_hydro_window_features(sub_va["sequence"].tolist())
        r_va = exp.run_probe(X_tr, y_tr, g_tr, X_va, y_va, seed=config.MAIN_SEED)
        b8_pipes[p_name] = r_va["pipe"]
        b8_thrs[p_name] = float(r_va["threshold"])

    # Pre-load embeddings & B8 features for every subset
    subs = {
        "A_val": (a_val, h_tr),
        "B_val": (b_val, h_tr),
        "N_val": (n_val, h_tr),
        "AB_te": (ab_te, h_te),
        "N_te": (neg_te, h_te),
    }
    scores_main: dict[tuple[str, str], np.ndarray] = {}
    scores_b8: dict[tuple[str, str], np.ndarray] = {}
    for sk, (df_s, hpath) in subs.items():
        accs = df_s["accession"].tolist()
        X_b8 = make_hydro_window_features(df_s["sequence"].tolist())
        for p_name in ("A", "B"):
            L = int(config.FROZEN_LAYER[p_name])
            X_m = load_h5_aligned(hpath, accs, L)
            scores_main[(p_name, sk)] = frozen[p_name]["pipe"].predict_proba(X_m)[:, 1]
            scores_b8[(p_name, sk)] = b8_pipes[p_name].predict_proba(X_b8)[:, 1]

    # Build lookup Series by accession for matched subsets
    def _s_map(d: dict[tuple[str, str], np.ndarray], p_name: str, sk: str) -> pd.Series:
        return pd.Series(d[(p_name, sk)], index=subs[sk][0]["accession"].tolist())

    rows = []
    paired_diffs = {}

    def run_cmp(cmp_name: str, p_name: str, pos_key: str, neg_key: str, pos_df: pd.DataFrame, neg_df: pd.DataFrame) -> None:
        m_pos = _s_map(scores_main, p_name, pos_key).loc[pos_df["accession"]].to_numpy()
        m_neg = _s_map(scores_main, p_name, neg_key).loc[neg_df["accession"]].to_numpy()
        b_pos = _s_map(scores_b8, p_name, pos_key).loc[pos_df["accession"]].to_numpy()
        b_neg = _s_map(scores_b8, p_name, neg_key).loc[neg_df["accession"]].to_numpy()
        pc = pos_df["cluster_id"].to_numpy()
        nc = neg_df["cluster_id"].to_numpy()
        y = np.concatenate([np.ones(len(pos_df), dtype=int), np.zeros(len(neg_df), dtype=int)])
        g = np.concatenate([pc, nc])
        draws = exp.cluster_bootstrap_indices(g, y, config.N_BOOTSTRAP, config.MAIN_SEED)
        rm, bm = _eval_pair(cmp_name, p_name, "MAIN_esm2_650M", m_pos, m_neg, pc, nc, float(frozen[p_name]["threshold"]), draws)
        rb, bb = _eval_pair(cmp_name, p_name, "B8_hydro_window", b_pos, b_neg, pc, nc, float(b8_thrs[p_name]), draws)
        dm = bm - bb
        rm["main_minus_b8"] = round(rm["auroc"] - rb["auroc"], 6)
        rm["diff_ci_low"] = round(float(np.percentile(dm, 2.5)), 6)
        rm["diff_ci_high"] = round(float(np.percentile(dm, 97.5)), 6)
        rb["main_minus_b8"] = None
        rb["diff_ci_low"] = None
        rb["diff_ci_high"] = None
        rows.extend([rm, rb])
        paired_diffs[f"{cmp_name}__{p_name}"] = {
            "main_minus_b8": rm["main_minus_b8"],
            "ci_low": rm["diff_ci_low"],
            "ci_high": rm["diff_ci_high"],
        }

    # 1. Cross-feature false-positive bleed (val_holdout)
    run_cmp("bleed_other_vs_Nval", "A", "B_val", "N_val", b_val, n_val)
    run_cmp("bleed_other_vs_Nval", "B", "A_val", "N_val", a_val, n_val)

    # 2. Unmatched AB vs other single-feature group
    run_cmp("AB_vs_other_unmatched", "A", "AB_te", "B_val", ab_te, b_val)
    run_cmp("AB_vs_other_unmatched", "B", "AB_te", "A_val", ab_te, a_val)

    # 3. 1:1 within-domain length-caliper matched AB vs other single-feature group (50/50 prevalence)
    ab_mB, b_mAB, meta_AB_B = _greedy_match_within_domain(ab_te, b_val, caliper=0.15)
    ab_mA, a_mAB, meta_AB_A = _greedy_match_within_domain(ab_te, a_val, caliper=0.15)
    run_cmp("AB_vs_other_matched", "A", "AB_te", "B_val", ab_mB, b_mAB)
    run_cmp("AB_vs_other_matched", "B", "AB_te", "A_val", ab_mA, a_mAB)

    # 4. Prevalence-corrected 50/50 1:1 re-matched AB vs Neither_final_neg (both probes)
    ab_mN, n_mAB, meta_AB_N = _greedy_match_within_domain(ab_te, neg_te, caliper=0.15)
    run_cmp("AB_vs_Nte_matched50", "A", "AB_te", "N_te", ab_mN, n_mAB)
    run_cmp("AB_vs_Nte_matched50", "B", "AB_te", "N_te", ab_mN, n_mAB)

    # 5. Headline unmatched AB vs Neither_final_neg (for side-by-side MCC / bal_acc / AUPRC reference)
    run_cmp("AB_vs_Nte_full", "A", "AB_te", "N_te", ab_te, neg_te)
    run_cmp("AB_vs_Nte_full", "B", "AB_te", "N_te", ab_te, neg_te)

    # 6. Full-set B3 cosine verification across ALL 7,500 trainval and ALL 2,158 test_AB sequences
    b3_cos = {}
    for label, h_orig, h_shuf, df_s in (
        ("trainval_7500", h_tr, b3_tr, dev_df.sort_values("accession")),
        ("test_AB_2158", h_te, b3_te, test_df.sort_values("accession")),
    ):
        accs = df_s["accession"].tolist()
        X0 = load_h5_aligned(h_orig, accs, 8).astype(np.float64)
        X1 = load_h5_aligned(h_shuf, accs, 8).astype(np.float64)
        cos = np.sum(X0 * X1, axis=1) / np.clip(np.linalg.norm(X0, axis=1) * np.linalg.norm(X1, axis=1), 1e-12, None)
        b3_cos[label] = {
            "n": int(len(cos)),
            "mean": round(float(cos.mean()), 6),
            "std": round(float(cos.std(ddof=1)), 6),
            "min": round(float(cos.min()), 6),
            "p05": round(float(np.percentile(cos, 5)), 6),
            "median": round(float(np.median(cos)), 6),
            "p95": round(float(np.percentile(cos, 95)), 6),
            "max": round(float(cos.max()), 6),
            "frac_gt_0.99": round(float((cos > 0.99).mean()), 6),
        }

    # 7. Exact seed val_holdout overlap with main.trainval
    main_tr_set = set(tr_accs)
    seed_overlap = {}
    for s in range(5):
        sv = set(splits["splits"][f"seed_{s}"]["val_holdout"])
        ov = len(sv & main_tr_set)
        seed_overlap[f"seed_{s}"] = {
            "n_val_holdout": len(sv),
            "n_in_main_trainval": ov,
            "frac_in_main_trainval": round(ov / len(sv), 4),
        }

    # 8. ZnBind B8 reversed-sign check from Wave 1 CSV
    s7b = pd.read_csv(OUT_DIR / "s7b_b8_and_eco.csv")
    rz = s7b[(s7b["pair"] == "ZnBind_x_TM") & (s7b["probe"] == "A")].iloc[0]
    znbind_b8_inv = {
        "b8_auroc": float(rz["b8_test_auroc"]),
        "b8_inverted_auroc": round(1.0 - float(rz["b8_test_auroc"]), 6),
        "main_test_auroc": float(rz["main_test_auroc"]),
        "naive_main_minus_b8": round(float(rz["main_test_auroc"] - rz["b8_test_auroc"]), 6),
        "main_minus_inverted_b8": round(float(rz["main_test_auroc"] - (1.0 - float(rz["b8_test_auroc"]))), 6),
    }

    out_df = pd.DataFrame(rows)
    out_csv = OUT_DIR / "wave5_specificity.csv"
    out_df.to_csv(out_csv, index=False)

    meta = {
        "timestamp": datetime.datetime.now().astimezone().isoformat(),
        "matching": {
            "AB_vs_B_val": meta_AB_B,
            "AB_vs_A_val": meta_AB_A,
            "AB_vs_N_te": meta_AB_N,
        },
        "paired_main_minus_b8": paired_diffs,
        "b3_full_cosine_L8": b3_cos,
        "seed_val_overlap_with_main_trainval": seed_overlap,
        "znbind_b8_inverted_check": znbind_b8_inv,
        "b8_frozen_thresholds": b8_thrs,
    }
    out_json = OUT_DIR / "wave5_specificity.json"
    out_json.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    print(out_df[["comparison", "probe", "model", "n_pos", "n_neg", "prevalence", "auroc", "ci_low", "ci_high", "auprc", "mcc", "bal_acc", "pos_frac_gt_thr"]].to_string(index=False))
    print("\n[B3 FULL COSINE]", json.dumps(b3_cos, indent=2))
    print("[SEED OVERLAP]", json.dumps(seed_overlap, indent=2))
    print("[ZNBIND B8 INV]", json.dumps(znbind_b8_inv, indent=2))
    print("[OK] Saved:", out_csv, out_json)


if __name__ == "__main__":
    main()
