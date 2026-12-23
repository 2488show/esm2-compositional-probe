"""Stage 8 Wave 1 diagnostics — zero GPU, local CPU (~2–3 min).

Addresses the blocking items from the internal review checklist without touching
results/final/, final_eval.py, experiment.py, config.py, embed.py, or 预注册.md:
  1a. B8_hydro_window: 10-feature Kyte-Doolittle sliding-window (w=19) + N-term 30-aa baseline
      run through the exact same experiment.run_probe() and cluster-bootstrap draws.
  1b. ECO:* evidence-code audit & experimental-evidence (ECO:0000269) stratified AUROC.
  3.  Unmatched AB vs Neither_final_neg SMD table + length/domain re-matched AB subset AUROC.
  5/22/23. High-sensitivity MMseqs2 (-s 7.5) with coverage filters (qcov>=0.5, qcov>=0.8)
           and doubly-filtered (positive + negative) NN identity stratification.
  26/31/39/45/46. Paired ΔTPR@1%FPR, rel_pos stratification, LogisticRegression convergence
                  & extended alpha grid, and empirical degenerate A_only vs B_only probe.

All outputs are written exclusively to results/stage8_revision/ and labeled post-hoc diagnostics.
"""

from __future__ import annotations

import json
import re
import subprocess
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, matthews_corrcoef, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import config
import data as data_mod
from embed import load_h5_aligned
import experiment as exp

OUT_DIR = config.RESULTS_DIR / "stage8_revision"
FINAL_DIR = config.FINAL_RESULTS_DIR / "run_20261223_104715"
MMSEQS_BIN = "/opt/homebrew/bin/mmseqs"

KD = {
    "I": 4.5, "V": 4.2, "L": 3.8, "F": 2.8, "C": 2.5,
    "M": 1.9, "A": 1.8, "G": -0.4, "T": -0.7, "S": -0.8,
    "W": -0.9, "Y": -1.3, "P": -1.6, "H": -3.2, "E": -3.5,
    "Q": -3.5, "D": -3.5, "N": -3.5, "K": -3.9, "R": -4.5,
}
DOMAINS_ALL = ("Eukaryota", "Bacteria", "Archaea", "Viruses", "Other")


def _main_h5_paths() -> tuple[Path, Path, Path, Path]:
    rev = config.ESM2_MODELS[config.MODEL_KEY]["revision"][:8]
    h_tr = config.CACHE_DIR / f"esm2_t33_650M_UR50D_{rev}_len{config.MIN_SEQ_LEN}-{config.MAX_SEQ_LEN}_{config.POOLING}_trainval.h5"
    h_te = config.TEST_AB_CACHE_DIR / f"esm2_t33_650M_UR50D_{rev}_len{config.MIN_SEQ_LEN}-{config.MAX_SEQ_LEN}_{config.POOLING}_test_AB.h5"
    b3_tr = config.CACHE_DIR / f"b3_esm2_650M_{rev}_mean_trainval.h5"
    b3_te = config.TEST_AB_CACHE_DIR / f"b3_esm2_650M_{rev}_mean_test_AB.h5"
    return h_tr, h_te, b3_tr, b3_te


def _load_all_splits() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    splits = json.loads((config.DATA_DIR / "splits.json").read_text(encoding="utf-8"))
    full_df = pd.read_csv(config.DATA_DIR / "groups.tsv", sep="\t", low_memory=False)
    dev_ids = pd.DataFrame({"accession": sorted(set(splits["splits"]["main"]["trainval"]) | set(splits["splits"]["main"]["val_holdout"]))})
    dev_df = pd.merge(dev_ids, full_df, on="accession", how="inner", validate="one_to_one")
    test_ids = pd.DataFrame({"accession": sorted(splits["test_AB"]["all"])})
    test_df = pd.merge(test_ids, full_df, on="accession", how="inner", validate="one_to_one")
    ab_set = set(splits["test_AB"]["AB"])
    test_df["y"] = test_df["accession"].isin(ab_set).astype(int)
    test_df = test_df.sort_values("accession").reset_index(drop=True)
    assert len(dev_df) == 7500 and len(test_df) == 2158
    return dev_df, test_df, splits


def _sliding_means(arr: np.ndarray, w: int) -> np.ndarray:
    if len(arr) <= w:
        return np.array([float(arr.mean())], dtype=np.float64)
    cs = np.cumsum(np.insert(arr, 0, 0.0))
    return (cs[w:] - cs[:-w]) / float(w)


def make_hydro_window_features(seqs: list[str]) -> np.ndarray:
    """10-D biophysical baseline: Kyte-Doolittle 19-aa sliding windows + N-term 30-aa SP cues + log_len."""
    rows = np.zeros((len(seqs), 10), dtype=np.float64)
    for i, s_raw in enumerate(seqs):
        s = str(s_raw).upper()
        n = len(s)
        kd = np.array([KD[ch] for ch in s], dtype=np.float64)
        w19 = _sliding_means(kd, min(19, n))
        # 1. max 19-aa KD window
        idx_max = int(np.argmax(w19))
        kd19_max = float(w19[idx_max])
        # 2. top-3 non-overlapping (or top-3 greedy) 19-aa windows
        order = np.argsort(-w19)
        picked = []
        for idx in order:
            if all(abs(int(idx) - p) >= 19 for p in picked):
                picked.append(int(idx))
                if len(picked) == 3:
                    break
        while len(picked) < 3:
            picked.append(picked[-1])
        kd19_top3 = float(np.mean([w19[p] for p in picked]))
        # 3. count of non-overlapping 19-aa windows > 1.6 (classic TM helix threshold)
        taken = []
        for idx in order:
            if w19[idx] <= 1.6:
                break
            if all(abs(int(idx) - p) >= 19 for p in taken):
                taken.append(int(idx))
        n_gt_1p6 = float(len(taken))
        # 4. relative center position of max 19-aa window
        rel_pos = float((idx_max + min(19, n) / 2.0) / n)
        # 5. N-term 1..30 mean KD
        nt30 = kd[: min(30, n)]
        nt30_mean = float(nt30.mean())
        # 6. max 9-aa hydrophobic core inside N-term 1..35
        nt35 = kd[: min(35, n)]
        hcore9 = float(_sliding_means(nt35, min(9, len(nt35))).max())
        # 7. positively charged K+R fraction in 1..10 (SP n-region)
        nt10_s = s[: min(10, n)]
        kr_frac = float(sum(ch in ("K", "R") for ch in nt10_s) / len(nt10_s))
        # 8. small neutral A+G+S+T fraction in 15..35 (SP c-region / cleavage context)
        cseg = s[14 : min(35, n)]
        small_frac = float(sum(ch in ("A", "G", "S", "T") for ch in cseg) / max(1, len(cseg)))
        # 9. contrast: N-term 1..30 minus rest
        rest = kd[min(30, n) :]
        nt_diff = float(nt30_mean - (rest.mean() if len(rest) > 0 else nt30_mean))
        # 10. log length
        rows[i] = [kd19_max, kd19_top3, n_gt_1p6, rel_pos, nt30_mean, hcore9, kr_frac, small_frac, nt_diff, np.log(n)]
    return rows


def run_b8_hydro_window(dev_df: pd.DataFrame, test_df: pd.DataFrame, splits: dict, frozen: dict) -> dict:
    h_tr, h_te, _, _ = _main_h5_paths()
    tr_accs = splits["splits"]["main"]["trainval"]
    va_accs = splits["splits"]["main"]["val_holdout"]
    y_te, g_te, te_accs = test_df["y"].to_numpy(), test_df["cluster_id"].to_numpy(), test_df["accession"].tolist()
    draws_te = exp.cluster_bootstrap_indices(g_te, y_te, config.N_BOOTSTRAP, config.MAIN_SEED)
    X_b8_te = make_hydro_window_features(test_df["sequence"].tolist())

    rows = []
    out_summary = {}
    for p_name, pos_g in (("A", "A_only"), ("B", "B_only")):
        L = int(config.FROZEN_LAYER[p_name])
        sub_tr, y_tr, g_tr = exp._subset_binary(dev_df, tr_accs, pos_g)
        sub_va, y_va, g_va = exp._subset_binary(dev_df, va_accs, pos_g)
        draws_va = exp.cluster_bootstrap_indices(g_va, y_va, config.N_BOOTSTRAP, config.MAIN_SEED)

        X_b8_tr = make_hydro_window_features(sub_tr["sequence"].tolist())
        X_b8_va = make_hydro_window_features(sub_va["sequence"].tolist())

        # Frozen MAIN probe scores
        fp = frozen[p_name]
        X_m_va = load_h5_aligned(h_tr, sub_va["accession"].tolist(), L)
        X_m_te = load_h5_aligned(h_te, te_accs, L)
        sm_va = fp["pipe"].predict_proba(X_m_va)[:, 1]
        sm_te = fp["pipe"].predict_proba(X_m_te)[:, 1]
        bm_va = exp.boot_metrics(y_va, sm_va, draws_va)
        bm_te = exp.boot_metrics(y_te, sm_te, draws_te)

        # B8 via exact unified run_probe()
        r_va = exp.run_probe(X_b8_tr, y_tr, g_tr, X_b8_va, y_va, seed=config.MAIN_SEED, draws=draws_va)
        s_b8_te = r_va["pipe"].predict_proba(X_b8_te)[:, 1]
        b_b8_te = exp.boot_metrics(y_te, s_b8_te, draws_te)

        d_va = bm_va - r_va["boots"]
        d_te = bm_te - b_b8_te
        for split_lbl, auc_m, auc_b8, b_ci, auprc_b8, tpr_b8, diff in (
            ("val_holdout", float(roc_auc_score(y_va, sm_va)), r_va["auroc"], (r_va["ci_low"], r_va["ci_high"]), r_va["auprc"], r_va["tpr_1fpr"], d_va),
            ("test_AB", float(roc_auc_score(y_te, sm_te)), float(roc_auc_score(y_te, s_b8_te)), (float(np.percentile(b_b8_te, 2.5)), float(np.percentile(b_b8_te, 97.5))), float(average_precision_score(y_te, s_b8_te)), exp.tpr_at_fpr(y_te, s_b8_te), d_te),
        ):
            rec = {
                "probe": p_name,
                "split": split_lbl,
                "best_alpha_b8": r_va["best_alpha"],
                "main_auroc": round(auc_m, 6),
                "b8_auroc": round(auc_b8, 6),
                "b8_ci_low": round(b_ci[0], 6),
                "b8_ci_high": round(b_ci[1], 6),
                "b8_auprc": round(auprc_b8, 6),
                "b8_tpr_1fpr": round(tpr_b8, 6),
                "main_minus_b8": round(float(diff.mean()), 6),
                "diff_ci_low": round(float(np.percentile(diff, 2.5)), 6),
                "diff_ci_high": round(float(np.percentile(diff, 97.5)), 6),
                "pass_ci_low_gt_0.05": bool(np.percentile(diff, 2.5) > 0.05),
                "note": "post_hoc_hydropathy_window_baseline",
            }
            rows.append(rec)
            out_summary[f"{p_name}_{split_lbl}"] = rec
            print(
                f"[B8 HYDRO] P{p_name} {split_lbl:11s} | MAIN={auc_m:.4f} B8={auc_b8:.4f} [{b_ci[0]:.4f},{b_ci[1]:.4f}] "
                f"| Δ={diff.mean():+.4f} [{np.percentile(diff,2.5):+.4f},{np.percentile(diff,97.5):+.4f}] | >0.05={rec['pass_ci_low_gt_0.05']}"
            )
    pd.DataFrame(rows).to_csv(OUT_DIR / "b8_hydro_window.csv", index=False)
    return out_summary


def _parse_eco_codes(cell: object) -> set[str]:
    if not isinstance(cell, str):
        return set()
    return set(re.findall(r"ECO:\d+", cell))


def run_eco_audit(dev_df: pd.DataFrame, test_df: pd.DataFrame, splits: dict, frozen: dict) -> dict:
    _, h_te, _, _ = _main_h5_paths()
    h_tr, _, _, _ = _main_h5_paths()
    va_accs = splits["splits"]["main"]["val_holdout"]
    ab_df = test_df[test_df["y"] == 1].copy()

    def _summarize_col(series: pd.Series) -> dict:
        code_counter: Counter = Counter()
        has_269 = 0
        has_only_255_like = 0
        no_eco = 0
        for cell in series:
            codes = _parse_eco_codes(cell)
            if not codes:
                no_eco += 1
            for c in codes:
                code_counter[c] += 1
            if "ECO:0000269" in codes:
                has_269 += 1
            elif codes and codes.issubset({"ECO:0000255", "ECO:0000256", "ECO:0000259", "ECO:0000244"}):
                has_only_255_like += 1
        n = len(series)
        return {
            "n": n,
            "n_has_ECO_0000269_exp": has_269,
            "frac_exp": round(has_269 / max(1, n), 4),
            "n_only_automated_pred": has_only_255_like,
            "frac_only_automated_pred": round(has_only_255_like / max(1, n), 4),
            "n_no_eco": no_eco,
            "top_codes": code_counter.most_common(8),
        }

    audit = {
        "test_AB_TM": _summarize_col(ab_df["Transmembrane"]),
        "test_AB_SP": _summarize_col(ab_df["Signal peptide"]),
        "val_A_only_TM": _summarize_col(dev_df[(dev_df["accession"].isin(va_accs)) & (dev_df["group"] == "A_only")]["Transmembrane"]),
        "val_B_only_SP": _summarize_col(dev_df[(dev_df["accession"].isin(va_accs)) & (dev_df["group"] == "B_only")]["Signal peptide"]),
    }
    ab_tm_exp = ab_df["Transmembrane"].apply(lambda c: "ECO:0000269" in _parse_eco_codes(c)).to_numpy()
    ab_sp_exp = ab_df["Signal peptide"].apply(lambda c: "ECO:0000269" in _parse_eco_codes(c)).to_numpy()
    audit["test_AB_both_exp"] = int((ab_tm_exp & ab_sp_exp).sum())
    audit["test_AB_either_exp"] = int((ab_tm_exp | ab_sp_exp).sum())

    # Evaluate frozen probes on experimental subsets
    y_te, g_te, te_accs = test_df["y"].to_numpy(), test_df["cluster_id"].to_numpy(), test_df["accession"].tolist()
    ab_tm_map = dict(zip(ab_df["accession"], ab_tm_exp))
    ab_sp_map = dict(zip(ab_df["accession"], ab_sp_exp))

    rows = []
    for p_name in ("A", "B"):
        fp = frozen[p_name]
        X_te = load_h5_aligned(h_te, te_accs, int(fp["layer"]))
        s_te = fp["pipe"].predict_proba(X_te)[:, 1]
        thr = float(fp["threshold"])
        for sub_name, fn in (
            ("TM_exp_269", lambda a: ab_tm_map.get(a, False)),
            ("SP_exp_269", lambda a: ab_sp_map.get(a, False)),
            ("either_exp_269", lambda a: ab_tm_map.get(a, False) or ab_sp_map.get(a, False)),
            ("both_exp_269", lambda a: ab_tm_map.get(a, False) and ab_sp_map.get(a, False)),
            ("neither_exp_non269", lambda a: not (ab_tm_map.get(a, False) or ab_sp_map.get(a, False))),
        ):
            pos_mask = np.array([fn(a) for a in te_accs], dtype=bool)
            mask = (y_te == 0) | ((y_te == 1) & pos_mask)
            ys, ss, gs = y_te[mask], s_te[mask], g_te[mask]
            n_pos = int((ys == 1).sum())
            if n_pos < 5:
                rows.append({"probe": p_name, "split": "test_AB", "subset": sub_name, "n_pos": n_pos, "n_neg": 500, "auroc": None, "ci_low": None, "ci_high": None, "recall_at_thr": None, "note": "too_few"})
                continue
            ds = exp.cluster_bootstrap_indices(gs, ys, config.N_BOOTSTRAP, config.MAIN_SEED)
            bs = exp.boot_metrics(ys, ss, ds)
            rec = {
                "probe": p_name, "split": "test_AB", "subset": sub_name, "n_pos": n_pos, "n_neg": int((ys == 0).sum()),
                "auroc": round(float(roc_auc_score(ys, ss)), 6),
                "ci_low": round(float(np.percentile(bs, 2.5)), 6),
                "ci_high": round(float(np.percentile(bs, 97.5)), 6),
                "recall_at_thr": round(float((ss[ys == 1] >= thr).mean()), 6),
                "note": "post_hoc_eco_stratified",
            }
            rows.append(rec)
            print(f"[ECO] P{p_name} test_AB {sub_name:18s} (n={n_pos:4d}) | AUROC={rec['auroc']:.4f} [{rec['ci_low']:.4f},{rec['ci_high']:.4f}] | rec={rec['recall_at_thr']:.4f}")

    # Also val_holdout exp subsets
    for p_name, pos_g, col in (("A", "A_only", "Transmembrane"), ("B", "B_only", "Signal peptide")):
        sub_va, y_va, g_va = exp._subset_binary(dev_df, va_accs, pos_g)
        fp = frozen[p_name]
        X_va = load_h5_aligned(h_tr, sub_va["accession"].tolist(), int(fp["layer"]))
        s_va = fp["pipe"].predict_proba(X_va)[:, 1]
        is_exp = sub_va[col].apply(lambda c: "ECO:0000269" in _parse_eco_codes(c)).to_numpy()
        for lbl, msk in (("exp_269", is_exp), ("non_269", ~is_exp)):
            mask = (y_va == 0) | ((y_va == 1) & msk)
            ys, ss, gs = y_va[mask], s_va[mask], g_va[mask]
            n_pos = int((ys == 1).sum())
            if n_pos < 5:
                continue
            ds = exp.cluster_bootstrap_indices(gs, ys, config.N_BOOTSTRAP, config.MAIN_SEED)
            bs = exp.boot_metrics(ys, ss, ds)
            rec = {
                "probe": p_name, "split": "val_holdout", "subset": lbl, "n_pos": n_pos, "n_neg": int((ys == 0).sum()),
                "auroc": round(float(roc_auc_score(ys, ss)), 6),
                "ci_low": round(float(np.percentile(bs, 2.5)), 6),
                "ci_high": round(float(np.percentile(bs, 97.5)), 6),
                "recall_at_thr": round(float((ss[ys == 1] >= float(fp["threshold"])).mean()), 6),
                "note": "post_hoc_eco_stratified",
            }
            rows.append(rec)
            print(f"[ECO] P{p_name} val_hld {lbl:18s} (n={n_pos:4d}) | AUROC={rec['auroc']:.4f} [{rec['ci_low']:.4f},{rec['ci_high']:.4f}]")

    (OUT_DIR / "eco_evidence_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    pd.DataFrame(rows).to_csv(OUT_DIR / "eco_stratified_auroc.csv", index=False)
    print(f"[ECO SUMMARY] test_AB TM_exp={audit['test_AB_TM']['n_has_ECO_0000269_exp']}/1658 ({audit['test_AB_TM']['frac_exp']:.2%}), "
          f"SP_exp={audit['test_AB_SP']['n_has_ECO_0000269_exp']}/1658 ({audit['test_AB_SP']['frac_exp']:.2%}), "
          f"either={audit['test_AB_either_exp']}, both={audit['test_AB_both_exp']}")
    return audit


def _smd_full(g1: pd.DataFrame, g0: pd.DataFrame) -> dict[str, float]:
    out: dict[str, float] = {}
    for col, vals in (("length", (g1["length"].astype(float).to_numpy(), g0["length"].astype(float).to_numpy())),
                      ("log_length", (np.log(g1["length"].astype(float).to_numpy()), np.log(g0["length"].astype(float).to_numpy())))):
        x1, x0 = vals
        pooled = np.sqrt((np.var(x1, ddof=1) + np.var(x0, ddof=1)) / 2.0)
        out[col] = round(float((x1.mean() - x0.mean()) / pooled) if pooled > 0 else 0.0, 4)
    for dom in DOMAINS_ALL:
        d1 = (g1["tax_domain"] == dom).astype(float).to_numpy()
        d0 = (g0["tax_domain"] == dom).astype(float).to_numpy()
        p1, p0 = d1.mean(), d0.mean()
        pp = np.sqrt((p1 * (1 - p1) + p0 * (1 - p0)) / 2.0)
        out[f"domain_{dom}"] = round(float((p1 - p0) / pp) if pp > 0 else 0.0, 4)
    return out


def run_ab_rematched(dev_df: pd.DataFrame, test_df: pd.DataFrame, splits: dict, frozen: dict) -> dict:
    h_tr, h_te, b3_tr, b3_te = _main_h5_paths()
    ab_df = test_df[test_df["y"] == 1].copy()
    neg_df = test_df[test_df["y"] == 0].copy()
    smd_before = _smd_full(ab_df, neg_df)
    print(f"[AB SMD BEFORE] {smd_before}")

    # 1:1 within-domain greedy nearest-neighbor caliper matching on log(length) (|Δlog_len| <= 0.15)
    rng = np.random.default_rng(config.MAIN_SEED)
    ab_df["_log_len"] = np.log(ab_df["length"].astype(float).to_numpy())
    neg_df["_log_len"] = np.log(neg_df["length"].astype(float).to_numpy())
    neg_order = rng.permutation(neg_df.index.to_numpy())
    ab_by_dom = {
        dom: g.index.to_numpy().tolist()
        for dom, g in ab_df.groupby("tax_domain")
    }
    ab_log_map = ab_df["_log_len"].to_dict()
    neg_log_map = neg_df["_log_len"].to_dict()
    neg_dom_map = neg_df["tax_domain"].to_dict()

    used_ab: set[int] = set()
    kept_ab: list[int] = []
    kept_neg: list[int] = []
    for n_idx in neg_order:
        dom = neg_dom_map[n_idx]
        nl = neg_log_map[n_idx]
        best_a = None
        best_d = 1e9
        for a_idx in ab_by_dom.get(dom, []):
            if a_idx in used_ab:
                continue
            d = abs(ab_log_map[a_idx] - nl)
            if d < best_d:
                best_d = d
                best_a = a_idx
        if best_a is not None and best_d <= 0.15:
            used_ab.add(best_a)
            kept_ab.append(best_a)
            kept_neg.append(n_idx)

    ab_matched = ab_df.loc[kept_ab].drop(columns=["_log_len"]).copy()
    neg_matched = neg_df.loc[kept_neg].drop(columns=["_log_len"]).copy()
    smd_after = _smd_full(ab_matched, neg_matched)
    print(f"[AB REMATCHED] n_pairs={len(kept_ab)} (of {len(neg_df)} Neg / {len(ab_df)} AB), SMD_after={smd_after}")

    comb = pd.concat([ab_matched, neg_matched], ignore_index=True).sort_values("accession").reset_index(drop=True)
    y_rm, g_rm, accs_rm = comb["y"].to_numpy(), comb["cluster_id"].to_numpy(), comb["accession"].tolist()
    draws_rm = exp.cluster_bootstrap_indices(g_rm, y_rm, config.N_BOOTSTRAP, config.MAIN_SEED)
    tr_accs = splits["splits"]["main"]["trainval"]

    rows = []
    for p_name, pos_g in (("A", "A_only"), ("B", "B_only")):
        L = int(config.FROZEN_LAYER[p_name])
        sub_tr, y_tr, g_tr = exp._subset_binary(dev_df, tr_accs, pos_g)
        fp = frozen[p_name]
        # MAIN on rematched
        Xm_rm = load_h5_aligned(h_te, accs_rm, L)
        sm_rm = fp["pipe"].predict_proba(Xm_rm)[:, 1]
        bm_rm = exp.boot_metrics(y_rm, sm_rm, draws_rm)
        rows.append({
            "probe": p_name, "model": "MAIN_esm2_650M", "n_AB": len(ab_matched), "n_Neg": len(neg_matched),
            "auroc": round(float(roc_auc_score(y_rm, sm_rm)), 6),
            "ci_low": round(float(np.percentile(bm_rm, 2.5)), 6),
            "ci_high": round(float(np.percentile(bm_rm, 97.5)), 6),
            "tpr_1fpr": round(exp.tpr_at_fpr(y_rm, sm_rm), 6),
            "diff_main_minus_base": 0.0, "diff_ci_low": 0.0, "diff_ci_high": 0.0,
        })
        # Baselines on rematched (trained on exact same trainval)
        for bname, Xtr_b, Xrm_b in (
            ("B1_length", exp.make_length_features(sub_tr), exp.make_length_features(comb)),
            ("B2_composition", exp.make_comp_features(sub_tr["sequence"].tolist()), exp.make_comp_features(comb["sequence"].tolist())),
            ("B3_shuffle_esm2", load_h5_aligned(b3_tr, sub_tr["accession"].tolist(), L), load_h5_aligned(b3_te, accs_rm, L)),
            ("B8_hydro_window", make_hydro_window_features(sub_tr["sequence"].tolist()), make_hydro_window_features(comb["sequence"].tolist())),
        ):
            rb = exp.run_probe(Xtr_b, y_tr, g_tr, Xrm_b, y_rm, seed=config.MAIN_SEED, draws=draws_rm)
            diff = bm_rm - rb["boots"]
            rows.append({
                "probe": p_name, "model": bname, "n_AB": len(ab_matched), "n_Neg": len(neg_matched),
                "auroc": round(rb["auroc"], 6), "ci_low": round(rb["ci_low"], 6), "ci_high": round(rb["ci_high"], 6),
                "tpr_1fpr": round(rb["tpr_1fpr"], 6),
                "diff_main_minus_base": round(float(diff.mean()), 6),
                "diff_ci_low": round(float(np.percentile(diff, 2.5)), 6),
                "diff_ci_high": round(float(np.percentile(diff, 97.5)), 6),
            })
            print(f"[AB REMATCH] P{p_name} {bname:16s}={rb['auroc']:.4f} | MAIN-B={diff.mean():+.4f} [{np.percentile(diff,2.5):+.4f},{np.percentile(diff,97.5):+.4f}]")
        print(f"[AB REMATCH] P{p_name} MAIN={roc_auc_score(y_rm, sm_rm):.4f} [{np.percentile(bm_rm,2.5):.4f},{np.percentile(bm_rm,97.5):.4f}] | TPR@1%={exp.tpr_at_fpr(y_rm, sm_rm):.4f}")

    out = {"smd_before_full_AB_vs_Neg": smd_before, "smd_after_rematched_AB_vs_Neg": smd_after, "n_rematched_pairs": int(len(ab_matched)), "n_full_AB": int(len(ab_df)), "n_full_Neg": int(len(neg_df)), "caliper_abs_dloglen": 0.15}
    (OUT_DIR / "ab_rematched_confounders.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    pd.DataFrame(rows).to_csv(OUT_DIR / "ab_rematched_confounders.csv", index=False)
    return out


def run_nn_s75(test_df: pd.DataFrame, frozen: dict) -> dict:
    _, h_te, _, _ = _main_h5_paths()
    out_tsv = OUT_DIR / "nn_search_hits_s75.tsv"
    tmp_dir = config.PROJECT_ROOT / "tmp" / "mmseqs_nn_s75_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    q_fa = config.DATA_DIR / "nn_search_query.fasta"
    t_fa = config.DATA_DIR / "nn_search_target.fasta"
    if not out_tsv.is_file():
        cmd = [
            MMSEQS_BIN, "easy-search", str(q_fa), str(t_fa), str(out_tsv), str(tmp_dir),
            "--format-output", "query,target,fident,alnlen,qcov,tcov",
            "-s", "7.5", "--min-seq-id", "0.0", "-e", "10", "--threads", "8",
        ]
        print("[INFO] Running high-sensitivity MMseqs2 -s 7.5 ...")
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    hits = pd.read_csv(out_tsv, sep="\t", header=None, names=["query", "target", "fident", "alnlen", "qcov", "tcov"])
    ab_accs = test_df[test_df["y"] == 1]["accession"].tolist()
    neg_accs = test_df[test_df["y"] == 0]["accession"].tolist()

    def _stats_for(accs: list[str], cov_min: float) -> tuple[dict, dict[str, float]]:
        sub_h = hits[hits["qcov"] >= cov_min] if cov_min > 0 else hits
        m_map = sub_h.groupby("query")["fident"].max().to_dict()
        vals = np.array([float(m_map.get(a, 0.0)) for a in accs], dtype=float)
        return {
            "n": len(accs), "frac_no_hit": round(float((vals == 0.0).mean()), 4),
            "median": round(float(np.median(vals)), 4), "p90": round(float(np.quantile(vals, 0.90)), 4),
            "frac_gt_0.30": round(float((vals > 0.30).mean()), 4),
            "frac_gt_0.40": round(float((vals > 0.40).mean()), 4),
        }, {a: float(m_map.get(a, 0.0)) for a in accs}

    audit = {}
    maps_q50 = {}
    for cov_lbl, cov_min in (("all_hits", 0.0), ("qcov_ge_0.5", 0.5), ("qcov_ge_0.8", 0.8)):
        sa, ma = _stats_for(ab_accs, cov_min)
        sn, mn = _stats_for(neg_accs, cov_min)
        audit[cov_lbl] = {"AB": sa, "Neither_final_neg": sn}
        if cov_lbl == "qcov_ge_0.5":
            maps_q50 = {**ma, **mn}
        print(f"[NN s7.5 {cov_lbl:11s}] AB no_hit={sa['frac_no_hit']:.2%} med={sa['median']:.3f} >30%={sa['frac_gt_0.30']:.2%} | Neg no_hit={sn['frac_no_hit']:.2%} med={sn['median']:.3f} >30%={sn['frac_gt_0.30']:.2%}")

    # Doubly-filtered strata (BOTH AB and Neither filtered by qcov>=0.5 NN identity!)
    y_te, g_te, te_accs = test_df["y"].to_numpy(), test_df["cluster_id"].to_numpy(), test_df["accession"].tolist()
    nn_vals = np.array([maps_q50.get(a, 0.0) for a in te_accs], dtype=float)
    rows = []
    for p_name in ("A", "B"):
        fp = frozen[p_name]
        X_te = load_h5_aligned(h_te, te_accs, int(fp["layer"]))
        s_te = fp["pipe"].predict_proba(X_te)[:, 1]
        for s_lbl, cond in (
            ("both_no_hit_qcov50", nn_vals == 0.0),
            ("both_le_0.30_qcov50", nn_vals <= 0.30),
            ("both_gt_0.30_qcov50", nn_vals > 0.30),
        ):
            ys, ss, gs = y_te[cond], s_te[cond], g_te[cond]
            n_ab, n_neg = int((ys == 1).sum()), int((ys == 0).sum())
            if n_ab < 5 or n_neg < 5:
                continue
            ds = exp.cluster_bootstrap_indices(gs, ys, config.N_BOOTSTRAP, config.MAIN_SEED)
            bs = exp.boot_metrics(ys, ss, ds)
            rec = {
                "probe": p_name, "stratum": s_lbl, "n_AB": n_ab, "n_Neg": n_neg,
                "auroc": round(float(roc_auc_score(ys, ss)), 6),
                "ci_low": round(float(np.percentile(bs, 2.5)), 6),
                "ci_high": round(float(np.percentile(bs, 97.5)), 6),
                "tpr_1fpr": round(exp.tpr_at_fpr(ys, ss), 6),
            }
            rows.append(rec)
            print(f"[NN DOUBLE] P{p_name} {s_lbl:20s} (AB={n_ab:4d}, Neg={n_neg:3d}) | AUROC={rec['auroc']:.4f} [{rec['ci_low']:.4f},{rec['ci_high']:.4f}]")

    (OUT_DIR / "nn_s75_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    pd.DataFrame(rows).to_csv(OUT_DIR / "nn_s75_stratified.csv", index=False)
    return audit


def run_extra_diagnostics(dev_df: pd.DataFrame, test_df: pd.DataFrame, splits: dict, frozen: dict) -> dict:
    h_tr, h_te, _, _ = _main_h5_paths()
    tr_accs = splits["splits"]["main"]["trainval"]
    va_accs = splits["splits"]["main"]["val_holdout"]
    y_te, g_te, te_accs = test_df["y"].to_numpy(), test_df["cluster_id"].to_numpy(), test_df["accession"].tolist()
    draws_te = exp.cluster_bootstrap_indices(g_te, y_te, config.N_BOOTSTRAP, config.MAIN_SEED)

    # 1. Paired ΔTPR@1%FPR (test_AB - val_holdout) + 5-seed TPR stats
    fs = pd.read_csv(FINAL_DIR / "final_seeds.csv")
    tpr_diag = {}
    for p_name, pos_g in (("A", "A_only"), ("B", "B_only")):
        fp = frozen[p_name]
        L = int(fp["layer"])
        sub_va, y_va, g_va = exp._subset_binary(dev_df, va_accs, pos_g)
        draws_va = exp.cluster_bootstrap_indices(g_va, y_va, config.N_BOOTSTRAP, config.MAIN_SEED)
        s_va = fp["pipe"].predict_proba(load_h5_aligned(h_tr, sub_va["accession"].tolist(), L))[:, 1]
        s_te = fp["pipe"].predict_proba(load_h5_aligned(h_te, te_accs, L))[:, 1]
        t_va = np.array([exp.tpr_at_fpr(y_va[i], s_va[i], 0.01) for i in draws_va])
        t_te = np.array([exp.tpr_at_fpr(y_te[i], s_te[i], 0.01) for i in draws_te])
        d_tpr = t_te - t_va
        sv = fs[(fs["probe"] == p_name) & (fs["model"] == "MAIN_esm2_650M")]["tpr_1fpr"].to_numpy()
        tpr_diag[p_name] = {
            "val_tpr_1fpr": round(float(exp.tpr_at_fpr(y_va, s_va, 0.01)), 4),
            "test_tpr_1fpr": round(float(exp.tpr_at_fpr(y_te, s_te, 0.01)), 4),
            "delta_mean": round(float(d_tpr.mean()), 4),
            "delta_ci_low": round(float(np.percentile(d_tpr, 2.5)), 4),
            "delta_ci_high": round(float(np.percentile(d_tpr, 97.5)), 4),
            "five_seed_mean": round(float(sv.mean()), 4),
            "five_seed_std": round(float(sv.std(ddof=1)), 4),
            "five_seed_min": round(float(sv.min()), 4),
            "five_seed_max": round(float(sv.max()), 4),
        }

    # 2. rel_pos stratified sensitivity on AB
    ab_df = test_df[test_df["y"] == 1].copy()
    rel_map = {}
    for rec in ab_df.to_dict(orient="records"):
        L_seq = len(str(rec["sequence"]))
        spans, _ = exp.parse_feature_spans(rec["Transmembrane"], "TRANSMEM")
        if spans:
            rel_map[rec["accession"]] = float(np.mean([((a + b) / 2.0) / L_seq for a, b in spans if 1 <= a <= b <= L_seq]))
    rel_strat = {}
    for p_name in ("A", "B"):
        fp = frozen[p_name]
        s_te = fp["pipe"].predict_proba(load_h5_aligned(h_te, te_accs, int(fp["layer"])))[:, 1]
        rel_strat[p_name] = {}
        for lbl, cond_fn in (("rel_pos_le_0.5", lambda a: a in rel_map and rel_map[a] <= 0.5),
                             ("rel_pos_gt_0.5", lambda a: a in rel_map and rel_map[a] > 0.5)):
            msk = (y_te == 0) | ((y_te == 1) & np.array([cond_fn(a) for a in te_accs], dtype=bool))
            ys, ss, gs = y_te[msk], s_te[msk], g_te[msk]
            ds = exp.cluster_bootstrap_indices(gs, ys, config.N_BOOTSTRAP, config.MAIN_SEED)
            bs = exp.boot_metrics(ys, ss, ds)
            rel_strat[p_name][lbl] = {
                "n_AB": int((ys == 1).sum()), "auroc": round(float(roc_auc_score(ys, ss)), 4),
                "ci_low": round(float(np.percentile(bs, 2.5)), 4), "ci_high": round(float(np.percentile(bs, 97.5)), 4),
                "ab_recall": round(float((ss[ys == 1] >= float(fp["threshold"])).mean()), 4),
            }

    # 3. Convergence check (n_iter_) + extended alpha grid on val_holdout
    conv = {}
    ext_alpha = {}
    for p_name, pos_g in (("A", "A_only"), ("B", "B_only")):
        fp = frozen[p_name]
        clf = fp["pipe"].named_steps["clf"]
        conv[p_name] = {"n_iter": int(clf.n_iter_[0]), "max_iter": int(clf.max_iter), "converged": bool(clf.n_iter_[0] < clf.max_iter), "alpha_frozen": float(clf.alpha)}
        sub_tr, y_tr, g_tr = exp._subset_binary(dev_df, tr_accs, pos_g)
        sub_va, y_va, _ = exp._subset_binary(dev_df, va_accs, pos_g)
        Xtr = load_h5_aligned(h_tr, sub_tr["accession"].tolist(), int(fp["layer"]))
        Xva = load_h5_aligned(h_tr, sub_va["accession"].tolist(), int(fp["layer"]))
        a_best, cv_auc, _, grid_aucs = exp._select_alpha_and_oof(Xtr, y_tr, g_tr, [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0], seed=config.MAIN_SEED)
        ext_alpha[p_name] = {"best_alpha_ext": float(a_best), "best_cv_auc": round(float(cv_auc), 6), "grid_cv_aucs": {str(k): round(float(v), 6) for k, v in grid_aucs.items()}}

    # Check sklearn 1.10.0 LogisticRegression alpha semantics verbatim from docstring
    lr_doc = (LogisticRegression.__doc__ or "")
    alpha_line = next((ln.strip() for ln in lr_doc.splitlines() if "alpha :" in ln or "alpha:" in ln or "Regularization" in ln), "")
    for line in lr_doc.splitlines():
        if "alpha" in line.lower() and ("strength" in line.lower() or "inverse" in line.lower()):
            alpha_line = line.strip()
            break

    # 4. Empirical test of degenerate 2-group probe (A_only vs B_only, no Neither)
    sub_a_tr, _, _ = exp._subset_binary(dev_df, tr_accs, "A_only")
    sub_b_tr, _, _ = exp._subset_binary(dev_df, tr_accs, "B_only")
    a_only_tr = sub_a_tr[sub_a_tr["group"] == "A_only"]["accession"].tolist()
    b_only_tr = sub_b_tr[sub_b_tr["group"] == "B_only"]["accession"].tolist()
    tr_deg = a_only_tr + b_only_tr
    y_deg = np.array([1] * len(a_only_tr) + [0] * len(b_only_tr), dtype=int)
    X_deg_tr = load_h5_aligned(h_tr, tr_deg, 8)
    pipe_deg = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(alpha=100.0, l1_ratio=0.0, max_iter=2000, class_weight="balanced"))])
    pipe_deg.fit(X_deg_tr, y_deg)
    ab_only_accs = test_df[test_df["y"] == 1]["accession"].tolist()
    p_ab_deg = pipe_deg.predict_proba(load_h5_aligned(h_te, ab_only_accs, 8))[:, 1]
    deg_diag = {
        "n_train_A_only": len(a_only_tr), "n_train_B_only": len(b_only_tr),
        "n_iter": int(pipe_deg.named_steps["clf"].n_iter_[0]),
        "AB_mean_prob_A": round(float(p_ab_deg.mean()), 4),
        "AB_median_prob_A": round(float(np.median(p_ab_deg)), 4),
        "AB_p10": round(float(np.quantile(p_ab_deg, 0.10)), 4),
        "AB_p90": round(float(np.quantile(p_ab_deg, 0.90)), 4),
        "AB_frac_between_0.2_0.8": round(float(((p_ab_deg >= 0.2) & (p_ab_deg <= 0.8)).mean()), 4),
        "AB_frac_pred_A_gt_0.5": round(float((p_ab_deg > 0.5).mean()), 4),
        "AB_frac_pred_B_lt_0.5": round(float((p_ab_deg < 0.5).mean()), 4),
    }

    # 5. Non-inferiority post-hoc margin check (-0.02)
    ab_sum = json.loads((FINAL_DIR / "ab_predictions_summary.json").read_text(encoding="utf-8"))
    ni_check = {}
    for p_name in ("A", "B"):
        lo = float(ab_sum["probes"][p_name]["delta_test_minus_single_ci_low"])
        hi = float(ab_sum["probes"][p_name]["delta_test_minus_single_ci_high"])
        ni_check[p_name] = {
            "delta_mean": ab_sum["probes"][p_name]["delta_test_minus_single_mean"],
            "ci_low": lo, "ci_high": hi,
            "pass_posthoc_minus_0.02": bool(lo > -0.02),
            "pass_posthoc_minus_0.015": bool(lo > -0.015),
            "pass_posthoc_minus_0.01": bool(lo > -0.01),
        }

    out = {
        "tpr_1fpr_paired": tpr_diag,
        "rel_pos_stratified": rel_strat,
        "convergence": conv,
        "extended_alpha_grid_val": ext_alpha,
        "sklearn_alpha_doc": alpha_line,
        "degenerate_A_vs_B_empirical": deg_diag,
        "non_inferiority_posthoc": ni_check,
    }
    (OUT_DIR / "extra_diagnostics.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[TPR] {tpr_diag}")
    print(f"[CONV] {conv} | alpha_doc={alpha_line}")
    print(f"[EXT_ALPHA] A={ext_alpha['A']['best_alpha_ext']} ({ext_alpha['A']['best_cv_auc']}) | B={ext_alpha['B']['best_alpha_ext']} ({ext_alpha['B']['best_cv_auc']})")
    print(f"[DEG A vs B on AB] {deg_diag}")
    print(f"[NI -0.02] {ni_check}")
    return out


def run_s7b_b8_and_eco() -> None:
    """Run B8_hydro_window baseline and ECO:0000269 audit on all three Stage 7B extra feature pairs."""
    pairs_meta = json.loads((config.DATA_DIR / "stage7b_pairs.json").read_text(encoding="utf-8"))
    ep = pd.read_csv(config.RESULTS_DIR / "stage7_robustness" / "extra_feature_pairs.csv")
    clu30 = pd.read_csv(config.DATA_DIR / "mmseqs_clu30_cluster.tsv", sep="\t", header=None, names=["cluster_id", "accession"])
    a2c = dict(zip(clu30["accession"], clu30["cluster_id"]))

    all_needed = {a for pinfo in pairs_meta["pairs"].values() for lst in pinfo["splits"].values() for a in lst}
    gz_path, release, expected_total = data_mod.download_swissprot()
    df_base, _ = data_mod.load_filter_dedup(gz_path, expected_total, release)
    df_sub = df_base[df_base["accession"].isin(all_needed)].copy().set_index("accession")
    assert len(df_sub) == len(all_needed)

    col_map = {
        "ActSite_x_SP": ("Active site", "Signal peptide"),
        "Disulfid_x_TM": ("Disulfide bond", "Transmembrane"),
        "ZnBind_x_TM": ("Binding site", "Transmembrane"),
    }
    rows = []
    eco_audit = {}
    for pname, pinfo in pairs_meta["pairs"].items():
        sp = pinfo["splits"]
        te_accs = sp["AB"] + sp["N_final_neg"]
        y_te = np.array([1] * len(sp["AB"]) + [0] * len(sp["N_final_neg"]), dtype=int)
        g_te = np.array([a2c[a] for a in te_accs])
        draws_te = exp.cluster_bootstrap_indices(g_te, y_te, config.N_BOOTSTRAP, config.MAIN_SEED)

        col_a, col_b = col_map[pname]
        ab_sub = df_sub.loc[sp["AB"]]
        eco_a = int(ab_sub[col_a].apply(lambda c: "ECO:0000269" in _parse_eco_codes(c)).sum())
        eco_b = int(ab_sub[col_b].apply(lambda c: "ECO:0000269" in _parse_eco_codes(c)).sum())
        eco_audit[pname] = {
            "n_AB": len(sp["AB"]),
            "feat_A_col": col_a, "feat_A_exp_269": eco_a, "feat_A_frac_exp": round(eco_a / len(sp["AB"]), 4),
            "feat_B_col": col_b, "feat_B_exp_269": eco_b, "feat_B_frac_exp": round(eco_b / len(sp["AB"]), 4),
        }

        X_b8_te = make_hydro_window_features(df_sub.loc[te_accs, "sequence"].tolist())
        for probe, pos_key, eco_n in (("A", "A_trainval", eco_a), ("B", "B_trainval", eco_b)):
            tr_accs = sp[pos_key] + sp["N_trainval"]
            y_tr = np.array([1] * len(sp[pos_key]) + [0] * len(sp["N_trainval"]), dtype=int)
            g_tr = np.array([a2c[a] for a in tr_accs])
            X_b8_tr = make_hydro_window_features(df_sub.loc[tr_accs, "sequence"].tolist())
            rb = exp.run_probe(X_b8_tr, y_tr, g_tr, X_b8_te, y_te, seed=config.MAIN_SEED, draws=draws_te)
            em = ep[(ep["pair"] == pname) & (ep["probe"] == probe)].iloc[0]
            main_auc = float(em["test_auroc"])
            delta_pt = main_auc - rb["auroc"]
            rec = {
                "pair": pname, "probe": probe, "selected_layer": int(em["selected_layer"]),
                "main_test_auroc": round(main_auc, 6),
                "main_ci_low": float(em["test_ci_low"]), "main_ci_high": float(em["test_ci_high"]),
                "b8_test_auroc": round(rb["auroc"], 6),
                "b8_ci_low": round(rb["ci_low"], 6), "b8_ci_high": round(rb["ci_high"], 6),
                "main_minus_b8_point": round(delta_pt, 6),
                "ab_exp_269_n": eco_n, "ab_n": len(sp["AB"]), "ab_exp_269_frac": round(eco_n / len(sp["AB"]), 4),
                "note": "post_hoc_7b_b8_and_eco_nonpaired_point_diff",
            }
            rows.append(rec)
            print(f"[7B B8+ECO] {pname:14s} P{probe} L{int(em['selected_layer']):2d} | MAIN={main_auc:.4f} B8={rb['auroc']:.4f} [{rb['ci_low']:.4f},{rb['ci_high']:.4f}] | Δpt={delta_pt:+.4f} | exp269={eco_n}/{len(sp['AB'])} ({eco_n/len(sp['AB']):.1%})")

    pd.DataFrame(rows).to_csv(OUT_DIR / "s7b_b8_and_eco.csv", index=False)
    (OUT_DIR / "s7b_eco_audit.json").write_text(json.dumps(eco_audit, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dev_df, test_df, splits = _load_all_splits()
    frozen = joblib.load(config.RESULTS_DIR / "stage5_probes" / "frozen_probes.joblib")
    run_b8_hydro_window(dev_df, test_df, splits, frozen)
    run_eco_audit(dev_df, test_df, splits, frozen)
    run_ab_rematched(dev_df, test_df, splits, frozen)
    run_nn_s75(test_df, frozen)
    run_extra_diagnostics(dev_df, test_df, splits, frozen)
    run_s7b_b8_and_eco()
    print("[ALL WAVE 1 DIAGNOSTICS COMPLETE] ->", OUT_DIR)


if __name__ == "__main__":
    main()
