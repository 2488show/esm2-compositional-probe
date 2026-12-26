"""Stage 10 Task 3 [2.3]: Cross-Direction Causal LEACE Erasure (A <-> B) in ESM-2 650M L8.

Fits closed-form binary LEACE operators STRICTLY on main.trainval (4,000 seqs per probe;
zero cluster overlap with val_holdout or test_AB):
  - P_A erases TM direction (A_only vs Neither)
  - P_B erases SP direction (B_only vs Neither)
Controls:
  - Rank-1 projection erasure along w_A / w_B
  - 5 permuted-label LEACE operators fit on main.trainval
  - 20 norm-matched isotropic random directions
  - 20 norm-matched orthogonal random directions (perp to both w_A and w_B)

Evaluates across alpha in {0.0, 0.5, 1.0, 1.5, 2.0} on:
  - AB vs B_only_val (opt 50/50 449/449 + unmatched)
  - AB vs A_only_val (opt 50/50 456/456 + unmatched)
  - AB vs Neither_final_neg (opt 50/50 462/462 + full)
for BOTH primary alpha=100 frozen probes and expanded alpha=1000 probes.

Outputs under results/stage10_cross_erasure/.
"""

from __future__ import annotations

import datetime
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import config
import experiment as exp
from embed import load_h5_aligned
from ext_step4_erasure import fit_leace_binary
from stage8_wave1_diagnostics import _load_all_splits, _main_h5_paths
from stage8_wave5_polish import _optimal_1d_caliper_match

OUT_DIR = config.RESULTS_DIR / "stage10_cross_erasure"
S5_PROBES = config.RESULTS_DIR / "stage5_probes" / "frozen_probes.joblib"
ALPHAS = [0.0, 0.5, 1.0, 1.5, 2.0]
N_RAND = 20
N_PERM = 5
MAIN_SEED = config.MAIN_SEED


def _apply_leace(X: np.ndarray, op: dict[str, np.ndarray], alpha: float) -> np.ndarray:
    if alpha == 0.0:
        return X
    Xc = X - op["mu"]
    proj = np.outer(Xc @ op["u_right"], op["u_left"])
    return X - alpha * proj


def _apply_rank1(X: np.ndarray, mu: np.ndarray, u: np.ndarray, alpha: float) -> np.ndarray:
    if alpha == 0.0:
        return X
    u_unit = u / max(1e-12, np.linalg.norm(u))
    Xc = X - mu
    return X - alpha * np.outer(Xc @ u_unit, u_unit)


def _pipe_vec_orig(pipe) -> np.ndarray:
    return (pipe.named_steps["clf"].coef_[0] / pipe.named_steps["scaler"].scale_).astype(np.float64)


def _pipe_vec_std(pipe) -> np.ndarray:
    return pipe.named_steps["clf"].coef_[0].astype(np.float64)


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / max(1e-12, np.linalg.norm(a) * np.linalg.norm(b)))


def _fast_boot_auroc(y: np.ndarray, scores: np.ndarray, draws: list[np.ndarray]) -> np.ndarray:
    """Exact Mann-Whitney AUROC across bootstrap index draws (handles ties identically to sklearn)."""
    from scipy.stats import rankdata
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


def _eval_pair_boot(y: np.ndarray, s_orig: np.ndarray, s_er: np.ndarray, draws: list[np.ndarray], b0_cache: np.ndarray | None = None) -> dict:
    a0 = float(roc_auc_score(y, s_orig))
    a1 = float(roc_auc_score(y, s_er))
    b0 = b0_cache if b0_cache is not None else _fast_boot_auroc(y, s_orig, draws)
    b1 = _fast_boot_auroc(y, s_er, draws)
    d = b1 - b0
    return {
        "auroc_orig": round(a0, 4),
        "auroc_erased": round(a1, 4),
        "delta_auroc": round(a1 - a0, 4),
        "delta_ci_lo": round(float(np.percentile(d, 2.5)), 4),
        "delta_ci_hi": round(float(np.percentile(d, 97.5)), 4),
        "mean_prob_shift_pos": round(float(np.mean(s_er[y == 1] - s_orig[y == 1])), 4),
        "mean_prob_shift_neg": round(float(np.mean(s_er[y == 0] - s_orig[y == 0])), 4),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dev_df, te_df, splits = _load_all_splits()
    tr_set = set(splits["splits"]["main"]["trainval"])
    va_set = set(splits["splits"]["main"]["val_holdout"])
    te_ab_accs = list(splits["test_AB"]["AB"])
    te_neg_accs = list(splits["test_AB"]["Neither_final_neg"])
    by_te = te_df.set_index("accession")

    esm_dev_h5, esm_te_h5, _, _ = _main_h5_paths()

    # Load frozen alpha=100 probes + fit alpha=1000 probes strictly on main.trainval
    p100 = joblib.load(S5_PROBES)
    probes = {"a100": {"A": p100["A"]["pipe"], "B": p100["B"]["pipe"]}, "a1000": {}}
    tr_X: dict[str, np.ndarray] = {}
    tr_y: dict[str, np.ndarray] = {}
    tr_g: dict[str, np.ndarray] = {}
    leace_ops: dict[str, dict] = {}
    perm_ops: dict[str, list[dict]] = {"A": [], "B": []}

    rng = np.random.default_rng(MAIN_SEED)
    for p_name, pos_grp in (("A", "A_only"), ("B", "B_only")):
        sub = dev_df[(dev_df["accession"].isin(tr_set)) & (dev_df["group"].isin([pos_grp, "Neither"]))].sort_values("accession").reset_index(drop=True)
        X = load_h5_aligned(esm_dev_h5, sub["accession"].tolist(), 8).astype(np.float64)
        y = (sub["group"] == pos_grp).astype(int).to_numpy()
        g = sub["cluster_id"].to_numpy()
        tr_X[p_name], tr_y[p_name], tr_g[p_name] = X, y, g
        # Fit closed-form LEACE in standardized space? No, raw X space so frozen pipe (scaler+clf) runs directly!
        op = fit_leace_binary(X, y, ridge=1e-4)
        assert op["cov_after_norm"] < 1e-6, f"LEACE cov_after_norm too large: {op['cov_after_norm']}"
        leace_ops[p_name] = {k: (v.astype(np.float64) if isinstance(v, np.ndarray) else float(v)) for k, v in op.items()}
        for k in range(N_PERM):
            yp = rng.permutation(y)
            opp = fit_leace_binary(X, yp, ridge=1e-4)
            perm_ops[p_name].append({kk: (vv.astype(np.float64) if isinstance(vv, np.ndarray) else float(vv)) for kk, vv in opp.items()})
        rr = exp.run_probe(X, y, g, X[:10], y[:10], alpha_grid=[1000.0], seed=MAIN_SEED)
        probes["a1000"][p_name] = rr["pipe"]
        print(f"[FIT] LEACE_{p_name} cov_after_norm={op['cov_after_norm']:.3e} | n_train={len(X)}")

    w_A = _pipe_vec_orig(probes["a100"]["A"])
    w_B = _pipe_vec_orig(probes["a100"]["B"])
    u_A = w_A / np.linalg.norm(w_A)
    u_B = w_B / np.linalg.norm(w_B)
    cos_AB = _cos(w_A, w_B)
    print(f"[INFO] cos(w_A, w_B) orig-space (alpha=100) = {cos_AB:.4f}; (alpha=1000) = {_cos(_pipe_vec_orig(probes['a1000']['A']), _pipe_vec_orig(probes['a1000']['B'])):.4f}")

    # Random directions: 20 isotropic + 20 orthogonal to span{u_A, u_B}
    d = len(u_A)
    rand_iso = []
    rand_orth = []
    # Orthonormal basis of span{u_A, u_B}
    q1 = u_A
    q2 = u_B - np.dot(u_B, q1) * q1
    q2 /= np.linalg.norm(q2)
    for _ in range(N_RAND):
        v = rng.standard_normal(d)
        rand_iso.append(v / np.linalg.norm(v))
        vo = rng.standard_normal(d)
        vo = vo - np.dot(vo, q1) * q1 - np.dot(vo, q2) * q2
        rand_orth.append(vo / np.linalg.norm(vo))

    # Build evaluation cohorts
    ab_df = by_te.loc[te_ab_accs].reset_index()
    nte_df = by_te.loc[te_neg_accs].reset_index()
    b_val_df = dev_df[(dev_df["accession"].isin(va_set)) & (dev_df["group"] == "B_only")].sort_values("accession").reset_index(drop=True)
    a_val_df = dev_df[(dev_df["accession"].isin(va_set)) & (dev_df["group"] == "A_only")].sort_values("accession").reset_index(drop=True)

    mp_bv, mn_bv, _ = _optimal_1d_caliper_match(ab_df, b_val_df, 0.15)
    mp_av, mn_av, _ = _optimal_1d_caliper_match(ab_df, a_val_df, 0.15)
    mp_nt, mn_nt, _ = _optimal_1d_caliper_match(ab_df, nte_df, 0.15)

    cohorts = []
    for cname, p_df, n_df, n_is_test in (
        ("AB_vs_B_only_opt50", mp_bv, mn_bv, False),
        ("AB_vs_A_only_opt50", mp_av, mn_av, False),
        ("AB_vs_Neither_opt50", mp_nt, mn_nt, True),
        ("AB_vs_Neither_full", ab_df, nte_df, True),
    ):
        Xp = load_h5_aligned(esm_te_h5, p_df["accession"].tolist(), 8).astype(np.float64)
        Xn = load_h5_aligned(esm_te_h5 if n_is_test else esm_dev_h5, n_df["accession"].tolist(), 8).astype(np.float64)
        X = np.vstack([Xp, Xn])
        y = np.concatenate([np.ones(len(p_df), dtype=int), np.zeros(len(n_df), dtype=int)])
        g = np.concatenate([p_df["cluster_id"].to_numpy(), n_df["cluster_id"].to_numpy()])
        draws = exp.cluster_bootstrap_indices(g, y, config.N_BOOTSTRAP, MAIN_SEED)
        cohorts.append((cname, X, y, draws))

    cross_rows = []
    dose_rows = []
    rand_rows = []

    for ptag in ("a100", "a1000"):
        for cname, X, y, draws in cohorts:
            s_orig = {p: probes[ptag][p].predict_proba(X)[:, 1] for p in ("A", "B")}
            b0_map = {p: _fast_boot_auroc(y, s_orig[p], draws) for p in ("A", "B")}
            print(f"[PROG] {ptag} | {cname} (n={len(y)})", flush=True)
            # Main LEACE + Rank-1 dose-response
            for er_feat in ("A", "B"):
                op = leace_ops[er_feat]
                mu_tr = op["mu"]
                u_vec = _pipe_vec_orig(probes[ptag][er_feat])
                for alpha in ALPHAS:
                    X_le = _apply_leace(X, op, alpha)
                    X_r1 = _apply_rank1(X, mu_tr, u_vec, alpha)
                    for target_probe in ("A", "B"):
                        kind_rel = "same_manip_check" if er_feat == target_probe else "cross_causal"
                        if alpha == 0.0:
                            a0 = float(roc_auc_score(y, s_orig[target_probe]))
                            ev_le = {"auroc_orig": round(a0, 4), "auroc_erased": round(a0, 4), "delta_auroc": 0.0, "delta_ci_lo": 0.0, "delta_ci_hi": 0.0, "mean_prob_shift_pos": 0.0, "mean_prob_shift_neg": 0.0}
                            ev_r1 = dict(ev_le)
                        else:
                            ev_le = _eval_pair_boot(y, s_orig[target_probe], probes[ptag][target_probe].predict_proba(X_le)[:, 1], draws, b0_cache=b0_map[target_probe])
                            ev_r1 = _eval_pair_boot(y, s_orig[target_probe], probes[ptag][target_probe].predict_proba(X_r1)[:, 1], draws, b0_cache=b0_map[target_probe])
                        dose_rows.append({"probe_grid": ptag, "cohort": cname, "method": "LEACE", "erased": er_feat, "measured": target_probe, "relation": kind_rel, "alpha": alpha, **ev_le})
                        dose_rows.append({"probe_grid": ptag, "cohort": cname, "method": "Rank1", "erased": er_feat, "measured": target_probe, "relation": kind_rel, "alpha": alpha, **ev_r1})
                        if alpha == 1.0:
                            cross_rows.append({"probe_grid": ptag, "cohort": cname, "method": "LEACE", "erased": er_feat, "measured": target_probe, "relation": kind_rel, **ev_le})
                            cross_rows.append({"probe_grid": ptag, "cohort": cname, "method": "Rank1", "erased": er_feat, "measured": target_probe, "relation": kind_rel, **ev_r1})

            # Controls at alpha=1.0 on primary cohorts (opt50 opposing + Neither_opt50)
            if ptag == "a100" and cname in ("AB_vs_B_only_opt50", "AB_vs_A_only_opt50", "AB_vs_Neither_opt50"):
                mu_shared = leace_ops["A"]["mu"]
                for target_probe in ("A", "B"):
                    for kind, rlist in (("rand_iso", rand_iso), ("rand_orth", rand_orth)):
                        deltas = []
                        for idx, rv in enumerate(rlist):
                            Xr = _apply_rank1(X, mu_shared, rv, 1.0)
                            a1 = float(roc_auc_score(y, probes[ptag][target_probe].predict_proba(Xr)[:, 1]))
                            a0 = float(roc_auc_score(y, s_orig[target_probe]))
                            deltas.append(a1 - a0)
                            rand_rows.append({"cohort": cname, "kind": kind, "idx": idx, "measured": target_probe, "delta_auroc": round(a1 - a0, 5)})
                        arr = np.abs(np.array(deltas))
                        cross_rows.append({
                            "probe_grid": ptag, "cohort": cname, "method": f"{kind}_20dirs_mean",
                            "erased": kind, "measured": target_probe, "relation": "random_control",
                            "auroc_orig": round(float(roc_auc_score(y, s_orig[target_probe])), 4),
                            "auroc_erased": round(float(roc_auc_score(y, s_orig[target_probe]) + np.mean(deltas)), 4),
                            "delta_auroc": round(float(np.mean(deltas)), 5),
                            "delta_ci_lo": round(float(np.min(deltas)), 5),
                            "delta_ci_hi": round(float(np.max(deltas)), 5),
                            "mean_prob_shift_pos": round(float(np.percentile(arr, 95)), 5),
                            "mean_prob_shift_neg": np.nan,
                        })
                    for er_feat in ("A", "B"):
                        pds = []
                        for pidx, pop in enumerate(perm_ops[er_feat]):
                            Xp_ = _apply_leace(X, pop, 1.0)
                            a1 = float(roc_auc_score(y, probes[ptag][target_probe].predict_proba(Xp_)[:, 1]))
                            a0 = float(roc_auc_score(y, s_orig[target_probe]))
                            pds.append(a1 - a0)
                            rand_rows.append({"cohort": cname, "kind": f"perm_leace_{er_feat}", "idx": pidx, "measured": target_probe, "delta_auroc": round(a1 - a0, 5)})
                        cross_rows.append({
                            "probe_grid": ptag, "cohort": cname, "method": "perm_LEACE_5draws",
                            "erased": f"perm_{er_feat}", "measured": target_probe, "relation": "perm_control",
                            "auroc_orig": round(float(roc_auc_score(y, s_orig[target_probe])), 4),
                            "auroc_erased": round(float(roc_auc_score(y, s_orig[target_probe]) + np.mean(pds)), 4),
                            "delta_auroc": round(float(np.mean(pds)), 5),
                            "delta_ci_lo": round(float(np.min(pds)), 5),
                            "delta_ci_hi": round(float(np.max(pds)), 5),
                            "mean_prob_shift_pos": np.nan, "mean_prob_shift_neg": np.nan,
                        })

    cdf = pd.DataFrame(cross_rows)
    cdf.to_csv(OUT_DIR / "cross_erasure.csv", index=False)
    pd.DataFrame(dose_rows).to_csv(OUT_DIR / "dose_response.csv", index=False)
    pd.DataFrame(rand_rows).to_csv(OUT_DIR / "random_controls.csv", index=False)

    rec = {
        "analysis": "stage10_cross_direction_leace_erasure",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "fit_split": "main.trainval only (n=4000 per probe, zero cluster overlap with val/test)",
        "cov_after_norm": {"A": leace_ops["A"]["cov_after_norm"], "B": leace_ops["B"]["cov_after_norm"]},
        "cos_wA_wB_a100": round(cos_AB, 4),
        "cos_wA_wB_a1000": round(_cos(_pipe_vec_orig(probes["a1000"]["A"]), _pipe_vec_orig(probes["a1000"]["B"])), 4),
        "n_rand_iso": N_RAND,
        "n_rand_orth": N_RAND,
        "n_perm_leace": N_PERM,
        "note": "Post-hoc causal orthogonality test on frozen sequence-level ESM-2 650M L8 embeddings. Note: mean_prob_shift_pos stores P95(|delta_auroc|) for rand_* summary rows.",
    }
    (OUT_DIR / "run_record.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    print("[OK] Task 3 cross-direction LEACE complete!")
    sub_p = cdf[(cdf["probe_grid"] == "a100") & (cdf["relation"].isin(["same_manip_check", "cross_causal"])) & (cdf["cohort"].isin(["AB_vs_B_only_opt50", "AB_vs_A_only_opt50", "AB_vs_Neither_opt50"]))]
    print(sub_p[["cohort", "method", "erased", "measured", "auroc_orig", "auroc_erased", "delta_auroc", "delta_ci_lo", "delta_ci_hi"]].to_string(index=False))


if __name__ == "__main__":
    main()
