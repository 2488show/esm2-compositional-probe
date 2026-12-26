"""Stage 10 Task 2 [2.2]: Biological Error & Failure-Mode Analysis.

Post-hoc exploratory analysis of:
  1. Probe A (TM) false positives on B_only_val (SP-only): ESM-2 (47.2%) & ProtT5-XL (90.2%)
  2. Probe B (SP) false positives on A_only_val (TM-only): specifically testing Type II signal-anchor /
     N-terminal TM (<50 aa) enrichment
  3. test_AB false negatives vs true positives for Probe A and Probe B (stratified by n_tm_helices,
     taxonomic domain, length, kd19_max, nt35_max_hcore9, sp_len)

Outputs under results/stage10_error_analysis/:
  - enrichment.csv
  - top_cases.csv (8 representative biological case studies)
  - summary.json
  - fig_error_cases.pdf & fig_error_cases.png
"""

from __future__ import annotations

import datetime
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import joblib
import config
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, mannwhitneyu

import config
import config_models as cm
from embed import load_h5_aligned
from stage8_wave1_diagnostics import KD, _load_all_splits, _main_h5_paths, _sliding_means
from stage8_wave5_specificity import _tax_domain

OUT_DIR = config.RESULTS_DIR / "stage10_error_analysis"
S5_PROBES = config.RESULTS_DIR / "stage5_probes" / "frozen_probes.joblib"
S9_PROBES = cm.T5_RESULTS_DIR / "frozen_probes_t5.joblib"
T5_DEV_H5 = cm.T5_CACHE_DIR / "t5_trainval.h5"
T5_TEST_H5 = cm.T5_TEST_AB_CACHE_DIR / "t5_test_AB.h5"

_TM_RE = re.compile(r"TRANSMEM\s+(\d+)\.\.(\d+)")
_SP_RE = re.compile(r"SIGNAL\s+(\d+)\.\.(\d+)")


def _parse_tm_info(val) -> tuple[int, int | None, bool]:
    if pd.isna(val) or not str(val).strip():
        return 0, None, False
    s = str(val)
    spans = [(int(a), int(b)) for a, b in _TM_RE.findall(s)]
    n_tm = len(spans)
    first_start = min(a for a, _ in spans) if spans else None
    is_sa_note = "signal-anchor" in s.lower() or "signal anchor" in s.lower()
    return n_tm, first_start, is_sa_note


def _parse_sp_len(val) -> int | None:
    if pd.isna(val) or not str(val).strip():
        return None
    m = _SP_RE.search(str(val))
    if not m:
        return None
    return int(m.group(2)) - int(m.group(1)) + 1


def _loc_bucket(val) -> str:
    if pd.isna(val) or not str(val).strip():
        return "Unannotated"
    s = str(val).lower()
    if "secreted" in s or "extracellular" in s:
        return "Secreted/Extracellular"
    if any(k in s for k in ("endoplasmic reticulum", "golgi", "lysosom", "endosom", "vacuol")):
        return "ER/Golgi/Endomembrane"
    if any(k in s for k in ("mitochondri", "plastid", "chloroplast", "thylakoid")):
        return "Mitochondrion/Plastid"
    if any(k in s for k in ("cell membrane", "plasma membrane", "membrane", "multi-pass", "single-pass")):
        return "Membrane/Cell membrane"
    if any(k in s for k in ("cytoplasm", "nucleus", "cytosol")):
        return "Cytoplasm/Nucleus"
    return "Other"


def _hydro_stats(seq: str) -> dict[str, float]:
    s = str(seq).upper()
    n = len(s)
    kd = np.array([KD.get(ch, 0.0) for ch in s], dtype=np.float64)
    w19 = _sliding_means(kd, min(19, n))
    kd19_max = float(np.max(w19))
    rel_pos_w19 = float(np.argmax(w19)) / max(1.0, float(n - min(19, n)))
    nt30_mean = float(kd[: min(30, n)].mean())
    nt35 = kd[: min(35, n)]
    nt35_hcore9 = float(np.max(_sliding_means(nt35, min(9, len(nt35)))))
    c10_30_mean = float(kd[min(9, n - 1) : min(30, n)].mean()) if n > 10 else nt30_mean
    # Mean KD in residues 1..50 vs rest
    nt50_mean = float(kd[: min(50, n)].mean())
    rest_mean = float(kd[min(50, n) :].mean()) if n > 50 else float(kd.mean())
    return {
        "kd19_max": kd19_max,
        "rel_pos_max_w19": rel_pos_w19,
        "nt30_mean_kd": nt30_mean,
        "nt35_max_hcore9": nt35_hcore9,
        "c10_30_mean_kd": c10_30_mean,
        "nt50_minus_rest_kd": nt50_mean - rest_mean,
    }


def _annotate_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy().reset_index(drop=True)
    out["dom"] = _tax_domain(out)
    tm_info = [_parse_tm_info(v) for v in out["Transmembrane"]]
    out["n_tm"] = [x[0] for x in tm_info]
    out["first_tm_start"] = [np.nan if x[1] is None else float(x[1]) for x in tm_info]
    out["tm_sa_note"] = [bool(x[2]) for x in tm_info]
    out["sp_len"] = [np.nan if _parse_sp_len(v) is None else float(_parse_sp_len(v)) for v in out["Signal peptide"]]
    out["is_type2_sa_proxy"] = ((out["n_tm"] >= 1) & (out["first_tm_start"] <= 50.0) & (out["sp_len"].isna())) | out["tm_sa_note"]
    out["is_multi_pass"] = out["n_tm"] >= 2
    out["is_single_pass"] = out["n_tm"] == 1
    out["loc_bucket"] = [_loc_bucket(v) for v in out["cc_subcellular_location"]]
    hrows = [_hydro_stats(s) for s in out["sequence"]]
    for k in hrows[0].keys():
        out[k] = [r[k] for r in hrows]
    return out


def _fisher_row(cohort: str, feature: str, fp_mask: np.ndarray, feat_mask: np.ndarray) -> dict:
    a = int(np.sum(fp_mask & feat_mask))
    b = int(np.sum(fp_mask & ~feat_mask))
    c = int(np.sum(~fp_mask & feat_mask))
    d = int(np.sum(~fp_mask & ~feat_mask))
    or_val, p_val = fisher_exact([[a, b], [c, d]])
    return {
        "cohort": cohort,
        "feature": feature,
        "test": "Fisher_exact",
        "n_err": int(fp_mask.sum()),
        "n_ok": int((~fp_mask).sum()),
        "err_stat": round(100.0 * a / max(1, a + b), 2),
        "ok_stat": round(100.0 * c / max(1, c + d), 2),
        "effect": round(float(or_val), 4) if np.isfinite(or_val) else np.nan,
        "effect_unit": "odds_ratio",
        "p_value": float(p_val),
        "note": f"err={a}/{a+b}, ok={c}/{c+d}",
    }


def _mwu_row(cohort: str, feature: str, err_mask: np.ndarray, vals: np.ndarray) -> dict:
    v1 = vals[err_mask]
    v0 = vals[~err_mask]
    v1 = v1[np.isfinite(v1)]
    v0 = v0[np.isfinite(v0)]
    if len(v1) < 3 or len(v0) < 3:
        return {
            "cohort": cohort, "feature": feature, "test": "MannWhitneyU",
            "n_err": len(v1), "n_ok": len(v0),
            "err_stat": np.nan, "ok_stat": np.nan, "effect": np.nan,
            "effect_unit": "median_diff", "p_value": np.nan, "note": "insufficient",
        }
    u, p = mannwhitneyu(v1, v0, alternative="two-sided")
    return {
        "cohort": cohort,
        "feature": feature,
        "test": "MannWhitneyU",
        "n_err": int(len(v1)),
        "n_ok": int(len(v0)),
        "err_stat": round(float(np.median(v1)), 4),
        "ok_stat": round(float(np.median(v0)), 4),
        "effect": round(float(np.median(v1) - np.median(v0)), 4),
        "effect_unit": "median_diff",
        "p_value": float(p),
        "note": f"mean_err={float(np.mean(v1)):.3f}, mean_ok={float(np.mean(v0)):.3f}",
    }


def _analyze_cohort(cohort: str, df: pd.DataFrame, err_mask: np.ndarray, rows: list[dict]) -> None:
    for col in ("length", "kd19_max", "rel_pos_max_w19", "nt30_mean_kd", "nt35_max_hcore9", "nt50_minus_rest_kd"):
        rows.append(_mwu_row(cohort, col, err_mask, df[col].to_numpy(dtype=float)))
    if df["n_tm"].max() > 0:
        rows.append(_mwu_row(cohort, "n_tm", err_mask, df["n_tm"].to_numpy(dtype=float)))
        rows.append(_mwu_row(cohort, "first_tm_start", err_mask, df["first_tm_start"].to_numpy(dtype=float)))
        rows.append(_fisher_row(cohort, "is_type2_sa_proxy (TM<=50aa or note)", err_mask, df["is_type2_sa_proxy"].to_numpy(dtype=bool)))
        rows.append(_fisher_row(cohort, "tm_sa_note_explicit", err_mask, df["tm_sa_note"].to_numpy(dtype=bool)))
        rows.append(_fisher_row(cohort, "is_multi_pass (n_tm>=2)", err_mask, df["is_multi_pass"].to_numpy(dtype=bool)))
        rows.append(_fisher_row(cohort, "is_single_pass (n_tm==1)", err_mask, df["is_single_pass"].to_numpy(dtype=bool)))
    if df["sp_len"].notna().sum() >= 5:
        rows.append(_mwu_row(cohort, "sp_len", err_mask, df["sp_len"].to_numpy(dtype=float)))
    for dname in ("Eukaryota", "Bacteria", "Archaea"):
        rows.append(_fisher_row(cohort, f"domain=={dname}", err_mask, (df["dom"] == dname).to_numpy()))
    for lb in sorted(df["loc_bucket"].unique()):
        if (df["loc_bucket"] == lb).sum() >= 10:
            rows.append(_fisher_row(cohort, f"loc=={lb}", err_mask, (df["loc_bucket"] == lb).to_numpy()))


def _build_figure(b_only: pd.DataFrame, a_only: pd.DataFrame, ab: pd.DataFrame, enr: pd.DataFrame) -> None:
    plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.1), dpi=220)

    # Panel A: B_only (SP-only) Probe A FP vs TN -- kd19_max & nt35_max_hcore9
    ax = axes[0]
    fp_e = b_only["esm_A_fp"].to_numpy(dtype=bool)
    fp_t = b_only["t5_A_fp"].to_numpy(dtype=bool)
    ax.scatter(b_only.loc[~fp_e, "nt35_max_hcore9"], b_only.loc[~fp_e, "kd19_max"], s=14, alpha=0.45, color="#4c78a8", label=f"ESM-2 TN (n={(~fp_e).sum()})")
    ax.scatter(b_only.loc[fp_e, "nt35_max_hcore9"], b_only.loc[fp_e, "kd19_max"], s=16, alpha=0.60, color="#e45756", label=f"ESM-2 FP (n={fp_e.sum()}, {100*fp_e.mean():.1f}%)")
    ax.axhline(1.6, color="#888888", lw=0.8, ls="--", label="KD19 = 1.6")
    ax.set_xlabel("N-term 35-aa max 9-aa KD core (hcore9)")
    ax.set_ylabel("Full-sequence max 19-aa KD window")
    ax.set_title("A. B_only (SP-only): Probe A bleed")
    ax.legend(fontsize=7, frameon=True, loc="lower right")

    # Panel B: A_only (TM-only) Probe B FP vs TN -- first_tm_start
    ax = axes[1]
    fp_b = a_only["esm_B_fp"].to_numpy(dtype=bool)
    ft_fp = a_only.loc[fp_b, "first_tm_start"].dropna().to_numpy()
    ft_tn = a_only.loc[~fp_b, "first_tm_start"].dropna().to_numpy()
    bins = np.linspace(0, 350, 26)
    ax.hist(np.clip(ft_tn, 0, 350), bins=bins, density=True, alpha=0.50, color="#4c78a8", label=f"ESM-2 TN (med={np.median(ft_tn):.0f} aa)")
    ax.hist(np.clip(ft_fp, 0, 350), bins=bins, density=True, alpha=0.60, color="#f58518", label=f"ESM-2 FP (med={np.median(ft_fp):.0f} aa)")
    ax.axvline(50, color="#d62728", lw=1.0, ls="--", label="50 aa signal-anchor bar")
    ax.set_xlabel("First TM helix start position (aa, clipped 350)")
    ax.set_ylabel("Density")
    ax.set_title("B. A_only (TM-only): Probe B bleed & SA")
    ax.legend(fontsize=7, frameon=True, loc="upper right")

    # Panel C: AB FN rates stratified by topology & domain (ESM-2 Probe A & B)
    ax = axes[2]
    cats = [
        ("TM=1", ab["is_single_pass"]),
        ("TM≥2", ab["is_multi_pass"]),
        ("Euk.", ab["dom"] == "Eukaryota"),
        ("Bact.", ab["dom"] == "Bacteria"),
        ("Arch.", ab["dom"] == "Archaea"),
    ]
    labels = [c[0] for c in cats]
    fn_a = [100.0 * float(ab.loc[c[1], "esm_A_fn"].mean()) if c[1].sum() > 0 else 0.0 for c in cats]
    fn_b = [100.0 * float(ab.loc[c[1], "esm_B_fn"].mean()) if c[1].sum() > 0 else 0.0 for c in cats]
    ns = [int(c[1].sum()) for c in cats]
    x = np.arange(len(labels))
    w = 0.36
    ax.bar(x - w / 2, fn_a, width=w, color="#4c78a8", label="Probe A FN (TM)")
    ax.bar(x + w / 2, fn_b, width=w, color="#54a24b", label="Probe B FN (SP)")
    for i, (va, vb, n_i) in enumerate(zip(fn_a, fn_b, ns)):
        ax.text(i, max(va, vb) + 0.8, f"n={n_i}", ha="center", va="bottom", fontsize=6.5, color="#444444")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("False-negative rate on test_AB (%)")
    ax.set_title("C. test_AB FN rate by topology & domain")
    ax.legend(fontsize=7, frameon=True, loc="upper right")
    ax.set_ylim(0, max(max(fn_a), max(fn_b), 10.0) * 1.28)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_error_cases.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig_error_cases.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dev_df, te_df, splits = _load_all_splits()
    va_set = set(splits["splits"]["main"]["val_holdout"])
    ab_accs = set(splits["test_AB"]["AB"])

    esm_dev_h5, esm_te_h5, _, _ = _main_h5_paths()
    p_esm = joblib.load(S5_PROBES)
    p_t5 = joblib.load(S9_PROBES)

    def _score(df: pd.DataFrame, is_test: bool) -> pd.DataFrame:
        out = _annotate_df(df)
        accs = out["accession"].tolist()
        Xe = load_h5_aligned(esm_te_h5 if is_test else esm_dev_h5, accs, 8)
        Xt = load_h5_aligned(T5_TEST_H5 if is_test else T5_DEV_H5, accs, 6)
        out["esm_A_prob"] = p_esm["A"]["pipe"].predict_proba(Xe)[:, 1]
        out["esm_B_prob"] = p_esm["B"]["pipe"].predict_proba(Xe)[:, 1]
        out["t5_A_prob"] = p_t5["A"]["pipe"].predict_proba(Xt)[:, 1]
        out["t5_B_prob"] = p_t5["B"]["pipe"].predict_proba(Xt)[:, 1]
        thr_eA = float(p_esm["A"]["threshold"])
        thr_eB = float(p_esm["B"]["threshold"])
        thr_tA = float(p_t5["A"]["threshold"])
        thr_tB = float(p_t5["B"]["threshold"])
        out["esm_A_pred"] = out["esm_A_prob"] >= thr_eA
        out["esm_B_pred"] = out["esm_B_prob"] >= thr_eB
        out["t5_A_pred"] = out["t5_A_prob"] >= thr_tA
        out["t5_B_pred"] = out["t5_B_prob"] >= thr_tB
        return out

    b_only = _score(dev_df[(dev_df["accession"].isin(va_set)) & (dev_df["group"] == "B_only")], is_test=False)
    a_only = _score(dev_df[(dev_df["accession"].isin(va_set)) & (dev_df["group"] == "A_only")], is_test=False)
    ab = _score(te_df[te_df["accession"].isin(ab_accs)], is_test=True)

    b_only["esm_A_fp"] = b_only["esm_A_pred"]
    b_only["t5_A_fp"] = b_only["t5_A_pred"]
    a_only["esm_B_fp"] = a_only["esm_B_pred"]
    a_only["t5_B_fp"] = a_only["t5_B_pred"]
    ab["esm_A_fn"] = ~ab["esm_A_pred"]
    ab["esm_B_fn"] = ~ab["esm_B_pred"]
    ab["t5_A_fn"] = ~ab["t5_A_pred"]
    ab["t5_B_fn"] = ~ab["t5_B_pred"]

    enr_rows: list[dict] = []
    _analyze_cohort("B_only_ProbeA_FP_ESM2", b_only, b_only["esm_A_fp"].to_numpy(dtype=bool), enr_rows)
    _analyze_cohort("B_only_ProbeA_FP_ProtT5", b_only, b_only["t5_A_fp"].to_numpy(dtype=bool), enr_rows)
    _analyze_cohort("A_only_ProbeB_FP_ESM2", a_only, a_only["esm_B_fp"].to_numpy(dtype=bool), enr_rows)
    _analyze_cohort("A_only_ProbeB_FP_ProtT5", a_only, a_only["t5_B_fp"].to_numpy(dtype=bool), enr_rows)
    _analyze_cohort("AB_ProbeA_FN_ESM2", ab, ab["esm_A_fn"].to_numpy(dtype=bool), enr_rows)
    _analyze_cohort("AB_ProbeB_FN_ESM2", ab, ab["esm_B_fn"].to_numpy(dtype=bool), enr_rows)
    _analyze_cohort("AB_ProbeA_FN_ProtT5", ab, ab["t5_A_fn"].to_numpy(dtype=bool), enr_rows)
    _analyze_cohort("AB_ProbeB_FN_ProtT5", ab, ab["t5_B_fn"].to_numpy(dtype=bool), enr_rows)

    enr_df = pd.DataFrame(enr_rows)
    enr_df.to_csv(OUT_DIR / "enrichment.csv", index=False)

    # Pick 8 diverse illustrative biological cases
    case_rows = []

    def _add_cases(label: str, sub: pd.DataFrame, sort_col: str, asc: bool, k: int) -> None:
        picked = sub.sort_values(sort_col, ascending=asc).head(k)
        for _, r in picked.iterrows():
            case_rows.append({
                "case_category": label,
                "accession": r["accession"],
                "id": r["id"],
                "group": r["group"],
                "tax_domain": r["dom"],
                "length": int(r["length"]),
                "n_tm": int(r["n_tm"]),
                "first_tm_start": "" if pd.isna(r["first_tm_start"]) else int(r["first_tm_start"]),
                "is_type2_sa_proxy": bool(r["is_type2_sa_proxy"]),
                "sp_len": "" if pd.isna(r["sp_len"]) else int(r["sp_len"]),
                "kd19_max": round(float(r["kd19_max"]), 3),
                "nt35_max_hcore9": round(float(r["nt35_max_hcore9"]), 3),
                "esm_A_prob": round(float(r["esm_A_prob"]), 4),
                "esm_B_prob": round(float(r["esm_B_prob"]), 4),
                "t5_A_prob": round(float(r["t5_A_prob"]), 4),
                "t5_B_prob": round(float(r["t5_B_prob"]), 4),
                "loc_bucket": r["loc_bucket"],
            })

    _add_cases("B_only_ProbeA_FP_extreme_both", b_only[b_only["esm_A_fp"] & b_only["t5_A_fp"]], "esm_A_prob", False, 2)
    _add_cases("A_only_ProbeB_FP_signal_anchor", a_only[a_only["esm_B_fp"] & a_only["is_type2_sa_proxy"]], "esm_B_prob", False, 2)
    _add_cases("AB_ProbeA_FN_missed_TM", ab[ab["esm_A_fn"]], "esm_A_prob", True, 2)
    _add_cases("AB_ProbeB_FN_missed_SP", ab[ab["esm_B_fn"]], "esm_B_prob", True, 2)
    cases_df = pd.DataFrame(case_rows)
    cases_df.to_csv(OUT_DIR / "top_cases.csv", index=False)

    _build_figure(b_only, a_only, ab, enr_df)

    summary = {
        "analysis": "post_hoc_biological_error_analysis",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "error_rates": {
            "B_only_ProbeA_FP_ESM2_pct": round(100.0 * float(b_only["esm_A_fp"].mean()), 2),
            "B_only_ProbeA_FP_ProtT5_pct": round(100.0 * float(b_only["t5_A_fp"].mean()), 2),
            "A_only_ProbeB_FP_ESM2_pct": round(100.0 * float(a_only["esm_B_fp"].mean()), 2),
            "A_only_ProbeB_FP_ProtT5_pct": round(100.0 * float(a_only["t5_B_fp"].mean()), 2),
            "AB_ProbeA_FN_ESM2_pct": round(100.0 * float(ab["esm_A_fn"].mean()), 2),
            "AB_ProbeB_FN_ESM2_pct": round(100.0 * float(ab["esm_B_fn"].mean()), 2),
            "AB_ProbeA_FN_ProtT5_pct": round(100.0 * float(ab["t5_A_fn"].mean()), 2),
            "AB_ProbeB_FN_ProtT5_pct": round(100.0 * float(ab["t5_B_fn"].mean()), 2),
        },
        "n_cohorts": {"B_only_val": int(len(b_only)), "A_only_val": int(len(a_only)), "test_AB": int(len(ab))},
        "top_cases_count": int(len(cases_df)),
        "note": "Post-hoc exploratory biological failure-mode analysis; p-values unadjusted for multiplicity.",
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("[OK] Task 2 error analysis complete:", json.dumps(summary["error_rates"], indent=2))
    print(enr_df[enr_df["p_value"] < 0.01][["cohort", "feature", "err_stat", "ok_stat", "effect", "p_value"]].head(20).to_string(index=False))


if __name__ == "__main__":
    main()
