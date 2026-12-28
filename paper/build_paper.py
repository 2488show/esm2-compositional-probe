"""Programmatically generate the thesis-driven 8-10 page main manuscript (MD, LaTeX, DOCX)
and companion Supplementary Information (MD, LaTeX).

Every experimental number is loaded directly from project CSV/JSON outputs and saved to
paper/injected_metrics.json for auditability -- zero hand-entered metrics.

Outputs:
  - paper/manuscript.md, paper/main.tex, paper/manuscript.docx  (main paper, 2 tables [Tables 1-2], 4 figs [Figs. 1-4])
  - paper/supplementary.md, paper/supplementary.tex             (SI: Notes S1-S6, Figs S1-S4, Tables S1-S19)
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PAPER_DIR = Path(__file__).resolve().parent
FINAL_DIR = ROOT / "results" / "final" / "run_20261223_104715"
S5_DIR = ROOT / "results" / "stage5_probes"
S55_DIR = ROOT / "results" / "stage5_5_surgery"
S7_DIR = ROOT / "results" / "stage7_robustness"
S8_DIR = ROOT / "results" / "stage8_revision"
EXT_DIR = ROOT / "results" / "extension"
EXT_GRAD_DIR = EXT_DIR / "gradient"
EXT_ERAS_DIR = EXT_DIR / "erasure"
S9_DIR = ROOT / "results" / "stage9_t5"
S10_CNN_DIR = ROOT / "results" / "stage10_small_cnn"
S10_ANKH_DIR = ROOT / "results" / "stage10_ankh"
S10_RES_DIR = ROOT / "results" / "stage10_residue_vs_mean"
S10_XER_DIR = ROOT / "results" / "stage10_cross_erasure"
S10_ERR_DIR = ROOT / "results" / "stage10_error_analysis"
S11_DIR = ROOT / "results" / "stage11_indep_labels"
DATA_DIR = ROOT / "data"


def f5(x: float) -> str:
    return f"{float(x):.5f}"


def f4(x: float) -> str:
    return f"{float(x):.4f}"


def f3(x: float) -> str:
    return f"{float(x):.3f}"


def f2(x: float) -> str:
    return f"{float(x):.2f}"


def f_holm(x: float) -> str:
    """Exact frozen Holm decimal (0.0 denotes 0/2000 tail exceedances)."""
    v = float(x)
    return "0.0" if v == 0.0 else f"{v:.3f}"


def fmt_sci_p(val: float, mode: str) -> str:
    """Uniform scientific notation for p-values in Markdown or LaTeX math mode."""
    v = float(val)
    if v <= 0.0:
        return "0" if mode == "md" else "$0$"
    exp = int(np.floor(np.log10(v)))
    mant = v / (10.0 ** exp)
    if mant >= 9.995:
        mant /= 10.0
        exp += 1
    if mode == "md":
        sup_map = {
            "-": "⁻", "0": "⁰", "1": "¹", "2": "²", "3": "³",
            "4": "⁴", "5": "⁵", "6": "⁶", "7": "⁷", "8": "⁸", "9": "⁹",
        }
        sup = "".join(sup_map[ch] for ch in str(exp))
        return f"{mant:.2f} × 10{sup}"
    return f"${mant:.2f}\\times 10^{{{exp}}}$"


def sf4(x: float) -> str:
    return f"{float(x):+.4f}"


def sf5(x: float) -> str:
    return f"{float(x):+.5f}"


def pct2(x: float) -> str:
    return f"{float(x) * 100:.2f}%"


def pct1(x: float) -> str:
    return f"{float(x) * 100:.1f}%"


def _to_ascii_tex(s: str) -> str:
    repl = [
        ("′", "'"),
        ("[待作者补数据", "[AUTHOR DATA PENDING"),
        ("[待作者确认", "[AUTHOR CONFIRMATION PENDING"),
        ("≥", "$\\ge$"),
        ("≤", "$\\le$"),
        ("×", "$\\times$"),
        ("Δ", "$\\Delta$"),
        ("±", "$\\pm$"),
        ("−", "$-$"),
        ("→", "$\\to$"),
        ("↔", "$\\leftrightarrow$"),
        ("·", "$\\cdot$"),
        ("∈", "$\\in$"),
        ("∩", "$\\cap$"),
        ("∪", "$\\cup$"),
        ("∅", "$\\emptyset$"),
        ("≈", "$\\approx$"),
        ("≠", "$\\neq$"),
        ("⇔", "$\\Leftrightarrow$"),
        ("†", "$^\\dagger$"),
        ("ρ", "$\\rho$"),
        ("α", "$\\alpha$"),
        ("δ", "$\\delta$"),
        ("σ", "$\\sigma$"),
        ("Σ", "$\\Sigma$"),
        ("²⁺", "$^{2+}$"),
        ("²", "$^2$"),
        ("⁺", "$^+$"),
        ("μ", "$\\mu$"),
        ("—", "---"),
        ("–", "--"),
        ("’", "'"),
        ("‘", "\\textquoteleft{}"),
        ("“", "\\textquotedblleft{}"),
        ("”", "\\textquotedblright{}"),
        ("ä", '\\"a'),
        ("ö", '\\"o'),
        ("ü", '\\"u'),
        ("é", "\\'e"),
        ("í", "\\'i"),
        ("§", "Section~"),
    ]
    out = s
    for a, b in repl:
        out = out.replace(a, b)
    return out


def _tex_escape_text(s: str) -> str:
    # Pair straight double quotes into LaTeX curly quotes without ASCII backticks
    out = (
        s.replace("\\", "\\textbackslash{}")
        .replace("{", "\\{")
        .replace("}", "\\}")
        .replace("_", "\\_")
        .replace("%", "\\%")
        .replace("&", "\\&")
        .replace("#", "\\#")
    )
    out = re.sub(r'"([^"]+)"', r"\\textquotedblleft{}\1\\textquotedblright{}", out)
    out = out.replace('"', "\\textquotedblright{}")
    out = re.sub(r"~(?=\d)", "≈", out)
    out = out.replace("~", "\\textasciitilde{}")
    return _to_ascii_tex(out)


def load_all_metrics() -> dict:
    fm = pd.read_csv(FINAL_DIR / "final_metrics.csv")
    fs = pd.read_csv(FINAL_DIR / "final_seeds.csv")
    ab_sum = json.loads((FINAL_DIR / "ab_predictions_summary.json").read_text(encoding="utf-8"))
    frun = json.loads((FINAL_DIR / "run_record.json").read_text(encoding="utf-8"))

    ls5 = pd.read_csv(S5_DIR / "layer_scan.csv")
    b5 = pd.read_csv(S5_DIR / "baselines.csv")
    pt = pd.read_csv(S5_DIR / "probes_train.csv")
    s5run = json.loads((S5_DIR / "run_record.json").read_text(encoding="utf-8"))
    sel = pd.read_csv(S5_DIR / "selectivity.csv")
    perm = pd.read_csv(S5_DIR / "permutation.csv")

    surg = pd.read_csv(S55_DIR / "surgery.csv")
    surg_prep = json.loads((S55_DIR / "surgery_prep_stats.json").read_text(encoding="utf-8"))
    surg_run = json.loads((S55_DIR / "run_record.json").read_text(encoding="utf-8"))

    fpairs = pd.read_csv(ROOT / "results" / "feature_pairs.csv")
    fstats = pd.read_csv(DATA_DIR / "filter_stats.csv")

    ms = pd.read_csv(S7_DIR / "model_sizes.csv")
    lp = pd.read_csv(S7_DIR / "layer_profile_650M.csv")
    pl = pd.read_csv(S7_DIR / "poolings.csv")
    mlp = pd.read_csv(S7_DIR / "nonlinear_mlp.csv")
    nn_strat = pd.read_csv(S7_DIR / "nn_identity_stratified.csv")
    temp = pd.read_csv(S7_DIR / "uniref_temporal_check.csv")
    sp_cmp = pd.read_csv(S7_DIR / "split_comparison.csv")
    ep = pd.read_csv(S7_DIR / "extra_feature_pairs.csv")
    epb = pd.read_csv(S7_DIR / "extra_feature_pairs_baselines.csv")
    s7b_rec = json.loads((S7_DIR / "run_record_7b.json").read_text(encoding="utf-8"))
    s7b_sel = json.loads((S7_DIR / "stage7b_selected_layers.json").read_text(encoding="utf-8"))
    parity_ms = json.loads((S7_DIR / "cross_machine_parity_modelscope.json").read_text(encoding="utf-8"))
    s7b_pairs = json.loads((DATA_DIR / "stage7b_pairs.json").read_text(encoding="utf-8"))

    b8_hydro = pd.read_csv(S8_DIR / "b8_hydro_window.csv")
    eco_audit = json.loads((S8_DIR / "eco_evidence_audit.json").read_text(encoding="utf-8"))
    eco_strat = pd.read_csv(S8_DIR / "eco_stratified_auroc.csv")
    ab_rem_meta = json.loads((S8_DIR / "ab_rematched_confounders.json").read_text(encoding="utf-8"))
    ab_rem = pd.read_csv(S8_DIR / "ab_rematched_confounders.csv")
    nn_s75_meta = json.loads((S8_DIR / "nn_s75_audit.json").read_text(encoding="utf-8"))
    nn_s75 = pd.read_csv(S8_DIR / "nn_s75_stratified.csv")
    extra_diag = json.loads((S8_DIR / "extra_diagnostics.json").read_text(encoding="utf-8"))
    s7b_b8_eco = pd.read_csv(S8_DIR / "s7b_b8_and_eco.csv")
    s7b_eco_meta = json.loads((S8_DIR / "s7b_eco_audit.json").read_text(encoding="utf-8"))
    w2_csv = pd.read_csv(S8_DIR / "wave2_surgery_controls.csv")
    w2_meta = json.loads((S8_DIR / "wave2_surgery_controls.json").read_text(encoding="utf-8"))

    w5s_csv = pd.read_csv(S8_DIR / "wave5_specificity.csv")
    w5s_meta = json.loads((S8_DIR / "wave5_specificity.json").read_text(encoding="utf-8"))
    w5a_csv = pd.read_csv(S8_DIR / "wave5_ab_ablation.csv")
    w5a_meta = json.loads((S8_DIR / "wave5_ab_ablation.json").read_text(encoding="utf-8"))
    w5p_csv = pd.read_csv(S8_DIR / "wave5_polish.csv")
    w5p_meta = json.loads((S8_DIR / "wave5_polish.json").read_text(encoding="utf-8"))

    # OSF-registered extension (Steps 1, 3, 4)
    ext_eco = pd.read_csv(EXT_DIR / "eco_audit.csv")
    ext_clu = pd.read_csv(EXT_DIR / "cluster_counts.csv")
    ext_s1 = json.loads((EXT_DIR / "step1_report.json").read_text(encoding="utf-8"))

    grad_prim = pd.read_csv(EXT_GRAD_DIR / "gradient_primary_summary.csv")
    grad_bleed = pd.read_csv(EXT_GRAD_DIR / "gradient_bleed_and_conditional.csv")
    grad_ctrl = pd.read_csv(EXT_GRAD_DIR / "gradient_controls_and_sensitivity.csv")
    grad_rep = json.loads((EXT_GRAD_DIR / "gradient_report.json").read_text(encoding="utf-8"))

    eras_sum = pd.read_csv(EXT_ERAS_DIR / "erasure_summary.csv")
    eras_dose = pd.read_csv(EXT_ERAS_DIR / "erasure_dose_response.csv")
    eras_rand = pd.read_csv(EXT_ERAS_DIR / "erasure_random_controls.csv")
    eras_rep = json.loads((EXT_ERAS_DIR / "erasure_report.json").read_text(encoding="utf-8"))
    gate42 = json.loads((EXT_ERAS_DIR / "direction_validation_gate42.json").read_text(encoding="utf-8"))

    # Stage 9 ProtT5-XL replication
    s9_scan = pd.read_csv(S9_DIR / "layer_scan.csv")
    s9_frozen = json.loads((S9_DIR / "frozen_layers.json").read_text(encoding="utf-8"))
    s9_e12 = pd.read_csv(S9_DIR / "e1_e2_opposing.csv")
    s9_e3 = pd.read_csv(S9_DIR / "e3_continuity_and_bleed.csv")
    s9_e4 = pd.read_csv(S9_DIR / "e4_ab_excision.csv")
    s9_seeds = pd.read_csv(S9_DIR / "five_seed_stability.csv")
    s9_esm_a = pd.read_csv(S9_DIR / "esm2_alpha_grid_sensitivity.csv")
    s9_rec = json.loads((S9_DIR / "run_record.json").read_text(encoding="utf-8"))

    # Stage 10 multi-family & mechanistic extensions
    cnn_rec = json.loads((S10_CNN_DIR / "run_record.json").read_text(encoding="utf-8"))
    cnn_e12 = pd.read_csv(S10_CNN_DIR / "e1_e2_vs_models.csv")
    cnn_e3 = pd.read_csv(S10_CNN_DIR / "e3_and_bleed.csv")
    cnn_e4 = pd.read_csv(S10_CNN_DIR / "e4_ab_excision.csv")
    cnn_seeds = pd.read_csv(S10_CNN_DIR / "five_seed.csv")

    ankh_rec = json.loads((S10_ANKH_DIR / "run_record.json").read_text(encoding="utf-8"))
    ankh_scan = pd.read_csv(S10_ANKH_DIR / "layer_scan.csv")
    ankh_frozen = json.loads((S10_ANKH_DIR / "frozen_layers.json").read_text(encoding="utf-8"))
    ankh_e12 = pd.read_csv(S10_ANKH_DIR / "e1_e2_opposing.csv")
    ankh_e3 = pd.read_csv(S10_ANKH_DIR / "e3_continuity_and_bleed.csv")
    ankh_e4 = pd.read_csv(S10_ANKH_DIR / "e4_ab_excision.csv")
    ankh_seeds = pd.read_csv(S10_ANKH_DIR / "five_seed_stability.csv")

    res_rec = json.loads((S10_RES_DIR / "run_record.json").read_text(encoding="utf-8"))
    res_cmp = pd.read_csv(S10_RES_DIR / "comparison.csv")

    xer_rec = json.loads((S10_XER_DIR / "run_record.json").read_text(encoding="utf-8"))
    xer_csv = pd.read_csv(S10_XER_DIR / "cross_erasure.csv")

    err_sum = json.loads((S10_ERR_DIR / "summary.json").read_text(encoding="utf-8"))
    err_enr = pd.read_csv(S10_ERR_DIR / "enrichment.csv")
    err_cases = pd.read_csv(S10_ERR_DIR / "top_cases.csv")

    # Stage 11 OSF v2 Track B independent structural & experimental labels + TOST
    s11_rec = json.loads((S11_DIR / "run_record.json").read_text(encoding="utf-8"))
    s11_man = json.loads((S11_DIR / "cohort_manifest.json").read_text(encoding="utf-8"))
    s11_pow = pd.read_csv(S11_DIR / "cohort_power_summary.csv")
    s11_p1 = pd.read_csv(S11_DIR / "p1_opposing.csv")
    s11_p2 = pd.read_csv(S11_DIR / "p2_background_tost.csv")
    s11_p3 = pd.read_csv(S11_DIR / "p3_bleed.csv")
    s11_p4 = pd.read_csv(S11_DIR / "p4_struct_vs_pred.csv")

    perm_summary = {}
    for p, g in perm.groupby("probe"):
        v = g["auroc"].to_numpy(dtype=float)
        perm_summary[p] = {
            "n": int(len(v)),
            "mean": round(float(v.mean()), 4),
            "std": round(float(v.std(ddof=1)), 4),
            "ci_low": round(float(np.percentile(v, 2.5)), 4),
            "ci_high": round(float(np.percentile(v, 97.5)), 4),
            "max": round(float(v.max()), 4),
        }

    seed_summary = {}
    for (p, mm), g in fs.groupby(["probe", "model"]):
        v = g["auroc"].to_numpy(dtype=float)
        entry = {
            "mean": round(float(v.mean()), 4),
            "std": round(float(v.std(ddof=1)), 4),
            "values": [round(float(x), 4) for x in v],
        }
        if "tpr_1fpr" in g.columns:
            tv = g["tpr_1fpr"].to_numpy(dtype=float)
            entry["tpr_mean"] = round(float(tv.mean()), 4)
            entry["tpr_std"] = round(float(tv.std(ddof=1)), 4)
            entry["tpr_min"] = round(float(tv.min()), 4)
            entry["tpr_max"] = round(float(tv.max()), 4)
        seed_summary[f"{p}_{mm}"] = entry

    def row_dict(df: pd.DataFrame, **cond) -> dict:
        sub = df.copy()
        for k, v in cond.items():
            sub = sub[sub[k] == v]
        assert len(sub) == 1, f"Expected 1 row for {cond}, got {len(sub)}"
        return {k: (v.item() if hasattr(v, "item") else v) for k, v in sub.iloc[0].to_dict().items()}

    m = {
        "final_run": frun,
        "s5_run": s5run,
        "s5_baselines": b5.to_dict(orient="records"),
        "ab_sum": ab_sum,
        "perm_summary": perm_summary,
        "seed_summary": seed_summary,
        "parity_ms": parity_ms,
        "s7b_rec": s7b_rec,
        "s7b_sel": s7b_sel,
        "s7b_pairs_meta": {
            k: {
                "cooccurrence_or": v["cooccurrence_or"],
                "max_abs_smd_before": v.get("max_abs_smd_before"),
                "max_abs_smd_after": v["max_abs_smd_after"],
            }
            for k, v in s7b_pairs["pairs"].items()
        },
        "filter_stats": fstats.to_dict(orient="records"),
        "feature_pairs": fpairs.to_dict(orient="records"),
        "layer_scan_s5": ls5.to_dict(orient="records"),
        "probes_train": pt.to_dict(orient="records"),
        "selectivity": {x["probe"]: x for x in sel.to_dict(orient="records")},
        "surgery": surg.to_dict(orient="records"),
        "surgery_prep": surg_prep,
        "surgery_run": surg_run,
        "final_metrics": fm.to_dict(orient="records"),
        "final_seeds": fs.to_dict(orient="records"),
        "model_sizes": ms.to_dict(orient="records"),
        "layer_profile": lp.to_dict(orient="records"),
        "poolings": pl.to_dict(orient="records"),
        "mlp": mlp.to_dict(orient="records"),
        "nn_strat": nn_strat.to_dict(orient="records"),
        "temporal": temp.to_dict(orient="records"),
        "split_cmp": sp_cmp.to_dict(orient="records"),
        "extra_pairs": ep.to_dict(orient="records"),
        "extra_pairs_base": epb.to_dict(orient="records"),
        "b8_hydro": b8_hydro.to_dict(orient="records"),
        "eco_audit": eco_audit,
        "eco_strat": eco_strat.to_dict(orient="records"),
        "ab_rematched": {"meta": ab_rem_meta, "rows": ab_rem.to_dict(orient="records")},
        "nn_s75": {"meta": nn_s75_meta, "rows": nn_s75.to_dict(orient="records")},
        "extra_diag": extra_diag,
        "s7b_b8_eco": {"meta": s7b_eco_meta, "rows": s7b_b8_eco.to_dict(orient="records")},
        "wave2_surgery": {"meta": w2_meta, "rows": w2_csv.to_dict(orient="records")},
        "wave5_specificity": {"meta": w5s_meta, "rows": w5s_csv.to_dict(orient="records")},
        "wave5_ab_ablation": {"meta": w5a_meta, "rows": w5a_csv.to_dict(orient="records")},
        "wave5_polish": {"meta": w5p_meta, "rows": w5p_csv.to_dict(orient="records")},
        "ext_step1": {
            "eco_audit": ext_eco.to_dict(orient="records"),
            "cluster_counts": ext_clu.to_dict(orient="records"),
            "report": ext_s1,
        },
        "ext_gradient": {
            "primary_summary": grad_prim.to_dict(orient="records"),
            "bleed_and_conditional": grad_bleed.to_dict(orient="records"),
            "controls_and_sensitivity": grad_ctrl.to_dict(orient="records"),
            "report": grad_rep,
        },
        "ext_erasure": {
            "summary": eras_sum.to_dict(orient="records"),
            "dose_response": eras_dose.to_dict(orient="records"),
            "random_controls": eras_rand.to_dict(orient="records"),
            "report": eras_rep,
            "gate42": gate42,
        },
        "stage9_t5": {
            "layer_scan": s9_scan.to_dict(orient="records"),
            "frozen_layers": s9_frozen,
            "e1_e2": s9_e12.to_dict(orient="records"),
            "e3": s9_e3.to_dict(orient="records"),
            "e4": s9_e4.to_dict(orient="records"),
            "five_seed": s9_seeds.to_dict(orient="records"),
            "esm2_alpha_sens": s9_esm_a.to_dict(orient="records"),
            "run_record": s9_rec,
        },
        "stage10_small_cnn": {
            "run_record": cnn_rec,
            "e1_e2": cnn_e12.to_dict(orient="records"),
            "e3": cnn_e3.to_dict(orient="records"),
            "e4": cnn_e4.to_dict(orient="records"),
            "five_seed": cnn_seeds.to_dict(orient="records"),
        },
        "stage10_ankh": {
            "run_record": ankh_rec,
            "layer_scan": ankh_scan.to_dict(orient="records"),
            "frozen_layers": ankh_frozen,
            "e1_e2": ankh_e12.to_dict(orient="records"),
            "e3": ankh_e3.to_dict(orient="records"),
            "e4": ankh_e4.to_dict(orient="records"),
            "five_seed": ankh_seeds.to_dict(orient="records"),
        },
        "stage10_residue_vs_mean": {
            "run_record": res_rec,
            "comparison": res_cmp.to_dict(orient="records"),
        },
        "stage10_cross_erasure": {
            "run_record": xer_rec,
            "cross_erasure": xer_csv.to_dict(orient="records"),
        },
        "stage10_error_analysis": {
            "summary": err_sum,
            "enrichment": err_enr.to_dict(orient="records"),
            "top_cases": err_cases.to_dict(orient="records"),
        },
        "stage11_indep": {
            "run_record": s11_rec,
            "manifest": s11_man,
            "power": s11_pow.to_dict(orient="records"),
            "p1": s11_p1.to_dict(orient="records"),
            "p2": s11_p2.to_dict(orient="records"),
            "p3": s11_p3.to_dict(orient="records"),
            "p4": s11_p4.to_dict(orient="records"),
        },
        "_row": {
            "b5_A_main": row_dict(b5, probe="A", baseline="MAIN_esm2_650M"),
            "b5_B_main": row_dict(b5, probe="B", baseline="MAIN_esm2_650M"),
            "fm_A_main": row_dict(fm, probe="A", model="MAIN_esm2_650M"),
            "fm_B_main": row_dict(fm, probe="B", model="MAIN_esm2_650M"),
            "fm_A_b3": row_dict(fm, probe="A", model="B3_shuffle_esm2"),
            "fm_B_b3": row_dict(fm, probe="B", model="B3_shuffle_esm2"),
            "fm_A_b5": row_dict(fm, probe="A", model="B5_random_init_esm2"),
            "fm_B_b5": row_dict(fm, probe="B", model="B5_random_init_esm2"),
            "fm_A_b7": row_dict(fm, probe="A", model="B7_confounders"),
            "fm_B_b7": row_dict(fm, probe="B", model="B7_confounders"),
            "b8_A_val": row_dict(b8_hydro, probe="A", split="val_holdout"),
            "b8_B_val": row_dict(b8_hydro, probe="B", split="val_holdout"),
            "b8_A_test": row_dict(b8_hydro, probe="A", split="test_AB"),
            "b8_B_test": row_dict(b8_hydro, probe="B", split="test_AB"),
            "w5_bleed_A_m": row_dict(w5s_csv, comparison="bleed_other_vs_Nval", probe="A", model="MAIN_esm2_650M"),
            "w5_bleed_B_m": row_dict(w5s_csv, comparison="bleed_other_vs_Nval", probe="B", model="MAIN_esm2_650M"),
            "w5_bleed_A_b8": row_dict(w5s_csv, comparison="bleed_other_vs_Nval", probe="A", model="B8_hydro_window"),
            "w5_bleed_B_b8": row_dict(w5s_csv, comparison="bleed_other_vs_Nval", probe="B", model="B8_hydro_window"),
            "w5_ABo_u_A_m": row_dict(w5s_csv, comparison="AB_vs_other_unmatched", probe="A", model="MAIN_esm2_650M"),
            "w5_ABo_u_B_m": row_dict(w5s_csv, comparison="AB_vs_other_unmatched", probe="B", model="MAIN_esm2_650M"),
            "w5a_A_N_both_m": row_dict(w5a_csv, probe="A", model="MAIN_esm2_650M", neg_group="Neither_final_neg", arm="excise_BOTH_gs"),
            "w5a_B_N_both_m": row_dict(w5a_csv, probe="B", model="MAIN_esm2_650M", neg_group="Neither_final_neg", arm="excise_BOTH_gs"),
            "w5a_A_B_orig_m": row_dict(w5a_csv, probe="A", model="MAIN_esm2_650M", neg_group="B_only_val", arm="orig_AB"),
            "w5a_A_B_sp_m": row_dict(w5a_csv, probe="A", model="MAIN_esm2_650M", neg_group="B_only_val", arm="excise_SP_gs"),
            "w5a_A_B_tm_m": row_dict(w5a_csv, probe="A", model="MAIN_esm2_650M", neg_group="B_only_val", arm="excise_TM_gs"),
            "w5a_B_A_orig_m": row_dict(w5a_csv, probe="B", model="MAIN_esm2_650M", neg_group="A_only_val", arm="orig_AB"),
            "w5a_B_A_sp_m": row_dict(w5a_csv, probe="B", model="MAIN_esm2_650M", neg_group="A_only_val", arm="excise_SP_gs"),
            "w5a_B_A_tm_m": row_dict(w5a_csv, probe="B", model="MAIN_esm2_650M", neg_group="A_only_val", arm="excise_TM_gs"),
            "w5p_b2_A_N_both": row_dict(w5p_csv, test_type="B2_ab_ablation", probe="A", neg_group="Neither_final_neg", arm="excise_BOTH_gs"),
            "w5p_b2_B_N_both": row_dict(w5p_csv, test_type="B2_ab_ablation", probe="B", neg_group="Neither_final_neg", arm="excise_BOTH_gs"),
            "w5p_sym_A_both_m": row_dict(w5p_csv, test_type="symmetric_edited_vs_edited", probe="A", model="MAIN_esm2_650M", arm="excise_BOTH_gs"),
            "w5p_sym_A_both_b2": row_dict(w5p_csv, test_type="symmetric_edited_vs_edited", probe="A", model="B2_composition", arm="excise_BOTH_gs"),
            "w5p_sym_B_both_m": row_dict(w5p_csv, test_type="symmetric_edited_vs_edited", probe="B", model="MAIN_esm2_650M", arm="excise_BOTH_gs"),
            "w5p_sym_B_both_b2": row_dict(w5p_csv, test_type="symmetric_edited_vs_edited", probe="B", model="B2_composition", arm="excise_BOTH_gs"),
            "w5p_mat_A_ed_m": row_dict(w5p_csv, test_type="matched_excise_BOTH", probe="A", model="MAIN_esm2_650M", neg_group="Neither_edited_matched"),
            "w5p_mat_A_ed_b2": row_dict(w5p_csv, test_type="matched_excise_BOTH", probe="A", model="B2_composition", neg_group="Neither_edited_matched"),
            "w5p_mat_B_ed_m": row_dict(w5p_csv, test_type="matched_excise_BOTH", probe="B", model="MAIN_esm2_650M", neg_group="Neither_edited_matched"),
            "w5p_mat_B_ed_b2": row_dict(w5p_csv, test_type="matched_excise_BOTH", probe="B", model="B2_composition", neg_group="Neither_edited_matched"),
            "surg_A_v1": row_dict(surg, probe="A", test="V1_excision"),
            "surg_B_v1": row_dict(surg, probe="B", test="V1_excision"),
            "w2_A_sd": row_dict(w2_csv, control="A_v2_shuf_donor"),
            "sp_A_rand": row_dict(sp_cmp, probe="A", split_scheme="split_random_homolog"),
            "sp_B_rand": row_dict(sp_cmp, probe="B", split_scheme="split_random_homolog"),
            "mlp_B": row_dict(mlp, probe="B"),
            "lp_A_33": row_dict(lp, probe="A", layer=33),
            "pl_A_cls": row_dict(pl, probe="A", pooling="cls"),
            "pl_B_cls": row_dict(pl, probe="B", pooling="cls"),
            "ms_8M_A": row_dict(ms, model="8M", probe="A"),
            "ms_8M_B": row_dict(ms, model="8M", probe="B"),
            "ep_act_A": row_dict(ep, pair="ActSite_x_SP", probe="A"),
            "ep_dis_A": row_dict(ep, pair="Disulfid_x_TM", probe="A"),
            "ep_zn_A": row_dict(ep, pair="ZnBind_x_TM", probe="A"),
            "s7b_act_A": row_dict(s7b_b8_eco, pair="ActSite_x_SP", probe="A"),
            "s7b_dis_A": row_dict(s7b_b8_eco, pair="Disulfid_x_TM", probe="A"),
            "s7b_zn_A": row_dict(s7b_b8_eco, pair="ZnBind_x_TM", probe="A"),
            # Extension shortcut rows
            "gp_carb_A": row_dict(grad_prim, pair="CARBOHYD_Nlinked_x_SP", probe="A"),
            "gp_carb_B": row_dict(grad_prim, pair="CARBOHYD_Nlinked_x_SP", probe="B"),
            "gp_coil_A": row_dict(grad_prim, pair="COILED_x_TM", probe="A"),
            "gp_coil_B": row_dict(grad_prim, pair="COILED_x_TM", probe="B"),
            "gb_carb_A_raw": row_dict(grad_bleed, pair="CARBOHYD_Nlinked_x_SP", probe="A", test="raw_bleed_other_vs_Nval"),
            "gb_carb_A_cond": row_dict(grad_bleed, pair="CARBOHYD_Nlinked_x_SP", probe="A", test="conditional_bleed_match_sequon_density"),
            "gb_carb_A_opp": row_dict(grad_bleed, pair="CARBOHYD_Nlinked_x_SP", probe="A", test="opposing_AB_vs_other_opt50"),
            "gb_carb_B_raw": row_dict(grad_bleed, pair="CARBOHYD_Nlinked_x_SP", probe="B", test="raw_bleed_other_vs_Nval"),
            "gb_carb_B_cond": row_dict(grad_bleed, pair="CARBOHYD_Nlinked_x_SP", probe="B", test="conditional_bleed_match_hcore9"),
            "gb_carb_B_opp": row_dict(grad_bleed, pair="CARBOHYD_Nlinked_x_SP", probe="B", test="opposing_AB_vs_other_opt50"),
            "gb_coil_A_raw": row_dict(grad_bleed, pair="COILED_x_TM", probe="A", test="raw_bleed_other_vs_Nval"),
            "gb_coil_A_opp": row_dict(grad_bleed, pair="COILED_x_TM", probe="A", test="opposing_AB_vs_other_opt50"),
            "gb_coil_B_raw": row_dict(grad_bleed, pair="COILED_x_TM", probe="B", test="raw_bleed_other_vs_Nval"),
            "gb_coil_B_opp": row_dict(grad_bleed, pair="COILED_x_TM", probe="B", test="opposing_AB_vs_other_opt50"),
            "gc_carb_A_eco": row_dict(grad_ctrl, pair="CARBOHYD_Nlinked_x_SP", probe="A", control="ECO269_high_conf_directional_only"),
            "gc_carb_B_eco": row_dict(grad_ctrl, pair="CARBOHYD_Nlinked_x_SP", probe="B", control="ECO269_high_conf_directional_only"),
            "gc_carb_A_res": row_dict(grad_ctrl, pair="CARBOHYD_Nlinked_x_SP", probe="A", control="residue_level_L8_probe"),
            "gc_carb_B_res": row_dict(grad_ctrl, pair="CARBOHYD_Nlinked_x_SP", probe="B", control="residue_level_L8_probe"),
            "gc_carb_A_mdl": row_dict(grad_ctrl, pair="CARBOHYD_Nlinked_x_SP", probe="A", control="MDL_online_bits_vs_Context"),
            "gc_carb_B_mdl": row_dict(grad_ctrl, pair="CARBOHYD_Nlinked_x_SP", probe="B", control="MDL_online_bits_vs_Context"),
            "gc_coil_A_res": row_dict(grad_ctrl, pair="COILED_x_TM", probe="A", control="residue_level_L8_probe"),
            "gc_coil_B_res": row_dict(grad_ctrl, pair="COILED_x_TM", probe="B", control="residue_level_L8_probe"),
            "gc_coil_A_mdl": row_dict(grad_ctrl, pair="COILED_x_TM", probe="A", control="MDL_online_bits_vs_Context"),
            "gc_coil_B_mdl": row_dict(grad_ctrl, pair="COILED_x_TM", probe="B", control="MDL_online_bits_vs_Context"),
            "gc_coil_A_cv5": row_dict(grad_ctrl, pair="COILED_x_TM", probe="A", control="CV5_cluster_sensitivity_AB_vs_Neither"),
            "gc_coil_B_cv5": row_dict(grad_ctrl, pair="COILED_x_TM", probe="B", control="CV5_cluster_sensitivity_AB_vs_Neither"),
            "er_SP_leace": row_dict(eras_sum, feature="SP", condition="leace_a1.0"),
            "er_TM_leace": row_dict(eras_sum, feature="TM", condition="leace_a1.0"),
            "er_SP_rank1": row_dict(eras_sum, feature="SP", condition="rank1_a1.0"),
            "er_TM_rank1": row_dict(eras_sum, feature="TM", condition="rank1_a1.0"),
            "er_SP_a2": row_dict(eras_dose, feature="SP", method="leace", alpha=2.0),
            "er_TM_a2": row_dict(eras_dose, feature="TM", method="leace", alpha=2.0),
        },
    }

    def _sanitize_paths(obj):
        root_prefix = str(ROOT) + "/"
        if isinstance(obj, str):
            return obj.replace(root_prefix, "").replace(str(ROOT), ".")
        if isinstance(obj, list):
            return [_sanitize_paths(x) for x in obj]
        if isinstance(obj, dict):
            return {k: _sanitize_paths(v) for k, v in obj.items()}
        return obj

    (PAPER_DIR / "injected_metrics.json").write_text(
        json.dumps(_sanitize_paths(m), indent=2, default=str) + "\n", encoding="utf-8"
    )
    return m


def build_table_md_and_tex(
    headers: list[str],
    rows: list[list[str]],
    align: str,
    caption: str,
    tab_label: str,
    md_label: str,
    tight: bool = False,
    use_longtable: bool = False,
    use_tabularx: bool = False,
    col_spec: str | None = None,
    font_cmd: str = "\\footnotesize",
    tabcolsep_pt: float = 3.5,
    midrules_before: set[int] | None = None,
) -> tuple[str, str]:
    mid_set = midrules_before or set()

    def _md_escape_cell(val: object) -> str:
        return re.sub(r"(?<!\\)\|", r"\\|", str(val))

    md_lines = [
        f"**Table {md_label}.** {caption}",
        "",
        "| " + " | ".join(_md_escape_cell(h) for h in headers) + " |",
        "| " + " | ".join("---:" if a == "r" else (":---:" if a == "c" else "---") for a in align) + " |",
    ]
    for row in rows:
        md_lines.append("| " + " | ".join(_md_escape_cell(c) for c in row) + " |")
    md_block = "\n".join(md_lines)

    tex_rows = []
    for idx, row in enumerate(rows):
        if idx in mid_set:
            tex_rows.append("\\midrule")
        tex_rows.append(" & ".join(_tex_escape_text(c) for c in row) + " \\\\")
    tex_hdr = " & ".join(_tex_escape_text(h) for h in headers)
    if use_longtable:
        spec = col_spec or align
        tex_block = "\n".join([
            "\\begingroup",
            "\\scriptsize",
            "\\setlength{\\tabcolsep}{2.0pt}",
            f"\\begin{{longtable}}{{{spec}}}",
            f"\\caption{{{_tex_escape_text(caption)}}}\\label{{tab:{tab_label}}} \\\\",
            "\\toprule",
            tex_hdr + " \\\\",
            "\\midrule",
            "\\endfirsthead",
            f"\\multicolumn{{{len(headers)}}}{{l}}{{\\textit{{Table {md_label} (continued)}}}} \\\\",
            "\\toprule",
            tex_hdr + " \\\\",
            "\\midrule",
            "\\endhead",
            "\\midrule",
            f"\\multicolumn{{{len(headers)}}}{{r}}{{\\textit{{Continued on next page}}}} \\\\",
            "\\endfoot",
            "\\bottomrule",
            "\\endlastfoot",
            *tex_rows,
            "\\end{longtable}",
            "\\endgroup",
        ])
        return md_block, tex_block

    if use_tabularx:
        spec = col_spec or align
        tex_block = "\n".join([
            "\\begin{table}[htbp]",
            "\\centering",
            font_cmd,
            f"\\setlength{{\\tabcolsep}}{{{tabcolsep_pt}pt}}",
            f"\\caption{{{_tex_escape_text(caption)}}}",
            f"\\label{{tab:{tab_label}}}",
            f"\\begin{{tabularx}}{{\\textwidth}}{{{spec}}}",
            "\\toprule",
            tex_hdr + " \\\\",
            "\\midrule",
            *tex_rows,
            "\\bottomrule",
            "\\end{tabularx}",
            "\\end{table}",
        ])
        return md_block, tex_block

    pre_lines = ["\\begin{table}[htbp]", "\\centering"]
    if tight:
        pre_lines.append("\\small")
    tex_block = "\n".join([
        *pre_lines,
        f"\\caption{{{_tex_escape_text(caption)}}}",
        f"\\label{{tab:{tab_label}}}",
        "\\resizebox{\\textwidth}{!}{%",
        f"\\begin{{tabular}}{{{align}}}",
        "\\toprule",
        tex_hdr + " \\\\",
        "\\midrule",
        *tex_rows,
        "\\bottomrule",
        "\\end{tabular}%",
        "}",
        "\\end{table}",
    ])
    return md_block, tex_block


def _clean_prose_backticks(text: str) -> str:
    """Keep Markdown backticks ONLY for genuine code, CLI flags, URLs, file paths,
    repo IDs, and 32+ char hashes; strip backticks from plain numbers, stats,
    model names, and biological terms so both PDF and DOCX typeset cleanly."""
    keep_re = re.compile(
        r"^(?:https?://|--|data/|results/|biohub/|Rostlab/|ElnaggarLab/|taodor24/|"
        r"[0-9a-f]{32,}$)|"
        r"\.(?:py|tsv|csv|json|gz|md|txt|bib)(?::\d+)?\b|"
        r"\b(?:StandardScaler|LogisticRegression|StratifiedGroupKFold|class_weight|"
        r"Conv1d|T5Tokenizer|PreTrainedTokenizerFast|fit_leace_binary|load_h5_aligned|"
        r"make_length_features|exp\.run_probe|accession ==|delta_ci_low|low <= 0|"
        r"\[UZOB\]|</s>|<unk>|tokenizer\.json|sentencepiece==|protobuf==)\b"
    )

    def _repl(mobj: re.Match) -> str:
        inner = mobj.group(1)
        if keep_re.search(inner):
            return f"`{inner}`"
        return inner

    out_lines = []
    in_yaml = False
    for i, ln in enumerate(text.splitlines()):
        if i == 0 and ln.strip() == "---":
            in_yaml = True
            out_lines.append(ln)
            continue
        if in_yaml:
            out_lines.append(ln)
            if ln.strip() == "---":
                in_yaml = False
            continue
        # Preserve markdown table rows untouched
        if ln.lstrip().startswith("|"):
            out_lines.append(ln)
            continue
        out_lines.append(re.sub(r"`([^`]+)`", _repl, ln))
    return "\n".join(out_lines) + ("\n" if text.endswith("\n") else "")


def _md_to_tex(tex_raw: str) -> str:
    tex_lines_out = []
    in_table = False
    in_item = False
    in_enum = False
    for ln in tex_raw.splitlines():
        st = ln.strip()
        if st.startswith(("\\begin{table}", "\\begin{longtable}")):
            in_table = True
        if st.startswith(("\\end{table}", "\\end{longtable}")):
            in_table = False
            tex_lines_out.append(ln)
            continue
        if in_table or st.startswith((
            "\\begin{figure}", "\\includegraphics", "\\caption", "\\label",
            "\\documentclass", "\\usepackage", "\\title", "\\author", "\\date",
            "\\bibliography", "\\bibliographystyle", "\\section", "\\subsection",
            "\\maketitle", "\\begin{document}", "\\end{document}", "\\begin{abstract}",
            "\\end{abstract}", "\\end{figure}", "\\emergencystretch", "\\renewcommand",
            "\\setlength", "\\small", "\\normalsize", "{\\small", "}",
            "\\clearpage", "\\begingroup", "\\endgroup", "\\scriptsize", "\\footnotesize",
            "\\newcolumntype", "\\noindent", "\\definecolor", "\\hypersetup", "\\captionsetup",
        )):
            if st.startswith(("\\section", "\\subsection", "\\begin{table}", "\\begin{longtable}", "\\begingroup", "\\begin{figure}", "\\bibliography", "{\\small", "\\clearpage", "\\end{document}")):
                if in_item:
                    tex_lines_out.append("\\end{itemize}")
                    in_item = False
                if in_enum:
                    tex_lines_out.append("\\end{enumerate}")
                    in_enum = False
            tex_lines_out.append(ln)
            continue
        is_bullet = ln.startswith("- ")
        is_num = bool(re.match(r"^\d+\.\s+", ln))
        if is_bullet:
            ln = "\\item " + ln[2:]
        elif is_num:
            ln = "\\item " + re.sub(r"^\d+\.\s+", "", ln)
        code_spans: list[str] = []

        def _keep_code(mobj):
            inner = mobj.group(1)
            if inner.startswith(("http://", "https://")):
                code_spans.append(f"\\url{{{inner}}}")
            else:
                esc = (
                    inner.replace("{", "\\{")
                    .replace("}", "\\}")
                    .replace("%", "\\%")
                    .replace("&", "\\&")
                    .replace("#", "\\#")
                    .replace("--", "-{-}")
                    .replace("_", "\\_\\allowbreak{}")
                    .replace("/", "/\\allowbreak{}")
                    .replace(":", ":\\allowbreak{}")
                )
                # Only allow breaks after dots NOT between digits (never break 0.6690 or 7.629e-06!)
                esc = re.sub(r"(?<!\d)\.(?!\d)", lambda _: ".\\allowbreak{}", esc)
                if re.fullmatch(r"[0-9a-f]{32,}", inner):
                    esc = "\\allowbreak{}".join(inner[i:i + 8] for i in range(0, len(inner), 8))
                code_spans.append(f"\\texttt{{{_to_ascii_tex(esc)}}}")
            return f"@@CODE{len(code_spans) - 1}@@"

        ln = re.sub(r"`([^`]+)`", _keep_code, ln)
        # Protect α* before italic *...* matching
        ln = ln.replace("α*", "$\\alpha^*$")
        ln = re.sub(r"~(?=\d)", "≈", ln)
        ln = re.sub(r'"([^"]+)"', r"\\textquotedblleft{}\1\\textquotedblright{}", ln)
        ln = re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", ln)
        ln = re.sub(r"\*([^*]+)\*", r"\\textit{\1}", ln)
        ln = re.sub(r"(?<!\\)%", r"\\%", ln)
        ln = re.sub(r"(?<!\\)&", r"\\&", ln)
        ln = re.sub(r"(?<!\\)#", r"\\#", ln)
        math_spans: list[str] = []

        def _keep_math(mobj):
            math_spans.append(mobj.group(0))
            return f"@@MATH{len(math_spans) - 1}@@"

        ln = re.sub(r"\$[^$]+\$", _keep_math, ln)
        ln = re.sub(r"(?<!\\)_", lambda _: "\\_\\allowbreak{}", ln)
        # Escape bare numeric set braces like {0..2.0} or {0, 0.5, 1.0} without touching \textbf{245} or \citep{...2025}
        ln = re.sub(r"(?<!\\)\{([0-9][0-9.,\s]*(?:,|\.\.)[0-9.,\s]*)\}", lambda m: "\\{" + m.group(1) + "\\}", ln)
        ln = _to_ascii_tex(ln)
        for idx, val in enumerate(math_spans):
            ln = ln.replace(f"@@MATH{idx}@@", val)
        for idx, val in enumerate(code_spans):
            ln = ln.replace(f"@@CODE{idx}@@", val)
        if is_bullet:
            if in_enum:
                tex_lines_out.append("\\end{enumerate}")
                in_enum = False
            if not in_item:
                tex_lines_out.append("\\begin{itemize}")
                in_item = True
            tex_lines_out.append(ln)
        elif is_num:
            if in_item:
                tex_lines_out.append("\\end{itemize}")
                in_item = False
            if not in_enum:
                tex_lines_out.append("\\begin{enumerate}")
                in_enum = True
            tex_lines_out.append(ln)
        else:
            if in_item:
                tex_lines_out.append("\\end{itemize}")
                in_item = False
            if in_enum:
                tex_lines_out.append("\\end{enumerate}")
                in_enum = False
            tex_lines_out.append(ln)
    if in_item:
        tex_lines_out.append("\\end{itemize}")
    if in_enum:
        tex_lines_out.append("\\end{enumerate}")
    return "\n".join(tex_lines_out) + "\n"


def _parse_ctx_delta(tier_str: str) -> tuple[str, str]:
    m_c = re.search(r"ctx=([0-9.]+)", str(tier_str))
    m_d = re.search(r"Δ=([+-]?[0-9.]+)", str(tier_str))
    return (m_c.group(1) if m_c else "—", m_d.group(1) if m_d else "—")


def generate() -> None:
    m = load_all_metrics()
    ps = json.loads((ROOT / "results" / "revision_p1p2" / "presentation_stats.json").read_text(encoding="utf-8"))
    r = m["_row"]
    ab = m["ab_sum"]
    ed = m["extra_diag"]
    eco = m["eco_audit"]
    w2m = m["wave2_surgery"]["meta"]
    w5sm = m["wave5_specificity"]["meta"]
    w5pm = m["wave5_polish"]["meta"]
    opt_m = w5pm["optimal_1d_caliper_matching"]
    g20 = w5pm["greedy_20_order_stability"]
    art_map = {(a["probe"], a["model"], a["arm"]): a for a in w5pm["artifact_checks"]}
    g42 = m["ext_erasure"]["gate42"]
    ext_s1 = m["ext_step1"]["report"]

    pA, pB = r["fm_A_main"], r["fm_B_main"]
    pA_b3, pB_b3 = r["fm_A_b3"], r["fm_B_b3"]
    pA_b5, pB_b5 = r["fm_A_b5"], r["fm_B_b5"]
    pA_b7, pB_b7 = r["fm_A_b7"], r["fm_B_b7"]
    r_b7_noloc = next(x for x in m["final_metrics"] if x["probe"] == "A" and x["model"] == "B7_no_loc_confounders")
    b8Av, b8Bv = r["b8_A_val"], r["b8_B_val"]
    b8At, b8Bt = r["b8_A_test"], r["b8_B_test"]
    sA_v1, sB_v1 = r["surg_A_v1"], r["surg_B_v1"]

    om_nte = opt_m["AB_vs_Nte"]
    om_bv = opt_m["AB_vs_B_val"]
    om_av = opt_m["AB_vs_A_val"]
    gap_op_A = om_bv["optimal_metrics"]["A_MAIN"]["auroc"] - om_bv["optimal_metrics"]["A_B8"]["auroc"]
    gap_op_B = om_av["optimal_metrics"]["B_MAIN"]["auroc"] - om_av["optimal_metrics"]["B_B8"]["auroc"]

    # Dynamic Stage 9 ProtT5-XL & matched expanded alpha-grid lookups
    s9_e1_map = {(x["probe"], x["regime"], x["model"]): x for x in m["stage9_t5"]["e1_e2"]}
    s9_e3_map = {(x["probe"], x["endpoint"], x["regime"], x["model"]): x for x in m["stage9_t5"]["e3"]}
    s9_alpha_map = {(x["probe"], x["alpha_grid"]): x for x in m["stage9_t5"]["esm2_alpha_sens"]}
    esm_exp_A = s9_alpha_map[("A", "expanded_0.01_10000")]
    esm_exp_B = s9_alpha_map[("B", "expanded_0.01_10000")]
    t5_op_A = s9_e1_map[("A", "optimal_50_50", "MAIN_prott5")]
    t5_op_B = s9_e1_map[("B", "optimal_50_50", "MAIN_prott5")]
    t5_b8_A = s9_e1_map[("A", "optimal_50_50", "B8_hydro_window")]
    t5_b8_B = s9_e1_map[("B", "optimal_50_50", "B8_hydro_window")]
    esm_exp_A_gap = float(esm_exp_A["opposing_opt50_auroc"]) - float(om_bv["optimal_metrics"]["A_B8"]["auroc"])
    esm_exp_B_gap = float(esm_exp_B["opposing_opt50_auroc"]) - float(om_av["optimal_metrics"]["B_B8"]["auroc"])
    s9_seed_df = pd.DataFrame(m["stage9_t5"]["five_seed"])
    s9_sd_A_e3 = float(np.std(s9_seed_df[s9_seed_df["probe"] == "A"]["e3_test_auroc"].to_numpy(dtype=float), ddof=1))
    s9_sd_B_e3 = float(np.std(s9_seed_df[s9_seed_df["probe"] == "B"]["e3_test_auroc"].to_numpy(dtype=float), ddof=1))
    s9_sd_A_e1 = float(np.std(s9_seed_df[s9_seed_df["probe"] == "A"]["e1_opposing_auroc"].to_numpy(dtype=float), ddof=1))
    s9_sd_B_e1 = float(np.std(s9_seed_df[s9_seed_df["probe"] == "B"]["e1_opposing_auroc"].to_numpy(dtype=float), ddof=1))

    # Dynamic Stage 10 & Stage 11 lookups
    cnn_e3_map = {(x["probe"], x["endpoint"], x["regime"], x["model"]): x for x in m["stage10_small_cnn"]["e3"]}
    cnn_e1_map = {(x["probe"], x["regime"], x["model"]): x for x in m["stage10_small_cnn"]["e1_e2"]}
    ankh_e3_map = {(x["probe"], x["endpoint"], x["regime"], x["model"]): x for x in m["stage10_ankh"]["e3"]}
    ankh_e1_map = {(x["probe"], x["regime"], x["model"]): x for x in m["stage10_ankh"]["e1_e2"]}
    ankh_rec = m["stage10_ankh"]["run_record"]
    es_map = {(x["feature"], x["condition"]): x for x in m["ext_erasure"]["summary"]}
    res_map = {(x["probe"], x["endpoint"], x["model"]): x for x in m["stage10_residue_vs_mean"]["comparison"]}
    xer_map = {(x["probe_grid"], x["cohort"], x["method"], x["erased"], x["measured"]): x for x in m["stage10_cross_erasure"]["cross_erasure"]}
    enr_map = {(x["cohort"], x["feature"]): x for x in m["stage10_error_analysis"]["enrichment"]}
    # Derived presentation-only CI for the reported sample OR; frozen counts and p-value are unchanged.
    sa = enr_map[("A_only_ProbeB_FP_ESM2", "tm_sa_note_explicit")]
    sa_a = int(round(float(sa["err_stat"]) / 100 * int(sa["n_err"])))
    sa_c = int(round(float(sa["ok_stat"]) / 100 * int(sa["n_ok"])))
    sa_b, sa_d = int(sa["n_err"]) - sa_a, int(sa["n_ok"]) - sa_c
    sa_or = sa_a * sa_d / (sa_b * sa_c)
    sa_se = np.sqrt(1 / sa_a + 1 / sa_b + 1 / sa_c + 1 / sa_d)
    sa_or_lo = float(np.exp(np.log(sa_or) - 1.96 * sa_se))
    sa_or_hi = float(np.exp(np.log(sa_or) + 1.96 * sa_se))
    s11_p1_map = {(x["cohort"], x["probe"], x["model"]): x for x in m["stage11_indep"]["p1"]}
    s11_p2_map = {(x["cohort"], x["probe"], x["model"]): x for x in m["stage11_indep"]["p2"]}
    s11_p3_map = {(x["cohort"], x["probe"], x["model"]): x for x in m["stage11_indep"]["p3"]}
    s11_p4_map = {(x["disagreement_group"], x["model"]): x for x in m["stage11_indep"]["p4"]}
    s11_pow_map = {x["cohort"]: x for x in m["stage11_indep"]["power"]}
    s11_rec = m["stage11_indep"]["run_record"]
    s11_man = m["stage11_indep"]["manifest"]
    cnn_bc = m["stage10_small_cnn"]["run_record"]["best_config"]
    ab_tm_eco = ps["ab_eco"]["TM"]
    ab_sp_eco = ps["ab_eco"]["SP"]
    co_clean_eco = ps["coiled_eco"]["clean_452500_universe_coiled_positive"]
    co_ab_eco = ps["coiled_eco"]["pure_cluster_coiled_AB"]
    ci_prov = ps["ci_provenance"]
    ci_ep_tm = ci_prov["endpoints"]["TM"]
    ci_ep_sp = ci_prov["endpoints"]["SP"]
    or_ps = ps["signal_anchor_or"]

    # --- Audit-driven presentation-only derived values (do NOT mutate m or injected_metrics.json) ---
    import re as _re_audit
    ls5_cv_map = {(x["probe"], int(x["layer"])): float(x["cv_mean_auroc"])
                  for _, x in pd.read_csv(S5_DIR / "layer_scan.csv").iterrows()}
    t5_cv_sel = {(x["probe"]): float(x["cv_mean_auroc"]) for x in m["stage9_t5"]["layer_scan"] if int(x["layer"]) == 6}
    ankh_cv_sel = {(x["probe"]): float(x["cv_mean_auroc"]) for x in m["stage10_ankh"]["layer_scan"]
                   if int(x["layer"]) == int(ankh_rec["frozen_layers"][x["probe"]])}
    c1_models = [("ESM2_L8_a100", "ESM-2 α≤100"), ("ESM2_L8_a1000", "ESM-2 α=1,000"),
                 ("ProtT5_L6", "ProtT5-XL"), ("Ankh_L12_L24", "Ankh-base")]
    c1_cnn_lines = []
    c1_cnn_holm_vals = []
    for _mk, _mlbl in c1_models:
        _x = s11_p2_map[("C1_OPM_TM_vs_PDB_Neither", "A", _mk)]
        _ma = (float(_x["delta_vs_SmallCNN"]) >= 0.02) and (float(_x["dCNN_ci95_lo"]) > 0.005)
        _n_pass = sum([float(_x["delta_vs_SmallCNN"]) >= 0.02, float(_x["dCNN_ci95_lo"]) > 0.005])
        c1_cnn_lines.append(
            f"{_mlbl}: Δ={sf4(_x['delta_vs_SmallCNN'])} [95% CI {sf4(_x['dCNN_ci95_lo'])}, {sf4(_x['dCNN_ci95_hi'])}], "
            f"Holm p={f_holm(_x['p_vs_SmallCNN_holm'])}, meaningful advantage={'MET' if _ma else 'NOT MET'}"
        )
        c1_cnn_holm_vals.append(f"{_mlbl} Holm p={f_holm(_x['p_vs_SmallCNN_holm'])}")
    c1_n_mean_adv = sum(1 for _ln in c1_cnn_lines if _ln.endswith("meaningful advantage=MET"))
    c1_delta_range = f"{min(float(s11_p2_map[('C1_OPM_TM_vs_PDB_Neither','A',mk)]['delta_vs_SmallCNN']) for mk,_ in c1_models):+.4f} to {max(float(s11_p2_map[('C1_OPM_TM_vs_PDB_Neither','A',mk)]['delta_vs_SmallCNN']) for mk,_ in c1_models):+.4f}"

    # Primary opposing gain ranges over B8 across the three PLM families (non-expanded grids)
    tm_gains_prim = [
        float(om_bv['optimal_metrics']['A_MAIN']['auroc']) - float(om_bv['optimal_metrics']['A_B8']['auroc']),
        float(t5_b8_A['diff_main_minus_base']),
        float(ankh_rec['e2_summary']['A']['B8_hydro_window']['diff']),
    ]
    sp_gains_prim = [
        float(om_av['optimal_metrics']['B_MAIN']['auroc']) - float(om_av['optimal_metrics']['B_B8']['auroc']),
        float(t5_b8_B['diff_main_minus_base']),
        float(ankh_rec['e2_summary']['B']['B8_hydro_window']['diff']),
    ]
    tm_gain_min, tm_gain_max = f"+{min(tm_gains_prim):.4f}", f"+{max(tm_gains_prim):.4f}"
    sp_gain_min, sp_gain_max = f"+{min(sp_gains_prim):.4f}", f"+{max(sp_gains_prim):.4f}"

    er_ctrl_df = pd.DataFrame(m["ext_erasure"]["random_controls"])
    rand_min_s = f"{float(er_ctrl_df['mean_ddlogp'].min()):+.6f}"
    rand_max_s = f"{float(er_ctrl_df['mean_ddlogp'].max()):+.6f}"
    rand_min_plain = f"{float(er_ctrl_df['mean_ddlogp'].min()):.6f}"
    ctx_B_opp_s = _parse_ctx_delta(r['gb_carb_B_opp']['tier'])[0]
    ctx_A_opp_s = _parse_ctx_delta(r['gb_carb_A_opp']['tier'])[0]
    _rel_path = PAPER_DIR / "public_release_info.json"
    rel_info = json.loads(_rel_path.read_text(encoding="utf-8")) if _rel_path.is_file() else {}
    s3_sd_vals = [float(v["std"]) for v in m["seed_summary"].values()]
    s3_sd_lo_s, s3_sd_hi_s = f4(min(s3_sd_vals)), f4(max(s3_sd_vals))
    _coil_sds = [float(x["ref_or_ctx"]) for x in m["ext_gradient"]["controls_and_sensitivity"] if x["control"] == "five_seed_test_AB" and str(x["pair"]).startswith("COILED")]
    coil_sd_min_s, coil_sd_max_s = f4(min(_coil_sds)), f4(max(_coil_sds))

    # CIs for cross-direction LEACE erasing TM measured on SP
    _xerA = xer_map[('a100', 'AB_vs_A_only_opt50', 'LEACE', 'A', 'B')]
    _xerB = xer_map[('a1000', 'AB_vs_A_only_opt50', 'LEACE', 'A', 'B')]

    # Exact values plotted in Fig. 1b and Fig. 1c (for verbatim SI table cross-reference)
    w5a_df = pd.read_csv(S8_DIR / "wave5_ab_ablation.csv")
    w5p_df = pd.read_csv(S8_DIR / "wave5_polish.csv")
    w5s_df = pd.read_csv(S8_DIR / "wave5_specificity.csv")
    def _fig1c_row(probe, arm_lbl, arm_code, neg_code, series_lbl, src_kind):
        real_arm = ("excise_TM_gs" if probe == "A" else "excise_SP_gs") if arm_code == "TARGET" else arm_code
        real_neg = neg_code
        if src_kind == "untouched":
            r = w5a_df[(w5a_df["probe"] == probe) & (w5a_df["model"] == "MAIN_esm2_650M") &
                       (w5a_df["neg_group"] == real_neg) & (w5a_df["arm"] == real_arm)].iloc[0]
            n_pos_v, n_neg_v = int(r["n_AB"]), int(r["n_neg"])
        elif src_kind == "sym":
            r = w5p_df[(w5p_df["test_type"] == "symmetric_edited_vs_edited") & (w5p_df["model"] == "MAIN_esm2_650M") &
                       (w5p_df["arm"] == real_arm)].iloc[0]
            arm_lbl = arm_lbl + f" [neg={r['neg_group']}]"
            n_pos_v, n_neg_v = int(r["n_pos"]), int(r["n_neg"])
        elif src_kind == "b2_sym":
            r = w5p_df[(w5p_df["test_type"] == "symmetric_edited_vs_edited") & (w5p_df["model"] == "B2_composition") &
                       (w5p_df["neg_group"] == "neither_gs_both_len") & (w5p_df["arm"] == "excise_BOTH_gs")].iloc[0]
            n_pos_v, n_neg_v = int(r["n_pos"]), int(r["n_neg"])
        else:
            r = w5p_df[(w5p_df["test_type"] == "B2_ab_ablation") & (w5p_df["model"] == "B2_composition") &
                       (w5p_df["neg_group"] == real_neg) & (w5p_df["arm"] == real_arm)].iloc[0]
            n_pos_v, n_neg_v = int(r["n_pos"]), int(r["n_neg"])
        return [f"Fig. 1c ({series_lbl})", probe, f"{arm_lbl} (n={n_pos_v}/{n_neg_v})",
                f"{f4(r['auroc'])} [{f4(r['ci_low'])}, {f4(r['ci_high'])}]", "—", "—", "—", "—"]
    # ==================== MAIN PAPER TABLES (1-5, tabularx, zero \resizebox) ====================

    # Table 1: Multi-family TM x SP audit (ESM-2, ProtT5-XL, Ankh-base, SmallCNN, B8, Residue readout)
    t1_hdr = ["Evaluation Contrast (TM × SP)", "Probe", "Model / Control", "n (pos/neg)", "AUROC [95% CI where shown]", "Key Diagnostic"]
    t1_rows = [
        ["Background: AB vs Neither (full)", "TM (A)", "ESM-2 650M L8 (α≤100)", "1658 / 500", f"{f4(pA['auroc'])} [{f4(pA['ci_low'])}, {f4(pA['ci_high'])}]", f"AUPRC {f4(pA['auprc'])}; TPR@1% {f4(pA['tpr_1fpr'])}"],
        ["Background: AB vs Neither (full)", "TM (A)", "ProtT5-XL L6 / Ankh L12", "1658 / 500", f"{f4(s9_e3_map[('A','E3_AB_vs_Neither','full','MAIN_prott5')]['auroc'])} / {f4(ankh_e3_map[('A','E3_AB_vs_Neither','full','MAIN_ankh')]['auroc'])}", f"vs B8: {sf4(s9_e3_map[('A','E3_AB_vs_Neither','full','B8_hydro_window')]['diff_main_minus_base'])} / {sf4(ankh_e3_map[('A','E3_AB_vs_Neither','full','B8_hydro_window')]['diff_main_minus_base'])}"],
        ["Background: AB vs Neither (full)", "TM (A)", "SmallCNN / B8 Hydro.", "1658 / 500", f"{f4(cnn_e3_map[('A','E3_AB_vs_Neither','full','SmallCNN_onehot')]['auroc'])} / {f4(b8At['b8_auroc'])}", f"ESM-2 8M L2: {f4(r['ms_8M_A']['test_auroc'])}"],
        ["Background: AB vs Neither (full)", "TM (A)", "ESM-2 Res. L8 (top-25)", "1658 / 500", f"{f4(res_map[('A','E3_AB_vs_Neither_full','res_top25_mean')]['auroc'])} [{f4(res_map[('A','E3_AB_vs_Neither_full','res_top25_mean')]['ci_lo'])}, {f4(res_map[('A','E3_AB_vs_Neither_full','res_top25_mean')]['ci_hi'])}]", f"Δ vs mean: {sf4(res_map[('A','E3_AB_vs_Neither_full','res_top25_mean')]['delta_vs_seq_mean_a100'])}"],
        ["Background: AB vs Neither (full)", "SP (B)", "ESM-2 650M L8 (α≤100)", "1658 / 500", f"{f4(pB['auroc'])} [{f4(pB['ci_low'])}, {f4(pB['ci_high'])}]", f"AUPRC {f4(pB['auprc'])}; TPR@1% {f4(pB['tpr_1fpr'])}"],
        ["Background: AB vs Neither (full)", "SP (B)", "ProtT5-XL L6 / Ankh L24", "1658 / 500", f"{f4(s9_e3_map[('B','E3_AB_vs_Neither','full','MAIN_prott5')]['auroc'])} / {f4(ankh_e3_map[('B','E3_AB_vs_Neither','full','MAIN_ankh')]['auroc'])}", f"vs B8: {sf4(s9_e3_map[('B','E3_AB_vs_Neither','full','B8_hydro_window')]['diff_main_minus_base'])} / {sf4(ankh_e3_map[('B','E3_AB_vs_Neither','full','B8_hydro_window')]['diff_main_minus_base'])}"],
        ["Background: AB vs Neither (full)", "SP (B)", "SmallCNN / B8 Hydro.", "1658 / 500", f"{f4(cnn_e3_map[('B','E3_AB_vs_Neither','full','SmallCNN_onehot')]['auroc'])} / {f4(b8Bt['b8_auroc'])}", f"Res. top-15: {f4(res_map[('B','E3_AB_vs_Neither_full','res_top15_mean')]['auroc'])}"],
        ["Bleed: SP-only vs Neither", "TM (A)", "ESM-2 / ProtT5 / Ankh", "500 / 500", f"{f4(r['w5_bleed_A_m']['auroc'])} / {f4(s9_e3_map[('A','E3_bleed_other_vs_Nval','val_50_50','MAIN_prott5')]['auroc'])} / {f4(ankh_e3_map[('A','E3_bleed_other_vs_Nval','val_50_50','MAIN_ankh')]['auroc'])}", f">thr: {pct1(r['w5_bleed_A_m']['pos_frac_gt_thr'])} / {pct1(s9_e3_map[('A','E3_bleed_other_vs_Nval','val_50_50','MAIN_prott5')]['pos_gt_thr_pct']/100)} / {pct1(ankh_e3_map[('A','E3_bleed_other_vs_Nval','val_50_50','MAIN_ankh')]['pos_gt_thr_pct']/100)}"],
        ["Bleed: SP-only vs Neither", "TM (A)", "SmallCNN / Res. top-15", "500 / 500", f"{f4(cnn_e3_map[('A','E3_bleed_other_vs_Nval','val_50_50','SmallCNN_onehot')]['auroc'])} / {f4(res_map[('A','BLEED_other_vs_Nval','res_top15_mean')]['auroc'])}", f"CNN >thr: {pct1(cnn_e3_map[('A','E3_bleed_other_vs_Nval','val_50_50','SmallCNN_onehot')]['pos_gt_thr_pct']/100)}"],
        ["Bleed: TM-only vs Neither", "SP (B)", "ESM-2 / ProtT5 / Ankh", "500 / 500", f"{f4(r['w5_bleed_B_m']['auroc'])} / {f4(s9_e3_map[('B','E3_bleed_other_vs_Nval','val_50_50','MAIN_prott5')]['auroc'])} / {f4(ankh_e3_map[('B','E3_bleed_other_vs_Nval','val_50_50','MAIN_ankh')]['auroc'])}", f">thr: {pct1(r['w5_bleed_B_m']['pos_frac_gt_thr'])} / {pct1(s9_e3_map[('B','E3_bleed_other_vs_Nval','val_50_50','MAIN_prott5')]['pos_gt_thr_pct']/100)} / {pct1(ankh_e3_map[('B','E3_bleed_other_vs_Nval','val_50_50','MAIN_ankh')]['pos_gt_thr_pct']/100)}"],
        ["Bleed: TM-only vs Neither", "SP (B)", "SmallCNN / Res. top-15", "500 / 500", f"{f4(cnn_e3_map[('B','E3_bleed_other_vs_Nval','val_50_50','SmallCNN_onehot')]['auroc'])} / {f4(res_map[('B','BLEED_other_vs_Nval','res_top15_mean')]['auroc'])}", f"CNN >thr: {pct1(cnn_e3_map[('B','E3_bleed_other_vs_Nval','val_50_50','SmallCNN_onehot')]['pos_gt_thr_pct']/100)}"],
        ["Opposing: AB vs SP-only (50/50)", "TM (A)", "ESM-2 (α≤100 / α≤10000)", "449 / 449", f"{f4(om_bv['optimal_metrics']['A_MAIN']['auroc'])} / {f4(esm_exp_A['opposing_opt50_auroc'])}", f"vs B8: {sf4(gap_op_A)} / {sf4(esm_exp_A_gap)}"],
        ["Opposing: AB vs SP-only (50/50)", "TM (A)", "ProtT5 / Ankh / CNN / B8", "449 / 449", f"{f4(t5_op_A['auroc'])} / {f4(ankh_e1_map[('A','optimal_50_50','MAIN_ankh')]['auroc'])} / {f4(cnn_e1_map[('A','optimal_50_50','SmallCNN_onehot')]['auroc'])} / {f4(om_bv['optimal_metrics']['A_B8']['auroc'])}", f"Ankh−B8: {sf4(ankh_rec['e2_summary']['A']['B8_hydro_window']['diff'])}; SMD {f4(om_bv['max_abs_smd_after'])}"],
        ["Opposing: AB vs TM-only (50/50)", "SP (B)", "ESM-2 (α≤100 / α≤10000)", "456 / 456", f"{f4(om_av['optimal_metrics']['B_MAIN']['auroc'])} / {f4(esm_exp_B['opposing_opt50_auroc'])}", f"vs B8: {sf4(gap_op_B)} / {sf4(esm_exp_B_gap)}"],
        ["Opposing: AB vs TM-only (50/50)", "SP (B)", "ProtT5 / Ankh / CNN / B8", "456 / 456", f"{f4(t5_op_B['auroc'])} / {f4(ankh_e1_map[('B','optimal_50_50','MAIN_ankh')]['auroc'])} / {f4(cnn_e1_map[('B','optimal_50_50','SmallCNN_onehot')]['auroc'])} / {f4(om_av['optimal_metrics']['B_B8']['auroc'])}", f"Ankh−B8: {sf4(ankh_rec['e2_summary']['B']['B8_hydro_window']['diff'])}; SMD {f4(om_av['max_abs_smd_after'])}*"],
        ["Excise BOTH vs ed. Neither", "A / B", "ESM-2 vs B2 (50/50)", "447 / 447", f"A: {f4(r['w5p_mat_A_ed_m']['auroc'])} (B2 {f4(r['w5p_mat_A_ed_b2']['auroc'])}); B: {f4(r['w5p_mat_B_ed_m']['auroc'])} (B2 {f4(r['w5p_mat_B_ed_b2']['auroc'])})", f"Edit art. A {f4(art_map[('A','MAIN_esm2_650M','neither_gs_both_len')]['artifact_auroc'])}, B {f4(art_map[('B','MAIN_esm2_650M','neither_gs_both_len')]['artifact_auroc'])}"],
        ["Unmatched excise target vs opposing", "A / B", "Ankh-base (AB vs opp.)", "1631 / 500", f"A: {f4(ankh_rec['e4_summary']['A']['target']['excised'])}; B: {f4(ankh_rec['e4_summary']['B']['target']['excised'])}", f"Drop A {sf4(ankh_rec['e4_summary']['A']['target']['drop'])}, B {sf4(ankh_rec['e4_summary']['B']['target']['drop'])}"],
    ]
    t1_md, t1_tex = build_table_md_and_tex(
        t1_hdr, t1_rows, "lllrrl",
        "Multi-family audit of transmembrane helix (TM) × signal peptide (SP) linear probes on pure 30%-identity MMseqs2 clusters (full test_AB prevalence 0.7683; 2,000-draw cluster-bootstrap null AUPRC = 0.7811). Primary ESM-2 probes used α≤100; expanded α≤10000 matches ProtT5-XL and Ankh-base grids (selected α*=1000 for ESM-2 A/B and ProtT5 A; α*=100 for ProtT5 B and Ankh A/B). SmallCNN is a lightweight 3,065-parameter (~2.4× the 1,281-parameter ESM-2 probe) one-hot 1D-CNN trained from scratch on identical training clusters. The Ankh excision row is an unmatched (non-1:1-matched) comparison: 1,631 valid excisable AB proteins versus 500 opposing single-feature controls per probe, with Probe A comparing excised AB against 500 SP-only (B_only_val) controls and Probe B against 500 TM-only (A_only_val) controls, distinct from the matched 50/50 (447/447) rows. *Balanced 50/50 matching for AB vs TM-only yields max|SMD|=0.1103 (>0.10). Drop = orig − excised. Inline 95% CIs are shown for primary ESM-2 background and residue top-25 rows; Additional file 1: Table S1 tabulates the exact 95% CIs for all primary ESM-2 opposing and matched excision comparisons as well as every value plotted in Fig. 1b and Fig. 1c, alongside full model/control CIs in Tables S2–S5 and S9–S12. Table S11 artifact-only rows lacking archived bootstrap intervals are explicitly marked (point est.). SmallCNN pools 8-channel kernel-19 convolutions over the full sequence via masked mean||max pooling. Differences are computed from unrounded AUROCs.",
        "1", "1", use_tabularx=True,
        col_spec=r">{\raggedright\arraybackslash}p{3.4cm}l>{\raggedright\arraybackslash}p{3.0cm}r>{\raggedleft\arraybackslash}p{3.2cm}L",
        font_cmd="\\scriptsize", tabcolsep_pt=2.8, midrules_before={7, 11, 15},
    )

    # Table 2: Feature-locality gradient (CARBOHYD_Nlinked x SP primary, COILED x TM secondary)
    gp_rows = [r["gp_carb_A"], r["gp_carb_B"], r["gp_coil_A"], r["gp_coil_B"]]
    t2_hdr = ["Feature (role; n_AB)", "Floor / Motif / Ctx / Sky", "ESM-2 [95% CI]", "Δ vs Ctx [90% CI] (p_H)", "Bleed AUROC (>thr%) raw / cond.", "Opposing 50/50 (vs Ctx)", "Sensitivity / Res. L8"]
    t2_rows = []
    meta_specs = [
        ("gp_carb_A", "N-linked glyc. (pri.; 2737)", "gb_carb_A_raw", "gb_carb_A_cond", "gb_carb_A_opp",
         f"ECO269(245): {f4(r['gc_carb_A_eco']['value'])} (Δ={sf4(r['gc_carb_A_eco']['delta'])}); Res {f4(r['gc_carb_A_res']['value'])}"),
        ("gp_carb_B", "SP in Glyc×SP (pri.; 2737)", "gb_carb_B_raw", "gb_carb_B_cond", "gb_carb_B_opp",
         f"ECO269(245): {f4(r['gc_carb_B_eco']['value'])} (Δ={sf4(r['gc_carb_B_eco']['delta'])}); Res {f4(r['gc_carb_B_res']['value'])}"),
        ("gp_coil_A", "Coiled-coil* (sec.; 409)", "gb_coil_A_raw", None, "gb_coil_A_opp",
         f"5-fold CV: {f4(r['gc_coil_A_cv5']['value'])} (Δ={sf4(r['gc_coil_A_cv5']['delta'])}); Res {f4(r['gc_coil_A_res']['value'])}"),
        ("gp_coil_B", "TM in Coil×TM (sec.; 409)", "gb_coil_B_raw", None, "gb_coil_B_opp",
         f"5-fold CV: {f4(r['gc_coil_B_cv5']['value'])} (Δ={sf4(r['gc_coil_B_cv5']['delta'])}); Res {f4(r['gc_coil_B_res']['value'])}"),
    ]
    for gk, flbl, brk, bck, bok, sens_s in meta_specs:
        g = r[gk]
        braw = f"{f4(r[brk]['auroc'])} ({pct1(r[brk]['pos_gt_thr_pct']/100)})"
        bcond = f"{f4(r[bck]['auroc'])} ({pct1(r[bck]['pos_gt_thr_pct']/100)})" if bck else "—"
        opp_ctx, opp_d = _parse_ctx_delta(r[bok]["tier"])
        t2_rows.append([
            flbl,
            f"{f3(g['floor_auroc'])} / {f3(g['motif_auroc'])} / {f3(g['context_auroc'])} / {f3(g['skyline_auroc'])}",
            f"{f4(g['main_test_auroc'])} [{f4(g['main_ci95_lo'])}, {f4(g['main_ci95_hi'])}]",
            f"{sf4(g['delta_vs_context'])} [{sf4(g['d_ci90_lo'])}, {sf4(g['d_ci90_hi'])}] ({f3(g['p_holm_4tests'])})",
            f"{braw} / {bcond}",
            f"{f4(r[bok]['auroc'])} (Context {opp_ctx}; Δ {opp_d})",
            sens_s,
        ])
    t2_md, t2_tex = build_table_md_and_tex(
        t2_hdr, t2_rows, "lrrrrrl",
        f"OSF v1 feature-locality gradient on length- and domain-matched pure 30%-identity clusters (max|SMD|<0.0001, rounded to 0.0000 via exact taxonomic-domain matching and nearest-length neighbor pairing from >48,000 background candidates). Four-tier baseline ladder: Floor (20-D AA composition), Motif, leak-free Context (primary comparator: 37-D excluding SP/TM/localization for N-linked glycosylation; 28-D with 3.5-period Fourier harmonics for coiled-coil), and Skyline (annotation ceiling). p_H denotes Holm-adjusted p across the 4 primary tests. *Coiled-coil positive proteins carrying ECO:0000255 predicted (or ECO:0000269 experimental) evidence are {co_clean_eco['has_eco_255']:,}/{co_clean_eco['n']:,} ({co_clean_eco['pct_eco_255']:.2f}%) and {co_clean_eco['has_eco_269']}/{co_clean_eco['n']:,} ({co_clean_eco['pct_eco_269']:.2f}%), respectively, among the {co_clean_eco['n']:,} coiled-coil-positive proteins in the clean 452,500-protein Swiss-Prot universe (denominator = {co_clean_eco['n']:,} coiled positives, not all 452,500 proteins); in the separate 409 pure-cluster coiled-coil AB positive proteins (n = {co_ab_eco['n']}), the rates are {co_ab_eco['has_eco_255']}/{co_ab_eco['n']} ({co_ab_eco['pct_eco_255']:.2f}%) ECO:0000255 and {co_ab_eco['has_eco_269']}/{co_ab_eco['n']} ({co_ab_eco['pct_eco_269']:.2f}%) ECO:0000269. Experimental ECO:0000269 subset retains n=245/245 pairs from the pre-registered n=398 target under the frozen Q9 cluster-representative rule (Deviation #6); it is restricted to Δ sign consistency (both probes positive vs Context) and H1c bleed-tier consistency was NOT computed (no subset bleed evaluation archived), with no δ=0.01 TOST permitted by OSF v1 Q14. Conditional bleed is mandatory for the coupled N-linked pair (raw and conditional >thr% percentages are shown in parentheses after each bleed AUROC) and not defined (—) for the coiled-coil rows. Except for the four primary Holm tests, Q18 secondary-family contrasts (Floor/Motif/Skyline, conditional/opposing bleed, ECO subset) are unadjusted exploratory results because OSF v1 secondary BH-FDR was not executed (Deviation #14, expanded 2026-12-28). Online MDL, span-fraction, 5-seed, and 200-permutation controls appear in Additional file 1: Table S7. Values in parentheses in the opposing-class column denote the matched Context baseline and the difference (probe minus Context); differences are computed from unrounded AUROCs.",
        "S15", "S15", use_tabularx=True,
        col_spec=r">{\raggedright\arraybackslash}p{2.25cm}>{\raggedleft\arraybackslash}p{2.15cm}>{\raggedleft\arraybackslash}p{2.45cm}>{\raggedleft\arraybackslash}p{2.65cm}>{\raggedleft\arraybackslash}p{2.10cm}>{\raggedleft\arraybackslash}p{2.25cm}L",
        font_cmd="\\scriptsize", tabcolsep_pt=2.2, midrules_before={2},
    )

    # Table 3: Layer-8 LEACE directional erasure
    es_df = pd.DataFrame(m["ext_erasure"]["summary"])
    t3_hdr = ["Feature (n)", "Condition (Layer 8, α=1.0)", "Mean ΔΔlogp [95% CI]", "90% CI", "|ΔΔ|/P95", "ρ", "Classification"]
    t3_rows = []
    sel_conds = [
        ("SP", "leace_a1.0", "LEACE (within-protein w_res)"),
        ("SP", "rank1_a1.0", "Rank-1 projection (w_res)"),
        ("SP", "rank1_wmean_a1", "Rank-1 projection (w_mean)"),
        ("SP", "opp_leace_a1", "Opposing LEACE (TM dir.)"),
        ("SP", "perm_leace_a1", "Permuted-label LEACE"),
        ("SP", "hydro_rank1_a1", "Hydrophobicity (Rank-1)"),
        ("TM", "leace_a1.0", "LEACE (within-protein w_res)"),
        ("TM", "rank1_a1.0", "Rank-1 projection (w_res)"),
        ("TM", "rank1_wmean_a1", "Rank-1 projection (w_mean)"),
        ("TM", "opp_leace_a1", "Opposing LEACE (SP dir.)"),
        ("TM", "perm_leace_a1", "Permuted-label LEACE"),
        ("TM", "hydro_rank1_a1", "Hydrophobicity (Rank-1)"),
        ("SP", "resid_rank1_a1", "Residual dir. (Rank-1)"),
        ("TM", "resid_rank1_a1", "Residual dir. (Rank-1)"),
    ]
    for feat, cond, clbl in sel_conds:
        row = es_df[(es_df["feature"] == feat) & (es_df["condition"] == cond)].iloc[0]
        rho_s = "—" if pd.isna(row["dose_spearman_rho"]) else f"{float(row['dose_spearman_rho']):+.2f}"
        n_s = f"{feat} ({int(row['n_prot'])})"
        v_raw = str(row["verdict"]).replace("bystander_trace", "sub-threshold trace")
        t3_rows.append([
            n_s, clbl,
            f"{sf5(row['mean_ddlogp'])} [{sf5(row['ci95_lo'])}, {sf5(row['ci95_hi'])}]",
            f"[{sf5(row['ci90_lo'])}, {sf5(row['ci90_hi'])}]",
            f"{float(row['ratio_vs_3x_p95']):.2f}×",
            rho_s,
            v_raw,
        ])
    t3_md, t3_tex = build_table_md_and_tex(
        t3_hdr, t3_rows, "llrrrcl",
        "Canonical α=1.0 endpoint table for the prospectively registered ESM-2 Layer-8 LEACE directional erasure (nats/token, amino-acid-matched span minus non-span Δlogp; 2,000 paired cluster-bootstrap draws). Direction validation auto-switched both features from mean-pooled w_mean to within-protein AA-matched w_res_within (TM: cos=0.0268, w_mean AUC=0.6371 vs w_res_within=0.9522; SP: cos=0.0206, w_mean AUC=0.8640 vs w_res_within=0.9984). |ΔΔ|/P95 reports |ΔΔlogp| / P95(|rand_iso|), where P95(|rand_iso|) = 0.00059 (SP) and 0.00100 (TM); ρ is dose–response Spearman rank correlation across α=0–2.0. The causal-usage criterion required ΔΔlogp ≤ −0.10 nats/token alongside |ΔΔ|/P95 > 3.0×; at α = 1.0 all interventions remained inside the ±0.03 nats/token band, whereas SP LEACE exceeded it at α = 2.0 (Table S8). Because w_mean failed gate 4.2 direction validation only, closed-form LEACE(w_mean) erasure was never run and its causal effect is untested: erasure targets w_res,within rather than the mean-pooled probe direction. The Rank-1 projection (w_mean) condition in this table and Fig. 3b is a rank-1 projection control along w_mean, not closed-form LEACE erasure of w_mean, and does not constitute a test of LEACE(w_mean). All full LEACE results are restricted to direction w_res,within at ESM-2 layer 8 and stated dose α (canonical α=1.0). Complete dose-response (α=0.5–2.0) and summary distributions of the 80 random-direction controls (40 per feature: 20 isotropic and 20 orthogonal; overall random mean range -0.001003 to +0.000575 nats/token) are summarized in Additional file 1: Table S8 (4 summary rows), with all 80 individual values and intervals archived in results/extension/erasure/erasure_random_controls.csv. Non-random positive-direction controls with 95% CIs excluding 0 on SP (Opposing LEACE +0.00326 [+0.00069, +0.00587]; Hydrophobicity +0.00342 [+0.00145, +0.00547]) are small positive shifts opposite to MLM degradation, not null random draws.",
        "S16", "S16", use_tabularx=True,
        col_spec=r"lLrrrcl",
        font_cmd="\\scriptsize", tabcolsep_pt=3.2, midrules_before={6},
    )

    # ==================== SUPPLEMENTARY TABLES (S1-S8) ====================

    # Table S1: Full TM x SP validation + test baseline panel
    ts1_hdr = ["Split", "Probe", "Model / Baseline", "AUROC [95% CI]", "AUPRC", "TPR@1%FPR", "MAIN − Base [95% CI]", "alpha"]
    ts1_rows = []
    for x in m["s5_baselines"]:
        diff_s = "—" if x["baseline"] == "MAIN_esm2_650M" else f"{sf4(x['diff_main_minus_base'])} [{sf4(x['diff_ci_low'])}, {sf4(x['diff_ci_high'])}]"
        alpha_s = "—" if pd.isna(x["best_alpha"]) else f"{float(x['best_alpha']):g}"
        ts1_rows.append(["val", x["probe"], x["baseline"], f"{f4(x['auroc'])} [{f4(x['ci_low'])}, {f4(x['ci_high'])}]", f4(x["auprc"]), f4(x["tpr_1fpr"]), diff_s, alpha_s])
    for probe, rb in (("A", b8Av), ("B", b8Bv)):
        ts1_rows.append(["val", probe, "B8_hydro_window", f"{f4(rb['b8_auroc'])} [{f4(rb['b8_ci_low'])}, {f4(rb['b8_ci_high'])}]", f4(rb["b8_auprc"]), f4(rb["b8_tpr_1fpr"]), f"{sf4(rb['main_minus_b8'])} [{sf4(rb['diff_ci_low'])}, {sf4(rb['diff_ci_high'])}]", f"{float(rb['best_alpha_b8']):g}"])
    for x in m["final_metrics"]:
        diff_s = "—" if x["model"] == "MAIN_esm2_650M" else f"{sf4(x['diff_main_minus_base'])} [{sf4(x['diff_ci_low'])}, {sf4(x['diff_ci_high'])}]"
        ts1_rows.append(["test_AB", x["probe"], x["model"], f"{f4(x['auroc'])} [{f4(x['ci_low'])}, {f4(x['ci_high'])}]", f4(x["auprc"]), f4(x["tpr_1fpr"]), diff_s, "—"])
    for probe, rb in (("A", b8At), ("B", b8Bt)):
        ts1_rows.append(["test_AB", probe, "B8_hydro_window", f"{f4(rb['b8_auroc'])} [{f4(rb['b8_ci_low'])}, {f4(rb['b8_ci_high'])}]", f4(rb["b8_auprc"]), f4(rb["b8_tpr_1fpr"]), f"{sf4(rb['main_minus_b8'])} [{sf4(rb['diff_ci_low'])}, {sf4(rb['diff_ci_high'])}]", f"{float(rb['best_alpha_b8']):g}"])
    s1_extra_start = len(ts1_rows)
    # Primary ESM-2 opposing and matched excision CIs omitted inline in compact Table 1
    for probe, om_pair, lbl in (("A", om_bv, "Opposing AB vs SP-only (50/50)"), ("B", om_av, "Opposing AB vs TM-only (50/50)")):
        for mdl_key, mdl_lbl in (("MAIN", "MAIN_esm2_650M"), ("B8", "B8_hydro_window")):
            mm = om_pair["optimal_metrics"][f"{probe}_{mdl_key}"]
            ts1_rows.append([lbl, probe, mdl_lbl, f"{f4(mm['auroc'])} [{f4(mm['ci_low'])}, {f4(mm['ci_high'])}]", "—", f"TPR@1% = {f4(mm['tpr_1fpr'])}" if mdl_key == "MAIN" else "—", "—", "—"])
    for probe in ("A", "B"):
        rr = w5p_df[(w5p_df["test_type"] == "matched_excise_BOTH") & (w5p_df["neg_group"] == "Neither_edited_matched") & (w5p_df["model"] == "MAIN_esm2_650M") & (w5p_df["probe"] == probe)].iloc[0]
        ts1_rows.append(["Excise BOTH matched 50/50", probe, "MAIN_esm2_650M (GS-edited Neither)", f"{f4(rr['auroc'])} [{f4(rr['ci_low'])}, {f4(rr['ci_high'])}]", "—", "—", "—", "—"])
    # Fig 1b alpha=1000 and B8 bleed values not listed inline in Table 1
    for probe in ("A", "B"):
        ra = res_map[(probe, "BLEED_other_vs_Nval", "seq_mean_a1000")]
        ts1_rows.append(["Fig. 1b bleed (α=1,000)", probe, "ESM-2 L8 seq_mean_a1000", f"{f4(ra['auroc'])} [{f4(ra['ci_lo'])}, {f4(ra['ci_hi'])}]", "—", "—", "—", "—"])
        rb8 = w5s_df[(w5s_df["comparison"] == "bleed_other_vs_Nval") & (w5s_df["probe"] == probe) & (w5s_df["model"] == "B8_hydro_window")].iloc[0]
        ts1_rows.append(["Fig. 1b bleed (B8)", probe, "B8_hydro_window", f"{f4(rb8['auroc'])} [{f4(rb8['ci_low'])}, {f4(rb8['ci_high'])}]", "—", f">thr = {pct1(float(rb8['pos_frac_gt_thr']))}" if pd.notna(rb8.get('pos_frac_gt_thr')) else "—", "—", "—"])
    # Fig 1c exact plotted ESM-2 and B2 excision points (AB n=1,631; negative n=500 in every arm)
    for pr in ("A", "B"):
        opp_neg = "B_only_val" if pr == "A" else "A_only_val"
        for arm_lbl, arm_code, neg_code, series_lbl, kind in (
            ("Orig. AB vs Neither", "orig_AB", "Neither_final_neg", "ESM-2 untouched Neg", "untouched"),
            ("Sham GS vs Neither", "sham_ab_gs", "Neither_final_neg", "ESM-2 untouched Neg", "untouched"),
            ("Exc. both vs Neither", "excise_BOTH_gs", "Neither_final_neg", "ESM-2 untouched Neg", "untouched"),
            ("Orig. AB vs Opp.", "orig_AB", opp_neg, "ESM-2 untouched Neg", "untouched"),
            ("Exc. target vs Opp.", "TARGET", opp_neg, "ESM-2 untouched Neg", "untouched"),
            ("Sham GS vs Neither (sym)", "sham_ab_gs", "Neither_final_neg", "ESM-2 sym-edited Neg", "sym"),
            ("Exc. both vs Neither (sym)", "excise_BOTH_gs", "Neither_final_neg", "ESM-2 sym-edited Neg", "sym"),
            ("Orig. AB vs Neither (B2)", "orig_AB", "Neither_final_neg", "B2", "b2"),
            ("Exc. both vs Neither (B2 sym)", "excise_BOTH_gs", "neither_gs_both_len", "B2 sym-edited Neg", "b2_sym"),
            ("Orig. AB vs Opp. (B2)", "orig_AB", opp_neg, "B2", "b2"),
            ("Exc. target vs Opp. (B2)", "TARGET", opp_neg, "B2", "b2"),
        ):
            ts1_rows.append(_fig1c_row(pr, arm_lbl, arm_code, neg_code, series_lbl, kind))
    ts1_md, ts1_tex = build_table_md_and_tex(
        ts1_hdr, ts1_rows, "lllrrrrl",
        "Complete TM × SP baseline panel on matched val_holdout (500 vs 500, prev.=0.50) and the held-out test_AB cohort (1,658 AB vs 500 Neither, prev.=0.768; held out from fitting/threshold selection but subsequently reused for post-hoc extensions, OSF v2 field 72-46; frozen layer 8; 2,000 cluster-bootstrap draws). In scikit-learn 1.10.0, alpha multiplies the L2 penalty (larger = stronger regularization). Rows below the midrule additionally give exact 95% CIs for primary ESM-2 opposing and matched excision comparisons and every ESM-2/B8/B2 point plotted in Fig. 1b and Fig. 1c so figure values can be verified verbatim; '—' marks AUPRC/TPR/alpha fields not archived in those summary files. For the Exc. both arm, symmetric-edited B2 uses the symmetric Both-GS-edited Neither negative group (0.5798 TM, 0.5875 SP), while untouched ESM-2 uses Neither_final_neg; opposing arms use B_only_val (Probe A) or A_only_val (Probe B) negatives.",
        "S1", "S1", use_longtable=True,
        col_spec=r"p{2.2cm}p{0.85cm}p{3.5cm}p{3.5cm}p{1.0cm}p{2.1cm}p{1.5cm}p{0.7cm}",
        midrules_before={s1_extra_start},
    )

    # Table S2: Validation-only interventions and follow-up controls
    ts2_hdr = ["Probe", "Intervention / Control", "Orig / Ref", "Edited AUROC", "Sham AUROC", "Effect [95% CI]", "Δ_sham [95% CI]", "n", "Status"]
    ts2_rows = []
    for x in m["surgery"]:
        test = x["test"]
        sham_s = f4(x["sham_auroc"]) if pd.notna(x["sham_auroc"]) else "—"
        dsham_s = f"{sf4(x['delta_sham'])} [{sf4(x['delta_sham_ci_low'])}, {sf4(x['delta_sham_ci_high'])}]" if pd.notna(x["delta_sham"]) else "—"
        if test == "V4_unseen_clusters":
            orig_s, eff_s, gate_s = "—", f"AUROC {f4(x['real_auroc'])} [{f4(x['delta_real_ci_low'])}, {f4(x['delta_real_ci_high'])}]", "Pass"
        elif test == "V2_insertion":
            orig_s, eff_s, gate_s = "0.5000 (ref.)", f"AUC−0.5={sf4(x['delta_real'])} [{sf4(x['delta_real_ci_low'])}, {sf4(x['delta_real_ci_high'])}]", "Pass"
        else:
            orig_s = f4(x["orig_auroc"])
            eff_s = f"Δ={sf4(x['delta_real'])} [{sf4(x['delta_real_ci_low'])}, {sf4(x['delta_real_ci_high'])}]"
            gate_s = "FAIL*" if not bool(x["passed"]) else ("Pass (borderline)" if (x["probe"] == "A" and test == "V1_excision") else "Pass")
        ts2_rows.append([x["probe"], f"Init. {test}", orig_s, f4(x["real_auroc"]), sham_s, eff_s, dsham_s, str(int(x["n_pairs"])), gate_s])
    for wkey, wlbl, use_art in (
        ("B_v1_pos_sham_neither_vs_Bpos", "Ctrl. B V1 N-term pos-sham (Neither)", False),
        ("B_v1_met1_only", "Ctrl. B V1 Met1 only (M→D)", False),
        ("A_v1_gs_real", "Ctrl. A V1 GS filler (real)", False),
        ("A_v1_gs_sham", "Ctrl. A V1 GS filler (sham)", False),
        ("B_v1_gs_real", "Ctrl. B V1 GS filler (real)", False),
        ("B_v1_gs_sham", "Ctrl. B V1 GS filler (sham)", False),
        ("A_v2_shuf_donor", "Ctrl. A V2 shuffled donor", True),
        ("B_v2_shuf_donor", "Ctrl. B V2 shuffled donor", True),
    ):
        wx = next(z for z in m["wave2_surgery"]["rows"] if z["control"] == wkey)
        if use_art:
            eff_s = f"AUC−0.5={sf4(wx['artifact_auroc_vs_untouched_neither'])} [{sf4(wx['artifact_ci_low'])}, {sf4(wx['artifact_ci_high'])}]; vs intact Δ={sf4(wx['delta_orig_minus_edited'])}"
            orig_s = f"{f4(wx['orig_auroc'])} (intact)"
        else:
            eff_s = f"Δ={sf4(wx['delta_orig_minus_edited'])} [{sf4(wx['delta_ci_low'])}, {sf4(wx['delta_ci_high'])}]"
            if wkey == "B_v1_pos_sham_neither_vs_Bpos":
                eff_s += f"; art={f4(wx['artifact_auroc_vs_untouched_neither'])}"
            orig_s = f4(wx["orig_auroc"])
        ts2_rows.append([wx["probe"], wlbl, orig_s, f4(wx["edited_auroc"]), "—", eff_s, "—", str(int(wx["n_pos"])), "post-hoc"])
    ts2_md, ts2_tex = build_table_md_and_tex(
        ts2_hdr, ts2_rows, "llrrrrrrl",
        "Validation-only single-feature sequence interventions (V1–V4) and post-hoc filler/donor controls on TM × SP (truncated L8 650M). *B/V1_excision failed the internal 0.20 CI-low stop rule (0.1529) and was manually overridden; A/V1_excision (CI-low 0.2314, n=413) fell inside [0.20, 0.25]. Shuffled V2 TM donors reproduced 100% of intact insertion boost (Δ=−0.0032); shuffled SP donors retained ≈70% (Δ=+0.1341).",
        "S2", "S2",
    )

    # Table S3: Five-seed stability on TM x SP test_AB
    ts3_hdr = ["Probe", "Model", "AUROC Mean ± SD", "TPR@1% Mean ± SD (range)", "Seed 0", "Seed 1", "Seed 2", "Seed 3", "Seed 4"]
    ts3_rows = []
    for key, label_m in (("A_MAIN_esm2_650M", ("A", "MAIN_esm2_650M")), ("A_B3_shuffle_esm2", ("A", "B3_shuffle_esm2")), ("B_MAIN_esm2_650M", ("B", "MAIN_esm2_650M")), ("B_B3_shuffle_esm2", ("B", "B3_shuffle_esm2"))):
        ss = m["seed_summary"][key]
        tpr_s = f"{f4(ss['tpr_mean'])} ± {f4(ss['tpr_std'])} ({f3(ss['tpr_min'])}–{f3(ss['tpr_max'])})" if "tpr_mean" in ss else "—"
        ts3_rows.append([label_m[0], label_m[1], f"{f4(ss['mean'])} ± {f4(ss['std'])}", tpr_s, *[f4(v) for v in ss["values"]]])
    ts3_md, ts3_tex = build_table_md_and_tex(
        ts3_hdr, ts3_rows, "llrrrrrrr",
        "Five-seed AUROC and TPR@1% evaluated on the held-out TM × SP test_AB cohort (frozen layer 8; test_AB is reused across post-hoc analyses and is not an unseen one-time set). Every metric shown in this table is measured on test_AB, which has zero cluster overlap with main.trainval and is therefore independent of layer selection. Separately, the internal validation split (val_holdout, used during each seed's internal fitting/threshold workflow and not the source of the scores tabulated here) overlapped main.trainval clusters by 1,184–1,218 of 1,500 sequences (78.9%–81.2%).",
        "S3", "S3",
    )

    # Table S4: Homology, ECO:0000269, creation date, split schemes
    ts4_hdr = ["Diagnostic", "Probe", "Subset / Scheme", "n_AB / n_Neg", "AUROC [95% CI]", "Key Metric / Note"]
    ts4_rows = []
    for x in m["nn_s75"]["rows"]:
        ts4_rows.append(["NN (-s 7.5, qcov≥0.5)", x["probe"], x["stratum"], f"{int(x['n_AB'])} / {int(x['n_Neg'])}", f"{f4(x['auroc'])} [{f4(x['ci_low'])}, {f4(x['ci_high'])}]", f"TPR@1%={f4(x['tpr_1fpr'])}"])
    for x in m["temporal"]:
        ts4_rows.append(["Creation date", x["probe"], x["subset"], f"{int(x['n_AB'])} / 500", f"{f4(x['auroc'])} [{f4(x['ci_low'])}, {f4(x['ci_high'])}]", f"Rec={pct2(x['ab_recall_at_thr'])} (shared Neg)"])
    for x in m["split_cmp"]:
        gap_note = f"; gap={f4(x['test_auroc'] - (pA['auroc'] if x['probe']=='A' else pB['auroc']))} (<0.02)" if x["split_scheme"] == "split_random_homolog" else ""
        ts4_rows.append(["Split scheme", x["probe"], x["split_scheme"], f"{int(x['n_test_AB'])} / {int(x['n_test_neg'])}", f"{f4(x['test_auroc'])} [{f4(x['test_ci_low'])}, {f4(x['test_ci_high'])}]", f"Overlap={pct1(x['ab_shared_clu30_frac'])}{gap_note}"])
    for x in m["eco_strat"]:
        if x["split"] == "test_AB" and x["subset"] in ("TM_exp_269", "SP_exp_269", "either_exp_269", "both_exp_269", "neither_exp_non269"):
            ts4_rows.append(["ECO:0000269 audit", x["probe"], x["subset"], f"{int(x['n_pos'])} / {int(x['n_neg'])}", f"{f4(x['auroc'])} [{f4(x['ci_low'])}, {f4(x['ci_high'])}]", f"Rec={pct2(x['recall_at_thr'])}"])
    ts4_md, ts4_tex = build_table_md_and_tex(
        ts4_hdr, ts4_rows, "lllrrl",
        "Complete homology, creation-date, split-scheme, and ECO:0000269 experimental-evidence diagnostics on TM × SP test_AB. UniRef50 membership query found 100/100 sampled AB proteins present.",
        "S4", "S4",
    )

    # Table S5: ESM-2 scale, layer profile, poolings, untuned MLP-128
    ts5_hdr = ["Analysis", "Probe", "Setting", "trainval CV AUROC", "val_holdout AUROC", "test_AB AUROC [95% CI]", "TPR@1%FPR / Δ"]
    ts5_rows = []
    for x in m["model_sizes"]:
        ts5_rows.append(["Model size", x["probe"], f"{x['model']} (L{int(x['selected_layer'])})", "—", f4(x["val_auroc"]), f"{f4(x['test_auroc'])} [{f4(x['test_ci_low'])}, {f4(x['test_ci_high'])}]", f"TPR@1%={f4(x['test_tpr_1fpr'])}; cos={f3(x['cos_wA_wB_shared'])}"])
    for x in m["layer_profile"]:
        ts5_rows.append(["Layer scan", x["probe"], f"650M L{int(x['layer'])}", f4(ls5_cv_map[(x["probe"], int(x["layer"]))]), f4(x["val_auroc"]), f"{f4(x['test_auroc'])} [{f4(x['test_ci_low'])}, {f4(x['test_ci_high'])}]", f"TPR@1%={f4(x['test_tpr_1fpr'])}"])
    for x in m["poolings"]:
        note = "not rec." if x["note"] == "official_not_recommended" else ("main" if x["pooling"] == "mean_main" else "alt")
        ts5_rows.append(["Pooling (L8)", x["probe"], x["pooling"], "—", f4(x["val_auroc"]), f"{f4(x['test_auroc'])} [{f4(x['test_ci_low'])}, {f4(x['test_ci_high'])}]", f"Δ={sf4(x['diff_vs_mean'])} ({note})"])
    for x in m["mlp"]:
        ts5_rows.append(["Untuned MLP ref.", x["probe"], "MLP-128 (L8)", "—", f4(x["mlp_val_auroc"]), f"{f4(x['mlp_test_auroc'])} [{f4(x['mlp_test_ci_low'])}, {f4(x['mlp_test_ci_high'])}]", f"MLP−lin={sf4(x['mlp_minus_lin_test'])} [{sf4(x['mlp_minus_lin_test_ci_low'])}, {sf4(x['mlp_minus_lin_test_ci_high'])}]"])
    ts5_md, ts5_tex = build_table_md_and_tex(
        ts5_hdr, ts5_rows, "lllrrrr",
        "Exploratory ESM-2 scaling (8M–650M), 650M layer scan (L0–L33), L8 pooling alternatives, and single untuned MLP-128 reference on TM × SP. For the Layer scan rows, 'trainval CV AUROC' is the actual 5-fold StratifiedGroupKFold main.trainval selection metric (L8 = 0.9795 TM / 0.9863 SP, exceeding L16 = 0.9780 / 0.9828), whereas 'val_holdout AUROC' is a separate descriptive post-hoc validation score on which L16 SP (0.9862) slightly exceeded L8 (0.9852) and was not used to select the frozen layer. Pooling rows likewise show val_holdout scores, not CV selection scores.",
        "S5", "S5",
    )

    # Table S6: Exploratory extra feature pairs (ActSite, Disulfid, ZnBind) + B8/ECO/B1-B4
    ts6_hdr = ["Pair (OR; n_AB)", "Probe", "L", "MAIN [95% CI]", "Δ_single", "B8 (MAIN−B8)", "ECO269", "Status"]
    ts6_rows = []
    for x in m["extra_pairs"]:
        pr, pb = x["pair"], x["probe"]
        b8r = next(z for z in m["s7b_b8_eco"]["rows"] if z["pair"] == pr and z["probe"] == pb)
        verdict_short = "Pass (expl.)" if m["s7b_rec"]["pair_verdicts"][pr]["verdict"] == "Case2_both_decodable_exploratory" else "FAIL Δ*"
        b8_str = f"{f4(b8r['b8_test_auroc'])} ({sf4(b8r['main_minus_b8_point'])})"
        if pr == "ZnBind_x_TM" and pb == "A":
            b8_str = f"{f4(b8r['b8_test_auroc'])}† (inv=0.6693)"
        ts6_rows.append([
            f"{pr} ({f3(x['cooccurrence_or'])}; {int(x['n_test_AB'])})", pb, f"L{int(x['selected_layer'])}",
            f"{f4(x['test_auroc'])} [{f4(x['test_ci_low'])}, {f4(x['test_ci_high'])}]",
            sf4(x["delta_vs_single"]), b8_str, f"{int(b8r['ab_exp_269_n'])} ({pct1(b8r['ab_exp_269_frac'])})", verdict_short,
        ])
    ts6_md, ts6_tex = build_table_md_and_tex(
        ts6_hdr, ts6_rows, "lclrrlrl",
        "Exploratory evaluation of three additional pure-30%-cluster feature pairs (500 matched Neither controls each). *ZnBind_x_TM Probe A failed the internal transfer-delta criterion (Δ=−0.0710). †ZnBind B8=0.3307 reflects inverted sign under distribution shift (1−AUROC=0.6693, gap +0.2145). Cross-pair B8 gaps are unpaired exploratory comparisons.",
        "S6", "S6",
    )

    # Table S7: OSF v1 locality-gradient complete controls, sensitivity, and ECO/cluster summary
    ts7_hdr = ["Pair", "Probe", "Control / Sensitivity", "Value", "Ref / SD*", "Δ / Range*", "Details"]
    ts7_rows = [
        [x["pair"], x["probe"], x["control"], f4(x["value"]), f4(x["ref_or_ctx"]), sf4(x["delta"]), str(x["note"])]
        for x in m["ext_gradient"]["controls_and_sensitivity"]
    ]
    ts7_md, ts7_tex = build_table_md_and_tex(
        ts7_hdr, ts7_rows, "lclrrrl",
        "Complete OSF v1 locality-gradient confounding controls and sensitivity analyses across CARBOHYD_Nlinked × SP (primary) and COILED × TM (secondary), belonging to the OSF v1 Q18 secondary family (BH-FDR not executed; Deviation #14; all rows here are exploratory and unadjusted). ECO:0000269 subset rows (n=245/side under frozen Q9 rule from pre-registered n=398, Deviation #6) test only AB vs Context Δ sign consistency; bleed-tier consistency on this subset was not computed and no δ=0.01 TOST applies. *For five_seed_test_AB rows, 'Ref / SD*' is the 5-seed test_AB SD and 'Δ / Range' is max−min spread. For perm200_selectivity rows, ext_step3_gradient.py permuted sequence-level training labels on main.trainval with frozen best_alpha and max_iter=300 (without convergence logging or re-tuning) and scored val_holdout: Value is val_true AUROC minus mean permuted val AUROC, 'Ref / SD*' is mean permuted val AUROC, and 'Δ / Range' is the SD across 200 permutations. This is a fixed-alpha post-hoc control distinct from the full-pipeline cluster label-shuffle B6 (mean 0.5003/0.5010). QC flag: for CARBOHYD Probe A the permuted mean was 0.5213 (SD 0.0297, perm_max 0.5889, ~10 SE above 0.50), an unresolved null-distribution anomaly (not explained by finite-sample fluctuation alone); this row's selectivity (0.4487) is therefore treated as descriptive QC output only and not used for inferential claims.",
        "S7", "S7", tight=True,
    )

    # Table S8: OSF v1 complete LEACE/Rank-1 dose-response + random control summary
    # Align alpha=1.0 CIs with Table 3 (erasure_summary.csv) without mutating frozen CSVs
    es_align_map = {
        (row["feature"], "leace" if row["condition"] == "leace_a1.0" else "rank1"): row
        for _, row in es_df[es_df["condition"].isin(["leace_a1.0", "rank1_a1.0"])].iterrows()
    }
    er_df = pd.DataFrame(m["ext_erasure"]["random_controls"])
    ts8_hdr = ["Feature", "Method / Control", "α / n", "Mean ΔΔlogp", "95% CI", "90% CI", "Note"]
    ts8_rows = []
    for x in m["ext_erasure"]["dose_response"]:
        ts8_rows.append([
            x["feature"], f"Dose: {x['method']}", f"{float(x['alpha']):.1f} (n={int(x['n_prot'])})",
            sf5(x["mean_ddlogp"]), f"[{sf5(x['ci95_lo'])}, {sf5(x['ci95_hi'])}]", f"[{sf5(x['ci90_lo'])}, {sf5(x['ci90_hi'])}]",
            ("within ±0.03" if abs(float(x["mean_ddlogp"])) <= 0.03 else "exceeds ±0.03") + ("; sens. CI" if x["method"] == "leace" and float(x["alpha"]) == 1.0 else ""),
        ])
    for feat in ("SP", "TM"):
        rr = es_df[(es_df["feature"] == feat) & (es_df["condition"] == "resid_rank1_a1")].iloc[0]
        ts8_rows.append([
            feat, "Control: residual dir. (Rank-1)", f"1.0 (n={int(rr['n_prot'])})",
            sf5(rr["mean_ddlogp"]), f"[{sf5(rr['ci95_lo'])}, {sf5(rr['ci95_hi'])}]", f"[{sf5(rr['ci90_lo'])}, {sf5(rr['ci90_hi'])}]", "control (residual dir.)",
        ])
    for feat in ("SP", "TM"):
        for kind in ("rand_iso", "rand_orth"):
            vv = er_df[(er_df["feature"] == feat) & (er_df["kind"] == kind)]["mean_ddlogp"].to_numpy(dtype=float)
            ts8_rows.append([
                feat, f"Control: {kind}", f"20 dirs",
                sf5(vv.mean()), f"min={sf5(vv.min())}, max={sf5(vv.max())}", f"P95(|x|)={f5(np.percentile(np.abs(vv), 95))}", "random direction null",
            ])
    ts8_md, ts8_tex = build_table_md_and_tex(
        ts8_hdr, ts8_rows, "lllrrrl",
        f"Complete OSF v1 Layer-8 erasure dose-response table (α ∈ {{0.5, 1.0, 1.5, 2.0}}) and random-direction summary distributions (4 summary rows below: 20 norm-matched isotropic + 20 orthogonal directions per feature, i.e., 40 per feature and 80 total; all 80 individual means/CIs are in erasure_random_controls.csv; exact +0.0000 cross-device parity on direction validation). Intervals in this table are the original 95% and 90% CIs from erasure_dose_response.csv and are retained as sensitivity intervals (marked sens. CI for α=1.0 LEACE rows); they also form the shaded bands in Fig. 3a. Table S16 is the canonical α=1.0 endpoint table, reporting CIs from erasure_summary.csv (also plotted in Fig. 3b). The two interval sets are NOT independent bootstrap estimates: both come from the same ext_step4_erasure.py::summarize_erasure run on the same checkpoint data, with identical α=1.0 point estimates but different sequential Monte Carlo draws from one shared np.random.default_rng(742) stream (seed = {ci_prov['seed']}, MAIN_SEED 42 + 700; {ci_prov['n_boot']:,} paired cluster-bootstrap draws). Within that shared stream, features iterate in sorted order (SP then TM) and method/dose loops at α = 0.5, 1.0, 1.5, 2.0 consume draws before the summary α=1.0 draw, so the sensitivity intervals are the dose-loop draws and the canonical intervals are later draws in the same stream. Example α=1.0 comparisons (mean; canonical 95% CI vs sensitivity 95% CI): SP w_res {ci_ep_sp['point']:.5f}, [{ci_ep_sp['canonical_ci95'][0]:.5f}, {ci_ep_sp['canonical_ci95'][1]:.5f}] vs [{ci_ep_sp['sensitivity_ci95'][0]:.5f}, {ci_ep_sp['sensitivity_ci95'][1]:.5f}]; TM {ci_ep_tm['point']:.5f}, [{ci_ep_tm['canonical_ci95'][0]:.5f}, {ci_ep_tm['canonical_ci95'][1]:.5f}] vs [{ci_ep_tm['sensitivity_ci95'][0]:.5f}, {ci_ep_tm['sensitivity_ci95'][1]:.5f}]. The original script recorded no run_id; {ci_prov['run_locator']} is a deterministic post-hoc provenance locator (script SHA-256 + checkpoint SHA-256 + seed 742 + draw order), not an original logged run ID (full hashes in Note S3). Point estimates and all frozen values are unchanged. Residual-direction Rank-1 controls (resid_rank1_a1) are listed at α=1.0.",
        "S8", "S8", tight=True,
    )

    # Table S9: Stage 9 ProtT5-XL cross-family replication summary (layer scan, E1-E4, bleed, ESM-2 alpha sensitivity)
    ts9_hdr = ["Analysis", "Probe", "Endpoint / Condition", "n_pos / n_neg", "AUROC [95% CI]", "Δ / Note"]
    ts9_rows = []
    for x in m["stage9_t5"]["layer_scan"]:
        sel_mark = " (frozen)" if int(x["layer"]) == int(m["stage9_t5"]["frozen_layers"]["frozen_layer"][x["probe"]]) else ""
        ts9_rows.append(["Layer scan", x["probe"], f"L{int(x['layer'])}{sel_mark}, α={float(x['best_alpha']):g}", str(int(x["n_trainval"])), f"{f4(x['cv_mean_auroc'])} (CV)", "5-fold trainval"])
    for x in m["stage9_t5"]["e1_e2"]:
        if x["regime"] == "optimal_50_50" and x["model"] in ("MAIN_prott5", "B8_hydro_window", "B2_composition", "B3_shuffle_T5"):
            ds = "—" if pd.isna(x["diff_main_minus_base"]) else f"MAIN−base={sf4(x['diff_main_minus_base'])} [{sf4(x['diff_ci_lo'])}, {sf4(x['diff_ci_hi'])}]"
            ts9_rows.append(["E1/E2 opt 50/50", x["probe"], f"{x['comparison']} ({x['model']})", f"{int(x['n_pos'])} / {int(x['n_neg'])}", f"{f4(x['auroc'])} [{f4(x['ci_lo'])}, {f4(x['ci_hi'])}]", ds])
    for x in m["stage9_t5"]["e3"]:
        if x["endpoint"] == "E3_bleed_other_vs_Nval":
            ts9_rows.append(["E3 bleed", x["probe"], "other 1-feat vs Nval", f"{int(x['n_pos'])} / {int(x['n_neg'])}", f"{f4(x['auroc'])} [{f4(x['ci_lo'])}, {f4(x['ci_hi'])}]", f">thr={float(x['pos_gt_thr_pct']):.1f}%"])
        elif x["regime"] == "full" and x["model"] in ("MAIN_prott5", "B8_hydro_window"):
            ds = "—" if pd.isna(x["diff_main_minus_base"]) else f"MAIN−B8={sf4(x['diff_main_minus_base'])} [{sf4(x['diff_ci_lo'])}, {sf4(x['diff_ci_hi'])}]"
            ts9_rows.append(["E3 AB vs Nte", x["probe"], f"full ({x['model']})", f"{int(x['n_pos'])} / {int(x['n_neg'])}", f"{f4(x['auroc'])} [{f4(x['ci_lo'])}, {f4(x['ci_hi'])}]", ds])
    for x in m["stage9_t5"]["e4"]:
        if (x["neg_group"] in ("B_only_val", "A_only_val") and x["arm"] in ("orig_AB", "sham_ab_gs", "excise_TM_gs", "excise_SP_gs", "excise_BOTH_gs")) or (x["neg_group"] == "Neither_gs_both_len"):
            ds = "—" if pd.isna(x["delta_orig_minus_arm"]) else f"drop={sf4(x['delta_orig_minus_arm'])} [{sf4(x['delta_ci_lo'])}, {sf4(x['delta_ci_hi'])}]"
            ts9_rows.append(["E4 GS excision", x["probe"], f"{x['arm']} vs {x['neg_group']}", f"{int(x['n_pos'])} / {int(x['n_neg'])}", f"{f4(x['auroc'])} [{f4(x['ci_lo'])}, {f4(x['ci_hi'])}]", ds])
    for x in m["stage9_t5"]["esm2_alpha_sens"]:
        ts9_rows.append(["ESM-2 α sens.", x["probe"], f"{x['alpha_grid']} (α*={float(x['best_alpha']):g})", f"opp {int(x['opposing_opt50_n_pairs'])}", f"{f4(x['test_AB_vs_Neither_auroc'])} (E3)", f"opp={f4(x['opposing_opt50_auroc'])}"])
    ts9_md, ts9_tex = build_table_md_and_tex(
        ts9_hdr, ts9_rows, "lclrrl",
        "Complete ProtT5-XL-U50 cross-family replication summary (Rostlab/prot_t5_xl_half_uniref50-enc @ 94a6abc0, Colab T4 float32 after fp16 L12/L18 overflow fallback; frozen A=L6, B=L6; pre-specified verdict: FULL_REPLICATION) plus exploratory ESM-2 L8 expanded alpha-grid sensitivity.",
        "S9", "S9", tight=True,
    )

    # Table 4 (MAIN): Independent structural (OPM) & experimental (ECO:0000269) validation + TOST
    t4_hdr = ["Independent Cohort (n; max|SMD|)", "Pr.", "ESM-2 (α≤100 / α=1000)", "ProtT5 / Ankh", "SmallCNN / B8 / B2", "Confirmatory Outcome (TOST / Holm)"]
    def _p2_line(cname: str, pr: str, lbl: str):
        e1 = s11_p2_map[(cname, pr, "ESM2_L8_a100")]
        e2 = s11_p2_map[(cname, pr, "ESM2_L8_a1000")]
        pt = s11_p2_map[(cname, pr, "ProtT5_L6")]
        ak = s11_p2_map[(cname, pr, "Ankh_L12_L24")]
        cn = s11_p2_map[(cname, pr, "SmallCNN_onehot")]
        b8 = s11_p2_map[(cname, pr, "B8_hydro_window")]
        b2 = s11_p2_map[(cname, pr, "B2_composition")]
        tb8 = "NOT_EQUIV" if e1["tost_B8_d01"] == "NOT_EQUIVALENT" else ("EQUIV" if e1["tost_B8_d01"] == "EQUIVALENT" else "NOT_CLAIMED")
        tcn = "NOT_EQUIV" if e1["tost_CNN_d01"] == "NOT_EQUIVALENT" else ("EQUIV" if e1["tost_CNN_d01"] == "EQUIVALENT" else "NOT_CLAIMED")
        fa = f3 if cname == "C4_AB_OPM_TM_x_SP_vs_PDB_Neither" else f4
        return [lbl, pr, f"{fa(e1['auroc'])} / {fa(e2['auroc'])}", f"{fa(pt['auroc'])} / {fa(ak['auroc'])}", f"{fa(cn['auroc'])} / {fa(b8['auroc'])} / {fa(b2['auroc'])}", f"vs B8: {tb8}; vs CNN: {tcn}"]

    def _p1_line(cname: str, pr: str, lbl: str):
        e1 = s11_p1_map[(cname, pr, "ESM2_L8_a100")]
        e2 = s11_p1_map[(cname, pr, "ESM2_L8_a1000")]
        pt = s11_p1_map[(cname, pr, "ProtT5_L6")]
        ak = s11_p1_map[(cname, pr, "Ankh_L12_L24")]
        cn = s11_p1_map[(cname, pr, "SmallCNN_onehot")]
        b8 = s11_p1_map[(cname, pr, "B8_hydro_window")]
        b2 = s11_p1_map[(cname, pr, "B2_composition")]
        ps = [float(x["p_vs_B8_holm"]) for x in (e1, e2, pt, ak)]
        if all(p == 0.0 for p in ps):
            p_str = "all 4 PLMs p_H vs B8 = 0.0"
        else:
            p_str = f"p_H vs B8: {'/'.join(f_holm(v) for v in ps)}"
        fa = f3 if cname in ("C4_OPP_A_AB_OPM_vs_SP_ECO269", "C4_OPP_B_AB_OPM_vs_OPM_TM_only") else f4
        return [lbl, pr, f"{fa(e1['auroc'])} / {fa(e2['auroc'])}", f"{fa(pt['auroc'])} / {fa(ak['auroc'])}", f"{fa(cn['auroc'])} / {fa(b8['auroc'])} / {fa(b2['auroc'])}", p_str]

    def _p3_line(cname: str, pr: str, lbl: str):
        e1 = s11_p3_map[(cname, pr, "ESM2_L8_a100")]
        e2 = s11_p3_map[(cname, pr, "ESM2_L8_a1000")]
        pt = s11_p3_map[(cname, pr, "ProtT5_L6")]
        ak = s11_p3_map[(cname, pr, "Ankh_L12_L24")]
        cn = s11_p3_map[(cname, pr, "SmallCNN_onehot")]
        b8 = s11_p3_map[(cname, pr, "B8_hydro_window")]
        b2 = s11_p3_map[(cname, pr, "B2_composition")]
        return [lbl, pr, f"{f4(e1['auroc'])} / {f4(e2['auroc'])}", f"{f4(pt['auroc'])} / {f4(ak['auroc'])}", f"{f4(cn['auroc'])} / {f4(b8['auroc'])} / {f4(b2['auroc'])}", f">thr: {pct1(e1['pos_gt_thr_pct']/100)} / {pct1(pt['pos_gt_thr_pct']/100)} (fail)"]

    def _p4_line(dk: str, lbl: str):
        e1 = s11_p4_map[(dk, "ESM2_L8_a100")]
        e2 = s11_p4_map[(dk, "ESM2_L8_a1000")]
        pt = s11_p4_map[(dk, "ProtT5_L6")]
        ak = s11_p4_map[(dk, "Ankh_L12_L24")]
        cn = s11_p4_map[(dk, "SmallCNN_onehot")]
        b8 = s11_p4_map[(dk, "B8_hydro_window")]
        b2 = s11_p4_map[(dk, "B2_composition")]
        return [lbl, "A", f"{pct1(e1['probeA_pred_pos_pct']/100)} / {pct1(e2['probeA_pred_pos_pct']/100)}", f"{pct1(pt['probeA_pred_pos_pct']/100)} / {pct1(ak['probeA_pred_pos_pct']/100)}", f"{pct1(cn['probeA_pred_pos_pct']/100)} / {pct1(b8['probeA_pred_pos_pct']/100)} / {pct1(b2['probeA_pred_pos_pct']/100)}", "tracks UniProt / hydro."]

    t4_rows = [
        _p2_line("C1_OPM_TM_vs_PDB_Neither", "A", f"C1: OPM TM vs PDB Neither (866; {f2(s11_pow_map['C1_OPM_TM_vs_PDB_Neither']['max_abs_smd_after'])})"),
        _p2_line("C2_SP_ECO269_vs_Swiss_Neither", "B", f"C2: SP ECO:269 vs Swiss N (Neither) (848; {f2(s11_pow_map['C2_SP_ECO269_vs_Swiss_Neither']['max_abs_smd_after'])})"),
        _p2_line("C4_AB_OPM_TM_x_SP_vs_PDB_Neither", "A", f"C4: AB OPM vs PDB Neither (302; {f2(s11_pow_map['C4_AB_OPM_TM_x_SP_vs_PDB_Neither']['max_abs_smd_after'])})"),
        _p2_line("C4_AB_OPM_TM_x_SP_vs_PDB_Neither", "B", f"C4: AB OPM vs PDB Neither (302; {f2(s11_pow_map['C4_AB_OPM_TM_x_SP_vs_PDB_Neither']['max_abs_smd_after'])})"),
        _p1_line("C3_OPP_OPM_TM_vs_SP_ECO269", "A", f"C3_OPP: OPM TM vs SP269 (928; {f4(s11_pow_map['C3_OPP_OPM_TM_vs_SP_ECO269']['max_abs_smd_after'])})"),
        _p1_line("C4_OPP_A_AB_OPM_vs_SP_ECO269", "A", f"C4_OPP_A: AB OPM vs SP269 (246; {f2(s11_pow_map['C4_OPP_A_AB_OPM_vs_SP_ECO269']['max_abs_smd_after'])})"),
        _p1_line("C4_OPP_B_AB_OPM_vs_OPM_TM_only", "B", f"C4_OPP_B: AB OPM vs OPM TM (294; {f2(s11_pow_map['C4_OPP_B_AB_OPM_vs_OPM_TM_only']['max_abs_smd_after'])})"),
        _p3_line("C3_BLEED_A_SP_ECO269_vs_Neither", "A", "Bleed A: SP ECO:269 vs Neither (848)"),
        _p3_line("C3_BLEED_B_OPM_TM_vs_PDB_Neither", "B", "Bleed B: OPM TM vs PDB Neither (866)"),
        _p4_line("OPMpos_Unineg", "Disagree: OPM+ / UniProt− pos. (486)"),
        _p4_line("OPMneg_Unipos", "Disagree: OPM− / UniProt+ pos. (1,344)"),
    ]
    t4_md, t4_tex = build_table_md_and_tex(
        t4_hdr, t4_rows, "lccccc",
        "Independent structural and experimental benchmark on zero-30%-cluster-overlap OPM transmembrane structures and experimental ECO:0000269 signal peptides (7,580-sequence union; sequences and negative pools still derive from UniProtKB/Swiss-Prot; all eight models frozen; OSF registration @@CITE_OSF2@@). Pre-specified precision gates restrict δ=0.01 TOST equivalence claims to cohorts meeting the n≥400 precision rule (C1, C2, C1a, C1_NOVEL, C2b); smaller cohorts C4 (n=302), C4_NOVEL (n=166), and C4b (n=114) that do not meet the n≥400 precision rule are labeled NOT_CLAIMED. The n≥400 rule was an empirical precision rule based on 90% CI width, not a formal power calculation. All four PLMs are NOT_EQUIVALENT to B8 on C1/C2 (frozen Holm p_vs_B8 = 0.0 on C1/C2, i.e., 0/2,000 bootstrap resamples on the smaller tail; two-sided raw tail proportion is 2 min(k_le0, k_ge0)/2000 with nonzero increment 0.001 and no plus-one correction, and Holm scaling preserves 0.0 — printed 0.0 is the verbatim frozen value, not a claim of exact zero probability) and formally EQUIVALENT to lightweight 3,065-parameter SmallCNN on C2 on the additive AUROC scale (δ=0.01; note ceiling effect near 1.0, where PLMs reduce 1−AUROC by 37%–54%). In P1 opposing rows, p_H values in the last column are vs B8 Holm p-values (ordered ESM-2 α≤100 / α=1000 / ProtT5 / Ankh), computed in the frozen file-pooled P1 Holm family of m = 12 matched four-PLM rows across C3_OPP, C4_OPP_A and C4_OPP_B in p1_opposing.csv. Holm adjustment in OSF v2 P1 was applied separately to the vs B8 and vs SmallCNN raw p columns over this same pooled m = 12 family (both raw and Holm columns retained in the CSV): vs SmallCNN, ProtT5 on C3_OPP (OPM TM vs SP269; Holm p = 0.460, raw p = 0.234) and Ankh on C4_OPP_A (Holm p = 0.460, raw p = 0.230) did not separate at p < 0.05 under either the Holm or raw value. Bleed rows report >thr% for ESM-2 α≤100 / ProtT5. Inline 95% CIs are omitted here; model AUROC 95% CIs, paired Δ vs B8 90% CIs, paired Δ vs SmallCNN 90% and 95% CIs, and TOST verdicts at δ = 0.01/0.005/0.02 for all 13 cohorts appear in Additional file 1: Table S14 (all three δ margins are applied to the same 90% CI, which is why Table S14 lists one 90% CI alongside δ-sensitivity verdicts). TOST uses inclusive bounds (lo ≥ −δ and hi ≤ δ). Differences are computed from unrounded AUROCs; residual covariate imbalance (max |SMD| 0.2110–0.2215 on C1/C2 and 0.19–0.23 across C1/C2/C4 subcohorts; C3_OPP 0.0766) makes PLM margins suggestive rather than confirmatory. OSF v2 secondary BH-FDR was not executed (Deviation #14); non-TOST/non-Holm contrasts are exploratory/unadjusted.",
        "2", "2", use_tabularx=True,
        col_spec=r">{\raggedright\arraybackslash}p{4.0cm}c>{\centering\arraybackslash}p{2.3cm}>{\centering\arraybackslash}p{2.1cm}>{\centering\arraybackslash}p{2.65cm}L",
        font_cmd="\\scriptsize", tabcolsep_pt=2.4, midrules_before={4, 7, 9},
    )

    # Table 5 (MAIN, Methods §5.1): Study design, evidence hierarchy, and confirmatory protocol summary
    t5_hdr = ["Evidence Tier", "Study Component", "Provenance & Freeze", "Homology & Covariate Control", "Multiplicity / Decision Rule"]
    t5_rows = [
        ["Prospective OSF v2 (Confirmatory)", "Independent OPM TM & ECO:0000269 SP single-shot audit (7,580 seqs)", "Public OSF timestamp (2026-12-26; 8tbes); zero retraining", "Zero 30%-cluster overlap with dev splits; 1:1 matched cohorts", "Holm on matched four-PLM rows pooled per file (P1 m=12, P2 m=44; separate p_vs_B8_holm and p_vs_SmallCNN_holm columns; pooled vs per-cohort boundary not uniquely fixed in OSF); TOST δ=0.01 restricted to n≥400; secondary BH-FDR not executed (Deviation #14; Note S6)"],
        ["Prospective OSF v1 (Confirmatory)", "Feature-locality gradient (Glyc×SP, Coil×TM) & Layer-8 LEACE", "OSF public timestamp (2026-12-25T14:24:20Z; kxhsp; public=True verified 2026-12-28); 25-Q template", "Pure 30% clusters; max|SMD|<0.0001; ECO:0000269 n=245 check", "Holm across 4 primary tests (confirmed); secondary Q18 BH-FDR NOT executed (Deviation #14 addendum); ±0.03 bystander vs −0.10 usage gate (Notes S1–S3)"],
        ["Locally Frozen Plans (Pre-specified)", "Primary TM×SP audit (ESM-2) & cross-family ProtT5-XL / Ankh-base", "Local Git commits prior to initial held-out test (Notes S1, S4–S5; test_AB later reused ~70 times)", "Pure 30% clusters; 50/50 caliper matching; −s 7.5 NN check", "2,000 paired cluster bootstraps; explicit opposing & excision gates"],
        ["Exploratory / Post-hoc Diagnostics", "B8, SmallCNN, Res-L8, X-LEACE, error analysis, extra pairs (ActSite/Disulfid/ZnBind)", "Fit strictly on training clusters; zero tuning on test set", "Pure 30% clusters; optimal 1:1 50/50 matching", "Unadjusted CIs & Mann–Whitney / Fisher tests; labeled exploratory (Notes S2, S5)"],
        ["Queued Prospective (Track A)", "Post-2026_04 temporal blind Swiss-Prot validation", "Pre-specified in OSF v2 (8tbes); pending UniProt release", "Zero 30%-cluster overlap with 2026_04; n_AB ≥ 200 gate", "Same single-shot Holm + TOST pipeline upon release"],
    ]
    t5_md, t5_tex = build_table_md_and_tex(
        t5_hdr, t5_rows, "lllll",
        "Evidence hierarchy separating prospectively OSF-registered single-shot confirmatory tests, locally pre-specified plans, and post-hoc exploratory diagnostics across the study. Full commit SHAs, dataset SHA-256 checksums, and the complete deviation ledger appear in Additional file 1: Notes S1 and S4–S6: 17 historical rows in the deviation log file map transparently to 16 numbered deviations (#1–#12 = rows 1–12; #13 combines the two 2026-12-26 OSF v2 Track B rows on 7,580-sequence extraction scope and local M2 MPS platform; #14–#16 added 2026-12-28 cover BH-FDR non-execution, OPM-only label sourcing, and SmallCNN non-parameter-matching).",
        "S17", "S17", use_tabularx=True,
        col_spec=r">{\raggedright\arraybackslash}p{2.4cm}>{\raggedright\arraybackslash}p{3.4cm}>{\raggedright\arraybackslash}p{3.0cm}>{\raggedright\arraybackslash}p{3.0cm}L",
        font_cmd="\\scriptsize", tabcolsep_pt=2.8, midrules_before={2, 3, 4},
    )

    # Table S10: Ankh-base full replication summary
    ts10_hdr = ["Analysis", "Probe", "Endpoint / Condition", "n_pos / n_neg", "AUROC [95% CI]", "Δ / Note"]
    ts10_rows = []
    for x in m["stage10_ankh"]["layer_scan"]:
        sm = " (frozen)" if int(x["layer"]) == int(ankh_rec["frozen_layers"][x["probe"]]) else ""
        ts10_rows.append(["Layer scan", x["probe"], f"L{int(x['layer'])}{sm}, α={float(x['best_alpha']):g}", str(int(x["n_trainval"])), f"{f4(x['cv_mean_auroc'])} (CV)", "5-fold trainval"])
    for x in m["stage10_ankh"]["e1_e2"]:
        if x["regime"] == "optimal_50_50" and x["model"] in ("MAIN_ankh", "B8_hydro_window", "B2_composition", "B3_shuffle_Ankh"):
            ds = "—" if pd.isna(x["diff_main_minus_base"]) else f"MAIN−base={sf4(x['diff_main_minus_base'])} [{sf4(x['diff_ci_lo'])}, {sf4(x['diff_ci_hi'])}]"
            ts10_rows.append(["E1/E2 opt 50/50", x["probe"], f"{x['comparison']} ({x['model']})", f"{int(x['n_pos'])} / {int(x['n_neg'])}", f"{f4(x['auroc'])} [{f4(x['ci_lo'])}, {f4(x['ci_hi'])}]", ds])
    for x in m["stage10_ankh"]["e3"]:
        if x["endpoint"] == "E3_bleed_other_vs_Nval":
            ts10_rows.append(["E3 bleed", x["probe"], "other 1-feat vs Nval", f"{int(x['n_pos'])} / {int(x['n_neg'])}", f"{f4(x['auroc'])} [{f4(x['ci_lo'])}, {f4(x['ci_hi'])}]", f">thr={float(x['pos_gt_thr_pct']):.1f}%"])
        elif x["regime"] == "full" and x["model"] in ("MAIN_ankh", "B8_hydro_window"):
            ds = "—" if pd.isna(x["diff_main_minus_base"]) else f"MAIN−B8={sf4(x['diff_main_minus_base'])} [{sf4(x['diff_ci_lo'])}, {sf4(x['diff_ci_hi'])}]"
            ts10_rows.append(["E3 AB vs Nte", x["probe"], f"full ({x['model']})", f"{int(x['n_pos'])} / {int(x['n_neg'])}", f"{f4(x['auroc'])} [{f4(x['ci_lo'])}, {f4(x['ci_hi'])}]", ds])
    for x in m["stage10_ankh"]["e4"]:
        if (x["neg_group"] in ("B_only_val", "A_only_val") and x["arm"] in ("orig_AB", "sham_ab_gs", "excise_TM_gs", "excise_SP_gs", "excise_BOTH_gs")) or (x["neg_group"] == "Neither_gs_both_len" and x["arm"] == "excise_BOTH_gs"):
            ds = "—" if pd.isna(x["delta_orig_minus_arm"]) else f"drop={sf4(x['delta_orig_minus_arm'])} [{sf4(x['delta_ci_lo'])}, {sf4(x['delta_ci_hi'])}]"
            ts10_rows.append(["E4 GS excision", x["probe"], f"{x['arm']} vs {x['neg_group']}", f"{int(x['n_pos'])} / {int(x['n_neg'])}", f"{f4(x['auroc'])} [{f4(x['ci_lo'])}, {f4(x['ci_hi'])}]", ds])
    for _pr, _k in (("L12", "cos_wA_wB_shared_L12"), ("L24", "cos_wA_wB_shared_L24")):
        ts10_rows.append(["Weight cosine", "A vs B", f"Shared-layer weight cosine at {_pr} (probe alpha A={ankh_rec['best_alpha']['A']:g}, B={ankh_rec['best_alpha']['B']:g})", "—", f4(ankh_rec['cos_wA_wB'][_k]), "cos(w_A, w_B) at shared layer"])
    ts10_md, ts10_tex = build_table_md_and_tex(
        ts10_hdr, ts10_rows, "lclrrl",
        "Complete Ankh-base third-family replication summary (ElnaggarLab/ankh-base @ d99cb6b9, Colab T4 float32 mandatory due to L36=406,842 > fp16 max; frozen A=L12/48, B=L24/48; unified α∈{0.01..10000}; verdict: PARTIAL_REPLICATION because SP E4 drop=0.0808 failed the 0.20 gate; GS-artifact AUROC=0.6160/0.7697 on Neither).",
        "S10", "S10", tight=True,
    )

    # Table S11: SmallCNN (3,065 params) full summary
    ts11_hdr = ["Endpoint", "Probe", "Model / Regime", "n_pos / n_neg", "AUROC [95% CI]", "Other − CNN [95% CI] / Note"]
    ts11_rows = []
    for x in m["stage10_small_cnn"]["e3"]:
        if x["regime"] in ("full", "optimal_50_50", "val_50_50"):
            dstr = f">thr={float(x['pos_gt_thr_pct']):.1f}%" if pd.isna(x["other_minus_cnn"]) else f"{sf4(x['other_minus_cnn'])} [{sf4(x['diff_ci_lo'])}, {sf4(x['diff_ci_hi'])}]"
            ts11_rows.append([x["endpoint"], x["probe"], f"{x['model']} ({x['regime']})", f"{int(x['n_pos'])} / {int(x['n_neg'])}", f"{f4(x['auroc'])} [{f4(x['ci_lo'])}, {f4(x['ci_hi'])}]", dstr])
    for x in m["stage10_small_cnn"]["e1_e2"]:
        if x["regime"] == "optimal_50_50":
            dstr = "—" if pd.isna(x["other_minus_cnn"]) else f"{sf4(x['other_minus_cnn'])} [{sf4(x['diff_ci_lo'])}, {sf4(x['diff_ci_hi'])}]"
            ts11_rows.append([x["comparison"], x["probe"], f"{x['model']} (opt 50/50)", f"{int(x['n_pos'])} / {int(x['n_neg'])}", f"{f4(x['auroc'])} [{f4(x['ci_lo'])}, {f4(x['ci_hi'])}]", dstr])
    for x in m["stage10_small_cnn"]["e4"]:
        if (x["neg_group"] in ("B_only_val", "A_only_val") and x["arm"] in ("orig_AB", "excise_TM_gs", "excise_SP_gs")) or x["arm"] == "artifact_neither_gs_both":
            if x["arm"] == "artifact_neither_gs_both":
                auc_str = f"{f4(x['auroc'])} (point est.)"
                dstr = "GS edit artifact"
            elif x["arm"] == "orig_AB":
                auc_str = f"{f4(x['auroc'])} [{f4(x['ci_lo'])}, {f4(x['ci_hi'])}]"
                dstr = "— (unablated)"
            else:
                auc_str = f"{f4(x['auroc'])} [{f4(x['ci_lo'])}, {f4(x['ci_hi'])}]"
                dstr = f"drop={sf4(x['delta_orig_minus_arm'])} [{sf4(x['delta_ci_lo'])}, {sf4(x['delta_ci_hi'])}]"
            ts11_rows.append(["E4 excision", x["probe"], f"{x['arm']} vs {x['neg_group']}", f"{int(x['n_pos'])} / {int(x['n_neg'])}", auc_str, dstr])
    ts11_md, ts11_tex = build_table_md_and_tex(
        ts11_hdr, ts11_rows, "lclrrl",
        f"Complete lightweight SmallCNN baseline summary (architecture Conv1d(20, C, k=19, pad=9) -> ReLU -> masked mean||max -> Dropout(0.1) -> Linear(2C, 1); 3,065 params at C=8 vs 1,281 ESM-2 / 1,025 ProtT5 / 769 Ankh linear probes; trained from scratch on main.trainval). Here C is the Conv1d output channel width (channels), not a regularization parameter; kernel size is 19 with symmetric padding 9. Model selection maximized 5-fold StratifiedGroupKFold OOF AUROC on main.trainval (4,000 sequences per probe) over C∈{{4,8}} and weight_decay∈{{1e-4,1e-3,1e-2}} (first in grid order on exact ties); both probes selected C=8 and weight_decay=1e-3 (OOF AUROC {cnn_bc['A']['cv_oof_auroc']:.4f} for A and {cnn_bc['B']['cv_oof_auroc']:.4f} for B). Fold models used seeds 42–46 (42 + fold_index); MCC-optimal thresholds were computed on OOF probabilities and frozen before test evaluation; final main models were refit on full main.trainval with seed 42. Training used BCEWithLogitsLoss, AdamW (lr=3e-3), cosine annealing, 25 epochs, and batch size 64. Seeds 0–4 were used only for post-selection stability assessment under the frozen configuration, never for hyperparameter selection. Non-parameter-matching implication: 3,065 vs 1,281 (~2.39×, ~2.4×), vs 1,025 ProtT5 (~2.99×) and 769 Ankh (~3.99×) parameters means SmallCNN comparisons cannot isolate pretraining from model capacity; C=4 (1,533 params) was closer to 1,281 but C=8 won on trainval OOF AUROC and was retained to avoid test-set tuning. Five-seed mean±SD: A E3=0.9889±0.0008, E1=0.8608±0.0049; B E3=0.9897±0.0005, E1=0.7183±0.0589 (distinct from the seed-42 single-refit point estimates 0.9894/0.9899 shown in E3 rows above). Rows marked (point est.) for artifact_neither_gs_both had no cluster-bootstrap interval recorded in the frozen e4_ab_excision summary and are not claimed to have CIs.",
        "S11", "S11", tight=True,
    )

    # Table S12: Residue-level L8 readout vs mean pooling + sequence-level cross-direction LEACE (A↔B)
    ts12_hdr = ["Analysis", "Pr. / Grid", "Condition", "n / Cohort", "Score / Orig→Erased", "Δ [95% CI]"]
    ts12_rows = []
    for x in m["stage10_residue_vs_mean"]["comparison"]:
        if x["endpoint"] in ("E1_opposing_opt50", "E3_AB_vs_Neither_full", "BLEED_other_vs_Nval") and x["model"] in ("res_max", "res_top15_mean", "res_top25_mean", "res_mean", "seq_mean_a100", "seq_mean_a1000"):
            ts12_rows.append([f"Res ({x['endpoint']})", x["probe"], x["model"], f"{int(x['n_pos'])}/{int(x['n_neg'])}", f"{f4(x['auroc'])} [{f4(x['ci_lo'])}, {f4(x['ci_hi'])}]", f"{sf4(x['delta_vs_seq_mean_a100'])} [{sf4(x['diff_ci_lo'])}, {sf4(x['diff_ci_hi'])}]"])
    for x in m["stage10_cross_erasure"]["cross_erasure"]:
        if x["relation"] in ("cross_causal", "same_manip_check") and x["method"] == "LEACE" and x["cohort"] in ("AB_vs_B_only_opt50", "AB_vs_A_only_opt50", "AB_vs_Neither_opt50"):
            ts12_rows.append(["X-LEACE", x["probe_grid"], f"erase {x['erased']} → meas {x['measured']}", x["cohort"], f"{f4(x['auroc_orig'])} → {f4(x['auroc_erased'])}", f"{sf4(x['delta_auroc'])} [{sf4(x['delta_ci_lo'])}, {sf4(x['delta_ci_hi'])}]"])
        elif x["probe_grid"] == "a100" and x["cohort"] == "AB_vs_B_only_opt50" and x["method"] in ("rand_orth_20dirs_mean", "rand_iso_20dirs_mean", "perm_LEACE_5draws") and x["measured"] == "A":
            ts12_rows.append(["X-LEACE ctrl", "a100", f"{x['method']} ({x['erased']})", "AB vs B_only 50", f"{f4(x['auroc_orig'])} → {f4(x['auroc_erased'])}", f"{sf5(x['delta_auroc'])} [{sf5(x['delta_ci_lo'])}, {sf5(x['delta_ci_hi'])}]"])
    ts12_md, ts12_tex = build_table_md_and_tex(
        ts12_hdr, ts12_rows, "lcllrr",
        "Residue-level ESM-2 L8 readout (38,095 TM / 31,576 SP tokens trained cross-protein on main.trainval positive spans vs Neither; cos(w_mean, w_res_cross)=0.2659/0.2506, larger than the Layer-8 LEACE within-protein AA-matched cos(w_mean, w_res_within)=0.0268/0.0206 because cross-protein training retains global sequence/AA contrast) vs sequence mean pooling, and post-hoc sequence-level cross-direction LEACE erasure (A↔B; fit strictly on main.trainval, cov residual ≤9.5e-15). In the cross-direction rows, grid keys a100 and a1000 denote the sequence-level cross-direction probe regularization parameter α_reg = 100 and α_reg = 1,000 (logistic probe alpha grid), whereas the erasure dose (strength) is α_erasure = 1.0 (full LEACE projection on ESM-2 layer-8 sequence-mean embeddings). All 20 orthogonal random-direction controls equal 0.00000 exactly.",
        "S12", "S12", tight=True,
    )

    # Table S13: Biological error analysis enrichment + 8 representative cases
    ts13_hdr = ["Cohort / Case", "Feature / ID", "Err / Grp", "Ok / Len", "Effect / TM·SP", "p / ESM(A,B)·T5(A,B)"]
    ts13_rows = []
    for p_idx, (ck, fk) in enumerate((
        ("B_only_ProbeA_FP_ESM2", "kd19_max"),
        ("B_only_ProbeA_FP_ESM2", "nt30_mean_kd"),
        ("B_only_ProbeA_FP_ESM2", "domain==Eukaryota"),
        ("B_only_ProbeA_FP_ProtT5", "nt35_max_hcore9"),
        ("B_only_ProbeA_FP_ProtT5", "loc==Membrane/Cell membrane"),
        ("A_only_ProbeB_FP_ESM2", "tm_sa_note_explicit"),
        ("A_only_ProbeB_FP_ESM2", "is_type2_sa_proxy (TM<=50aa or note)"),
        ("A_only_ProbeB_FP_ESM2", "first_tm_start"),
        ("A_only_ProbeB_FP_ESM2", "is_multi_pass (n_tm>=2)"),
        ("A_only_ProbeB_FP_ProtT5", "tm_sa_note_explicit"),
        ("AB_ProbeB_FN_ESM2", "first_tm_start"),
        ("AB_ProbeB_FN_ESM2", "is_multi_pass (n_tm>=2)"),
        ("AB_ProbeB_FN_ESM2", "domain==Bacteria"),
        ("AB_ProbeB_FN_ProtT5", "is_multi_pass (n_tm>=2)"),
    )):
        ex = enr_map[(ck, fk)]
        suf = "%" if ex["effect_unit"] == "odds_ratio" else ""
        effect_s = f"{f2(ex['effect'])} ({ex['effect_unit']})"
        if (ck, fk) == ("A_only_ProbeB_FP_ESM2", "tm_sa_note_explicit"):
            effect_s += f" [Woolf 95% CI {f2(or_ps['woolf_ci95'][0])}, {f2(or_ps['woolf_ci95'][1])}]"
        ts13_rows.append([ck, fk, f"{f2(ex['err_stat'])}{suf} (n={int(ex['n_err'])})", f"{f2(ex['ok_stat'])}{suf} (n={int(ex['n_ok'])})", effect_s, f"@@PVALT13{p_idx:03d}@@"])
    cases_start_idx = len(ts13_rows)
    for cx in m["stage10_error_analysis"]["top_cases"]:
        tm_s = "—" if pd.isna(cx["first_tm_start"]) else f"TM1@{int(cx['first_tm_start'])}"
        sp_s = "—" if pd.isna(cx["sp_len"]) else f"SP={int(cx['sp_len'])}"
        ts13_rows.append([cx["case_category"], f"{cx['accession']} ({cx['id']})", f"{cx['group']}/{cx['tax_domain']}", f"{int(cx['length'])} aa", f"{tm_s}; {sp_s}", f"E({f2(cx['esm_A_prob'])},{f2(cx['esm_B_prob'])}) T({f2(cx['t5_A_prob'])},{f2(cx['t5_B_prob'])})"])
    ts13_md, ts13_tex = build_table_md_and_tex(
        ts13_hdr, ts13_rows, "llcccr",
        "Post-hoc exploratory biological error-analysis enrichment (top block: Mann-Whitney U median differences / Fisher exact odds ratios with % rates, unadjusted for multiplicity) and 8 representative failure-mode proteins (bottom block, separated by midrule) on TM × SP. For odds-ratio rows, Fisher exact p-values are two-sided and unadjusted; only for the explicit Type II signal-anchor odds ratio (25.04) is the Woolf log-Wald 95% CI additionally reported, while the other odds-ratio rows do not carry CIs. For this explicit Type II signal-anchor row, the original sample OR (25.04) and two-sided Fisher exact p-value are unchanged; the Woolf 95% CI [7.33, 85.58] is derived from the frozen 2×2 counts a=21, b=104, c=3, d=372 (error rate 21/125 = 16.8% vs comparison rate 3/375 = 0.8%, n_err = 125, n_ok = 375). The complete 142-row enrichment table is provided as Table S18 (source: results/stage10_error_analysis/enrichment.csv).",
        "S13", "S13", tight=True, midrules_before={cases_start_idx},
    )
    for i, (ck, fk) in enumerate((
        ("B_only_ProbeA_FP_ESM2", "kd19_max"), ("B_only_ProbeA_FP_ESM2", "nt30_mean_kd"),
        ("B_only_ProbeA_FP_ESM2", "domain==Eukaryota"), ("B_only_ProbeA_FP_ProtT5", "nt35_max_hcore9"),
        ("B_only_ProbeA_FP_ProtT5", "loc==Membrane/Cell membrane"), ("A_only_ProbeB_FP_ESM2", "tm_sa_note_explicit"),
        ("A_only_ProbeB_FP_ESM2", "is_type2_sa_proxy (TM<=50aa or note)"), ("A_only_ProbeB_FP_ESM2", "first_tm_start"),
        ("A_only_ProbeB_FP_ESM2", "is_multi_pass (n_tm>=2)"), ("A_only_ProbeB_FP_ProtT5", "tm_sa_note_explicit"),
        ("AB_ProbeB_FN_ESM2", "first_tm_start"), ("AB_ProbeB_FN_ESM2", "is_multi_pass (n_tm>=2)"),
        ("AB_ProbeB_FN_ESM2", "domain==Bacteria"), ("AB_ProbeB_FN_ProtT5", "is_multi_pass (n_tm>=2)"),
    )):
        pv = enr_map[(ck, fk)]["p_value"]
        tok = f"@@PVALT13{i:03d}@@"
        assert tok in ts13_md and tok in ts13_tex
        ts13_md = ts13_md.replace(tok, fmt_sci_p(pv, "md"))
        ts13_tex = ts13_tex.replace(tok, fmt_sci_p(pv, "tex"))

    # Table S14: Complete OSF v2 Track B cohorts & TOST sensitivities (longtable, 0 Overfull hbox/vbox)
    ts14_hdr = ["Cohort (n; tier)", "Pr.", "Model", "AUROC [95% CI]", "Δ vs B8 [90% CI]", "Δ vs CNN [90% CI]", "Δ vs CNN [95% CI]", "TOST B8 (3 δ); CNN"]
    short_cohort = {
        "C1_OPM_TM_vs_PDB_Neither": "C1 OPM TM vs PDB N",
        "C1a_OPM_AlphaTM_vs_PDB_Neither": "C1a OPM AlphaTM vs PDB N",
        "C1_NOVEL_OPM_TM_vs_PDB_Neither": "C1_NOVEL OPM TM vs PDB N",
        "C2_SP_ECO269_vs_Swiss_Neither": "C2 SP ECO:269 vs Swiss N",
        "C2b_SP_ECO269_vs_PDB_Neither": "C2b SP ECO:269 vs PDB N",
        "C4_AB_OPM_TM_x_SP_vs_PDB_Neither": "C4 AB OPM vs PDB N",
        "C4_NOVEL_AB_OPM_x_SP_vs_PDB_Neither": "C4_NOVEL AB OPM vs PDB N",
        "C4b_AB_OPM_x_SP269_vs_PDB_Neither": "C4b AB OPM×SP269 vs PDB N",
        "C3_OPP_OPM_TM_vs_SP_ECO269": "C3_OPP OPM TM vs SP269",
        "C4_OPP_A_AB_OPM_vs_SP_ECO269": "C4_OPP_A AB OPM vs SP269",
        "C4_OPP_B_AB_OPM_vs_OPM_TM_only": "C4_OPP_B AB OPM vs TM",
        "C3_BLEED_A_SP_ECO269_vs_Neither": "P3 Bleed A: SP269 vs N",
        "C3_BLEED_B_OPM_TM_vs_PDB_Neither": "P3 Bleed B: OPM TM vs N",
    }
    short_model = {
        "ESM2_L8_a100": "ESM-2 (α≤100)",
        "ESM2_L8_a1000": "ESM-2 (α=1000)",
        "ProtT5_L6": "ProtT5 L6",
        "Ankh_L12_L24": "Ankh L12/24",
        "SmallCNN_onehot": "SmallCNN",
        "B8_hydro_window": "B8 KD win.",
        "B2_composition": "B2 AA comp.",
    }
    ts14_rows = []
    for df_key, sub_cohorts in (
        ("p2", ["C1_OPM_TM_vs_PDB_Neither", "C1a_OPM_AlphaTM_vs_PDB_Neither", "C1_NOVEL_OPM_TM_vs_PDB_Neither", "C2_SP_ECO269_vs_Swiss_Neither", "C2b_SP_ECO269_vs_PDB_Neither", "C4_AB_OPM_TM_x_SP_vs_PDB_Neither", "C4_NOVEL_AB_OPM_x_SP_vs_PDB_Neither", "C4b_AB_OPM_x_SP269_vs_PDB_Neither"]),
        ("p1", ["C3_OPP_OPM_TM_vs_SP_ECO269", "C4_OPP_A_AB_OPM_vs_SP_ECO269", "C4_OPP_B_AB_OPM_vs_OPM_TM_only"]),
        ("p3", ["C3_BLEED_A_SP_ECO269_vs_Neither", "C3_BLEED_B_OPM_TM_vs_PDB_Neither"]),
    ):
        for x in m["stage11_indep"][df_key]:
            if x["cohort"] in sub_cohorts and x["model"] in short_model:
                sh = lambda s: "EQ" if s == "EQUIVALENT" else ("NE" if s == "NOT_EQUIVALENT" else "NC")
                if df_key == "p3":
                    tstr = f">thr={float(x['pos_gt_thr_pct']):.1f}% ({str(x['bleed_tier']).split('_')[0]})"
                else:
                    b8_t = "— (ref.)" if x["model"] == "B8_hydro_window" else f"{sh(x['tost_B8_d01'])}/{sh(x['tost_B8_d005'])}/{sh(x['tost_B8_d02'])}"
                    cn_t = "— (ref.)" if x["model"] == "SmallCNN_onehot" else sh(x["tost_CNN_d01"])
                    tstr = f"{b8_t}; {cn_t}"
                if df_key == "p3":
                    cn90_s, cn95_s = f"{sf4(x['delta_vs_SmallCNN'])} [{sf4(x['dCNN_ci90_lo'])}, {sf4(x['dCNN_ci90_hi'])}]", f"[{sf4(x['dCNN_ci95_lo'])}, {sf4(x['dCNN_ci95_hi'])}]"
                else:
                    cn90_s, cn95_s = f"{sf4(x['delta_vs_SmallCNN'])} [{sf4(x['dCNN_ci90_lo'])}, {sf4(x['dCNN_ci90_hi'])}]", f"[{sf4(x['dCNN_ci95_lo'])}, {sf4(x['dCNN_ci95_hi'])}]"
                pt_s = "≥400" if "n>=400" in str(x["power_tier"]) else ("200–399" if "200<=n<400" in str(x["power_tier"]) else "<200")
                lbl_c = short_cohort[x["cohort"]].replace("SP269 vs N", "SP269 vs Swiss N")
                ts14_rows.append([f"{lbl_c} ({int(x['n_pos'])}; {pt_s})", x["probe"], short_model[x["model"]], f"{f4(x['auroc'])} [{f4(x['ci95_lo'])}, {f4(x['ci95_hi'])}]", f"{sf4(x['delta_vs_B8'])} [{sf4(x['dB8_ci90_lo'])}, {sf4(x['dB8_ci90_hi'])}]", cn90_s, cn95_s, tstr])
    ts14_md, ts14_tex = build_table_md_and_tex(
        ts14_hdr, ts14_rows, "lclrrrrl",
        "Complete OSF v2 Track B matched 50/50 cohort results and TOST sensitivity matrix (@@CITE_OSF2@@, 2026-12-26T09:10:36Z; single-shot confirmatory on these independent cohorts). Last column format is B8 triple then CNN code separated by semicolon: the three slash-separated codes for B8 correspond IN ORDER to δ = 0.01 / 0.005 / 0.02, and the code after the semicolon is CNN TOST at δ = 0.01. TOST codes: EQ=EQUIVALENT, NE=NOT_EQUIVALENT, NC=NOT_CLAIMED (n≥400 required for δ=0.01 equivalence); self-comparisons marked '— (ref.)'. All three B8 δ margins are applied to the SAME 90% CI shown in 'Δ vs B8 [90% CI]' (δ = 0.005 and 0.02 narrow or widen the margin, they do not recompute CI coverage); TOST rule is inclusive (ci90_lo ≥ −δ and ci90_hi ≤ δ). Paired Δ vs SmallCNN 90% and 95% CIs are printed in columns 6–7 for all rows (C2 PLM vs SmallCNN 90% CIs lie within ±0.01). Bleed cohorts (P3) report >thr% and bleed tier. Table 2 'C2 ... vs Neither' corresponds to Swiss-Prot Neither ('Swiss N' here); C2b uses 'PDB N'. P4 disagreement summary appears in Table 2. n≥400 is an empirical precision rule based on 90% CI width, not a formal power calculation. Raw bootstrap p (frozen script _boot_p_two_sided) equals 2 min(k_le0, k_ge0)/2000 with nonzero increment 0.001 and exact 0.0 when k = 0 (no plus-one correction); Holm values are the frozen file-pooled m = 12 (P1) and m = 44 (P2) values, reported verbatim from their frozen CSV columns. Secondary BH-FDR was not executed (Deviation #14).",
        "S14", "S14", tight=True, use_longtable=True,
        col_spec=r"p{2.8cm}p{0.4cm}p{1.5cm}p{2.2cm}p{2.1cm}p{2.1cm}p{1.9cm}p{1.8cm}",
    )

    # Table S18: complete 142-row biological error-analysis enrichment table
    ts18_hdr = ["Cohort", "Feature", "Test", "n_err", "n_ok", "Err stat", "Ok stat", "Effect", "Unit", "p"]
    ts18_rows = []
    for p_idx, x in enumerate(m["stage10_error_analysis"]["enrichment"]):
        ts18_rows.append([
            str(x["cohort"]).replace("_", " "), str(x["feature"]).replace("_", " ").replace("==", " ").replace("/", " / "), str(x["test"]).replace("_", " "),
            str(int(x["n_err"])), str(int(x["n_ok"])),
            f"{float(x['err_stat']):.4g}", f"{float(x['ok_stat']):.4g}", f"{float(x['effect']):+.4f}",
            str(x["effect_unit"]).replace("_", " "), f"@@PVALT18{p_idx:03d}@@",
        ])
    ts18_md, ts18_tex = build_table_md_and_tex(
        ts18_hdr, ts18_rows, "lllrrrrll",
        "Complete 142-row exploratory biological error-analysis enrichment table (Mann-Whitney U median differences / Fisher exact odds ratios with % rates, unadjusted for multiplicity; p-values formatted uniformly in scientific notation; source: results/stage10_error_analysis/enrichment.csv). For the Fisher exact signal-anchor odds ratio (OR = 25.04), cells are a=21, b=104, c=3, d=372 (21/125 = 16.8% vs 3/375 = 0.8%) with Woolf log-Wald 95% CI [7.33, 85.58] reported in Table S13.",
        "S18", "S18", tight=True, use_longtable=True, col_spec="p{2.6cm}p{2.7cm}lrrrrrll",
    )
    for p_idx, x in enumerate(m["stage10_error_analysis"]["enrichment"]):
        tok = f"@@PVALT18{p_idx:03d}@@"
        assert tok in ts18_md and tok in ts18_tex
        ts18_md = ts18_md.replace(tok, fmt_sci_p(x["p_value"], "md"))
        ts18_tex = ts18_tex.replace(tok, fmt_sci_p(x["p_value"], "tex"))

    # Table S19: public OSF field -> manuscript -> executed code -> deviation closure
    ts19_hdr = ["OSF field", "Registered item", "Manuscript location", "Executed script / output", "Deviation closure"]
    ts19_rows = [
        ["v2 72-49; 72-55", "Holm for P1/P2 (endpoints vs B8 and SmallCNN); BH-FDR for secondary analyses", "Main Methods, Results and Limitations; Tables 2 and S17", "P1 and P2 CSVs freeze raw p_vs_B8 and p_vs_SmallCNN plus Holm p_vs_B8_holm and p_vs_SmallCNN_holm (file-pooled matched PLM rows: P1 m=12 over 3 cohorts; P2 m=44 over 11 probe-cohort strata); P3 bleed CSVs have raw p only; no q values", "#14: documented 2026-12-28; OSF fixed Holm P1/P2 but not pooled vs per-cohort m unambiguously; frozen pooled Holm columns reported as-is without recomputation; non-Holm secondary contrasts exploratory/unadjusted"],
        ["v2 72-2; 72-4; 72-7", "OPM/PDBTM structure-derived TM labels", "Main Methods and Limitations; Note S6", "prep_pdbtm_opm.py: OPM bulk build only; PDBTM dry-run probe (1u19.xml)", "#15: PDBTM only dry-run XML probe (1u19.xml); bulk mapping unimplemented; 0 PDBTM labels; OPM-only TM pools; counterfactual n/AUROC unquantified"],
        ["v2 72-2; 72-4", "Parameter-matched small 1D-CNN", "Main Table 1 and Methods; Table S11", "SmallCNN script; run_record.json (SmallCNN run); trainval CV", "#16: C=8 Conv1d channels selected on trainval OOF AUROC; 3,065 vs 1,281 params (2.39-fold); run_record.json note label legacy"],
        ["v1 Q18 (field 72-55)", "BH-FDR q=0.05 for Floor/Motif/Skyline, conditional/opposing bleed, residue probes, 5-fold CV, ECO:0000269 subset", "Main Limitations and Methods 5.6; Tables S7, S15", "ext_step3_gradient.py; gradient_primary_summary.csv (raw p saved ONLY for 4 primary Holm tests); gradient_controls/bleed CSVs (no raw p columns)", "#14 addendum (2026-12-28): v1 BH-FDR non-execution previously omitted from #14 disclosure; categories WERE enumerated in Q18 unlike v2; raw bootstrap p not persisted for secondary contrasts so no post-hoc q back-filled; all v1 Q18 secondary contrasts downgraded to unadjusted exploratory"],
        ["v1 Q14 (H1c); Q9", "398 ECO:0000269 AB pairs; check Δ sign and bleed tier consistency only (no TOST)", "Main Results 2.3, Methods 5.2; Note S1 #6; Tables S7, S15", "ext_step3_gradient.py (ECO269 directional-only rows compute AB vs Context AUROC and sign match)", "#6 addendum (2026-12-28): realized n=245/245 after Q9 dedup (documented pre-evaluation); Δ sign consistency verified (both positive); subset bleed-tier endpoint NOT computed by script and reported as unexecuted; subset is also Q18 unadjusted secondary"],
        ["v2 72-49; 72-51", "meaningful Δ≥0.02 and 95% CI lower >0.005 for baselines including MAIN−SmallCNN", "Main Results 2.5 and Discussion 3.1; Note S6; Table S14", "stage11_eval_indep_labels.py (frozen SmallCNN difference and CI columns); checked in build_paper.py", "Previously omitted from main text; now explicitly evaluated: on C1 vs SmallCNN only ESM-2 α=1,000 meets Δ≥0.02 and CI-low>0.005 (1/4 PLMs); vs B8 all 4 meet it on C1. Threshold evaluation uses archived point estimate and 95% CI only, no new experiment"],
    ]
    ts19_md, ts19_tex = build_table_md_and_tex(
        ts19_hdr, ts19_rows, "lllll",
        "Traceability map from public OSF v1 and OSF v2 registered_meta fields and questions to manuscript statements, executed scripts/outputs, and dated deviation closure/addenda. Neither original OSF registration is rewritten. No raw p-value is altered and no post-hoc q-value is back-filled; the chosen BH-FDR closure for both OSF v1 and OSF v2 is explicit non-execution disclosure with exploratory downgrade. For row 3, the archived run_record.json note string (containing the word parameter-matched from the pre-execution plan) is a legacy pre-run label retained unaltered in the frozen JSON and superseded by the Deviation #16 disclosure here and in Note S6. All file and script names are abbreviated to short forms to ensure line wrapping.",
        "S19", "S19", tight=True, use_longtable=True, col_spec="p{1.7cm}p{2.7cm}p{2.9cm}p{4.3cm}p{4.0cm}",
    )

    # ==================== RENDER MAIN PAPER (BMC BIOINFORMATICS RESEARCH ARTICLE) ====================

    def render_main(mode: str) -> str:
        def citep(keys: list[str]) -> str:
            return "[" + "; ".join(f"@{k}" for k in keys) + "]" if mode == "md" else "\\citep{" + ", ".join(keys) + "}"

        def citet(key: str) -> str:
            return f"@{key}" if mode == "md" else f"\\citet{{{key}}}"

        def sec(lvl: int, title: str) -> str:
            if mode == "md":
                return f"{'#' * lvl} {title}\n"
            t_tex = _to_ascii_tex(title)
            return f"\\section{{{t_tex}}}\n" if lvl == 2 else f"\\subsection{{{t_tex}}}\n"

        tbl = {
            1: t1_md if mode == "md" else t1_tex,
            2: t4_md if mode == "md" else t4_tex,
        }

        def fig_ref(num: int, stem: str, cap: str, width: str = "0.97\\textwidth") -> str:
            if mode == "md":
                return f"![Fig. {num}. {cap}](figures/{stem}.png)\n"
            return "\n".join([
                "\\begin{figure}[htbp]",
                "\\centering",
                f"\\includegraphics[width={width}]{{figures/{stem}.pdf}}",
                f"\\caption{{{_tex_escape_text(cap)}}}",
                f"\\label{{fig:{num}}}",
                "\\end{figure}\n",
            ])

        ep_map = {(x["pair"], x["probe"]): x for x in m["extra_pairs"]}
        epb8_map = {(x["pair"], x["probe"]): x for x in m["s7b_b8_eco"]["rows"]}

        mdash = "—" if mode == "md" else "---"
        ndash = "–" if mode == "md" else "--"
        dash = ndash
        minus = "−" if mode == "md" else "$-$"
        times = "×" if mode == "md" else "$\\times$"

        title_text = (
            "High linear-probe accuracy overstates compositional representations in protein language models: "
            "baselines, concept erasure, and structural validation of mean-pooled background-trained probes"
        )
        kw_text = (
            "Protein language models, Linear probing, Cross-feature specificity, "
            "Label circularity, LEACE concept erasure, Structural validation, Equivalence testing"
        )
        parts = []
        if mode == "md":
            parts.append(f"""---
title: "{title_text}"
author: "Mamutijiang Saimaiti, Freie Universität Berlin, Fachbereich Biologie, Chemie, Pharmazie, Takustrasse 6, 14195 Berlin, Germany (Corresponding author: Mamutijiang Saimaiti; ORCID: 0009-0002-6208-058X; mamutijias02@zedat.fu-berlin.de)"
date: "December 28, 2026"
keywords: "{kw_text}"
bibliography: refs.bib
csl: vancouver.csl
---
""")
        else:
            parts.append(rf"""\documentclass[10pt,a4paper]{{article}}
\usepackage[utf8]{{inputenc}}
\usepackage[T1]{{fontenc}}
\usepackage{{textcomp}}
\usepackage{{microtype}}
\usepackage[margin=1.8cm]{{geometry}}
\usepackage{{amsmath,amssymb}}
\usepackage{{booktabs}}
\usepackage{{tabularx,array}}
\usepackage{{graphicx}}
\usepackage[font=small,labelfont=bf]{{caption}}
\usepackage{{xcolor}}
\definecolor{{academicblue}}{{HTML}}{{1B4F72}}
\usepackage[numbers,sort&compress]{{natbib}}
\usepackage{{hyperref}}
\hypersetup{{colorlinks=true,linkcolor=academicblue,citecolor=academicblue,urlcolor=academicblue}}
\newcolumntype{{L}}{{>{{\raggedright\arraybackslash}}X}}
\renewcommand{{\arraystretch}}{{1.15}}
\renewcommand{{\topfraction}}{{0.85}}
\renewcommand{{\bottomfraction}}{{0.85}}
\renewcommand{{\textfraction}}{{0.10}}
\renewcommand{{\floatpagefraction}}{{0.75}}
\emergencystretch=2em
\setlength{{\parskip}}{{3pt}}
\setlength{{\bibsep}}{{1.8pt}}
\title{{{title_text}}}
\author{{Mamutijiang Saimaiti \\ Freie Universit\"at Berlin, Fachbereich Biologie, Chemie, Pharmazie \\ Takustrasse 6, 14195 Berlin, Germany \\ Corresponding author: Mamutijiang Saimaiti \\ \texttt{{mamutijias02@zedat.fu-berlin.de}} $\cdot$ ORCID: \href{{https://orcid.org/0009-0002-6208-058X}}{{0009-0002-6208-058X}}}}
\date{{December 28, 2026}}
\begin{{document}}
\maketitle
""")

        # Structured BMC Bioinformatics Abstract (<= 350 words; Background / Results / Conclusions; zero internal IDs)
        w_mean_abs = "$w_{\\mathrm{mean}}$"
        abs_body = (
            f"**Background:** Linear probes on protein language models (PLMs) often reach near-perfect accuracy "
            f"on co-occurring membrane and secretory annotations, sometimes read as evidence of compositional "
            f"factorization. We tested this reading with single-feature-versus-background mean-pooled probes, "
            f"where dual-positive versus neither controls conflate biophysical shortcuts, bleed, and circularity.\n\n"
            f"**Results:** We audited frozen embeddings from three PLM families (ESM-2 650M, ProtT5-XL, Ankh-base) "
            f"against hydropathy (B8), a 3,065-parameter CNN (SmallCNN), residue readouts, linear concept erasure "
            f"(LEACE), and structural/experimental cohorts. ESM-2 reached {f4(pA['auroc'])} TM and {f4(pB['auroc'])} SP "
            f"on background negatives without exceeding B8 on TM ({f4(b8At['b8_auroc'])}) or SmallCNN overall, and all "
            f"families bled strongly on opposing single-feature proteins (TM Probe A bleed 0.8908{dash}0.9486). "
            f"Opposing-class controls isolated PLM gains over B8 (TM {tm_gain_min} to {tm_gain_max}; "
            f"SP {sp_gain_min} to {sp_gain_max}; expanded ESM-2 α grid exploratory). Along a locality gradient, "
            f"*N*-linked glycosylation fell from {f4(r['gp_carb_A']['main_test_auroc'])} against background to "
            f"{f4(r['gb_carb_A_opp']['auroc'])} against unglycosylated secreted proteins (−0.1946 below context). "
            f"At layer 8, mean-pooled and residue directions were nearly orthogonal (cosine 0.0268 TM, 0.0206 SP); "
            f"LEACE erased the residue direction, leaving {w_mean_abs} erasure untested, with ΔΔlogp inside ±0.03 "
            f"nats/token at α = 1.0. On zero-overlap OPM and experimental SP cohorts (n = 7,580), PLMs beat B8 "
            f"(0.9184{dash}0.9315 vs 0.8866 on C1); only expanded ESM-2 α = 1,000 met the Δ ≥ 0.02 advantage threshold "
            f"over SmallCNN on C1, and all four PLMs were equivalent to SmallCNN on C2 (δ = 0.01; ranking error cut "
            f"37%{dash}54%). Bleed persisted (0.8861{dash}0.9440), and disagreement positive rates were 94.4%{dash}97.8% "
            f"on UniProt-positive/OPM-negative versus 13.4%{dash}32.7% on UniProt-negative/OPM-positive proteins.\n\n"
            f"**Conclusions:** Background-negative accuracy overstates compositional representation under this "
            f"protocol. Probing claims need opposing-class controls, strong baselines with equivalence and "
            f"advantage tests, evidence-code audits, and direction-specific causal bounds.\n"
        )
        if mode == "md":
            parts.append("## Abstract\n\n" + abs_body)
            parts.append(f"**Keywords:** {kw_text}\n")
        else:
            parts.append("\\begin{abstract}\n" + abs_body + "\\end{abstract}\n")
            parts.append(f"\\noindent\\textbf{{Keywords:}} {kw_text}\n")

        # ==================== 1. BACKGROUND ====================
        parts.append(sec(2, "Background"))
        parts.append(f"""Self-supervised protein language models (PLMs) trained on millions of unaligned protein sequences with masked language modeling (MLM) objectives have transformed computational sequence analysis {citep(['rao2019tape', 'rives2021esm1b', 'elnaggar2022prottrans', 'lin2023esm2', 'elnaggar2023ankh'])}. Across transformer architectures spanning encoder-only models such as ESM-2 {citep(['lin2023esm2'])}, encoder-decoder transformers such as ProtT5-XL {citep(['elnaggar2022prottrans'])}, and task-optimized variants such as Ankh {citep(['elnaggar2023ankh'])}, hidden-layer representations capture evolutionary regularities, secondary structure, subcellular localization, and long-range residue contacts directly from primary amino-acid sequences {citep(['rives2021esm1b', 'detlefsen2022meaningful'])} curated in UniProtKB/Swiss-Prot {citep(['uniprot2025'])}. To examine how biological concepts are organized within these high-dimensional embedding spaces, interpretability studies increasingly combine attention analyses {citep(['vig2021bertology'])}, sparse autoencoders {citep(['simon2025interplm'])}, and linear diagnostic classifiers ("probing") grounded in the linear representation hypothesis {citep(['park2024linear'])}. When lightweight linear probes on mean-pooled PLM embeddings exceed 0.98 AUROC across co-occurring annotations (such as transmembrane helices and signal peptides), one possible reading, which we test here, treats high separability as evidence of distinct, composable linear subspaces; formal compositionality frameworks, benchmarks, and Transformer limits define the terms of that reading {citep(['hupkes2020compositionality', 'keysers2020cfq', 'dziri2023faith', 'sinha2024compositional'])}. All conclusions below are explicitly conditioned on the single-feature-versus-background training protocol and mean-pooled probes used in this study.

Despite their popularity, linear probing benchmarks suffer from four well-documented inferential hazards that can inflate claims of biological representation. First, linear decodability shows only that label-correlated information is accessible to a supervised readout, not that the pretrained network relies on that linear direction during inference {citep(['belinkov2022probing', 'elazar2021amnesic', 'belrose2023leace'])}. Second, probe accuracy depends strongly on classifier capacity, regularization strength, and the strength of null baselines. Control-task selectivity {citep(['hewitt2019control'])} and minimum description length (MDL) {citep(['voita2020mdl'])} show that comparing embeddings solely against random or shuffled controls leaves wide room for shallow shortcuts. Third, protein sequence datasets are deeply structured by evolutionary homology and pretraining overlap {citep(['suzek2015uniref', 'teufel2023graphpart', 'kapoor2023leakage', 'bushuiev2024leakage', 'krishnan2026ood'])}. Even when sequence-identity splits hold out distant homologs, global amino-acid composition alone can separate protein families without motif-level specificity {citep(['bashar2025composition'])}. Fourth, mean pooling across variable-length protein sequences collapses positional architecture and dilutes localized sequence motifs, creating geometry where correlated global covariates can appear as independent feature representations {citep(['detlefsen2022meaningful', 'park2024linear', 'naderializadeh2025pooling'])}.

In membrane and secretory protein biology, these methodological hazards intersect with two domain-specific confounders. Biophysically, signal peptides (SP) share a tripartite n/h/c organization whose central hydrophobic h-region closely resembles an N-terminal alpha-helical transmembrane (TM) segment in local Kyte{ndash}Doolittle hydropathy {citep(['kyte1982hydropathy', 'vonheijne1990signal'])}. Consequently, a linear probe trained to separate single-feature TM or SP proteins from cytosolic background sequences ("Neither") can reach near-ceiling AUROC on dual-positive (TM + SP) proteins while still activating on the opposing single-feature class ("cross-feature bleed"). Simultaneously, UniProtKB/Swiss-Prot {citep(['uniprot2025'])} relies heavily on automated predictors (including PLM-backed SignalP 6.0 {citep(['teufel2022signalp6'])}, DeepTMHMM {citep(['hallgren2022deeptmhmm'])}, TMbed {citep(['bernhofer2022tmbed'])}, and DeepLoc 2.0 {citep(['thumuluri2022deeploc2'])}) for membrane and signal-peptide annotations, introducing label circularity that requires Evidence and Conclusion Ontology (ECO) auditing and validation against experimentally solved structures such as Orientations of Proteins in Membranes (OPM) {citep(['lomize2012opm'])}.

In this study, we advance and test a quantitative auditing principle: **the evidence for pretrained biological representation is bounded by a probe's gain over strong biophysical and lightweight supervised baselines under matched opposing-class contrasts, rather than by its raw background-negative accuracy**. We execute a four-part audit across reviewed UniProtKB/Swiss-Prot sequences {citep(['uniprot2025'])} along an explicit evidence hierarchy (Methods). First, on the canonical TM {times} SP pair across pure 30%-identity MMseqs2 clusters {citep(['steinegger2017mmseqs2', 'teufel2023graphpart'])}, we evaluate three PLM families (ESM-2 650M, ProtT5-XL-U50, Ankh-base) against a post-hoc, author-constructed 10-feature Kyte{ndash}Doolittle hydropathy baseline frozen before its own held-out evaluation, a lightweight 3,065-parameter one-hot CNN (SmallCNN), residue-level layer-8 readouts, causal sequence excision, and biological error profiling. Second, in a registered study ({citep(['osfV1Prereg'])}) {citep(['vandenakker2021prereg'])}, we trace probing illusions along a feature-locality gradient (*N*-linked glycosylation {times} SP, coiled-coil {times} TM, and exploratory catalytic/metal-binding pairs) against a four-tier baseline ladder (Floor, Motif, Context, Skyline). Third, we apply closed-form LEACE concept erasure {citep(['belrose2023leace'])} at token and sequence levels to separate linear accessibility from causal MLM reliance at layer 8. Fourth, in a second public registration ({citep(['osfV2Prereg'])}), we run a frozen evaluation of all models on 7,580 zero-overlap sequences anchored to OPM transmembrane structures {citep(['lomize2012opm'])} and experimental signal peptides, using Holm-adjusted {citep(['holm1979'])} opposing-class tests and two one-sided equivalence tests (TOST) {citep(['lakens2017equivalence'])}. Supporting materials in Additional file 1 are cited by topic: Additional file 1: Tables S1, S2, S3, S4, S5, S6, S7, S8, S9, S10, S11, S12, S13, S14, S15, S16, S17, S18, and S19; Figures S1, S2, S3, and S4; and Notes S1, S2, S3, S4, S5, and S6.\n""")

        # ==================== 2. RESULTS ====================
        parts.append(sec(2, "Results"))

        w_mean_s = "w_mean" if mode == "md" else "$w_{\\mathrm{mean}}$"
        w_res_w = "w_res,within" if mode == "md" else "$w_{\\mathrm{res,within}}$"
        w_res_c = "w_res,cross" if mode == "md" else "$w_{\\mathrm{res,cross}}$"
        p_sa = "5.91 × 10⁻¹¹" if mode == "md" else "$5.91\\times 10^{-11}$"
        dloglen_s = "|Δlog(length)|" if mode == "md" else "$|\\Delta\\log(\\mathrm{length})|$"
        a_er = "α_erasure" if mode == "md" else "$\\alpha_{\\mathrm{erasure}}$"
        a_reg = "α_reg" if mode == "md" else "$\\alpha_{\\mathrm{reg}}$"

        parts.append(sec(3, "Background contrasts conceal biophysical shortcuts and cross-feature bleed across PLM families"))
        parts.append(f"""On the pure-cluster TM {times} SP dual-positive held-out test cohort (held out from probe fitting and threshold selection, subsequently reused across post-hoc analyses as disclosed in OSF v2 prior-knowledge field 72-46) on TM {times} SP versus length- and taxonomy-matched background negatives (1,658 dual-positive AB vs 500 Neither sequences; prevalence 0.7683; Table 1, Fig. 1a), frozen ESM-2 650M layer-8 mean-pooled linear probes achieved near-ceiling discrimination. Probe A (TM) reached AUROC {f4(pA['auroc'])} (95% CI [{f4(pA['ci_low'])}, {f4(pA['ci_high'])}]; AUPRC {f4(pA['auprc'])}), and Probe B (SP) reached {f4(pB['auroc'])} (95% CI [{f4(pB['ci_low'])}, {f4(pB['ci_high'])}]; AUPRC {f4(pB['auprc'])}). Relative to the conventional sequence-shuffled embedding control (B3), these headline margins appeared substantial (+{f4(pA_b3['diff_main_minus_base'])} for TM and +{f4(pB_b3['diff_main_minus_base'])} for SP; Additional file 1: Table S1). Comparable background-negative AUROCs were obtained across the other two frozen encoder families: ProtT5-XL layer 6 scored {f4(s9_e3_map[('A','E3_AB_vs_Neither','full','MAIN_prott5')]['auroc'])} (TM) and {f4(s9_e3_map[('B','E3_AB_vs_Neither','full','MAIN_prott5')]['auroc'])} (SP), while Ankh-base scored {f4(ankh_e3_map[('A','E3_AB_vs_Neither','full','MAIN_ankh')]['auroc'])} (TM, layer 12) and {f4(ankh_e3_map[('B','E3_AB_vs_Neither','full','MAIN_ankh')]['auroc'])} (SP, layer 24).

Benchmarking AB vs Neither against stronger biophysical and lightweight supervised controls overturned the interpretation that high background AUROC reflects deep compositional encoding (Table 1, Fig. 1a; Additional file 1: Tables S1, S5, and S11). A post-hoc, author-constructed 10-feature Kyte{ndash}Doolittle hydropathy baseline (B8), frozen before its own held-out evaluation, showed background TM AUROC {f4(b8At['b8_auroc'])}, close to ProtT5-XL ({f4(s9_e3_map[('A','E3_AB_vs_Neither','full','MAIN_prott5')]['auroc'])}) and Ankh-base ({f4(ankh_e3_map[('A','E3_AB_vs_Neither','full','MAIN_ankh')]['auroc'])}) (both slightly higher point estimates; paired MAIN−B8 differences of +0.0009 and +0.0006 have 95% CIs crossing zero in Tables S9–S10) and above ESM-2 ({f4(pA['auroc'])}) and reached {f4(b8Bt['b8_auroc'])} on SP. At strict high-specificity operating points (TPR@1%FPR in Table 1: {f4(pA['tpr_1fpr'])} for ESM-2 Probe A TM and {f4(pB['tpr_1fpr'])} for ESM-2 Probe B SP; B8: {f4(b8At['b8_tpr_1fpr'])} TM and {f4(b8Bt['b8_tpr_1fpr'])} SP), sensitivity dropped far below the >0.98 global AUROCs. AUROC and TPR@1%FPR rankings can diverge because the MCC-optimal thresholds are not low-FPR thresholds, and hydrophobic-core outliers in the upper 1% tail of Neither controls can depress PLM tail sensitivity. Within ESM-2 scaling, the 8M-parameter model at layer 2 beat 650M on TM ({f4(r['ms_8M_A']['test_auroc'])} vs {f4(pA['auroc'])}; Additional file 1: Fig. S2, Table S5), while the annotation-derived confounder panel (B7: length, amino-acid composition, taxonomic domain, and curated subcellular-location keywords) reached {f4(pA_b7['auroc'])} on Probe A, exceeding every PLM and SmallCNN; removing the location keywords drops B7 to {f4(r_b7_noloc['auroc'])} (Additional file 1: Table S1), so the 0.8081-to-0.9916 difference is the localization-keyword ablation contribution and motivates the ECO audit below. Moreover, a lightweight 3,065-parameter one-hot 1D CNN (SmallCNN, ~2.4× the 1,281-parameter ESM-2 linear probe) trained from scratch on identical training clusters surpassed every frozen mean-pooled PLM on AB vs Neither, reaching {f4(cnn_e3_map[('A','E3_AB_vs_Neither','full','SmallCNN_onehot')]['auroc'])} (TM) and {f4(cnn_e3_map[('B','E3_AB_vs_Neither','full','SmallCNN_onehot')]['auroc'])} (SP; these are seed-42 single-refit point estimates, whereas five-seed mean ± SD is 0.9889 ± 0.0008 for TM and 0.9897 ± 0.0005 for SP; Additional file 1: Table S11). Homology leakage checks confirmed this saturation even with no detectable MMseqs2 sequence neighbor at high sensitivity (-s 7.5, qcov ≥ 0.5; Additional file 1: Fig. S1, Table S4). UniProt ECO auditing further exposed pervasive non-experimental annotation reliance: of the 1,658 AB test proteins, TM annotations lacked experimental ECO:0000269 evidence in {ab_tm_eco['lacks_eco_269']:,}/{ab_tm_eco['n']:,} ({ab_tm_eco['pct_lacks_eco_269']:.1f}%) and SP annotations in {ab_sp_eco['lacks_eco_269']:,}/{ab_sp_eco['n']:,} ({ab_sp_eco['pct_lacks_eco_269']:.1f}%). This non-ECO:0000269 fraction is distinct from the share carrying predicted ECO:0000255 evidence, which numbered {ab_tm_eco['has_eco_255']:,}/{ab_tm_eco['n']:,} ({ab_tm_eco['pct_eco_255']:.2f}%) for TM and {ab_sp_eco['has_eco_255']:,}/{ab_sp_eco['n']:,} ({ab_sp_eco['pct_eco_255']:.2f}%) for SP, whereas experimental ECO:0000269 was present in {ab_tm_eco['has_eco_269']}/{ab_tm_eco['n']:,} ({ab_tm_eco['pct_eco_269']:.2f}%) and {ab_sp_eco['has_eco_269']}/{ab_sp_eco['n']:,} ({ab_sp_eco['pct_eco_269']:.2f}%), respectively (a protein's annotation can carry multiple ECO codes, so ECO:0000255 and ECO:0000269 flags are non-exclusive and do not sum to 100%).

Testing single-feature negatives against background controls immediately revealed pervasive cross-feature bleed across every encoder family and supervised baseline (Fig. 1b, Table 1). Frozen TM probes (Probe A) activated frequently on TM-negative, SP-only proteins versus Neither: AUROC {f4(r['w5_bleed_A_m']['auroc'])} in ESM-2 ({pct1(r['w5_bleed_A_m']['pos_frac_gt_thr'])} exceeding the frozen MCC threshold), {f4(s9_e3_map[('A','E3_bleed_other_vs_Nval','val_50_50','MAIN_prott5')]['auroc'])} in ProtT5-XL ({pct1(s9_e3_map[('A','E3_bleed_other_vs_Nval','val_50_50','MAIN_prott5')]['pos_gt_thr_pct']/100)}), {f4(ankh_e3_map[('A','E3_bleed_other_vs_Nval','val_50_50','MAIN_ankh')]['auroc'])} in Ankh-base ({pct1(ankh_e3_map[('A','E3_bleed_other_vs_Nval','val_50_50','MAIN_ankh')]['pos_gt_thr_pct']/100)}), and {f4(cnn_e3_map[('A','E3_bleed_other_vs_Nval','val_50_50','SmallCNN_onehot')]['auroc'])} in SmallCNN ({pct1(cnn_e3_map[('A','E3_bleed_other_vs_Nval','val_50_50','SmallCNN_onehot')]['pos_gt_thr_pct']/100)}). Conversely, frozen SP probes (Probe B) bled onto SP-negative, TM-only proteins with AUROCs of {f4(r['w5_bleed_B_m']['auroc'])} (ESM-2, 25.0% above threshold), {f4(s9_e3_map[('B','E3_bleed_other_vs_Nval','val_50_50','MAIN_prott5')]['auroc'])} (ProtT5-XL, 20.8%), {f4(ankh_e3_map[('B','E3_bleed_other_vs_Nval','val_50_50','MAIN_ankh')]['auroc'])} (Ankh-base, 25.0%), and {f4(cnn_e3_map[('B','E3_bleed_other_vs_Nval','val_50_50','SmallCNN_onehot')]['auroc'])} (SmallCNN, 79.0%). Every tested model exceeded the pre-specified 0.70 bleed ceiling. Mean-pooled linear probes trained against background negatives therefore rely heavily on shared hydrophobic character rather than orthogonal feature subspaces.\n""")

        parts.append(sec(3, "Opposing-class controls, causal excision, and residue readouts separate contextual margins from failure modes"))
        parts.append(f"""Replacing background negatives with order-invariant, optimal 1:1 length- and taxonomy-matched opposing single-feature controls separated contextual PLM signal from shallow shortcuts (AB vs SP-only for TM, n = 449 pairs, max |SMD| = {f4(om_bv['max_abs_smd_after'])}; AB vs TM-only for SP, n = 456 pairs, max |SMD| = {f4(om_av['max_abs_smd_after'])}; Table 1, Fig. 1a). Under this stricter test, B8 fell sharply to {f4(om_bv['optimal_metrics']['A_B8']['auroc'])} (TM) and {f4(om_av['optimal_metrics']['B_B8']['auroc'])} (SP), and SmallCNN dropped to {f4(cnn_e1_map[('A','optimal_50_50','SmallCNN_onehot')]['auroc'])} (TM) and {f4(cnn_e1_map[('B','optimal_50_50','SmallCNN_onehot')]['auroc'])} (SP). In contrast, all three PLM families preserved clear advantages over both B8 and SmallCNN. Primary ESM-2 probes (regularization grid α ≤ 100) reached {f4(om_bv['optimal_metrics']['A_MAIN']['auroc'])} (TM, {sf4(gap_op_A)} over B8) and {f4(om_av['optimal_metrics']['B_MAIN']['auroc'])} (SP, {sf4(gap_op_B)} over B8). In an exploratory sensitivity analysis using the expanded regularization grid applied to ProtT5-XL and Ankh-base (α ≤ 10,000, selecting α* = 1,000), ESM-2 rose further to {f4(esm_exp_A['opposing_opt50_auroc'])} (TM, {sf4(esm_exp_A_gap)} over B8) and {f4(esm_exp_B['opposing_opt50_auroc'])} (SP, {sf4(esm_exp_B_gap)} over B8). These scores exceeded both ProtT5-XL ({f4(t5_op_A['auroc'])} TM, {sf4(t5_b8_A['diff_main_minus_base'])} over B8; {f4(t5_op_B['auroc'])} SP, {sf4(t5_b8_B['diff_main_minus_base'])} over B8) and Ankh-base ({f4(ankh_e1_map[('A','optimal_50_50','MAIN_ankh')]['auroc'])} TM, {sf4(ankh_rec['e2_summary']['A']['B8_hydro_window']['diff'])} over B8; {f4(ankh_e1_map[('B','optimal_50_50','MAIN_ankh')]['auroc'])} SP, {sf4(ankh_rec['e2_summary']['B']['B8_hydro_window']['diff'])} over B8; shared-layer weight cosine 0.3703 at L12 and 0.3620 at L24). Thus, while AB vs Neither overstates PLM advantage, balanced opposing-class contrasts show that pretrained encoders extract contextual boundary and topology cues beyond local hydropathy windows or a 3,065-parameter one-hot CNN.

Dual-feature causal sequence excision across 1,631 valid AB proteins (replacing annotated TM and/or SP spans with neutral GSGSGS... linkers) revealed marked cross-family and cross-feature asymmetries (Fig. 1c, Table 1; Additional file 1: Tables S2, S9, and S10). Against untouched Neither controls, ESM-2 Probe A dropped after excising both spans and fell further to {f4(r['w5p_sym_A_both_m']['auroc'])} under symmetric GS-edited Neither controls ({f4(r['w5p_mat_A_ed_m']['auroc'])} in matched 50/50 subsets), where direct GS-edit artifacts on Neither proteins alone scored {f4(art_map[('A','MAIN_esm2_650M','neither_gs_both_len')]['artifact_auroc'])}. By contrast, ESM-2 Probe B retained a substantial post-excision residual ({f4(r['w5p_sym_B_both_m']['auroc'])} vs {f4(r['w5p_sym_B_both_b2']['auroc'])} for 21-D amino-acid composition B2; {f4(r['w5p_mat_B_ed_m']['auroc'])} vs {f4(r['w5p_mat_B_ed_b2']['auroc'])} matched 50/50), reflecting sequence-context cues distributed outside the excised signal-peptide span. Against opposing single-feature controls, ProtT5-XL met both pre-specified opposing-margin and target-excision replication criteria (Additional file 1: Table S9). Two caveats temper this replication: the rule omitted cross-feature specificity (where ProtT5-XL bled on 90.2% of SP-only proteins), and ProtT5-XL serves as the backbone of TMbed {citep(['bernhofer2022tmbed'])} and DeepLoc 2.0 {citep(['thumuluri2022deeploc2'])} (whereas SignalP 6.0 uses ProtBERT {citep(['teufel2022signalp6'])}). Ankh-base yielded partial replication in the unmatched excision comparison (1,631 AB vs 500 opposing single-feature controls per probe; Probe A compared excised AB against 500 SP-only B_only_val controls and Probe B against 500 TM-only A_only_val controls, non-1:1-matched and distinct from the matched 50/50 447/447 rows): target excision lowered TM opposing discrimination by {f4(ankh_rec['e4_summary']['A']['target']['drop'])} (from {f4(ankh_rec['e4_summary']['A']['target']['orig'])} to {f4(ankh_rec['e4_summary']['A']['target']['excised'])}), whereas SP excision reduced Probe B by only {f4(ankh_rec['e4_summary']['B']['target']['drop'])} (from {f4(ankh_rec['e4_summary']['B']['target']['orig'])} to {f4(ankh_rec['e4_summary']['B']['target']['excised'])}, failing the 0.20 gate; GS-edit artifact 0.6160 / 0.7697; Additional file 1: Table S10). Every ESM-2 and B2 value plotted in Fig. 1b–c is listed in Additional file 1: Table S1, including untouched-negative Excise BOTH ESM-2 AUROCs (Table S1 rows labeled Fig. 1c; matched 50/50 values remain {f4(r['w5p_mat_A_ed_m']['auroc'])} and {f4(r['w5p_mat_B_ed_m']['auroc'])}) and symmetric Both-GS-edited B2 AUROCs ({f4(r["w5p_sym_A_both_b2"]["auroc"])} TM, {f4(r["w5p_sym_B_both_b2"]["auroc"])} SP).

Exploratory residue-level readout and biological error analyses characterized associated sequence and annotation patterns (Additional file 1: Fig. S4, Tables S12 and S13). Training a linear probe directly on ESM-2 layer-8 positive span tokens versus Neither tokens (cross-protein direction {w_res_c}; cosine with sequence-mean direction {w_mean_s} = 0.2659 for TM and 0.2506 for SP) and aggregating by top-*k* residue scores outperformed both B8 and SmallCNN on AB vs Neither. Top-25 residue pooling reached {f4(res_map[('A','E3_AB_vs_Neither_full','res_top25_mean')]['auroc'])} for TM (Δ = {sf4(res_map[('A','E3_AB_vs_Neither_full','res_top25_mean')]['delta_vs_seq_mean_a100'])}) and top-15 pooling reached {f4(res_map[('B','E3_AB_vs_Neither_full','res_top15_mean')]['auroc'])} for SP, whereas uniform residue averaging collapsed SP opposing separation to {f4(res_map[('B','E1_opposing_opt50','res_mean')]['auroc'])}. Sharper residue pooling did not cure cross-feature bleed: top-15 pooling amplified Probe A bleed on SP-only proteins to {f4(res_map[('A','BLEED_other_vs_Nval','res_top15_mean')]['auroc'])} and Probe B bleed to {f4(res_map[('B','BLEED_other_vs_Nval','res_top15_mean')]['auroc'])}, consistent with shared local hydrophobic-span representations. Consistent with this biophysics, biological profiling found that TM-only Probe B false positives were associated with explicit Type II uncleaved signal-anchor annotations ({or_ps['a_err_pos']}/{or_ps['n_err']} ({pct1(or_ps['a_err_pos']/or_ps['n_err'])}) vs {or_ps['c_ok_pos']}/{or_ps['n_ok']} ({pct1(or_ps['c_ok_pos']/or_ps['n_ok'])}); 2×2 cells a={or_ps['a_err_pos']}, b={or_ps['b_err_neg']}, c={or_ps['c_ok_pos']}, d={or_ps['d_ok_neg']}; OR = {f2(or_ps['or'])}, Woolf log-Wald 95% CI [{f2(or_ps['woolf_ci95'][0])}, {f2(or_ps['woolf_ci95'][1])}], Fisher p = {p_sa}, unadjusted across 142 exploratory comparisons; Additional file 1: Tables S13 and S18) and earlier N-terminal first-TM start positions (median 13 vs 34 aa; Additional file 1: Fig. S4b). Dual-positive AB Probe B false negatives concentrated in multi-pass (TM ≥ 2) membrane topologies and bacterial proteins (Additional file 1: Fig. S4c).\n""")
        parts.append(tbl[1] + "\n")
        parts.append(fig_ref(1, "fig1_main_baselines_surgery", "Multi-family TM × SP audit across pure 30%-identity clusters (color = model family; circles = TM, triangles = SP; open = background AB vs Neither, filled = opposing 50/50). a Background saturation versus opposing-class separation for ESM-2 650M (α≤100 and α=1000), ProtT5-XL, Ankh-base, ESM-2 residue-level L8 top-k (panel a uses top-25 for TM and top-15 for SP), SmallCNN (3,065 parameters), and B8 hydropathy. b Row-aligned cross-feature bleed on opposing single-feature proteins versus Neither (residue-level L8 uses top-15 pooling for both probes in this bleed panel; grey dotted/dashed lines mark 0.60 and 0.70). B8 and α=1000 bleed values are in Additional file 1: Table S1. c Dual-feature GS excision on 1,631 AB proteins against 500 negative controls per arm (unmatched denominators, distinct from Table 1 matched 447/447 rows): blue filled circles = ESM-2 with untouched negative groups (Neither_final_neg on arms 1–3, opposing single-feature groups on arms 4–5), light-blue open diamonds (shown at the two inner arms) = ESM-2 with symmetric GS-edited controls (exact negative-group label in Table S1: neither_gs_sp_len for Sham, neither_gs_both_len for Exc. both), grey crosses = B2 (untouched Neither on arm 1 and opposing negatives on arms 4–5; symmetric Both-GS-edited Neither on Exc. both at 0.5798 TM / 0.5875 SP; B2 cross omitted on Sham arm). Every point is listed in Additional file 1: Table S1. Error bars are 95% CIs. ProtT5-XL and Ankh excision appear in Tables S9 and S10."))

        parts.append(sec(3, "A feature-locality gradient separates sequence context from secretory-pathway hitchhiking"))
        parts.append(f"""To test whether probing illusions depend on motif length and biological coupling, we conducted an OSF-registered locality-gradient audit ({citep(['osfV1Prereg'])}). We compared a point-motif secretory pair (*N*-linked glycosylation, median span 0.73% of sequence length, {times} SP) against an extended-structure pair (coiled-coil, 22.92% span fraction, {times} TM) on length- and domain-matched pure 30%-identity clusters (max |SMD| < 0.0001, rounded to 0.0000 via exact taxonomic-domain matching and nearest-length pairing; Additional file 1: Table S15, Fig. 2). Pre-execution ECO auditing in the clean 452,500-protein Swiss-Prot cohort found that, among the {co_clean_eco['n']:,} coiled-coil-positive proteins (denominator n = {co_clean_eco['n']:,}, not all 452,500 proteins), {co_clean_eco['has_eco_255']:,}/{co_clean_eco['n']:,} ({co_clean_eco['pct_eco_255']:.2f}%) carried predicted ECO:0000255 and {co_clean_eco['has_eco_269']}/{co_clean_eco['n']:,} ({co_clean_eco['pct_eco_269']:.2f}%) carried experimental ECO:0000269; among the separate {co_ab_eco['n']} pure-cluster coiled-coil AB positive proteins (n = {co_ab_eco['n']}), {co_ab_eco['has_eco_255']}/{co_ab_eco['n']} ({co_ab_eco['pct_eco_255']:.2f}%) carried ECO:0000255 and {co_ab_eco['has_eco_269']}/{co_ab_eco['n']} ({co_ab_eco['pct_eco_269']:.2f}%) carried ECO:0000269. These distinct-denominator audits promoted *N*-linked glycosylation {times} SP (n = 2,737 dual-positive clusters, co-occurrence OR = 18.81) to primary and demoting coiled-coil {times} TM (n = 409, OR = 0.63) to secondary with mandatory 5-fold cluster CV.

Against background Neither controls, frozen ESM-2 layer-8 probes exceeded leak-free biophysical Context baselines across all four primary tests (all Holm-adjusted p = 0.002; TOST equivalence rejected at δ = 0.01, 0.005, and 0.02; Additional file 1: Table S15, Fig. 2a). Primary *N*-linked glycosylation reached {f4(r['gp_carb_A']['main_test_auroc'])} (95% CI [{f4(r['gp_carb_A']['main_ci95_lo'])}, {f4(r['gp_carb_A']['main_ci95_hi'])}]) versus {f4(r['gp_carb_A']['context_auroc'])} for the 37-feature sequon-context baseline excluding SP/TM/localization cues (Δ = {sf4(r['gp_carb_A']['delta_vs_context'])}), and SP scored {f4(r['gp_carb_B']['main_test_auroc'])} vs {f4(r['gp_carb_B']['context_auroc'])} (Δ = {sf4(r['gp_carb_B']['delta_vs_context'])}). Secondary coiled-coil scored {f4(r['gp_coil_A']['main_test_auroc'])} vs {f4(r['gp_coil_A']['context_auroc'])} for the 28-feature Fourier-harmonic Context baseline (Δ = {sf4(r['gp_coil_A']['delta_vs_context'])}), and TM scored {f4(r['gp_coil_B']['main_test_auroc'])} vs {f4(r['gp_coil_B']['context_auroc'])} (Δ = {sf4(r['gp_coil_B']['delta_vs_context'])}). The *N*-linked glycosylation experimental ECO:0000269 subset (pre-registered target n = 398 pairs; realized n = 245/245 pairs under the frozen Q9 cluster-representative rule, Deviation #6; Additional file 1: Note S1) retained positive ΔAUROC direction versus Context for both probes (glycosylation {f4(r['gc_carb_A_eco']['value'])} vs {f4(r['gc_carb_A_eco']['ref_or_ctx'])}, Δ = {sf4(r['gc_carb_A_eco']['delta'])}; SP {f4(r['gc_carb_B_eco']['value'])} vs {f4(r['gc_carb_B_eco']['ref_or_ctx'])}, Δ = {sf4(r['gc_carb_B_eco']['delta'])}), matching the pre-registered directional sign check only (no δ = 0.01 TOST permitted). Its second pre-registered H1c sub-endpoint, bleed-tier consistency on this subset, was not computed in the frozen pipeline (Deviation #6 addendum), and as an OSF v1 Q18 secondary-family analysis it is unadjusted because secondary BH-FDR was not executed (Deviation #14), and 5-fold cluster CV confirmed coiled-coil {times} TM directionality (coiled-coil Δ = {sf4(r['gc_coil_A_cv5']['delta'])}, TM Δ = {sf4(r['gc_coil_B_cv5']['delta'])}).

However, opposing-class and conditional bleed audits reversed the headline interpretation of *N*-linked glycosylation (Fig. 2b,c; Additional file 1: Table S15). Both *N*-linked glycosylation (bleed AUROC {f4(r['gb_carb_A_raw']['auroc'])}, {pct1(r['gb_carb_A_raw']['pos_gt_thr_pct']/100)} above threshold) and SP ({f4(r['gb_carb_B_raw']['auroc'])}, {pct1(r['gb_carb_B_raw']['pos_gt_thr_pct']/100)}) failed the 0.70 bleed ceiling, persisting even after caliper-matching negative cohorts on N-X-S/T sequon density ({f3(r['gb_carb_A_cond']['auroc'])}, {pct1(r['gb_carb_A_cond']['pos_gt_thr_pct']/100)}, n = 291) or N-terminal 9-aa core hydrophobicity ({f3(r['gb_carb_B_cond']['auroc'])}, {pct1(r['gb_carb_B_cond']['pos_gt_thr_pct']/100)}, n = 227). When evaluated on 1:1 nearest-length, domain-matched opposing pairs separating *N*-glycosylated secreted proteins (AB) from unglycosylated secreted proteins (SP-only, yielding n = 244 matched pairs within the ±0.15 log-length caliper), **ESM-2 collapsed from {f3(r['gp_carb_A']['main_test_auroc'])} to {f3(r['gb_carb_A_opp']['auroc'])}, falling {minus}0.1946 below the leak-free 37-feature sequon-context baseline ({f3(0.8294)})**. The +0.1412 background gain is consistent with **secretory-pathway hitchhiking** and may reflect **mean-pooling span-fraction dilution**; this interpretation is associative rather than a direct intervention test (residue-level layer-8 probing lifted *N*-linked glycosylation to {f4(r['gc_carb_A_res']['value'])} and coiled-coil to {f4(r['gc_coil_A_res']['value'])}; Additional file 1: Table S7). By contrast, biologically decoupled coiled-coil {times} TM maintained clean specificity (bleed {f4(r['gb_coil_A_raw']['auroc'])} and {f4(r['gb_coil_B_raw']['auroc'])}, both ≤ 0.60), tied its Fourier Context baseline on opposing coiled-coil separation (Δ = +0.0083) and remained close on TM (Δ = +0.0040). On the SP probe (B), opposing 50/50 separation (AB versus single-feature opposing controls, n = {r["gb_carb_B_opp"]["n_pos"]} pairs in Table S15) was {f4(r["gb_carb_B_opp"]["auroc"])} versus Context {ctx_B_opp_s} (Δ = +0.1028), whereas Probe A collapsed as above (see Table S15). Online MDL ratios favored ESM-2 over Context (0.430{dash}0.867), and five-seed test_AB AUROC SDs were {s3_sd_lo_s}{dash}{s3_sd_hi_s} for the four primary TM {times} SP models (Table S3) and {coil_sd_min_s}{dash}{coil_sd_max_s} for the two locality models (Table S7; Additional file 1: Tables S3 and S7). Separately, internal validation splits (val_holdout) overlapped layer-selection training clusters by 78.9%{dash}81.2%; the tabulated seed AUROCs are test_AB scores, not val_holdout scores.

Three hypothesis-generating exploratory short-motif pairs extended this locality spectrum, with each pair's candidate layer selected strictly via 5-fold `StratifiedGroupKFold` CV on its own training/validation split across layers {{0, 8, 16, 25, 33}} prior to held-out testing (Additional file 1: Fig. S3, Table S6). Active-site residues {times} SP (n = 1,021) selected layer 16 (AUROC {f4(ep_map[('ActSite_x_SP','A')]['test_auroc'])}, +0.2825 above B8), and disulfide bridges {times} TM (n = 1,113) selected layer 33 ({f4(ep_map[('Disulfid_x_TM','A')]['test_auroc'])}, +0.1345 above B8). Zinc-binding motifs {times} TM (n = 151) selected layer 25 ({f3(ep_map[('ZnBind_x_TM','A')]['test_auroc'])}), where B8 inverted to {f3(epb8_map[('ZnBind_x_TM','A')]['b8_test_auroc'])} (1 − AUROC = {f3(1-float(epb8_map[('ZnBind_x_TM','A')]['b8_test_auroc']))}) and Probe A failed the internal transfer-delta criterion (Δ = {sf4(ep_map[('ZnBind_x_TM','A')]['delta_vs_single'])}). Together, these exploratory and confirmatory pairs outline a locality gradient: hydropathy-dominated membrane/secretory motifs peak early (L6{dash}L8), localized catalytic/structural sites emerge deeper (L16{dash}L33), and strongly co-occurring point motifs show background gains consistent with pathway-hitchhiking under background negatives (an observational, exploratory interpretation).\n""")
        parts.append(fig_ref(2, "fig2_locality_gradient", "OSF v1 feature-locality gradient on length- and domain-matched pure 30%-identity clusters (max|SMD| < 0.0001). a Background AB vs Neither (filled circles, 95% CI), matched 50/50 opposing-class AUROC (open circles), and leak-free Context baseline (diamonds) across the four feature-probe pairs; N-linked glycosylation collapses from 0.9495 to 0.6348 versus Context 0.8294 (Δ = −0.1946). b Bleed (grey dotted/dashed lines mark 0.60 and 0.70; thresholds apply only here) and c opposing-class separation (Context diamonds) are shown as separate sub-panels; exact raw and conditional bleed AUROCs and >threshold percentages are listed in Additional file 1: Table S15 (conditional bleed is defined only for the N-linked pair and shown as — for coiled-coil)."))

        parts.append(sec(3, "Closed-form LEACE erasure separates geometric directions and bounds single-layer causal use"))
        parts.append(f"""To test whether ESM-2 causally relies on linearly decodable TM and SP directions at layer 8 during masked language modeling, we executed our OSF-registered closed-form LEACE erasure experiment ({citep(['osfV1Prereg'])}; Additional file 1: Table S16, Fig. 3). Pre-erasure validation revealed sharp geometric dissociation: for both TM and SP, the sequence-mean probe direction ({w_mean_s}) was **nearly orthogonal** to the amino-acid-matched within-protein residue direction ({w_res_w}): cosine {f4(g42['TM']['cos_w_mean_w_res'])} for TM (token validation AUROC {f4(g42['TM']['w_mean_token_val_auroc'])} vs {f4(g42['TM']['w_res_token_val_auroc'])}) and {f4(g42['SP']['cos_w_mean_w_res'])} for SP ({f4(g42['SP']['w_mean_token_val_auroc'])} vs {f4(g42['SP']['w_res_token_val_auroc'])}), contrasting with the moderate cosine (0.2659 / 0.2506) of cross-protein {w_res_c} (Additional file 1: Table S12). Both within-protein directions were also nearly orthogonal to ridge-regressed Kyte{ndash}Doolittle hydrophobicity (cosine {f4(g42['TM']['cos_primary_w_hydro'])} TM, {f4(g42['SP']['cos_primary_w_hydro'])} SP; hydrophobicity ridge R² = {f4(g42['TM']['hydro_ridge_val_r2'])} / {f4(g42['SP']['hydro_ridge_val_r2'])}). Under pre-specified gate 4.2, {w_mean_s} failed both the token-AUROC ≥ 0.75 and cosine ≥ 0.50 criteria for TM and SP, so both features switched to {w_res_w}, and LEACE zeroed token-concept cross-covariance exactly (norm = 0.0; Δ = +0.0000 cross-device parity; Additional file 1: Note S3). Because {w_res_w} is nearly orthogonal to the mean-pooled probe direction, the erasure experiment and the headline probes target different estimands; this geometric dissociation is itself evidence of that mismatch. The causal bounds below therefore apply only to single-layer linear use of the within-protein residue direction, not to {w_mean_s}: {w_mean_s} failed Gate 4.2 direction validation only, no closed-form LEACE ({w_mean_s}) erasure condition was run, and its causal effect is untested (neither success nor failure of {w_mean_s} erasure is claimed). The Rank-1 projection ({w_mean_s}) condition in Fig. 3b and Additional file 1: Table S16 is a rank-1 projection control along {w_mean_s}, not closed-form LEACE erasure of {w_mean_s}, and does not constitute a test of LEACE ({w_mean_s}). All full LEACE results are restricted to direction {w_res_w} at ESM-2 layer 8 and stated dose α (canonical α = 1.0).

At full erasure (α = 1.0; Additional file 1: Table S16, Fig. 3b), **neither feature met the −0.10 nats/token causal-usage threshold; TM was indistinguishable from zero, whereas SP showed a small, dose-dependent sub-threshold effect**. For TM (n = 500), LEACE yielded ΔΔlogp = {sf5(r['er_TM_leace']['mean_ddlogp'])} nats/token (95% CI [{sf5(r['er_TM_leace']['ci95_lo'])}, {sf5(r['er_TM_leace']['ci95_hi'])}]; {f2(r['er_TM_leace']['ratio_vs_3x_p95'])}× random P95), remaining near zero at α = 2.0 ({sf5(r['er_TM_a2']['mean_ddlogp'])}; Fig. 3a). For SP (n = 495), ΔΔlogp = {sf5(r['er_SP_leace']['mean_ddlogp'])} nats/token (95% CI [{sf5(r['er_SP_leace']['ci95_lo'])}, {sf5(r['er_SP_leace']['ci95_hi'])}]; {f2(r['er_SP_leace']['ratio_vs_3x_p95'])}× random-direction P95 = 0.00059; Spearman ρ = −1.00 across α ∈ {{0, 0.5, 1.0, 1.5, 2.0}}), reaching −0.02905 at α = 1.5 and {sf5(r['er_SP_a2']['mean_ddlogp'])} at α = 2.0, which exceeds the ±0.03 band. The ±0.03 and −0.10 gates are pre-specified effect-size thresholds rather than noise floors: random-direction P95 is 0.00059 (SP) and 0.00100 (TM). Doses α ∈ (1, 2] extrapolate beyond the minimal-distortion projection P in X′ = X + α(P(X) − X); the α = 2.0 decline may include an overshoot artifact and should not be read as stronger concept removal.

Random-direction controls (40 per feature, 80 total across isotropic and orthogonal sets) stayed near zero: their mean ΔΔlogp spanned {rand_min_s} to {rand_max_s} nats/token (summary distributions in Additional file 1: Table S8, which reports 4 group-summary rows; all 80 per-direction values are in erasure_random_controls.csv). Non-random controls (Rank-1, opposing, permuted, hydrophobicity, and residual-direction Rank-1; Additional file 1: Table S16) had small absolute means (most within ±0.0035 nats/token), but the SP opposing LEACE ({sf5(es_map[('SP','opp_leace_a1')]['mean_ddlogp'])}, 95% CI [{sf5(es_map[('SP','opp_leace_a1')]['ci95_lo'])}, {sf5(es_map[('SP','opp_leace_a1')]['ci95_hi'])}]) and SP hydrophobicity Rank-1 ({sf5(es_map[('SP','hydro_rank1_a1')]['mean_ddlogp'])}, 95% CI [{sf5(es_map[('SP','hydro_rank1_a1')]['ci95_lo'])}, {sf5(es_map[('SP','hydro_rank1_a1')]['ci95_hi'])}]) had positive means with 95% CIs excluding 0 (the +0.00342 hydrophobicity value is not a random-control bound); all are far below the −0.10 gate and shifted positively, opposite to degradation.

Post-hoc sequence-level cross-direction LEACE (A ↔ B) on frozen ESM-2 layer-8 embeddings is consistent with why background contrasts conflate TM and SP while opposing controls decouple them, rather than establishing pathway-level causality by itself (Additional file 1: Table S12). At full erasure dose {a_er} = 1.0 on frozen layer-8 sequence-mean embeddings, erasing SP (residual cross-covariance ≤ 9.5e-15) **improved** opposing TM separation ({sf4(xer_map[('a100','AB_vs_B_only_opt50','LEACE','B','A')]['delta_auroc'])} at cross-direction probe {a_reg} = 100; {sf4(xer_map[('a1000','AB_vs_B_only_opt50','LEACE','B','A')]['delta_auroc'])} at {a_reg} = 1,000, where {a_reg} is sequence-probe regularization, distinct from erasure dose {a_er}), whereas erasing TM left opposing SP separation near its starting point ({sf4(_xerA['delta_auroc'])} [95% CI {sf4(_xerA['delta_ci_lo'])}, {sf4(_xerA['delta_ci_hi'])}] and {sf4(_xerB['delta_auroc'])} [{sf4(_xerB['delta_ci_lo'])}, {sf4(_xerB['delta_ci_hi'])}] at {a_reg} = 100 and 1,000, {a_er} = 1.0; both 95% CIs include 0, so no positive or negative change is established). Conversely, on matched background AB vs Neither, cross-erasure reduced opposite-probe separation at {a_er} = 1.0 and {a_reg} = 100 ({sf4(xer_map[('a100','AB_vs_Neither_opt50','LEACE','A','B')]['delta_auroc'])} and {sf4(xer_map[('a100','AB_vs_Neither_opt50','LEACE','B','A')]['delta_auroc'])}; all 20 orthogonal controls = 0.00000). Because 25 downstream transformer layers remain intact, these bounds target direct single-layer linear causal reliance at layer 8 rather than ruling out nonlinear or downstream reconstruction.
\n""")
        parts.append(fig_ref(3, "fig3_leace_erasure", f"OSF v1 ESM-2 Layer-8 LEACE concept erasure. a Dose-response curves across α ∈ {{0, 0.5, 1.0, 1.5, 2.0}} with the ±0.03 nats/token bystander band (shaded) and the −0.10 nats/token usage gate (dotted); SP shows a small reproducible dose-dependent sub-threshold effect (ρ = −1.00) that reaches {sf5(r['er_SP_a2']['mean_ddlogp'])} at α = 2.0 (beyond the band; α > 1 extrapolates beyond P and may include overshoot), whereas TM remains near zero. b Amino-acid-matched span minus non-span MLM log-probability shifts (ΔΔlogp, nats/token) at α = 1.0 across LEACE, Rank-1, and control directions including Residual dir. (Rank-1; SP {sf5(es_map[('SP','resid_rank1_a1')]['mean_ddlogp'])}, TM {sf5(es_map[('TM','resid_rank1_a1')]['mean_ddlogp'])}). Token-level direction validation (gate 4.2) failed for w_mean (TM AUROC {f4(g42['TM']['w_mean_token_val_auroc'])}, SP {f4(g42['SP']['w_mean_token_val_auroc'])}; cosine with w_res,within {f4(g42['TM']['cos_w_mean_w_res'])} and {f4(g42['SP']['cos_w_mean_w_res'])}), so erasure targets w_res,within. The Rank-1 projection (w_mean) condition in panel b is a rank-1 projection control along w_mean, not closed-form LEACE erasure of w_mean, and does not constitute a test of LEACE (w_mean); closed-form LEACE (w_mean) erasure was never run and its causal effect is untested. All full LEACE results are restricted to direction w_res,within at ESM-2 layer 8 and stated dose α (canonical α = 1.0). Panel a error bars at α = 0.5–2.0 show 95% sensitivity CIs from erasure_dose_response.csv (Table S8) and the grey horizontal band marks the ±0.03 nats/token bystander range (the −0.10 usage gate is dotted); panel b error bars show canonical 95% CIs from erasure_summary.csv (Table S16) and the grey band marks the same ±0.03 reference range."))

        parts.append(sec(3, "Independent structural and experimental benchmarks show bleed, SmallCNN equivalence, and UniProt tracking"))
        parts.append(f"""To test annotation dependence against evidence anchored in independent structures and experiments, we ran a frozen single-blind evaluation ({citep(['osfV2Prereg'])}) of all eight frozen models on independent cohorts: four PLM probes (ESM-2 α≤100, ESM-2 α=1,000, ProtT5-XL, Ankh-base) and four baselines (SmallCNN, B8, B2, B1), with zero retraining or threshold adjustment on these independent cohorts (unlike the repeatedly reused Act I test_AB cohort, OSF v2 independent cohorts were evaluated once). The benchmark comprises a 7,580-sequence zero-30%-cluster-overlap union combining experimentally solved OPM transmembrane structures {citep(['lomize2012opm'])} (2,897 reviewed proteins: 2,729 alpha-helical and 177 beta-barrel, including 9 dual-annotated) with feature-level ECO:0000269 experimental signal peptides (Table 2, Fig. 4; Additional file 1: Note S6, Table S14). Sequences and negative pools still derive from UniProtKB/Swiss-Prot; OPM anchoring constrains positive structural evidence but does not make the benchmark label-source-independent, and OPM-negative status means not recorded in OPM rather than established non-transmembrane.

On cohorts meeting the n≥400 precision rule (adopted because smaller cohorts gave 90% CI widths too wide for a δ = 0.01 TOST decision; an empirical precision rule, not a formal power calculation), structural and experimental evidence sharpened the TM vs SP distinction (Table 2, Fig. 4a). On C1 (OPM TM vs PDB Neither, n = 866, max |SMD| = 0.2215), all four PLM probes (0.9184{dash}0.9315) exceeded B8 hydropathy (0.8866; frozen Holm p_vs_B8 = 0.0 for all four, i.e., 0/2,000 bootstrap tail exceedances) and also met the registered meaningful-advantage threshold over B8 (Δ ≥ 0.02 and 95% CI lower > 0.005; Δ range +0.0318 to +0.0449, 95% CI lower bounds 0.0209 to 0.0334). Relative to SmallCNN (0.9049), C1 margins were smaller ({c1_delta_range}): non-equivalence on TOST (all NOT_EQUIVALENT) shows the margins exceed ±0.01, but does not by itself demonstrate superiority. Per-model Δ versus SmallCNN, 95% CI, and frozen file-pooled Holm p_vs_SmallCNN were: {'; '.join(c1_cnn_lines)}. Only {c1_n_mean_adv} of 4 PLMs met the pre-registered meaningful-advantage rule over SmallCNN (Δ ≥ 0.02 and 95% CI lower > 0.005; OSF v2 field 72-51), namely the expanded ESM-2 α = 1,000 variant, and Ankh-base did not separate from SmallCNN after Holm adjustment (Holm p = {f_holm(s11_p2_map[('C1_OPM_TM_vs_PDB_Neither','A','Ankh_L12_L24')]['p_vs_SmallCNN_holm'])}, raw p = {f3(s11_p2_map[('C1_OPM_TM_vs_PDB_Neither','A','Ankh_L12_L24')]['p_vs_SmallCNN'])}). Residual covariate imbalance on C1 (max |SMD| = 0.2215) is of comparable scale to these SmallCNN margins, so they remain suggestive rather than confirmatory. On C2 (experimental SP ECO:0000269 vs Swiss-Prot Neither, n = 848, max |SMD| = 0.2110), all four PLMs (0.9938{dash}0.9955) exceeded B8 (0.9742, Holm p_vs_B8 = 0.0) and **achieved TOST equivalence to SmallCNN (0.9902) on the additive AUROC scale (δ = 0.01, 90% paired cluster-bootstrap CI within ±0.01 using inclusive bounds lo ≥ −δ and hi ≤ δ)**; near the 1.0 ceiling PLMs reduced 1 − AUROC by 37%{dash}54% relative to SmallCNN. Note that some C2 paired differences from SmallCNN were non-zero (vs SmallCNN Holm p = {f_holm(s11_p2_map[('C2_SP_ECO269_vs_Swiss_Neither','B','ESM2_L8_a100')]['p_vs_SmallCNN_holm'])}, {f_holm(s11_p2_map[('C2_SP_ECO269_vs_Swiss_Neither','B','ESM2_L8_a1000')]['p_vs_SmallCNN_holm'])}, {f_holm(s11_p2_map[('C2_SP_ECO269_vs_Swiss_Neither','B','ProtT5_L6')]['p_vs_SmallCNN_holm'])}, and {f_holm(s11_p2_map[('C2_SP_ECO269_vs_Swiss_Neither','B','Ankh_L12_L24')]['p_vs_SmallCNN_holm'])} for α≤100, α=1,000, ProtT5, and Ankh), which is compatible with equivalence inside a ±0.01 band and is why equivalence is judged by TOST rather than non-rejection or raw p-values alone. Equivalence claims remain restricted to C2 PLM-versus-SmallCNN at additive δ = 0.01 on n≥400 cohorts (including C1a, C1_NOVEL, and C2b sensitivities in Table S14); C4 (n = 302), C4_NOVEL (n = 166), and C4b (n = 114) withheld equivalence claims.

Balanced opposing-class validation on independent labels exposed a severe TM collapse (Table 2, Fig. 4a). On C3_OPP (OPM TM vs experimental SP ECO:0000269, n = 928, max |SMD| = 0.0766), PLM Probe A AUROCs dropped to **0.6714{dash}0.7113** (ESM-2 α≤100: 0.7113; α=1,000: 0.7108; Ankh-base: 0.7091; ProtT5-XL: 0.6714). All four PLMs exceeded B8 (0.6158; frozen Holm p_vs_B8 = 0.0) yet stayed close to 21-D composition B2 (0.6900), and ProtT5-XL did not separate from SmallCNN (0.6650; Holm p_vs_SmallCNN = {f_holm(s11_p1_map[('C3_OPP_OPM_TM_vs_SP_ECO269','A','ProtT5_L6')]['p_vs_SmallCNN_holm'])}, raw p = {f3(s11_p1_map[('C3_OPP_OPM_TM_vs_SP_ECO269','A','ProtT5_L6')]['p_vs_SmallCNN'])}). On C4_OPP_A (n = 246), ESM-2 exceeded B8 (B8 AUROC {f3(s11_p1_map[('C4_OPP_A_AB_OPM_vs_SP_ECO269','A','B8_hydro_window')]['auroc'])}; ESM-2 α≤100 AUROC {f4(s11_p1_map[('C4_OPP_A_AB_OPM_vs_SP_ECO269','A','ESM2_L8_a100')]['auroc'])}, Holm p_vs_B8 = {f_holm(s11_p1_map[('C4_OPP_A_AB_OPM_vs_SP_ECO269','A','ESM2_L8_a100')]['p_vs_B8_holm'])}, and α=1,000 AUROC {f4(s11_p1_map[('C4_OPP_A_AB_OPM_vs_SP_ECO269','A','ESM2_L8_a1000')]['auroc'])}, Holm p = {f_holm(s11_p1_map[('C4_OPP_A_AB_OPM_vs_SP_ECO269','A','ESM2_L8_a1000')]['p_vs_B8_holm'])}), whereas ProtT5-XL (vs B8 Holm p = {f_holm(s11_p1_map[('C4_OPP_A_AB_OPM_vs_SP_ECO269','A','ProtT5_L6')]['p_vs_B8_holm'])}) and Ankh-base (vs B8 Holm p = {f_holm(s11_p1_map[('C4_OPP_A_AB_OPM_vs_SP_ECO269','A','Ankh_L12_L24')]['p_vs_B8_holm'])}; vs SmallCNN Holm p = {f_holm(s11_p1_map[('C4_OPP_A_AB_OPM_vs_SP_ECO269','A','Ankh_L12_L24')]['p_vs_SmallCNN_holm'])}, raw p = {f3(s11_p1_map[('C4_OPP_A_AB_OPM_vs_SP_ECO269','A','Ankh_L12_L24')]['p_vs_SmallCNN'])}) did not separate from B8. OSF v2 P1 Holm p-values come from the frozen script-pooled family (m = 12 matched four-PLM rows in p1_opposing.csv; Methods). Opposing SP detection on C4_OPP_B (AB OPM vs OPM TM-only, n = 294) stayed high (0.970{dash}0.984 vs B8 0.856 and SmallCNN 0.823; Holm p_vs_B8 = 0.0 and Holm p_vs_SmallCNN = 0.0 for all four PLMs). True labels did not eliminate bleed: every PLM, SmallCNN, and B8 failed the 0.70 gate on both experimental SP (Probe A bleed AUROC 0.8861{dash}0.9440; ESM-2 42.8% and ProtT5-XL 88.2% above threshold) and OPM TM (Probe B bleed AUROC 0.7507{dash}0.8701).

Finally, evaluating all 1,830 proteins where OPM and UniProt transmembrane annotations disagreed provided a coverage and consistency diagnostic, not independent evidence of predictor circularity (Fig. 4b, Table 2). On OPM+/UniProt− proteins (n = 486), Probe A called **13.4%{dash}32.7%** positive across PLMs (SmallCNN 15.0%, B8 21.6%, B2 6.8%). On OPM−/UniProt+ proteins (n = 1,344), Probe A called **94.4%{dash}97.8%** positive (SmallCNN 96.4%, B8 93.2%, vs 33.4% for B2). Because B8 uses zero UniProt training labels yet shows the same split (93.2%), inherited hydrophobicity heuristics and OPM partial-construct PDB coverage may jointly contribute to this divergence; the analysis cannot separate label circularity from coverage and hydrophobicity, and no soluble-structure sensitivity subset was analyzed.
""")
        parts.append(tbl[2] + "\n")
        parts.append(fig_ref(4, "fig4_osf_v2_indep_benchmark", "Independent structural and experimental benchmark (n = 7,580; sequences and negative pools still derive from UniProtKB/Swiss-Prot, anchored to OPM structures and ECO:0000269 signal peptides). a AUROC with 95% cluster-bootstrap CIs (open squares denote ESM-2 α = 1,000, filled circles denote ESM-2 α≤100) across background (C1, C2), balanced opposing (C3_OPP), and true-label bleed cohorts; additive TOST equivalence (δ = 0.01) to SmallCNN on C2 (see Additional file 1: Table S14), and the 0.70 bleed reference in Bleed A. b Descriptive predicted-positive proportions on the 1,830 OPM-vs-UniProt disagreement proteins (hatched bars likewise denote ESM-2 α = 1,000; no binomial or cluster-bootstrap CIs were computed for these descriptive proportions), showing PLMs, SmallCNN, and B8 tracking UniProt/hydrophobicity over OPM; B2 values are in Table 2."))

        # ==================== 3. DISCUSSION ====================
        parts.append(sec(2, "Discussion"))

        parts.append(sec(3, "Associated patterns behind overstated linear-probe compositionality"))
        parts.append(f"""Our four-part audit resolves an apparent discrepancy in PLM interpretability: why linear probes on mean-pooled embeddings routinely post AUROCs above 0.98 on co-occurring membrane and secretory annotations yet fail specificity and independent-structure stress tests, while causal erasure of the mean-pooled direction remains untested. Accordingly, the LEACE results are restricted to the within-protein residue direction at ESM-2 layer 8 and each stated α dose; no mean-pooled causal-erasure success or failure is claimed. Three associated patterns may help explain this gap. First, the biophysical homology between signal-peptide hydrophobic cores and N-terminal transmembrane helices {citep(['kyte1982hydropathy', 'vonheijne1990signal'])} creates a shared local hydropathy manifold across all three transformer families and SmallCNN. Under background-negative (AB vs Neither) contrasts, classifiers aligned with hydrophobic-segment density saturate near 0.98–0.99 while triggering 41.0%–90.2% (>thr% rate; bleed AUROC 0.8908–0.9486) cross-feature bleed for TM Probe A on SP-only proteins. Separately from Probe A bleed, error profiling of **Probe B (the SP probe) on TM-only proteins** found enrichment of false positives for explicit uncleaved Type II signal-anchor annotations ({or_ps['a_err_pos']}/{or_ps['n_err']} [{pct1(or_ps['a_err_pos']/or_ps['n_err'])}] vs {or_ps['c_ok_pos']}/{or_ps['n_ok']} [{pct1(or_ps['c_ok_pos']/or_ps['n_ok'])}]; cells a={or_ps['a_err_pos']}, b={or_ps['b_err_neg']}, c={or_ps['c_ok_pos']}, d={or_ps['d_ok_neg']}; OR = {f2(or_ps['or'])}, Woolf 95% CI [{f2(or_ps['woolf_ci95'][0])}, {f2(or_ps['woolf_ci95'][1])}], Fisher p = {p_sa}, unadjusted across 142 comparisons; Additional file 1: Tables S13 and S18). Top-k residue pooling also showed higher rather than lower bleed (0.9568). The annotation-derived confounder panel (B7: length, amino-acid composition, taxonomic domain, and localization keywords) reached 0.9916 on Probe A, exceeding every PLM and SmallCNN; removing the location keywords dropped B7 from 0.8081 to 0.9916 in the reverse direction (i.e., restoring them raised B7 from 0.8081 to 0.9916), consistent with a contribution of localization keywords within B7. Second, the data are consistent with biological pathway co-occurrence and mean-pooling span-fraction dilution jointly contributing to localized-motif scores: *N*-linked glycosylation is coupled to ER translocation (pure-cluster OR = 18.81 with SP), spans 0.73% of sequence length, and coincides with a +0.1412 gain over sequon context on AB vs Neither and a −0.1946 drop below context on AB vs unglycosylated secreted controls (where residue-level probing reached 0.9989). These readings are observational and post-hoc, not established by pathway-level intervention, and unadjusted for multiplicity. Third, mean pooling separates from residue-level directions: within-protein AA-matched TM and SP directions were nearly orthogonal to sequence-mean vectors (cosine 0.0206–0.0268), and at α = 1.0 closed-form LEACE showed no detectable direct MLM reliance for TM and only a small sub-threshold SP effect (ΔΔlogp −0.01010, 17.19× random P95; −0.06218 at α = 2.0, beyond ±0.03 and potentially overshoot), while the mean-pooled direction was never erased.

These findings do **not** invalidate pretrained protein language models; they define where PLMs show contextual margins and where probes overclaim. Correlated features can still be represented compositionally, and bleed under background training may reflect the training objective as much as geometry. On Act I length- and domain-matched opposing contrasts (AB vs SP-only and AB vs TM-only), all three PLM families exceeded B8 and SmallCNN in point-estimate AUROC, and cross-direction LEACE linked erasing SP to slightly higher opposing TM separation (+0.0242 at {a_er} = 1.0, probe {a_reg} = 100). On C1 OPM TM, all four PLMs exceeded B8 with meaningful-advantage margins (+0.0318 to +0.0449, Holm p_vs_B8 = 0.0), but their margins over SmallCNN ({c1_delta_range}) met the registered Δ ≥ 0.02 and 95% CI lower > 0.005 rule only for expanded ESM-2 α = 1,000 (1 of 4), with Ankh not Holm-separated from SmallCNN (p = 0.203). On C4_OPP_B, PLMs maintained 0.97–0.98 AUROC versus 0.82 for SmallCNN. These margins remain suggestive given residual imbalance (max |SMD| = 0.2110–0.2215 on C1/C2, versus 0.0766 on C3_OPP). Importantly, SmallCNN is not a single isolated 19-aa filter: it applies an 8-channel kernel-19 convolution and pools responses over the whole sequence via masked mean and max pooling, while carrying 2.39× to 3.99× the linear-probe parameter count and a narrower tuning budget. Its comparison therefore cannot isolate pretraining from capacity or search budget, and whether PLM contextual margins reflect cleavage-site flanking grammar, charge topology, or multi-pass/beta-barrel membrane cues is an untested hypothesis here rather than a demonstrated mechanism. What fails is the assumption that high background-negative accuracy equates to clean, orthogonal, causally utilized compositional factors {citep(['park2024linear', 'belinkov2022probing', 'simon2025interplm'])}.
""")

        parts.append(sec(3, "Practical standards for protein language model probing benchmarks"))
        parts.append(f"""Translating these diagnostics into practice yields four concrete standards for evaluating representational claims in PLM probing and mechanistic interpretability studies {citep(['kapoor2023leakage', 'teufel2023graphpart', 'simon2025interplm'])}:

1. **Mandate matched opposing-class and conditional-bleed controls alongside background negatives.** Evaluating dual-feature probes solely against background negatives hid 41.0%{dash}90.2% TM Probe A bleed on SP-only versus Neither proteins in the TM {times} SP audit (and bleed AUROC 0.8861{dash}0.9440 [>thr% 41.0%–88.2% for PLMs] on experimental SP ECO:0000269), concealed the −0.1946 collapse of *N*-linked glycosylation against unglycosylated secreted proteins, and obscured the drop to 0.6714{dash}0.7113 on independent OPM TM vs experimental SP. Every multi-feature probing benchmark should report single-feature bleed and 1:1 covariate-matched opposing-class contrasts.
2. **Replace weak shuffled controls with biophysical ladders, lightweight CNNs, and TOST equivalence testing.** Clearing sequence-shuffled controls sets an uninformatively low bar. Pairing domain-grounded biophysical baselines (Floor, Motif, leak-free Context, Kyte{ndash}Doolittle windows), small-scale PLMs (ESM-2 8M), and a lightweight from-scratch SmallCNN, evaluated with formal TOST equivalence gates {citep(['lakens2017equivalence'])}, immediately identifies tasks solvable without large-scale pretraining, as shown by formal additive equivalence (δ = 0.01) between each of the four PLMs and SmallCNN specifically on C2 experimental SP vs Neither; this does not establish equivalence to B8 or on other cohorts.
3. **Audit evidence codes and validate against independent structural or experimental databases.** Within the {ab_tm_eco['n']:,}-protein pure-cluster TM {times} SP AB test cohort (denominator n = {ab_tm_eco['n']:,} proteins per feature annotation), of the {ab_tm_eco['n']:,} AB test proteins TM annotations lacked experimental ECO:0000269 in {ab_tm_eco['lacks_eco_269']:,}/{ab_tm_eco['n']:,} ({ab_tm_eco['pct_lacks_eco_269']:.1f}%, i.e., {ab_tm_eco['pct_lacks_eco_269']:.2f}%) and SP annotations in {ab_sp_eco['lacks_eco_269']:,}/{ab_sp_eco['n']:,} ({ab_sp_eco['pct_lacks_eco_269']:.1f}%, i.e., {ab_sp_eco['pct_lacks_eco_269']:.2f}%); these non-experimental fractions must not be equated with ECO:0000255 counts. Annotations carrying predicted ECO:0000255 numbered {ab_tm_eco['has_eco_255']:,}/{ab_tm_eco['n']:,} ({ab_tm_eco['pct_eco_255']:.2f}%) for TM and {ab_sp_eco['has_eco_255']:,}/{ab_sp_eco['n']:,} ({ab_sp_eco['pct_eco_255']:.2f}%) for SP, while {ab_tm_eco['has_eco_269']}/{ab_tm_eco['n']:,} ({ab_tm_eco['pct_eco_269']:.2f}%) TM and {ab_sp_eco['has_eco_269']}/{ab_sp_eco['n']:,} ({ab_sp_eco['pct_eco_269']:.2f}%) SP annotations carried ECO:0000269 (a single annotation can carry multiple ECO codes, so ECO:0000255 and ECO:0000269 fractions are non-exclusive and do not sum to 100%). In the clean {co_clean_eco['universe_n']:,}-protein Swiss-Prot cohort, {co_clean_eco['has_eco_255']:,}/{co_clean_eco['n']:,} ({co_clean_eco['pct_eco_255']:.2f}%) coiled-coil positive proteins carried ECO:0000255 and {co_clean_eco['has_eco_269']}/{co_clean_eco['n']:,} ({co_clean_eco['pct_eco_269']:.2f}%) carried ECO:0000269, with denominator n = {co_clean_eco['n']:,} coiled-coil positive proteins rather than all {co_clean_eco['universe_n']:,} proteins; among the {co_ab_eco['n']} pure-cluster coiled-coil AB positive proteins (n = {co_ab_eco['n']}), {co_ab_eco['has_eco_255']}/{co_ab_eco['n']} ({co_ab_eco['pct_eco_255']:.2f}%) and {co_ab_eco['has_eco_269']}/{co_ab_eco['n']} ({co_ab_eco['pct_eco_269']:.2f}%) carried ECO:0000255 and ECO:0000269, respectively. These percentages therefore have distinct cohort and evidence-code denominators. Benchmarks should quantify experimental ECO:0000269 coverage (such as our n = 245 *N*-linked glycosylation check), disclose backbone overlap with annotation predictors (e.g., ProtT5-XL in TMbed {citep(['bernhofer2022tmbed'])} and DeepLoc 2.0 {citep(['thumuluri2022deeploc2'])}), and report the annotation-derived confounder panel (B7 reached 0.9916 on Probe A) alongside ECO audits. OPM-vs-UniProt disagreement strata (such as our 1,830-protein analysis) should be reported as coverage and consistency diagnostics rather than independent evidence of circularity, because zero-label hydropathy baselines (B8 93.2%) show the same tracking.
4. **Separate readout pooling geometry from causal internal usage.** Linear accessibility in pooled embeddings does not establish causal layer utilization {citep(['elazar2021amnesic', 'belrose2023leace'])}. Comparing sequence-mean against within-protein residue directions, auditing readout-induced bleed amplification, and reporting closed-form causal erasure bounds against norm-matched random and orthogonal controls guard against equating correlation with internal mechanism; because erasure and probe directions can be nearly orthogonal, causal claims should name the exact direction tested and report any failed direction-validation gate.\n""")

        parts.append(sec(3, "Limitations and scope of inference"))
        parts.append(f"""Several methodological boundaries constrain our conclusions and are catalogued in our 16-item deviation ledger with dated addenda (Additional file 1: Notes S1 and S4{dash}S6). First, regarding protocol provenance and multiplicity, the OSF v2 benchmark ({citep(['osfV2Prereg'])}) and OSF v1 registration ({citep(['osfV1Prereg'])}) are both publicly accessible (anonymous OSF API public=True, schema responses, and attachment downloads verified HTTP 200 on 2026-12-28, SHA-256 matching registered metadata), and both carry prospective public timestamps prior to their respective registered analyses {citep(['vandenakker2021prereg', 'holm1979'])}. By contrast, the initial TM {times} SP plan (including a manual override after validation-only SP excision CI-low {f4(sB_v1['delta_real_ci_low'])} fell below the internal 0.20 gate), ProtT5-XL, and Ankh-base rely on locally timestamped Git commits. Holm correction was executed for the four OSF v1 primary tests and for OSF v2 P1/P2 matched four-PLM contrasts. For OSF v2 P1/P2, OSF fields 72-49/72-55 did not unambiguously fix per-cohort (m = 4) versus file-pooled family boundaries; the frozen script adjusted pooled matched PLM rows per file (m = 12 in p1_opposing.csv and m = 44 in p2_background_tost.csv), separately for vs B8 and vs SmallCNN, retaining both raw and Holm columns which we report unaltered without re-selecting family boundaries. Regarding secondary BH-FDR, BOTH registrations specified BH-FDR (q = 0.05) and neither executed it (Deviation #14, expanded by a 2026-12-28 addendum that corrects earlier revision text which disclosed only OSF v2). For OSF v1, Q18 explicitly enumerated the five secondary categories (Floor/Motif/Skyline contrasts, conditional/opposing bleed tests, residue-level probes, 5-fold CV checks, and the ECO:0000269 subset), so the non-enumeration rationale used for OSF v2 does not apply to v1. For both versions we do not back-fill post-results q-values: OSF v2 secondary family boundaries were not unambiguously fixed, and OSF v1 frozen secondary CSVs did not persist raw bootstrap p-values for those non-primary contrasts (only AUROCs, CIs, and deltas), so exact q-values cannot be computed from frozen tables without new post-hoc resampling. Consequently all OSF v1 Q18 secondary contrasts and all OSF v2 secondary contrasts outside the frozen P1/P2 Holm columns and TOST gates (P3 bleed, P4 disagreements, B2 comparisons, and post-hoc TM {times} SP SmallCNN extensions) are strictly exploratory and unadjusted, with no confirmatory secondary claim. The four OSF v1 primary Holm tests are unaffected; the ECO:0000269 subset also lacks its pre-registered bleed-tier sub-endpoint (Deviation #6 addendum). Act I test_AB (1,658 AB vs 500 Neither) was evaluated approximately 70 times across post-hoc extensions (disclosed in OSF v2 field 72-46) and is a repeatedly reused held-out cohort rather than an unseen one-time test set, whereas the OSF v2 independent OPM/ECO cohorts were evaluated once. Post-hoc TM {times} SP diagnostics (B8, SmallCNN, residue readout, cross-LEACE, error analysis, extra pairs, expanded α grid) are unadjusted; internal val_holdout overlapped layer-selection training clusters by 78.9%{dash}81.2% (1,184{dash}1,218/1,500), whereas test_AB had zero cluster overlap (Table S3). Frozen bootstrap raw p-values equal 2 min(k_le0, k_ge0)/2000 (minimum non-zero increment 0.001, exact 0.0 when no resample falls on the smaller side, without plus-one correction), and Holm values reported as 0.0 denote zero tail exceedances before and after scaling, not an exact probability of zero; intervals are percentile CIs from the same 2,000 draws. Equivalence uses inclusive TOST bounds (lo ≥ −δ and hi ≤ δ). Additionally, because UniProtKB/Swiss-Prot remained at release 2026_04 throughout execution, our queued prospective blind validation on post-2026_04 Swiss-Prot entries (Track A in OSF v2, requiring AB ≥ 200) awaits a future UniProt release.

Second, dataset construction and reference truth carry inherent selection and coverage limits. Enforcing pure 30%-identity clusters excluded 21.6%{dash}45.2% of clean dual-positive proteins residing in mixed clusters (1,637/7,571 [21.6%] in TM {times} SP, alongside 4,276 [56.5%] deduplicated pure-cluster non-representatives) and cannot eliminate pretraining exposure in UniRef50 {citep(['suzek2015uniref', 'bushuiev2024leakage', 'krishnan2026ood'])} (100/100 sampled TM {times} SP proteins were present in UniRef50; Additional file 1: Table S4). The independent benchmark is anchored to OPM structures and ECO:0000269 signal peptides, but its sequences and negative pools still derive from UniProtKB/Swiss-Prot; OPM-negative status means not recorded in OPM rather than established non-transmembrane, and OPM coverage is bounded by membrane crystallization bias and partial-construct PDB entries. In addition, although OSF v2 named OPM/PDBTM, 0 labels in the independent benchmark derive from PDBTM and all TM structural positive pools are 100% OPM-derived (such as C1 OPM TM n = 866 matched pairs and the OPM TM pool behind C3_OPP with 928 matched pairs); the counterfactual effect of adding PDBTM on candidate counts, overlap with OPM, AUROC, or TOST outcomes was not computed and is unquantified because evaluating it would require building a new independent cohort outside this no-new-experiment revision (Deviation #15). The 1,830-protein OPM-vs-UniProt disagreement analysis is therefore a coverage and consistency diagnostic, not independent evidence of predictor circularity: zero-label B8 (93.2%) and SmallCNN (96.4%) show the same UniProt tracking, so inherited hydrophobicity heuristics and PDB domain coverage likely contribute alongside predictor-derived annotations. Residual covariate imbalance was above 0.10 in matched AB vs TM-only (max |SMD| = {f4(om_av['max_abs_smd_after'])}), and independent C1, C2, and C4 cohorts showed moderate residual imbalance (max |SMD| = 0.21{dash}0.23 in Table 2; 0.19{dash}0.23 across all C1/C2/C4 subcohorts in Additional file 1: Table S14), reflecting taxonomic-domain and post-caliper length skew despite the 0.15 log-length caliper (unlike well-balanced C3_OPP at 0.0766). No tighter-caliper, stratified, weighted, or covariate-adjusted AUROC sensitivity analysis was performed, and no full-length high-resolution soluble-structure subset was analyzed; the independent PLM margins should therefore be read as suggestive. Cohorts that did not meet the n≥400 precision rule — coiled-coil {times} TM (n = 409), C4 (n = 302), C4_NOVEL (n = 166), and C4b (n = 114) — therefore withheld equivalence claims, and the independent benchmark extracted the exact 7,580-sequence union covering 100% of matched cohorts and disagreements rather than redundant un-matched negative pools.

Third, our probe-training, causal, and architectural scope covers specific frozen layers and encoder families. All linear probes followed the single-feature-versus-background protocol (A_only or B_only vs Neither) used in compositional probing benchmarks. Training directly with opposing-class negatives or multi-label objectives tests a distinct discriminative estimand and may reduce bleed (consistent with our sequence-level cross-LEACE gain of +0.0242 at {a_er} = 1.0, probe {a_reg} = 100), without altering the conclusion that background-trained probes overstate compositionality. Similarly, on C2 experimental signal peptides, formal TOST equivalence at additive δ = 0.01 reflects proximity to the 1.0 ceiling (SmallCNN 0.9902), so relative-error or logit-AUROC equivalence scales remain informative complements. Closed-form layer-8 LEACE removes all linear concept covariance at one early layer while leaving 25 downstream transformer blocks intact to reconstruct features nonlinearly or from context. Because the pre-specified direction-validation gate failed for w_mean (TM token AUROC 0.6371, SP 0.8640; cosine 0.0268/0.0206), erasure targeted w_res,within, not the mean-pooled probe direction; the ±0.03 nats/token band and −0.10 gate bound direct single-layer linear use of that residue direction (with a small reproducible SP effect, 17.19× random P95 at α = 1.0, exceeding ±0.03 at α = 2.0 where extrapolation beyond P may overshoot). Freezing ESM-2 at layer 8 for the locality gradient leaves deeper layers (where active-site, disulfide-bridge, and zinc-binding pairs peak at L16{dash}L33) untested for *N*-linked glycosylation. Finally, we audited three sequence-only PLM families (ESM-2, ProtT5-XL, and Ankh-base, noting float32 precision requirements for ProtT5-XL and Ankh-base, as well as Ankh-base's partial replication and GS-edit sensitivity; Additional file 1: Notes S4{dash}S5). B8 was introduced post-hoc after the primary test_AB evaluation; its 10 features and cutoffs were nevertheless frozen by the authors from textbook hydropathy and signal-peptide biochemistry before B8's own held-out evaluation rather than adopted from an existing benchmark, and no window-width or cutoff sensitivity scan (e.g., 15/19/23-aa windows or alternative 1.6 cutoffs) was performed. MSA-conditioned and structure-conditioned PLMs, fine-tuned encoders, oracle-span pooling, and extensively tuned nonlinear probes (our MLP-128 reference used default hyperparameters) remain open targets for future multi-layer causal and sparse-autoencoder audits {citep(['simon2025interplm'])}.\n""")

        # ==================== 4. CONCLUSIONS ====================
        parts.append(sec(2, "Conclusions"))
        parts.append(f"""For single-feature-versus-background, mean-pooled probes, high linear-probe accuracy against background negatives systematically overstates compositional biological representations in frozen protein language models. Across ESM-2 650M, ProtT5-XL, and Ankh-base, standard background contrasts masked 41%{dash}90% false-positive bleed for TM Probe A on SP-only proteins. Background performance was comparable to a post-hoc, author-constructed hydropathy baseline frozen before its own held-out evaluation; separately, equivalence was observed only for the four PLM-versus-SmallCNN comparisons on C2 (experimental SP ECO:0000269 vs Neither) on the additive AUROC scale (δ = 0.01), not to B8, and not on other tasks or cohorts. They also masked patterns consistent with secretory-pathway hitchhiking and mean-pooling dilution in *N*-linked glycosylation (an observational, exploratory interpretation) (−0.1946 below a sequon-context baseline on secreted proteins), geometric orthogonality between mean-pooled and residue-level directions at layer 8 (with LEACE at α = 1.0 showing no detectable TM reliance and a small sub-threshold SP effect on the residue direction), and strong tracking of UniProt annotations over OPM on annotation disagreements (a coverage/consistency diagnostic). Balanced opposing-class controls and OPM anchoring reveal contextual PLM margins that simple sequence filters do not match, but these margins are suggestive and subject to residual covariate imbalance. Adopting opposing-class specificity tests, strong biophysical and lightweight supervised baselines with equivalence bounds, evidence-code audits, and direction-matched causal erasure controls will place protein representation probing on a rigorous empirical footing.\n""")

        # ==================== 5. METHODS ====================
        parts.append(sec(2, "Methods"))

        parts.append(sec(3, "Study design and evidence hierarchy"))
        parts.append(f"""To guard against hindsight bias and selective reporting, every analysis in this study is explicitly tiered by protocol provenance, homology control, and multiplicity handling (Additional file 1: Table S17). Cross-field registration-to-code traceability, including OSF v1 and v2 items, is mapped in Additional file 1: Table S19. Locally timestamped pre-specified plans governed the primary TM {times} SP audit and cross-family ProtT5-XL and Ankh-base replications (commit SHAs and full audit trails in Additional file 1: Notes S1, S4, and S5). Two subsequent studies were registered on the Open Science Framework using the 25-question secondary-data template {citep(['vandenakker2021prereg'])} prior to their respective registered analyses, and both are now fully public (access verified 2026-12-28): OSF v1 ({citep(['osfV1Prereg'])}, 2026-12-25T14:24:20Z) for the feature-locality gradient and layer-8 LEACE erasure, and OSF v2 ({citep(['osfV2Prereg'])}, 2026-12-26T09:10:36Z) for single-shot independent structural and experimental validation. Post-hoc diagnostic extensions (B8 hydropathy, SmallCNN, residue-level layer-8 probes, sequence-level cross-direction LEACE, biological error profiling, active-site/disulfide-bridge/zinc-binding pairs, and the expanded ESM-2 α grid) were fit strictly on training clusters without test-set retuning and are labeled exploratory. Crucially, the Act I UniProt test_AB cohort was held out from probe fitting and layer selection but was subsequently evaluated approximately 70 times across these extensions (explicitly disclosed in OSF v2 prior-knowledge field 72-46); it is therefore described as a held-out repeated-use test cohort, not an unseen single-evaluation set. By contrast, the OSF v2 independent OPM/ECO cohorts were constructed separately with zero 30%-cluster overlap with development splits and evaluated in a single blind run after SHA-256 and git freeze.
""")

        parts.append(sec(3, "Pure-cluster four-quadrant datasets, evidence audits, and independent cohorts"))
        parts.append(f"""Reviewed, non-fragment protein entries (50{dash}1,022 aa) were streamed from UniProtKB/Swiss-Prot release 2026_04 {citep(['uniprot2025'])} (retrieval logged in results/stage5_probes/run_record.json at 2026-12-22T23:55:44+01:00; X-UniProt-Release header recorded; 538,507 raw records; 452,500 unique sequences after filtering non-standard amino acids and MD5-deduplicating exact sequence matches). Homology partitioning used MMseqs2 18-8cc5c (`--min-seq-id 0.3 -c 0.8 --cov-mode 0`) {citep(['steinegger2017mmseqs2'])}, yielding 65,333 clusters. For every feature pair (A {times} B), clusters spanning multiple annotation quadrants were discarded to enforce pure-cluster partitioning {citep(['teufel2023graphpart'])}; one representative per cluster was retained, and background Neither controls were 1:1 caliper-matched on sequence length ({dloglen_s} ≤ 0.15) within exact taxonomic-domain strata {citep(['austin2009smd'])}. Because taxonomic domain was matched exactly (all categorical domain SMDs identically 0.0) and nearest-length neighbors were drawn from >48,000 background candidates, both OSF v1 feature pairs achieved max |SMD| < 0.0001 (rounded to 0.0000 at 4 decimal places).

For TM {times} SP, pure clusters retained 10,579 TM-only, 7,026 SP-only, 1,658 dual-positive (AB), and 44,830 Neither representatives (pure-cluster OR = 1.00; clean-protein OR = 1.50). Enforcing pure-cluster partitioning excluded 1,637/7,571 (21.6%) clean AB proteins in mixed clusters and deduplicated 4,276 (56.5%) pure-cluster non-representatives. Training and validation splits drew 2,000 and 500 clusters per single-feature and negative arm, while held-out AB paired all 1,658 AB against 500 Neither representatives (prevalence 0.7683). In OSF v1, pre-execution UniProt ECO auditing triggered the pre-specified evidence gate promoting *N*-linked glycosylation {times} SP (raw 28,329 → 27,311, clean 27,533 → 26,584; pure clusters 1,422 / 5,497 / 2,737 / 53,712, OR = 18.81) to primary and demoting coiled-coil {times} TM (2,696 / 11,825 / 409 / 48,859, OR = 0.63) to secondary with mandatory 5-fold cluster CV. Applying the frozen Q9 representative rule (accession matching cluster ID, else lexicographically first) yielded n = 245/245 experimental ECO:0000269 pure-cluster AB pairs from the pre-registered target of n = 398 (Deviation #6, logged before running new probes; full checksums in Additional file 1: Note S1). Per OSF v1 Q14 H1c this subset is restricted to directional consistency without δ = 0.01 TOST: Δ sign consistency was verified for both probes, whereas the bleed-tier consistency sub-endpoint was not computed in the frozen script (recorded in the 2026-12-28 addendum to Deviation #6); the subset also belongs to the unadjusted Q18 secondary BH-FDR family (Deviation #14).

For OSF v2 ({citep(['osfV2Prereg'])}), we queried the OPM REST API {citep(['lomize2012opm'])} prior to embedding extraction (8,914 PDB IDs; 6,477 true transmembrane class type 1, excluding 989 monotopic-only entries). Mapping onto 36,232 PDB-linked reviewed Swiss-Prot proteins yielded 2,897 OPM TM proteins (2,729 alpha-helical, 177 beta-barrel, 9 dual-annotated), paired with feature-level ECO:0000269 experimental signal peptides. Although OSF v2 named OPM/PDBTM, scripts/prep_pdbtm_opm.py implemented OPM pagination and bulk classification in execute_build (type_id and classtype_id filtering, excluding monotopic type_id=2 entries, and PDB-to-UniProt mapping), whereas for PDBTM it implemented only a single-entry XML reachability check (entry 1u19.xml) in dry_run and did not implement a validated bulk membrane-type filtering or UniProt cross-reference mapping in execute_build; executing OPM-only avoided unvalidated PDBTM-to-UniProt mapping within the 2026-12-26 OSF v2 benchmark window. This code-level scope limitation and discrepancy with the OSF v2 OPM/PDBTM label were identified post-results and recorded as Deviation #15 on 2026-12-28, with no contemporaneous justification claimed. Consequently, 0 labels in the independent benchmark derive from PDBTM and TM positive pools are 100% OPM-derived (e.g., C1 OPM TM n = 866 matched pairs and the OPM TM pool behind C3_OPP with 928 matched pairs); the counterfactual effect of adding PDBTM (additional TM candidates, overlap with OPM, or changes in AUROC/TOST outcomes) was not computed and is unquantified because it would require constructing and evaluating a new independent cohort outside this no-new-experiment revision. All cohorts enforced strict zero 30%-cluster overlap with development splits, yielding 13 matched 50/50 cohorts plus 1,830 OPM-vs-UniProt disagreement proteins (486 OPM+/UniProt−; 1,344 OPM−/UniProt+). As logged prior to inference (Additional file 1: Note S6), we extracted embeddings and evaluated the exact 7,580-sequence union covering 100% of matched cohorts (6,198 sequences) and disagreements (1,830 sequences), which share 448 overlapping proteins. Pre-specified sample-size precision gates were enforced strictly (n ≥ 400 for δ = 0.01 TOST claims; 200 ≤ n < 400 primary without equivalence claims; n < 200 descriptive only). The n ≥ 400 threshold was an empirical precision rule based on expected 90% CI width for a δ = 0.01 additive-AUROC margin, not a formal power calculation.\n""")

        parts.append(sec(3, "Protein language model embeddings, layer selection, baselines, and residue readouts"))
        parts.append(f"""Float32 mean-pooled residue embeddings (excluding special and padding tokens) were extracted from three pinned encoder families with zero retraining on held-out or independent cohorts: **ESM-2 650M** (`biohub/esm2_t33_650M_UR50D`, 33 layers {citep(['lin2023esm2'])}), **ProtT5-XL-U50** (`Rostlab/prot_t5_xl_half_uniref50-enc`, 24 layers {citep(['elnaggar2022prottrans'])}; float32 required after fp16 overflow at L12/L18), and **Ankh-base** (`ElnaggarLab/ankh-base`, 48 layers, d = 768 {citep(['elnaggar2023ankh'])}; float32 mandatory due to large unnormalized late-layer activations; Additional file 1: Note S5). **Layer selection protocol (per model and analysis).** No layer was selected using held-out `test_AB` labels or scores; all selections used training/validation data only.

- **ESM-2 650M (primary TM {times} SP; OSF v2):** layers {{0, 8, 16, 25, 33}} were scanned on `main.trainval` (`A_only` vs `Neither` and `B_only` vs `Neither`; 4,000 sequences per probe) with 5-fold `StratifiedGroupKFold` CV; L8 was selected for both probes (CV AUROC 0.9795 for TM, 0.9863 for SP) and frozen in `config.py` (`FROZEN_LAYER`) at local commit `166a18e` (2026-12-22 23:56 +0100), before the initial held-out `test_AB` evaluation (2026-12-23 10:49 +0100; test_AB was subsequently reused ~70 times for post-hoc extensions, disclosed above).
- **ESM-2 650M (OSF v1 locality gradient and layer-8 LEACE):** L8 was fixed *a priori* in the OSF v1 registration (Q13) and not re-scanned.
- **ESM-2 8M, 35M, and 150M (exploratory scaling, post-hoc):** layers {{0, 2, 3, 5, 6}}, {{0, 3, 6, 9, 12}}, and {{0, 8, 15, 23, 30}}, respectively, were scanned on `main.trainval` via 5-fold `StratifiedGroupKFold` CV (selected L2, L3, and L8). This scaling analysis was run after the primary `test_AB` evaluation and is labeled exploratory/post-hoc; the ESM-2 650M layer profile across {{0, 8, 16, 25, 33}} (Additional file 1: Table S5, Fig. S2b) is likewise a descriptive post-hoc evaluation on `test_AB` and was not used for layer selection.
- **ProtT5-XL-U50:** layers {{0, 6, 12, 18, 24}} were scanned on `main.trainval` (4,000 sequences per probe, matching the n_trainval column in the frozen layer_scan.csv files) with 5-fold `StratifiedGroupKFold` CV; L6 was selected for both probes (CV AUROC {f4(t5_cv_sel['A'])} for TM, {f4(t5_cv_sel['B'])} for SP) and frozen in `results/stage9_t5/frozen_layers.json` at commit `6bce634` (2026-12-25 22:31 +0100) before any `test_AB` access.
- **Ankh-base:** layers {{0, 12, 24, 36, 48}} were scanned on `main.trainval` (4,000 sequences per probe, matching the n_trainval column in the frozen layer_scan.csv files) with 5-fold `StratifiedGroupKFold` CV; TM selected L12/48 (CV AUROC {f4(ankh_cv_sel['A'])}) and SP selected L24/48 (CV {f4(ankh_cv_sel['B'])}), frozen in `results/stage10_ankh/frozen_layers.json` at commit `d037540` (2026-12-26 01:42 +0100) before reading `test_AB`.
- **OSF v2 independent validation:** all eight models used the frozen layers above (ESM-2 L8, ProtT5-XL L6, Ankh-base L12/L24) or fixed feature/architecture definitions (SmallCNN, B8, B2, B1), with zero retuning or layer reselection on the independent cohorts.
- **Exploratory short-motif pairs (active-site {times} SP, disulfide {times} TM, zinc-binding {times} TM):** for each pair, layers {{0, 8, 16, 25, 33}} were selected on that pair's own `trainval` via 5-fold `StratifiedGroupKFold` CV (`data/stage7b_selected_layers.json`; selected TM layers L16, L33, and L25, respectively; SP probes L8) before held-out `test_AB` evaluation. No `test_AB` data were used for layer selection; however, these three pairs were introduced post-hoc after the primary `test_AB` evaluation (manifest committed at `54df6c4`, 2026-12-23 15:01 +0100), so they remain hypothesis-generating exploratory analyses rather than confirmatory tests.
- **Fixed-layer post-hoc readouts:** residue-level probes and sequence-level cross-direction LEACE used the frozen ESM-2 L8; SmallCNN has no layer-selection step (hyperparameter selection used main.trainval 5-fold CV; five seeds were reserved for post-selection stability); B8, B2, and B1 use fixed feature definitions without trainable layers.

All sequence-level probes followed the single-feature-versus-background protocol using L2-regularized `LogisticRegression` (`StandardScaler`, `class_weight="balanced"`, `C = 1/alpha` in scikit-learn {citep(['pedregosa2011sklearn'])}) with 5-fold `StratifiedGroupKFold` regularization selection (primary ESM-2 grid [0.01..100]; expanded grid [0.01..10000] for ProtT5-XL, Ankh-base, and matched ESM-2 comparison, the latter an exploratory sensitivity analysis) and validation MCC-optimal decision thresholds {citep(['chicco2020mcc'])}. Because those validation thresholds were calibrated on `val_holdout`, note that `val_holdout` overlapped layer-selection `main.trainval` clusters by 78.9%–81.2% (1,184–1,218 of 1,500 sequences); SmallCNN instead froze thresholds from 5-fold OOF `main.trainval` predictions. Exact commit hashes, cross-device float32 parity checks, and tokenization audits appear in Additional file 1: Notes S1 and S4{dash}S6.

Biophysical and supervised comparators comprised five tiers:

1. Standard B0{dash}B7 controls included length (B1), 21-D amino-acid composition (B2 {citep(['bashar2025composition'])}), shuffled-sequence embeddings (B3), label-permuted controls (B6), and the annotation-derived confounder panel (B7: length, amino-acid composition, taxonomic domain, and curated subcellular-localization keywords; Additional file 1: Table S1).
2. The post-hoc, author-constructed 10-feature Kyte{ndash}Doolittle hydropathy baseline (**B8** {citep(['kyte1982hydropathy', 'vonheijne1990signal'])}) was introduced after the primary test_AB evaluation, but its window lengths and cutoffs were frozen from textbook hydropathy and signal-peptide biochemistry before B8's own held-out evaluation (only linear probe weights were fit on training clusters); the feature set is not an existing literature benchmark, and no window-width or cutoff sensitivity scan was performed: maximum and top-3 non-overlapping 19-aa window hydropathy, window count > 1.6, relative peak position, N-terminal 30-aa mean hydropathy, N-terminal 35-aa max 9-aa hydrophobic core, N-terminal 10-aa K/R fraction, positions 15{dash}35 A/G/S/T fraction, N-terminal minus body hydropathy, and log length (Additional file 1: Note S2). The 19-aa window, >1.6 mean-hydropathy cutoff, N-terminal 30/35-aa windows, 9-aa hydrophobic core, 10-aa K/R fraction, and positions 15{dash}35 A/G/S/T fraction follow the Kyte{ndash}Doolittle scale and classical signal-peptide tripartite organization {citep(['kyte1982hydropathy', 'vonheijne1990signal'])}; sensitivities to 15/19/23-aa windows and alternative cutoffs remain untested.
3. The lightweight from-scratch one-hot **SmallCNN** (architecture `Conv1d(20, C, k=19, pad=9) -> ReLU -> masked mean||max -> Dropout(0.1) -> Linear(2C, 1)` with BCEWithLogitsLoss) contained 3,065 parameters at C = 8 (vs 1,281 ESM-2 / 1,025 ProtT5-XL / 769 Ankh-base linear probe parameters, i.e., ~2.39× [~2.4×], ~2.99×, and ~3.99×, respectively) and was therefore not parameter-matched (Deviation #16). Here `C` is the Conv1d output channel width (channels), not a regularization parameter. Hyperparameters were selected only by maximizing 5-fold `StratifiedGroupKFold` out-of-fold (OOF) AUROC on `main.trainval` (4,000 sequences per probe) over C ∈ {{4, 8}} and weight_decay ∈ {{1e-4, 1e-3, 1e-2}} (first in grid order on exact ties), with fold model seed 42 + fold_index (seeds 42–46); both probes selected C = 8 (3,065 parameters) and weight_decay = 1e-3 (OOF AUROC {f4(cnn_bc['A']['cv_oof_auroc'])} for A and {f4(cnn_bc['B']['cv_oof_auroc'])} for B). C = 4 (1,533 parameters) was closer to the 1,281-parameter ESM-2 probe, but C = 8 won on trainval OOF AUROC and was retained so that hyperparameters were not chosen on `test_AB`. Training used AdamW (lr=3e-3), cosine annealing, 25 epochs, and batch size 64; the MCC-optimal threshold was computed on OOF probabilities and frozen before test evaluation, and the final main model was retrained on full `main.trainval` with seed 42 (fold seeds 42 + fold_index, seed 42 refit). Seeds 0–4 were used only for stability assessment under the frozen selected configuration (and frozen test evaluation), never for hyperparameter selection. Because SmallCNN had ~2.4× the ESM-2 probe parameter count, SmallCNN comparisons cannot isolate pretraining from model capacity alone. Archived `results/stage10_small_cnn/run_record.json` field `note` still carries the legacy pre-execution plan string parameter-matched; that string is retained unaltered in the frozen metadata and superseded by this disclosure (Additional file 1: Note S6 and Table S11 caption).
4. Exploratory **residue-level ESM-2 layer-8 probes** were trained on 38,095 TM and 31,576 SP tokens versus Neither tokens and aggregated via max, top-15 mean, top-25 mean, 95th percentile, and mean (Additional file 1: Table S12).
5. The OSF v1 **four-tier baseline ladder** comprised Floor (20-D AA composition), Motif (sequon counts and N-X-T ratio for *N*-linked glycosylation; heptad a/d windows for coiled-coil), leak-free Context (37-D positional, charge, and sequon-context features strictly excluding SP, TM, and localization annotations for *N*-linked glycosylation; 28-D adding 3.5-period Fourier harmonics for coiled-coil), and In-domain ceiling, paired with span-fraction covariates, online MDL ratios {citep(['voita2020mdl'])}, 200-permutation control-task selectivity {citep(['hewitt2019control'])}, and 5-seed stability (Additional file 1: Table S7).\n""")

        parts.append(sec(3, "Specificity, conditional bleed, causal excision, and biological error analysis"))
        parts.append(f"""Cross-feature specificity was assessed via single-feature bleed (evaluating Probe A on SP-only vs Neither and Probe B on TM-only vs Neither against frozen 0.60 acceptable and 0.70 fail thresholds) and order-invariant optimal 1:1 50/50 caliper-matched opposing-class discrimination (AB vs SP-only and AB vs TM-only; 20-order greedy matching stability verified in Additional file 1: Note S2). On *N*-linked glycosylation {times} SP, conditional bleed additionally matched negative proteins on sequon density (n = 291) and N-terminal 9-aa core hydrophobicity (n = 227). Dual-feature causal excision replaced annotated TM and/or SP spans across 1,631 valid AB proteins with length-matched `GSGSGS...` linkers, evaluated against untouched negatives, symmetric GS-edited Neither controls (isolating edit artifacts), and B2 amino-acid composition. Post-hoc biological error profiling compared misclassified against correctly classified proteins across explicit Type II signal-anchor annotations, first-TM start coordinate, single- vs multi-pass topology, hydrophobicity, taxonomic domain, and subcellular localization using two-sided unadjusted Mann{ndash}Whitney U and Fisher exact tests (Additional file 1: Fig. S4, Tables S13 and S18). In Fig. S4b, the 50-aa vertical line is a positional coordinate reference on first-TM start position, whereas the Type II signal-anchor proxy in Table S13 is defined by TM span length ≤50 aa or an explicit signal-anchor note (not first-TM start position); Table S13 group-error composition percentages (such as 36.41% vs 18.73%) are shares within the error and non-error sets respectively, whereas Fig. S4c plots within-group false-negative rates.\n""")

        parts.append(sec(3, "Closed-form LEACE concept erasure and statistical inference"))
        parts.append(f"""Closed-form **LEACE** {citep(['belrose2023leace'])} computes the minimal-distortion oblique projection $P$ that zeros the cross-covariance $\\Sigma_{{XZ}}$ between layer-8 activations $X$ and binary concept labels $Z$, with dose scaling $X' = X + \\alpha(P(X) - X)$. In the prospectively registered token-level MLM design (TM n = 500, SP n = 495 held-out `val_holdout` proteins, distinct from test_AB; all erasure directions were fit on 400 training-cluster proteins with zero cluster overlap with `val_holdout`), LEACE and all comparison directions were fit strictly on training-cluster tokens and applied at layer 8 across $\\alpha \\in \\{{0, 0.5, 1.0, 1.5, 2.0\\}}$. Primary endpoints measured amino-acid-matched span minus non-span MLM log-probability shift ($\\Delta\\Delta\\log p$, nats/token) against pre-specified ±0.03 nats/token and ≤ −0.10 nats/token effect-size thresholds (reported relative to the random-direction P95 noise scale: 0.00059 SP; 0.00100 TM), 20 isotropic and 20 orthogonal norm-matched random directions, and opposing/permuted/hydrophobicity controls (Additional file 1: Note S3, Table S8). Direction validation required token AUROC ≥ 0.75 and cosine ≥ 0.50 against the mean-pooled probe direction; both features failed gate 4.2 and switched to within-protein AA-matched w_res,within, so the experiment tests that residue direction and not w_mean. Because w_mean failed direction validation only, closed-form LEACE(w_mean) erasure was never run and its causal effect is untested; the Rank-1 projection (w_mean) condition is a rank-1 projection control along w_mean, not closed-form LEACE erasure of w_mean, and does not constitute a test of LEACE(w_mean). All full LEACE results are restricted to w_res,within at layer 8 and stated dose α (canonical α = 1.0). Doses α > 1 extrapolate beyond the minimal-distortion projection P. In the post-hoc sequence-level cross-direction design (A ↔ B), LEACE was applied at full erasure dose {a_er} = 1.0 to frozen ESM-2 layer-8 sequence-mean embeddings, with cross-direction logistic probes regularized at {a_reg} = 100 or 1,000 (the probe_grid keys a100 and a1000 denote sequence-probe regularization {a_reg}, distinct from erasure dose {a_er}) fit on training embeddings (residual cross-covariance ≤ 9.5e-15) and evaluated on held-out opposing and background cohorts with 20 isotropic, 20 orthogonal, and 5 permuted controls (Additional file 1: Table S12).

All AUROC point estimates, paired differences, and 95% or 90% confidence intervals used 2,000 paired cluster-bootstrap resamples with percentile intervals {citep(['field2007clusterboot'])}. For the OSF v2 bootstrap tests, raw two-sided p-values in the frozen CSVs follow the exact script formula `_boot_p_two_sided` = 2 × min(mean(diff ≤ 0), mean(diff ≥ 0)) with 2,000 draws: the smallest non-zero raw value is 1/1,000 = 0.001, and zero tail exceedances produce exact raw 0.0 with no `(b+1)/(B+1)` correction. Applying `_holm_adjust` multiplies positive p-values by step-down factors and maps 0.0 to 0.0; we therefore report frozen CSV values verbatim (including 0.0, which means 0/2,000 smaller-tail resamples and not a true probability of zero) and never replace a frozen zero count with an arbitrary nonzero threshold. We also avoid quoting a one-sided single-draw precision label for these doubled two-sided Holm quantities. For α=1.0 LEACE, `erasure_summary.csv` (Table S16 and Fig. 3b error bars) provides canonical 95% CIs and `erasure_dose_response.csv` (Table S8 and Fig. 3a error bars) provides sensitivity intervals from the same non-independent sequential `np.random.default_rng(742)` stream (seed 742 = MAIN_SEED 42 + 700, draw order SP then TM, LEACE then Rank-1, four dose draws followed by the summary α=1.0 draw). Input SHA-256 values (`checkpoint_TM.csv` `{ci_prov['checkpoint_TM_sha256']}`, `checkpoint_SP.csv` `{ci_prov['checkpoint_SP_sha256']}`, script `ext_step4_erasure.py` `{ci_prov['script_sha256']}`), git archive commit `{ci_prov['archive_git_commit']}`, and deterministic post-hoc locator `{ci_prov['run_locator']}` (not an original run_id) are archived in Note S3. AUROC differences were computed from unrounded values. Precision convention: Main Table 2 descriptive cohorts with n < 400 report AUROCs to three decimals; other tables report AUROCs and CIs to four decimals; CV mean AUROCs are reported to four decimals (never six); nats/token MLM log-probability shifts and random P95 noise scales are reported consistently to five decimal places. Multiplicity used Holm's step-down procedure {citep(['holm1979'])} for the 4 OSF v1 primary tests and for frozen file-pooled OSF v2 P1 (m = 12) and P2 (m = 44) matched four-PLM rows, separately for `p_vs_B8` and `p_vs_SmallCNN`; we report these frozen columns without post-hoc family re-specification. Secondary BH-FDR was not executed for either OSF v1 (Q18 explicitly enumerated five secondary categories; raw bootstrap p-values were not saved for those secondary contrasts in the frozen CSVs) or OSF v2 (72-49/72-55 did not unambiguously fix family boundaries; all frozen P3 raw p and non-Holm secondary contrasts retained unaltered). This omission is disclosed in Deviation #14 with its 2026-12-28 addendum covering OSF v1 and mapped in Tables S17 and S19, with all secondary results downgraded to unadjusted exploratory status and no back-filled q-values. Equivalence testing applied TOST on the 90% paired cluster-bootstrap CI at δ = 0.01 with δ = 0.005 and 0.02 sensitivities {citep(['lakens2017equivalence'])}, using inclusive bounds (ci90_lo ≥ −δ and ci90_hi ≤ δ, matching `_tost_verdict` in the frozen script) and n≥400 precision gating. The registered meaningful-advantage rule (Δ ≥ 0.02 and 95% CI lower > 0.005, OSF v2 fields 72-49/72-51) is evaluated alongside TOST and Holm from the archived Δ and CI columns (see Results and Note S6). On C2, PLMs reduced 1 − AUROC by 37%–54% relative to SmallCNN. Single-shot OSF v2 inference ran in float32 with exact 0.000e+00 truncation parity and deterministic seed-42 point-estimate parity (0.9894 / 0.9899) for SmallCNN.\n""")

        parts.append(sec(3, "Use of Large Language Models and AI-Assisted Workflow Disclosure"))
        parts.append(f"""In accordance with *BMC Bioinformatics* and Springer Nature policy, use of large language models (LLMs) and AI-assisted workflows is documented here in Methods (and cross-referenced from Declarations). The primary AI model family used in the project was Google Gemini (accessed through Google Antigravity coding and research agents, including Gemini model variants used for planning and execution as recorded in project logs; the principal research direction, experimental choices, and oversight remained with the human author). Four categories of AI tools were used during software, analysis verification, or manuscript preparation: (i) **Google Antigravity / Google Gemini** (Google): pipeline and analysis-script implementation, Colab and local embedding job orchestration, statistical consistency checks, programmatic matplotlib figure scripting, literature lookup assistance, and manuscript drafting/revision; (ii) **Anthropic Claude** (Anthropic): coding assistance, manuscript drafting and revision support, and bibliographic cross-checking; (iii) **OpenAI ChatGPT / Codex** (OpenAI): coding assistance and manuscript drafting/revision support; and (iv) **Tencent WorkBuddy AI** (Tencent): manuscript revision, consistency auditing, citation verification, and figure-production support. Specific model sub-version strings and exact per-call version dates were not systematically archived in run metadata for these conversational/agent sessions and are therefore stated honestly as not recorded rather than back-filled with guessed model identifiers. Informal early brainstorming tools that did not contribute to analysis code, results, or manuscript text are not listed as study tools. All AI-generated code and analytical outputs were run and verified by the human author against frozen result CSV/JSON files; every reported metric in this manuscript is programmatically injected from archived outputs by `paper/build_paper.py` with a zero-drift check against frozen baseline metrics. No LLM is credited with authorship; all scientific decisions (feature-pair selection and promotion, OSF registrations, deviation approvals, interpretation boundaries) and final responsibility for data, claims, and citations rest solely with Mamutijiang Saimaiti. All figures are deterministic programmatic data visualizations rendered via Python (matplotlib) from frozen CSV and JSON outputs, not generative-AI images.

""")
        # ==================== LIST OF ABBREVIATIONS ====================
        parts.append(sec(2, "List of Abbreviations"))
        parts.append(
            "AA: Amino acid; AUPRC: Area under the precision–recall curve; AUROC: Area under the receiver operating characteristic curve; "
            "CI: Confidence interval; CNN: Convolutional neural network; CV: Cross-validation; ECO: Evidence and Conclusion Ontology; "
            "LEACE: Least-squares concept erasure; MCC: Matthews correlation coefficient; MDL: Minimum description length; "
            "MLM: Masked language modeling; OPM: Orientations of Proteins in Membranes; OR: Odds ratio; OSF: Open Science Framework; "
            "PDB: Protein Data Bank; PLM: Protein language model; SMD: Standardized mean difference; SP: Signal peptide; "
            "TM: Transmembrane helix; TOST: Two one-sided tests.\n"
        )

        # ==================== SUPPLEMENTARY INFORMATION ====================
        parts.append(sec(2, "Supplementary Information"))
        parts.append(
            "Additional file 1 (.pdf): Supplementary Notes S1–S6 (protocol provenance, complete 16-item deviation ledger, baseline formulas, "
            "LEACE formulation, cross-family verification, and OSF v2 checksums), Figures S1–S4 (leakage controls, scaling/layer/pooling "
            "profiles, exploratory extra feature pairs, and biological error case analysis), and Tables S1–S19 (complete per-model, "
            "per-cohort, dose–response, cross-erasure, error-enrichment, independent benchmark metrics, and OSF traceability mapping).\n"
        )

        # ==================== DECLARATIONS ====================
        parts.append(sec(2, "Declarations"))
        _gh_url = rel_info.get("github_url", "https://github.com/2488show/esm2-compositional-probe")
        _zen_doi = rel_info.get("zenodo_doi") or ""
        _rel_tag = rel_info.get("release_tag") or "v1.0.0"
        if _zen_doi:
            _avail_tex_code = (
                f"Analysis code, frozen cluster splits, SHA-256 checksum manifests, result tables, and manuscript/figure generation scripts are publicly available on GitHub in release {_rel_tag} (archived permanently in Zenodo under DOI {_zen_doi}; both archives were anonymously verified accessible on {rel_info.get('verified_date', '2026-12-28')}) "
                f"{citep(['githubRepo', 'zenodoArchive'])}."
            )
        elif rel_info.get("github_public_verified"):
            _avail_tex_code = (
                f"Analysis code, frozen cluster splits, SHA-256 checksum manifests, result tables, and manuscript/figure generation scripts are publicly available on GitHub (public visibility verified anonymously on {rel_info.get('verified_date', '2026-12-28')}) {citep(['githubRepo'])}. "
                f"Tagged releases are archived via Zenodo."
            )
        else:
            _avail_tex_code = "Code archiving in progress (unverified public release)."
        parts.append(f"""**Ethics approval and consent to participate:** Not applicable. This computational study analyzes solely publicly available UniProtKB/Swiss-Prot protein sequences and OPM structural metadata.

**Consent for publication:** Not applicable.

**Availability of data and materials:** All primary sequences and annotations derive from UniProtKB/Swiss-Prot release 2026_04 (CC BY 4.0 {citep(['uniprot2025'])}) and the OPM database {citep(['lomize2012opm'])}. Both preregistrations are publicly accessible on OSF without login: OSF v1 ({citep(['osfV1Prereg'])}, timestamp 2026-12-25T14:24:20Z) and OSF v2 ({citep(['osfV2Prereg'])}, timestamp 2026-12-26T09:10:36Z), with public reachability and registered-file SHA-256 checksums verified on 2026-12-28. {_avail_tex_code}

**Competing interests:** The author declares no competing financial or non-financial interests.

**Funding:** This research received no external grant funding.

**Authors' contributions:** Mamutijiang Saimaiti: Conceptualization, Methodology, Data curation, Investigation, Formal analysis, Visualization, Software, Writing {ndash} original draft, Writing {ndash} review & editing. The author read and approved the final manuscript and is the corresponding author.

**Acknowledgements:** The author thanks the maintainers of UniProtKB, OPM, ESM-2, ProtTrans, Ankh, scikit-learn, and the open-source scientific Python ecosystem. AI-assisted workflow use is disclosed in Methods (Section "Use of Large Language Models and AI-Assisted Workflow Disclosure") in accordance with journal policy.

""")
        if mode == "md":
            parts.append("## References\n")
        else:
            parts.append("{\\small\n\\bibliographystyle{vancouver}\n\\bibliography{refs}\n}\n\\end{document}\n")
        return "\n".join(parts)

    # ==================== RENDER SUPPLEMENTARY INFORMATION (ADDITIONAL FILE 1) ====================

    def render_si(mode: str) -> str:
        def citep(keys: list[str]) -> str:
            return "[" + "; ".join(f"@{k}" for k in keys) + "]" if mode == "md" else "\\citep{" + ", ".join(keys) + "}"

        def sec(lvl: int, num_prefix: str, title: str) -> str:
            if mode == "md":
                return f"{'#' * lvl} {num_prefix}{title}\n"
            t_tex = _to_ascii_tex(title)
            return f"\\section{{{t_tex}}}\n" if lvl == 2 else f"\\subsection{{{t_tex}}}\n"

        dash = "–" if mode == "md" else "--"
        times = "×" if mode == "md" else "$\\times$"

        def fig_ref(label_id: str, stem: str, cap: str) -> str:
            if mode == "md":
                return f"![Fig. {label_id}. {cap}](figures/{stem}.png)\n"
            return "\n".join([
                "\\begin{figure}[htbp]",
                "\\centering",
                f"\\includegraphics[width=0.97\\textwidth]{{figures/{stem}.pdf}}",
                f"\\caption{{{_tex_escape_text(cap)}}}",
                f"\\label{{fig:{label_id}}}",
                "\\end{figure}\n",
            ])

        title_si = (
            "Additional file 1 (Supplementary Information): High linear-probe accuracy overstates compositional "
            "representations in protein language models: baselines, concept erasure, and structural validation of "
            "mean-pooled background-trained probes"
        )
        parts = []
        if mode == "md":
            parts.append(f"""---
title: "{title_si}"
author: "Mamutijiang Saimaiti, Freie Universität Berlin, Fachbereich Biologie, Chemie, Pharmazie, Takustrasse 6, 14195 Berlin, Germany (Corresponding author: Mamutijiang Saimaiti; ORCID: 0009-0002-6208-058X; mamutijias02@zedat.fu-berlin.de)"
date: "December 28, 2026"
bibliography: refs.bib
csl: vancouver.csl
---
""")
        else:
            parts.append(rf"""\documentclass[10pt,a4paper]{{article}}
\usepackage[utf8]{{inputenc}}
\usepackage[T1]{{fontenc}}
\usepackage{{textcomp}}
\usepackage{{microtype}}
\usepackage[margin=1.9cm]{{geometry}}
\usepackage{{amsmath,amssymb}}
\usepackage{{booktabs}}
\usepackage{{tabularx,array}}
\newcolumntype{{L}}{{>{{\raggedright\arraybackslash}}X}}
\usepackage{{longtable}}
\usepackage{{graphicx}}
\usepackage[font=small,labelfont=bf]{{caption}}
\usepackage{{xcolor}}
\definecolor{{academicblue}}{{HTML}}{{1B4F72}}
\usepackage[numbers,sort&compress]{{natbib}}
\usepackage{{hyperref}}
\hypersetup{{colorlinks=true,linkcolor=academicblue,citecolor=academicblue,urlcolor=academicblue}}
\renewcommand{{\arraystretch}}{{1.12}}
\renewcommand{{\topfraction}}{{0.85}}
\renewcommand{{\bottomfraction}}{{0.85}}
\renewcommand{{\textfraction}}{{0.10}}
\renewcommand{{\floatpagefraction}}{{0.75}}
\emergencystretch=4em
\setlength{{\bibsep}}{{2.0pt}}
\renewcommand{{\thetable}}{{S\arabic{{table}}}}
\renewcommand{{\thefigure}}{{S\arabic{{figure}}}}
\renewcommand{{\thesection}}{{Note S\arabic{{section}}}}
\title{{{title_si}}}
\author{{Mamutijiang Saimaiti \\ Freie Universit\"at Berlin, Fachbereich Biologie, Chemie, Pharmazie \\ Takustrasse 6, 14195 Berlin, Germany \\ Corresponding author: Mamutijiang Saimaiti \\ \texttt{{mamutijias02@zedat.fu-berlin.de}} $\cdot$ ORCID: \href{{https://orcid.org/0009-0002-6208-058X}}{{0009-0002-6208-058X}}}}
\date{{December 28, 2026}}
\begin{{document}}
\maketitle
""")

        parts.append("**Contents.** Notes S1–S6 (protocol provenance, deviations, baseline and LEACE specifications, cross-family replication, and OSF v2 checksums) are presented first, followed by Figures S1–S4; Tables S1–S19 (including the former main-text locality-gradient, LEACE, and evidence-hierarchy tables as Tables S15–S17, the complete 142-row enrichment table as Table S18, and the OSF-field traceability map (covering OSF v1 and OSF v2 fields plus v1 H1c and v2 meaningful-advantage items) as Table S19). All notes are grouped first (Note S1-S6), then figures (Figure S1-S4), then tables (Table S1-S19 in strict numeric order).\n")
        parts.append(sec(2, "Note S1. ", "Protocol Provenance, Deviations 1–7, and Cross-Device Parity"))
        parts.append(f"""- **Timestamp provenance:** Primary TM {times} SP hypotheses and primary `B3` baseline rules were recorded in an internal analysis plan (local Git commit `a01d15a`) before embedding caching. The feature-locality gradient (`CARBOHYD_Nlinked {times} SP`, `COILED {times} TM`) and Layer-8 LEACE erasure were prospectively registered using the van den Akker et al. 25-question template {citep(['vandenakker2021prereg'])} on OSF ({citep(['osfV1Prereg'])}; timestamp `2026-12-25T14:24:20Z`, matching OSF API `date_registered` to the second); public reachability was verified anonymously on `2026-12-28` (`public=True`, `withdrawn=False`, schema responses HTTP 200, and pre-registration markdown attachment download HTTP 200 with SHA-256 identical to OSF registered metadata). Full local Git commit SHAs: `a01d15a0c917554f0a19b70424a2a99edf793a21` (initial preregistration/config freeze), `166a18e986aeb5b607f216098e8573df41538f36` (TM {times} SP layer freeze), `54df6c4622bb57303a527dc8ef8418027182ea50` (exploratory robustness), `6bce634398b52d8a4c4aeb1af6c297ebcb4dd428` (ProtT5-XL layer freeze), and `d0375400926403e1cd6ac1d140c916c8513af549` (Ankh-base layer freeze).
- **Deviation numbering map (17 historical ledger rows ↔ 16 numbered deviations #1–#16):** numbered deviations #1–#12 map to historical rows 1–12 of the project deviation log file (historical rows retained verbatim, pre-registration not rewritten); numbered deviation #13 combines the two 2026-12-26 OSF v2 Track B historical rows (row 13: 7,580-sequence extraction scope; row 14: local Apple M2 MPS float32 platform); and deviations #14–#16, appended on `2026-12-28`, are rows 15–17 covering BH-FDR non-execution, OPM-only label sourcing, and SmallCNN non-parameter-matching. Thus the historical table has 17 rows while the manuscript and SI consistently cite 16 numbered deviations.
- **Deviations #1–#7 (see Note S6 for Deviations #8–#16 of the 16-item ledger):** (1) Primary `B/V1_excision` (`Δ_real = {sf4(sB_v1['delta_real'])}` [`{sf4(sB_v1['delta_real_ci_low'])}`, `{sf4(sB_v1['delta_real_ci_high'])}`]) fell below the internal `0.20` CI-low gate and was manually overridden; `A/V1_excision` (CI-low `{f4(sA_v1['delta_real_ci_low'])}`, `n = 413`) lay in `[0.20, 0.25]`. (2) Earlier internal note misdiagnosing `final_eval.py:346` (`delta_ci_low > -0.10 or delta_ci_high >= 0`) was retracted because it is logically equivalent to `(low <= 0 <= high) or (low > -0.10)`. (3) `B7_no_loc_confounders`, `B8_hydro_window`, cross-feature specificity, and dual-feature `AB` excision were added post-hoc without multiplicity correction. (4) `oracle_span` pooling was omitted from scaling/pooling runs. (5) Scaling and extra-pair extraction moved from Colab T4 (HTTP 503) to ModelScope NVIDIA A10 (`PyTorch 2.13.0+cu130`, `transformers 5.16.1`, `scikit-learn 1.10.0`). (6) In the locality-gradient audit (`CARBOHYD_Nlinked`), the pre-representative evidence audit counted `398` `ECO:0000269` pure-cluster `AB` proteins (taking first row per cluster); applying the frozen OSF Q9 representative rule (`accession == cluster_id`, else lexicographically first) retained **`245` matched `ECO:0000269` pairs** (`245/245`). All manuscript claims use **`245`** and report both denominators alongside this provenance. **Addendum (2026-12-28 audit follow-up to Deviation #6):** while the ΔAUROC sign endpoint was verified on the realized `245/245` pairs (both probes positive vs Context), the second pre-registered H1c sub-endpoint — **bleed-tier consistency on the ECO:0000269 subset** — was NOT computed in `ext_step3_gradient.py` (the frozen code computes only `AB vs Neither` subset AUROC, Context AUROC, Δ, and `sign_match`, and writes no subset bleed row in `gradient_bleed_and_conditional.csv`). No subset bleed tier or `δ = 0.01` TOST is claimed; the missing sub-endpoint is recorded here and in Table S19 and all subset results are unadjusted Q18 secondary analyses (see #14 addendum). (7) In Layer-8 LEACE direction validation, both `TM` (`w_mean` token AUROC `{f4(g42['TM']['w_mean_token_val_auroc'])}`, `cos = {f4(g42['TM']['cos_w_mean_w_res'])}`) and `SP` (`{f4(g42['SP']['w_mean_token_val_auroc'])}`, `cos = {f4(g42['SP']['cos_w_mean_w_res'])}`) failed the `AUROC >= 0.75` and `cos >= 0.50` criteria and auto-switched to within-protein AA-matched `w_res_within` per OSF Q19–Q20.
- **Hashes & software environments:** Primary TM {times} SP `splits_sha256` = `6eb0e0cec7881e72f6586d2e885a73c1820edf1093f28c419120f981b473a277`; Extension raw download `swissprot_2026_04_ext_coiled_carbohyd.tsv.gz` SHA-256 = `88103eeafa009aafdfaa9d7e8f4290deada0e99154851c4402db8706ac11475d`; `data/ext_splits.json` SHA-256 = `85ec7cd9c30aca077a64e54bfa4dcd9b160bba13d44d35ab46517dac8d0cf75a`. Local environment: `Python 3.12.13`, `NumPy 2.4.6`, `pandas 2.2.3`, `scikit-learn 1.10.0`, `PyTorch 2.14.1`, `transformers 5.24.1`, `h5py 3.14.0`, `MMseqs2 18-8cc5c`.
- **Cross-machine parity:** Layer-8 LEACE Colab T4 (`torch 2.14.1+cu130`, `transformers 5.24.1`, `scikit-learn 1.10.0`) vs local M2 MPS on direction validation: exact **`Δ = +0.0000`** across all metrics for both `TM` and `SP`. Split-forward logits (`L0`{dash}`L8` then `L9`{dash}`L33`) matched full forward with `max_abs_diff = 0.000e+00`. ModelScope A10 vs T4 (`650M`, 10 sequences): L8 `max_abs_diff = {m['parity_ms']['layer_8']['max_abs_diff']:.3e}`, `min_cos_sim = {m['parity_ms']['layer_8']['min_cos_sim']:.8f}`; L33 `max_abs_diff = {m['parity_ms']['layer_33']['max_abs_diff']:.3e}`.\n""")

        parts.append(sec(2, "Note S2. ", "Exact Baseline Specifications, ECO Audit, and Matching Stability"))
        parts.append(f"""- **`B8_hydro_window` (10-D, post-hoc; frozen before its own held-out evaluation):** `[kd19_max, kd19_top3_nonoverlap, n_nonoverlap_windows_gt_1p6, rel_pos_max_w19, nt30_mean_kd, nt35_max_hcore9, nt10_KR_frac, c15_35_AGST_frac, nt30_minus_rest_kd, log_len]`, fit via 5-fold cluster-grouped CV (`alpha = 0.01`).
- **Extension 4-tier ladder:** `Floor` = 20-D amino-acid frequencies; `Motif` = sequon count/density + N-X-T ratio (`CARBOHYD_Nlinked`), heptad `a/d` hydrophobic window (`COILED`), KD window (`TM`/`SP`); `Context` = `Motif` + positional/charge/length statistics (37-D for `CARBOHYD_Nlinked`, strictly excluding SP/TM/localization annotations; 28-D with 3.5-period Fourier harmonics for `COILED`); `Skyline` = annotation-keyword upper ceiling (reference only).
- **Evidence-code audit & N-linked filter:** Clean `452,500`-protein rates (`ECO:0000255` predicted / `ECO:0000269` experimental): for `COILED`, {co_clean_eco['has_eco_255']:,}/{co_clean_eco['n']:,} (`{co_clean_eco['pct_eco_255']:.2f}%`) and {co_clean_eco['has_eco_269']}/{co_clean_eco['n']:,} (`{co_clean_eco['pct_eco_269']:.2f}%`) among denominator n = {co_clean_eco['n']:,} clean coiled-coil positive proteins within the {co_clean_eco['universe_n']:,} clean Swiss-Prot universe (denominator = {co_clean_eco['n']:,} coiled positives, not all {co_clean_eco['universe_n']:,}); in pure-cluster coiled-coil AB positive proteins, {co_ab_eco['has_eco_255']}/{co_ab_eco['n']} (`{co_ab_eco['pct_eco_255']:.2f}%`) and {co_ab_eco['has_eco_269']}/{co_ab_eco['n']} (`{co_ab_eco['pct_eco_269']:.2f}%`) with denominator n = {co_ab_eco['n']} positive proteins (triggering evidence-gate demotion). For the other clean-cohort rates (all denominators are clean feature-positive proteins within the 452,500 clean Swiss-Prot universe): `CARBOHYD_Nlinked` `92.91% / 8.40%` (`24,698/26,584` ECO:0000255 and `2,233/26,584` ECO:0000269 among denominator n = `26,584` clean `CARBOHYD_Nlinked`-positive proteins; raw `28,329 → 27,311`, clean `27,533 → 26,584`); `TM` `91.84% / 0.99%` (`58,917/64,152` and `637/64,152`, denominator n = `64,152` clean TM-positive proteins); `SP` `78.49% / 9.24%` (`30,916/39,390` and `3,639/39,390`, denominator n = `39,390` clean SP-positive proteins). Separately, within the {ab_tm_eco['n']:,}-protein pure-cluster TM {times} SP AB test cohort (denominator n = {ab_tm_eco['n']:,} proteins per feature annotation): TM annotations lacked experimental `ECO:0000269` in {ab_tm_eco['lacks_eco_269']:,}/{ab_tm_eco['n']:,} (`{ab_tm_eco['pct_lacks_eco_269']:.1f}%` / `{ab_tm_eco['pct_lacks_eco_269']:.2f}%`) and SP annotations in {ab_sp_eco['lacks_eco_269']:,}/{ab_sp_eco['n']:,} (`{ab_sp_eco['pct_lacks_eco_269']:.1f}%` / `{ab_sp_eco['pct_lacks_eco_269']:.2f}%`), whereas the non-`ECO:0000269` lack must not be conflated with `ECO:0000255` predicted evidence, which numbered {ab_tm_eco['has_eco_255']:,}/{ab_tm_eco['n']:,} (`{ab_tm_eco['pct_eco_255']:.2f}%`) for TM and {ab_sp_eco['has_eco_255']:,}/{ab_sp_eco['n']:,} (`{ab_sp_eco['pct_eco_255']:.2f}%`) for SP. Annotations carrying `ECO:0000269` were {ab_tm_eco['has_eco_269']}/{ab_tm_eco['n']:,} (`{ab_tm_eco['pct_eco_269']:.2f}%`) for TM and {ab_sp_eco['has_eco_269']}/{ab_sp_eco['n']:,} (`{ab_sp_eco['pct_eco_269']:.2f}%`) for SP; a single annotation can carry multiple ECO codes, so `ECO:0000255` and `ECO:0000269` fractions are non-exclusive and do not sum to 100%. These denominators must not be merged with the clean-cohort or coiled-coil AB rates. Mixed-cluster exclusions removed `21.62%` (`TM {times} SP`), `35.54%` (`COILED {times} TM`), and `45.20%` (`CARBOHYD_Nlinked {times} SP`) of clean `AB` proteins.
- **Primary TM {times} SP `B3` cosine & 20-order greedy matching stability:** Full-set `B3` cosine L8 (`trainval` `n = 7,500`: `mean = {f4(w5sm['b3_full_cosine_L8']['trainval_7500']['mean'])}`, `>0.99 = {pct2(w5sm['b3_full_cosine_L8']['trainval_7500']['frac_gt_0.99'])}`; `test_AB` `n = 2,158`: `mean = {f4(w5sm['b3_full_cosine_L8']['test_AB_2158']['mean'])}`). 20-order random greedy caliper matching: `AB vs Neither` `n = {g20['AB_vs_Nte']['n_pairs_min']}`{dash}`{g20['AB_vs_Nte']['n_pairs_max']}`, `A = {f4(g20['AB_vs_Nte']['aurocs']['A_MAIN']['mean'])} ± {f4(g20['AB_vs_Nte']['aurocs']['A_MAIN']['std'])}`, `B = {f4(g20['AB_vs_Nte']['aurocs']['B_MAIN']['mean'])} ± {f4(g20['AB_vs_Nte']['aurocs']['B_MAIN']['std'])}`; `AB vs B_only` `A = {f4(g20['AB_vs_B_val']['aurocs']['A_MAIN']['mean'])} ± {f4(g20['AB_vs_B_val']['aurocs']['A_MAIN']['std'])}`; `AB vs A_only` `B = {f4(g20['AB_vs_A_val']['aurocs']['B_MAIN']['mean'])} ± {f4(g20['AB_vs_A_val']['aurocs']['B_MAIN']['std'])}`.
- **Randomization & convergence:** Label-shuffled `B6` (200 draws) averaged `{f4(m['perm_summary']['A']['mean'])}` (A) and `{f4(m['perm_summary']['B']['mean'])}` (B); Hewitt & Liang full-pipeline cluster label-shuffle B6 selectivity `{f4(w2m['perm200_selectivity']['A']['perm200_mean_selectivity'])}` (A) and `{f4(w2m['perm200_selectivity']['B']['perm200_mean_selectivity'])}` (B; mean permuted AUROCs 0.5003/0.5010). Separately, Table S7 locality `perm200_selectivity` rows come from `ext_step3_gradient.py` with sequence-level permutation of training labels at frozen `alpha` and `max_iter=300` (no convergence check logged) scored on `val_holdout`; for `CARBOHYD` A the mean permuted AUROC was `0.5213` (SD `0.0297`), an unresolved null-distribution anomaly flagged in Table S7 whose `0.4487` difference is treated as descriptive QC only. `TM {times} SP` full `AB vs Neither` MCC at frozen thresholds: `A = {f4(ab['probes']['A']['test_mcc_at_frozen_thr'])}`, `B = {f4(ab['probes']['B']['test_mcc_at_frozen_thr'])}`.\n""")

        parts.append(sec(2, "Note S3. ", "LEACE Erasure Formulation and Extension Controls"))
        parts.append(rf"""Closed-form **LEACE** {citep(['belrose2023leace'])} constructs the minimal-distortion oblique projection $P$ zeroing the cross-covariance $\Sigma_{{XZ}}$ between layer-8 token representations $X \in \mathbb{{R}}^{{1280}}$ and binary residue labels $Z \in \{{0,1\}}$. Post-erasure cross-covariance norm equaled `0.0` for both `TM` (`9,566` train / `7,164` val tokens) and `SP` (`9,452` train / `7,072` val tokens). Dose scaling applies $X' = X + \alpha(P(X) - X)$ at layer 8 across $\alpha \in \{{0, 0.5, 1.0, 1.5, 2.0\}}$. Complete dose–response and random-direction null distributions appear in Table S8. **The canonical α=1.0 interval is the `erasure_summary.csv` interval reported in Table S16 and Fig. 3b error bars; the `erasure_dose_response.csv` interval in Table S8 (α=1.0 LEACE rows marked `sens. CI`) and Fig. 3a shaded bands is a sensitivity interval, not an independent bootstrap.** Point estimates are identical, but the intervals are NOT independent: they are sensitivity intervals drawn later/earlier in the same shared bootstrap RNG stream. Both outputs come from `ext_step4_erasure.py::summarize_erasure` with one shared `np.random.default_rng({ci_prov['seed']})` stream (`seed = {ci_prov['seed']}` = `MAIN_SEED 42 + 700`, `n = {ci_prov['n_boot']:,}` paired cluster-bootstrap draws) advancing through feature and method/dose loops in fixed order: features iterate in sorted order (SP then TM); within each feature, methods iterate in fixed order (LEACE first, then Rank-1): for each method, the dose loop over ALPHAS[1:] = [0.5, 1.0, 1.5, 2.0] consumes 4 draws and that method's summary α=1.0 endpoint draw immediately follows as the 5th bootstrap call of that method block (so the LEACE summary draw precedes all four Rank-1 dose draws; prior-feature draws also advance the stream). Consequently, within the same method block, the α=1.0 dose-loop row (2nd draw of the block) and the α=1.0 summary endpoint (5th draw of the block) receive distinct sequential Monte Carlo draws. Exact α=1.0 endpoint comparison (mean; canonical 95% CI vs sensitivity 95% CI): SP `w_res` mean `{ci_ep_sp['point']:.5f}`, canonical `[{ci_ep_sp['canonical_ci95'][0]:.5f}, {ci_ep_sp['canonical_ci95'][1]:.5f}]` vs sensitivity `[{ci_ep_sp['sensitivity_ci95'][0]:.5f}, {ci_ep_sp['sensitivity_ci95'][1]:.5f}]`; TM mean `{ci_ep_tm['point']:.5f}`, canonical `[{ci_ep_tm['canonical_ci95'][0]:.5f}, {ci_ep_tm['canonical_ci95'][1]:.5f}]` vs sensitivity `[{ci_ep_tm['sensitivity_ci95'][0]:.5f}, {ci_ep_tm['sensitivity_ci95'][1]:.5f}]`. Input files are `checkpoint_TM.csv` (SHA-256 `{ci_prov['checkpoint_TM_sha256']}`) and `checkpoint_SP.csv` (SHA-256 `{ci_prov['checkpoint_SP_sha256']}`), script `ext_step4_erasure.py` (SHA-256 `{ci_prov['script_sha256']}`), and git archive commit `{ci_prov['archive_git_commit']}`. The original script recorded no `run_id` field in outputs, so `{ci_prov['run_locator']}` is a deterministic post-hoc provenance locator computed from script hash + checkpoint hashes + seed {ci_prov['seed']} + draw order, not an original logged run ID. Complete locality-gradient confounding controls (`span_frac`, residue-level probes, online MDL, 5-seed stability, `5-fold` CV) appear in Table S7.

- **Extension code-audit verification (`ext_step3_gradient.py`, `ext_step4_erasure.py`):** In `ext_step3_gradient.py`, `MAIN` and all four baseline tiers share identical `exp.run_probe()` 5-fold StratifiedGroupKFold selection and paired cluster-bootstrap draws; `CARBOHYD_Nlinked` `Context` (37-D) strictly excludes SP, TM, and localization annotations. In the secondary `COILED {times} TM` 5-fold CV sensitivity check, `alpha` was fixed at `100.0` (ESM-2) and `1.0` (`Context`), and `span_frac_adjusted_probe` adds the annotated `span_frac` strictly as a diagnostic dilution covariate rather than a predictive baseline. In `ext_step4_erasure.py`, closed-form binary LEACE (`fit_leace_binary`) and all direction vectors (`w_res_within`, `w_hydro`, `w_perm`, `w_resid`) are fit strictly on `trainval` tokens (`400` proteins; zero cluster overlap with `val_holdout`), while erasure evaluation runs strictly on held-out `val_holdout` clusters (`n = 500` `TM` / `n = 495` `SP`); saved checkpoints (`checkpoint_TM.csv`: `27,500` rows; `checkpoint_SP.csv`: `27,225` rows) reproduce `erasure_summary.csv`, `erasure_dose_response.csv`, and `erasure_random_controls.csv` identically (`0.00e+00` discrepancy).""" + "\n")

        parts.append(sec(2, "Note S4. ", "Cross-Family Replication: ProtT5-XL-U50 Protocol and Verification"))
        parts.append(f"""- **Temporal freeze & protocol (`stage9_prereg_t5.md`):** This ProtT5-XL-U50 replication uses **locally timestamped pre-specified endpoints** (no external OSF timestamp prior to analysis; any subsequent OSF upload is a post-analysis archive). Prior to downloading or extracting ProtT5-XL weights, `stage9_prereg_t5.md` was committed (`a7958dc`); pipeline code and T1–T5 tests were committed (`e5da533`); `main.trainval` layer selection froze **`A = L6/24` (`alpha = 1000`, CV `{f4(t5_cv_sel['A'])}`) and `B = L6/24` (`alpha = 100`, CV `{f4(t5_cv_sel['B'])}`)** and was committed (`6bce634`) strictly before `test_AB` evaluation.
- **Tokenizer & T1–T5 verification (`results/stage9_t5/tests.txt`):** `T5Tokenizer(legacy=True)` with `[UZOB] -> X`, space-separated residues, trailing `</s>` only (`sentencepiece==0.2.3`, `protobuf==7.37.1`, Deviation #8). T1 (`100/100` exact IDs), T2 (`max_abs_err = 0.000e+00`), T3 (CPU vs MPS `fp32`: `max_abs_diff <= 1.221e-04`, `min_cos >= 0.99999988`; truncation `L6`/`L12`/`L24` exact `0.000e+00`), and T4 (zero NaN/all-zero, `1024`-D, `load_h5_aligned` exact) passed. T5 (ESM-2 20-seq local Apple M2 CPU fp32 vs Colab T4 CUDA fp32 reference cache) **failed** the strict `atol=1e-5` assertion on `L8`{dash}`L33` (`max_abs_diff = 1.192e-05` to `1.984e-04`; passing only at `L0 = 1.490e-08`) due to cross-device fp32 kernel rounding, and was **explicitly accepted (not passed)** after verifying `min_cos >= 0.99999964` (Deviation #9); future cross-device regression protocols should pre-specify `1e-3` or cosine tolerances.
- **Colab T4 `fp16 -> fp32` safety fallback (`parity_t4_vs_mps_fp32.json`):** Running `float16` on Tesla T4 triggered `NaN/Inf` overflow on unnormalized intermediate layers `L12` and `L18` (while `L24` post-norm stayed finite); our automated gate immediately fell back to `float32` (`max_abs_diff = 2.980e-08` `L0`, `7.629e-06` `L6`, `6.104e-05` `L12`, `1.221e-04` `L18`, `2.291e-07` `L24`; `min_cos >= 0.99999988` vs local M2 MPS `fp32`).
- **Scope of `FULL_REPLICATION`, matched `alpha` grid & post-hoc 5-seed stability:** See Table S9 (`E1`{dash}`E4`, bleed, `cos(w_A, w_B) = 0.3283`, exploratory ESM-2 expanded `alpha` grid). The pre-specified `FULL_REPLICATION` rule checks only `E2` and `E4` (confirming the audit findings, including `{pct1(s9_e3_map[('A','E3_bleed_other_vs_Nval','val_50_50','MAIN_prott5')]['pos_gt_thr_pct']/100)}` Probe A bleed). Under the matched expanded `alpha` grid (`{{0.01..10000}}`), ESM-2 (`{f4(esm_exp_A['opposing_opt50_auroc'])}` TM, `{f4(esm_exp_B['opposing_opt50_auroc'])}` SP) outperforms ProtT5-XL (`{f4(t5_op_A['auroc'])}` TM, `{f4(t5_op_B['auroc'])}` SP). **Post-hoc** 5-seed `test_AB` stability (not part of the pre-specified §5 decision rule): Probe A `E3` `0.9867`{dash}`0.9873` (`SD = {f4(s9_sd_A_e3)}`) / `E1` `0.8687`{dash}`0.8897` (`SD = {f4(s9_sd_A_e1)}`); Probe B `E3` `0.9775`{dash}`0.9818` (`SD = {f4(s9_sd_B_e3)}`) / `E1` `0.9059`{dash}`0.9146` (`SD = {f4(s9_sd_B_e1)}`). Direct `GS`-edit artifact AUROC on `Neither` alone was `0.5362`/`0.4800` (A) and `0.3300`/`0.3817` (B), confirming no positive `GS`-artifact inflation.\n""")

        parts.append(sec(2, "Note S5. ", "Additional Model Family (Ankh-base), SmallCNN, Residue Readout, and Failure Modes"))
        parts.append(f"""- **Ankh-base (`ElnaggarLab/ankh-base` @ `d99cb6b9` {citep(['elnaggar2023ankh'])}):** Loaded via `PreTrainedTokenizerFast` using `tokenizer.json` to prevent synthetic `<unk>` injection in `transformers 5.24.1`. Because unnormalized `L36` hits `406,842` (`> fp16 max 65,504`), full extraction ran in `float32` on Colab T4 (`rel_diff <= 2.78e-6`, `min_cos >= 0.99999982` vs M2 MPS). Local Git commits froze prereg (`2a1ca5b`), tokenizer tests (`cb5b6b0`), and `main.trainval`-selected layers (`d037540`: `A = L12/48`, `B = L24/48`). Post-hoc 5-seed SD: `A E3 = 0.0008 / E1 = 0.0039`; `B E3 = 0.0009 / E1 = 0.0088`. Full metrics in Table S10.
- **SmallCNN, Residue Readout, Cross-Direction LEACE, and Error Analysis:** All four post-hoc analyses targeted `TM {times} SP` with strict `main.trainval` fitting and zero tuning on `test_AB` (Tables S11{dash}S13, Figure S4). On `SmallCNN` (`3,065` params), deterministic seed-42 refit parity matched across runs (`0.9894` / `0.9899` point estimates; distinct from the five-seed mean ± SD `0.9889 ± 0.0008` / `0.9897 ± 0.0005` reported in Table S11); `C` denotes `Conv1d` output channel width (`C = 8` selected on `trainval` OOF AUROC over `C ∈ {{4, 8}}`, not a regularization parameter), and the archived `run_record.json` `note` string (`parameter-matched` from the pre-execution plan) is a legacy pre-run label retained unaltered in frozen metadata and superseded by Deviation #16 (see Note S6 and Table S19). Cross-direction LEACE in Table S12 applied full erasure dose `α_erasure = 1.0` with cross-direction probe regularization `α_reg = 100` or `1,000` (`a100`/`a1000` grid keys). Residue-level L8 extraction verified exact `0.000e+00` truncation parity (`38,095` TM / `31,576` SP tokens; cross-protein `cos(w_mean, w_res_cross) = 0.2659 / 0.2506`, distinct from within-protein AA-matched `cos(w_mean, w_res_within) = 0.0268 / 0.0206`). Sequence-level cross-direction LEACE drove post-erasure cross-covariance to `<= 9.5e-15`.\n""")

        parts.append(sec(2, "Note S6. ", "OSF v2 Track B Protocol, Checksums, and Extended Deviation Ledger (Nos. 8–16)"))
        parts.append(f"""- **Public registration:** OSF v2 {citep(['osfV2Prereg'])} (`2026-12-26T09:10:36Z`; anonymous registrations API `public=True` and schema responses HTTP 200, verified `2026-12-28`). `indep_sequences.tsv` SHA-256 = `{s11_man['indep_sequences_sha256']}`; `indep_cohorts.json` SHA-256 = `{s11_man['indep_cohorts_sha256']}`; raw UniProt-PDB TSV SHA-256 = `{s11_man['build_meta']['raw_tsv_sha256']}`.
- **Deviations #8–#16 summary (mapping to 17 historical ledger rows):** numbered #8–#12 map to historical rows 8–12; #13 merges historical rows 13 and 14 (the 7,580-sequence extraction scope and local Apple M2 MPS platform rows from 2026-12-26); and #14–#16 are new rows 15–17 appended on `2026-12-28` (see Note S1 for the complete #1–#16 ↔ 17-row map). (#8) Added `sentencepiece==0.2.3` and `protobuf==7.37.1` for ProtT5-XL; (#9) ProtT5-XL moved to Colab T4 `float32` after `fp16` `L12`/`L18` overflow; (#10) ProtT5-XL `B1_length` aligned to 2-D `make_length_features` and SignalP 6.0 backbone erratum fixed (`ProtBERT`); (#11) Post-hoc TM {times} SP extensions (`SmallCNN`, error analysis, cross-direction LEACE, residue readout) and OSF v2 prep logged separately; (#12) Ankh-base `tokenizer.json`, mandatory `float32` (`L36 = 406,842`), and `rel_diff <= 2.78e-6` cross-device tolerance accepted; (#13) OSF v2 Track B extracted/evaluated the exact `7,580`-sequence union (100% of matched cohorts and `P4` disagreements, omitting redundant raw `4k`{dash}`6k` negative pools) on local Apple M2 MPS `float32` (after Colab T4 returned `HTTP 503` three times; truncation `max_abs_diff = 0.000e+00` on all three models).
- **#14 (BH-FDR secondary non-execution and frozen Holm family boundaries; expanded by 2026-12-28 addendum to cover OSF v1 explicitly):** BOTH OSF v1 and OSF v2 specified BH-FDR for secondary analyses and neither executed it. Earlier revision text disclosed only OSF v2; the addendum dated `2026-12-28` corrects that incomplete disclosure without altering any frozen p-value or original registration. For **OSF v1**, Q18 and field `72-55` explicitly list five secondary categories under BH-FDR (`q = 0.05`): Floor/Motif/Skyline contrasts, conditional/opposing bleed tests, residue-level probes, `5-fold` CV sensitivity checks, and the `ECO:0000269` subset. Unlike v2, category membership WAS enumerated in v1 Q18, so non-enumeration cannot justify v1 non-execution. The reason exact `q` values are not back-filled post-results is that frozen v1 secondary CSVs (`gradient_controls_and_sensitivity.csv`, `gradient_bleed_and_conditional.csv`) do not persist raw bootstrap p-values for those contrasts (only AUROCs, CIs, and Δs; raw `p_two_sided_raw` was saved only for the 4 primary Holm tests in `gradient_primary_summary.csv`), so exact q-values cannot be reproduced from frozen files without new post-results resampling, and choosing retrospective test groupings within Q18 categories would be data-dependent. All v1 Q18 secondary contrasts (flagged in Tables S7 and S15, including the ECO:0000269 subset) are therefore downgraded to exploratory and unadjusted; the four primary Holm tests are unaffected. For **OSF v2**, fields `72-49` and `72-55` specify Holm for P1/P2 (vs B8 and SmallCNN) and BH-FDR for secondary analyses, but do not unambiguously enumerate BH-FDR family membership/m or per-cohort versus pooled Holm m. The frozen script pooled matched PLM rows per file: m = 12 in `p1_opposing.csv` and m = 44 in `p2_background_tost.csv` for `p_vs_B8_holm` and `p_vs_SmallCNN_holm`, with raw columns retained. Frozen bootstrap raw p = `2 min(k_le0, k_ge0)/2000` (non-zero increment 0.001, exact `0.0` when zero tail resamples, no plus-one correction), and Holm preserves `0.0`; reported `0.0` values are verbatim frozen entries. P3 bleed, P4, B2, post-hoc SmallCNN comparisons outside frozen columns, and other exploratory contrasts are unadjusted exploratory. Equivalence is governed solely by inclusive TOST 90% CI bounds on n≥400 cohorts.
- **OSF v2 `meaningful advantage` evaluation (fields `72-49`/`72-51`: Δ ≥ 0.02 and 95% CI lower > 0.005) and H1c bleed-tier omission:** The Δ ≥ 0.02 and 95% CI lower > 0.005 rule was omitted from main-text reporting in earlier drafts and is now evaluated directly from frozen `p2_background_tost.csv` columns `delta_vs_SmallCNN`, `dCNN_ci95_lo`, and `dCNN_ci95_hi` (presentation-only evaluation of archived estimates, no new model runs). On C1 (OPM TM vs PDB Neither) versus SmallCNN, the four PLM results are: {('; ').join(c1_cnn_lines)}. Only {c1_n_mean_adv} of 4 PLMs (expanded ESM-2 α = 1,000) meets the rule against SmallCNN; versus B8 on C1 all four PLMs meet it (Δ 0.0318–0.0449 with 95% CI lower bounds 0.0209–0.0334). Also recorded with the #6 addendum (Note S1), OSF v1 H1c's subset bleed-tier endpoint was not executed by `ext_step3_gradient.py` and is reported as missing rather than inferred.
- **#15 (OPM-only label sourcing; PDBTM unused):** `scripts/prep_pdbtm_opm.py` implemented OPM pagination and bulk classification in `execute_build` (`type_id` / `classtype_id` filtering excluding monotopic entries and PDB-to-UniProt mapping), whereas for PDBTM it implemented only a single-entry XML reachability check (PDBTM REST API endpoint for entry 1u19.xml) in `dry_run()` and did not implement validated bulk membrane-type filtering or UniProt cross-reference mapping in `execute_build`. Executing OPM-only avoided unvalidated PDBTM-to-UniProt mapping before the `2026-12-26` OSF v2 benchmark window. This discrepancy with OSF v2's `OPM/PDBTM` wording is a code-level scope limitation documented post-results on `2026-12-28` (no contemporaneous justification claimed). Label/sample impact: `0` labels in the independent benchmark derive from PDBTM and the TM structural positive pools are `100%` OPM-derived (e.g., C1 OPM TM `n = 866` matched pairs; C3_OPP OPM TM pool with `928` matched pairs from `1,037` raw positives). The counterfactual effect of adding PDBTM (additional TM candidates, overlap with OPM, or changes in AUROC/TOST outcomes) was **not computed** and is unquantified because it would require building and evaluating a new independent cohort, outside this no-new-experiment revision's scope. Raw p-values are unchanged.
- **#16 (SmallCNN non-parameter-matching):** OSF v2 described a parameter-matched small 1D-CNN, whereas executed SmallCNN has `3,065` parameters versus `1,281` for the ESM-2 linear probe (`~2.39×`, `~2.4×`), and versus `1,025` ProtT5-XL (`~2.99×`) and `769` Ankh-base (`~3.99×`). SmallCNN was introduced post-hoc; `C` is the `Conv1d` output channel width (channels), not regularization, and hyperparameter selection maximized 5-fold `StratifiedGroupKFold` OOF AUROC on `main.trainval` (`4,000` sequences per probe) over `C ∈ {{4, 8}}` and `weight_decay ∈ {{1e-4, 1e-3, 1e-2}}` (fold seeds `42–46`, selection seed rule `42 + fold_index`, first in grid order on exact ties). `C = 4` (`1,533` parameters, closer to `1,281`) was in the grid, but `C = 8` (`3,065` parameters, `weight_decay = 1e-3`, OOF AUROC `{cnn_bc['A']['cv_oof_auroc']:.4f}` A / `{cnn_bc['B']['cv_oof_auroc']:.4f}` B) won on `trainval` OOF AUROC and was retained to avoid tuning on `test_AB`. MCC-optimal OOF thresholds were frozen before test evaluation and final models refit on full `main.trainval` with seed `42`; seeds `0–4` were used only for stability assessment under the frozen configuration, never for hyperparameter selection. Non-parameter-matching implication: SmallCNN comparisons cannot isolate pretraining from model capacity alone, and SmallCNN comparisons are confirmatory only within the pre-specified P2 TOST equivalence scope (gated on C2 by TOST δ = 0.01 and the n≥400 precision rule), appear in the frozen OSF v2 P1/P2 Holm columns `p_vs_SmallCNN_holm` (file-pooled `m = 12` in P1 and `m = 44` in P2, reported alongside raw `p_vs_SmallCNN` per Deviation #14), and are exploratory and unadjusted outside those scopes (e.g., P3 bleed, P4 contrasts, and post-hoc TM {times} SP SmallCNN comparisons). Archived `results/stage10_small_cnn/run_record.json` field `note` still contains the pre-execution plan label `Post-hoc parameter-matched supervised one-hot 1D-CNN baseline...`; this `note` string is legacy pre-run metadata retained unaltered in the frozen JSON and superseded by the Deviation #16 disclosure in this manuscript and Note S6 (so a reader inspecting the repository JSON finds the discrepancy explained). Table S19 maps #14–#16 to OSF v2 fields, manuscript statements, and executed scripts; Table S19 additionally maps the OSF v1 BH-FDR and H1c sub-endpoint omissions and the OSF v2 meaningful-advantage evaluation; complete cohort results appear in Table S14.\n""")

        parts.append(fig_ref("S1", "fig2_leakage_controls", "Primary TM × SP leakage and confounder controls: doubly-filtered nearest-neighbor strata using MMseqs2 (-s 7.5, query coverage ≥ 0.5; panel a), full held-out AB vs optimal 1:1 50/50 length-matched subset (n = 462 pairs; panel b comparing MAIN and B8 with a zoomed inset covering 0.945–1.00; length-only B1 omitted from panel b to keep the high-AUROC range legible), and split-scheme comparison (panel c)."))
        parts.append(fig_ref("S2", "fig3_robustness_scaling_layers_poolings", "Exploratory ESM-2 model scaling across 8M–650M parameters (8M exceeds 650M on TM; panel a, y-axis shown from 0.94; error bars are 95% CIs from model_sizes.csv matching Table S5), 650M layer profile (panel b), and Layer-8 pooling alternatives with an untuned MLP-128 reference (panel c; NT-70 denotes N-terminal 70-aa mean pooling from n_term_70, and CLS denotes the class-token readout cls, which is not selected for the primary mean-pooled probes)."))
        parts.append(fig_ref("S3", "fig4_extra_feature_pairs", "Exploratory B8 hydropathy comparison across feature pairs (panel a: blue circles = MAIN passing rows with 95% CI, brown squares = MAIN on the transfer-fail row, dark diamonds = original B8 hydropathy AUROC; for Zn(2+)-binding TM only, the open cross and callout additionally mark the inverted B8 value 1−B8 = 0.669 alongside the raw B8 diamond 0.331, matching Table S6) and 5-fold cluster-grouped CV depth ordering across primary TM/SP and exploratory A-probe scans (panel b)."))
        parts.append(fig_ref("S4", "fig_error_cases", "Post-hoc biological error analysis on TM × SP (ESM-2 layer-8 probes; enrichment statistics in Tables S13 and S18). Okabe-Ito blue marks True Negatives / TM probe FN and vermillion marks False Positives / SP probe FN, with redundant line-style and hatch cues. a SP-only Probe A false-positive hydrophobicity scatter with solid (TN) and dashed (FP) 2D KDE contours drawn at true 50% and 80% highest-density probability-mass levels (panel a; KD cutoff 1.6 dotted). b TM-only Probe B false-positive first-TM-start density curves; the vertical line at 50 aa is a position reference on the first-TM start coordinate, not the Table S13 TM-length/annotation signal-anchor proxy (panel b). c Within-group ESM-2 false-negative rates (%) on AB proteins by topology (TM = 1, n = 1,313 vs TM ≥ 2, n = 345) and taxonomic domain (Euk n = 1,308, Bact n = 137, Arch n = 17, Vir n = 196; sums = 1,658), with every bar labeled (panel c). Note Table S13's 36.41% vs 18.73% reports composition shares within FN/non-FN sets, whereas panel c plots within-group rates (e.g., SP probe FN 9.44% vs 20.58% for TM = 1 vs TM ≥ 2)."))

        for tb in (
            (ts1_md if mode == "md" else ts1_tex),
            (ts2_md if mode == "md" else ts2_tex),
            (ts3_md if mode == "md" else ts3_tex),
            (ts4_md if mode == "md" else ts4_tex),
            (ts5_md if mode == "md" else ts5_tex),
            (ts6_md if mode == "md" else ts6_tex),
            (ts7_md if mode == "md" else ts7_tex),
            (ts8_md if mode == "md" else ts8_tex),
            (ts9_md if mode == "md" else ts9_tex),
            (ts10_md if mode == "md" else ts10_tex),
            (ts11_md if mode == "md" else ts11_tex),
            (ts12_md if mode == "md" else ts12_tex),
            (ts13_md if mode == "md" else ts13_tex),
            (ts14_md if mode == "md" else "\\clearpage\n" + ts14_tex),
            (t2_md if mode == "md" else "\\clearpage\n" + t2_tex),
            (t3_md if mode == "md" else t3_tex),
            (t5_md if mode == "md" else t5_tex),
            (ts18_md if mode == "md" else "\\clearpage\n" + ts18_tex),
            (ts19_md if mode == "md" else "\\clearpage\n" + ts19_tex),
        ):
            parts.append(tb + "\n")

        if mode == "md":
            parts.append("## References\n")
        else:
            parts.append("\\clearpage\n{\\small\n\\bibliographystyle{vancouver}\n\\bibliography{refs}\n}\n\\end{document}\n")
        return "\n".join(parts)

    md_main = _clean_prose_backticks(render_main("md"))
    tex_main = _md_to_tex(_clean_prose_backticks(render_main("tex")))
    md_si = _clean_prose_backticks(render_si("md"))
    tex_si = _md_to_tex(_clean_prose_backticks(render_si("tex")))

    for _tok, _key in (("@@CITE_OSF1@@", "osfV1Prereg"), ("@@CITE_OSF2@@", "osfV2Prereg")):
        _md_rep = f"[@{_key}]"
        _tex_rep = "\\citep{" + _key + "}"
        md_main = md_main.replace(_tok, _md_rep)
        md_si = md_si.replace(_tok, _md_rep)
        tex_main = tex_main.replace(_tok, _tex_rep)
        tex_si = tex_si.replace(_tok, _tex_rep)

    (PAPER_DIR / "manuscript.md").write_text(md_main, encoding="utf-8")
    (PAPER_DIR / "main.tex").write_text(tex_main, encoding="utf-8")
    (PAPER_DIR / "supplementary.md").write_text(md_si, encoding="utf-8")
    (PAPER_DIR / "supplementary.tex").write_text(tex_si, encoding="utf-8")
    print(f"[OK] Wrote manuscript.md ({len(md_main)} chars), main.tex ({len(tex_main)} chars)")
    print(f"[OK] Wrote supplementary.md ({len(md_si)} chars), supplementary.tex ({len(tex_si)} chars)")

    import sys as _sys
    if "--skip-docx" in _sys.argv:
        print("[SKIP] --skip-docx set; run pandoc separately to rebuild manuscript.docx.")
        return
    pandoc = "/opt/anaconda3/bin/pandoc"
    subprocess.run(
        [
            pandoc, str(PAPER_DIR / "manuscript.md"),
            "--bibliography", str(PAPER_DIR / "refs.bib"),
            "--citeproc", "--resource-path", str(PAPER_DIR),
            "-o", str(PAPER_DIR / "manuscript.docx"),
        ],
        check=True,
    )
    print(f"[OK] Compiled {PAPER_DIR / 'manuscript.docx'} ({(PAPER_DIR / 'manuscript.docx').stat().st_size} bytes)")


if __name__ == "__main__":
    generate()
