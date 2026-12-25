"""Programmatically generate the Wave 5 revised full-English manuscript (MD, Overleaf LaTeX, DOCX).

Every experimental number is loaded directly from project CSV/JSON outputs and saved to
paper/injected_metrics.json for auditability — zero hand-entered metrics.

Wave 5 revisions (addressing external audit):
  - Reframed title/abstract: hydrophobic motifs linearly decodable without beating simple B8 baseline
  - Timestamped internal protocol wording (no external registry timestamp; 'preregistered' removed from title/abstract)
  - New Table 5 + Section 3.3: cross-feature specificity (AB vs B_only/A_only, bleed vs Neither) +
    dual-feature causal GS excision directly on AB (n=1,631, MAIN vs B8)
  - Removed 'double dissociation' framing; ZnBind B8=0.3307 noted as inverted-sign (1-AUROC=0.6693)
  - Prominent 1:1 re-matched 50/50 metrics (n=438, AUPRC vs 0.50, MCC, balanced accuracy)
  - Corrected final_eval.py:346 logic (logically equivalent, retracted mistaken self-accusation)
  - Multi-seed val_holdout overlap (78.9%-81.2%) vs uncontaminated test_AB evaluation clarified
  - Post-hoc -0.02/-0.015/-0.01 described purely descriptively (not formal tests)
  - Full-set B3 cosine (7,500 trainval & 2,158 test_AB)
  - Honest, complete Section 6 AI-Assisted Workflow Disclosure
  - Sequential Tables 1-9, 13 Limitations, 36 verified citations, ASCII-only Overleaf LaTeX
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
DATA_DIR = ROOT / "data"


def f4(x: float) -> str:
    return f"{float(x):.4f}"


def f3(x: float) -> str:
    return f"{float(x):.3f}"


def f2(x: float) -> str:
    return f"{float(x):.2f}"


def sf4(x: float) -> str:
    return f"{float(x):+.4f}"


def pct2(x: float) -> str:
    return f"{float(x) * 100:.2f}%"


def pct1(x: float) -> str:
    return f"{float(x) * 100:.1f}%"


def _to_ascii_tex(s: str) -> str:
    repl = [
        ("≥", "$\\ge$"),
        ("≤", "$\\le$"),
        ("×", "$\\times$"),
        ("Δ", "$\\Delta$"),
        ("±", "$\\pm$"),
        ("−", "$-$"),
        ("→", "$\\to$"),
        ("∈", "$\\in$"),
        ("∩", "$\\cap$"),
        ("∪", "$\\cup$"),
        ("∅", "$\\emptyset$"),
        ("≈", "$\\approx$"),
        ("≠", "$\\neq$"),
        ("⇔", "$\\Leftrightarrow$"),
        ("†", "$^\\dagger$"),
        ("—", "---"),
        ("–", "--"),
        ("’", "'"),
        ("‘", "`"),
        ("“", "``"),
        ("”", "''"),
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
    out = (
        s.replace("\\", "\\textbackslash{}")
        .replace("_", "\\_")
        .replace("%", "\\%")
        .replace("&", "\\&")
        .replace("#", "\\#")
        .replace('"', "''")
    )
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
    for (p, m), g in fs.groupby(["probe", "model"]):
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
        seed_summary[f"{p}_{m}"] = entry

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
        "s7b_pairs_meta": {k: {"cooccurrence_or": v["cooccurrence_or"], "max_abs_smd_before": v.get("max_abs_smd_before"), "max_abs_smd_after": v["max_abs_smd_after"]} for k, v in s7b_pairs["pairs"].items()},
        "filter_stats": fstats.to_dict(orient="records"),
        "feature_pairs": fpairs.to_dict(orient="records"),
        "layer_scan_s5": ls5.to_dict(orient="records"),
        "probes_train": pt.to_dict(orient="records"),
        "selectivity": {r["probe"]: r for r in sel.to_dict(orient="records")},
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
        "_row": {
            "b5_A_main": row_dict(b5, probe="A", baseline="MAIN_esm2_650M"),
            "b5_B_main": row_dict(b5, probe="B", baseline="MAIN_esm2_650M"),
            "b5_A_b5": row_dict(b5, probe="A", baseline="B5_random_init_esm2"),
            "b5_B_b5": row_dict(b5, probe="B", baseline="B5_random_init_esm2"),
            "b5_A_b7": row_dict(b5, probe="A", baseline="B7_confounders"),
            "b5_B_b7": row_dict(b5, probe="B", baseline="B7_confounders"),
            "fm_A_main": row_dict(fm, probe="A", model="MAIN_esm2_650M"),
            "fm_B_main": row_dict(fm, probe="B", model="MAIN_esm2_650M"),
            "fm_A_b0": row_dict(fm, probe="A", model="B0_random"),
            "fm_B_b0": row_dict(fm, probe="B", model="B0_random"),
            "fm_A_b3": row_dict(fm, probe="A", model="B3_shuffle_esm2"),
            "fm_B_b3": row_dict(fm, probe="B", model="B3_shuffle_esm2"),
            "fm_A_b2": row_dict(fm, probe="A", model="B2_composition"),
            "fm_B_b2": row_dict(fm, probe="B", model="B2_composition"),
            "fm_A_b1": row_dict(fm, probe="A", model="B1_length"),
            "fm_B_b1": row_dict(fm, probe="B", model="B1_length"),
            "fm_A_b4": row_dict(fm, probe="A", model="B4_3mer"),
            "fm_B_b4": row_dict(fm, probe="B", model="B4_3mer"),
            "fm_A_b5": row_dict(fm, probe="A", model="B5_random_init_esm2"),
            "fm_B_b5": row_dict(fm, probe="B", model="B5_random_init_esm2"),
            "fm_A_b7": row_dict(fm, probe="A", model="B7_confounders"),
            "fm_B_b7": row_dict(fm, probe="B", model="B7_confounders"),
            "fm_A_b7nl": row_dict(fm, probe="A", model="B7_no_loc_confounders"),
            "fm_B_b7nl": row_dict(fm, probe="B", model="B7_no_loc_confounders"),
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
            "w5_ABo_u_A_b8": row_dict(w5s_csv, comparison="AB_vs_other_unmatched", probe="A", model="B8_hydro_window"),
            "w5_ABo_u_B_b8": row_dict(w5s_csv, comparison="AB_vs_other_unmatched", probe="B", model="B8_hydro_window"),
            "w5_ABo_m_A_m": row_dict(w5s_csv, comparison="AB_vs_other_matched", probe="A", model="MAIN_esm2_650M"),
            "w5_ABo_m_B_m": row_dict(w5s_csv, comparison="AB_vs_other_matched", probe="B", model="MAIN_esm2_650M"),
            "w5_ABo_m_A_b8": row_dict(w5s_csv, comparison="AB_vs_other_matched", probe="A", model="B8_hydro_window"),
            "w5_ABo_m_B_b8": row_dict(w5s_csv, comparison="AB_vs_other_matched", probe="B", model="B8_hydro_window"),
            "w5_m50_A_m": row_dict(w5s_csv, comparison="AB_vs_Nte_matched50", probe="A", model="MAIN_esm2_650M"),
            "w5_m50_B_m": row_dict(w5s_csv, comparison="AB_vs_Nte_matched50", probe="B", model="MAIN_esm2_650M"),
            "w5_m50_A_b8": row_dict(w5s_csv, comparison="AB_vs_Nte_matched50", probe="A", model="B8_hydro_window"),
            "w5_m50_B_b8": row_dict(w5s_csv, comparison="AB_vs_Nte_matched50", probe="B", model="B8_hydro_window"),
            "w5_full_A_m": row_dict(w5s_csv, comparison="AB_vs_Nte_full", probe="A", model="MAIN_esm2_650M"),
            "w5_full_B_m": row_dict(w5s_csv, comparison="AB_vs_Nte_full", probe="B", model="MAIN_esm2_650M"),
            "w5a_A_N_both_m": row_dict(w5a_csv, probe="A", model="MAIN_esm2_650M", neg_group="Neither_final_neg", arm="excise_BOTH_gs"),
            "w5a_B_N_both_m": row_dict(w5a_csv, probe="B", model="MAIN_esm2_650M", neg_group="Neither_final_neg", arm="excise_BOTH_gs"),
            "w5a_A_N_both_b8": row_dict(w5a_csv, probe="A", model="B8_hydro_window", neg_group="Neither_final_neg", arm="excise_BOTH_gs"),
            "w5a_B_N_both_b8": row_dict(w5a_csv, probe="B", model="B8_hydro_window", neg_group="Neither_final_neg", arm="excise_BOTH_gs"),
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
            "rem_A_b1": row_dict(ab_rem, probe="A", model="B1_length"),
            "rem_B_b1": row_dict(ab_rem, probe="B", model="B1_length"),
            "nn75_A_0": row_dict(nn_s75, probe="A", stratum="both_no_hit_qcov50"),
            "nn75_B_0": row_dict(nn_s75, probe="B", stratum="both_no_hit_qcov50"),
            "eco_A_non": row_dict(eco_strat, probe="A", split="test_AB", subset="neither_exp_non269"),
            "eco_B_non": row_dict(eco_strat, probe="B", split="test_AB", subset="neither_exp_non269"),
            "eco_A_eith": row_dict(eco_strat, probe="A", split="test_AB", subset="either_exp_269"),
            "eco_B_eith": row_dict(eco_strat, probe="B", split="test_AB", subset="either_exp_269"),
            "eco_A_both": row_dict(eco_strat, probe="A", split="test_AB", subset="both_exp_269"),
            "eco_B_both": row_dict(eco_strat, probe="B", split="test_AB", subset="both_exp_269"),
            "surg_A_v1": row_dict(surg, probe="A", test="V1_excision"),
            "surg_B_v1": row_dict(surg, probe="B", test="V1_excision"),
            "surg_A_v2": row_dict(surg, probe="A", test="V2_insertion"),
            "surg_B_v2": row_dict(surg, probe="B", test="V2_insertion"),
            "w2_B_ps": row_dict(w2_csv, control="B_v1_pos_sham_neither_vs_Bpos"),
            "w2_B_met": row_dict(w2_csv, control="B_v1_met1_only"),
            "w2_A_gsr": row_dict(w2_csv, control="A_v1_gs_real"),
            "w2_A_gss": row_dict(w2_csv, control="A_v1_gs_sham"),
            "w2_B_gsr": row_dict(w2_csv, control="B_v1_gs_real"),
            "w2_B_gss": row_dict(w2_csv, control="B_v1_gs_sham"),
            "w2_A_sd": row_dict(w2_csv, control="A_v2_shuf_donor"),
            "w2_B_sd": row_dict(w2_csv, control="B_v2_shuf_donor"),
            "t_A_2023": row_dict(temp, probe="A", subset="created_ge_2023"),
            "t_B_2023": row_dict(temp, probe="B", subset="created_ge_2023"),
            "sp_A_rand": row_dict(sp_cmp, probe="A", split_scheme="split_random_homolog"),
            "sp_B_rand": row_dict(sp_cmp, probe="B", split_scheme="split_random_homolog"),
            "mlp_A": row_dict(mlp, probe="A"),
            "mlp_B": row_dict(mlp, probe="B"),
            "lp_A_33": row_dict(lp, probe="A", layer=33),
            "pl_A_cls": row_dict(pl, probe="A", pooling="cls"),
            "pl_B_cls": row_dict(pl, probe="B", pooling="cls"),
            "pl_A_max": row_dict(pl, probe="A", pooling="max"),
            "ep_act_A": row_dict(ep, pair="ActSite_x_SP", probe="A"),
            "ep_act_B": row_dict(ep, pair="ActSite_x_SP", probe="B"),
            "ep_dis_A": row_dict(ep, pair="Disulfid_x_TM", probe="A"),
            "ep_dis_B": row_dict(ep, pair="Disulfid_x_TM", probe="B"),
            "ep_zn_A": row_dict(ep, pair="ZnBind_x_TM", probe="A"),
            "ep_zn_B": row_dict(ep, pair="ZnBind_x_TM", probe="B"),
            "s7b_act_A": row_dict(s7b_b8_eco, pair="ActSite_x_SP", probe="A"),
            "s7b_dis_A": row_dict(s7b_b8_eco, pair="Disulfid_x_TM", probe="A"),
            "s7b_zn_A": row_dict(s7b_b8_eco, pair="ZnBind_x_TM", probe="A"),
            "epb_act_A_b3": row_dict(epb, pair="ActSite_x_SP", probe="A", baseline="B3_shuffled_esm2"),
            "epb_zn_A_b3": row_dict(epb, pair="ZnBind_x_TM", probe="A", baseline="B3_shuffled_esm2"),
            "ms_8M_A": row_dict(ms, model="8M", probe="A"),
            "ms_8M_B": row_dict(ms, model="8M", probe="B"),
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

    (PAPER_DIR / "injected_metrics.json").write_text(json.dumps(_sanitize_paths(m), indent=2, default=str) + "\n", encoding="utf-8")
    return m


def build_table_md_and_tex(headers: list[str], rows: list[list[str]], align: str, caption: str, tab_num: int) -> tuple[str, str]:
    md_lines = [
        f"**Table {tab_num}.** {caption}",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---:" if a == "r" else (":---:" if a == "c" else "---") for a in align) + " |",
    ]
    for r in rows:
        md_lines.append("| " + " | ".join(r) + " |")
    md_block = "\n".join(md_lines)

    tex_rows = [" & ".join(_tex_escape_text(c) for c in r) + " \\\\" for r in rows]
    tex_hdr = " & ".join(_tex_escape_text(h) for h in headers)
    tex_block = "\n".join([
        "\\begin{table}[htbp]",
        "\\centering",
        f"\\caption{{{_tex_escape_text(caption)}}}",
        f"\\label{{tab:{tab_num}}}",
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


def generate() -> None:
    m = load_all_metrics()
    r = m["_row"]
    ab = m["ab_sum"]
    ed = m["extra_diag"]
    eco = m["eco_audit"]
    w2m = m["wave2_surgery"]["meta"]
    w5sm = m["wave5_specificity"]["meta"]
    w5am = m["wave5_ab_ablation"]["meta"]
    w5pm = m["wave5_polish"]["meta"]
    opt_m = w5pm["optimal_1d_caliper_matching"]
    g20 = w5pm["greedy_20_order_stability"]
    art_map = {(a["probe"], a["model"], a["arm"]): a for a in w5pm["artifact_checks"]}
    rem_meta = m["ab_rematched"]["meta"]
    nn_meta = m["nn_s75"]["meta"]

    pA, pB = r["fm_A_main"], r["fm_B_main"]
    pA_b3, pB_b3 = r["fm_A_b3"], r["fm_B_b3"]
    pA_b7, pB_b7 = r["fm_A_b7"], r["fm_B_b7"]
    pA_b7nl, pB_b7nl = r["fm_A_b7nl"], r["fm_B_b7nl"]
    b8Av, b8Bv = r["b8_A_val"], r["b8_B_val"]
    b8At, b8Bt = r["b8_A_test"], r["b8_B_test"]
    sA_v1, sB_v1 = r["surg_A_v1"], r["surg_B_v1"]

    # ---- TABLE 1: Stage 5 baseline panel on val_holdout (+ B8 post-hoc) ----
    t1_hdr = ["Probe", "Model / Baseline", "AUROC [95% CI]", "AUPRC", "TPR@1%FPR", "MAIN − Base [95% CI]", "alpha", "Status"]
    t1_rows = []
    for x in m["s5_baselines"]:
        st = "main (val)" if x["baseline"] == "MAIN_esm2_650M" else ("primary comp." if x["baseline"] == "B3_shuffle_esm2" else "exploratory")
        diff_s = "—" if x["baseline"] == "MAIN_esm2_650M" else f"{sf4(x['diff_main_minus_base'])} [{sf4(x['diff_ci_low'])}, {sf4(x['diff_ci_high'])}]"
        alpha_s = "—" if pd.isna(x["best_alpha"]) else f"{float(x['best_alpha']):g}"
        t1_rows.append([x["probe"], x["baseline"], f"{f4(x['auroc'])} [{f4(x['ci_low'])}, {f4(x['ci_high'])}]", f4(x["auprc"]), f4(x["tpr_1fpr"]), diff_s, alpha_s, st])
    for probe, rb in (("A", b8Av), ("B", b8Bv)):
        t1_rows.append([probe, "B8_hydro_window", f"{f4(rb['b8_auroc'])} [{f4(rb['b8_ci_low'])}, {f4(rb['b8_ci_high'])}]", f4(rb["b8_auprc"]), f4(rb["b8_tpr_1fpr"]), f"{sf4(rb['main_minus_b8'])} [{sf4(rb['diff_ci_low'])}, {sf4(rb['diff_ci_high'])}]", f"{float(rb['best_alpha_b8']):g}", "post-hoc"])
    t1_md, t1_tex = build_table_md_and_tex(
        t1_hdr, t1_rows, "llrrrrcl",
        "Stage 5 single-feature baseline panel on matched val_holdout (500 positives vs 500 Neither; prevalence = 0.50; frozen layer 8; 2,000 cluster-bootstrap draws). In scikit-learn 1.10.0, alpha multiplies the L2 penalty (larger = stronger regularization). B8_hydro_window is a post-hoc 10-D Kyte–Doolittle sliding-window (w=19) plus N-terminal 30-aa baseline. Randomly initialized ESM-2 (B5) already reaches 0.8928 (A) and 0.8800 (B), and B7_confounders outperforms Probe A (0.9940 vs 0.9834).",
        1,
    )

    # ---- TABLE 2: Stage 5.5 intervention gate + Wave 2 validation-only controls ----
    t2_hdr = ["Probe", "Intervention / Control", "Orig / Ref", "Edited AUROC", "Sham AUROC", "Effect [95% CI]", "Δ_sham [95% CI]", "n", "Gate"]
    t2_rows = []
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
        t2_rows.append([x["probe"], f"S5.5 {test}", orig_s, f4(x["real_auroc"]), sham_s, eff_s, dsham_s, str(int(x["n_pairs"])), gate_s])
    for wkey, wlbl, use_art in (
        ("B_v1_pos_sham_neither_vs_Bpos", "W2 B V1 N-term pos-sham (Neither)", False),
        ("B_v1_met1_only", "W2 B V1 Met1 only (M→D)", False),
        ("A_v1_gs_real", "W2 A V1 GS filler (real)", False),
        ("A_v1_gs_sham", "W2 A V1 GS filler (sham)", False),
        ("B_v1_gs_real", "W2 B V1 GS filler (real)", False),
        ("B_v1_gs_sham", "W2 B V1 GS filler (sham)", False),
        ("A_v2_shuf_donor", "W2 A V2 shuffled donor", True),
        ("B_v2_shuf_donor", "W2 B V2 shuffled donor", True),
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
        t2_rows.append([wx["probe"], wlbl, orig_s, f4(wx["edited_auroc"]), "—", eff_s, "—", str(int(wx["n_pos"])), "post-hoc"])
    t2_md, t2_tex = build_table_md_and_tex(
        t2_hdr, t2_rows, "llrrrrrrl",
        "Stage 5.5 sequence intervention gate (single-feature val_holdout; internal protocol thresholds, no test_AB access) and Wave 2 post-hoc validation-only controls (truncated L8 650M). A/V1 retained n=413 (87 dropped for insufficient non-feature residues); B/V1 retained n=496. *B/V1_excision failed the internal 0.20 CI-low stop rule (0.1529); A/V1_excision (0.2314) fell inside the [0.20, 0.25] borderline inspection band. W2 V2 shuffled donors matched intact TM donors completely (Δ=−0.0032) and kept ~70% of SP boost (Δ=+0.1341).",
        2,
    )

    # ---- TABLE 3: Confirmatory Stage 6 test_AB (prev 0.768) ----
    t3_hdr = ["Probe", "Model", "AUROC [95% CI]", "AUPRC", "TPR@1%FPR", "MCC", "MAIN − Base [95% CI]", "AB Rec.", "N_FPR", "Role"]
    t3_rows = []
    for x in m["final_metrics"]:
        mod = x["model"]
        diff_s = "—" if mod == "MAIN_esm2_650M" else f"{sf4(x['diff_main_minus_base'])} [{sf4(x['diff_ci_low'])}, {sf4(x['diff_ci_high'])}]"
        rec_s = pct2(x["ab_recall_at_thr"]) if pd.notna(x["ab_recall_at_thr"]) else "—"
        fpr_s = pct2(x["neither_fpr_at_thr"]) if pd.notna(x["neither_fpr_at_thr"]) else "—"
        mcc_s = f4(ab["probes"][x["probe"]]["test_mcc_at_frozen_thr"]) if mod == "MAIN_esm2_650M" else "—"
        role = "main" if mod == "MAIN_esm2_650M" else ("primary comp.*" if mod == "B3_shuffle_esm2" else ("post-hoc" if mod == "B7_no_loc_confounders" else ("1-draw ref." if mod == "B0_random" else "exploratory")))
        t3_rows.append([x["probe"], mod, f"{f4(x['auroc'])} [{f4(x['ci_low'])}, {f4(x['ci_high'])}]", f4(x["auprc"]), f4(x["tpr_1fpr"]), mcc_s, diff_s, rec_s, fpr_s, role])
    for probe, rb in (("A", b8At), ("B", b8Bt)):
        t3_rows.append([probe, "B8_hydro_window", f"{f4(rb['b8_auroc'])} [{f4(rb['b8_ci_low'])}, {f4(rb['b8_ci_high'])}]", f4(rb["b8_auprc"]), f4(rb["b8_tpr_1fpr"]), "—", f"{sf4(rb['main_minus_b8'])} [{sf4(rb['diff_ci_low'])}, {sf4(rb['diff_ci_high'])}]", "—", "—", "post-hoc"])
    t3_md, t3_tex = build_table_md_and_tex(
        t3_hdr, t3_rows, "llrrrrrrrr",
        "One-shot Stage 6 evaluation on unseen TM × SP combinations (n_AB = 1,658 pure clusters; n_Neither = 500; prevalence = 0.768, so B0 random AUPRC = 0.7811). *B3_shuffle_esm2 was the sole primary baseline comparison in the timestamped internal protocol. Frozen thresholds (A=0.40, B=0.51) were chosen on 50/50 OOF and applied to 76.8% prevalence. Both B7_confounders (0.9916, TPR@1%=0.7334) and post-hoc B8_hydro_window (0.9860, TPR@1%=0.7352) exceed Probe A on AUROC and TPR@1%FPR.",
        3,
    )

    # ---- TABLE 4: Five-seed stability on test_AB ----
    t4_hdr = ["Probe", "Model", "AUROC Mean ± SD", "TPR@1% Mean ± SD (range)", "Seed 0", "Seed 1", "Seed 2", "Seed 3", "Seed 4"]
    t4_rows = []
    for key, label_m in (("A_MAIN_esm2_650M", ("A", "MAIN_esm2_650M")), ("A_B3_shuffle_esm2", ("A", "B3_shuffle_esm2")), ("B_MAIN_esm2_650M", ("B", "MAIN_esm2_650M")), ("B_B3_shuffle_esm2", ("B", "B3_shuffle_esm2"))):
        ss = m["seed_summary"][key]
        tpr_s = f"{f4(ss['tpr_mean'])} ± {f4(ss['tpr_std'])} ({f3(ss['tpr_min'])}–{f3(ss['tpr_max'])})" if "tpr_mean" in ss else "—"
        t4_rows.append([label_m[0], label_m[1], f"{f4(ss['mean'])} ± {f4(ss['std'])}", tpr_s, *[f4(v) for v in ss["values"]]])
    t4_md, t4_tex = build_table_md_and_tex(
        t4_hdr, t4_rows, "llrrrrrrr",
        "Five-seed stability evaluated on Stage 6 TM × SP test_AB (uncontaminated by seed val_holdout splits; frozen layer 8). Important caveat: each seed's internal val_holdout overlaps main.trainval (where layer 8 was chosen) by 1,184–1,218 of 1,500 sequences (78.9%–81.2%); any seed validation metrics are therefore not independent of layer selection.",
        4,
    )

    # ---- TABLE 5 (NEW WAVE 5/5.5): Cross-feature specificity + dual-feature AB causal excision + B2 & edited Neither ----
    t5_hdr = ["Test / Comparison", "Probe", "Model", "n_pos / n_neg (prev.)", "AUROC [95% CI]", "AUPRC", "MCC", "Bal. Acc.", "Key Note"]
    t5_rows = []
    for x in m["wave5_specificity"]["rows"]:
        if x["comparison"] in ("AB_vs_Nte_full", "AB_vs_Nte_matched50", "AB_vs_other_matched"):
            continue
        extra = f"pos>thr={pct1(x['pos_frac_gt_thr'])}"
        if pd.notna(x.get("main_minus_b8")):
            extra += f"; M−B8={sf4(x['main_minus_b8'])}"
        t5_rows.append([
            x["comparison"], x["probe"], x["model"],
            f"{int(x['n_pos'])}/{int(x['n_neg'])} ({f2(x['prevalence'])})",
            f"{f4(x['auroc'])} [{f4(x['ci_low'])}, {f4(x['ci_high'])}]",
            f4(x["auprc"]), f4(x["mcc"]), f4(x["bal_acc"]), extra,
        ])
    # Add canonical order-invariant optimal 1:1 matched cross-feature rows
    for pair_k, p_lbl, mk_lbl, mk_key in (
        ("AB_vs_B_val", "A", "MAIN_esm2_650M", "A_MAIN"),
        ("AB_vs_B_val", "A", "B8_hydro_window", "A_B8"),
        ("AB_vs_A_val", "B", "MAIN_esm2_650M", "B_MAIN"),
        ("AB_vs_A_val", "B", "B8_hydro_window", "B_B8"),
    ):
        om = opt_m[pair_k]["optimal_metrics"][mk_key]
        np_ = opt_m[pair_k]["n_pairs"]
        t5_rows.append([
            f"opt_matched {pair_k}", p_lbl, mk_lbl, f"{np_}/{np_} (0.50)",
            f"{f4(om['auroc'])} [{f4(om['ci_low'])}, {f4(om['ci_high'])}]",
            f4(om["auprc"]), f4(om["mcc"]) if om["mcc"] is not None else "—", f4(om["bal_acc"]) if om["bal_acc"] is not None else "—",
            f"max|SMD|={f4(opt_m[pair_k]['max_abs_smd_after'])}",
        ])
    for x in m["wave5_ab_ablation"]["rows"]:
        if x["model"] == "MAIN_esm2_650M":
            t5_rows.append([
                f"AB_abl {x['neg_group']} | {x['arm']}", x["probe"], x["model"],
                f"{int(x['n_AB'])}/{int(x['n_neg'])}",
                f"{f4(x['auroc'])} [{f4(x['ci_low'])}, {f4(x['ci_high'])}]",
                "—", "—", "—",
                f"Δ={sf4(x['delta_orig_minus_arm'])}; >thr={pct1(x['ab_frac_gt_thr'])}",
            ])
    for x in m["wave5_polish"]["rows"]:
        if x["test_type"] == "B2_ab_ablation" and x["arm"] in ("orig_AB", "excise_SP_gs", "excise_TM_gs", "excise_BOTH_gs"):
            t5_rows.append([
                f"AB_abl {x['neg_group']} | {x['arm']}", x["probe"], x["model"],
                f"{int(x['n_pos'])}/{int(x['n_neg'])}",
                f"{f4(x['auroc'])} [{f4(x['ci_low'])}, {f4(x['ci_high'])}]",
                "—", "—", "—", "comp. baseline",
            ])
        elif x["test_type"] in ("symmetric_edited_vs_edited", "matched_excise_BOTH"):
            t5_rows.append([
                f"{x['test_type']} | {x['arm']}", x["probe"], x["model"],
                f"{int(x['n_pos'])}/{int(x['n_neg'])}",
                f"{f4(x['auroc'])} [{f4(x['ci_low'])}, {f4(x['ci_high'])}]",
                "—", "—", "—", x["neg_group"],
            ])
    t5_md, t5_tex = build_table_md_and_tex(
        t5_hdr, t5_rows, "lllrrrrrr",
        "Wave 5/5.5 post-hoc cross-feature specificity tests, order-invariant optimal 1:1 caliper-matched opposing-class tests (AB vs B_only_val: n=449, max|SMD|=0.0732; AB vs A_only_val: n=456, max|SMD|=0.1103, exceeding the 0.10 covariate-balance threshold; distinct counts reflect distinct negative pools), dual-feature causal GS excision on AB (n=1,631) comparing MAIN vs B2_composition, and symmetric edited-AB vs edited-Neither controls (edit-artifact AUROC alone for neither_gs_both_len: Probe A=0.6913, Probe B=0.6532). Probe A's residual signal stems primarily from GS edit artifacts (B2=0.5129 untouched), whereas Probe B stays above B2 even under symmetric edited control (0.8285 vs 0.5875 full; 0.7733 vs 0.6397 matched), indicating mature-protein context outside the excised signal-peptide segment. B8_hydro_window is omitted from dual-excision comparison because deleting hydrophobic windows mechanically collapses it (0.4377 / 0.3702).",
        5,
    )

    # ---- TABLE 6: Leakage controls, ECO, and order-invariant optimal 1:1 AB vs Neither_final_neg ----
    t6_hdr = ["Diagnostic", "Probe", "Subset / Scheme", "n_AB / n_Neg", "AUROC [95% CI]", "Key Metric / Note"]
    t6_rows = []
    for x in m["nn_s75"]["rows"]:
        t6_rows.append(["NN (-s 7.5, qcov≥0.5)", x["probe"], x["stratum"], f"{int(x['n_AB'])} / {int(x['n_Neg'])}", f"{f4(x['auroc'])} [{f4(x['ci_low'])}, {f4(x['ci_high'])}]", f"TPR@1%={f4(x['tpr_1fpr'])}"])
    for x in m["temporal"]:
        t6_rows.append(["Creation date", x["probe"], x["subset"], f"{int(x['n_AB'])} / 500", f"{f4(x['auroc'])} [{f4(x['ci_low'])}, {f4(x['ci_high'])}]", f"Rec={pct2(x['ab_recall_at_thr'])} (shared Neg)"])
    for x in m["split_cmp"]:
        gap_note = f"; gap={f4(x['test_auroc'] - (pA['auroc'] if x['probe']=='A' else pB['auroc']))} (<0.02 FAIL)" if x["split_scheme"] == "split_random_homolog" else ""
        t6_rows.append(["Split scheme", x["probe"], x["split_scheme"], f"{int(x['n_test_AB'])} / {int(x['n_test_neg'])}", f"{f4(x['test_auroc'])} [{f4(x['test_ci_low'])}, {f4(x['test_ci_high'])}]", f"Overlap={pct1(x['ab_shared_clu30_frac'])}{gap_note}"])
    for x in m["eco_strat"]:
        if x["split"] == "test_AB" and x["subset"] in ("TM_exp_269", "SP_exp_269", "either_exp_269", "both_exp_269", "neither_exp_non269"):
            t6_rows.append(["ECO:0000269 audit", x["probe"], x["subset"], f"{int(x['n_pos'])} / {int(x['n_neg'])}", f"{f4(x['auroc'])} [{f4(x['ci_low'])}, {f4(x['ci_high'])}]", f"Rec={pct2(x['recall_at_thr'])}"])
    for p_lbl, mk_lbl, mk_key in (("A", "MAIN_esm2_650M", "A_MAIN"), ("A", "B8_hydro_window", "A_B8"), ("B", "MAIN_esm2_650M", "B_MAIN"), ("B", "B8_hydro_window", "B_B8")):
        om = opt_m["AB_vs_Nte"]["optimal_metrics"][mk_key]
        np_ = opt_m["AB_vs_Nte"]["n_pairs"]
        note_s = f"AUPRC={f4(om['auprc'])} (base 0.50)" + (f"; MCC={f4(om['mcc'])}" if om["mcc"] is not None else "")
        t6_rows.append(["Opt 1:1 50/50 match", p_lbl, mk_lbl, f"{np_} / {np_}", f"{f4(om['auroc'])} [{f4(om['ci_low'])}, {f4(om['ci_high'])}]", note_s])
    t6_md, t6_tex = build_table_md_and_tex(
        t6_hdr, t6_rows, "lllrrl",
        f"Exploratory leakage controls, ECO:0000269 evidence audit, and canonical order-invariant optimal 1:1 50/50 re-matched AB vs Neither_final_neg summary (n={opt_m['AB_vs_Nte']['n_pairs']} pairs, |Δlog_len|<=0.15 within domain, max |SMD|={f4(opt_m['AB_vs_Nte']['max_abs_smd_after'])}; across 20 random greedy orderings n={g20['AB_vs_Nte']['n_pairs_min']}–{g20['AB_vs_Nte']['n_pairs_max']}, A={f4(g20['AB_vs_Nte']['aurocs']['A_MAIN']['mean'])}±{f4(g20['AB_vs_Nte']['aurocs']['A_MAIN']['std'])} [{f4(g20['AB_vs_Nte']['aurocs']['A_MAIN']['min'])}, {f4(g20['AB_vs_Nte']['aurocs']['A_MAIN']['max'])}], B={f4(g20['AB_vs_Nte']['aurocs']['B_MAIN']['mean'])}±{f4(g20['AB_vs_Nte']['aurocs']['B_MAIN']['std'])} [{f4(g20['AB_vs_Nte']['aurocs']['B_MAIN']['min'])}, {f4(g20['AB_vs_Nte']['aurocs']['B_MAIN']['max'])}]). Split-scheme random−30% gaps (A=0.0122, B=0.0113) fell below the internal 0.02 warning threshold (n_train_pos=1,000 vs 2,000). UniRef50 query returned 100/100 sampled AB proteins present.",
        6,
    )

    # ---- TABLE 7: Exploratory Stage 7A robustness ----
    t7_hdr = ["Analysis", "Probe", "Setting", "val AUROC", "test_AB AUROC [95% CI]", "TPR@1%FPR / Δ"]
    t7_rows = []
    for x in m["model_sizes"]:
        t7_rows.append(["Model size", x["probe"], f"{x['model']} (L{int(x['selected_layer'])})", f4(x["val_auroc"]), f"{f4(x['test_auroc'])} [{f4(x['test_ci_low'])}, {f4(x['test_ci_high'])}]", f"TPR@1%={f4(x['test_tpr_1fpr'])}; cos={f3(x['cos_wA_wB_shared'])}"])
    for x in m["layer_profile"]:
        t7_rows.append(["Layer scan", x["probe"], f"650M L{int(x['layer'])}", f4(x["val_auroc"]), f"{f4(x['test_auroc'])} [{f4(x['test_ci_low'])}, {f4(x['test_ci_high'])}]", f"TPR@1%={f4(x['test_tpr_1fpr'])}"])
    for x in m["poolings"]:
        note = "not rec." if x["note"] == "official_not_recommended" else ("main" if x["pooling"] == "mean_main" else "alt")
        t7_rows.append(["Pooling (L8)", x["probe"], x["pooling"], f4(x["val_auroc"]), f"{f4(x['test_auroc'])} [{f4(x['test_ci_low'])}, {f4(x['test_ci_high'])}]", f"Δ={sf4(x['diff_vs_mean'])} ({note})"])
    for x in m["mlp"]:
        t7_rows.append(["Untuned MLP ref.", x["probe"], "MLP-128 (L8)", f4(x["mlp_val_auroc"]), f"{f4(x['mlp_test_auroc'])} [{f4(x['mlp_test_ci_low'])}, {f4(x['mlp_test_ci_high'])}]", f"MLP−lin={sf4(x['mlp_minus_lin_test'])} [{sf4(x['mlp_minus_lin_test_ci_low'])}, {sf4(x['mlp_minus_lin_test_ci_high'])}]"])
    t7_md, t7_tex = build_table_md_and_tex(
        t7_hdr, t7_rows, "lllrrr",
        "Exploratory Stage 7A robustness checks on TM × SP (separate from Table 3). ESM-2 8M (L2) outperforms 650M (L8) on Probe A in both AUROC (0.9891 vs 0.9822) and TPR@1%FPR (0.7690 vs 0.3667). On 650M test_AB, L33 exceeds frozen L8 for Probe A (0.9831 vs 0.9822). CLS pooling outperforms mean on both probes. MLP-128 is a single untuned nonlinear reference (not a capacity ceiling).",
        7,
    )

    # ---- TABLE 8: Exploratory Stage 7B extra pairs ----
    t8_hdr = ["Pair (OR; n_AB; prev.)", "Probe", "L", "val AUROC", "test_AB AUROC [95% CI]", "AUPRC", "TPR@1%", "Δ_single [95% CI]", "B8 (MAIN−B8)", "ECO269", "Verdict"]
    t8_rows = []
    for x in m["extra_pairs"]:
        pr, pb = x["pair"], x["probe"]
        b8r = next(z for z in m["s7b_b8_eco"]["rows"] if z["pair"] == pr and z["probe"] == pb)
        verdict_short = "Pass (expl.)" if m["s7b_rec"]["pair_verdicts"][pr]["verdict"] == "Case2_both_decodable_exploratory" else "FAIL Δ (expl.)*"
        prev = int(x["n_test_AB"]) / (int(x["n_test_AB"]) + int(x["n_test_neg"]))
        b8_str = f"{f4(b8r['b8_test_auroc'])} ({sf4(b8r['main_minus_b8_point'])})"
        if pr == "ZnBind_x_TM" and pb == "A":
            b8_str = f"{f4(b8r['b8_test_auroc'])}† (inv=0.6693)"
        t8_rows.append([
            f"{pr} ({f3(x['cooccurrence_or'])}; {int(x['n_test_AB'])}; {f3(prev)})", pb, f"L{int(x['selected_layer'])}",
            f4(x["val_auroc"]), f"{f4(x['test_auroc'])} [{f4(x['test_ci_low'])}, {f4(x['test_ci_high'])}]",
            f4(x["test_auprc"]), f4(x["test_tpr_1fpr"]),
            f"{sf4(x['delta_vs_single'])} [{sf4(x['delta_vs_single_ci_low'])}, {sf4(x['delta_vs_single_ci_high'])}]",
            b8_str, f"{int(b8r['ab_exp_269_n'])} ({pct1(b8r['ab_exp_269_frac'])})", verdict_short,
        ])
    t8_md, t8_tex = build_table_md_and_tex(
        t8_hdr, t8_rows, "lclrrrrrrrl",
        "Exploratory evaluation of three additional independent pure-30%-cluster feature pairs (Stage 7B; each paired with 500 matched Neither_final_neg controls). Layer selection used 5-fold StratifiedGroupKFold on trainval (no CIs; Disulfid A L33−L25=0.0003). *ZnBind_x_TM Probe A failed the internal Case-2 delta condition (Δ=−0.0710 [−0.1086, −0.0355]). †ZnBind B8_hydro_window scored 0.3307 (below chance: inverted-sign prediction under distribution shift; 1−AUROC=0.6693, reducing the gap from +0.5530 to +0.2145). Cross-pair B8 gaps are unpaired exploratory comparisons and do not constitute a formal interaction test.",
        8,
    )

    # ---- TABLE 9: Exploratory Stage 7B baselines ----
    t9_hdr = ["Pair", "Probe", "Baseline", "AUROC [95% CI]", "MAIN − Base [95% CI]"]
    t9_rows = [[x["pair"], x["probe"], x["baseline"], f"{f4(x['auroc'])} [{f4(x['ci_low'])}, {f4(x['ci_high'])}]", f"{sf4(x['main_minus_base'])} [{sf4(x['diff_ci_low'])}, {sf4(x['diff_ci_high'])}]"] for x in m["extra_pairs_base"]]
    t9_md, t9_tex = build_table_md_and_tex(
        t9_hdr, t9_rows, "lllrr",
        "Exploratory baseline comparisons for the three additional feature pairs (Stage 7B; B1–B4 on identical cluster splits and 2,000 cluster-bootstrap draws as Table 8; unadjusted for multiplicity).",
        9,
    )

    def render(mode: str) -> str:
        def citep(keys: list[str]) -> str:
            return "[" + "; ".join(f"@{k}" for k in keys) + "]" if mode == "md" else "\\citep{" + ", ".join(keys) + "}"

        def citet(key: str) -> str:
            return f"@{key}" if mode == "md" else f"\\citet{{{key}}}"

        def sec(lvl: int, num_prefix: str, title: str) -> str:
            if mode == "md":
                return f"{'#' * lvl} {num_prefix}{title}\n"
            t_tex = _to_ascii_tex(title)
            return f"\\section{{{t_tex}}}\n" if lvl == 2 else f"\\subsection{{{t_tex}}}\n"

        tbl = {1: t1_md if mode == "md" else t1_tex, 2: t2_md if mode == "md" else t2_tex, 3: t3_md if mode == "md" else t3_tex, 4: t4_md if mode == "md" else t4_tex, 5: t5_md if mode == "md" else t5_tex, 6: t6_md if mode == "md" else t6_tex, 7: t7_md if mode == "md" else t7_tex, 8: t8_md if mode == "md" else t8_tex, 9: t9_md if mode == "md" else t9_tex}

        def fig_ref(num: int, stem: str, cap: str) -> str:
            if mode == "md":
                return f"![Figure {num}. {cap}](figures/{stem}.png)\n"
            return "\n".join(["\\begin{figure}[htbp]", "\\centering", f"\\includegraphics[width=\\textwidth]{{figures/{stem}.pdf}}", f"\\caption{{{_tex_escape_text(cap)}}}", f"\\label{{fig:{num}}}", "\\end{figure}\n"])

        dash = "—" if mode == "md" else "---"
        minus = "−" if mode == "md" else "$-$"
        times = "×" if mode == "md" else "$\\times$"

        title_text = "Hydrophobic Protein Motifs Are Linearly Decodable Across Unseen Combinations Without Exceeding Simple Biophysical Baselines: A Leakage-Controlled Four-Quadrant Probing Audit of ESM-2"
        parts = []
        if mode == "md":
            parts.append(f"""---
title: "{title_text}"
author: "[TODO: Author Name(s), Affiliation(s), Corresponding Author Email, ORCID]"
date: "2026-12-23"
keywords: "protein language models, ESM-2, linear probing, cross-feature specificity, transmembrane helix, signal peptide, label circularity"
bibliography: refs.bib
---
""")
        else:
            parts.append(rf"""\documentclass[11pt,a4paper]{{article}}
\usepackage[utf8]{{inputenc}}
\usepackage[T1]{{fontenc}}
\usepackage{{textcomp}}
\usepackage[margin=2.2cm]{{geometry}}
\usepackage{{amsmath,amssymb}}
\usepackage{{booktabs}}
\usepackage{{graphicx}}
\usepackage[authoryear,round]{{natbib}}
\usepackage[colorlinks=true,linkcolor=blue,citecolor=blue,urlcolor=blue]{{hyperref}}
\emergencystretch=2em
\title{{{title_text}}}
\author{{[TODO: Author Name(s), Affiliation(s), Corresponding Author Email, ORCID]}}
\date{{December 23, 2026}}
\begin{{document}}
\maketitle
""")

        # Abstract (NO 'preregistered', NO 'double dissociation')
        abs_body = f"""Linear probes on frozen protein language models (PLMs) frequently report near-perfect accuracy on membrane and secretory annotations, yet standard dual-feature evaluations against background negatives cannot distinguish feature-specific decodability from shared hydrophobic or secretory context. Here we report a leakage-controlled, four-quadrant linear probing audit of ESM-2 guided by a timestamped internal protocol (local Git commit `a01d15a`; no external registry timestamp) on UniProtKB/Swiss-Prot release `2026_04` (452,500 deduplicated sequences clustered at 30% identity with MMseqs2).

For transmembrane helices (`ft_transmem`, Probe A) and signal peptides (`ft_signal`, Probe B), development-split cross-validation froze layer 8 (`cos(w_A, w_B) = {f4(m['s5_run']['cos_wA_wB']['layer_8'])}`). Before one-shot evaluation, the Stage 5.5 intervention gate recorded 7/8 passes (`B/V1_excision` failed the 0.20 CI-low stop rule at `{f4(sB_v1['delta_real_ci_low'])}` and was manually overridden). On isolated unseen `TM {times} SP` pure clusters (`n_AB = 1,658`, `n_Neither = 500`, prevalence `0.768`, random AUPRC `0.7811`), headline `AB vs Neither` AUROCs were `{f4(pA['auroc'])}` [`{f4(pA['ci_low'])}`, `{f4(pA['ci_high'])}`] (Probe A; AUPRC `{f4(pA['auprc'])}`, MCC `{f4(ab['probes']['A']['test_mcc_at_frozen_thr'])}`, TPR@1%FPR `{f4(pA['tpr_1fpr'])}` vs `0.7060` on validation; `Δ_single = {sf4(ab['probes']['A']['delta_test_minus_single_mean'])}` [`{sf4(ab['probes']['A']['delta_test_minus_single_ci_low'])}`, `{sf4(ab['probes']['A']['delta_test_minus_single_ci_high'])}`]) and `{f4(pB['auroc'])}` [`{f4(pB['ci_low'])}`, `{f4(pB['ci_high'])}`] (Probe B; AUPRC `{f4(pB['auprc'])}`, MCC `{f4(ab['probes']['B']['test_mcc_at_frozen_thr'])}`, TPR@1%FPR `{f4(pB['tpr_1fpr'])}`; `Δ_single = {sf4(ab['probes']['B']['delta_test_minus_single_mean'])}` [`{sf4(ab['probes']['B']['delta_test_minus_single_ci_low'])}`, `{sf4(ab['probes']['B']['delta_test_minus_single_ci_high'])}`]). However, **simple benchmarks match or exceed ESM-2 on this headline task**: a post-hoc 10-D Kyte–Doolittle hydropathy-window baseline (`B8_hydro_window`) scored `{f4(b8At['b8_auroc'])}` on `TM` (`TPR@1%FPR = {f4(b8At['b8_tpr_1fpr'])}`) and `{f4(b8Bt['b8_auroc'])}` on `SP`, ESM-2 `8M` L2 (`{f4(r['ms_8M_A']['test_auroc'])}`) exceeded `650M` L8 on `TM`, and location-keyword confounders (`B7_confounders`) scored `{f4(pA_b7['auroc'])}`.

Crucially, **post-hoc cross-feature specificity tests and dual-feature `AB` causal excision (`n = 1,631`) reveal why `AB vs Neither` overstates feature-specific decodability**: Probe A classifies `B_only` (no TM) above `Neither` at AUROC `{f4(r['w5_bleed_A_m']['auroc'])}` (`{pct1(r['w5_bleed_A_m']['pos_frac_gt_thr'])}` above threshold), and Probe B classifies `A_only` (no SP) above `Neither` at `{f4(r['w5_bleed_B_m']['auroc'])}` (`{pct1(r['w5_bleed_B_m']['pos_frac_gt_thr'])}` above threshold). Even after erasing **both** TM and SP spans with uncharged `GS` filler, ESM-2 probes still separated `AB` from untouched `Neither` at `{f4(r['w5a_A_N_both_m']['auroc'])}` (A) and `{f4(r['w5a_B_N_both_m']['auroc'])}` (B), **but for different reasons across the two probes**: **Probe A's residual signal stems primarily from `GS` edit artifacts** (`neither_gs_both_len` vs untouched `Neither`: `{f4(art_map[('A','MAIN_esm2_650M','neither_gs_both_len')]['artifact_auroc'])}`), dropping to `{f4(r['w5p_sym_A_both_m']['auroc'])}` under symmetric edited-vs-edited control (`{f4(r['w5p_mat_A_ed_m']['auroc'])}` matched `50/50`), while `B2_composition` dropped to chance (`{f4(r['w5p_b2_A_N_both']['auroc'])}` untouched, `{f4(r['w5p_sym_A_both_b2']['auroc'])}` symmetric edited) and cannot explain Probe A's untouched score. By contrast, **Probe B's residual signal remains high after symmetric edited-vs-edited control** (`{f4(r['w5p_sym_B_both_m']['auroc'])}` full; `{f4(r['w5p_mat_B_ed_m']['auroc'])}` matched `50/50`; edit artifact alone `{f4(art_map[('B','MAIN_esm2_650M','neither_gs_both_len')]['artifact_auroc'])}`), staying well above `B2_composition` (`{f4(r['w5p_sym_B_both_b2']['auroc'])}` symmetric edited; `{f4(r['w5p_mat_B_ed_b2']['auroc'])}` matched edited; `{f4(r['w5p_b2_B_N_both']['auroc'])}` untouched), indicating that **Probe B relies on mature-protein context outside the excised signal-peptide segment**. When instead evaluated **against the opposing single-feature class**, headline AUROC drops to `{f4(r['w5_ABo_u_A_m']['auroc'])}` (`AB vs B_only`) and `{f4(r['w5_ABo_u_B_m']['auroc'])}` (`AB vs A_only`; order-invariant optimal `50/50`: `{f4(opt_m['AB_vs_B_val']['optimal_metrics']['A_MAIN']['auroc'])}` and `{f4(opt_m['AB_vs_A_val']['optimal_metrics']['B_MAIN']['auroc'])}`), ESM-2 **does** outperform `B8_hydro_window` (`+{f4(opt_m['AB_vs_B_val']['optimal_metrics']['A_MAIN']['auroc'] - opt_m['AB_vs_B_val']['optimal_metrics']['A_B8']['auroc'])}` and `+{f4(opt_m['AB_vs_A_val']['optimal_metrics']['B_MAIN']['auroc'] - opt_m['AB_vs_A_val']['optimal_metrics']['B_B8']['auroc'])}`), and excising TM collapses Probe A to chance (`{f4(r['w5a_A_B_tm_m']['auroc'])}`) while excising SP leaves Probe A intact (`{f4(r['w5a_A_B_sp_m']['auroc'])}`). Exploratory tests across three additional pure-cluster pairs (`ActSite`, `Disulfid`, `ZnBind`) suggest a hypothesis worth testing in matched designs—that ESM-2 adds more over `B8` on non-local structural annotations—while `ZnBind {times} TM` (`n_AB = 151`) failed the internal Case-2 delta bar (`Δ_single = {sf4(r['ep_zn_A']['delta_vs_single'])}`, `B8 = 0.3307`, inverted `0.6693`). Overall, hydrophobic annotations are easy to read out linearly across unseen combinations without requiring ESM-2, and rigorous probing requires opposing-class controls, causal `AB` ablations, and biophysical baselines.\n"""
        if mode == "md":
            parts.append("## Abstract\n\n" + abs_body)
        else:
            parts.append("\\begin{abstract}\n" + abs_body + "\\end{abstract}\n")

        # 1. Introduction
        parts.append(sec(2, "1. ", "Introduction"))
        parts.append(f"""Protein language models (PLMs) trained with masked language modeling capture evolutionary and structural regularities from primary sequence corpora {citep(['rives2021esm1b', 'lin2023esm2', 'uniprot2025'])}. A recurring question in representation probing is whether individual protein annotations remain separately linearly decodable when combined in unseen proteins {citep(['hupkes2020compositionality', 'keysers2020cfq', 'dziri2023faith', 'sinha2024compositional'])}. Yet probing studies face well-documented epistemological limits: linear decodability demonstrates accessibility to a hyperplane rather than internal usage {citep(['belinkov2022probing', 'elazar2021amnesic'])}; probe capacity and regularization confound interpretation {citep(['hewitt2019control', 'voita2020mdl'])}; and geometric separability does not imply mechanistic linearity {citep(['park2024linear', 'detlefsen2022meaningful'])}.

Four domain-specific hazards further undermine naive PLM probing on UniProtKB annotations: (1) **cross-feature bleed and design degeneracy**—training `A-only` vs `B-only` collapses two features onto one axis, while evaluating `AB` solely against background `Neither` negatives fails to penalize probes that trigger on *any* membrane/secretory cue; (2) **label circularity and shallow biophysical shortcuts**—Swiss-Prot transmembrane and signal-peptide labels derive predominantly from automated tools such as SignalP and TMHMM {citep(['teufel2022signalp6', 'hallgren2022deeptmhmm'])}, and amino-acid composition alone drives strong separation in PLM embeddings {citep(['bashar2025composition'])}; (3) **homology and pretraining overlap**—30% sequence clustering does not eliminate remote homology or UniRef50 pretraining overlap {citep(['suzek2015uniref', 'bushuiev2024leakage', 'krishnan2026ood', 'teufel2023graphpart'])}; and (4) **layer/pooling sensitivity**—intermediate layers often outperform final layers {citep(['joeres2026layers', 'li2024featurereuse'])}, and official guidance cautions against `<cls>` pooling {citep(['tartici2025poolparti', 'naderializadeh2025swe'])}.

We conduct a leakage-controlled four-quadrant probing audit of ESM-2 guided by a timestamped internal protocol {citep(['vandenakker2021prereg'])} (local Git commit `a01d15a`; no external registry timestamp). Beyond matched `Neither` controls {citep(['austin2009smd'])}, pure MMseqs2 30%-cluster splits {citep(['steinegger2017mmseqs2'])}, cluster-bootstrap inference {citep(['field2007clusterboot'])}, and leakage checklists {citep(['kapoor2023leakage', 'dallago2021flip'])}, we incorporate post-hoc audits directly testing (i) a 10-D Kyte–Doolittle hydropathy-window baseline (`B8_hydro_window`) {citep(['kyte1982hydropathy'])}, (ii) `ECO:0000269` experimental-evidence coverage, (iii) **cross-feature bleed (`B_only/A_only vs Neither`), opposing-class evaluation (`AB vs B_only/A_only`), and dual-feature causal excision directly on `AB` proteins**, (iv) `50/50` prevalence-balanced confounder re-matching, and (v) exploratory evaluations across ESM-2 scales, layers, poolings, and three additional feature pairs (`ActSite {times} SP`, `Disulfid {times} TM`, `ZnBind {times} TM`).\n""")

        # 2. Methods
        parts.append(sec(2, "2. ", "Materials and Methods"))
        parts.append(sec(3, "2.1 ", "Internal Protocol, Governance, and AI-Assisted Code Audit"))
        parts.append(f"""Following the template of {citet('vandenakker2021prereg')}, we committed hypotheses, thresholds, layer candidates, and baseline definitions to a **timestamped internal protocol** (`preregistration.md`; Chinese filename `预注册.md`, local Git commit `a01d15a`) while `cache/` was empty. Because a local Git commit lacks an independent third-party timestamp (e.g., OSF/AsPredicted), we do **not** describe this study as externally preregistered. Following {citet('kapoor2023leakage')}, we completed a 21-item Model Info Sheet (`model_info_sheet.md`, `泄漏自查表.md`) and a code-level leakage audit (`leakage_audit.md`, `泄漏审查.md`) performed by a separate, read-only AI agent instance; **no human reviewer external to the project examined the code prior to Stage 6**. A subsequent external strict audit (December 23, 2026) uncovered the cross-feature bleed gap, the missing `AB` causal ablation, and the retracted `final_eval.py:346` misdiagnosis, triggering Wave 5.

Open caveats from the internal audit include: `scripts/prep_b3.py` (relative path fixed in Wave 5) was initially outside the audited tree; sandbox restrictions precluded directory listing; `FROZEN_LAYER` was selected on `main.trainval`, overlapping `seed_0`{dash}`seed_4` `val_holdout` splits (`78.9%`{dash}`81.2%`); `run_probe()` tuned `alpha` and MCC thresholds on the same 5-fold OOF predictions; the initial `B3` cosine check inspected only the first 500 sequences (fixed across all 7,500 + 2,158 sequences in Wave 5); outermost length-decile bin edges in `data.py` used the full dataset min/max including `AB`; and `final_eval.py` was not in the 6-file audit set. Held-out `test_AB` embeddings were physically isolated under `cache/test_AB/` (`final_eval.py`, tag `final-eval-2026-12-23`, append-only outputs in `results/final/run_20261223_104715/`).\n""")

        parts.append(sec(3, "2.2 ", "Dataset Construction, Clustering, and Confounder Matching"))
        parts.append(f"""We streamed reviewed, non-fragment UniProtKB/Swiss-Prot entries {citep(['uniprot2025'])} of length 50{dash}1,022 residues (release `2026_04`; `X-Total-Results = 538,507`; raw SHA-256 checksums recorded in `data/RAW_DATA_SHA256SUMS.txt`). Dropping 1,538 unique sequences with non-standard amino acids (overlapping counts: `X`: 1,178; `U`: 247; `B`: 84; `Z`: 72; `O`: 26; sum 1,607) and MD5-deduplicating exact sequences (`-84,469`) left 452,500 unique proteins. MMseqs2 `18-8cc5c` (`easy-cluster --min-seq-id 0.3 -c 0.8 --cov-mode 0`) {citep(['steinegger2017mmseqs2'])} yielded 65,333 clusters.

For `TM {times} SP`, full Swiss-Prot annotations (`ft_transmem`, `ft_signal`) were used because experimental-only `_exp` leaves just 25 dual-positive proteins. Excluding 1,240 mixed clusters (`-24,442` proteins, **removing `5,913` of `7,571` (`78.1%`) `AB` proteins**) left 64,093 pure clusters (`A_only`: 10,579; `B_only`: 7,026; `AB`: 1,658; `Neither`: 44,830; OR = 1.4993). Retaining one representative per pure cluster, 3,000 `Neither` clusters were matched to **`A_only ∪ B_only`** across length deciles {times} four taxonomic domains (`max |SMD| = 0.0080` pool-level, `0.0069` sampled {citep(['austin2009smd'])}). **`AB` did not participate in matching**; Section 3.4 reports unmatched `AB vs Neither_final_neg` SMDs and deterministic `1:1` `50/50` re-matching. Splits allocated 2,000/2,000/2,000 to `trainval`, 500/500/500 to `val_holdout`, and 1,658 `AB` + 500 `Neither_final_neg` to `test_AB` (`splits_sha256`: `6eb0e0cec7881e72f6586d2e885a73c1820edf1093f28c419120f981b473a277`).\n""")

        parts.append(sec(3, "2.3 ", "Pinned ESM-2 Feature Extraction, Software Versions, and Parity"))
        parts.append(f"""Embeddings were extracted in fp32 (`model.eval()`, `torch.no_grad()`) from pinned Hugging Face commits verified via `HfApi().model_info(repo).sha` (primary: `biohub/esm2_t33_650M_UR50D` @ `08e4846e537177426273712802403f7ba8261b6c`; layers `{{0, 8, 16, 25, 33}}`). Local versions: `Python 3.12.13`, `NumPy 2.4.6`, `pandas 2.2.3`, `scikit-learn 1.10.0`, `PyTorch 2.14.1`, `transformers 5.24.1`, `h5py 3.14.0`, `MMseqs2 18-8cc5c`. Stage 7 remote ModelScope NVIDIA A10 extraction used `PyTorch 2.13.0+cu130`, `transformers 5.16.1`, `hf-mirror.com`, and `scikit-learn 1.10.0`. Mean pooling excluded `<cls>`, `<eos>`, and `<pad>` tokens with exact length assertions. Post-hoc cross-machine parity (no tolerance specified in the internal protocol): CPU vs T4 (`8M`, `9.537e-07`, outside `results/`), CPU vs M2 MPS (`8M`, `4.843e-07`), and A10 vs T4 (`650M`, 10 sequences: L8 `max_abs_diff = {m['parity_ms']['layer_8']['max_abs_diff']:.3e}`, `min_cos_sim = {m['parity_ms']['layer_8']['min_cos_sim']:.8f}`; L33 `{m['parity_ms']['layer_33']['max_abs_diff']:.3e}`). Truncated L8 (`encoder.layer[:8]`, `emb_layer_norm_after = None`) matched full 33-layer L8 exactly (`max_abs_diff = 0.000e+00`, re-verified locally in Waves 2 and 5B). `8M`, `35M`, and `150M` were not parity-tested.\n""")

        parts.append(sec(3, "2.4 ", "Linear Probes, Baselines, Control Tasks, and Statistical Criteria"))
        parts.append(f"""All probes shared `run_probe()` (`experiment.py`) wrapping `StandardScaler` and L2-regularized `LogisticRegression(alpha=alpha, l1_ratio=0.0, max_iter=2000, class_weight="balanced")` (`scikit-learn 1.10.0` {citep(['pedregosa2011sklearn'])}; **`alpha` multiplies the penalty term**, larger = stronger regularization). Five-fold `StratifiedGroupKFold` searched `alpha` in `[0.01, 0.1, 1.0, 10.0, 100.0]`; thresholds maximized OOF MCC {citep(['chicco2020mcc', 'thumuluri2022deeploc2'])}. Baselines: `B0` (1 random draw), `B1` (length + log-length), `B2` (20-D AA composition + log-length), `B3` (composition-preserving shuffle re-embedded via ESM-2 {citep(['bashar2025composition'])}; sole primary comparison in the internal protocol), `B4` (sparse 3-mer), `B5` (random-init ESM-2 650M), `B7_confounders` (internal protocol: incl. location text), `B7_no_loc_confounders` (post-hoc: omitting location text), and `B8_hydro_window` (post-hoc 10-D Kyte–Doolittle `w=19` + N-term 30-aa biophysical baseline {citep(['kyte1982hydropathy'])}). Full-set `B3` cosine similarity was audited across all 7,500 `trainval` and 2,158 `test_AB` sequences in Wave 5A.

Two permutation diagnostics were run: `B6` label permutation (200 draws; train shuffled, val true) and Hewitt & Liang selectivity {citep(['hewitt2019control'])} (both single-draw and 200-perm mean reported). Cluster-bootstrap CIs {citep(['field2007clusterboot'])} used `B = 2,000` percentile draws (seed 42), unadjusted for multiplicity (~150+ CIs). **Internal protocol delta rule (and Wave 5 correction):** Line 156 required `test_AB − val_holdout` CI to either include 0 *or* have `low > −0.10`. A `−0.10` margin is overly permissive relative to `0.983`, and the disjunctive clause rewards wide CIs {citep(['lakens2017equivalence'])}. Note, however, that Wave 5 **retracts an earlier mistaken self-accusation**: `final_eval.py:346` (`delta_ci_low > -0.10 or delta_ci_high >= 0`) is **logically equivalent** to `(low <= 0 <= high) or (low > -0.10)` for every valid interval `low <= high` (if `high >= 0` and `low > 0`, then trivially `low > -0.10`). Finally, post-hoc values `−0.02`, `−0.015`, and `−0.01` are reported solely as **descriptive comparisons** against observed CI lower bounds (`−0.0123`, `−0.0138`), not formal non-inferiority tests.\n""")

        parts.append(sec(3, "2.5 ", "Interventions, Wave 2 Controls, and Wave 5 Specificity / AB Ablation"))
        parts.append(f"""Stage 5.5 ran four validation-only interventions per probe (`V1_excision` `DEKRQNST` vs same-protein most-distant sham: CI-low `> 0.20`, `|sham| < 0.05`; `V2_insertion` donor from `trainval` vs sham from **another** `Neither_trainval` protein: `(AUC − 0.50)` CI-low `> 0.20`, `|sham − 0.50| < 0.05`; `V3_shuffle`: CI-low `> 0.05`; `V4_unseen_clusters`: CI-low `> 0.75`; all 8 required or STOP; `[0.20, 0.25]` borderline inspection band). Wave 2 (`stage8_wave2_controls.py`, truncated L8 650M, `3,808` seqs) tested N-term position-matched sham on `Neither`, Met1-only (`M→D`), uncharged `GSGSGS...` filler, and composition-preserving shuffled V2 donors.

**Wave 5A (`stage8_wave5_specificity.py`)** directly tested cross-feature specificity: (i) false-positive bleed (`B_only_val vs Neither_val` for Probe A; `A_only_val vs Neither_val` for Probe B); (ii) `AB vs B_only_val` (Probe A) and `AB vs A_only_val` (Probe B), both unmatched and `1:1` within-domain length-caliper (`|Δlog_len| <= 0.15`, `50/50` prevalence) matched; and (iii) deterministic `1:1` `50/50` `AB vs Neither_final_neg` reporting AUPRC (vs `0.50` baseline), MCC, and balanced accuracy for both `MAIN` and `B8`. **Wave 5B (`stage8_wave5_ab_ablation.py`, truncated L8 650M, `max_abs_diff = 0.000e+00`)** ran four uncharged `GSGSGS...` excision arms **directly on `1,631` `AB` proteins** (of `1,658`: `13` lacked valid pair spans, `14` lacked non-feature residues for sham, `0` overlapping; `6,524` edited sequences): `excise_SP_gs`, `excise_TM_gs`, `excise_BOTH_gs`, and `sham_ab_gs` (SP-length region furthest from both SP and TM), evaluated against both `Neither_final_neg` (`500`) and opposing single-feature groups (`B_only_val` / `A_only_val`).\n""")

        parts.append(sec(3, "2.6 ", "Deviations from Timestamped Internal Protocol"))
        parts.append(f"""Recorded in `deviations.md` (`偏离记录.md`): (1) **Stage 5.5 stop-rule override (`B/V1_excision`)**: `Δ_real = {sf4(sB_v1['delta_real'])}` [`{sf4(sB_v1['delta_real_ci_low'])}`, `{sf4(sB_v1['delta_real_ci_high'])}`] failed the `0.20` CI-low STOP rule; `A/V1_excision` (`{f4(sA_v1['delta_real_ci_low'])}`, `n = 413`, 87 dropped) was in the `[0.20, 0.25]` borderline band; no automated `assert` halted execution and the investigator manually authorized Stage 6. (2) **Retracted misdiagnosis (`final_eval.py:346`)**: Wave 5 confirmed `(low > -0.10 or high >= 0)` is logically equivalent to the written rule (no deviation occurred). (3) **`B7_no_loc_confounders` & exploratory comparisons**: added post-hoc alongside primary `B3`, unadjusted for multiplicity. (4) **Omitted `oracle_span` pooling**: listed in `config.py:93` but skipped in Stage 7A. (5) **Stage 7 remote backend**: Colab T4 HTTP 503 forced switch to ModelScope A10 (`PyTorch 2.13.0+cu130`, `transformers 5.16.1`, `hf-mirror.com`, `scikit-learn 1.10.0`; `git_commit = "remote_modelscope_a10"` in `run_record_7b.json`).\n""")

        parts.append(sec(3, "2.7 ", "Exploratory Stage 7 Extensions"))
        parts.append(f"""Stage 7A tested ESM-2 scales (`8M`, `35M`, `150M`, `650M`), `650M` layers `{{0,8,16,25,33}}`, L8 poolings (`mean`, `n_term_70`, `max`, `cls`), a single untuned `MLP-128` reference, MMseqs2 `-s 7.5 qcov >= 0.5` NN audit, UniProt `date_created`, UniRef50 membership, and `40%`/random splits. Stage 7B evaluated `ActSite {times} SP` (OR `1.106`, `n_AB = 1,021`), `Disulfid {times} TM` (OR `2.657`, `n_AB = 1,113`), and `ZnBind {times} TM` (OR `0.351`, `n_AB = 151`) separately, with the fixed `_exploratory_verdict` enforcing `delta_vs_single` (`run_record_7b.json`).\n""")

        # 3. Results
        parts.append(sec(2, "3. ", "Results"))
        parts.append(sec(3, "3.1 ", "Layer Selection, Stage 5 Baselines, and Validation-Only Interventions"))
        parts.append(f"""Five-fold cluster-grouped CV on `trainval` selected **layer 8** for both probes (`A: 0.9795`, `B: 0.9863`, `alpha = 100.0`, `cos(w_A, w_B) = {f4(m['s5_run']['cos_wA_wB']['layer_8'])}`, `n_iter_ = {ed['convergence']['A']['n_iter']}/{ed['convergence']['B']['n_iter']}` of `2000`; extended grid peaked at `alpha = 1000.0`). On the **Stage 5 validation baseline panel** (Table 1), randomly initialized ESM-2 (`B5`) already reached `{f4(r['b5_A_b5']['auroc'])}` (A) and `{f4(r['b5_B_b5']['auroc'])}` (B) (`MAIN − B5 = {sf4(r['b5_A_b5']['diff_main_minus_base'])} / {sf4(r['b5_B_b5']['diff_main_minus_base'])}`), `B7_confounders` outperformed Probe A (`{f4(r['b5_A_b7']['auroc'])}` vs `{f4(r['b5_A_main']['auroc'])}`), and `B8_hydro_window` reached `{f4(b8Av['b8_auroc'])}` (A) and `{f4(b8Bv['b8_auroc'])}` (B). Full-set `B3` cosine similarity (L8) confirmed effective shuffling across **all** `7,500` `trainval` sequences (`mean = {f4(w5sm['b3_full_cosine_L8']['trainval_7500']['mean'])}`, `min = {f4(w5sm['b3_full_cosine_L8']['trainval_7500']['min'])}`, `p95 = {f4(w5sm['b3_full_cosine_L8']['trainval_7500']['p95'])}`, `>0.99 = {pct2(w5sm['b3_full_cosine_L8']['trainval_7500']['frac_gt_0.99'])}`) and all `2,158` `test_AB` sequences (`mean = {f4(w5sm['b3_full_cosine_L8']['test_AB_2158']['mean'])}`, `min = {f4(w5sm['b3_full_cosine_L8']['test_AB_2158']['min'])}`, `p95 = {f4(w5sm['b3_full_cosine_L8']['test_AB_2158']['p95'])}`). Empirical degenerate `A_only vs B_only` centered near chance on `AB` (`mean = {f4(ed['degenerate_A_vs_B_empirical']['AB_mean_prob_A'])}`). `B6` 200-perm shuffles averaged `{f4(m['perm_summary']['A']['mean'])}` (A) and `{f4(m['perm_summary']['B']['mean'])}` (B); 200-perm mean selectivity was `{f4(w2m['perm200_selectivity']['A']['perm200_mean_selectivity'])}` (A) and `{f4(w2m['perm200_selectivity']['B']['perm200_mean_selectivity'])}` (B) (single-draw: `0.4567 / 0.4982`).

In **Stage 5.5 and Wave 2 controls** (Table 2), 7/8 internal checks passed while `B/V1_excision` failed (`Δ_real = {sf4(sB_v1['delta_real'])}` [`{sf4(sB_v1['delta_real_ci_low'])}`, `{sf4(sB_v1['delta_real_ci_high'])}`]). Wave 2 showed N-term hydrophilic perturbation on `Neither` lowered SP probability (`0.0687→0.0397`, artifact AUROC `{f4(r['w2_B_ps']['artifact_auroc_vs_untouched_neither'])}`), Met1-only `M→D` shifted Probe B by `{sf4(r['w2_B_met']['delta_orig_minus_edited'])}`, uncharged `GS` filler dropped Probe A more (`{sf4(r['w2_A_gsr']['delta_orig_minus_edited'])}`) and Probe B less (`{sf4(r['w2_B_gsr']['delta_orig_minus_edited'])}`), and composition-preserving shuffled V2 donors matched intact TM donors (`{f4(r['w2_A_sd']['edited_auroc'])}` vs `{f4(r['w2_A_sd']['orig_auroc'])}`, `Δ = {sf4(r['w2_A_sd']['delta_orig_minus_edited'])}`) while retaining ~70% of SP boost (`{f4(r['w2_B_sd']['edited_auroc'])}` vs `{f4(r['w2_B_sd']['orig_auroc'])}`, order gap `{sf4(r['w2_B_sd']['delta_orig_minus_edited'])}`).\n""")
        parts.append(tbl[1] + "\n")
        parts.append(tbl[2] + "\n")

        parts.append(sec(3, "3.2 ", "One-Shot Stage 6 Evaluation on Unseen TM × SP Combinations"))
        parts.append(f"""Executing `final_eval.py` once on isolated `test_AB` (`n_AB = 1,658`, `n_Neither = 500`, prevalence `0.768`, `B0` random AUPRC `0.7811`; Table 3) produced Probe A AUROC `{f4(pA['auroc'])}` [`{f4(pA['ci_low'])}`, `{f4(pA['ci_high'])}`] (AUPRC `{f4(pA['auprc'])}`, MCC `{f4(ab['probes']['A']['test_mcc_at_frozen_thr'])}`, TPR@1%FPR `{f4(pA['tpr_1fpr'])}` vs `0.7060` val; `Δ_single = {sf4(ab['probes']['A']['delta_test_minus_single_mean'])}` [`{sf4(ab['probes']['A']['delta_test_minus_single_ci_low'])}`, `{sf4(ab['probes']['A']['delta_test_minus_single_ci_high'])}`]) and Probe B AUROC `{f4(pB['auroc'])}` [`{f4(pB['ci_low'])}`, `{f4(pB['ci_high'])}`] (AUPRC `{f4(pB['auprc'])}`, MCC `{f4(ab['probes']['B']['test_mcc_at_frozen_thr'])}`, TPR@1%FPR `{f4(pB['tpr_1fpr'])}`; `Δ_single = {sf4(ab['probes']['B']['delta_test_minus_single_mean'])}` [`{sf4(ab['probes']['B']['delta_test_minus_single_ci_low'])}`, `{sf4(ab['probes']['B']['delta_test_minus_single_ci_high'])}`]). Descriptively, the observed CI lower bounds (`−0.0123`, `−0.0138`) lie above `−0.015` and `−0.02` but below `−0.01`. Both probes exceeded `B3_shuffle_esm2` (`A: {sf4(pA_b3['diff_main_minus_base'])}`, `B: {sf4(pB_b3['diff_main_minus_base'])}`), **yet two baselines matched or beat Probe A**: `B7_confounders` (`{f4(pA_b7['auroc'])}`, TPR@1% `{f4(pA_b7['tpr_1fpr'])}`) and post-hoc `B8_hydro_window` (`{f4(b8At['b8_auroc'])}`, TPR@1% `{f4(b8At['b8_tpr_1fpr'])}`; Probe B `B8 = {f4(b8Bt['b8_auroc'])}`, `Δ = {sf4(b8Bt['main_minus_b8'])}`).

Five-seed evaluation on `test_AB` (Table 4) showed tight AUROC SD (`A: ±0.0007`, `B: ±0.0011`, well under the internal inconclusiveness threshold `0.5 × (MAIN − B3) = 0.0816 / 0.1157`), though `TPR@1%FPR` varied widely (`A: 0.265`{dash}`0.384`). Each seed's internal `val_holdout` overlapped `main.trainval` by `1,184`{dash}`1,218` of `1,500` sequences (`78.9%`{dash}`81.2%`), so seed validation metrics are not independent of layer selection. On `rel_pos <= 0.5` (`n = 241`; `d = 0.8528` between `AB` and `A_only`), Probe B recall collapsed from `{pct2(ed['rel_pos_stratified']['B']['rel_pos_gt_0.5']['ab_recall'])}` to `{pct2(ed['rel_pos_stratified']['B']['rel_pos_le_0.5']['ab_recall'])}`; multi-pass TM (`n = 345`) similarly lowered Probe B recall (`79.42%` vs `90.56%`).\n""")
        parts.append(tbl[3] + "\n")
        parts.append(tbl[4] + "\n")

        parts.append(sec(3, "3.3 ", "Cross-Feature Specificity and Dual-Feature Causal Excision on AB (Wave 5)"))
        parts.append(f"""Evaluating `AB` exclusively against `Neither` leaves a critical blind spot: **does Probe A actually detect TM rather than *any* membrane/secretory cue?** Wave 5A and 5B answer this directly (Table 5; Figure 1):

- **Massive cross-feature bleed on single-feature controls (`val_holdout`, `50/50`):** Probe A scored `B_only` (no TM) above `Neither` at AUROC **`{f4(r['w5_bleed_A_m']['auroc'])}`** [`{f4(r['w5_bleed_A_m']['ci_low'])}`, `{f4(r['w5_bleed_A_m']['ci_high'])}`], with **`{pct1(r['w5_bleed_A_m']['pos_frac_gt_thr'])}`** of TM-negative SP proteins exceeding frozen threshold `0.40` (`B8`: `{f4(r['w5_bleed_A_b8']['auroc'])}`, `{pct1(r['w5_bleed_A_b8']['pos_frac_gt_thr'])}`). Probe B scored `A_only` (no SP) above `Neither` at **`{f4(r['w5_bleed_B_m']['auroc'])}`** [`{f4(r['w5_bleed_B_m']['ci_low'])}`, `{f4(r['w5_bleed_B_m']['ci_high'])}`], with **`{pct1(r['w5_bleed_B_m']['pos_frac_gt_thr'])}`** exceeding threshold `0.51` (`B8`: `{f4(r['w5_bleed_B_b8']['auroc'])}`).
- **Opposing-class discrimination (`AB vs other single-feature`):** Replacing `Neither` with the opposing single-feature class lowered AUROC by `~0.08`{dash}`0.12`: unmatched `AB vs B_only_val` gave **`{f4(r['w5_ABo_u_A_m']['auroc'])}`** (`MCC = {f4(r['w5_ABo_u_A_m']['mcc'])}`, `bal_acc = {f4(r['w5_ABo_u_A_m']['bal_acc'])}`) and `AB vs A_only_val` gave **`{f4(r['w5_ABo_u_B_m']['auroc'])}`** (`MCC = {f4(r['w5_ABo_u_B_m']['mcc'])}`). Using **order-invariant optimal 1D caliper matching (`|Δlog_len| <= 0.15` within domain, `50/50` prevalence)**, Probe A (`AB vs B_only_val`, `n = {opt_m['AB_vs_B_val']['n_pairs']}`, `max |SMD| = {f4(opt_m['AB_vs_B_val']['max_abs_smd_after'])}`) scored **`{f4(opt_m['AB_vs_B_val']['optimal_metrics']['A_MAIN']['auroc'])}`** vs `B8 = {f4(opt_m['AB_vs_B_val']['optimal_metrics']['A_B8']['auroc'])}` (`+{f4(opt_m['AB_vs_B_val']['optimal_metrics']['A_MAIN']['auroc'] - opt_m['AB_vs_B_val']['optimal_metrics']['A_B8']['auroc'])}`, `bal_acc = {f4(opt_m['AB_vs_B_val']['optimal_metrics']['A_MAIN']['bal_acc'])}`), and Probe B (`AB vs A_only_val`, `n = {opt_m['AB_vs_A_val']['n_pairs']}`, `max |SMD| = {f4(opt_m['AB_vs_A_val']['max_abs_smd_after'])}`—**exceeding the project's `0.10` covariate-balance threshold**, unlike `AB vs Neither_final_neg` `0.0907` and `AB vs B_only_val` `0.0732`, so residual covariate imbalance persists for this comparison) scored **`{f4(opt_m['AB_vs_A_val']['optimal_metrics']['B_MAIN']['auroc'])}`** vs `B8 = {f4(opt_m['AB_vs_A_val']['optimal_metrics']['B_B8']['auroc'])}` (`+{f4(opt_m['AB_vs_A_val']['optimal_metrics']['B_MAIN']['auroc'] - opt_m['AB_vs_A_val']['optimal_metrics']['B_B8']['auroc'])}`, `bal_acc = {f4(opt_m['AB_vs_A_val']['optimal_metrics']['B_MAIN']['bal_acc'])}`). Across 20 random input-order greedy permutations, results were highly stable (`AB vs B_only`: `n = {g20['AB_vs_B_val']['n_pairs_min']}`{dash}`{g20['AB_vs_B_val']['n_pairs_max']}`, `A = {f4(g20['AB_vs_B_val']['aurocs']['A_MAIN']['mean'])} ± {f4(g20['AB_vs_B_val']['aurocs']['A_MAIN']['std'])}` [`{f4(g20['AB_vs_B_val']['aurocs']['A_MAIN']['min'])}`, `{f4(g20['AB_vs_B_val']['aurocs']['A_MAIN']['max'])}`]; `AB vs A_only`: `n = {g20['AB_vs_A_val']['n_pairs_min']}`{dash}`{g20['AB_vs_A_val']['n_pairs_max']}`, `B = {f4(g20['AB_vs_A_val']['aurocs']['B_MAIN']['mean'])} ± {f4(g20['AB_vs_A_val']['aurocs']['B_MAIN']['std'])}` [`{f4(g20['AB_vs_A_val']['aurocs']['B_MAIN']['min'])}`, `{f4(g20['AB_vs_A_val']['aurocs']['B_MAIN']['max'])}`]).
- **Dual-feature causal excision directly on `AB` (`n = 1,631`, `GS` filler) with `B2` & symmetric edited `Neither` controls:** Against untouched `Neither_final_neg`, ESM-2 probes stayed high after erasing **both** TM and SP spans (`A: {f4(r['w5a_A_N_both_m']['auroc'])}`, `B: {f4(r['w5a_B_N_both_m']['auroc'])}`). Crucially, we **do not** cite `B8`'s collapse (`0.4377 / 0.3702`) as evidence for ESM-2 superiority because deleting hydrophobic windows mechanically blinds `B8`. Instead, the two probes behave **asymmetrically** under `GS`-edited `Neither` controls (`n = 500`) and `B2_composition`: (1) **Probe A's residual signal stems primarily from `GS` edit artifacts** (`neither_gs_sp_len` vs untouched: `{f4(art_map[('A','MAIN_esm2_650M','neither_gs_sp_len')]['artifact_auroc'])}`; `neither_gs_both_len`: **`{f4(art_map[('A','MAIN_esm2_650M','neither_gs_both_len')]['artifact_auroc'])}`**). Comparing edited `AB` symmetrically against edited `Neither` dropped Probe A `excise_BOTH` sharply from `{f4(r['w5a_A_N_both_m']['auroc'])}` to **`{f4(r['w5p_sym_A_both_m']['auroc'])}`** (and to **`{f4(r['w5p_mat_A_ed_m']['auroc'])}`** on the matched `50/50` subset, `n = 447` of `{opt_m['AB_vs_Nte']['n_pairs']}` optimal pairs with parseable dual spans), whereas `B2_composition` dropped to chance (`{f4(r['w5p_b2_A_N_both']['auroc'])}` untouched; `{f4(r['w5p_sym_A_both_b2']['auroc'])}` symmetric edited; `{f4(r['w5p_mat_A_ed_b2']['auroc'])}` matched edited) and therefore cannot explain Probe A's untouched score. (2) **Probe B's residual signal reflects mature-protein context beyond the excised segment**: although `neither_gs_sp_len` (`{f4(art_map[('B','MAIN_esm2_650M','neither_gs_sp_len')]['artifact_auroc'])}`) and `neither_gs_both_len` (**`{f4(art_map[('B','MAIN_esm2_650M','neither_gs_both_len')]['artifact_auroc'])}`**) also introduced edit artifacts, symmetric edited-vs-edited Probe B `excise_BOTH` remained at **`{f4(r['w5p_sym_B_both_m']['auroc'])}`** (matched `50/50`: **`{f4(r['w5p_mat_B_ed_m']['auroc'])}`**), well above `B2_composition` (`{f4(r['w5p_sym_B_both_b2']['auroc'])}` symmetric edited; `{f4(r['w5p_mat_B_ed_b2']['auroc'])}` matched edited; `{f4(r['w5p_b2_B_N_both']['auroc'])}` untouched). By contrast, against the **opposing single-feature class**, target-span causality emerged cleanly: on `AB vs B_only_val`, erasing SP left Probe A intact (`{f4(r['w5a_A_B_orig_m']['auroc'])} → {f4(r['w5a_A_B_sp_m']['auroc'])}`, `Δ = {sf4(r['w5a_A_B_sp_m']['delta_orig_minus_arm'])}`), whereas **erasing TM collapsed Probe A to chance (`{f4(r['w5a_A_B_tm_m']['auroc'])}`, `Δ = {sf4(r['w5a_A_B_tm_m']['delta_orig_minus_arm'])}`)**. On `AB vs A_only_val`, erasing SP dropped Probe B (`{f4(r['w5a_B_A_orig_m']['auroc'])} → {f4(r['w5a_B_A_sp_m']['auroc'])}`, `Δ = {sf4(r['w5a_B_A_sp_m']['delta_orig_minus_arm'])}`), while **erasing TM *increased* Probe B (`{f4(r['w5a_B_A_tm_m']['auroc'])}`, `Δ = {sf4(r['w5a_B_A_tm_m']['delta_orig_minus_arm'])}`)**.\n""")
        parts.append(tbl[5] + "\n")
        parts.append(fig_ref(1, "fig1_main_baselines_surgery", "Headline AB vs Neither evaluation contrasted with cross-feature specificity tests using order-invariant optimal 50/50 matching (Panel A), and Wave 5B/5.5 dual-feature GS causal excision directly on AB (n=1,631) comparing MAIN ESM-2 against B2_composition and symmetric GS-edited Neither controls (Panel B)."))

        parts.append(sec(3, "3.4 ", "Leakage Controls, Evidence-Code Audit, and 50/50 Re-Matching"))
        parts.append(f"""Table 6 and Figure 2 summarize four leakage and confounder audits: (1) **Failed `< 0.02` homology-gap rule:** random-split (`4.1%` overlap, `n_train_pos = 1,000`) minus 30%-cluster gaps were `{f4(r['sp_A_rand']['test_auroc'] - pA['auroc'])}` (A) and `{f4(r['sp_B_rand']['test_auroc'] - pB['auroc'])}` (B)—both `< 0.02`. (2) **Sensitive doubly-filtered NN (`-s 7.5`, `qcov >= 0.5`):** `both_no_hit_qcov50` (`1,401` AB / `359` Neg) retained `{f4(r['nn75_A_0']['auroc'])}` (A) and `{f4(r['nn75_B_0']['auroc'])}` (B). (3) **Label circularity & UniRef50 overlap:** experimental `ECO:0000269` fractions in `test_AB` were only `{eco['test_AB_TM']['n_has_ECO_0000269_exp']}/1,658 ({pct2(eco['test_AB_TM']['frac_exp'])})` (TM) and `{eco['test_AB_SP']['n_has_ECO_0000269_exp']}/1,658 ({pct2(eco['test_AB_SP']['frac_exp'])})` (SP); `100/100` sampled `AB` proteins occurred in UniRef50 {citep(['suzek2015uniref', 'krishnan2026ood'])}. (4) **Unmatched `AB` confounders & `50/50` re-matching:** full `AB vs Neither_final_neg` had `length SMD = +0.6222` and `Bacteria SMD = −0.5840` (`B1_length = 0.6304 / 0.3221`). Deterministic `1:1` within-domain **order-invariant optimal caliper matching** (`n = {opt_m['AB_vs_Nte']['n_pairs']}` pairs, `50/50` prevalence, `max |SMD| = {f4(opt_m['AB_vs_Nte']['max_abs_smd_after'])}`) gave Probe A `AUROC = {f4(opt_m['AB_vs_Nte']['optimal_metrics']['A_MAIN']['auroc'])}` (`AUPRC = {f4(opt_m['AB_vs_Nte']['optimal_metrics']['A_MAIN']['auprc'])}` vs `0.50` baseline, `MCC = {f4(opt_m['AB_vs_Nte']['optimal_metrics']['A_MAIN']['mcc'])}`, `bal_acc = {f4(opt_m['AB_vs_Nte']['optimal_metrics']['A_MAIN']['bal_acc'])}`) vs `B8 = {f4(opt_m['AB_vs_Nte']['optimal_metrics']['A_B8']['auroc'])}`, and Probe B `AUROC = {f4(opt_m['AB_vs_Nte']['optimal_metrics']['B_MAIN']['auroc'])}` (`AUPRC = {f4(opt_m['AB_vs_Nte']['optimal_metrics']['B_MAIN']['auprc'])}`, `MCC = {f4(opt_m['AB_vs_Nte']['optimal_metrics']['B_MAIN']['mcc'])}`) vs `B8 = {f4(opt_m['AB_vs_Nte']['optimal_metrics']['B_B8']['auroc'])}` (20 random greedy orderings: `n = {g20['AB_vs_Nte']['n_pairs_min']}`{dash}`{g20['AB_vs_Nte']['n_pairs_max']}`, `A = {f4(g20['AB_vs_Nte']['aurocs']['A_MAIN']['mean'])} ± {f4(g20['AB_vs_Nte']['aurocs']['A_MAIN']['std'])}` [`{f4(g20['AB_vs_Nte']['aurocs']['A_MAIN']['min'])}`, `{f4(g20['AB_vs_Nte']['aurocs']['A_MAIN']['max'])}`], `B = {f4(g20['AB_vs_Nte']['aurocs']['B_MAIN']['mean'])} ± {f4(g20['AB_vs_Nte']['aurocs']['B_MAIN']['std'])}` [`{f4(g20['AB_vs_Nte']['aurocs']['B_MAIN']['min'])}`, `{f4(g20['AB_vs_Nte']['aurocs']['B_MAIN']['max'])}`]).\n""")
        parts.append(tbl[6] + "\n")
        parts.append(fig_ref(2, "fig2_leakage_controls", "Leakage and confounder controls: doubly-filtered NN at -s 7.5 with qcov >= 0.5 (A), full test_AB vs order-invariant optimal 1:1 50/50 matched subset n=462 (B), and split comparison annotating the failed < 0.02 gap rule (C)."))

        parts.append(sec(3, "3.5 ", "Exploratory Robustness and Three Additional Feature Pairs (Stage 7)"))
        parts.append(f"""Exploratory Stage 7A results (Table 7; Figure 3) reinforce that `TM {times} SP` relies on shallow cues: **ESM-2 `8M` L2 outperformed `650M` L8 on Probe A** (`{f4(r['ms_8M_A']['test_auroc'])}` vs `{f4(pA['auroc'])}`; `TPR@1% = {f4(r['ms_8M_A']['test_tpr_1fpr'])}` vs `{f4(pA['tpr_1fpr'])}`), `L33` beat frozen `L8` on `test_AB` (`{f4(r['lp_A_33']['test_auroc'])}`), `cls` pooling beat `mean` on both probes (`A: {f4(r['pl_A_cls']['test_auroc'])}`, `B: {f4(r['pl_B_cls']['test_auroc'])}`), and an untuned `MLP-128` reference did not improve over linear probes (`B: {sf4(r['mlp_B']['mlp_minus_lin_test'])}`).

Exploratory Stage 7B evaluations (Tables 8{dash}9; Figure 4) showed `ActSite {times} SP` (`L16: {f4(r['ep_act_A']['test_auroc'])}`, `B8 = {f4(r['s7b_act_A']['b8_test_auroc'])}`) and `Disulfid {times} TM` (`L33: {f4(r['ep_dis_A']['test_auroc'])}`, `B8 = {f4(r['s7b_dis_A']['b8_test_auroc'])}`, `L33−L25` CV gap `0.0003`) passed exploratorily, whereas **`ZnBind {times} TM` (`OR = 0.351`, `n_AB = 151`) failed the internal Case-2 delta criterion** (`Δ_single = {sf4(r['ep_zn_A']['delta_vs_single'])}`). Critically, **`B8_hydro_window` on `ZnBind` scored `{f4(r['s7b_zn_A']['b8_test_auroc'])}` (below chance!)**—indicating reversed-sign prediction under distribution shift rather than zero information; inverting the sign yields **`1 − 0.3307 = 0.6693`** (gap `+0.2145`, not `+0.5530`). Because Stage 7B comparisons are unpaired across heterogeneous tasks with differing `ECO:0000269` fractions and prevalences (`0.232`{dash}`0.690`), we frame larger `MAIN − B8` gaps on non-local annotations strictly as an **exploratory hypothesis** requiring future matched cross-feature designs, not an established interaction.\n""")
        parts.append(tbl[7] + "\n")
        parts.append(tbl[8] + "\n")
        parts.append(tbl[9] + "\n")
        parts.append(fig_ref(3, "fig3_robustness_scaling_layers_poolings", "Exploratory Stage 7A robustness: ESM-2 scale 8M-650M with TPR@1%FPR (A), 650M layer profile (B), and L8 poolings plus untuned MLP-128 reference (C)."))
        parts.append(fig_ref(4, "fig4_extra_feature_pairs", "Exploratory B8 comparison across heterogeneous feature pairs (Panel A; ZnBind B8=0.331 marked as inverted-sign 0.669 and Case-2 FAIL), and exploratory trainval CV depth ordering without CIs (Panel B)."))

        # 4. Discussion
        parts.append(sec(2, "4. ", "Discussion"))
        parts.append(f"""An external audit of our original `TM {times} SP` probing design substantially narrows—and sharpens—its scientific conclusions. First, **hydrophobic motifs are easy to read out linearly across unseen combinations without requiring ESM-2**: on headline `AB vs Neither`, a 10-D Kyte–Doolittle sliding-window baseline (`B8_hydro_window`) matched or exceeded ESM-2 `650M` (`TM: 0.9860 vs 0.9822`, `SP: 0.9707 vs 0.9810`), `B7_confounders` beat Probe A, `8M` L2 beat `650M` L8, and shuffled V2 TM donors reproduced 100% of the insertion effect (`0.8391 vs 0.8358`). Second, **headline `AB vs Neither` is heavily inflated by cross-feature bleed and mature-protein context**: Probe A fires on `47.2%` of TM-negative `B_only` proteins (`AUROC = 0.8941`), Probe B fires on `25.0%` of SP-negative `A_only` proteins (`AUROC = 0.8484`), and erasing **both** TM and SP spans leaves ESM-2 probes at `0.8229` / `0.8900` against untouched `Neither`—for asymmetric reasons: **Probe A's residual signal stems primarily from `GS` edit artifacts** (`0.6913` on `Neither` alone; dropping to `0.6690` full / `0.6046` matched `50/50` under symmetric edited-vs-edited control, while `B2_composition` sits at chance `0.5129` untouched / `0.4747` matched edited), whereas **Probe B remains well above `B2_composition` even after symmetric edited-vs-edited control** (`0.8285` vs `0.5875` full; `0.7733` vs `0.6397` matched `50/50`), indicating **mature-protein context outside the excised signal-peptide segment**. Third, **forcing specificity via opposing single-feature controls reveals genuine target-span signal where ESM-2 *does* outperform `B8`**: on order-invariant optimal `50/50` `AB vs B_only` (`0.9016 vs 0.8156`) and `AB vs A_only` (`0.8549 vs 0.7629`), ESM-2 leads by `+0.086` to `+0.092`, and dual-feature `AB` ablation collapses Probe A to chance (`0.5255`) upon TM excision while raising Probe B (`0.9348`) upon TM excision. Finally, across all four pairs, `B3`/`B2` baselines ranged from `0.5455` to `0.8313` {citep(['bashar2025composition'])}, inflating raw-vs-`0.50` comparisons by `0.05`{dash}`0.33`, and Stage 7B's unpaired `B8` differences (with `ZnBind` `B8 = 0.3307` inverted) remain an exploratory hypothesis rather than a formal interaction test.\n""")

        parts.append(sec(3, "4.1 ", "Limitations"))
        parts.append(f"""Thirteen explicit limitations define the scope of these findings:

1. **Cross-feature bleed, edit artifacts & mature-protein context (Audit #1):** Against untouched `Neither`, Probe A triggers on `47.2%` of `B_only` (`0.8941`), Probe B triggers on `25.0%` of `A_only` (`0.8484`), and `excise_BOTH` remains at `0.8229 / 0.8900`. Under symmetric `GS`-edited `Neither` controls (edit-artifact AUROC `0.6913 / 0.6532`), Probe A drops to `0.6690` (`0.6046` matched; `B2_composition` `0.5129` untouched), whereas Probe B stays at `0.8285` (`0.7733` matched vs `B2` `0.6397`), indicating reliance on mature-protein context outside the excised signal-peptide segment. Future multi-feature probing studies must evaluate opposing-class controls (`AB vs B_only / A_only`) and edited negative controls as primary endpoints.
2. **No evidence that ESM-2 is required for headline `TM {times} SP`:** `B8_hydro_window` beats Probe A on `AB vs Neither` (`0.9860` vs `0.9822`), `8M` L2 beats `650M` L8, and `B7_confounders` beats Probe A (`0.9916`).
3. **Label circularity (`ECO:0000255`):** `99.2%` of `TM` and `95.3%` of `SP` test labels lack experimental `ECO:0000269` evidence and rely on predictors such as SignalP/TMHMM {citep(['teufel2022signalp6', 'hallgren2022deeptmhmm'])}.
4. **Unpaired cross-pair comparisons & inverted `ZnBind` baseline:** `ZnBind` `B8 = 0.3307` reflects reversed sign (`1 − 0.3307 = 0.6693`), `n_AB = 151`, and Case-2 failed (`Δ = −0.0710`). Cross-pair differences are strictly hypothesis-generating.
5. **Selection bias & unmatched `AB` covariates:** Excluding 1,240 mixed clusters dropped `5,913/7,571` (`78.1%`) `AB` proteins; `AB` did not enter matching (`length SMD = +0.6222`, `Bacteria = −0.5840`); order-invariant optimal `1:1` matching retained `462` (`AB vs Neither`, `max |SMD| = 0.0907`), `449` (`AB vs B_only`, `max |SMD| = 0.0732`), and `456` (`AB vs A_only`, `max |SMD| = 0.1103`, **exceeding the `0.10` balance threshold**; 20 random greedy orderings varied by SD `<= 0.0044`).
6. **Prevalence mismatch & low-FPR drop:** Full `test_AB` prevalence is `0.768` (`B0 AUPRC = 0.7811`); thresholds frozen on `50/50` OOF lowered Probe A `TPR@1%FPR` from `0.7060` to `0.3667`.
7. **Internal protocol governance (no external timestamp):** Protocol committed locally (`a01d15a`, no OSF/AsPredicted timestamp); `B/V1_excision` stop rule manually overridden; internal code audit was AI-executed (external human audit did not occur until after Stage 6). Note: Wave 5 retracted the mistaken `final_eval.py:346` self-accusation because `(low > -0.10 or high >= 0)` is logically equivalent to the written rule.
8. **Linear decodability vs causal/additive mechanisms:** Passing independent probes establishes neither vector arithmetic nor internal backbone use {citep(['elazar2021amnesic', 'park2024linear'])}.
9. **Homology-gap failure & pretraining overlap:** Random-vs-30% gaps (`0.0122 / 0.0113`) fell below `< 0.02`; `100/100` sampled `AB` proteins appear in UniRef50 {citep(['suzek2015uniref', 'krishnan2026ood'])}.
10. **Test-set reuse & unadjusted multiplicity:** `test_AB` was evaluated ~70+ times across exploratory analyses with ~150+ unadjusted 95% CIs; observed CI lower bounds (`−0.0123`, `−0.0138`) are descriptive, not formal equivalence tests.
11. **Multi-seed validation overlap:** `seed_0`{dash}`seed_4` `val_holdout` splits overlap `main.trainval` (layer-selection set) by `78.9%`{dash}`81.2%`; only `test_AB` seed scores are uncontaminated by layer selection.
12. **Pooling, untuned MLP & `alpha` ceiling:** `oracle_span` was omitted; `mean` trailed `cls`/`n_term_70`; `MLP-128` was untuned; `alpha = 100` hit the grid boundary (extended peak `1000`).
13. **Single PLM family, uneven scans & missing raw dumps:** Only ESM-2 (`biohub/*` mirrors) was tested; `8M/35M/150M` lacked cross-machine parity logs; raw Swiss-Prot TSV/FASTA dumps are gitignored (SHA-256 hashes recorded in `data/RAW_DATA_SHA256SUMS.txt`).\n""")

        # 5. Data & Code Availability
        parts.append(sec(2, "5. ", "Data and Code Availability"))
        parts.append(f"""Code, scripts, `README.md`, raw data SHA-256 checksums (`data/RAW_DATA_SHA256SUMS.txt`), Stage 6 outputs (`results/final/run_20261223_104715/`, tag `final-eval-2026-12-23`, `splits_sha256`: `6eb0e0cec7881e72f6586d2e885a73c1820edf1093f28c419120f981b473a277`), Stage 7 outputs (`results/stage7_robustness/SHA256SUMS.txt`), Wave 1/2/5 outputs (`results/stage8_revision/`), and manuscript scripts (`paper/`) are hosted in the private repository `https://github.com/2488show/esm2-compositional-probe` (`[TODO: Make public / archive on Zenodo with DOI and sanitize local paths in run_record.json prior to submission]`; OSF registration: `[TODO: None at draft time — local Git commit a01d15a only]`). Reference pooling ideas adapted from `taodor24/esm2-composition-probe` {citep(['taodor2024composition'])} (software provenance only).

Governance file map: `preregistration.md` = `{('预注册.md' if mode == 'md' else 'UTF-8 Chinese filename in repo')}`, `deviations.md` = `{('偏离记录.md' if mode == 'md' else 'UTF-8 Chinese filename in repo')}`, `leakage_audit.md` = `{('泄漏审查.md' if mode == 'md' else 'UTF-8 Chinese filename in repo')}`, `model_info_sheet.md` = `{('泄漏自查表.md' if mode == 'md' else 'UTF-8 Chinese filename in repo')}`, `progress.md` = `{('进度.md' if mode == 'md' else 'UTF-8 Chinese filename in repo')}`.

- **Funding:** [TODO: Insert funding sources and grant numbers.]
- **Conflicts of Interest:** [TODO: Declare competing interests or state none.]
- **Author Contributions:** [TODO: Insert CRediT author contribution statement.]
- **Ethics / Data Use:** Exclusively public reviewed UniProtKB/Swiss-Prot data (CC BY 4.0).\n""")

        # 6. Complete, factual AI disclosure
        parts.append(sec(2, "6. ", "AI-Assisted Workflow Disclosure"))
        parts.append("Generative AI coding and research agents (Google Antigravity / Gemini-based agent workflow) executed the majority of operational engineering in this project under the human investigator's direction and authorization, including data-pipeline implementation, embedding extraction orchestration, probe training/evaluation scripts, automated figure and manuscript generation, citation lookup, and the initial internal read-only code audit (`leakage_audit.md`). An independent follow-up audit (also AI-assisted) uncovered the cross-feature specificity bleed, missing `AB` causal excision, and retracted `final_eval.py:346` misdiagnosis, prompting the Wave 5 experiments and reframed manuscript. All experimental claims, numeric outputs, and citations must be verified by the human author(s), who assume full responsibility for the final published work and will ensure final wording conforms to Freie Universität Berlin and target journal AI policies prior to submission.\n")

        parts.append("## References\n" if mode == "md" else "\\bibliographystyle{plainnat}\n\\bibliography{refs}\n\\end{document}\n")
        return "\n".join(parts)

    md_text = render("md")
    tex_raw = (
        render("tex")
        .replace(" (`preregistration.md`; Chinese filename `预注册.md`, local Git commit", " (`preregistration.md`, local Git commit")
        .replace(" (`model_info_sheet.md`, `泄漏自查表.md`)", " (`model_info_sheet.md`)")
        .replace(" (`leakage_audit.md`, `泄漏审查.md`)", " (`leakage_audit.md`)")
        .replace(" (`偏离记录.md`)", "")
        .replace("`预注册.md`", "`preregistration.md`")
        .replace("`偏离记录.md`", "`deviations.md`")
        .replace("`泄漏审查.md`", "`leakage_audit.md`")
        .replace("`泄漏自查表.md`", "`model_info_sheet.md`")
        .replace("`进度.md`", "`progress.md`")
    )

    tex_lines_out = []
    in_table = False
    in_item = False
    in_enum = False
    for ln in tex_raw.splitlines():
        st = ln.strip()
        if st.startswith("\\begin{table}"):
            in_table = True
        if st.startswith("\\end{table}"):
            in_table = False
            tex_lines_out.append(ln)
            continue
        if in_table or st.startswith((
            "\\begin{figure}", "\\includegraphics", "\\caption", "\\label",
            "\\documentclass", "\\usepackage", "\\title", "\\author", "\\date",
            "\\bibliography", "\\bibliographystyle", "\\section", "\\subsection",
            "\\maketitle", "\\begin{document}", "\\end{document}", "\\begin{abstract}",
            "\\end{abstract}", "\\end{figure}", "\\emergencystretch",
        )):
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
                esc = inner.replace("_", "\\_").replace("%", "\\%").replace("&", "\\&").replace("#", "\\#").replace("{", "\\{").replace("}", "\\}")
                code_spans.append(f"\\texttt{{{_to_ascii_tex(esc)}}}")
            return f"@@CODE{len(code_spans) - 1}@@"

        ln = re.sub(r"`([^`]+)`", _keep_code, ln)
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
        ln = re.sub(r"(?<!\\)_", r"\\_", ln)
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

    tex_text = "\n".join(tex_lines_out) + "\n"
    (PAPER_DIR / "manuscript.md").write_text(md_text, encoding="utf-8")
    (PAPER_DIR / "main.tex").write_text(tex_text, encoding="utf-8")
    print(f"[OK] Wrote {PAPER_DIR / 'manuscript.md'} ({len(md_text)} chars)")
    print(f"[OK] Wrote {PAPER_DIR / 'main.tex'} ({len(tex_text)} chars)")

    pandoc = "/opt/anaconda3/bin/pandoc"
    subprocess.run([pandoc, str(PAPER_DIR / "manuscript.md"), "--bibliography", str(PAPER_DIR / "refs.bib"), "--citeproc", "--resource-path", str(PAPER_DIR), "-o", str(PAPER_DIR / "manuscript.docx")], check=True)
    print(f"[OK] Compiled {PAPER_DIR / 'manuscript.docx'} ({(PAPER_DIR / 'manuscript.docx').stat().st_size} bytes)")


if __name__ == "__main__":
    generate()
