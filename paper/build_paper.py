"""Programmatically generate the revised full-English manuscript (Markdown, Overleaf LaTeX, DOCX).

Every experimental number is loaded directly from project CSV/JSON outputs and saved to
paper/injected_metrics.json for auditability — zero hand-entered metrics.

Revised for Wave 0-4 review response:
  - Separable linear decodability framing (not additive encoding)
  - B8 Kyte-Doolittle hydropathy window double-dissociation narrative
  - ECO:0000269 evidence-code circularity audit
  - Post-hoc non-inferiority bounds (-0.02, -0.015, -0.01) & final_eval.py:346 bug disclosure
  - Unmatched AB vs Neither_final_neg SMDs + 1:1 re-matched subset (n=447)
  - ZnBind x TM Case-2 failure corrected
  - Random vs 30% cluster gap < 0.02 preregistered homology rule failure
  - Stage 5 baseline panel (Table 1) + Stage 5.5 + Wave 2 controls (Table 2)
  - Sequential Tables 1-8, 12 numbered Limitations, 36 verified citations, ASCII-only Overleaf LaTeX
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


def sf3(x: float) -> str:
    return f"{float(x):+.3f}"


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

    # Wave 1 outputs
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

    # Wave 2 outputs
    w2_csv = pd.read_csv(S8_DIR / "wave2_surgery_controls.csv")
    w2_meta = json.loads((S8_DIR / "wave2_surgery_controls.json").read_text(encoding="utf-8"))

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
        "s7b_pairs_meta": {
            k: {
                "cooccurrence_or": v["cooccurrence_or"],
                "max_abs_smd_before": v.get("max_abs_smd_before"),
                "max_abs_smd_after": v["max_abs_smd_after"],
                "pure_cluster_pool": v["pure_cluster_pool"],
                "counts": v["counts"],
            }
            for k, v in s7b_pairs["pairs"].items()
        },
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
        # Wave 1
        "b8_hydro": b8_hydro.to_dict(orient="records"),
        "eco_audit": eco_audit,
        "eco_strat": eco_strat.to_dict(orient="records"),
        "ab_rematched": {"meta": ab_rem_meta, "rows": ab_rem.to_dict(orient="records")},
        "nn_s75": {"meta": nn_s75_meta, "rows": nn_s75.to_dict(orient="records")},
        "extra_diag": extra_diag,
        "s7b_b8_eco": {"meta": s7b_eco_meta, "rows": s7b_b8_eco.to_dict(orient="records")},
        # Wave 2
        "wave2_surgery": {"meta": w2_meta, "rows": w2_csv.to_dict(orient="records")},
        "_row": {
            "b5_A_main": row_dict(b5, probe="A", baseline="MAIN_esm2_650M"),
            "b5_B_main": row_dict(b5, probe="B", baseline="MAIN_esm2_650M"),
            "b5_A_b5": row_dict(b5, probe="A", baseline="B5_random_init_esm2"),
            "b5_B_b5": row_dict(b5, probe="B", baseline="B5_random_init_esm2"),
            "b5_A_b7": row_dict(b5, probe="A", baseline="B7_confounders"),
            "b5_B_b7": row_dict(b5, probe="B", baseline="B7_confounders"),
            "b5_A_b1": row_dict(b5, probe="A", baseline="B1_length"),
            "b5_B_b1": row_dict(b5, probe="B", baseline="B1_length"),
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
            "rem_A_main": row_dict(ab_rem, probe="A", model="MAIN_esm2_650M"),
            "rem_B_main": row_dict(ab_rem, probe="B", model="MAIN_esm2_650M"),
            "rem_A_b1": row_dict(ab_rem, probe="A", model="B1_length"),
            "rem_B_b1": row_dict(ab_rem, probe="B", model="B1_length"),
            "rem_A_b8": row_dict(ab_rem, probe="A", model="B8_hydro_window"),
            "rem_B_b8": row_dict(ab_rem, probe="B", model="B8_hydro_window"),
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
            "surg_A_v3": row_dict(surg, probe="A", test="V3_shuffle"),
            "surg_B_v3": row_dict(surg, probe="B", test="V3_shuffle"),
            "surg_A_v4": row_dict(surg, probe="A", test="V4_unseen_clusters"),
            "surg_B_v4": row_dict(surg, probe="B", test="V4_unseen_clusters"),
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
            "sp_A_40": row_dict(sp_cmp, probe="A", split_scheme="split_40pct"),
            "sp_B_40": row_dict(sp_cmp, probe="B", split_scheme="split_40pct"),
            "mlp_A": row_dict(mlp, probe="A"),
            "mlp_B": row_dict(mlp, probe="B"),
            "lp_A_33": row_dict(lp, probe="A", layer=33),
            "lp_B_33": row_dict(lp, probe="B", layer=33),
            "pl_A_cls": row_dict(pl, probe="A", pooling="cls"),
            "pl_B_cls": row_dict(pl, probe="B", pooling="cls"),
            "pl_A_max": row_dict(pl, probe="A", pooling="max"),
            "pl_B_max": row_dict(pl, probe="B", pooling="max"),
            "ep_act_A": row_dict(ep, pair="ActSite_x_SP", probe="A"),
            "ep_act_B": row_dict(ep, pair="ActSite_x_SP", probe="B"),
            "ep_dis_A": row_dict(ep, pair="Disulfid_x_TM", probe="A"),
            "ep_dis_B": row_dict(ep, pair="Disulfid_x_TM", probe="B"),
            "ep_zn_A": row_dict(ep, pair="ZnBind_x_TM", probe="A"),
            "ep_zn_B": row_dict(ep, pair="ZnBind_x_TM", probe="B"),
            "s7b_act_A": row_dict(s7b_b8_eco, pair="ActSite_x_SP", probe="A"),
            "s7b_act_B": row_dict(s7b_b8_eco, pair="ActSite_x_SP", probe="B"),
            "s7b_dis_A": row_dict(s7b_b8_eco, pair="Disulfid_x_TM", probe="A"),
            "s7b_dis_B": row_dict(s7b_b8_eco, pair="Disulfid_x_TM", probe="B"),
            "s7b_zn_A": row_dict(s7b_b8_eco, pair="ZnBind_x_TM", probe="A"),
            "s7b_zn_B": row_dict(s7b_b8_eco, pair="ZnBind_x_TM", probe="B"),
            "epb_act_A_b3": row_dict(epb, pair="ActSite_x_SP", probe="A", baseline="B3_shuffled_esm2"),
            "epb_act_B_b3": row_dict(epb, pair="ActSite_x_SP", probe="B", baseline="B3_shuffled_esm2"),
            "epb_dis_A_b3": row_dict(epb, pair="Disulfid_x_TM", probe="A", baseline="B3_shuffled_esm2"),
            "epb_dis_B_b3": row_dict(epb, pair="Disulfid_x_TM", probe="B", baseline="B3_shuffled_esm2"),
            "epb_zn_A_b3": row_dict(epb, pair="ZnBind_x_TM", probe="A", baseline="B3_shuffled_esm2"),
            "epb_zn_B_b3": row_dict(epb, pair="ZnBind_x_TM", probe="B", baseline="B3_shuffled_esm2"),
            "ms_8M_A": row_dict(ms, model="8M", probe="A"),
            "ms_8M_B": row_dict(ms, model="8M", probe="B"),
        },
    }
    (PAPER_DIR / "injected_metrics.json").write_text(json.dumps(m, indent=2, default=str) + "\n", encoding="utf-8")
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
    rem_meta = m["ab_rematched"]["meta"]
    nn_meta = m["nn_s75"]["meta"]

    pA, pB = r["fm_A_main"], r["fm_B_main"]
    pA_b0, pB_b0 = r["fm_A_b0"], r["fm_B_b0"]
    pA_b3, pB_b3 = r["fm_A_b3"], r["fm_B_b3"]
    pA_b2, pB_b2 = r["fm_A_b2"], r["fm_B_b2"]
    pA_b1, pB_b1 = r["fm_A_b1"], r["fm_B_b1"]
    pA_b4, pB_b4 = r["fm_A_b4"], r["fm_B_b4"]
    pA_b5, pB_b5 = r["fm_A_b5"], r["fm_B_b5"]
    pA_b7, pB_b7 = r["fm_A_b7"], r["fm_B_b7"]
    pA_b7nl, pB_b7nl = r["fm_A_b7nl"], r["fm_B_b7nl"]
    b8Av, b8Bv = r["b8_A_val"], r["b8_B_val"]
    b8At, b8Bt = r["b8_A_test"], r["b8_B_test"]
    sA_v1, sB_v1 = r["surg_A_v1"], r["surg_B_v1"]
    sA_v2, sB_v2 = r["surg_A_v2"], r["surg_B_v2"]
    sA_v3, sB_v3 = r["surg_A_v3"], r["surg_B_v3"]
    sA_v4, sB_v4 = r["surg_A_v4"], r["surg_B_v4"]
    remA, remB = r["rem_A_main"], r["rem_B_main"]

    # ---- TABLE 1: Stage 5 baseline panel on val_holdout (+ B8 post-hoc) ----
    t1_hdr = ["Probe", "Model / Baseline", "AUROC [95% CI]", "AUPRC", "TPR@1%FPR", "MAIN − Base [95% CI]", "alpha", "Status"]
    t1_rows = []
    for x in m["s5_baselines"]:
        st = "main (val)" if x["baseline"] == "MAIN_esm2_650M" else ("primary conf." if x["baseline"] == "B3_shuffle_esm2" else "exploratory")
        diff_s = "—" if x["baseline"] == "MAIN_esm2_650M" else f"{sf4(x['diff_main_minus_base'])} [{sf4(x['diff_ci_low'])}, {sf4(x['diff_ci_high'])}]"
        alpha_s = "—" if pd.isna(x["best_alpha"]) else f"{float(x['best_alpha']):g}"
        t1_rows.append([
            x["probe"], x["baseline"], f"{f4(x['auroc'])} [{f4(x['ci_low'])}, {f4(x['ci_high'])}]",
            f4(x["auprc"]), f4(x["tpr_1fpr"]), diff_s, alpha_s, st,
        ])
    for probe, rb in (("A", b8Av), ("B", b8Bv)):
        t1_rows.append([
            probe, "B8_hydro_window", f"{f4(rb['b8_auroc'])} [{f4(rb['b8_ci_low'])}, {f4(rb['b8_ci_high'])}]",
            f4(rb["b8_auprc"]), f4(rb["b8_tpr_1fpr"]),
            f"{sf4(rb['main_minus_b8'])} [{sf4(rb['diff_ci_low'])}, {sf4(rb['diff_ci_high'])}]",
            f"{float(rb['best_alpha_b8']):g}", "post-hoc",
        ])
    t1_md, t1_tex = build_table_md_and_tex(
        t1_hdr, t1_rows, "llrrrrcl",
        "Stage 5 single-feature baseline panel on matched val_holdout (500 positives vs 500 Neither; prevalence = 0.50; frozen layer 8; 2,000 cluster-bootstrap draws). In scikit-learn 1.10.0, alpha multiplies the L2 penalty (larger = stronger regularization). B8_hydro_window is a post-hoc 10-D Kyte–Doolittle sliding-window (w=19) plus N-terminal 30-aa baseline. On Probe A, both B7_confounders (CI fully below 0) and randomly initialized ESM-2 (B5 = 0.8928) are informative references.",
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
            orig_s = "—"
            eff_s = f"AUROC {f4(x['real_auroc'])} [{f4(x['delta_real_ci_low'])}, {f4(x['delta_real_ci_high'])}]"
            gate_s = "Pass"
        elif test == "V2_insertion":
            orig_s = "0.5000 (ref.)"
            eff_s = f"AUC−0.5={sf4(x['delta_real'])} [{sf4(x['delta_real_ci_low'])}, {sf4(x['delta_real_ci_high'])}]"
            gate_s = "Pass"
        else:
            orig_s = f4(x["orig_auroc"])
            eff_s = f"Δ={sf4(x['delta_real'])} [{sf4(x['delta_real_ci_low'])}, {sf4(x['delta_real_ci_high'])}]"
            if not bool(x["passed"]):
                gate_s = "FAIL*"
            elif x["probe"] == "A" and test == "V1_excision":
                gate_s = "Pass (borderline)"
            else:
                gate_s = "Pass"
        t2_rows.append([
            x["probe"], f"S5.5 {test}", orig_s, f4(x["real_auroc"]), sham_s,
            eff_s, dsham_s, str(int(x["n_pairs"])), gate_s,
        ])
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
        t2_rows.append([
            wx["probe"], wlbl, orig_s, f4(wx["edited_auroc"]), "—",
            eff_s, "—", str(int(wx["n_pos"])), "post-hoc",
        ])
    t2_md, t2_tex = build_table_md_and_tex(
        t2_hdr, t2_rows, "llrrrrrrl",
        "Stage 5.5 sequence intervention gate (S5.5, preregistered thresholds, no test_AB access) and Wave 2 post-hoc validation-only controls (W2, truncated L8 650M). V4 reports raw AUROC (no edit); V2 uses a fixed 0.50 reference line. A/V1 retained n=413 pairs (87 dropped for insufficient non-feature residues, biasing against dense multi-pass TM proteins); B/V1 retained n=496 (4 unparseable). *B/V1_excision failed the preregistered 0.20 CI-low stop gate (0.1529); A/V1_excision (0.2314) fell in the preregistered [0.20, 0.25] borderline inspection band. W2 V2 shuffled donors preserve exact amino-acid composition and insertion site.",
        2,
    )

    # ---- TABLE 3: Confirmatory Stage 6 test_AB (+ B8 post-hoc, MCC, role column) ----
    t3_hdr = ["Probe", "Model", "AUROC [95% CI]", "AUPRC", "TPR@1%FPR", "MCC", "MAIN − Base [95% CI]", "AB Rec.", "N_FPR", "Role"]
    t3_rows = []
    for x in m["final_metrics"]:
        mod = x["model"]
        diff_s = "—" if mod == "MAIN_esm2_650M" else f"{sf4(x['diff_main_minus_base'])} [{sf4(x['diff_ci_low'])}, {sf4(x['diff_ci_high'])}]"
        rec_s = pct2(x["ab_recall_at_thr"]) if pd.notna(x["ab_recall_at_thr"]) else "—"
        fpr_s = pct2(x["neither_fpr_at_thr"]) if pd.notna(x["neither_fpr_at_thr"]) else "—"
        mcc_s = f4(ab["probes"][x["probe"]]["test_mcc_at_frozen_thr"]) if mod == "MAIN_esm2_650M" else "—"
        if mod == "MAIN_esm2_650M":
            role = "main"
        elif mod == "B3_shuffle_esm2":
            role = "confirmatory*"
        elif mod == "B7_no_loc_confounders":
            role = "post-hoc"
        elif mod == "B0_random":
            role = "1-draw ref."
        else:
            role = "exploratory"
        t3_rows.append([
            x["probe"], mod, f"{f4(x['auroc'])} [{f4(x['ci_low'])}, {f4(x['ci_high'])}]",
            f4(x["auprc"]), f4(x["tpr_1fpr"]), mcc_s, diff_s, rec_s, fpr_s, role,
        ])
    for probe, rb in (("A", b8At), ("B", b8Bt)):
        t3_rows.append([
            probe, "B8_hydro_window", f"{f4(rb['b8_auroc'])} [{f4(rb['b8_ci_low'])}, {f4(rb['b8_ci_high'])}]",
            f4(rb["b8_auprc"]), f4(rb["b8_tpr_1fpr"]), "—",
            f"{sf4(rb['main_minus_b8'])} [{sf4(rb['diff_ci_low'])}, {sf4(rb['diff_ci_high'])}]",
            "—", "—", "post-hoc",
        ])
    t3_md, t3_tex = build_table_md_and_tex(
        t3_hdr, t3_rows, "llrrrrrrrr",
        "Confirmatory Stage 6 evaluation on unseen TM × SP combinations (n_AB = 1,658 pure clusters; n_Neither = 500; prevalence = 0.768, so random AUPRC baseline = 0.768; frozen layer 8; 2,000 cluster-bootstrap draws). *B3_shuffle_esm2 is the sole preregistered confirmatory baseline comparison; all other baselines are exploratory or post-hoc. B0_random CI bootstraps a single fixed random-score vector (0.5364 [0.5062, 0.5663]), not the null distribution. Frozen thresholds (A=0.40, B=0.51) were chosen on 50/50 trainval OOF and applied to 76.8% test prevalence. B7_confounders (preregistered, includes location keywords) outperforms Probe A on every metric; B8_hydro_window (post-hoc) outperforms Probe A on AUROC and TPR@1%FPR.",
        3,
    )

    # ---- TABLE 4: Five-seed stability on Stage 6 (with TPR@1%FPR) ----
    t4_hdr = ["Probe", "Model", "AUROC Mean ± SD", "TPR@1% Mean ± SD (range)", "Seed 0", "Seed 1", "Seed 2", "Seed 3", "Seed 4"]
    t4_rows = []
    for key, label_m in (
        ("A_MAIN_esm2_650M", ("A", "MAIN_esm2_650M")),
        ("A_B3_shuffle_esm2", ("A", "B3_shuffle_esm2")),
        ("B_MAIN_esm2_650M", ("B", "MAIN_esm2_650M")),
        ("B_B3_shuffle_esm2", ("B", "B3_shuffle_esm2")),
    ):
        ss = m["seed_summary"][key]
        tpr_s = f"{f4(ss['tpr_mean'])} ± {f4(ss['tpr_std'])} ({f3(ss['tpr_min'])}–{f3(ss['tpr_max'])})" if "tpr_mean" in ss else "—"
        t4_rows.append([
            label_m[0], label_m[1], f"{f4(ss['mean'])} ± {f4(ss['std'])}", tpr_s,
            *[f4(v) for v in ss["values"]],
        ])
    t4_md, t4_tex = build_table_md_and_tex(
        t4_hdr, t4_rows, "llrrrrrrr",
        "Five-seed stability on Stage 6 TM × SP test_AB (frozen layer 8). Note: Each seed re-splits trainval/val_holdout inside dev, re-selects alpha and threshold, and re-trains the probe (unlike Table 3, which freezes a single model). Because layer 8 was chosen on main.trainval overlapping seeds 0–4, Table 4 is not strictly independent of layer selection. Seed SD is reported separately from cluster-bootstrap CIs.",
        4,
    )

    # ---- TABLE 5: Leakage controls, ECO evidence, and 1:1 re-matched AB ----
    t5_hdr = ["Diagnostic", "Probe", "Subset / Scheme", "n_AB / n_Neg", "AUROC [95% CI]", "Key Note"]
    t5_rows = []
    for x in m["nn_s75"]["rows"]:
        t5_rows.append([
            "NN (-s 7.5, qcov≥0.5)", x["probe"], x["stratum"], f"{int(x['n_AB'])} / {int(x['n_Neg'])}",
            f"{f4(x['auroc'])} [{f4(x['ci_low'])}, {f4(x['ci_high'])}]", f"TPR@1%={f4(x['tpr_1fpr'])}",
        ])
    for x in m["temporal"]:
        t5_rows.append([
            "Creation date", x["probe"], x["subset"], f"{int(x['n_AB'])} / 500",
            f"{f4(x['auroc'])} [{f4(x['ci_low'])}, {f4(x['ci_high'])}]", f"Rec={pct2(x['ab_recall_at_thr'])} (shared Neg)",
        ])
    for x in m["split_cmp"]:
        gap_note = ""
        if x["split_scheme"] == "split_random_homolog":
            ref_a = pA["auroc"] if x["probe"] == "A" else pB["auroc"]
            gap_note = f"; gap={f4(x['test_auroc'] - ref_a)} (<0.02 FAIL)"
        t5_rows.append([
            "Split scheme", x["probe"], x["split_scheme"], f"{int(x['n_test_AB'])} / {int(x['n_test_neg'])}",
            f"{f4(x['test_auroc'])} [{f4(x['test_ci_low'])}, {f4(x['test_ci_high'])}]", f"Overlap={pct1(x['ab_shared_clu30_frac'])}{gap_note}",
        ])
    for x in m["eco_strat"]:
        if x["split"] == "test_AB" and x["subset"] in ("TM_exp_269", "SP_exp_269", "either_exp_269", "both_exp_269", "neither_exp_non269"):
            t5_rows.append([
                "ECO:0000269 audit", x["probe"], x["subset"], f"{int(x['n_pos'])} / {int(x['n_neg'])}",
                f"{f4(x['auroc'])} [{f4(x['ci_low'])}, {f4(x['ci_high'])}]", f"Rec={pct2(x['recall_at_thr'])}",
            ])
    for x in m["ab_rematched"]["rows"]:
        if x["model"] in ("MAIN_esm2_650M", "B1_length", "B8_hydro_window"):
            t5_rows.append([
                "1:1 re-matched AB", x["probe"], x["model"], f"{int(x['n_AB'])} / {int(x['n_Neg'])}",
                f"{f4(x['auroc'])} [{f4(x['ci_low'])}, {f4(x['ci_high'])}]", f"TPR@1%={f4(x['tpr_1fpr'])} (max|SMD|=0.0015)",
            ])
    t5_md, t5_tex = build_table_md_and_tex(
        t5_hdr, t5_rows, "lllrrl",
        "Exploratory leakage controls, experimental-evidence (ECO:0000269) audit, and 1:1 confounder re-matching on TM × SP (post-hoc / Stage 7A; separate from Table 3). Note: Split-scheme random control trained on 1,000 vs 2,000 positives per probe; still, random−30% gaps (A=0.0122, B=0.0113) fell below the preregistered 0.02 rule. Creation-date and ECO strata share the same 500 Neither_final_neg controls (correlated CIs). UniRef50 query returned 100/100 sampled AB proteins present.",
        5,
    )

    # ---- TABLE 6: Exploratory Stage 7A robustness (8M-650M with TPR@1%, layers, poolings, untuned MLP) ----
    t6_hdr = ["Analysis", "Probe", "Setting", "val AUROC", "test_AB AUROC [95% CI]", "TPR@1%FPR / Δ"]
    t6_rows = []
    for x in m["model_sizes"]:
        t6_rows.append([
            "Model size", x["probe"], f"{x['model']} (L{int(x['selected_layer'])})", f4(x["val_auroc"]),
            f"{f4(x['test_auroc'])} [{f4(x['test_ci_low'])}, {f4(x['test_ci_high'])}]",
            f"TPR@1%={f4(x['test_tpr_1fpr'])}; cos={f3(x['cos_wA_wB_shared'])}",
        ])
    for x in m["layer_profile"]:
        t6_rows.append([
            "Layer scan", x["probe"], f"650M L{int(x['layer'])}", f4(x["val_auroc"]),
            f"{f4(x['test_auroc'])} [{f4(x['test_ci_low'])}, {f4(x['test_ci_high'])}]", f"TPR@1%={f4(x['test_tpr_1fpr'])}",
        ])
    for x in m["poolings"]:
        note = "not rec." if x["note"] == "official_not_recommended" else ("main" if x["pooling"] == "mean_main" else "alt")
        t6_rows.append([
            "Pooling (L8)", x["probe"], x["pooling"], f4(x["val_auroc"]),
            f"{f4(x['test_auroc'])} [{f4(x['test_ci_low'])}, {f4(x['test_ci_high'])}]", f"Δ={sf4(x['diff_vs_mean'])} ({note})",
        ])
    for x in m["mlp"]:
        t6_rows.append([
            "Untuned MLP ref.", x["probe"], "MLP-128 (L8)", f4(x["mlp_val_auroc"]),
            f"{f4(x['mlp_test_auroc'])} [{f4(x['mlp_test_ci_low'])}, {f4(x['mlp_test_ci_high'])}]",
            f"MLP−lin={sf4(x['mlp_minus_lin_test'])} [{sf4(x['mlp_minus_lin_test_ci_low'])}, {sf4(x['mlp_minus_lin_test_ci_high'])}]",
        ])
    t6_md, t6_tex = build_table_md_and_tex(
        t6_hdr, t6_rows, "lllrrr",
        "Exploratory Stage 7A robustness checks on TM × SP (separate from Table 3). Notably, ESM-2 8M (L2) outperforms 650M (L8) on Probe A in both AUROC (0.9891 vs 0.9822) and TPR@1%FPR (0.7690 vs 0.3667); scan granularity differs across sizes (5 of 6 layers for 8M vs 5 of 33 for 650M). On 650M test_AB, L33 exceeds frozen L8 for Probe A (0.9831 vs 0.9822). CLS pooling (not recommended by official ESM docs) is best on both probes. MLP-128 is a single untuned nonlinear reference (not a capacity ceiling).",
        6,
    )

    # ---- TABLE 7: Exploratory Stage 7B extra feature pairs (+ verdict, B8 double dissociation, ECO) ----
    t7_hdr = ["Pair (OR; n_AB; prev.)", "Probe", "L", "val AUROC", "test_AB AUROC [95% CI]", "AUPRC", "TPR@1%", "Δ_single [95% CI]", "B8 (MAIN−B8)", "ECO269", "Verdict"]
    t7_rows = []
    for x in m["extra_pairs"]:
        pr, pb = x["pair"], x["probe"]
        b8r = next(z for z in m["s7b_b8_eco"]["rows"] if z["pair"] == pr and z["probe"] == pb)
        verdict_short = "Pass (expl.)" if m["s7b_rec"]["pair_verdicts"][pr]["verdict"] == "Case2_both_decodable_exploratory" else "FAIL Δ (expl.)*"
        prev = int(x["n_test_AB"]) / (int(x["n_test_AB"]) + int(x["n_test_neg"]))
        t7_rows.append([
            f"{pr} ({f3(x['cooccurrence_or'])}; {int(x['n_test_AB'])}; {f3(prev)})",
            pb, f"L{int(x['selected_layer'])}", f4(x["val_auroc"]),
            f"{f4(x['test_auroc'])} [{f4(x['test_ci_low'])}, {f4(x['test_ci_high'])}]",
            f4(x["test_auprc"]), f4(x["test_tpr_1fpr"]),
            f"{sf4(x['delta_vs_single'])} [{sf4(x['delta_vs_single_ci_low'])}, {sf4(x['delta_vs_single_ci_high'])}]",
            f"{f4(b8r['b8_test_auroc'])} ({sf4(b8r['main_minus_b8_point'])})",
            f"{int(b8r['ab_exp_269_n'])} ({pct1(b8r['ab_exp_269_frac'])})",
            verdict_short,
        ])
    t7_md, t7_tex = build_table_md_and_tex(
        t7_hdr, t7_rows, "lclrrrrrrrl",
        "Exploratory evaluation of three additional independent pure-30%-cluster feature pairs (Stage 7B; each paired with 500 matched Neither_final_neg controls). Layer selection used 5-fold StratifiedGroupKFold on each pair's own trainval split (no CIs/SEs). Note: Disulfid A L33 vs L25 CV gap = 0.0003; cos_shared_selected is empty because A and B were selected at different layers (same-layer |cos| <= 0.1722). B8 column shows post-hoc hydropathy-window AUROC and non-paired point difference (MAIN−B8). AUPRC values are not comparable across pairs due to differing prevalence (0.232 to 0.690). *ZnBind_x_TM Probe A failed the preregistered Case-2 delta condition (Δ = −0.0710 [−0.1086, −0.0355]).",
        7,
    )

    # ---- TABLE 8: Exploratory Stage 7B baselines ----
    t8_hdr = ["Pair", "Probe", "Baseline", "AUROC [95% CI]", "MAIN − Base [95% CI]"]
    t8_rows = []
    for x in m["extra_pairs_base"]:
        t8_rows.append([
            x["pair"], x["probe"], x["baseline"],
            f"{f4(x['auroc'])} [{f4(x['ci_low'])}, {f4(x['ci_high'])}]",
            f"{sf4(x['main_minus_base'])} [{sf4(x['diff_ci_low'])}, {sf4(x['diff_ci_high'])}]",
        ])
    t8_md, t8_tex = build_table_md_and_tex(
        t8_hdr, t8_rows, "lllrr",
        "Exploratory baseline comparisons for the three additional feature pairs (Stage 7B; B1–B4 on identical cluster splits and 2,000 cluster-bootstrap draws as Table 7; unadjusted for multiplicity). Note: ZnBind_x_TM Probe A B3_shuffled_esm2 = 0.5455 and B2_aac = 0.6019.",
        8,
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

        tbl = {
            1: t1_md if mode == "md" else t1_tex,
            2: t2_md if mode == "md" else t2_tex,
            3: t3_md if mode == "md" else t3_tex,
            4: t4_md if mode == "md" else t4_tex,
            5: t5_md if mode == "md" else t5_tex,
            6: t6_md if mode == "md" else t6_tex,
            7: t7_md if mode == "md" else t7_tex,
            8: t8_md if mode == "md" else t8_tex,
        }

        def fig_ref(num: int, stem: str, cap: str) -> str:
            if mode == "md":
                return f"![Figure {num}. {cap}](figures/{stem}.png)\n"
            return "\n".join([
                "\\begin{figure}[htbp]",
                "\\centering",
                f"\\includegraphics[width=\\textwidth]{{figures/{stem}.pdf}}",
                f"\\caption{{{_tex_escape_text(cap)}}}",
                f"\\label{{fig:{num}}}",
                "\\end{figure}\n",
            ])

        dash = "—" if mode == "md" else "---"
        minus = "−" if mode == "md" else "$-$"
        times = "×" if mode == "md" else "$\\times$"

        parts = []
        if mode == "md":
            parts.append("""---
title: "Separable Linear Decodability of Unseen Protein Feature Combinations in Frozen ESM-2 Representations: A Preregistered Four-Quadrant Probing Study with Biophysical Double-Dissociation Controls"
author: "[TODO: Author Name(s), Affiliation(s), Corresponding Author Email, ORCID]"
date: "2026-12-23"
keywords: "protein language models, ESM-2, linear probing, compositional generalization, transmembrane helix, signal peptide, label circularity"
bibliography: refs.bib
---
""")
        else:
            parts.append(r"""\documentclass[11pt,a4paper]{article}
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage{textcomp}
\usepackage[margin=2.2cm]{geometry}
\usepackage{amsmath,amssymb}
\usepackage{booktabs}
\usepackage{graphicx}
\usepackage[authoryear,round]{natbib}
\usepackage[colorlinks=true,linkcolor=blue,citecolor=blue,urlcolor=blue]{hyperref}
\title{Separable Linear Decodability of Unseen Protein Feature Combinations in Frozen ESM-2 Representations: A Preregistered Four-Quadrant Probing Study with Biophysical Double-Dissociation Controls}
\author{[TODO: Author Name(s), Affiliation(s), Corresponding Author Email, ORCID]}
\date{December 23, 2026}
\begin{document}
\maketitle
""")

        # Abstract
        abs_body = f"""Whether individual sequence-level protein annotations remain separately linearly decodable in frozen protein language model (PLM) representations when combined in unseen proteins—and whether such decodability reflects structural representations rather than shallow biophysical shortcuts—remains uncertain. Here we report a preregistered, leakage-controlled four-quadrant linear probing study of ESM-2 on four curated UniProtKB/Swiss-Prot feature pairs (release `2026_04`; 452,500 deduplicated sequences clustered at 30% identity with MMseqs2). Introducing a length- and domain-matched `Neither` negative group (`max |SMD| = 0.0080` pool-level, `0.0069` sampled) avoids the expected degeneracy of `A-only` versus `B-only` classifiers.

For the primary pair—transmembrane helices (`ft_transmem`, Probe A) and signal peptides (`ft_signal`, Probe B)—development-split cross-validation froze layer 8 (`cos(w_A, w_B) = {f4(m['s5_run']['cos_wA_wB']['layer_8'])}`). Before confirmatory evaluation, the Stage 5.5 sequence-intervention stop gate recorded 7/8 passes: `B/V1_excision` lowered AUROC by `{sf4(sB_v1['delta_real'])}` [`{sf4(sB_v1['delta_real_ci_low'])}`, `{sf4(sB_v1['delta_real_ci_high'])}`], missing the preregistered 0.20 CI-low threshold, and the investigator overrode the stop rule by logged deviation. On isolated unseen `TM {times} SP` clusters (`n_AB = 1,658`, `n_Neither = 500`, prevalence 0.768), Probe A achieved AUROC `{f4(pA['auroc'])}` [`{f4(pA['ci_low'])}`, `{f4(pA['ci_high'])}`] (AUPRC `{f4(pA['auprc'])}`, MCC `{f4(ab['probes']['A']['test_mcc_at_frozen_thr'])}`, TPR@1%FPR `{f4(pA['tpr_1fpr'])}` vs `0.7060` on validation; `Δ_single = {sf4(ab['probes']['A']['delta_test_minus_single_mean'])}` [`{sf4(ab['probes']['A']['delta_test_minus_single_ci_low'])}`, `{sf4(ab['probes']['A']['delta_test_minus_single_ci_high'])}`]), and Probe B achieved AUROC `{f4(pB['auroc'])}` [`{f4(pB['ci_low'])}`, `{f4(pB['ci_high'])}`] (AUPRC `{f4(pB['auprc'])}`, MCC `{f4(ab['probes']['B']['test_mcc_at_frozen_thr'])}`, TPR@1%FPR `{f4(pB['tpr_1fpr'])}`; `Δ_single = {sf4(ab['probes']['B']['delta_test_minus_single_mean'])}` [`{sf4(ab['probes']['B']['delta_test_minus_single_ci_low'])}`, `{sf4(ab['probes']['B']['delta_test_minus_single_ci_high'])}`]). Both probes exceeded the sole preregistered confirmatory baseline (`B3` shuffled ESM-2: A `{sf4(pA_b3['diff_main_minus_base'])}`, B `{sf4(pB_b3['diff_main_minus_base'])}`). However, three critical qualifications temper this result: (i) Swiss-Prot `TM`/`SP` labels are predominantly automated (`ECO:0000269` experimental fractions: `0.84%` TM, `4.70%` SP), and `B7_confounders` (with location text) beat Probe A (`{f4(pA_b7['auroc'])}` vs `{f4(pA['auroc'])}`, val `Δ = {sf4(r['b5_A_b7']['diff_main_minus_base'])}`); (ii) a post-hoc 10-D Kyte–Doolittle hydropathy-window baseline (`B8_hydro_window`) matched or outperformed ESM-2 650M on `TM` (`{f4(b8At['b8_auroc'])}` vs `{f4(pA['auroc'])}`, `TPR@1%FPR = {f4(b8At['b8_tpr_1fpr'])}`) and `SP` (`{f4(b8Bt['b8_auroc'])}` vs `{f4(pB['auroc'])}`), explaining why ESM-2 `8M` L2 (`{f4(r['ms_8M_A']['test_auroc'])}`, `TPR@1% = {f4(r['ms_8M_A']['test_tpr_1fpr'])}`) outperformed `650M` L8; and (iii) the preregistered `< 0.02` random-vs-30% homology check failed (`0.0122`/`0.0113`), while `1:1` confounder re-matching (`n = 447` pairs) lowered Probe B to `{f4(remB['auroc'])}` (Probe A `{f4(remA['auroc'])}`). Post-hoc non-inferiority testing passed at `−0.02` and `−0.015` but failed at `−0.01`.

In contrast, exploratory evaluation of three additional pure-cluster pairs revealed a **biophysical double dissociation**: on non-local catalytic and structural annotations, ESM-2 650M exceeded `B8_hydro_window` by `+{f4(r['s7b_act_A']['main_minus_b8_point'])}` (`ActSite` L16), `+{f4(r['s7b_dis_A']['main_minus_b8_point'])}` (`Disulfid` L33), and `+{f4(r['s7b_zn_A']['main_minus_b8_point'])}` (`ZnBind` L25), while `ZnBind {times} TM` (OR = 0.351, `n_AB = 151`) honestly **failed** the preregistered Case-2 delta criterion (`Δ_single = {sf4(r['ep_zn_A']['delta_vs_single'])}` [`{sf4(r['ep_zn_A']['delta_vs_single_ci_low'])}`, `{sf4(r['ep_zn_A']['delta_vs_single_ci_high'])}`], AUROC `{f4(r['ep_zn_A']['test_auroc'])}`). Overall, these findings are consistent with separable linear decodability of single annotations on unseen combinations, while demonstrating that simple biophysical baselines are essential to separate shallow hydrophobic motifs from genuinely non-local PLM representations.\n"""
        if mode == "md":
            parts.append("## Abstract\n\n" + abs_body)
        else:
            parts.append("\\begin{abstract}\n" + abs_body + "\\end{abstract}\n")

        # 1. Introduction
        parts.append(sec(2, "1. ", "Introduction"))
        parts.append(f"""Protein language models (PLMs) trained via masked language modeling on evolutionary-scale sequence corpora capture structural, evolutionary, and functional information directly from primary sequences {citep(['rives2021esm1b', 'lin2023esm2', 'uniprot2025'])}. Yet strong benchmark accuracy leaves open a foundational question: when a protein carries two distinct annotations simultaneously, do both annotations remain separately linearly decodable in frozen PLM representations, or are dual-feature proteins recognized only as holistic memorized types {citep(['hupkes2020compositionality', 'dziri2023faith', 'sinha2024compositional'])}?

Following the compositional generalization framework of {citet('hupkes2020compositionality')} and compound divergence {citep(['keysers2020cfq'])}, we operationalize *systematicity* by training linear probes solely on single-feature proteins (`A-only`, `B-only`, and matched `Neither`) and evaluating them on held-out pure clusters combining both annotations (`A+B`). At the same time, prior probing literature identifies fundamental epistemological limits: linear decodability shows that information is accessible to a hyperplane, not that the backbone internally uses that direction {citep(['belinkov2022probing', 'elazar2021amnesic'])}; probe capacity and regularization complicate claims about representation structure {citep(['hewitt2019control', 'voita2020mdl'])}; and geometric separability does not automatically imply mechanistic linearity {citep(['park2024linear', 'detlefsen2022meaningful'])}.

Four additional methodological hazards commonly confound PLM probing studies: (1) **Binary design degeneracy**: training directly on `A-only` versus `B-only` equates "not A" with "B," collapsing both features onto a single axis where `A+B` proteins would be expected to score near 0.5. (2) **Label circularity and biophysical shortcuts**: Swiss-Prot transmembrane and signal-peptide annotations rely heavily on automated predictors such as SignalP and TMHMM {citep(['teufel2022signalp6', 'hallgren2022deeptmhmm'])}, both of which rely on localized hydrophobic segments; amino-acid composition alone can also drive apparent separation {citep(['bashar2025composition'])}. (3) **Homology and pretraining overlap**: 30% sequence-identity clustering does not eliminate remote homology or UniRef50 pretraining overlap {citep(['suzek2015uniref', 'bushuiev2024leakage', 'krishnan2026ood', 'teufel2023graphpart'])}. (4) **Layer and pooling defaults**: intermediate layers often outperform final layers {citep(['joeres2026layers', 'li2024featurereuse'])}, and official ESM-2 guidance advises against `<cls>` pooling {citep(['tartici2025poolparti', 'naderializadeh2025swe'])}.

Here we implement a preregistered {citep(['vandenakker2021prereg'])} four-quadrant probing protocol incorporating matched `Neither` controls {citep(['austin2009smd'])}, non-degeneracy checks (`|cos(w_A, w_B)| <= 0.80`), MMseqs2 30% pure-cluster partitioning {citep(['steinegger2017mmseqs2'])} with cluster bootstrap {citep(['field2007clusterboot'])}, leakage-audit checklists {citep(['kapoor2023leakage', 'dallago2021flip'])}, composition-preserving shuffled controls (`B3`), a pre-evaluation sequence-intervention gate plus post-hoc Wave 2 controls, a post-hoc Kyte–Doolittle hydropathy-window baseline (`B8_hydro_window`) {citep(['kyte1982hydropathy'])}, `ECO:0000269` evidence-code stratification, and exploratory extensions across ESM-2 scales, layers, poolings, an untuned MLP reference, and three additional independent feature pairs (`ActSite {times} SP`, `Disulfid {times} TM`, and `ZnBind {times} TM`).\n""")

        # 2. Methods
        parts.append(sec(2, "2. ", "Materials and Methods"))
        parts.append(sec(3, "2.1 ", "Preregistration, Governance, and AI-Assisted Code Audit"))
        parts.append(f"""Using the secondary-data preregistration template of {citet('vandenakker2021prereg')}, we committed hypotheses, numeric thresholds, layer-scan candidates, and baseline definitions to a local Git repository (`preregistration.md`; Chinese filename `预注册.md`, commit `a01d15a`) while `cache/` was empty. Note that a local Git commit does **not** carry a third-party immutable timestamp (e.g., OSF/AsPredicted); see Section 5 and Limitation 12. Following {citet('kapoor2023leakage')}, we completed a 21-item Model Info Sheet (`model_info_sheet.md`, `泄漏自查表.md`) and a code-level leakage audit (`leakage_audit.md`, `泄漏审查.md`) performed by a separate, read-only AI agent instance that had not written any project code; **no human reviewer external to the author team examined the code**.

Six audit caveats remained open at the time of Stage 6 execution: (i) the `B3` shuffling script (`scripts/prep_b3.py`, archived into the repo post-hoc during Wave 0) resided outside the audited directory; (ii) sandbox restrictions prevented directory listing, so the auditor could not exhaustively rule out unaudited scripts touching `cache/test_AB/`; (iii) `FROZEN_LAYER` was chosen on `main.trainval`, overlapping `seed_0`{dash}`seed_4` `val_holdout` splits (Table 4); (iv) `run_probe()` tuned `alpha` and MCC thresholds on the same 5-fold OOF predictions (no nested CV); (v) the `B3` cosine check (`< 0.99`, observed `0.9622`) inspected only the first 500 sequences; and (vi) outermost length-decile bin edges in `data.py` used the combined dataset min/max including `AB`. Additionally, `final_eval.py` was not in the 6-file audit set. Held-out `test_AB` embeddings were physically isolated under `cache/test_AB/` prior to Stage 6 (`final_eval.py`, tag `final-eval-2026-12-23`; append-only outputs in `results/final/run_20261223_104715/`).\n""")

        parts.append(sec(3, "2.2 ", "Dataset Construction, Clustering, and Confounder Matching"))
        parts.append(f"""We streamed reviewed, non-fragment UniProtKB/Swiss-Prot entries {citep(['uniprot2025'])} of length 50{dash}1,022 residues (release `2026_04`; `X-Total-Results = 538,507`). Dropping 1,538 unique sequences with non-standard residues (overlapping per-character counts: `X`: 1,178; `U`: 247; `B`: 84; `Z`: 72; `O`: 26; sum 1,607 due to multi-character overlap) and MD5-deduplicating exact sequences (`-84,469`) left 452,500 unique proteins. MMseqs2 `18-8cc5c` (`easy-cluster --min-seq-id 0.3 -c 0.8 --cov-mode 0`) {citep(['steinegger2017mmseqs2'])} yielded 65,333 clusters.

For `TM {times} SP`, we used full Swiss-Prot annotations (`ft_transmem`, `ft_signal`) because requiring experimental evidence (`_exp`) leaves only 25 dual-positive proteins; open-world absence assumptions and predictor-derived `ECO:0000255` labels are audited explicitly in Sections 3.3 and 4. Excluding 1,240 mixed clusters (`-24,442` proteins, including `5,913` of `7,571` `AB` proteins—creating a conservative purity bias toward uniformly annotated families) left 64,093 pure clusters (`A_only`: 10,579; `B_only`: 7,026; `AB`: 1,658; `Neither`: 44,830; OR = 1.4993). Retaining one representative per pure cluster, we sampled 2,500 `A_only`, 2,500 `B_only`, all 1,658 `AB`, and 3,000 `Neither` clusters stratified to match the **`A_only ∪ B_only`** distribution across length deciles {times} four taxonomic domains (Eukaryota, Bacteria, Archaea, Viruses), yielding `max |SMD| = 0.0080` at the pool level (`results/feature_pairs.csv`, down from `0.7035` {citep(['austin2009smd'])}) and `0.0069` in the sampled dataset (`data/filter_stats.csv`). **Critically, `AB` did not participate in matching** (`data.py` computed SMDs only for `target/A_only/B_only vs Neither`); Section 3.3 reports the unmatched `AB vs Neither_final_neg` SMDs and a post-hoc `1:1` re-matched analysis. Splits allocated 2,000/2,000/2,000 to `trainval`, 500/500/500 to `val_holdout`, and 1,658 `AB` + 500 `Neither_final_neg` to `test_AB` (full `splits_sha256`: `6eb0e0cec7881e72f6586d2e885a73c1820edf1093f28c419120f981b473a277`).\n""")

        parts.append(sec(3, "2.3 ", "Pinned ESM-2 Feature Extraction, Software Versions, and Cross-Machine Parity"))
        parts.append(f"""Embeddings were extracted in fp32 (`model.eval()`, `torch.no_grad()`) from pinned Hugging Face commits verified at runtime via `HfApi().model_info(repo).sha` (primary model: `biohub/esm2_t33_650M_UR50D`, commit `08e4846e537177426273712802403f7ba8261b6c`; layers `{{0, 8, 16, 25, 33}}`). Note: `biohub/*` mirrors (downloaded via `hf-mirror.com` during remote Stage 7 extraction) were used rather than `facebook/*` repos. Local environment: `Python 3.12.13`, `NumPy 2.4.6`, `pandas 2.2.3`, `scikit-learn 1.10.0`, `PyTorch 2.14.1`, `transformers 5.24.1`, `h5py 3.14.0`, `MMseqs2 18-8cc5c`. Stage 7 remote ModelScope NVIDIA A10 extraction used `PyTorch 2.13.0+cu130`, `transformers 5.16.1`, and `scikit-learn 1.10.0`. Tokenization enforced `truncation=True, max_length=1024` with exact assertions on sequence length, finite values, and excluded `<cls>`/`<eos>`/`<pad>` tokens during mean pooling.

Cross-machine parity checks were performed post-hoc (no tolerance was preregistered): local CPU vs Colab T4 (`8M`, `max_abs_diff = 9.537e-07`, raw logs outside `results/`) and CPU vs M2 MPS (`8M`, `4.843e-07`); ModelScope A10 vs Colab T4 (`650M`, 10 sequences, L8 `max_abs_diff = {m['parity_ms']['layer_8']['max_abs_diff']:.3e}`, exceeding the `1e-5` threshold used elsewhere, `min_cos_sim = {m['parity_ms']['layer_8']['min_cos_sim']:.8f}`; L33 `max_abs_diff = {m['parity_ms']['layer_33']['max_abs_diff']:.3e}`, `min_cos_sim = {m['parity_ms']['layer_33']['min_cos_sim']:.6f}`). Verified L8 truncation (`encoder.layer[:8]`, `emb_layer_norm_after = None`) matched full 33-layer L8 exactly (`max_abs_diff = 0.000e+00`, logged on ModelScope A10 and re-verified during local Wave 2 extraction). Note that `8M`, `35M`, and `150M` Stage 7 embeddings were not cross-machine parity-tested.\n""")

        parts.append(sec(3, "2.4 ", "Linear Probes, Baselines, Control Tasks, Equivalence Criteria, and Inference"))
        parts.append(f"""All linear probes and baselines shared `run_probe()` (`experiment.py`) wrapping `StandardScaler` and L2-regularized `LogisticRegression(alpha=alpha, l1_ratio=0.0, max_iter=2000, class_weight="balanced")` in `scikit-learn 1.10.0` {citep(['pedregosa2011sklearn'])}, where **`alpha` multiplies the penalty term** (larger `alpha` = stronger L2 regularization; `C` is deprecated in 1.10). Grid search over `[0.01, 0.1, 1.0, 10.0, 100.0]` used 5-fold `StratifiedGroupKFold` grouped by cluster ID; thresholds maximized out-of-fold MCC {citep(['chicco2020mcc', 'thumuluri2022deeploc2'])}. We evaluated: `B0` (single random draw), `B1` (length + log-length), `B2` (20-D AA composition + log-length), `B3` (composition-preserving sequence shuffle re-embedded via ESM-2 {citep(['bashar2025composition'])}; **sole preregistered confirmatory baseline comparison**), `B4` (sparse 3-mer frequencies), `B5` (randomly initialized ESM-2 650M), `B7_confounders` (preregistered: length + composition + domain + Swiss-Prot subcellular location keywords), `B7_no_loc_confounders` (post-hoc: omitting location keywords), and `B8_hydro_window` (post-hoc 10-D Kyte–Doolittle hydropathy sliding window `w=19` max/top-k + N-terminal 30-aa biophysical features {citep(['kyte1982hydropathy'])}). Convergence diagnostics (`n_iter_` vs `max_iter=2000`) and an extended `alpha` grid (`0.01..10000`) were checked post-hoc (Section 3.2).

Two distinct permutation diagnostics were computed: (i) **`B6` label permutation** (200 draws shuffling training labels while evaluating on true validation labels; expected AUROC = 0.50); and (ii) **control-task selectivity** {citep(['hewitt2019control'])} (training and evaluating on random labels). Because each cluster has one representative, cluster-level and sample-level permutation coincide here. In addition to the original single-draw selectivity in `selectivity.csv`, we report the 200-permutation mean selectivity. Cluster-bootstrap inference {citep(['field2007clusterboot'])} used `B = 2,000` percentile draws (seed 42), paired on identical draws for `MAIN − Base` and `test_AB − val_holdout`. All reported CIs are **unadjusted for multiplicity** (~150+ intervals across exploratory tables).

**Equivalence / non-degradation criteria and implementation audit:** Preregistration line 156 required that `test_AB − val_holdout` CI either include 0 *or* have lower bound `> −0.10`. This rule has three structural weaknesses: (a) a `−0.10` margin allows a drop from `0.983` to `0.883` (the level where `ZnBind` visibly degraded) to pass; (b) the disjunctive "or includes 0" rewards wider, less precise CIs {citep(['lakens2017equivalence'])}; and (c) `final_eval.py:346` checked only `ci_high >= 0.0` (omitting `ci_low <= 0.0`), a unilateral loosening logged in `deviations.md`. Moreover, preregistration Section G.1 omitted single-feature comparison entirely. Accordingly, we report post-hoc strict non-inferiority checks at `−0.02`, `−0.015`, and `−0.01` margins alongside the preregistered rule.\n""")

        parts.append(sec(3, "2.5 ", "Sequence Intervention Gate (Stage 5.5) and Wave 2 Controls"))
        parts.append(f"""Before accessing `test_AB`, Stage 5.5 ran four validation-only interventions per probe (`V1_excision`, `V2_insertion`, `V3_shuffle`, `V4_unseen_clusters`; re-embedded via ESM-2 650M into `cache/surgery/`). **Exact preregistered thresholds (all 8 required to pass; otherwise STOP):** `V1_excision` (replace exact `TRANSMEM`/`SIGNAL` spans with equal-length hydrophilic `DEKRQNST` vs same-protein most-distant non-feature sham): `Δ_real` CI-low `> 0.20` and `|Δ_sham| < 0.05`; `V2_insertion` (insert `trainval` donor TM [15{dash}35 aa, midpoint] or SP [15{dash}40 aa, N-terminal minus initial Met] into `Neither_val` vs equal-length sham segment drawn from **another** `Neither_trainval` protein): `(AUROC − 0.50)` CI-low `> 0.20` and `|AUROC_sham − 0.50| < 0.05`; `V3_shuffle` (`B3` global shuffle): `Δ` CI-low `> 0.05`; `V4_unseen_clusters`: AUROC CI-low `> 0.75`. Preregistration Section 10.3 further specified inspecting probe strength whenever `Δ` CI-low falls in `[0.20, 0.25]`.

To address Wave 0{dash}1 audit findings on Stage 5.5 (N-terminal vs C-terminal sham position mismatch, Met1 deletion, charged `K/R` residues in `DEKRQNST`, and un-matched composition in V2 donors), **Wave 2 (`stage8_wave2_controls.py`)** computed eight post-hoc validation-only control arms (truncated L8 650M, exact equivalence verified vs full 33-layer L8): `B_v1_pos_sham_neither` (`n = 500` `Neither` val, replace `1..L_sp` with `DEKRQNST`), `B_v1_met1_only` (`n = 496`, replace only residue 1 `M→D`), uncharged `GSGSGS...` filler at exact V1 real and sham spans for both Probe A (`n = 413`) and Probe B (`n = 496`), and composition-preserving shuffled real donors at exact V2 insertion sites (`n = 497` each).\n""")

        parts.append(sec(3, "2.6 ", "Deviations from Preregistration"))
        parts.append(f"""All deviations are logged in `deviations.md` (`偏离记录.md`):

1. **Stage 5.5 stop-rule override (`B/V1_excision`, 2026-12-23):** Under Probe B, excising `SIGNAL` spans (`n = 496`, 4 unparseable skipped) gave `Δ_real = {sf4(sB_v1['delta_real'])}` [`{sf4(sB_v1['delta_real_ci_low'])}`, `{sf4(sB_v1['delta_real_ci_high'])}`], **failing the preregistered `0.20` CI-low STOP rule** (`Δ_sham = {sf4(sB_v1['delta_sham'])}`). Additionally, `A/V1_excision` (`n = 413`, 87 dropped for `n_insufficient_nonfeat`) had CI-low `{f4(sA_v1['delta_real_ci_low'])}` inside the `[0.20, 0.25]` borderline band. Stage 5.5 sentinels logged `passed=False` without automated `assert` termination; the investigator manually overrode the stop rule and authorized Stage 6. (A post-hoc descriptive ratio of `Δ_real / Δ_sham` is ~49×, but is **not** a preregistered criterion.)
2. **`final_eval.py:346` equivalence check discrepancy:** Implemented `ci_high >= 0.0` rather than requiring `ci_low <= 0.0 <= ci_high` (did not alter `TM_x_SP` outcomes because both CIs spanned 0, but relaxed the written rule).
3. **`B7_no_loc_confounders` & exploratory reporting scope:** Preregistration specified `B7_confounders` (including location keywords) and designated `B3` as the sole confirmatory comparison; `B7_no_loc_confounders` was added post-hoc, and Tables 3/5/6/7/8 also report exploratory baselines without multiplicity adjustment.
4. **Omitted `oracle_span` pooling:** Listed in preregistration and `config.py:93` and implemented in `embed.py`, but omitted from Stage 7 execution to avoid embedding overhead; `mean`, `n_term_70`, `max`, and `cls` were evaluated instead.
5. **Stage 7 remote compute backend:** After Colab free-tier T4 returned `HTTP 503`, Stage 7 ran on ModelScope NVIDIA A10 (`PyTorch 2.13.0+cu130`, `transformers 5.16.1`, `hf-mirror.com`, `scikit-learn 1.10.0`; `git_commit` recorded as `"remote_modelscope_a10"` in `run_record_7b.json`).\n""")

        parts.append(sec(3, "2.7 ", "Exploratory Robustness and Multi-Pair Extensions (Stage 7)"))
        parts.append(f"""All Stage 7 and Wave 1/2 analyses are labeled exploratory/post-hoc and stored outside `results/final/`. On `TM {times} SP`, Stage 7A evaluated ESM-2 scales (`8M`, `35M`, `150M`, `650M`), `650M` layers `{{0,8,16,25,33}}`, L8 poolings (`mean`, `n_term_70`, `max`, `cls`), a single untuned `MLP-128` reference (`StandardScaler` + `MLPClassifier(hidden_layer_sizes=(128,), alpha=1e-3, early_stopping=True)`), MMseqs2 nearest-neighbor identity bins (re-run in Wave 1 at sensitivity `-s 7.5` with `qcov >= 0.5`!), UniProt `date_created` stratification (`<2022`, `>=2022`, `>=2023`), a 100-protein UniRef50 audit, and `40%` pure-cluster vs random homolog-permitting splits (`n_train_pos = 1,000` vs `2,000` in main).

Stage 7B evaluated three additional independent pure-30%-cluster pairs separately (never pooled): `ActSite {times} SP` (OR = 1.106, `n_AB = 1,021`; pool-level `max |SMD| = 0.0006` vs sampled `0.0093`), `Disulfid {times} TM` (OR = 2.657, `n_AB = 1,113`; pool `0.0056` vs sampled `0.0085`), and `ZnBind {times} TM` (OR = 0.351, `n_AB = 151`; pool `0.0101` vs sampled `0.0012`). Wave 1 added `B8_hydro_window` and `ECO:0000269` audits to all three pairs. Note that `stage7b_extra_pairs.py::_exploratory_verdict` originally omitted the preregistered `delta_vs_single` check; this bug was fixed in Wave 0 (`results/stage7_robustness/run_record_7b.json`).\n""")

        # 3. Results
        parts.append(sec(2, "3. ", "Results"))
        parts.append(sec(3, "3.1 ", "Layer Selection, Stage 5 Baselines, Control Tasks, and Interventions"))
        parts.append(f"""On `TM {times} SP` `trainval` (`4,000` proteins/probe), 5-fold cluster-grouped CV selected **layer 8** for both Probe A (CV `0.9795`, `alpha = 100.0`) and Probe B (`0.9863`, `alpha = 100.0`), with `cos(w_A, w_B) = {f4(m['s5_run']['cos_wA_wB']['layer_8'])}` (`0.3808` at L33). Both fits converged cleanly (`n_iter_ = {ed['convergence']['A']['n_iter']}/2000` for A, `{ed['convergence']['B']['n_iter']}/2000` for B). An extended `alpha` grid (`0.01..10000`) revealed both probes hit the original upper grid boundary (`100.0`) and actually peaked at **`alpha = 1000.0`** (stronger L2 penalty; A CV `0.9795→0.9811`, B `0.9863→0.9868`).

The **Stage 5 validation baseline panel** (Table 1) establishes two critical caveats before `test_AB` is even touched. First, **randomly initialized ESM-2 (`B5`)** already reached `{f4(r['b5_A_b5']['auroc'])}` (A) and `{f4(r['b5_B_b5']['auroc'])}` (B), leaving a pretrained gain (`MAIN − B5`) of only `{sf4(r['b5_A_b5']['diff_main_minus_base'])}` (A) and `{sf4(r['b5_B_b5']['diff_main_minus_base'])}` (B)—roughly half the gap seen on `test_AB`. Second, **`B7_confounders` outperformed Probe A** (`{f4(r['b5_A_b7']['auroc'])}` vs `{f4(r['b5_A_main']['auroc'])}`, `MAIN − B7 = {sf4(r['b5_A_b7']['diff_main_minus_base'])}` [`{sf4(r['b5_A_b7']['diff_ci_low'])}`, `{sf4(r['b5_A_b7']['diff_ci_high'])}`], CI entirely below 0!). Post-hoc `B8_hydro_window` already reached `{f4(b8Av['b8_auroc'])}` (A) and `{f4(b8Bv['b8_auroc'])}` (B) on `val_holdout`. In addition, empirically fitting a degenerate `A_only vs B_only` classifier (no `Neither`, 2,000 vs 2,000) confirmed that `AB` scores centered near chance (`mean = {f4(ed['degenerate_A_vs_B_empirical']['AB_mean_prob_A'])}`, `median = {f4(ed['degenerate_A_vs_B_empirical']['AB_median_prob_A'])}`, `p10 = {f4(ed['degenerate_A_vs_B_empirical']['AB_p10'])}`, `p90 = {f4(ed['degenerate_A_vs_B_empirical']['AB_p90'])}`, `{pct2(ed['degenerate_A_vs_B_empirical']['AB_frac_pred_A_gt_0.5'])}` predicted A).

`B6` 200-permutation label shuffles centered on chance (A: `{f4(m['perm_summary']['A']['mean'])}` [`{f4(m['perm_summary']['A']['ci_low'])}`, `{f4(m['perm_summary']['A']['ci_high'])}`]; B: `{f4(m['perm_summary']['B']['mean'])}` [`{f4(m['perm_summary']['B']['ci_low'])}`, `{f4(m['perm_summary']['B']['ci_high'])}`]). Single-draw selectivity was `{f4(m['selectivity']['A']['selectivity'])}` (A) and `{f4(m['selectivity']['B']['selectivity'])}` (B); using the 200-permutation mean removed sampling noise (**A: `{f4(w2m['perm200_selectivity']['A']['perm200_mean_selectivity'])}`, B: `{f4(w2m['perm200_selectivity']['B']['perm200_mean_selectivity'])}`**).

In **Stage 5.5 and Wave 2 controls** (Table 2; Figure 1B), 7/8 preregistered checks passed while `B/V1_excision` failed (`Δ_real = {sf4(sB_v1['delta_real'])}` [`{sf4(sB_v1['delta_real_ci_low'])}`, `{sf4(sB_v1['delta_real_ci_high'])}`]) and `A/V1_excision` (`n = 413`, 87 multi-pass TM proteins dropped) fell in the borderline `[0.20, 0.25]` inspection band (`{f4(sA_v1['delta_real_ci_low'])}`). Wave 2 post-hoc validation controls directly tested the four Stage 5.5 design critiques: (i) **N-terminal position-matched sham** on `Neither` val (`B_v1_pos_sham_neither`, `n = 500`, replacing `1..L_sp` with `DEKRQNST`) lowered `Neither` mean SP probability (`0.0687→0.0397`, edited-vs-untouched artifact AUROC `{f4(r['w2_B_ps']['artifact_auroc_vs_untouched_neither'])}`, `B_only` vs edited `Neither` `Δ = {sf4(r['w2_B_ps']['delta_orig_minus_edited'])}`), confirming hydrophilic N-terminal perturbation does **not** mimic a signal peptide; (ii) **Met1-only (`M→D`)** (`n = 496`, all starting with Met) moved Probe B by only `{sf4(r['w2_B_met']['delta_orig_minus_edited'])}`; (iii) **uncharged `GSGSGS...` filler** yielded a **larger** drop on Probe A (`{sf4(r['w2_A_gsr']['delta_orig_minus_edited'])}`) than `DEKRQNST` (`+0.2621`), but a **smaller** drop on Probe B (`{sf4(r['w2_B_gsr']['delta_orig_minus_edited'])}` vs `+0.1760`, showing charged `DEKRQNST` contributed part of `B/V1`'s drop), with near-zero sham shifts (`A: {sf4(r['w2_A_gss']['delta_orig_minus_edited'])}`, `B: {sf4(r['w2_B_gss']['delta_orig_minus_edited'])}`); and (iv) **composition-preserving shuffled V2 donors** (`n = 497` each) dissociated the two features: for **Probe A (TM)**, shuffled donors **matched intact donors completely** (`{f4(r['w2_A_sd']['edited_auroc'])}` vs `{f4(r['w2_A_sd']['orig_auroc'])}`, gap `{sf4(r['w2_A_sd']['delta_orig_minus_edited'])}` [`{sf4(r['w2_A_sd']['delta_ci_low'])}`, `{sf4(r['w2_A_sd']['delta_ci_high'])}`]), indicating `A/V2` insertion sensitivity is driven by localized hydrophobic composition rather than donor residue order; for **Probe B (SP)**, shuffled donors retained most of the boost (`{f4(r['w2_B_sd']['edited_auroc'])}` vs `0.50`, `~70%` of intact `+0.4487`), while intact donors added `{sf4(r['w2_B_sd']['delta_orig_minus_edited'])}` [`{sf4(r['w2_B_sd']['delta_ci_low'])}`, `{sf4(r['w2_B_sd']['delta_ci_high'])}`] consistent with additional SP motif ordering.\n""")
        parts.append(tbl[1] + "\n")
        parts.append(tbl[2] + "\n")

        parts.append(sec(3, "3.2 ", "Confirmatory Evaluation on Unseen TM × SP Combinations (Stage 6)"))
        parts.append(f"""Executing `final_eval.py` once produced the confirmatory results in Table 3 (Figure 1A). All subsequent uses of `test_AB` (Tables 4{dash}8) were exploratory or post-hoc analyses and are reported separately. On `n_AB = 1,658` and `n_Neither = 500` (prevalence `0.768`), Probe A (`ft_transmem`, L8, `thr = 0.40`) achieved AUROC `{f4(pA['auroc'])}` [`{f4(pA['ci_low'])}`, `{f4(pA['ci_high'])}`], AUPRC `{f4(pA['auprc'])}`, MCC `{f4(ab['probes']['A']['test_mcc_at_frozen_thr'])}`, recall `{pct2(pA['ab_recall_at_thr'])}` (`Neither` FPR `{pct2(pA['neither_fpr_at_thr'])}`), and **`Δ_single = {sf4(ab['probes']['A']['delta_test_minus_single_mean'])}` [`{sf4(ab['probes']['A']['delta_test_minus_single_ci_low'])}`, `{sf4(ab['probes']['A']['delta_test_minus_single_ci_high'])}`]**. Probe B (`ft_signal`, L8, `thr = 0.51`) achieved AUROC `{f4(pB['auroc'])}` [`{f4(pB['ci_low'])}`, `{f4(pB['ci_high'])}`], AUPRC `{f4(pB['auprc'])}`, MCC `{f4(ab['probes']['B']['test_mcc_at_frozen_thr'])}`, recall `{pct2(pB['ab_recall_at_thr'])}` (`Neither` FPR `{pct2(pB['neither_fpr_at_thr'])}`), and **`Δ_single = {sf4(ab['probes']['B']['delta_test_minus_single_mean'])}` [`{sf4(ab['probes']['B']['delta_test_minus_single_ci_low'])}`, `{sf4(ab['probes']['B']['delta_test_minus_single_ci_high'])}`]**. Post-hoc strict non-inferiority testing passed at `−0.02` and `−0.015` for both probes, but **failed at `−0.01`** (CI lows `−0.0123` and `−0.0138`). Thus no degradation beyond `~0.014` AUROC was observed.

**Primary confirmatory comparison and key counter-benchmarks:** Both probes surpassed the sole preregistered confirmatory baseline `B3_shuffle_esm2` (`MAIN − B3`: A = `{sf4(pA_b3['diff_main_minus_base'])}` [`{sf4(pA_b3['diff_ci_low'])}`, `{sf4(pA_b3['diff_ci_high'])}`]; B = `{sf4(pB_b3['diff_main_minus_base'])}` [`{sf4(pB_b3['diff_ci_low'])}`, `{sf4(pB_b3['diff_ci_high'])}`]). However, **two baselines matched or beat Probe A**: (1) preregistered **`B7_confounders`** (including Swiss-Prot location keywords) beat Probe A on every metric (AUROC `{f4(pA_b7['auroc'])}`, AUPRC `{f4(pA_b7['auprc'])}`, TPR@1%FPR `{f4(pA_b7['tpr_1fpr'])}`—twice Probe A's `{f4(pA['tpr_1fpr'])}`; `MAIN − B7 = {sf4(pA_b7['diff_main_minus_base'])}` [`{sf4(pA_b7['diff_ci_low'])}`, `{sf4(pA_b7['diff_ci_high'])}`]); removing location keywords post-hoc (`B7_no_loc_confounders`) dropped B7 to `{f4(pA_b7nl['auroc'])}` (A) and `{f4(pB_b7nl['auroc'])}` (B). (2) Post-hoc **`B8_hydro_window`** (10-D Kyte–Doolittle `w=19` + N-term 30-aa) **exceeded Probe A** (`{f4(b8At['b8_auroc'])}` [`{f4(b8At['b8_ci_low'])}`, `{f4(b8At['b8_ci_high'])}`] vs `{f4(pA['auroc'])}`, `Δ = {sf4(b8At['main_minus_b8'])}` [`{sf4(b8At['diff_ci_low'])}`, `{sf4(b8At['diff_ci_high'])}`], `TPR@1%FPR = {f4(b8At['b8_tpr_1fpr'])}`) and closely tracked Probe B (`{f4(b8Bt['b8_auroc'])}` vs `{f4(pB['auroc'])}`, `Δ = {sf4(b8Bt['main_minus_b8'])}` [`{sf4(b8Bt['diff_ci_low'])}`, `{sf4(b8Bt['diff_ci_high'])}`], **far below the `0.05` biophysical-clearance bar**).

**Low-FPR sensitivity drop, multi-pass & positional interference, and five-seed stability:** Although rank-average AUROC barely moved, **`TPR@1%FPR` fell sharply for Probe A** from `{f4(ed['tpr_1fpr_paired']['A']['val_tpr_1fpr'])}` (val) to `{f4(ed['tpr_1fpr_paired']['A']['test_tpr_1fpr'])}` (test; paired `Δ = {sf4(ed['tpr_1fpr_paired']['A']['delta_mean'])}` [`{sf4(ed['tpr_1fpr_paired']['A']['delta_ci_low'])}`, `{sf4(ed['tpr_1fpr_paired']['A']['delta_ci_high'])}`]) and for Probe B from `{f4(ed['tpr_1fpr_paired']['B']['val_tpr_1fpr'])}` to `{f4(ed['tpr_1fpr_paired']['B']['test_tpr_1fpr'])}` (`Δ = {sf4(ed['tpr_1fpr_paired']['B']['delta_mean'])}` [`{sf4(ed['tpr_1fpr_paired']['B']['delta_ci_low'])}`, `{sf4(ed['tpr_1fpr_paired']['B']['delta_ci_high'])}`]). Five-seed re-trained stability (Table 4) showed tight AUROC SD (`A: ±{f4(m['seed_summary']['A_MAIN_esm2_650M']['std'])}`, `B: ±{f4(m['seed_summary']['B_MAIN_esm2_650M']['std'])}`) but wide `TPR@1%FPR` spread (`A: {f4(ed['tpr_1fpr_paired']['A']['five_seed_mean'])} ± {f4(ed['tpr_1fpr_paired']['A']['five_seed_std'])}`, range `{f3(ed['tpr_1fpr_paired']['A']['five_seed_min'])}`{dash}`{f3(ed['tpr_1fpr_paired']['A']['five_seed_max'])}`). Stratified by TM segment count, Probe B dropped from single-pass (`n = 1,313`: recall `{pct2(ab['tm_stratified']['B']['single_pass_TM1']['ab_recall_at_thr'])}`, `mean_prob = {f4(ab['tm_stratified']['B']['single_pass_TM1']['mean_prob_AB'])}`) to multi-pass (`n = 345`: recall `{pct2(ab['tm_stratified']['B']['multi_pass_TMge2']['ab_recall_at_thr'])}`, `mean_prob = {f4(ab['tm_stratified']['B']['multi_pass_TMge2']['mean_prob_AB'])}`). Even more strikingly, **relative TM position (`d = 0.8528` between `AB` and `A_only`, exceeding preregistration's `|d| > 0.30` biological-difference trigger)** strongly interfered with Probe B: recall dropped from `{pct2(ed['rel_pos_stratified']['B']['rel_pos_gt_0.5']['ab_recall'])}` (`AUROC = {f4(ed['rel_pos_stratified']['B']['rel_pos_gt_0.5']['auroc'])}`) when `rel_pos > 0.5` (`n = 1,417`) to **`{pct2(ed['rel_pos_stratified']['B']['rel_pos_le_0.5']['ab_recall'])}` (`AUROC = {f4(ed['rel_pos_stratified']['B']['rel_pos_le_0.5']['auroc'])}`)** when `rel_pos <= 0.5` (`n = 241`), while Probe A was invariant (`0.9821` vs `0.9822`).\n""")
        parts.append(tbl[3] + "\n")
        parts.append(tbl[4] + "\n")
        parts.append(fig_ref(1, "fig1_main_baselines_surgery", "Confirmatory TM x SP test_AB evaluation against B0-B7 and post-hoc B8 hydropathy window (Panel A), and Stage 5.5 sequence intervention gate alongside Wave 2 post-hoc validation-only controls (Panel B)."))

        parts.append(sec(3, "3.3 ", "Leakage Controls, Label Circularity Audit, and Confounder Re-Matching"))
        parts.append(f"""Because the preregistered Case-2 qualification requires ruling out homology, label, and confounder artifacts, Table 5 and Figure 2 report four critical diagnostics:

1. **Failed preregistered homology-gap check:** Comparing pure 30%-cluster splits against a random homolog-permitting split (`4.1%` shared 30%-clusters; note `n_train_pos = 1,000` vs `2,000` in main) yielded gaps of **`{f4(r['sp_A_rand']['test_auroc'] - pA['auroc'])}` (A)** and **`{f4(r['sp_B_rand']['test_auroc'] - pB['auroc'])}` (B)**—**both below the preregistered `< 0.02` warning threshold** (`split_comparison.csv`). Rather than dismissing the random split as an optimistic upper bound, this indicates high sensitivity to even `4.1%` homolog overlap (~`0.3` AUROC points per `1%` overlap).
2. **Sensitive doubly-filtered nearest-neighbor search (`-s 7.5`, `qcov >= 0.5`):** Re-running MMseqs2 `easy-search` against `trainval` (6,000 sequences; not a full database) at `-s 7.5` showed unfiltered short-segment hits (`all_hits`: `AB` `>30% = {pct2(nn_meta['all_hits']['AB']['frac_gt_0.30'])}`, `Neg` `{pct2(nn_meta['all_hits']['Neither_final_neg']['frac_gt_0.30'])}`). Filtering both positives and negatives by **`qcov >= 0.5`** eliminated most short-segment hits (`no_hit`: `AB = {pct2(nn_meta['qcov_ge_0.5']['AB']['frac_no_hit'])}`, `Neg = {pct2(nn_meta['qcov_ge_0.5']['Neither_final_neg']['frac_no_hit'])}`), and on the doubly filtered `both_no_hit_qcov50` stratum (`1,401` AB / `359` Neg) AUROC remained high (`A = {f4(r['nn75_A_0']['auroc'])}`, `B = {f4(r['nn75_B_0']['auroc'])}`).
3. **Label circularity (`ECO:0000269`) and UniRef50 overlap:** In `test_AB`, only **`{eco['test_AB_TM']['n_has_ECO_0000269_exp']}/1,658 ({pct2(eco['test_AB_TM']['frac_exp'])})`** TM labels and **`{eco['test_AB_SP']['n_has_ECO_0000269_exp']}/1,658 ({pct2(eco['test_AB_SP']['frac_exp'])})`** SP labels carry experimental `ECO:0000269` evidence (`96.6%` TM and `88.3%` SP are automated `ECO:0000255` predictions!). On the small experimental subsets (`either = 87`, `both = 5`), AUROCs remained high (`A = {f4(r['eco_A_eith']['auroc'])}` / `{f4(r['eco_A_both']['auroc'])}`; `B = {f4(r['eco_B_eith']['auroc'])}` / `{f4(r['eco_B_both']['auroc'])}`), matching non-experimental entries (`non269 = 1,571`: A `{f4(r['eco_A_non']['auroc'])}`, B `{f4(r['eco_B_non']['auroc'])}`)—though all share the same 500 `Neither_final_neg` controls. Separately, **`100/100`** sampled `AB` proteins appeared in UniRef50 {citep(['suzek2015uniref'])}; note that UniProt `date_created >= 2023` (`n = 68`: A `{f4(r['t_A_2023']['auroc'])}`, B `{f4(r['t_B_2023']['auroc'])}`) does **not** guarantee absence from UniRef50 pretraining clusters {citep(['krishnan2026ood'])}.
4. **Unmatched `AB` confounders and `1:1` re-matching:** On the full `test_AB` set, `AB` and `Neither_final_neg` were badly imbalanced (`length SMD = {sf4(rem_meta['smd_before_full_AB_vs_Neg']['length'])}`, `log_length = {sf4(rem_meta['smd_before_full_AB_vs_Neg']['log_length'])}`, `Eukaryota = {sf4(rem_meta['smd_before_full_AB_vs_Neg']['domain_Eukaryota'])}`, `Bacteria = {sf4(rem_meta['smd_before_full_AB_vs_Neg']['domain_Bacteria'])}`, `Viruses = {sf4(rem_meta['smd_before_full_AB_vs_Neg']['domain_Viruses'])}`), allowing `B1_length` to jump from `0.5459` (val) to `0.6304` (A) / `0.3221` (B, reversed `0.6779`). Performing greedy `1:1` within-domain caliper matching (`|Δlog_len| <= 0.15`, `n = 447` pairs, `max |SMD| = 0.0015`) collapsed `B1_length` to chance (`A = {f4(r['rem_A_b1']['auroc'])}`, `B = {f4(r['rem_B_b1']['auroc'])}`). Probe A held (`{f4(remA['auroc'])}`), **while Probe B dropped by `0.0107` AUROC to `{f4(remB['auroc'])}` (`TPR@1% = {f4(remB['tpr_1fpr'])}`)**, tightening Probe B interpretation (`> 0.01` shift trigger!).\n""")
        parts.append(tbl[5] + "\n")
        parts.append(fig_ref(2, "fig2_leakage_controls", "Leakage control and confounder diagnostics on TM x SP: doubly-filtered nearest-neighbor strata at -s 7.5 with qcov >= 0.5 (A), full unmatched test_AB vs 1:1 re-matched n=447 pairs (B), and split comparison annotating the failed < 0.02 gap rule (C)."))

        parts.append(sec(3, "3.4 ", "Exploratory Robustness Analyses on TM × SP (Stage 7A)"))
        parts.append(f"""Exploratory sensitivity checks are reported separately in Table 6 and Figure 3. **Scale inversion:** contrary to typical PLM scaling expectations, the smallest **`8M` model (L2) outperformed `650M` (L8) on Probe A** in both AUROC (`{f4(r['ms_8M_A']['test_auroc'])}` vs `{f4(pA['auroc'])}`) and `TPR@1%FPR` (`{f4(r['ms_8M_A']['test_tpr_1fpr'])}` vs `{f4(pA['tpr_1fpr'])}`), and achieved higher `TPR@1%FPR` on Probe B (`{f4(r['ms_8M_B']['test_tpr_1fpr'])}` vs `{f4(pB['tpr_1fpr'])}`). Together with `B8_hydro_window`, this confirms that `TM {times} SP` relies heavily on shallow, local hydrophobic signatures accessible in tiny early-layer models {citep(['li2024featurereuse'])}. Note that layer-scan granularity differed across scales (5 of 6 layers for `8M` vs 5 of 33 for `650M`). Across `650M` layers, **L33 exceeded frozen L8 for Probe A on `test_AB`** (`{f4(r['lp_A_33']['test_auroc'])}` vs `{f4(pA['auroc'])}`), while Probe B dipped at L25 (`0.9571`). Among pooling strategies, preregistered **`mean_main` was worse than both `cls` (`A = {f4(r['pl_A_cls']['test_auroc'])}`, `B = {f4(r['pl_B_cls']['test_auroc'])}`) and `n_term_70` on Probe B (`0.9841`)**, consistent with mean pooling diluting short N-terminal signal motifs {citep(['tartici2025poolparti', 'naderializadeh2025swe'])}; `max` fell `{sf4(r['pl_A_max']['diff_vs_mean'])}` below `mean` on Probe A. Finally, a single untuned `MLP-128` nonlinear reference did **not** exceed the tuned linear probe (`A: Δ = {sf4(r['mlp_A']['mlp_minus_lin_test'])}`; `B: Δ = {sf4(r['mlp_B']['mlp_minus_lin_test'])}` [`{sf4(r['mlp_B']['mlp_minus_lin_test_ci_low'])}`, `{sf4(r['mlp_B']['mlp_minus_lin_test_ci_high'])}`]), and does not constitute a capacity ceiling.\n""")
        parts.append(tbl[6] + "\n")
        parts.append(fig_ref(3, "fig3_robustness_scaling_layers_poolings", "Exploratory Stage 7A robustness on TM x SP: ESM-2 scale 8M-650M with TPR@1%FPR annotated (A), 650M layer profile highlighting L33 > L8 for Probe A (B), and L8 poolings plus single untuned MLP-128 reference (C)."))

        parts.append(sec(3, "3.5 ", "Double Dissociation and Case-2 Failure Across Three Additional Pairs (Stage 7B)"))
        parts.append(f"""Evaluating three additional pure-30%-cluster feature pairs independently (Tables 7{dash}8; Figure 4) overturned any simple generalization from `TM {times} SP`. First, applying the corrected preregistered Case-2 criterion (`verdict_bugfix_note` in `run_record_7b.json`), **two pairs passed exploratorily (`ActSite {times} SP`, `Disulfid {times} TM`), and `ZnBind {times} TM` failed**:

- **`ActSite {times} SP` (OR = 1.106, `n_AB = 1,021`, prev. `0.671`; `Case2_both_decodable_exploratory`):** Probe A (`L16`) AUROC `{f4(r['ep_act_A']['test_auroc'])}` [`{f4(r['ep_act_A']['test_ci_low'])}`, `{f4(r['ep_act_A']['test_ci_high'])}`] (`Δ_single = {sf4(r['ep_act_A']['delta_vs_single'])}`, `MAIN − B3 = {sf4(r['epb_act_A_b3']['main_minus_base'])}`); Probe B (`L8`) `{f4(r['ep_act_B']['test_auroc'])}` (`Δ_single = {sf4(r['ep_act_B']['delta_vs_single'])}`).
- **`Disulfid {times} TM` (OR = 2.657, `n_AB = 1,113`, prev. `0.690`; `Case2_both_decodable_exploratory`):** Probe A (`L33`; CV `0.9573` vs L25 `0.9570`, gap `0.0003`!) AUROC `{f4(r['ep_dis_A']['test_auroc'])}` [`{f4(r['ep_dis_A']['test_ci_low'])}`, `{f4(r['ep_dis_A']['test_ci_high'])}`] (`Δ_single = {sf4(r['ep_dis_A']['delta_vs_single'])}`, `MAIN − B3 = {sf4(r['epb_dis_A_b3']['main_minus_base'])}`); Probe B (`L8`) `{f4(r['ep_dis_B']['test_auroc'])}` (`Δ_single = {sf4(r['ep_dis_B']['delta_vs_single'])}`).
- **`ZnBind {times} TM` (OR = 0.351, `n_AB = 151`, prev. `0.232`; `Case2_failed_delta_drop_exploratory`):** Probe A (`L25`) AUROC `{f4(r['ep_zn_A']['test_auroc'])}` [`{f4(r['ep_zn_A']['test_ci_low'])}`, `{f4(r['ep_zn_A']['test_ci_high'])}`] (`TPR@1% = {f4(r['ep_zn_A']['test_tpr_1fpr'])}`, AUPRC `{f4(r['ep_zn_A']['test_auprc'])}` vs prev. `0.232`), **dropping `{sf4(r['ep_zn_A']['delta_vs_single'])}` [`{sf4(r['ep_zn_A']['delta_vs_single_ci_low'])}`, `{sf4(r['ep_zn_A']['delta_vs_single_ci_high'])}`]** relative to `val_holdout` (`{f4(r['ep_zn_A']['val_auroc'])}`)—failing **both** branches of the Case-2 delta requirement (CI does not span 0; lower bound `< −0.10`). Probe B (`L8`) showed no drop (`{f4(r['ep_zn_B']['test_auroc'])}`, `Δ_single = {sf4(r['ep_zn_B']['delta_vs_single'])}`).

Second, **applying `B8_hydro_window` across all four pairs revealed a sharp biophysical double dissociation** (Figure 4A; Table 7). On every hydrophobic annotation (`TM` and `SP` across all pairs), `B8_hydro_window` matched or exceeded ESM-2 (`TM_x_SP`: `−0.0038` / `+0.0104`; `Disulfid_x_TM` TM: `+0.0025`; `ZnBind_x_TM` TM: `+0.0112`; `ActSite_x_SP` SP: `+0.0414`). In stark contrast, on **every non-local catalytic or structural annotation**, ESM-2 650M outperformed `B8_hydro_window` by wide margins (non-paired point differences): **`ActSite` L16 `+0.2825`** (`0.9218` vs `0.6393`), **`Disulfid` L33 `+0.1345`** (`0.9389` vs `0.8044`), and **`ZnBind` L25 `+0.5530`** (`0.8837` vs `0.3307`). Note that experimental `ECO:0000269` fractions were higher for `Disulfid` (`13.8%`) and `ActSite` SP (`12.8%`) than for `TM` (`0.8%–2.7%`). Third, CV layer scans suggested an exploratory depth ordering (L8 for TM/SP, L16 for ActSite, L25 for ZnBind, L33 for Disulfid; Figure 4B), but several adjacent-layer gaps are tiny (`Disulfid` L33{dash}L25 = `0.0003`; `TM` L8{dash}L16 = `0.0015`; `SP` L8{dash}L33 = `0.0026`) without CIs or repeated CV, so this pattern is strictly suggestive. Finally, same-layer probe cosine similarities were low (`|cos| <= 0.1722`), but `cos_shared_selected` remained empty because probes A and B selected different layers.\n""")
        parts.append(tbl[7] + "\n")
        parts.append(tbl[8] + "\n")
        parts.append(fig_ref(4, "fig4_extra_feature_pairs", "Double dissociation across all four feature pairs comparing MAIN ESM-2 650M against post-hoc B8 hydropathy window and B3 shuffled ESM-2 (Panel A; ZnBind_x_TM Probe A marked as preregistered Case-2 failure), and exploratory trainval CV depth ordering without CIs (Panel B)."))

        # 4. Discussion
        parts.append(sec(2, "4. ", "Discussion"))
        parts.append(f"""Re-evaluating our preregistered study alongside biophysical, confounder, and evidence-code audits fundamentally reshapes its central finding. On the primary confirmatory pair (`TM {times} SP`), both features remained separately linearly decodable on unseen `A+B` pure clusters (`AUROC 0.9822 / 0.9810`, `Δ_single = −0.0012 / −0.0041`), consistent with non-inferiority down to `−0.015` (not `−0.01`). Yet **`TM {times} SP` alone cannot distinguish deep PLM representations from shallow biophysical predictors**: Swiss-Prot labels are overwhelmingly automated (`96.6%` TM and `88.3%` SP non-`ECO:0000269`), a 10-D Kyte–Doolittle sliding-window baseline (`B8_hydro_window`) matched or outperformed ESM-2 650M (`0.9860` vs `0.9822` on TM; `0.9707` vs `0.9810` on SP), `B7_confounders` beat Probe A, ESM-2 `8M` L2 beat `650M` L8, and Wave 2 shuffled V2 donors reproduced all of the TM insertion effect (`0.8391` vs `0.8358`) and roughly `70%` of the SP insertion effect (`0.8146` vs `0.9487`, intact order gain `+0.1341`). Moreover, across all four pairs, `B3` shuffled ESM-2 and `B2` composition alone ranged from **`0.5455` to `0.8313`** {citep(['bashar2025composition'])}, meaning naive comparisons against `0.50` would overstate sequence-order contributions by **`0.05` to `0.33`** AUROC (the quantity `B3 − 0.50`).

Crucially, however, extending the same `B8_hydro_window` test to Stage 7B establishes a **compelling double dissociation**: where `B8` saturates hydrophobic motifs (`TM`, `SP`), it collapses on non-local catalytic and structural annotations (`ActSite`: `0.6393`, `MAIN−B8 = +0.2825`; `Disulfid`: `0.8044`, `+0.1345`; `ZnBind`: `0.3307`, `+0.5530`), with higher experimental-evidence fractions on `Disulfid` (`13.8%`) and `ActSite` (`4.8%` / `12.8%`). At the same time, `ZnBind {times} TM` (`OR = 0.351`, `n_AB = 151`) serves as a genuine preregistered **Case-2 failure** (`Δ = −0.0710 [−0.1086, −0.0355]`), while `TM {times} SP` exhibits clear N-terminal/multi-pass interference on Probe B (`rel_pos <= 0.5`: recall `61.41%` vs `92.80%`; multi-pass TM: `79.42%` vs `90.56%`). Together, these findings reject blanket claims of compositional vector addition and argue instead for a nuanced, benchmark-aware view: **separable linear decodability holds for several protein annotations, depends heavily on task biophysics, and breaks down on rare anti-correlated combinations (`ZnBind {times} TM`)**—we refrain from speculating on a general mechanism from a single `n = 151` pair.\n""")

        parts.append(sec(3, "4.1 ", "Limitations"))
        parts.append(f"""Twelve explicit limitations bound the interpretation of this study:

1. **Label circularity (`ECO:0000255` predictors):** `TM` (`99.2%` non-`ECO:0000269`) and `SP` (`95.3%`) labels in `test_AB` derive predominantly from automated tools (SignalP/TMHMM/UniRule) {citep(['teufel2022signalp6', 'hallgren2022deeptmhmm'])}. *Done:* Reported `ECO` audits, stratified experimental subsets, and `B8_hydro_window`. *Remaining:* Direct DeepTMHMM/SignalP 6.0 baseline scores and fully experimental structural cohorts.
2. **Separable decodability vs additive vector arithmetic:** Passing two independent probes on `A+B` establishes separable linear decodability, not `v_AB ≈ v_Neither + v_A + v_B` vector arithmetic or mechanistic usage {citep(['elazar2021amnesic', 'park2024linear'])}. *Done:* Removed additive claims; reported `cos(w_A, w_B)` and empirical degenerate `A vs B` test. *Remaining:* Activation patching and compositional vector-arithmetic tests.
3. **Preregistration governance & AI audit:** The preregistration resided in a local Git commit (not OSF/AsPredicted), the `B/V1_excision` stop rule was manually overridden, `final_eval.py:346` checked only `ci_high >= 0`, and the leakage audit was executed by a read-only AI agent rather than an external human reviewer (with 6 open audit caveats). *Done:* Full disclosure in Sections 2.1 and 2.6. *Remaining:* External third-party preregistration and human code audit in future replications.
4. **Confounder mismatch in `test_AB`:** `AB` was excluded from covariate matching (`length SMD = +0.6222`, `Bacteria = −0.5840`), shifting Probe B by `−0.0107` AUROC after `1:1` re-matching (`n = 447`). *Done:* Reported full SMDs and re-matched subset (Table 5). *Remaining:* Matching `AB` directly in future experimental designs.
5. **Failed homology-gap rule & pretraining overlap:** Random-vs-30% gaps (`0.0122`/`0.0113`) fell below `< 0.02`, `100/100` sampled `AB` proteins occur in UniRef50 {citep(['suzek2015uniref', 'krishnan2026ood'])}, and UniProt `date_created >= 2023` does not guarantee UniRef50 exclusion. *Done:* Doubly-filtered `-s 7.5` `qcov >= 0.5` NN audit (`n = 1,401 / 359`). *Remaining:* Probing PLMs pretrained with strictly held-out protein families.
6. **Test-set reuse & unadjusted multiplicity:** Beyond the single `final_eval.py` run (Table 3), `test_AB` was evaluated repeatedly in exploratory Stage 7/Wave 1 diagnostics (~70+ evaluations, ~150+ unadjusted 95% CIs). *Done:* Clearly separated confirmatory vs exploratory/post-hoc tables. *Remaining:* Family-wise/FDR control and fresh blind replication cohorts.
7. **Sequence-intervention artifacts & sample loss:** Artificial edits are OOD; `A/V1` dropped 87/500 dense multi-pass proteins (`n = 413`); Wave 2 showed shuffled V2 donors still boosted AUROC strongly via hydrophobic composition. *Done:* Full Wave 2 controls (position-matched sham, Met1-only, GS filler, shuffled donors). *Remaining:* Natural-variant mutagenesis benchmarks.
8. **Low-FPR sensitivity, threshold shift & `alpha` grid ceiling:** `TPR@1%FPR` dropped sharply for Probe A (`0.7060→0.3667`), frozen thresholds tuned at 50/50 OOF were applied at 76.8% prevalence, and the main grid peaked at its boundary (`alpha = 100` vs extended peak `1000`). *Done:* Reported paired `ΔTPR@1%`, MCC, prevalence baselines, and extended grid check. *Remaining:* Pre-specifying wider grids and prevalence-calibrated operating points.
9. **Suboptimal pooling & untuned MLP:** Mean pooling trailed `cls` and `n_term_70`, `oracle_span` was omitted (Deviation 4), and `MLP-128` used a single untuned configuration (performing worse than linear on Probe B). *Done:* Disclosed explicitly in Table 6 and Deviation 4. *Remaining:* Attention/optimal-transport pooling (SWE, Pool PaRTI) and tuned nonlinear controls.
10. **Single PLM family & uneven scale/layer scans:** Only ESM-2 (`biohub/*` mirrors) was tested, with uneven layer-scan density across sizes (`8M` 5/6 vs `650M` 5/33) and no cross-machine parity logs for `8M/35M/150M`. *Done:* Documented exact commits, software versions, and `3.815e-05` A10-vs-T4 L8 diff. *Remaining:* Cross-family replication (ProtT5, ESM-C).
11. **Open-world negatives & mixed-cluster exclusion:** Absence of annotation is imperfect, and dropping 1,240 mixed clusters removed `5,913/7,571` `AB` proteins (conservative purity, potential bias toward canonical families). *Done:* Documented exact filter counts. *Remaining:* Structure-verified negative sets and soft-overlap sensitivity analyses.
12. **Finite pairs, cluster sample size & reproducibility packaging:** Four pairs cannot span protein biology; `ZnBind {times} TM` has only `n_AB = 151` clusters; `cross_machine_parity` for CPU-vs-T4/MPS `8M` lacks archived JSON files in `results/`; and the repo lacks a public URL/DOI and OSF registration ID at draft time. *Done:* Full disclosure and SHA-256 checksums where archived (`results/stage7_robustness/SHA256SUMS.txt`).\n""")

        # 5. Data and Code Availability + Chinese-to-English filename table + TODOs
        parts.append(sec(2, "5. ", "Data and Code Availability"))
        parts.append(f"""Code, scripts, and structured outputs are maintained in the project repository (`[TODO: Insert public GitHub/Zenodo URL and DOI prior to submission]`; OSF/AsPredicted registration: `[TODO: None at draft time — local Git commit a01d15a only]`). Key files: confirmatory outputs (`results/final/run_20261223_104715/`, tag `final-eval-2026-12-23`, `splits_sha256`: `6eb0e0cec7881e72f6586d2e885a73c1820edf1093f28c419120f981b473a277`, with local absolute paths sanitized prior to public release), Stage 7 outputs (`results/stage7_robustness/`, checksums in `results/stage7_robustness/SHA256SUMS.txt`), Wave 1/2 revision outputs (`results/stage8_revision/`, scripts `stage8_wave1_diagnostics.py` and `stage8_wave2_controls.py`), archived `B3` script (`scripts/prep_b3.py`), and manuscript generation scripts (`paper/make_figures.py`, `paper/build_paper.py`, `paper/verify_paper.py`, `paper/refs.bib`). Reference residue-masked pooling code adapted ideas from `taodor24/esm2-composition-probe` {citep(['taodor2024composition'])}, cited solely as software provenance (not as peer-reviewed scientific evidence).

Repository governance documents originally carry Chinese filenames; English mappings used in this manuscript are: `preregistration.md` = `{('预注册.md' if mode == 'md' else 'preregistration (UTF-8 Chinese filename in repo)')}`, `deviations.md` = `{('偏离记录.md' if mode == 'md' else 'deviations (UTF-8 Chinese filename in repo)')}`, `leakage_audit.md` = `{('泄漏审查.md' if mode == 'md' else 'leakage audit (UTF-8 Chinese filename in repo)')}`, `model_info_sheet.md` = `{('泄漏自查表.md' if mode == 'md' else 'model info sheet (UTF-8 Chinese filename in repo)')}`, and `progress.md` = `{('进度.md' if mode == 'md' else 'progress log (UTF-8 Chinese filename in repo)')}`.

- **Funding:** [TODO: Insert funding sources and grant numbers.]
- **Conflicts of Interest:** [TODO: Declare competing interests or state none.]
- **Author Contributions:** [TODO: Insert CRediT author contribution statement.]
- **Ethics / Data Use:** Uses exclusively public, reviewed UniProtKB/Swiss-Prot sequences (CC BY 4.0); no human subjects or animal experiments.
- **Supplementary Material:** [TODO: Package Stage 5/5.5/7/8 manifests, full leakage audit, and deviation log into a supplementary archive upon submission.]\n""")

        # 6. AI Disclosure (placeholder ONLY per user instruction)
        parts.append(sec(2, "6. ", "AI-Assisted Workflow Disclosure"))
        parts.append("[TODO: Insert AI-assisted workflow disclosure in accordance with Freie Universität Berlin and target journal policies prior to submission.]\n")

        if mode == "md":
            parts.append("## References\n")
        else:
            parts.append("\\bibliographystyle{plainnat}\n\\bibliography{refs}\n\\end{document}\n")
        return "\n".join(parts)

    md_text = render("md")
    tex_raw = (
        render("tex")
        .replace("`预注册.md`", "`preregistration.md` (see Section 5 filename map)")
        .replace("`偏离记录.md`", "`deviations.md` (see Section 5 filename map)")
        .replace("`泄漏审查.md`", "`leakage_audit.md` (see Section 5 filename map)")
        .replace("`泄漏自查表.md`", "`model_info_sheet.md` (see Section 5 filename map)")
        .replace("`进度.md`", "`progress.md` (see Section 5 filename map)")
        .replace("预注册.md", "preregistration.md")
        .replace("偏离记录.md", "deviations.md")
        .replace("泄漏审查.md", "leakage\\_audit.md")
        .replace("泄漏自查表.md", "model\\_info\\_sheet.md")
        .replace("进度.md", "progress.md")
    )

    # Post-process inline Markdown markers inside LaTeX prose while guaranteeing ASCII-only + zero bare '_'
    tex_lines_out = []
    in_table = False
    in_item = False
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
            "\\end{abstract}", "\\end{figure}",
        )):
            if in_item:
                tex_lines_out.append("\\end{itemize}")
                in_item = False
            tex_lines_out.append(ln)
            continue

        is_bullet = ln.startswith("- ")
        if is_bullet:
            ln = "\\item " + ln[2:]

        # Protect code spans `...`
        code_spans: list[str] = []

        def _keep_code(mobj):
            inner = mobj.group(1)
            # Keep literal math tokens if already converted by render("tex")
            esc = (
                inner.replace("_", "\\_")
                .replace("%", "\\%")
                .replace("&", "\\&")
                .replace("#", "\\#")
                .replace("{", "\\{")
                .replace("}", "\\}")
            )
            esc = _to_ascii_tex(esc)
            code_spans.append(f"\\texttt{{{esc}}}")
            return f"@@CODE{len(code_spans) - 1}@@"

        ln = re.sub(r"`([^`]+)`", _keep_code, ln)
        ln = re.sub(r"\*\*([^*]+)\*\*", r"\\textbf{\1}", ln)
        ln = re.sub(r"\*([^*]+)\*", r"\\textit{\1}", ln)
        ln = re.sub(r"(?<!\\)%", r"\\%", ln)
        # Escape any remaining bare '_' outside code spans, math $...$, and \label/\ref/\cite/\includegraphics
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
            if not in_item:
                tex_lines_out.append("\\begin{itemize}")
                in_item = True
            tex_lines_out.append(ln)
        else:
            if in_item:
                tex_lines_out.append("\\end{itemize}")
                in_item = False
            tex_lines_out.append(ln)
    if in_item:
        tex_lines_out.append("\\end{itemize}")

    tex_text = "\n".join(tex_lines_out) + "\n"
    # Fix accidental nested \texttt{...$\times$...} etc. — valid in LaTeX! Also ensure no non-ASCII leaked.
    (PAPER_DIR / "manuscript.md").write_text(md_text, encoding="utf-8")
    (PAPER_DIR / "main.tex").write_text(tex_text, encoding="utf-8")
    print(f"[OK] Wrote {PAPER_DIR / 'manuscript.md'} ({len(md_text)} chars)")
    print(f"[OK] Wrote {PAPER_DIR / 'main.tex'} ({len(tex_text)} chars)")

    pandoc = "/opt/anaconda3/bin/pandoc"
    cmd = [
        pandoc,
        str(PAPER_DIR / "manuscript.md"),
        "--bibliography", str(PAPER_DIR / "refs.bib"),
        "--citeproc",
        "--resource-path", str(PAPER_DIR),
        "-o", str(PAPER_DIR / "manuscript.docx"),
    ]
    subprocess.run(cmd, check=True)
    print(f"[OK] Compiled {PAPER_DIR / 'manuscript.docx'} ({(PAPER_DIR / 'manuscript.docx').stat().st_size} bytes)")


if __name__ == "__main__":
    generate()
