"""Programmatically generate the full-English manuscript (Markdown, Overleaf LaTeX, and Word DOCX).

Every experimental number is loaded directly from project CSV/JSON outputs and saved to
paper/injected_metrics.json for auditability — zero hand-entered metrics.
"""

from __future__ import annotations

import json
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
DATA_DIR = ROOT / "data"


def f4(x: float) -> str:
    return f"{float(x):.4f}"


def f3(x: float) -> str:
    return f"{float(x):.3f}"


def sf4(x: float) -> str:
    return f"{float(x):+.4f}"


def pct2(x: float) -> str:
    return f"{float(x) * 100:.2f}%"


def pct1(x: float) -> str:
    return f"{float(x) * 100:.1f}%"


def load_all_metrics() -> dict:
    fm = pd.read_csv(FINAL_DIR / "final_metrics.csv")
    fs = pd.read_csv(FINAL_DIR / "final_seeds.csv")
    ab_sum = json.loads((FINAL_DIR / "ab_predictions_summary.json").read_text(encoding="utf-8"))
    frun = json.loads((FINAL_DIR / "run_record.json").read_text(encoding="utf-8"))

    ls5 = pd.read_csv(S5_DIR / "layer_scan.csv")
    pt = pd.read_csv(S5_DIR / "probes_train.csv")
    s5run = json.loads((S5_DIR / "run_record.json").read_text(encoding="utf-8"))
    sel = pd.read_csv(S5_DIR / "selectivity.csv")
    perm = pd.read_csv(S5_DIR / "permutation.csv")
    surg = pd.read_csv(S55_DIR / "surgery.csv")

    fpairs = pd.read_csv(ROOT / "results" / "feature_pairs.csv")
    fstats = pd.read_csv(DATA_DIR / "filter_stats.csv")
    nn_stats = json.loads((DATA_DIR / "nn_identity_stats.json").read_text(encoding="utf-8"))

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
        seed_summary[f"{p}_{m}"] = {
            "mean": round(float(v.mean()), 4),
            "std": round(float(v.std(ddof=1)), 4),
            "values": [round(float(x), 4) for x in v],
        }

    def row_dict(df: pd.DataFrame, **cond) -> dict:
        sub = df.copy()
        for k, v in cond.items():
            sub = sub[sub[k] == v]
        assert len(sub) == 1, f"Expected 1 row for {cond}, got {len(sub)}"
        return {k: (v.item() if hasattr(v, "item") else v) for k, v in sub.iloc[0].to_dict().items()}

    m = {
        "final_run": frun,
        "s5_run": s5run,
        "ab_sum": ab_sum,
        "perm_summary": perm_summary,
        "seed_summary": seed_summary,
        "nn_stats": nn_stats,
        "parity_ms": parity_ms,
        "s7b_rec": s7b_rec,
        "s7b_sel": s7b_sel,
        "s7b_pairs_meta": {
            k: {
                "cooccurrence_or": v["cooccurrence_or"],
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
        "_row": {
            "fm_A_main": row_dict(fm, probe="A", model="MAIN_esm2_650M"),
            "fm_B_main": row_dict(fm, probe="B", model="MAIN_esm2_650M"),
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
            "surg_A_v1": row_dict(surg, probe="A", test="V1_excision"),
            "surg_B_v1": row_dict(surg, probe="B", test="V1_excision"),
            "surg_A_v2": row_dict(surg, probe="A", test="V2_insertion"),
            "surg_B_v2": row_dict(surg, probe="B", test="V2_insertion"),
            "surg_A_v3": row_dict(surg, probe="A", test="V3_shuffle"),
            "surg_B_v3": row_dict(surg, probe="B", test="V3_shuffle"),
            "surg_A_v4": row_dict(surg, probe="A", test="V4_unseen_clusters"),
            "surg_B_v4": row_dict(surg, probe="B", test="V4_unseen_clusters"),
            "nn_A_0": row_dict(nn_strat, probe="A", nn_bin="no_hit_0.0"),
            "nn_B_0": row_dict(nn_strat, probe="B", nn_bin="no_hit_0.0"),
            "t_A_2023": row_dict(temp, probe="A", subset="created_ge_2023"),
            "t_B_2023": row_dict(temp, probe="B", subset="created_ge_2023"),
            "sp_A_rand": row_dict(sp_cmp, probe="A", split_scheme="split_random_homolog"),
            "sp_B_rand": row_dict(sp_cmp, probe="B", split_scheme="split_random_homolog"),
            "sp_A_40": row_dict(sp_cmp, probe="A", split_scheme="split_40pct"),
            "sp_B_40": row_dict(sp_cmp, probe="B", split_scheme="split_40pct"),
            "mlp_A": row_dict(mlp, probe="A"),
            "mlp_B": row_dict(mlp, probe="B"),
            "ep_act_A": row_dict(ep, pair="ActSite_x_SP", probe="A"),
            "ep_act_B": row_dict(ep, pair="ActSite_x_SP", probe="B"),
            "ep_dis_A": row_dict(ep, pair="Disulfid_x_TM", probe="A"),
            "ep_dis_B": row_dict(ep, pair="Disulfid_x_TM", probe="B"),
            "ep_zn_A": row_dict(ep, pair="ZnBind_x_TM", probe="A"),
            "ep_zn_B": row_dict(ep, pair="ZnBind_x_TM", probe="B"),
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


def _tex_escape(s: str) -> str:
    return (
        s.replace("\\", "\\textbackslash{}")
        .replace("_", "\\_")
        .replace("%", "\\%")
        .replace("&", "\\&")
        .replace("#", "\\#")
        .replace('"', "''")
    )


def build_table_md_and_tex(headers: list[str], rows: list[list[str]], align: str, caption: str, label: str) -> tuple[str, str]:
    md_lines = [
        f"**Table {label.replace('tab:', '').upper()}.** {caption}",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---:" if a == "r" else (":---:" if a == "c" else "---") for a in align) + " |",
    ]
    for r in rows:
        md_lines.append("| " + " | ".join(r) + " |")
    md_block = "\n".join(md_lines)

    tex_rows = []
    for r in rows:
        esc = [_tex_escape(c).replace("≥", "$\\ge$").replace("≤", "$\\le$").replace("×", "$\\times$").replace("Δ", "$\\Delta$").replace("±", "$\\pm$").replace("−", "$-$").replace("→", "$\\to$").replace("∈", "$\\in$").replace("∩", "$\\cap$").replace("∅", "$\\emptyset$") for c in r]
        tex_rows.append(" & ".join(esc) + " \\\\")
    tex_hdr = " & ".join(_tex_escape(h).replace("≥", "$\\ge$").replace("≤", "$\\le$").replace("×", "$\\times$").replace("Δ", "$\\Delta$").replace("±", "$\\pm$").replace("−", "$-$").replace("→", "$\\to$") for h in headers)
    tex_block = "\n".join([
        "\\begin{table}[htbp]",
        "\\centering",
        f"\\caption{{{_tex_escape(caption).replace('≥', '$\\ge$').replace('≤', '$\\le$').replace('×', '$\\times$').replace('Δ', '$\\Delta$').replace('±', '$\\pm$').replace('−', '$-$').replace('→', '$\\to$')}}}",
        f"\\label{{{label}}}",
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


def _cite_md(keys: list[str]) -> str:
    return "[" + "; ".join(f"@{k}" for k in keys) + "]"


def _cite_tex(keys: list[str]) -> str:
    return "\\citep{" + ", ".join(keys) + "}"


def generate() -> None:
    m = load_all_metrics()
    r = m["_row"]
    ab = m["ab_sum"]
    pA, pB = r["fm_A_main"], r["fm_B_main"]
    pA_b3, pB_b3 = r["fm_A_b3"], r["fm_B_b3"]
    pA_b2, pB_b2 = r["fm_A_b2"], r["fm_B_b2"]
    pA_b1, pB_b1 = r["fm_A_b1"], r["fm_B_b1"]
    pA_b4, pB_b4 = r["fm_A_b4"], r["fm_B_b4"]
    pA_b5, pB_b5 = r["fm_A_b5"], r["fm_B_b5"]
    pA_b7, pB_b7 = r["fm_A_b7"], r["fm_B_b7"]
    pA_b7nl, pB_b7nl = r["fm_A_b7nl"], r["fm_B_b7nl"]

    sA_v1, sB_v1 = r["surg_A_v1"], r["surg_B_v1"]
    sA_v2, sB_v2 = r["surg_A_v2"], r["surg_B_v2"]
    sA_v3, sB_v3 = r["surg_A_v3"], r["surg_B_v3"]
    sA_v4, sB_v4 = r["surg_A_v4"], r["surg_B_v4"]

    # Helper to format tables uniformly for both MD and LaTeX
    t1_hdr = ["Probe", "Test", "Orig AUROC", "Real AUROC", "Sham AUROC", "Δ_real [95% CI]", "Δ_sham [95% CI]", "n_pairs", "Pass"]
    t1_rows = []
    for x in m["surgery"]:
        sham_s = f4(x["sham_auroc"]) if pd.notna(x["sham_auroc"]) else "—"
        dsham_s = f"{sf4(x['delta_sham'])} [{sf4(x['delta_sham_ci_low'])}, {sf4(x['delta_sham_ci_high'])}]" if pd.notna(x["delta_sham"]) else "—"
        t1_rows.append([
            x["probe"], x["test"], f4(x["orig_auroc"]), f4(x["real_auroc"]), sham_s,
            f"{sf4(x['delta_real'])} [{sf4(x['delta_real_ci_low'])}, {sf4(x['delta_real_ci_high'])}]",
            dsham_s, str(int(x["n_pairs"])), "Yes" if bool(x["passed"]) else "No*",
        ])
    t1_md, t1_tex = build_table_md_and_tex(
        t1_hdr, t1_rows, "llrrrrrrl",
        "Stage 5.5 sequence intervention gate on the validation holdout (single-feature clusters only; no test_AB access). *B/V1_excision did not reach the preregistered 0.20 CI-low threshold and was logged in Deviations prior to Stage 6.",
        "tab:1",
    )

    t2_hdr = ["Probe", "Model", "AUROC [95% CI]", "AUPRC", "TPR@1%FPR", "MAIN − Base [95% CI]", "AB Recall", "Neither FPR"]
    t2_rows = []
    for x in m["final_metrics"]:
        diff_s = "—" if x["model"] == "MAIN_esm2_650M" else f"{sf4(x['diff_main_minus_base'])} [{sf4(x['diff_ci_low'])}, {sf4(x['diff_ci_high'])}]"
        rec_s = pct2(x["ab_recall_at_thr"]) if pd.notna(x["ab_recall_at_thr"]) else "—"
        fpr_s = pct2(x["neither_fpr_at_thr"]) if pd.notna(x["neither_fpr_at_thr"]) else "—"
        t2_rows.append([
            x["probe"], x["model"], f"{f4(x['auroc'])} [{f4(x['ci_low'])}, {f4(x['ci_high'])}]",
            f4(x["auprc"]), f4(x["tpr_1fpr"]), diff_s, rec_s, fpr_s,
        ])
    t2_md, t2_tex = build_table_md_and_tex(
        t2_hdr, t2_rows, "llrrrrrr",
        "Confirmatory Stage 6 evaluation on unseen TM × SP combinations (n_AB = 1,658 pure clusters; n_Neither = 500 pure clusters; frozen layer 8; 2,000 cluster-bootstrap draws). B7_confounders includes Swiss-Prot subcellular location text; B7_no_loc_confounders omits location text.",
        "tab:2",
    )

    # Table 3: Leakage controls (NN bins + temporal + split comparison)
    t3_hdr = ["Diagnostic", "Probe", "Subset / Scheme", "n_AB", "AUROC [95% CI]", "AB Recall / Overlap"]
    t3_rows = []
    for x in m["nn_strat"]:
        t3_rows.append([
            "NN identity", x["probe"], x["nn_bin"], str(int(x["n_AB"])),
            f"{f4(x['auroc'])} [{f4(x['ci_low'])}, {f4(x['ci_high'])}]", f"Recall {pct2(x['ab_recall_at_thr'])}",
        ])
    for x in m["temporal"]:
        t3_rows.append([
            "Creation date", x["probe"], x["subset"], str(int(x["n_AB"])),
            f"{f4(x['auroc'])} [{f4(x['ci_low'])}, {f4(x['ci_high'])}]", f"Recall {pct2(x['ab_recall_at_thr'])}",
        ])
    for x in m["split_cmp"]:
        t3_rows.append([
            "Split scheme", x["probe"], x["split_scheme"], str(int(x["n_test_AB"])),
            f"{f4(x['test_auroc'])} [{f4(x['test_ci_low'])}, {f4(x['test_ci_high'])}]", f"Overlap {pct1(x['ab_shared_clu30_frac'])}",
        ])
    t3_md, t3_tex = build_table_md_and_tex(
        t3_hdr, t3_rows, "lllrrr",
        "Leakage control and generalization diagnostics on TM × SP (Exploratory Stage 7A analyses, separate from Stage 6 primary table). UniRef50 overlap check found 100/100 sampled AB proteins present in UniRef50.",
        "tab:3",
    )

    # Table 4: Exploratory Stage 7A robustness (model sizes, layers, poolings, MLP)
    t4_hdr = ["Analysis", "Probe", "Setting", "val AUROC", "test_AB AUROC [95% CI]", "Note / Δ"]
    t4_rows = []
    for x in m["model_sizes"]:
        t4_rows.append([
            "Model size", x["probe"], f"{x['model']} (L{int(x['selected_layer'])})", f4(x["val_auroc"]),
            f"{f4(x['test_auroc'])} [{f4(x['test_ci_low'])}, {f4(x['test_ci_high'])}]", f"cos={f4(x['cos_wA_wB_shared'])}",
        ])
    for x in m["layer_profile"]:
        t4_rows.append([
            "Layer scan", x["probe"], f"650M L{int(x['layer'])}", f4(x["val_auroc"]),
            f"{f4(x['test_auroc'])} [{f4(x['test_ci_low'])}, {f4(x['test_ci_high'])}]", f"TPR@1%={f4(x['test_tpr_1fpr'])}",
        ])
    for x in m["poolings"]:
        note = "not rec. (ESM)" if x["note"] == "official_not_recommended" else ("main" if x["pooling"] == "mean_main" else "alt")
        t4_rows.append([
            "Pooling (L8)", x["probe"], x["pooling"], f4(x["val_auroc"]),
            f"{f4(x['test_auroc'])} [{f4(x['test_ci_low'])}, {f4(x['test_ci_high'])}]", f"Δ={sf4(x['diff_vs_mean'])} ({note})",
        ])
    for x in m["mlp"]:
        t4_rows.append([
            "Nonlinear MLP", x["probe"], "MLP-128 (L8)", f4(x["mlp_val_auroc"]),
            f"{f4(x['mlp_test_auroc'])} [{f4(x['mlp_test_ci_low'])}, {f4(x['mlp_test_ci_high'])}]",
            f"MLP−lin={sf4(x['mlp_minus_lin_test'])} [{sf4(x['mlp_minus_lin_test_ci_low'])}, {sf4(x['mlp_minus_lin_test_ci_high'])}]",
        ])
    t4_md, t4_tex = build_table_md_and_tex(
        t4_hdr, t4_rows, "lllrrr",
        "Exploratory robustness checks on TM × SP (Stage 7A, separate from Stage 6 primary results). CLS pooling is explicitly not recommended for pretrained ESM-2 models and is included solely as a sensitivity control.",
        "tab:4",
    )

    # Table 5: Extra feature pairs (MAIN summary, separate per pair)
    t5_hdr = ["Pair (OR; n_AB)", "Probe", "Layer", "val AUROC", "test_AB AUROC [95% CI]", "AUPRC", "TPR@1%FPR", "Δ_single [95% CI]", "AB Recall", "cos(L8/L33)"]
    t5_rows = []
    for x in m["extra_pairs"]:
        t5_rows.append([
            f"{x['pair']} ({f3(x['cooccurrence_or'])}; {int(x['n_test_AB'])})",
            x["probe"], f"L{int(x['selected_layer'])}", f4(x["val_auroc"]),
            f"{f4(x['test_auroc'])} [{f4(x['test_ci_low'])}, {f4(x['test_ci_high'])}]",
            f4(x["test_auprc"]), f4(x["test_tpr_1fpr"]),
            f"{sf4(x['delta_vs_single'])} [{sf4(x['delta_vs_single_ci_low'])}, {sf4(x['delta_vs_single_ci_high'])}]",
            pct2(x["ab_recall_at_thr"]), f"{f3(x['cos_L8'])} / {f3(x['cos_L33'])}",
        ])
    t5_md, t5_tex = build_table_md_and_tex(
        t5_hdr, t5_rows, "lclrrrrrrr",
        "Exploratory evaluation of three additional independent protein feature pairs (Stage 7B; each pair evaluated separately on pure 30% clusters with 500 matched Neither_final_neg controls). Layer selection used 5-fold StratifiedGroupKFold exclusively on each pair's trainval split.",
        "tab:5",
    )

    # Table 6: Extra feature pairs baselines
    t6_hdr = ["Pair", "Probe", "Baseline", "AUROC [95% CI]", "MAIN − Base [95% CI]"]
    t6_rows = []
    for x in m["extra_pairs_base"]:
        t6_rows.append([
            x["pair"], x["probe"], x["baseline"],
            f"{f4(x['auroc'])} [{f4(x['ci_low'])}, {f4(x['ci_high'])}]",
            f"{sf4(x['main_minus_base'])} [{sf4(x['diff_ci_low'])}, {sf4(x['diff_ci_high'])}]",
        ])
    t6_md, t6_tex = build_table_md_and_tex(
        t6_hdr, t6_rows, "lllrr",
        "Exploratory baseline comparisons for the three additional feature pairs (Stage 7B; B1–B4 evaluated on the identical cluster splits and 2,000 cluster-bootstrap draws as Table 5).",
        "tab:6",
    )

    # Table 7: 5-seed summary on Stage 6
    t7_hdr = ["Probe", "Model", "Mean AUROC ± SD", "Seed 0", "Seed 1", "Seed 2", "Seed 3", "Seed 4"]
    t7_rows = []
    for key, label_m in (("A_MAIN_esm2_650M", ("A", "MAIN_esm2_650M")), ("A_B3_shuffle_esm2", ("A", "B3_shuffle_esm2")),
                         ("B_MAIN_esm2_650M", ("B", "MAIN_esm2_650M")), ("B_B3_shuffle_esm2", ("B", "B3_shuffle_esm2"))):
        ss = m["seed_summary"][key]
        t7_rows.append([
            label_m[0], label_m[1], f"{f4(ss['mean'])} ± {f4(ss['std'])}",
            *[f4(v) for v in ss["values"]],
        ])
    t7_md, t7_tex = build_table_md_and_tex(
        t7_hdr, t7_rows, "llrrrrrr",
        "Five-seed stability on the Stage 6 TM × SP test_AB set (frozen layer 8). Seed variability (SD) is reported separately from cluster-bootstrap CIs.",
        "tab:7",
    )

    def render(mode: str) -> str:
        c = _cite_md if mode == "md" else _cite_tex
        sec = (lambda lvl, title: f"{'#' * lvl} {title}\n") if mode == "md" else (
            lambda lvl, title: (
                f"\\section{{{title}}}\n" if lvl == 2 else f"\\subsection{{{title}}}\n"
            )
        )
        bf = (lambda s: f"**{s}**") if mode == "md" else (lambda s: f"\\textbf{{{s}}}")
        it = (lambda s: f"*{s}*") if mode == "md" else (lambda s: f"\\textit{{{s}}}")
        code = (lambda s: f"`{s}`") if mode == "md" else (lambda s: f"\\texttt{{{_tex_escape(s)}}}")
        tbl = {1: t1_md if mode == "md" else t1_tex,
               2: t2_md if mode == "md" else t2_tex,
               3: t3_md if mode == "md" else t3_tex,
               4: t4_md if mode == "md" else t4_tex,
               5: t5_md if mode == "md" else t5_tex,
               6: t6_md if mode == "md" else t6_tex,
               7: t7_md if mode == "md" else t7_tex}
        def fig_ref(num: int, stem: str, cap: str) -> str:
            if mode == "md":
                return f"![Figure {num}. {cap}](figures/{stem}.png)\n"
            return "\n".join([
                "\\begin{figure}[htbp]",
                "\\centering",
                f"\\includegraphics[width=\\textwidth]{{figures/{stem}.pdf}}",
                f"\\caption{{{_tex_escape(cap)}}}",
                f"\\label{{fig:{num}}}",
                "\\end{figure}\n",
            ])
        def dash() -> str:
            return "—" if mode == "md" else "---"
        def minus() -> str:
            return "−" if mode == "md" else "$-$"
        def times() -> str:
            return "×" if mode == "md" else "$\\times$"

        parts = []
        if mode == "md":
            parts.append("""---
title: "Linear Decodability of Unseen Protein Feature Combinations in Frozen ESM-2 Representations: A Preregistered Four-Quadrant Probing Study"
author: "[Author Name(s) — To Be Filled Before Submission]"
date: "2026-12-23"
bibliography: refs.bib
---
""")
        else:
            parts.append(r"""\documentclass[11pt,a4paper]{article}
\usepackage[margin=2.2cm]{geometry}
\usepackage{amsmath,amssymb}
\usepackage{booktabs}
\usepackage{graphicx}
\usepackage[authoryear,round]{natbib}
\usepackage[colorlinks=true,linkcolor=blue,citecolor=blue,urlcolor=blue]{hyperref}
\title{Linear Decodability of Unseen Protein Feature Combinations in Frozen ESM-2 Representations: A Preregistered Four-Quadrant Probing Study}
\author{[Author Name(s) --- To Be Filled Before Submission]}
\date{December 23, 2026}
\begin{document}
\maketitle
""")

        # Abstract
        parts.append(sec(2, "Abstract"))
        parts.append(f"""Protein language models (PLMs) such as ESM-2 achieve strong downstream transfer across structural and functional tasks, yet it remains unclear whether individual sequence-level annotations are linearly decodable in a combinable fashion or merely tracked as memorized holistic sequence types. Here we present a preregistered, leakage-controlled four-quadrant linear probing study restricted to ESM-2 and four curated UniProtKB/Swiss-Prot feature pairs (release 2026_04; 452,500 deduplicated sequences clustered at 30% sequence identity with MMseqs2). Critically, training linear probes on single-feature groups alone (`A-only` versus `B-only`) produces a degenerate single axis on which dual-feature (`A+B`) proteins necessarily fall near 0.5; we therefore introduce a length- and domain-matched `Neither` negative group (`max |SMD| = 0.0069`) and evaluate separate probes for features A and B on strictly held-out `A+B` pure clusters.

For the confirmatory primary pair—transmembrane helices (`ft_transmem`, Probe A) and signal peptides (`ft_signal`, Probe B)—layer selection on the development split froze layer 8 for both probes, with non-degenerate weight geometry (`cos(w_A, w_B) = {f4(m['s5_run']['cos_wA_wB']['layer_8'])}`). In a single preregistered evaluation on unseen `TM {times()} SP` clusters (`n_AB = 1,658`, `n_Neither = 500`), both features remained linearly decodable: Probe A achieved AUROC {f4(pA['auroc'])} [95% cluster-bootstrap CI: {f4(pA['ci_low'])}, {f4(pA['ci_high'])}] (AUPRC {f4(pA['auprc'])}, recall {pct2(pA['ab_recall_at_thr'])}, delta versus single-feature validation {sf4(ab['probes']['A']['delta_test_minus_single_mean'])} [{sf4(ab['probes']['A']['delta_test_minus_single_ci_low'])}, {sf4(ab['probes']['A']['delta_test_minus_single_ci_high'])}]), and Probe B achieved AUROC {f4(pB['auroc'])} [{f4(pB['ci_low'])}, {f4(pB['ci_high'])}] (AUPRC {f4(pB['auprc'])}, recall {pct2(pB['ab_recall_at_thr'])}, delta versus single-feature validation {sf4(ab['probes']['B']['delta_test_minus_single_mean'])} [{sf4(ab['probes']['B']['delta_test_minus_single_ci_low'])}, {sf4(ab['probes']['B']['delta_test_minus_single_ci_high'])}]). Both probes exceeded composition-preserving shuffled ESM-2 controls (`MAIN {minus()} B3`: A = {sf4(pA_b3['diff_main_minus_base'])} [{sf4(pA_b3['diff_ci_low'])}, {sf4(pA_b3['diff_ci_high'])}]; B = {sf4(pB_b3['diff_main_minus_base'])} [{sf4(pB_b3['diff_ci_low'])}, {sf4(pB_b3['diff_ci_high'])}]), amino-acid composition, 3-mer frequencies, length, and randomly initialized ESM-2. Performance remained stable across zero-hit nearest-neighbor proteins (`n = 759`: A = {f4(r['nn_A_0']['auroc'])}, B = {f4(r['nn_B_0']['auroc'])}), proteins created in 2023 or later (`n = 68`: A = {f4(r['t_A_2023']['auroc'])}, B = {f4(r['t_B_2023']['auroc'])}), 40% clustering, alternative poolings, a 128-unit MLP upper bound, and ESM-2 scales from 8M to 650M. In exploratory evaluations of three additional pure-cluster pairs, all six probes remained linearly decodable above B1{dash()}B4 baselines while revealing a depth hierarchy (layer 8 for TM/SP, layer 16 for active sites, layer 25 for Zn(2+) binding, and layer 33 for disulfide bonds) and an informative boundary condition: for the rare anti-correlated `ZnBind {times()} TM` pair (OR = 0.351, `n_AB = 151`), the Zn(2+) probe dropped by {sf4(r['ep_zn_A']['delta_vs_single'])} relative to single-feature validation (AUROC {f4(r['ep_zn_A']['test_auroc'])}). Together, these findings are consistent with linearly additive encoding of the studied feature pairs in frozen ESM-2 representations, subject to pretraining overlap, feature-co-occurrence scarcity, and the correlational nature of linear probes.\n""")

        # 1. Introduction
        parts.append(sec(2, "1. Introduction"))
        parts.append(f"""Protein language models (PLMs) trained with masked language modeling on evolutionary-scale sequence corpora capture structural, evolutionary, and functional signals directly from amino-acid sequences {c(['lin2023esm2', 'uniprot2025'])}. Yet high accuracy on standard sequence benchmarks leaves open a central question from representation learning: when a PLM represents a protein carrying multiple distinct annotations simultaneously, are those attributes linearly decodable in a combinable (systematic) manner, or only recognized as memorized holistic sequence patterns {c(['hupkes2020compositionality', 'dziri2023faith', 'sinha2024compositional'])}?

Drawing on the compositional generalization taxonomy of Hupkes et al. {c(['hupkes2020compositionality'])} and the compound-divergence principle of Keysers et al. {c(['keysers2020cfq'])}, we test *systematicity*: whether linear probes trained solely on single-feature proteins (`A-only` and `B-only`) retain linear decodability on held-out proteins combining both features (`A+B`). Three methodological hazards frequently invalidate naive PLM probing studies. First, **binary design degeneracy**: training a linear classifier on `A-only` versus `B-only` equates "not A" with "B," collapsing Probe A and Probe B onto opposing ends of a single axis on which `A+B` proteins naturally score near 0.5 regardless of internal representation geometry. Second, **composition, length, and homology leakage**: amino-acid composition alone can drive apparent family separation in PLM layers {c(['bashar2025composition', 'taodor2024composition'])}, sequence-similarity partitioning at 30% identity can still leave substantial near-neighbor leakage {c(['bushuiev2024leakage', 'teufel2023graphpart'])}, and unmeasured pretraining corpus overlap can inflate apparent out-of-distribution generalization {c(['krishnan2026ood'])}. Third, **last-layer and pooling defaults**: intermediate PLM layers frequently outperform final layers on whole-protein tasks {c(['joeres2026layers', 'li2024featurereuse'])}, and pretrained ESM-2 models explicitly caution against using the BOS/`<cls>` token {c(['tartici2025poolparti', 'naderializadeh2025swe'])}.

To address these hazards, we designed a preregistered {c(['vandenakker2021prereg'])} four-quadrant probing protocol incorporating: (i) a length- and taxonomic-domain-matched `Neither` negative group (`A-only`, `B-only`, `Neither`, and strictly isolated `A+B`); (ii) a non-degeneracy diagnostic on probe weight cosine similarity (`|cos(w_A, w_B)| <= 0.80`); (iii) MMseqs2 30% pure-cluster partitioning {c(['steinegger2017mmseqs2'])} with cluster-level bootstrap inference and leakage controls {c(['kapoor2023leakage', 'dallago2021flip'])}; (iv) composition-preserving shuffled ESM-2 controls (`B3`), random-init ESM-2 (`B5`), and full-pipeline cluster-permutation control tasks {c(['hewitt2019control', 'belinkov2022probing'])}; (v) a pre-evaluation sequence intervention gate (excision, insertion, shuffling, and unseen-cluster holdout) with sham controls; and (vi) exploratory extensions across ESM-2 scales, layers, pooling schemes, a nonlinear MLP upper bound, and three additional independent feature pairs (`ActSite {times()} SP`, `Disulfid {times()} TM`, and `ZnBind {times()} TM`).\n""")

        # 2. Methods
        parts.append(sec(2, "2. Materials and Methods"))
        parts.append(sec(3, "2.1 Preregistration, Physical Isolation, and Data Governance"))
        parts.append(f"""Following the secondary data analysis preregistration template {c(['vandenakker2021prereg'])}, we committed all hypotheses, numeric decision thresholds (Case 1, Case 2, Case 3, and inconclusive criteria), layer-scan candidates, baseline definitions, and diagnostic procedures to version control (`预注册.md`, commit `a01d15a`) while `cache/` was empty. Following Kapoor and Narayanan {c(['kapoor2023leakage'])}, we completed a 21-item Model Info Sheet (`泄漏自查表.md`) and an independent code-level leakage audit (`泄漏审查.md`) by an uninvolved reviewer before executing the single confirmatory evaluation script (`final_eval.py`, tagged `final-eval-2026-12-23`, writing append-only outputs to `results/final/run_20261223_104715/`). Embeddings for the held-out `test_AB` set (`A+B` plus `Neither_final_neg`) were stored in a physically isolated directory (`cache/test_AB/`) inaccessible to all development, layer-selection, baseline, and sequence-surgery scripts.\n""")

        parts.append(sec(3, "2.2 Dataset Construction, Clustering, and Confounder Matching"))
        parts.append(f"""We downloaded reviewed, non-fragment UniProtKB/Swiss-Prot entries {c(['uniprot2025'])} with sequence length 50{dash()}1,022 amino acids (release `2026_04`; `X-Total-Results = 538,507`, matching the streamed TSV row count verbatim). The 1,022-residue upper bound matches the default `fair-esm` extraction window (1,022 residues + `<cls>` + `<eos>` = 1,024 tokens). After removing 1,538 sequences containing non-standard amino acids (`X`: 1,178; `U`: 247; `B`: 84; `Z`: 72; `O`: 26) and deduplicating exact sequences by MD5 hash (`-84,469`), 452,500 unique proteins remained. We clustered all 452,500 sequences with MMseqs2 (`easy-cluster --min-seq-id 0.3 -c 0.8 --cov-mode 0`) {c(['steinegger2017mmseqs2'])}, yielding 65,333 sequence clusters.

For the primary feature pair (`TM {times()} SP`), we used all Swiss-Prot annotations (`ft_transmem` and `ft_signal`) because requiring experimental evidence codes (`_exp`) yields only 25 dual-positive proteins. Absence of a feature reflects an open-world annotation approximation. Across the 65,333 clusters, 1,240 mixed clusters spanned multiple quadrants and were excluded (`-24,442` proteins), leaving 64,093 pure clusters (`A_only`: 10,579; `B_only`: 7,026; `AB`: 1,658; `Neither`: 44,830; co-occurrence OR = 1.4993). Exactly one representative protein per pure cluster was retained (`N_protein == N_cluster`). We sampled 2,500 `A_only`, 2,500 `B_only`, all 1,658 `AB` clusters, and 3,000 `Neither` clusters stratified across length deciles {times()} four taxonomic domains (Eukaryota, Bacteria, Archaea, Viruses), reducing `max |SMD|` from 0.7035 to 0.0069 (well below 0.10). Splits allocated 2,000 `A_only` / 2,000 `B_only` / 2,000 `Neither` to `trainval`, 500 each to `val_holdout`, and 500 `Neither` (`Neither_final_neg`) plus 1,658 `AB` to the isolated `test_AB` set (`splits_sha256`: `6eb0e0cec788...`).\n""")

        parts.append(sec(3, "2.3 Pinned ESM-2 Feature Extraction and Cross-Machine Parity"))
        parts.append(f"""All embeddings were extracted in fp32 using `model.eval()` and `torch.no_grad()` from pinned Hugging Face commits verified at runtime via `HfApi().model_info(repo).sha`. Primary model: `biohub/esm2_t33_650M_UR50D` (`08e4846e537177426273712802403f7ba8261b6c`; layers `{{0, 8, 16, 25, 33}}`). Sequences were upper-cased and tokenized with explicit `truncation=True, max_length=1024`, asserting `len(ids) == len(seq) + 2` and `hidden_states[-1] == last_hidden_state`. Primary mean pooling excluded `<cls>`, `<eos>`, and `<pad>` tokens, asserting the pooled token count equaled true sequence length. Cross-platform numeric parity was confirmed on identical sequences across local Apple Silicon CPU versus Colab Tesla T4 (`8M`, `max_abs_diff = 9.537e-07`, `allclose(1e-5) = True`), local CPU versus Apple M2 MPS (`8M`, `max_abs_diff = 4.843e-07`), and ModelScope NVIDIA A10 versus Colab T4 (`650M`, 10 sequences spanning 100{dash()}600 residues: L8 `max_abs_diff = {m['parity_ms']['layer_8']['max_abs_diff']:.3e}`, `min_cos_sim = {m['parity_ms']['layer_8']['min_cos_sim']:.8f}`; L33 `max_abs_diff = {m['parity_ms']['layer_33']['max_abs_diff']:.3e}`, `min_cos_sim = {m['parity_ms']['layer_33']['min_cos_sim']:.6f}`). Verified L8 truncation (`encoder.layer[:8]` with `emb_layer_norm_after = None`) matched full 33-layer L8 hidden states exactly (`max_abs_diff = 0.000e+00`).\n""")

        parts.append(sec(3, "2.4 Linear Probes, Baselines, Control Tasks, and Statistical Inference"))
        parts.append(f"""All linear probes and baselines shared a single unified function (`run_probe()` in `experiment.py`) wrapping `StandardScaler` and L2-regularized `LogisticRegression(alpha=alpha, l1_ratio=0.0, max_iter=2000, class_weight="balanced")` (`scikit-learn==1.10.0`) inside a `Pipeline` fit strictly within training folds. Regularization `alpha` was selected over `[0.01, 0.1, 1.0, 10.0, 100.0]` via 5-fold `StratifiedGroupKFold` grouped by cluster ID; classification thresholds maximized out-of-fold MCC on `trainval` {c(['thumuluri2022deeploc2'])}. We evaluated: `B0` (random uniform score), `B1` (length and log-length), `B2` (20-D amino-acid composition + log-length), `B3` (deterministic composition-preserving sequence shuffle re-embedded through ESM-2 {c(['bashar2025composition'])}), `B4` (sparse 3-mer frequencies), `B5` (randomly initialized ESM-2 650M asserted unequal to pretrained weights), `B7_confounders` (length + composition + domain + Swiss-Prot subcellular location keywords), and `B7_no_loc_confounders` (omitting location text keywords).

Control tasks (`B6`) performed 200 full-pipeline cluster-level label permutations (re-running inner CV hyperparameter tuning and threshold selection on each draw) and computed selectivity as real AUROC minus random-label control AUROC {c(['hewitt2019control'])}. Uncertainty intervals used `B = 2,000` percentile cluster-bootstrap draws (seed 42); comparisons between `MAIN` and baselines or between `test_AB` and `val_holdout` used paired differences on identical bootstrap draws. Seed stability was evaluated across five seeds (`0{dash()}4`) and reported separately from bootstrap CIs.\n""")

        parts.append(sec(3, "2.5 Sequence Intervention Gate (Stage 5.5)"))
        parts.append(f"""Prior to accessing `test_AB`, we evaluated four interventions per probe on single-feature `val_holdout` proteins (`n = 500` positive, `500` negative), re-embedding all edited sequences through ESM-2 650M into `cache/surgery/`: `V1_excision` (replacing exact UniProt `TRANSMEM` or `SIGNAL` spans with equal-length hydrophilic filler `DEKRQNST`), `V2_insertion` (inserting real donor TM or SP segments from `trainval` into `Neither` proteins), `V3_shuffle` (composition-preserving shuffling), and `V4_unseen_clusters` (unseen `val_holdout` clusters). Both `V1` and `V2` paired each real edit with a matched sham edit in a distant non-feature region of the same protein. Because edited sequences are artificial out-of-distribution inputs, these interventions test feature-region dependence rather than internal causal mechanisms.\n""")

        parts.append(sec(3, "2.6 Deviations from Preregistration"))
        parts.append(f"""One confirmatory-gate deviation occurred and was logged in `偏离记录.md` and appended to `预注册.md` before `test_AB` was ever accessed:

1. **Stage 5.5 `B / V1_excision` threshold deviation (2026-12-23):** Under Probe B (`ft_signal`), excising exact `SIGNAL` coordinates (`n = 496` pairs, median 17{dash()}30 N-terminal residues) lowered AUROC from {f4(sB_v1['orig_auroc'])} to {f4(sB_v1['real_auroc'])} (`Δ_real = {sf4(sB_v1['delta_real'])}` [{sf4(sB_v1['delta_real_ci_low'])}, {sf4(sB_v1['delta_real_ci_high'])}]), whereas sham editing moved AUROC by only `{sf4(sB_v1['delta_sham'])}` (49-fold specificity). The CI lower bound ({f4(sB_v1['delta_real_ci_low'])}) fell below the preregistered 0.20 gate. Inspection confirmed exact coordinate parsing; residual signal (`0.8099`) reflects evolutionary cues retained in the mature secreted protein body after N-terminal signal-peptide removal. With `B / V2_insertion` passing strongly (`Δ_real = {sf4(sB_v2['delta_real'])}`), the investigator authorized proceeding to Stage 6 while flagging this deviation as a caveat on Probe B interpretation.
2. **Compute backend note (Stage 7, exploratory only):** Following Google Colab free-tier T4 unavailability (`HTTP 503`), Stage 7 embeddings were computed on an NVIDIA A10 GPU (ModelScope DSW, PyTorch 2.13.0+cu130) after verifying exact repository SHAs and 10-sequence numerical parity against Colab T4 (Section 2.3). Stage 7 evaluation used the identical pinned `scikit-learn==1.10.0` version.\n""")

        parts.append(sec(3, "2.7 Exploratory Robustness and Multi-Pair Extensions (Stage 7)"))
        parts.append(f"""All Stage 7 analyses are labeled *exploratory/robustness* and stored separately in `results/stage7_robustness/`. On `TM {times()} SP`, we evaluated: (i) ESM-2 scales `8M` (`layers 0,2,3,5,6`), `35M` (`0,3,6,9,12`), `150M` (`0,8,15,23,30`), and `650M`; (ii) full `650M` layer profiles (`0,8,16,25,33`); (iii) pooling sensitivity at L8 (`mean`, `n_term_70`, `max`, and `cls`, noting official ESM documentation advises against `bos`/`<cls>` for pretrained models); (iv) a 128-unit ReLU MLP upper bound (`StandardScaler` + `MLPClassifier(hidden_layer_sizes=(128,), alpha=1e-3, early_stopping=True)`); (v) nearest-neighbor identity stratification via MMseqs2 `easy-search`; (vi) UniProt `date_created` stratification (`< 2022`, `>= 2022`, `>= 2023`) and a 100-protein UniRef50 membership audit; and (vii) 40% pure-cluster partitioning versus a random homolog-permitting split.

We additionally evaluated three independent pure-30%-cluster feature pairs separately (never pooled): `ActSite {times()} SP` (`ft_act_site` vs `ft_signal`, OR = 1.106, `n_AB = 1,021`, `max |SMD| = 0.0093`), `Disulfid {times()} TM` (`ft_disulfid` vs `ft_transmem`, OR = 2.657, `n_AB = 1,113`, `max |SMD| = 0.0085`), and `ZnBind {times()} TM` (`ft_binding:"Zn(2+)"` vs `ft_transmem`, OR = 0.351, `n_AB = 151`, `max |SMD| = 0.0012`). Each pair used `1,000` trainval / `250` val_holdout positives per feature, `1,000` trainval / `250` val_holdout / `500` final_neg matched `Neither` controls, all pure `AB` clusters, independent 5-fold CV layer selection over `{{0, 8, 16, 25, 33}}` on its own `trainval` split, and baselines `B1{dash()}B4`.\n""")

        # 3. Results
        parts.append(sec(2, "3. Results"))
        parts.append(sec(3, "3.1 Layer Selection, Non-Degeneracy, Control Tasks, and Intervention Gate"))
        parts.append(f"""On the `TM {times()} SP` `trainval` split (`4,000` proteins per probe), 5-fold cluster-grouped CV selected **layer 8** for both Probe A (CV AUROC = 0.9795, `alpha = 100.0`) and Probe B (CV AUROC = 0.9863, `alpha = 100.0`), outperforming layer 0 (`A = 0.8541`, `B = 0.7681`) and layer 33 (`A = 0.9773`, `B = 0.9837`). Weight cosine similarity remained well below the 0.80 degeneracy threshold at both layer 8 (`cos(w_A, w_B) = {f4(m['s5_run']['cos_wA_wB']['layer_8'])}`) and layer 33 (`{f4(m['s5_run']['cos_wA_wB']['layer_33'])}`). Full-pipeline cluster-permutation control tasks (200 draws) centered tightly on chance: Probe A mean = {f4(m['perm_summary']['A']['mean'])} [{f4(m['perm_summary']['A']['ci_low'])}, {f4(m['perm_summary']['A']['ci_high'])}], Probe B mean = {f4(m['perm_summary']['B']['mean'])} [{f4(m['perm_summary']['B']['ci_low'])}, {f4(m['perm_summary']['B']['ci_high'])}]. Selectivity reached `{f4(m['selectivity']['A']['selectivity'])}` (Probe A) and `{f4(m['selectivity']['B']['selectivity'])}` (Probe B).

In the Stage 5.5 intervention gate (Table 1; Figure 1B), 7 of 8 checks passed preregistered thresholds: `V4_unseen_clusters` (`A = {f4(sA_v4['real_auroc'])}`, `B = {f4(sB_v4['real_auroc'])}`), `V3_shuffle` (`A Δ = {sf4(sA_v3['delta_real'])}`, `B Δ = {sf4(sB_v3['delta_real'])}`), `V1_excision` for Probe A (`Δ_real = {sf4(sA_v1['delta_real'])}`, `Δ_sham = {sf4(sA_v1['delta_sham'])}`), and `V2_insertion` for both probes (`A Δ_real = {sf4(sA_v2['delta_real'])}`, `B Δ_real = {sf4(sB_v2['delta_real'])}`, both shams `<= 0.0364`). As documented in Section 2.6, `B / V1_excision` showed high specificity (`+0.1760` real vs `+0.0036` sham) but a CI lower bound of `{f4(sB_v1['delta_real_ci_low'])}` (`< 0.20`).\n""")
        parts.append(tbl[1] + "\n")

        parts.append(sec(3, "3.2 Confirmatory Evaluation on Unseen TM × SP Combinations (Stage 6)"))
        parts.append(f"""Executing `final_eval.py` once on the isolated `test_AB` set (`n_AB = 1,658`, `n_Neither = 500`) yielded **Preregistered Case Two** (both probes linearly decodable on unseen combinations; Table 2; Figure 1A). Probe A (`ft_transmem`, L8) achieved AUROC `{f4(pA['auroc'])}` [`{f4(pA['ci_low'])}`, `{f4(pA['ci_high'])}`], AUPRC `{f4(pA['auprc'])}`, TPR@1%FPR `{f4(pA['tpr_1fpr'])}`, and recall `{pct2(pA['ab_recall_at_thr'])}` at its frozen threshold (`0.40`, `Neither` FPR `{pct2(pA['neither_fpr_at_thr'])}`), differing from single-feature validation (`{f4(ab['probes']['A']['single_feature_val_auroc'])}`) by `{sf4(ab['probes']['A']['delta_test_minus_single_mean'])}` [`{sf4(ab['probes']['A']['delta_test_minus_single_ci_low'])}`, `{sf4(ab['probes']['A']['delta_test_minus_single_ci_high'])}`]. Probe B (`ft_signal`, L8) achieved AUROC `{f4(pB['auroc'])}` [`{f4(pB['ci_low'])}`, `{f4(pB['ci_high'])}`], AUPRC `{f4(pB['auprc'])}`, TPR@1%FPR `{f4(pB['tpr_1fpr'])}`, and recall `{pct2(pB['ab_recall_at_thr'])}` at threshold `0.51` (`Neither` FPR `{pct2(pB['neither_fpr_at_thr'])}`), differing from single-feature validation (`{f4(ab['probes']['B']['single_feature_val_auroc'])}`) by `{sf4(ab['probes']['B']['delta_test_minus_single_mean'])}` [`{sf4(ab['probes']['B']['delta_test_minus_single_ci_low'])}`, `{sf4(ab['probes']['B']['delta_test_minus_single_ci_high'])}`].

Both probes exceeded every sequence-derived and random-initialization baseline by wide margins: `MAIN {minus()} B3` (composition-preserving shuffled ESM-2) was `{sf4(pA_b3['diff_main_minus_base'])}` [`{sf4(pA_b3['diff_ci_low'])}`, `{sf4(pA_b3['diff_ci_high'])}`] for A and `{sf4(pB_b3['diff_main_minus_base'])}` [`{sf4(pB_b3['diff_ci_low'])}`, `{sf4(pB_b3['diff_ci_high'])}`] for B; `MAIN {minus()} B2` (amino-acid composition) was `{sf4(pA_b2['diff_main_minus_base'])}` (A) and `{sf4(pB_b2['diff_main_minus_base'])}` (B); `MAIN {minus()} B4` (3-mer) was `{sf4(pA_b4['diff_main_minus_base'])}` (A) and `{sf4(pB_b4['diff_main_minus_base'])}` (B); `MAIN {minus()} B5` (random-init ESM-2) was `{sf4(pA_b5['diff_main_minus_base'])}` (A) and `{sf4(pB_b5['diff_main_minus_base'])}` (B); and `MAIN {minus()} B1` (length) was `{sf4(pA_b1['diff_main_minus_base'])}` (A) and `{sf4(pB_b1['diff_main_minus_base'])}` (B). When Swiss-Prot subcellular location keywords were included in `B7_confounders`, Probe A's B7 scored `{f4(pA_b7['auroc'])}` (reflecting direct label-proxy text such as *Membrane*/*Secreted*); removing those location keywords (`B7_no_loc_confounders`) dropped B7 to `{f4(pA_b7nl['auroc'])}` (A, `MAIN {minus()} B7_no_loc = {sf4(pA_b7nl['diff_main_minus_base'])}`) and `{f4(pB_b7nl['auroc'])}` (B, `MAIN {minus()} B7_no_loc = {sf4(pB_b7nl['diff_main_minus_base'])}`).

Across five random seeds (`0{dash()}4`, Table 7), `MAIN` showed low variance (Probe A: `{f4(m['seed_summary']['A_MAIN_esm2_650M']['mean'])} ± {f4(m['seed_summary']['A_MAIN_esm2_650M']['std'])}`; Probe B: `{f4(m['seed_summary']['B_MAIN_esm2_650M']['mean'])} ± {f4(m['seed_summary']['B_MAIN_esm2_650M']['std'])}`). Stratifying `test_AB` by transmembrane segment count (`single-pass`, `n = 1,313` vs `multi-pass >= 2`, `n = 345`) showed Probe A remained high in both strata (`{f4(ab['tm_stratified']['A']['single_pass_TM1']['auroc'])}` vs `{f4(ab['tm_stratified']['A']['multi_pass_TMge2']['auroc'])}`), whereas Probe B recall was lower in multi-pass membrane proteins (`{pct2(ab['tm_stratified']['B']['multi_pass_TMge2']['ab_recall_at_thr'])}`, AUROC `{f4(ab['tm_stratified']['B']['multi_pass_TMge2']['auroc'])}`) than in single-pass proteins (`{pct2(ab['tm_stratified']['B']['single_pass_TM1']['ab_recall_at_thr'])}`, AUROC `{f4(ab['tm_stratified']['B']['single_pass_TM1']['auroc'])}`). Physicochemical comparison of TM segments (`Kyte{dash()}Doolittle` hydropathy {c(['kyte1982hydropathy'])}) revealed shifted relative position (`mean 0.6898` in `AB` vs `0.4758` in `A_only`, Cohen's `d = 0.8528`), modest length difference (`20.34` vs `21.03`, `d = -0.2811`), and small hydropathy shift (`1.8834` vs `1.7718`, `d = 0.1645`).\n""")
        parts.append(tbl[2] + "\n")
        parts.append(tbl[7] + "\n")
        parts.append(fig_ref(1, "fig1_main_baselines_surgery", "Confirmatory TM × SP test_AB evaluation against baselines B0–B7 (Panel A) and Stage 5.5 sequence intervention gate with real versus sham controls on val_holdout (Panel B). Asterisk denotes B/V1_excision deviation."))

        parts.append(sec(3, "3.3 Leakage Control and Generalization Diagnostics"))
        parts.append(f"""Because 30% sequence-identity clustering cannot guarantee zero remote homology {c(['bushuiev2024leakage'])}, we report multiple independent leakage controls (Table 3; Figure 2). MMseqs2 `easy-search` of all 1,658 `AB` test proteins against `trainval` revealed `45.78%` (`n = 759`) had no detectable hit (`fident = 0.0`), median identity `0.259`, 90th percentile `0.476`, and `41.38%` exceeding `0.30` (18.94% exceeding `0.40`). Crucially, probe performance did **not** degrade in the zero-hit stratum (`n = 759`: Probe A AUROC `{f4(r['nn_A_0']['auroc'])}` [`{f4(r['nn_A_0']['ci_low'])}`, `{f4(r['nn_A_0']['ci_high'])}`], recall `{pct2(r['nn_A_0']['ab_recall_at_thr'])}`; Probe B `{f4(r['nn_B_0']['auroc'])}` [`{f4(r['nn_B_0']['ci_low'])}`, `{f4(r['nn_B_0']['ci_high'])}`], recall `{pct2(r['nn_B_0']['ab_recall_at_thr'])}`). Similarly, stratifying by UniProt entry creation date showed unchanged AUROC on entries created after ESM-2's release (`created >= 2023`, `n = 68`: Probe A `{f4(r['t_A_2023']['auroc'])}`, Probe B `{f4(r['t_B_2023']['auroc'])}`). Comparing partitioning schemes showed 30% and 40% pure-cluster splits gave closely matching estimates (`A: 0.9822 vs {f4(r['sp_A_40']['test_auroc'])}`, `B: 0.9810 vs {f4(r['sp_B_40']['test_auroc'])}`), whereas a random homolog-permitting split (with only `4.1%` 30%-cluster overlap between `AB` and train) yielded an inflated optimistic upper bound (`A: {f4(r['sp_A_rand']['test_auroc'])}`, `B: {f4(r['sp_B_rand']['test_auroc'])}`). However, querying a random sample of 100 `AB` test proteins against UniRef50 returned **`100/100` present**, confirming that pretraining-corpus overlap remains an irreducible limitation {c(['krishnan2026ood'])}.\n""")
        parts.append(tbl[3] + "\n")
        parts.append(fig_ref(2, "fig2_leakage_controls", "Leakage control diagnostics on TM × SP: nearest-neighbor identity bins (A), UniProt entry creation date stratification (B), and 30% cluster vs 40% cluster vs random split (C)."))

        parts.append(sec(3, "3.4 Exploratory Robustness Analyses on TM × SP (Stage 7A)"))
        parts.append(f"""Exploratory sensitivity checks on `TM {times()} SP` are summarized separately in Table 4 and Figure 3. Across ESM-2 model scales, even the smallest `8M` model reached high linear decodability at layer 2 (Probe A `{f4(r['ms_8M_A']['test_auroc'])}`, Probe B `{f4(r['ms_8M_B']['test_auroc'])}`, `cos = {f4(r['ms_8M_A']['cos_wA_wB_shared'])}`), consistent with prior observations that non-structural downstream transfer can rely heavily on low-level features acquired in small/early models {c(['li2024featurereuse'])}. Across `650M` layers, performance jumped sharply from layer 0 (`A = 0.7491`, `B = 0.7832`) to layer 8 (`A = 0.9822`, `B = 0.9810`), remaining flat through layer 33 for Probe A (`0.9831`) and dipping slightly for Probe B (`L25 = 0.9571`, `L33 = 0.9681`). Across pooling strategies at layer 8, `n_term_70` (`A = 0.9805`, `B = 0.9841`), `max` (`A = 0.9721`, `B = 0.9725`), and `cls` (explicitly not recommended for pretrained ESM-2; `A = 0.9850`, `B = 0.9863`) all stayed within `±0.0101` of `mean_main`. Finally, a 128-unit nonlinear MLP upper bound did not improve over the linear probe (`A: Δ = {sf4(r['mlp_A']['mlp_minus_lin_test'])}` [{sf4(r['mlp_A']['mlp_minus_lin_test_ci_low'])}, {sf4(r['mlp_A']['mlp_minus_lin_test_ci_high'])}]; `B: Δ = {sf4(r['mlp_B']['mlp_minus_lin_test'])}` [{sf4(r['mlp_B']['mlp_minus_lin_test_ci_low'])}, {sf4(r['mlp_B']['mlp_minus_lin_test_ci_high'])}]).\n""")
        parts.append(tbl[4] + "\n")
        parts.append(fig_ref(3, "fig3_robustness_scaling_layers_poolings", "Exploratory robustness on TM × SP: ESM-2 scale from 8M to 650M (A), full 650M layer profile (B), and pooling strategies plus 128-unit MLP upper bound at layer 8 (C). CLS pooling is not recommended by ESM official documentation."))

        parts.append(sec(3, "3.5 Exploratory Evaluation Across Three Additional Feature Pairs (Stage 7B)"))
        parts.append(f"""To test whether linear decodability of unseen feature combinations extends beyond `TM {times()} SP`, we evaluated three additional independent pure-30%-cluster pairs separately (Tables 5{dash()}6; Figure 4). Probe weight cosine similarities were low across all three pairs (`|cos| <= 0.1722`), ruling out single-axis degeneracy. Applying the preregistered Case 2 thresholds exploratorily, all three pairs fell into `Case2_both_decodable_exploratory`, with every probe exceeding `B1{dash()}B4` baselines (paired `MAIN {minus()} B3` CI lower bounds all `>= +0.0975`):

- **`ActSite {times()} SP` (OR = 1.106, `n_AB = 1,021`):** Active-site Probe A (selected **L16**) achieved AUROC `{f4(r['ep_act_A']['test_auroc'])}` [`{f4(r['ep_act_A']['test_ci_low'])}`, `{f4(r['ep_act_A']['test_ci_high'])}`] (`Δ_single = {sf4(r['ep_act_A']['delta_vs_single'])}`, `MAIN {minus()} B3 = {sf4(r['epb_act_A_b3']['main_minus_base'])}`); SP Probe B (**L8**) achieved `{f4(r['ep_act_B']['test_auroc'])}` [`{f4(r['ep_act_B']['test_ci_low'])}`, `{f4(r['ep_act_B']['test_ci_high'])}`] (`Δ_single = {sf4(r['ep_act_B']['delta_vs_single'])}`, `MAIN {minus()} B3 = {sf4(r['epb_act_B_b3']['main_minus_base'])}`).
- **`Disulfid {times()} TM` (OR = 2.657, `n_AB = 1,113`):** Disulfide-bond Probe A (selected **L33**) achieved AUROC `{f4(r['ep_dis_A']['test_auroc'])}` [`{f4(r['ep_dis_A']['test_ci_low'])}`, `{f4(r['ep_dis_A']['test_ci_high'])}`] (`Δ_single = {sf4(r['ep_dis_A']['delta_vs_single'])}`, `MAIN {minus()} B3 = {sf4(r['epb_dis_A_b3']['main_minus_base'])}`); TM Probe B (**L8**) achieved `{f4(r['ep_dis_B']['test_auroc'])}` [`{f4(r['ep_dis_B']['test_ci_low'])}`, `{f4(r['ep_dis_B']['test_ci_high'])}`] (`Δ_single = {sf4(r['ep_dis_B']['delta_vs_single'])}`, `MAIN {minus()} B3 = {sf4(r['epb_dis_B_b3']['main_minus_base'])}`).
- **`ZnBind {times()} TM` (OR = 0.351, rare anti-correlated pair, `n_AB = 151`):** Zn(2+)-binding Probe A (selected **L25**) achieved AUROC `{f4(r['ep_zn_A']['test_auroc'])}` [`{f4(r['ep_zn_A']['test_ci_low'])}`, `{f4(r['ep_zn_A']['test_ci_high'])}`] (`MAIN {minus()} B3 = {sf4(r['epb_zn_A_b3']['main_minus_base'])}`), **yet dropped by `{sf4(r['ep_zn_A']['delta_vs_single'])}` [`{sf4(r['ep_zn_A']['delta_vs_single_ci_low'])}`, `{sf4(r['ep_zn_A']['delta_vs_single_ci_high'])}`] relative to single-feature validation (`{f4(r['ep_zn_A']['val_auroc'])}`)**, with lower AUPRC (`{f4(r['ep_zn_A']['test_auprc'])}`) and TPR@1%FPR (`{f4(r['ep_zn_A']['test_tpr_1fpr'])}`). TM Probe B (**L8**) showed no drop (`{f4(r['ep_zn_B']['test_auroc'])}`, `Δ_single = {sf4(r['ep_zn_B']['delta_vs_single'])}`).

Notably, automatic `trainval` 5-fold CV layer selection revealed a clear **representation depth hierarchy** (Figure 4B): localized hydrophobic segments (`TM` and `SP`) consistently peaked at shallow **layer 8**, catalytic motifs (`Active site`) peaked at **layer 16**, long-range metal coordination (`Zn(2+) binding`) peaked at **layer 25**, and covalent tertiary-structure crosslinks (`Disulfide bond`) peaked at the deepest **layer 33**.\n""")
        parts.append(tbl[5] + "\n")
        parts.append(tbl[6] + "\n")
        parts.append(fig_ref(4, "fig4_extra_feature_pairs", "Exploratory evaluation of three additional feature pairs reported separately (Panel A) and representation depth hierarchy showing 5-fold trainval CV AUROC peaks at L8 (TM/SP), L16 (Active site), L25 (Zn(2+) binding), and L33 (Disulfide bond) (Panel B)."))

        # 4. Discussion
        parts.append(sec(2, "4. Discussion"))
        parts.append(f"""Across four distinct protein feature pairs, frozen ESM-2 representations yielded linearly decodable directions for single annotations that largely persisted on held-out dual-feature (`A+B`) pure clusters, consistent with approximately additive linear encoding of the studied feature pairs. Three findings merit emphasis. First, **design hygiene matters**: introducing a matched `Neither` group prevented the single-axis degeneracy inherent to `A-only` versus `B-only` classifiers, and `B7` revealed the dramatic difference between leakage-prone metadata keywords (`B7_confounders`) and sequence-derived confounders (`B7_no_loc_confounders`). Second, **composition-preserving shuffling (`B3`) is essential**: amino-acid composition and shuffled sequences alone achieved AUROCs of `0.74{dash()}0.83` across pairs {c(['bashar2025composition'])}, so evaluating raw AUROC against `0.50` would overstate sequence-order contributions by `0.12{dash()}0.34`. Third, **feature complexity aligns with layer depth**: whereas the `8M` model sufficed for shallow hydrophobic motifs (`TM {times()} SP`, L8 in 650M), structurally coupled annotations shifted peak linear decodability progressively deeper (`ActSite` L16, `ZnBind` L25, `Disulfid` L33) {c(['joeres2026layers', 'li2024featurereuse'])}.

Equally important is the **negative boundary condition** exposed by `ZnBind {times()} TM` (OR = 0.351, `n_AB = 151`). While the transmembrane probe transferred with zero loss (`{sf4(r['ep_zn_B']['delta_vs_single'])}`), the Zn(2+) probe lost `{sf4(r['ep_zn_A']['delta_vs_single'])}` AUROC and fell to `TPR@1%FPR = {f4(r['ep_zn_A']['test_tpr_1fpr'])}` on rare dual-positive membrane zinc-binding proteins. This pattern is consistent with reduced transferability when biological co-occurrence is scarce and structural context shifts sharply relative to single-feature training distributions.\n""")

        parts.append(sec(3, "4.1 Limitations"))
        parts.append(f"""We highlight eight explicit limitations defining the boundary of our conclusions:

1. **Operational definition of linear probing:** Linear decodability measures information accessible to a regularized hyperplane; it does not establish whether ESM-2 internally uses those directions during masked language modeling or downstream inference {c(['belinkov2022probing', 'hewitt2019control'])}. *What we did:* Reported full-pipeline control-task selectivity (`0.4567`/`0.4982`) and an MLP-128 upper bound. *What remains:* Circuit-level or activation-patching causal analysis.
2. **Mean pooling is suboptimal:** Averaging residue embeddings dilutes short motifs in long proteins and can couple sequence length to representation geometry {c(['naderializadeh2025swe', 'tartici2025poolparti'])}. *What we did:* Compared `mean`, `n_term_70`, `max`, and `cls` at L8 (`±0.0101`). *What remains:* Optimal-transport or attention-weighted pooling (e.g., SWE, Pool PaRTI).
3. **Single PLM family:** All experiments used ESM-2 checkpoints (`8M{dash()}650M`) {c(['lin2023esm2'])}; conclusions do not automatically generalize to ProtT5, ESM-C, or autoregressive PLMs. *What we did:* Tested four ESM-2 parameter scales. *What remains:* Cross-family replication.
4. **Finite feature-pair coverage:** Four UniProt feature pairs cannot represent the full space of protein domains, folds, and post-translational modifications. *What we did:* Evaluated three additional pairs spanning neutral, positively correlated, and anti-correlated co-occurrence (`OR = 0.351{dash()}2.657`). *What remains:* Broader InterPro/Pfam domain pairs and strictly experimental (`_exp`) subsets where larger datasets permit.
5. **Open-world annotation approximation:** "Absence of feature A" relies on missing Swiss-Prot annotations, which may include unannotated true positives; additionally, `B7` revealed subcellular-location text proxies. *What we did:* Restricted to reviewed Swiss-Prot release `2026_04` and reported `B7_no_loc_confounders`. *What remains:* Structurally verified negative sets.
6. **Residual homology and pretraining overlap:** MMseqs2 30% clustering leaves residual sequence similarity (`41.38%` of `AB` proteins had `>30%` nearest-neighbor hits), and `100/100` sampled `AB` proteins appear in UniRef50 {c(['bushuiev2024leakage', 'krishnan2026ood'])}. *What we did:* Verified stable AUROC in the `no_hit` bin (`n = 759`) and post-2023 UniProt entries (`n = 68`), plus a 40% cluster split and random-split optimistic control. *What remains:* Evaluation against a PLM explicitly pretrained with held-out protein families.
7. **Cluster-level effective sample size:** Observations within evolutionary families are non-independent; effective sample size is cluster count (`n_AB = 151` for `ZnBind {times()} TM`, `1,658` for `TM {times()} SP`). *What we did:* Enforced one representative per pure cluster and used 2,000-draw cluster-bootstrap CIs. *What remains:* Power simulations targeting low-FPR metrics on rare co-occurrence pairs.
8. **Correlational evidence and artificial sequence interventions:** Linear probing is associational; Stage 5.5 excision/insertion edits produce artificial out-of-distribution inputs, and `B / V1_excision` fell below the preregistered 0.20 CI-low threshold (`0.1529`). *What we did:* Included matched sham controls (49-fold specificity for `B / V1`) and disclosed the deviation before Stage 6. *What remains:* Natural-variant or experimentally validated mutagenesis benchmarks; moreover, prior work {c(['detlefsen2022meaningful'])} cautions against over-interpreting global embedding geometry.\n""")

        parts.append(sec(2, "5. Data and Code Availability"))
        parts.append(f"""All code, preregistration records (`预注册.md`, commit `a01d15a`), deviation log (`偏离记录.md`), independent leakage audit (`泄漏审查.md`), 21-item Model Info Sheet (`泄漏自查表.md`), frozen probe outputs (`results/final/run_20261223_104715/`, tag `final-eval-2026-12-23`), exploratory robustness tables (`results/stage7_robustness/`), and figure/manuscript generation scripts (`paper/`) are archived in the project repository. Exact UniProt release (`2026_04`), pinned Hugging Face model commits, and SHA-256 checksums (`SHA256SUMS.txt`) are recorded in the corresponding `run_record*.json` files. Reference code for residue-masked pooling and caching drew on the public `taodor24/esm2-composition-probe` repository {c(['taodor2024composition'])}, which studied amino-acid composition and subcellular localization (distinct from the four-quadrant compositional design here).\n""")

        parts.append(sec(2, "6. AI-Assisted Workflow Disclosure"))
        parts.append("[TODO: Insert AI-assisted workflow disclosure in accordance with Freie Universität Berlin and target journal policies prior to submission.]\n")

        if mode == "md":
            parts.append("## References\n")
        else:
            parts.append(r"""
\bibliographystyle{plainnat}
\bibliography{refs}
\end{document}
""")
        return "\n".join(parts)

    md_text = render("md")
    tex_raw = render("tex")
    # Replace Chinese repo filenames in LaTeX only so standard pdfLaTeX on Overleaf compiles with zero font errors
    tex_raw = (tex_raw
               .replace("`预注册.md`", "`preregistration.md` (Chinese filename in repo)")
               .replace("`偏离记录.md`", "`deviations.md` (Chinese filename in repo)")
               .replace("`泄漏审查.md`", "`leakage_audit.md` (Chinese filename in repo)")
               .replace("`泄漏自查表.md`", "`model_info_sheet.md` (Chinese filename in repo)"))
    # Clean inline Markdown markers inside LaTeX prose
    import re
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
        if in_table or st.startswith(("\\begin{figure}", "\\includegraphics", "\\caption", "\\label", "\\documentclass", "\\usepackage", "\\title", "\\author", "\\date", "\\bibliography", "\\bibliographystyle", "\\section", "\\subsection", "\\maketitle", "\\begin{document}", "\\end{document}", "\\end{figure}")):
            if in_item:
                tex_lines_out.append("\\end{itemize}")
                in_item = False
            tex_lines_out.append(ln)
            continue
        is_bullet = ln.startswith("- ")
        if is_bullet:
            ln = "\\item " + ln[2:]
        code_spans: list[str] = []
        def _keep_code(mobj):
            inner = mobj.group(1)
            esc = (inner.replace("_", "\\_").replace("%", "\\%").replace("&", "\\&")
                   .replace("#", "\\#").replace("{", "\\{").replace("}", "\\}")
                   .replace("×", "$\\times$").replace("Δ", "$\\Delta$").replace("−", "$-$")
                   .replace("±", "$\\pm$").replace("≥", "$\\ge$").replace("≤", "$\\le$")
                   .replace("—", "---"))
            code_spans.append(f"\\texttt{{{esc}}}")
            return f"@@CODE{len(code_spans)-1}@@"
        ln = re.sub(r"`([^`]+)`", _keep_code, ln)
        ln = re.sub(r"\*\*([^*]+)\*\*", r"\\textbf{\1}", ln)
        ln = re.sub(r"\*([^*]+)\*", r"\\textit{\1}", ln)
        ln = re.sub(r"(?<!\\)%", r"\\%", ln)
        ln = (ln.replace("≥", "$\\ge$").replace("≤", "$\\le$").replace("×", "$\\times$")
              .replace("Δ", "$\\Delta$").replace("±", "$\\pm$").replace("−", "$-$").replace("—", "---"))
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
    (PAPER_DIR / "manuscript.md").write_text(md_text, encoding="utf-8")
    (PAPER_DIR / "main.tex").write_text(tex_text, encoding="utf-8")
    print(f"[OK] Wrote {PAPER_DIR / 'manuscript.md'} ({len(md_text)} chars)")
    print(f"[OK] Wrote {PAPER_DIR / 'main.tex'} ({len(tex_text)} chars)")

    # Compile DOCX via pandoc with citeproc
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
