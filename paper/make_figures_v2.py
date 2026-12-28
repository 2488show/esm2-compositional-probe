"""Redesigned publication figures (170 mm BMC width) with unified tokens.

All values are read from frozen results CSV/JSON; no numbers are typed by hand.
Run: python paper/make_figures_v2.py [fig1 fig2 fig3 fig4 s1 s2 s3 s4]
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figure_tokens as tk

ROOT = Path(__file__).resolve().parent.parent
PAPER = Path(__file__).resolve().parent
FINAL_DIR = ROOT / "results" / "final" / "run_20261223_104715"
S5_DIR = ROOT / "results" / "stage5_probes"
S7_DIR = ROOT / "results" / "stage7_robustness"
S8_DIR = ROOT / "results" / "stage8_revision"
EXT_DIR = ROOT / "results" / "extension"
EXT_GRAD_DIR = EXT_DIR / "gradient"
EXT_ERAS_DIR = EXT_DIR / "erasure"
S9_DIR = ROOT / "results" / "stage9_t5"
S10_ANKH = ROOT / "results" / "stage10_ankh"
S10_CNN = ROOT / "results" / "stage10_small_cnn"
S10_RES = ROOT / "results" / "stage10_residue_vs_mean"
S11_DIR = ROOT / "results" / "stage11_indep_labels"

MODEL_STYLE = {
    "esm_a100": ("ESM-2 650M α≤100", tk.C_ESM2, "o"),
    "esm_a1000": ("ESM-2 650M α=1000", tk.C_ESM2, "s"),
    "prott5": ("ProtT5-XL L6", tk.C_PROTT5, "^"),
    "ankh": ("Ankh-base L12/24", tk.C_ANKH, "v"),
    "res_topk": ("Res. L8 top-k", tk.C_ESM2_LIGHT, "D"),
    "cnn": ("SmallCNN", tk.C_CNN, "P"),
    "b8": ("B8 hydropathy", tk.C_B8, "X"),
}
MODEL_KEYS = list(MODEL_STYLE.keys())

# ---------------------------------------------------------------------------
# Shared data loaders
# ---------------------------------------------------------------------------
def load_fig1():
    return dict(
        fm=pd.read_csv(FINAL_DIR / "final_metrics.csv"),
        w5s=pd.read_csv(S8_DIR / "wave5_specificity.csv"),
        w5a=pd.read_csv(S8_DIR / "wave5_ab_ablation.csv"),
        w5p=pd.read_csv(S8_DIR / "wave5_polish.csv"),
        w5pm=json.loads((S8_DIR / "wave5_polish.json").read_text(encoding="utf-8"))["optimal_1d_caliper_matching"],
        t5_e1=pd.read_csv(S9_DIR / "e1_e2_opposing.csv"),
        t5_e3=pd.read_csv(S9_DIR / "e3_continuity_and_bleed.csv"),
        t5_e4=pd.read_csv(S9_DIR / "e4_ab_excision.csv"),
        ankh_e1=pd.read_csv(S10_ANKH / "e1_e2_opposing.csv"),
        ankh_e3=pd.read_csv(S10_ANKH / "e3_continuity_and_bleed.csv"),
        ankh_e4=pd.read_csv(S10_ANKH / "e4_ab_excision.csv"),
        cnn_e1=pd.read_csv(S10_CNN / "e1_e2_vs_models.csv"),
        cnn_e3=pd.read_csv(S10_CNN / "e3_and_bleed.csv"),
        cnn_e4=pd.read_csv(S10_CNN / "e4_ab_excision.csv"),
        res_cmp=pd.read_csv(S10_RES / "comparison.csv"),
    )

def get_e3_e1(D, mkey, probe):
    fm, w5pm, cnn_e1, cnn_e3 = D["fm"], D["w5pm"], D["cnn_e1"], D["cnn_e3"]
    if mkey == "esm_a100":
        r3 = fm[(fm["probe"] == probe) & (fm["model"] == "MAIN_esm2_650M")].iloc[0]
        pk = "AB_vs_B_val" if probe == "A" else "AB_vs_A_val"
        om = w5pm[pk]["optimal_metrics"][f"{probe}_MAIN"]
        return (float(r3["auroc"]), float(r3["ci_low"]), float(r3["ci_high"])), (float(om["auroc"]), float(om["ci_low"]), float(om["ci_high"]))
    if mkey == "esm_a1000":
        r3 = cnn_e3[(cnn_e3["probe"] == probe) & (cnn_e3["endpoint"] == "E3_AB_vs_Neither") & (cnn_e3["regime"] == "full") & (cnn_e3["model"] == "ESM2_L8_a1000")].iloc[0]
        r1 = cnn_e1[(cnn_e1["probe"] == probe) & (cnn_e1["regime"] == "optimal_50_50") & (cnn_e1["model"] == "ESM2_L8_a1000")].iloc[0]
        return (float(r3["auroc"]), float(r3["ci_lo"]), float(r3["ci_hi"])), (float(r1["auroc"]), float(r1["ci_lo"]), float(r1["ci_hi"]))
    if mkey == "prott5":
        r3 = D["t5_e3"][(D["t5_e3"]["probe"] == probe) & (D["t5_e3"]["endpoint"] == "E3_AB_vs_Neither") & (D["t5_e3"]["regime"] == "full") & (D["t5_e3"]["model"] == "MAIN_prott5")].iloc[0]
        r1 = D["t5_e1"][(D["t5_e1"]["probe"] == probe) & (D["t5_e1"]["regime"] == "optimal_50_50") & (D["t5_e1"]["model"] == "MAIN_prott5")].iloc[0]
        return (float(r3["auroc"]), float(r3["ci_lo"]), float(r3["ci_hi"])), (float(r1["auroc"]), float(r1["ci_lo"]), float(r1["ci_hi"]))
    if mkey == "ankh":
        r3 = D["ankh_e3"][(D["ankh_e3"]["probe"] == probe) & (D["ankh_e3"]["endpoint"] == "E3_AB_vs_Neither") & (D["ankh_e3"]["regime"] == "full") & (D["ankh_e3"]["model"] == "MAIN_ankh")].iloc[0]
        r1 = D["ankh_e1"][(D["ankh_e1"]["probe"] == probe) & (D["ankh_e1"]["regime"] == "optimal_50_50") & (D["ankh_e1"]["model"] == "MAIN_ankh")].iloc[0]
        return (float(r3["auroc"]), float(r3["ci_lo"]), float(r3["ci_hi"])), (float(r1["auroc"]), float(r1["ci_lo"]), float(r1["ci_hi"]))
    if mkey == "res_topk":
        rk = "res_top25_mean" if probe == "A" else "res_top15_mean"
        r3 = D["res_cmp"][(D["res_cmp"]["probe"] == probe) & (D["res_cmp"]["endpoint"] == "E3_AB_vs_Neither_full") & (D["res_cmp"]["model"] == rk)].iloc[0]
        r1 = D["res_cmp"][(D["res_cmp"]["probe"] == probe) & (D["res_cmp"]["endpoint"] == "E1_opposing_opt50") & (D["res_cmp"]["model"] == rk)].iloc[0]
        return (float(r3["auroc"]), float(r3["ci_lo"]), float(r3["ci_hi"])), (float(r1["auroc"]), float(r1["ci_lo"]), float(r1["ci_hi"]))
    if mkey == "cnn":
        r3 = cnn_e3[(cnn_e3["probe"] == probe) & (cnn_e3["endpoint"] == "E3_AB_vs_Neither") & (cnn_e3["regime"] == "full") & (cnn_e3["model"] == "SmallCNN_onehot")].iloc[0]
        r1 = cnn_e1[(cnn_e1["probe"] == probe) & (cnn_e1["regime"] == "optimal_50_50") & (cnn_e1["model"] == "SmallCNN_onehot")].iloc[0]
        return (float(r3["auroc"]), float(r3["ci_lo"]), float(r3["ci_hi"])), (float(r1["auroc"]), float(r1["ci_lo"]), float(r1["ci_hi"]))
    r3 = cnn_e3[(cnn_e3["probe"] == probe) & (cnn_e3["endpoint"] == "E3_AB_vs_Neither") & (cnn_e3["regime"] == "full") & (cnn_e3["model"] == "B8_hydro_window")].iloc[0]
    r1 = cnn_e1[(cnn_e1["probe"] == probe) & (cnn_e1["regime"] == "optimal_50_50") & (cnn_e1["model"] == "B8_hydro_window")].iloc[0]
    return (float(r3["auroc"]), float(r3["ci_lo"]), float(r3["ci_hi"])), (float(r1["auroc"]), float(r1["ci_lo"]), float(r1["ci_hi"]))

def get_bleed(D, mkey, probe):
    w5s, res_cmp, cnn_e3 = D["w5s"], D["res_cmp"], D["cnn_e3"]
    if mkey == "esm_a100":
        r = w5s[(w5s["comparison"] == "bleed_other_vs_Nval") & (w5s["probe"] == probe) & (w5s["model"] == "MAIN_esm2_650M")].iloc[0]
        return float(r["auroc"]), float(r["ci_low"]), float(r["ci_high"]), float(r["pos_frac_gt_thr"]) * 100.0
    if mkey == "esm_a1000":
        r = res_cmp[(res_cmp["probe"] == probe) & (res_cmp["endpoint"] == "BLEED_other_vs_Nval") & (res_cmp["model"] == "seq_mean_a1000")].iloc[0]
        return float(r["auroc"]), float(r["ci_lo"]), float(r["ci_hi"]), None
    if mkey == "prott5":
        r = D["t5_e3"][(D["t5_e3"]["probe"] == probe) & (D["t5_e3"]["endpoint"] == "E3_bleed_other_vs_Nval") & (D["t5_e3"]["model"] == "MAIN_prott5")].iloc[0]
        return float(r["auroc"]), float(r["ci_lo"]), float(r["ci_hi"]), float(r["pos_gt_thr_pct"])
    if mkey == "ankh":
        r = D["ankh_e3"][(D["ankh_e3"]["probe"] == probe) & (D["ankh_e3"]["endpoint"] == "E3_bleed_other_vs_Nval") & (D["ankh_e3"]["model"] == "MAIN_ankh")].iloc[0]
        return float(r["auroc"]), float(r["ci_lo"]), float(r["ci_hi"]), float(r["pos_gt_thr_pct"])
    if mkey == "res_topk":
        r = res_cmp[(res_cmp["probe"] == probe) & (res_cmp["endpoint"] == "BLEED_other_vs_Nval") & (res_cmp["model"] == "res_top15_mean")].iloc[0]
        return float(r["auroc"]), float(r["ci_lo"]), float(r["ci_hi"]), None
    if mkey == "cnn":
        r = cnn_e3[(cnn_e3["probe"] == probe) & (cnn_e3["endpoint"] == "E3_bleed_other_vs_Nval") & (cnn_e3["model"] == "SmallCNN_onehot")].iloc[0]
        return float(r["auroc"]), float(r["ci_lo"]), float(r["ci_hi"]), float(r["pos_gt_thr_pct"])
    r = w5s[(w5s["comparison"] == "bleed_other_vs_Nval") & (w5s["probe"] == probe) & (w5s["model"] == "B8_hydro_window")].iloc[0]
    return float(r["auroc"]), float(r["ci_low"]), float(r["ci_high"]), None

ARMS_C = [
    ("Orig.\nAB vs\nNeither", "orig_AB", "Neither_final_neg"),
    ("Sham\nGS vs\nNeither", "sham_ab_gs", "Neither_final_neg"),
    ("Exc.\nboth vs\nNeither", "excise_BOTH_gs", "Neither_final_neg"),
    ("Orig.\nAB vs\nOpp.", "orig_AB", "OPP"),
    ("Exc.\ntarget\nvs Opp.", "TARGET", "OPP"),
]
SERIES_C = [
    ("esm_untouched", "ESM-2", tk.C_ESM2, "o", -0.13, True),
    ("esm_sym", "ESM-2 GS-edited", tk.C_ESM2_LIGHT, "D", 0.13, False),
    ("b2", "B2", tk.C_B2, "X", 0.00, True),
]

def get_exc(D, src, probe, arm, neg):
    w5a, w5p, t5_e4, ankh_e4, cnn_e4 = D["w5a"], D["w5p"], D["t5_e4"], D["ankh_e4"], D["cnn_e4"]
    real_arm = ("excise_TM_gs" if probe == "A" else "excise_SP_gs") if arm == "TARGET" else arm
    real_neg = ("B_only_val" if probe == "A" else "A_only_val") if neg == "OPP" else neg
    if src == "esm_untouched":
        r = w5a[(w5a["probe"] == probe) & (w5a["model"] == "MAIN_esm2_650M") & (w5a["neg_group"] == real_neg) & (w5a["arm"] == real_arm)].iloc[0]
        return float(r["auroc"]), float(r["ci_low"]), float(r["ci_high"])
    if src == "esm_sym":
        if real_neg != "Neither_final_neg" or real_arm not in ("sham_ab_gs", "excise_BOTH_gs"):
            return np.nan, np.nan, np.nan
        r = w5p[(w5p["test_type"] == "symmetric_edited_vs_edited") & (w5p["probe"] == probe) & (w5p["model"] == "MAIN_esm2_650M") & (w5p["arm"] == real_arm)].iloc[0]
        return float(r["auroc"]), float(r["ci_low"]), float(r["ci_high"])
    if src == "prott5":
        if real_neg == "Neither_final_neg":
            return np.nan, np.nan, np.nan
        r = t5_e4[(t5_e4["probe"] == probe) & (t5_e4["neg_group"] == real_neg) & (t5_e4["arm"] == real_arm)].iloc[0]
        return float(r["auroc"]), float(r["ci_lo"]), float(r["ci_hi"])
    if src == "ankh":
        if real_neg == "Neither_final_neg":
            return np.nan, np.nan, np.nan
        r = ankh_e4[(ankh_e4["probe"] == probe) & (ankh_e4["neg_group"] == real_neg) & (ankh_e4["arm"] == real_arm)].iloc[0]
        return float(r["auroc"]), float(r["ci_lo"]), float(r["ci_hi"])
    if src == "cnn":
        if real_neg == "Neither_final_neg":
            return np.nan, np.nan, np.nan
        r = cnn_e4[(cnn_e4["probe"] == probe) & (cnn_e4["neg_group"] == real_neg) & (cnn_e4["arm"] == real_arm)].iloc[0]
        return float(r["auroc"]), float(r["ci_lo"]), float(r["ci_hi"])
    if arm == "excise_BOTH_gs" and neg != "OPP":
        r = w5p[(w5p["test_type"] == "symmetric_edited_vs_edited") & (w5p["model"] == "B2_composition") & (w5p["probe"] == probe) & (w5p["neg_group"] == "neither_gs_both_len") & (w5p["arm"] == "excise_BOTH_gs")].iloc[0]
    else:
        r = w5p[(w5p["test_type"] == "B2_ab_ablation") & (w5p["probe"] == probe) & (w5p["neg_group"] == real_neg) & (w5p["arm"] == real_arm)].iloc[0]
    return float(r["auroc"]), float(r["ci_low"]), float(r["ci_high"])

# ---------------------------------------------------------------------------
# Figure 1
# ---------------------------------------------------------------------------
def make_fig1():
    D = load_fig1()
    fig = tk.new_figure(170.0, 158.0)
    axA = tk.add_ax(fig, 37, 10, 130, 44)
    axB = tk.add_ax(fig, 37, 63, 130, 31)
    axC1 = tk.add_ax(fig, 24, 112, 73, 34)
    axC2 = tk.add_ax(fig, 105, 112, 60, 34)
    y_pos = np.arange(len(MODEL_KEYS))[::-1]

    # a: background vs opposing forest plot (color = model family, shape = probe)
    for probe, mk, off in (("A", "o", 0.16), ("B", "^", -0.16)):
        for yi, mkey in zip(y_pos, MODEL_KEYS):
            (v3, l3, h3), (v1, l1, h1) = get_e3_e1(D, mkey, probe)
            col = MODEL_STYLE[mkey][1]
            axA.plot([v1, v3], [yi + off, yi + off], color=col, alpha=0.25, lw=0.8, zorder=2)
            axA.errorbar(v3, yi + off, xerr=[[v3 - l3], [h3 - v3]], fmt=mk, color=col, mfc="white", mec=col,
                         mew=0.9, elinewidth=0.7, capsize=1.0, markersize=2.8, zorder=4)
            axA.errorbar(v1, yi + off, xerr=[[v1 - l1], [h1 - v1]], fmt=mk, color=col, mfc=col, mec=col,
                         elinewidth=0.8, capsize=1.0, markersize=2.8, zorder=5)
    axA.set_yticks(y_pos)
    axA.set_yticklabels([MODEL_STYLE[k][0] for k in MODEL_KEYS], fontsize=tk.FS_TICK)
    axA.set_ylim(-0.55, len(MODEL_KEYS) - 0.45)
    axA.set_xlim(0.70, 1.015)
    axA.set_xticks([0.70, 0.80, 0.90, 1.00])
    axA.set_xlabel("AUROC (95% CI)")
    axA.grid(axis="x", color=tk.C_GRID, linewidth=0.5, zorder=0)
    tk.panel_letter(fig, "a", 2, 2)

    # b: bleed (neutral gray reference lines with short direct labels)
    axB.axvline(0.60, color=tk.C_PASS, linestyle=":", linewidth=0.7, zorder=1)
    axB.axvline(0.70, color=tk.C_FAIL, linestyle="--", linewidth=0.7, zorder=1)
    # Thresholds are identified by the x ticks and caption; omit redundant inline
    # labels here to avoid collision with the 0.60/0.70 tick text.
    for probe, mk, off in (("A", "o", 0.16), ("B", "^", -0.16)):
        for yi, mkey in zip(y_pos, MODEL_KEYS):
            v, l, h, _ = get_bleed(D, mkey, probe)
            col = MODEL_STYLE[mkey][1]
            axB.errorbar(v, yi + off, xerr=[[v - l], [h - v]], fmt=mk, color=col, mfc=col, mec=col,
                         elinewidth=0.8, capsize=1.0, markersize=2.6, zorder=4)
    axB.set_yticks(y_pos)
    axB.set_yticklabels([MODEL_STYLE[k][0] for k in MODEL_KEYS], fontsize=tk.FS_TICK)
    axB.set_ylim(-0.55, len(MODEL_KEYS) - 0.45)
    axB.set_xlim(0.55, 1.04)
    axB.set_xticks([0.60, 0.70, 0.80, 0.90, 1.00])
    axB.set_xlabel("Bleed AUROC")
    axB.grid(axis="x", color=tk.C_GRID, linewidth=0.5, zorder=0)
    tk.panel_letter(fig, "b", 2, 55)

    # c: excision (ESM-2 vs GS-edited vs B2 only; neutral divider, no colored band)
    xc = np.arange(len(ARMS_C))
    for ax, probe, title in ((axC1, "A", "TM"), (axC2, "B", "SP")):
        ax.axvline(2.5, color="#C8C8C8", linestyle=":", linewidth=0.7, zorder=1)
        ax.axhline(0.50, color=tk.C_PASS, linestyle=":", linewidth=0.7, zorder=1)
        if ax is axC1:
            ax.text(0.01, 0.02, "chance 0.50", transform=ax.transAxes, fontsize=tk.FS_ANNOT,
                    color=tk.C_MUTED, va="bottom", ha="left")
        for skey, slbl, col, mk, off, filled in SERIES_C:
            xs, vs, ls, hs = [], [], [], []
            for xi, (_, arm, neg) in enumerate(ARMS_C):
                if skey == "b2" and (neg == "OPP" or arm == "sham_ab_gs"):
                    continue
                v, l, h = get_exc(D, skey, probe, arm, neg)
                if np.isnan(v):
                    continue
                xs.append(xi + off); vs.append(v); ls.append(v - l); hs.append(h - v)
            if xs:
                ax.errorbar(xs, vs, yerr=[ls, hs], fmt=mk, color=col, ecolor=col,
                            mfc=col if filled else "white", mec=col, mew=0.9,
                            elinewidth=0.7, capsize=1.0, markersize=2.7, zorder=4)
        ax.set_xticks(xc)
        ax.set_xticklabels([a[0] for a in ARMS_C], fontsize=tk.FS_ANNOT)
        ax.set_xlim(-0.45, 4.45)
        ax.set_ylim(0.35, 1.035)
        ax.set_yticks([0.4, 0.6, 0.8, 1.0])
        ax.text(0.0, 1.01, title, transform=ax.transAxes, fontsize=tk.FS_ANNOT, va="bottom", ha="left", color=tk.C_INK)
        ax.grid(axis="y", color=tk.C_GRID, linewidth=0.5, zorder=0)
    axC1.set_ylabel("AUROC on AB (95% CI)")
    axC2.set_yticklabels([])
    tk.panel_letter(fig, "c", 2, 104)
    tk.save_figure(fig, "fig1_main_baselines_surgery")

# ---------------------------------------------------------------------------
# Figure 2: locality gradient
# ---------------------------------------------------------------------------
def make_fig2():
    gp = pd.read_csv(EXT_GRAD_DIR / "gradient_primary_summary.csv")
    gb = pd.read_csv(EXT_GRAD_DIR / "gradient_bleed_and_conditional.csv")
    gc = pd.read_csv(EXT_GRAD_DIR / "gradient_controls_and_sensitivity.csv")
    rows = [
        ("CARBOHYD_Nlinked_x_SP", "A", "N-glyc (primary)"),
        ("CARBOHYD_Nlinked_x_SP", "B", "SP in Glyc×SP"),
        ("COILED_x_TM", "A", "Coiled-coil (secondary)"),
        ("COILED_x_TM", "B", "TM in Coil×TM"),
    ]
    fig = tk.new_figure(170.0, 180.0)
    axA = tk.add_ax(fig, 35, 10, 130, 48)
    axB1 = tk.add_ax(fig, 48, 72, 118, 38)
    axB2 = tk.add_ax(fig, 42, 128, 124, 38)

    y = np.arange(len(rows))[::-1]
    for i, (pair, probe, lbl) in enumerate(rows):
        row = gp[(gp["pair"] == pair) & (gp["probe"] == probe)].iloc[0]
        bg = float(row["main_test_auroc"])
        opp = float(gb[(gb["pair"] == pair) & (gb["probe"] == probe) & (gb["test"] == "opposing_AB_vs_other_opt50")].iloc[0]["auroc"])
        ctx = float(row["context_auroc"])
        lo = bg - float(row["main_ci95_lo"]); hi = float(row["main_ci95_hi"]) - bg
        axA.plot([ctx, bg], [y[i] - 0.12, y[i] - 0.12], color=tk.C_ESM2, alpha=0.3, lw=1.0)
        axA.plot([opp, bg], [y[i] + 0.12, y[i] + 0.12], color=tk.C_ESM2, alpha=0.3, lw=1.0)
        axA.errorbar(bg, y[i] - 0.12, xerr=[[lo], [hi]], fmt="o", color=tk.C_ESM2, mfc=tk.C_ESM2, mec=tk.C_ESM2,
                     elinewidth=0.9, capsize=1.2, markersize=3.4, zorder=4)
        axA.scatter([opp], [y[i] + 0.12], marker="o", facecolors="white", edgecolors=tk.C_ESM2, s=18, linewidths=1.0, zorder=4)
        axA.scatter([ctx], [y[i]], marker="D", color=tk.C_B8, s=16, zorder=5)
    axA.set_yticks(y)
    axA.set_yticklabels([r[2] for r in rows], fontsize=tk.FS_TICK)
    axA.set_xlim(0.55, 1.015)
    axA.set_xticks([0.6, 0.7, 0.8, 0.9, 1.0])
    axA.set_xlabel("AUROC")
    axA.grid(axis="x", color=tk.C_GRID, linewidth=0.5, zorder=0)
    tk.panel_letter(fig, "a", 2, 2)

    bleed_rows = [
        ("CARBOHYD_Nlinked_x_SP", "A", "N-glyc raw bleed", "raw_bleed_other_vs_Nval"),
        ("CARBOHYD_Nlinked_x_SP", "A", "N-glyc cond. (sequon)", "conditional_bleed_match_sequon_density"),
        ("CARBOHYD_Nlinked_x_SP", "B", "SP raw bleed", "raw_bleed_other_vs_Nval"),
        ("CARBOHYD_Nlinked_x_SP", "B", "SP cond. (h-core)", "conditional_bleed_match_hcore9"),
        ("COILED_x_TM", "A", "Coiled-coil raw bleed", "raw_bleed_other_vs_Nval"),
        ("COILED_x_TM", "B", "TM raw bleed", "raw_bleed_other_vs_Nval"),
    ]
    yb = np.arange(len(bleed_rows))[::-1]
    axB1.axvline(0.60, color=tk.C_PASS, linestyle=":", lw=0.7)
    axB1.axvline(0.70, color=tk.C_FAIL, linestyle="--", lw=0.7)
    # Thresholds are identified by the x ticks and caption; omit redundant inline
    # labels here to avoid collision with the 0.60/0.70 tick text.
    for i, (pair, probe, lbl, tkey) in enumerate(bleed_rows):
        r = gb[(gb["pair"] == pair) & (gb["probe"] == probe) & (gb["test"] == tkey)].iloc[0]
        v = float(r["auroc"]); lo = v - float(r["ci95_lo"]); hi = float(r["ci95_hi"]) - v
        axB1.errorbar(v, yb[i], xerr=[[lo], [hi]], fmt="o", color=tk.C_ESM2, mfc=tk.C_ESM2, mec=tk.C_ESM2,
                      elinewidth=0.9, capsize=1.2, markersize=3.2, zorder=4)
    axB1.set_yticks(yb)
    axB1.set_yticklabels([r[2] for r in bleed_rows], fontsize=tk.FS_ANNOT)
    axB1.set_xlim(0.35, 1.01)
    axB1.set_xticks([0.4, 0.6, 0.7, 0.8, 0.9, 1.0])
    axB1.grid(axis="x", color=tk.C_GRID, linewidth=0.5, zorder=0)
    tk.panel_letter(fig, "b", 2, 64)
    tk.panel_letter(fig, "c", 2, 120)

    opp_rows = [
        ("CARBOHYD_Nlinked_x_SP", "A", "N-glyc: AB vs SP-only"),
        ("CARBOHYD_Nlinked_x_SP", "B", "SP: AB vs N-glyc-only"),
        ("COILED_x_TM", "A", "Coiled-coil: AB vs TM-only"),
        ("COILED_x_TM", "B", "TM: AB vs Coiled-only"),
    ]
    yo = np.arange(len(opp_rows))[::-1]
    for i, (pair, probe, lbl) in enumerate(opp_rows):
        r = gb[(gb["pair"] == pair) & (gb["probe"] == probe) & (gb["test"] == "opposing_AB_vs_other_opt50")].iloc[0]
        v = float(r["auroc"]); lo = v - float(r["ci95_lo"]); hi = float(r["ci95_hi"]) - v
        ctx = float(re.search(r"ctx=([0-9.]+)", str(r["tier"])).group(1))
        axB2.errorbar(v, yo[i] + 0.10, xerr=[[lo], [hi]], fmt="o", color=tk.C_ESM2, mfc=tk.C_ESM2, mec=tk.C_ESM2,
                      elinewidth=0.9, capsize=1.2, markersize=3.2, zorder=4)
        axB2.scatter([ctx], [yo[i] - 0.12], marker="D", color=tk.C_B8, s=14, zorder=4)
        axB2.plot([ctx, v], [yo[i], yo[i]], color=tk.C_ESM2, alpha=0.35, lw=0.9, zorder=2)
    axB2.set_yticks(yo)
    axB2.set_yticklabels([r[2] for r in opp_rows], fontsize=tk.FS_ANNOT)
    axB2.set_xlim(0.60, 1.02)
    axB2.set_xticks([0.6, 0.7, 0.8, 0.9, 1.0])
    axB2.grid(axis="x", color=tk.C_GRID, linewidth=0.5, zorder=0)
    tk.save_figure(fig, "fig2_locality_gradient")

# ---------------------------------------------------------------------------
# Figure 3: LEACE dose-response and controls
# ---------------------------------------------------------------------------
def make_fig3():
    es = pd.read_csv(EXT_ERAS_DIR / "erasure_summary.csv")
    ed = pd.read_csv(EXT_ERAS_DIR / "erasure_dose_response.csv")
    g42 = json.loads((EXT_ERAS_DIR / "direction_validation_gate42.json").read_text(encoding="utf-8"))
    fig = tk.new_figure(170.0, 150.0)
    axA = tk.add_ax(fig, 24, 12, 140, 56)
    axB = tk.add_ax(fig, 38, 84, 124, 50)
    axA.axhspan(-0.03, 0.03, color=tk.C_BAND, zorder=0)
    axA.axhline(0.0, color=tk.C_INK, linestyle="--", lw=0.6, zorder=1)
    axA.axhline(-0.10, color=tk.C_FAIL, linestyle=":", lw=0.7, zorder=1)
    axA.text(0.99, 0.96, "shaded = ±0.03 bystander band", transform=axA.transAxes,
             fontsize=tk.FS_ANNOT, color=tk.C_MUTED, va="top", ha="right")
    axA.text(0.99, 0.15, "−0.10 usage gate", transform=axA.transAxes,
             fontsize=tk.FS_ANNOT, color=tk.C_MUTED, va="bottom", ha="right")
    curves = [
        ("SP", "leace", tk.C_ESM2, "^", "-", True, "SP LEACE"),
        ("TM", "leace", tk.C_ESM2, "o", "-", True, "TM LEACE"),
        ("SP", "rank1", tk.C_ESM2_LIGHT, "^", "--", False, "SP Rank-1"),
        ("TM", "rank1", tk.C_ESM2_LIGHT, "o", "--", False, "TM Rank-1"),
    ]
    for feat, method, col, mk, ls, filled, lbl in curves:
        sub = ed[(ed["feature"] == feat) & (ed["method"] == method)].sort_values("alpha")
        al = np.concatenate([[0.0], sub["alpha"].to_numpy(float)])
        me = np.concatenate([[0.0], sub["mean_ddlogp"].to_numpy(float)])
        lo = np.concatenate([[0.0], sub["ci95_lo"].to_numpy(float)])
        hi = np.concatenate([[0.0], sub["ci95_hi"].to_numpy(float)])
        axA.plot(al, me, marker=mk, ls=ls, color=col, mfc=col if filled else "white", mec=col,
                 lw=1.2 if filled else 0.9, ms=3.6, label=lbl, zorder=4 if filled else 3)
        if filled:
            axA.errorbar(al[1:], me[1:], yerr=[[m - l for m, l in zip(me[1:], lo[1:])], [h - m for m, h in zip(me[1:], hi[1:])]],
                         fmt="none", ecolor=col, elinewidth=0.8, capsize=1.5, alpha=0.85, zorder=3)
    sp2 = ed[(ed["feature"] == "SP") & (ed["method"] == "leace") & (ed["alpha"] == 2.0)].iloc[0]
    axA.set_xlim(-0.06, 2.08)
    axA.set_ylim(-0.115, 0.05)
    axA.set_xticks([0, 0.5, 1.0, 1.5, 2.0])
    axA.set_xlabel("Erasure strength α")
    axA.set_ylabel("ΔΔlogp (nats/token, 95% CI)")
    axA.legend(loc="lower left", ncol=2, fontsize=8.4, frameon=False, handlelength=1.5, columnspacing=1.0, labelspacing=0.3)
    axA.grid(axis="y", color=tk.C_GRID, lw=0.5, zorder=0)
    tk.panel_letter(fig, "a", 2, 2)

    conds = [
        ("leace_a1.0", "LEACE ($w_{\\mathrm{res}}$)"),
        ("rank1_a1.0", "Rank-1 ($w_{\\mathrm{res}}$)"),
        ("rank1_wmean_a1", "Rank-1 ($w_{\\mathrm{mean}}$)"),
        ("opp_leace_a1", "Opposing LEACE"),
        ("perm_leace_a1", "Permuted LEACE"),
        ("hydro_rank1_a1", "Hydropathy Rank-1"),
        ("resid_rank1_a1", "Residual Rank-1"),
    ]
    y = np.arange(len(conds))[::-1]
    axB.axvspan(-0.03, 0.03, color=tk.C_BAND, zorder=0)
    axB.axvline(0.0, color=tk.C_INK, linestyle="--", lw=0.6, zorder=1)
    for feat, mk, off in (("SP", "^", 0.17), ("TM", "o", -0.17)):
        sub = es[es["feature"] == feat].set_index("condition")
        vals = [float(sub.loc[c, "mean_ddlogp"]) for c, _ in conds]
        lo = [float(sub.loc[c, "mean_ddlogp"] - sub.loc[c, "ci95_lo"]) for c, _ in conds]
        hi = [float(sub.loc[c, "ci95_hi"] - sub.loc[c, "mean_ddlogp"]) for c, _ in conds]
        axB.errorbar(vals, y + off, xerr=[lo, hi], fmt=mk, color=tk.C_ESM2, mfc=tk.C_ESM2, mec=tk.C_ESM2,
                     elinewidth=0.8, capsize=1.0, markersize=2.8, zorder=4)
    axB.set_yticks(y)
    axB.set_yticklabels([c[1] for c in conds], fontsize=tk.FS_ANNOT)
    axB.set_xlim(-0.042, 0.042)
    axB.set_xticks([-0.03, -0.015, 0, 0.015, 0.03])
    axB.set_xlabel("ΔΔlogp at α=1.0")
    axB.grid(axis="x", color=tk.C_GRID, lw=0.5, zorder=0)
    tk.panel_letter(fig, "b", 2, 76)
    tk.save_figure(fig, "fig3_leace_erasure")

# ---------------------------------------------------------------------------
# Figure 4: independent benchmark
# ---------------------------------------------------------------------------
def make_fig4():
    p1 = pd.read_csv(S11_DIR / "p1_opposing.csv")
    p2 = pd.read_csv(S11_DIR / "p2_background_tost.csv")
    p3 = pd.read_csv(S11_DIR / "p3_bleed.csv")
    p4 = pd.read_csv(S11_DIR / "p4_struct_vs_pred.csv")
    models = [
        ("ESM2_L8_a100", "ESM-2 α≤100", tk.C_ESM2, "o"),
        ("ESM2_L8_a1000", "ESM-2 α=1000", tk.C_ESM2, "s"),
        ("ProtT5_L6", "ProtT5-XL", tk.C_PROTT5, "^"),
        ("Ankh_L12_L24", "Ankh-base", tk.C_ANKH, "v"),
        ("SmallCNN_onehot", "SmallCNN", tk.C_CNN, "P"),
        ("B8_hydro_window", "B8", tk.C_B8, "X"),
    ]
    fig = tk.new_figure(170.0, 175.0)
    specs = [
        ("C1", p2, "C1_OPM_TM_vs_PDB_Neither", "A", 44, 12, 40, 48),
        ("C2", p2, "C2_SP_ECO269_vs_Swiss_Neither", "B", 127, 12, 40, 48),
        ("C3_OPP", p1, "C3_OPP_OPM_TM_vs_SP_ECO269", "A", 44, 72, 40, 48),
        ("Bleed A", p3, "C3_BLEED_A_SP_ECO269_vs_Neither", "A", 127, 72, 40, 48),
    ]
    for title, df, cname, probe, x, y, w, h in specs:
        ax = tk.add_ax(fig, x, y, w, h)
        ym = np.arange(len(models))[::-1]
        for yi, (mkey, mlbl, col, mk) in zip(ym, models):
            r = df[(df["cohort"] == cname) & (df["probe"] == probe) & (df["model"] == mkey)].iloc[0]
            v = float(r["auroc"]); lo = v - float(r["ci95_lo"]); hi = float(r["ci95_hi"]) - v
            ax.errorbar(v, yi, xerr=[[lo], [hi]], fmt=mk, color=col, mfc="white" if mkey == "ESM2_L8_a1000" else col, mec=col,
                        elinewidth=0.8, capsize=1.0, markersize=2.8)
        ax.set_yticks(ym)
        ax.set_yticklabels([m[1] for m in models] if x < 100 else [], fontsize=8.2)
        if title == "C2":
            # Include every plotted CI (B8 lower bound 0.9662) while making the
            # near-ceiling PLM/CNN differences and intervals visually separable.
            ax.set_xlim(0.965, 1.001)
            ax.set_xticks([0.97, 0.98, 0.99, 1.00])
        else:
            ax.set_xlim(0.58, 1.005)
        ax.grid(axis="x", color=tk.C_GRID, lw=0.5, zorder=0)
        ax.tick_params(axis="x", labelsize=tk.FS_TICK)
        ax.text(0.0, 1.02, "C2 (zoomed x)" if title == "C2" else title, transform=ax.transAxes, fontsize=8.4, ha="left", va="bottom", color=tk.C_INK)
        if title == "Bleed A":
            ax.axvline(0.70, color=tk.C_FAIL, linestyle="--", linewidth=0.6, zorder=1)
            ax.text(0.292, 0.03, "0.70", transform=ax.transAxes, fontsize=tk.FS_ANNOT,
                    color=tk.C_MUTED, va="bottom", ha="left")
    tk.panel_letter(fig, "a", 2, 2)

    for dk, x in (("OPMpos_Unineg", 44), ("OPMneg_Unipos", 127)):
        ax = tk.add_ax(fig, x, 138, 40, 30)
        ym = np.arange(len(models))[::-1]
        for yi, (mkey, mlbl, col, mk) in zip(ym, models):
            r = p4[(p4["disagreement_group"] == dk) & (p4["model"] == mkey)].iloc[0]
            v = float(r["probeA_pred_pos_pct"])
            ax.barh(yi, v, color=col, height=0.62, hatch="//" if mkey == "ESM2_L8_a1000" else None, alpha=0.85 if mkey == "ESM2_L8_a1000" else 1.0, zorder=3)
            ax.text(v + 1.2, yi, f"{v:.1f}%", va="center", fontsize=8.2)
        ax.set_yticks(ym)
        ax.set_yticklabels([m[1] for m in models] if x < 100 else [], fontsize=8.2)
        ax.set_xlim(0, 45 if x < 100 else 132)
        ax.grid(axis="x", color=tk.C_GRID, lw=0.5, zorder=0)
        ax.tick_params(axis="x", labelsize=tk.FS_TICK)
        ax.text(0.0, 1.02, "OPM+ / UniProt−" if dk == "OPMpos_Unineg" else "OPM− / UniProt+",
                transform=ax.transAxes, fontsize=8.4, ha="left", va="bottom", color=tk.C_INK)
    tk.panel_letter(fig, "b", 2, 130)
    tk.save_figure(fig, "fig4_osf_v2_indep_benchmark")

def make_fig_s1():
    nn75 = pd.read_csv(S8_DIR / "nn_s75_stratified.csv")
    fm = pd.read_csv(FINAL_DIR / "final_metrics.csv")
    b8 = pd.read_csv(S8_DIR / "b8_hydro_window.csv")
    sp = pd.read_csv(S7_DIR / "split_comparison.csv")
    w5pm = json.loads((S8_DIR / "wave5_polish.json").read_text(encoding="utf-8"))["optimal_1d_caliper_matching"]["AB_vs_Nte"]
    fig = tk.new_figure(170.0, 100.0)
    ax1 = tk.add_ax(fig, 22, 22, 40, 56)
    ax2 = tk.add_ax(fig, 84, 22, 40, 56)
    ax3 = tk.add_ax(fig, 144, 22, 24, 56)
    strata = [("both_no_hit_qcov50", "No hit"), ("both_le_0.30_qcov50", "≤30% id."), ("both_gt_0.30_qcov50", ">30% id.")]
    x1 = np.arange(3)
    for probe, mk, off in (("A", "o", -0.12), ("B", "^", 0.12)):
        sub = nn75[nn75["probe"] == probe].set_index("stratum")
        vals = [float(sub.loc[s, "auroc"]) for s, _ in strata]
        lo = [float(sub.loc[s, "auroc"] - sub.loc[s, "ci_low"]) for s, _ in strata]
        hi = [float(sub.loc[s, "ci_high"] - sub.loc[s, "auroc"]) for s, _ in strata]
        ax1.errorbar(x1 + off, vals, yerr=[lo, hi], fmt=mk + "-", color=tk.C_ESM2, mfc=tk.C_ESM2, mec=tk.C_ESM2,
                     lw=0.9, ms=2.8, capsize=1.0, label="TM Probe A" if probe == "A" else "SP Probe B")
    ax1.set_xticks(x1)
    ax1.set_xticklabels([s[1] for s in strata], fontsize=8.0)
    ax1.set_ylim(0.912, 1.003)
    ax1.set_yticks([0.92, 0.94, 0.96, 0.98, 1.00])
    ax1.set_ylabel("AUROC (95% CI)")
    ax1.grid(axis="y", color=tk.C_GRID, lw=0.5)
    ax1.legend(loc="lower left", bbox_to_anchor=(-0.06, 1.01), ncol=2, fontsize=8.0, frameon=False,
               handlelength=1.3, columnspacing=0.8, labelspacing=0.2)
    tk.panel_letter(fig, "a", 2, 2)

    groups = [("A_full", "TM\nfull"), ("A_rem", "TM\n50:50"), ("B_full", "SP\nfull"), ("B_rem", "SP\n50:50")]
    x2 = np.arange(4)
    series_pts = {}
    for mkey, col, mk, off in (("MAIN", tk.C_ESM2, "o", -0.10), ("B8", tk.C_B8, "D", 0.10)):
        vals, lo, hi = [], [], []
        for g in ("A_full", "A_rem", "B_full", "B_rem"):
            probe = g[0]
            if g.endswith("full"):
                if mkey == "MAIN":
                    row = fm[(fm["probe"] == probe) & (fm["model"] == "MAIN_esm2_650M")].iloc[0]
                    v, l, h = float(row["auroc"]), float(row["ci_low"]), float(row["ci_high"])
                else:
                    row = b8[(b8["probe"] == probe) & (b8["split"] == "test_AB")].iloc[0]
                    v, l, h = float(row["b8_auroc"]), float(row["b8_ci_low"]), float(row["b8_ci_high"])
            else:
                om = w5pm["optimal_metrics"][f"{probe}_{mkey}"]
                v, l, h = float(om["auroc"]), float(om["ci_low"]), float(om["ci_high"])
            vals.append(v); lo.append(v - l); hi.append(h - v)
        series_pts[mkey] = (vals, lo, hi, col, mk, off)
        ax2.errorbar(x2 + off, vals, yerr=[lo, hi], fmt=mk, color=col, mfc=col, mec=col, capsize=1.0, ms=2.8, elinewidth=0.8, label=mkey)
    ax2.set_xticks(x2)
    ax2.set_xticklabels([g[1] for g in groups], fontsize=8.0)
    ax2.set_ylim(0.90, 1.01)
    ax2.set_yticks([0.90, 0.94, 0.98])
    ax2.set_ylabel("AUROC (95% CI)")
    ax2.set_xlabel("Regime (50:50 n = 462 pairs)", fontsize=8.0, labelpad=2)
    ax2.grid(axis="y", color=tk.C_GRID, lw=0.5)
    ax2.legend(loc="lower left", bbox_to_anchor=(-0.06, 1.01), ncol=2, fontsize=8.2, frameon=False,
               handlelength=1.2, columnspacing=1.2, labelspacing=0.2)
    ins = ax2.inset_axes([0.33, 0.03, 0.63, 0.36])
    for mkey, (vals, lo, hi, col, mk, off) in series_pts.items():
        ins.errorbar(x2 + off, vals, yerr=[lo, hi], fmt=mk, color=col, mfc=col, mec=col, capsize=0.8, ms=2.2, elinewidth=0.7)
    ins.set_ylim(0.945, 1.00)
    ins.set_xlim(-0.45, 3.45)
    ins.set_xticks([])
    ins.set_yticks([0.95, 0.98])
    ins.tick_params(axis="y", labelsize=8.0, length=2, pad=1)
    ins.set_title("0.945–1.00", fontsize=8.0, pad=1)
    for spine in ins.spines.values():
        spine.set_linewidth(0.6)
    tk.panel_letter(fig, "b", 74, 2)

    sorder = [("cluster_30pct_main", "30%\ncl."), ("split_40pct", "40%\ncl."), ("split_random_homolog", "Rand.")]
    x3 = np.arange(3)
    for probe, mk, off in (("A", "o", -0.12), ("B", "^", 0.12)):
        sub = sp[sp["probe"] == probe].set_index("split_scheme")
        vals = [float(sub.loc[s, "test_auroc"]) for s, _ in sorder]
        lo = [float(sub.loc[s, "test_auroc"] - sub.loc[s, "test_ci_low"]) for s, _ in sorder]
        hi = [float(sub.loc[s, "test_ci_high"] - sub.loc[s, "test_auroc"]) for s, _ in sorder]
        ax3.errorbar(x3 + off, vals, yerr=[lo, hi], fmt=mk + "-", color=tk.C_ESM2, mfc=tk.C_ESM2, mec=tk.C_ESM2,
                     lw=0.9, ms=2.6, capsize=1.0, label="TM" if probe == "A" else "SP")
    ax3.set_xticks(x3)
    ax3.set_xticklabels([s[1] for s in sorder], fontsize=8.0)
    ax3.set_ylim(0.935, 1.003)
    ax3.set_yticks([0.94, 0.97, 1.00])
    ax3.grid(axis="y", color=tk.C_GRID, lw=0.5)
    ax3.legend(loc="lower left", bbox_to_anchor=(-0.25, 1.01), ncol=2, fontsize=8.0, frameon=False,
               handlelength=1.1, columnspacing=0.5, labelspacing=0.2)
    tk.panel_letter(fig, "c", 132, 2)
    tk.save_figure(fig, "fig2_leakage_controls")

def make_fig_s2():
    ms = pd.read_csv(S7_DIR / "model_sizes.csv")
    lp = pd.read_csv(S7_DIR / "layer_profile_650M.csv")
    pl = pd.read_csv(S7_DIR / "poolings.csv")
    mlp = pd.read_csv(S7_DIR / "nonlinear_mlp.csv")
    fig = tk.new_figure(170.0, 84.0)
    ax1 = tk.add_ax(fig, 24, 12, 40, 60)
    ax2 = tk.add_ax(fig, 82, 12, 38, 60)
    ax3 = tk.add_ax(fig, 134, 12, 32, 60)
    sizes = ["8M", "35M", "150M", "650M"]
    x1 = np.arange(4)
    for probe, mk, off in (("A", "o", -0.11), ("B", "^", 0.11)):
        sub = ms[ms["probe"] == probe].set_index("model")
        vals = [float(sub.loc[s, "test_auroc"]) for s in sizes]
        lo = [float(sub.loc[s, "test_auroc"] - sub.loc[s, "test_ci_low"]) for s in sizes]
        hi = [float(sub.loc[s, "test_ci_high"] - sub.loc[s, "test_auroc"]) for s in sizes]
        ax1.errorbar(x1 + off, vals, yerr=[lo, hi], fmt=mk + "-", color=tk.C_ESM2, mfc=tk.C_ESM2, mec=tk.C_ESM2,
                     lw=0.9, ms=2.8, capsize=1.0, label="TM Probe A" if probe == "A" else "SP Probe B")
    ax1.set_xticks(x1); ax1.set_xticklabels(sizes)
    ax1.set_ylim(0.940, 1.004)
    ax1.set_yticks([0.94, 0.96, 0.98, 1.00])
    ax1.set_ylabel("AUROC (95% CI)")
    ax1.grid(axis="y", color=tk.C_GRID, lw=0.5)
    ax1.legend(loc="lower left", fontsize=tk.FS_ANNOT, frameon=True, framealpha=0.92,
               facecolor="white", edgecolor="none", handlelength=1.4, labelspacing=0.25)
    tk.panel_letter(fig, "a", 2, 2)
    for probe, mk in (("A", "o"), ("B", "^")):
        sub = lp[lp["probe"] == probe].sort_values("layer")
        ax2.errorbar(sub["layer"], sub["test_auroc"], yerr=[sub["test_auroc"] - sub["test_ci_low"], sub["test_ci_high"] - sub["test_auroc"]],
                     fmt=mk + "-", color=tk.C_ESM2, mfc=tk.C_ESM2, mec=tk.C_ESM2, lw=0.9, ms=2.8, capsize=1.0,
                     label=("TM" if probe == "A" else "SP") + " test")
        ax2.plot(sub["layer"], sub["val_auroc"], ls="--", color="#556677", lw=0.9,
                 label=("TM" if probe == "A" else "SP") + " validation")
    ax2.set_xticks([0, 8, 16, 25, 33])
    ax2.set_ylim(0.70, 1.01)
    ax2.set_xlabel("Layer")
    ax2.grid(axis="y", color=tk.C_GRID, lw=0.5)
    ax2.legend(loc="lower right", ncol=1, fontsize=tk.FS_ANNOT, frameon=True, framealpha=0.92,
               facecolor="white", edgecolor="none", handlelength=1.3, columnspacing=0.8, labelspacing=0.25)
    tk.panel_letter(fig, "b", 72, 2)
    items = [("mean_main", "Mean"), ("n_term_70", "NT-70"), ("max", "Max"), ("cls", "CLS"), ("mlp", "MLP")]
    x3 = np.arange(len(items))
    for probe, mk, off in (("A", "o", -0.13), ("B", "^", 0.13)):
        sub_p = pl[pl["probe"] == probe].set_index("pooling")
        rm = mlp[mlp["probe"] == probe].iloc[0]
        vals, lo, hi = [], [], []
        for key, _ in items:
            if key == "mlp":
                v = float(rm["mlp_test_auroc"]); vals.append(v); lo.append(v - float(rm["mlp_test_ci_low"])); hi.append(float(rm["mlp_test_ci_high"]) - v)
            else:
                v = float(sub_p.loc[key, "test_auroc"]); vals.append(v); lo.append(v - float(sub_p.loc[key, "test_ci_low"])); hi.append(float(sub_p.loc[key, "test_ci_high"]) - v)
        ax3.errorbar(x3 + off, vals, yerr=[lo, hi], fmt=mk, color=tk.C_ESM2, mfc=tk.C_ESM2, mec=tk.C_ESM2, lw=0.9, ms=2.7, capsize=1.0,
                     label="TM Probe A" if probe == "A" else "SP Probe B")
    ax3.set_xticks(x3); ax3.set_xticklabels([i[1] for i in items], fontsize=8.0, rotation=45, ha="right")
    ax3.set_ylim(0.940, 1.004)
    ax3.set_yticks([0.94, 0.96, 0.98, 1.00])
    ax3.grid(axis="y", color=tk.C_GRID, lw=0.5)
    ax3.legend(loc="lower left", fontsize=tk.FS_ANNOT, frameon=True, framealpha=0.92,
               facecolor="white", edgecolor="none", handlelength=1.4, labelspacing=0.25)
    tk.panel_letter(fig, "c", 128, 2)
    tk.save_figure(fig, "fig3_robustness_scaling_layers_poolings")

def make_fig_s3():
    fm = pd.read_csv(FINAL_DIR / "final_metrics.csv")
    ab_sum = json.loads((FINAL_DIR / "ab_predictions_summary.json").read_text(encoding="utf-8"))
    b8_tm = pd.read_csv(S8_DIR / "b8_hydro_window.csv")
    s7b_b8 = pd.read_csv(S8_DIR / "s7b_b8_and_eco.csv")
    ep = pd.read_csv(S7_DIR / "extra_feature_pairs.csv")
    sel = json.loads((S7_DIR / "stage7b_selected_layers.json").read_text(encoding="utf-8"))["selected"]
    ls5 = pd.read_csv(S5_DIR / "layer_scan.csv")
    records = []
    for p, pname_lbl in (("A", "TM×SP — TM (L8)"), ("B", "TM×SP — SP (L8)")):
        r_m = fm[(fm["probe"] == p) & (fm["model"] == "MAIN_esm2_650M")].iloc[0]
        r_b8 = b8_tm[(b8_tm["probe"] == p) & (b8_tm["split"] == "test_AB")].iloc[0]
        records.append((pname_lbl, float(r_m["auroc"]), float(r_m["ci_low"]), float(r_m["ci_high"]), float(r_b8["b8_auroc"]), False))
    pretty = {"ActSite_x_SP": "Active site×SP", "Disulfid_x_TM": "Disulfide×TM", "ZnBind_x_TM": "Zn2+×TM"}
    for pname, ptitle in pretty.items():
        for probe in ("A", "B"):
            rm = ep[(ep["pair"] == pname) & (ep["probe"] == probe)].iloc[0]
            rb8 = s7b_b8[(s7b_b8["pair"] == pname) & (s7b_b8["probe"] == probe)].iloc[0]
            L = int(rm["selected_layer"])
            is_fail = pname == "ZnBind_x_TM" and probe == "A"
            records.append((f"{ptitle} — {'TM' if probe=='A' else 'SP'} (L{L})", float(rm["test_auroc"]), float(rm["test_ci_low"]), float(rm["test_ci_high"]), float(rb8["b8_test_auroc"]), is_fail))
    fig = tk.new_figure(170.0, 146.0)
    ax1 = tk.add_ax(fig, 45, 12, 120, 62)
    ax2 = tk.add_ax(fig, 28, 84, 137, 44)
    y = np.arange(len(records))[::-1]
    for i, r in enumerate(records):
        ax1.plot([r[4], r[1]], [y[i], y[i]], color=tk.C_ESM2, alpha=0.3, lw=0.8)
        ax1.errorbar(r[1], y[i], xerr=[[r[1] - r[2]], [r[3] - r[1]]], fmt="s" if r[5] else "o",
                     color=tk.C_ACCENT if r[5] else tk.C_ESM2, mfc=tk.C_ACCENT if r[5] else tk.C_ESM2, mec=tk.C_ACCENT if r[5] else tk.C_ESM2,
                     elinewidth=0.7, capsize=1.0, markersize=2.7)
        ax1.scatter([r[4]], [y[i]], marker="D", color=tk.C_B8, s=12, zorder=5)
        if r[5]:
            ax1.scatter([1.0 - r[4]], [y[i]], marker="P", facecolors="white", edgecolors="#D55E00", s=26, linewidths=1.2, zorder=6)
            ax1.annotate(f"1-B8={1.0-r[4]:.3f}", xy=(1.0 - r[4], y[i]), xytext=(1.0 - r[4] + 0.035, y[i] - 0.42),
                         fontsize=8.0, color="#B34700", fontweight="bold", va="top",
                         arrowprops=dict(arrowstyle="->", color="#B34700", lw=0.7))
    ax1.set_yticks(y); ax1.set_yticklabels([r[0] for r in records], fontsize=tk.FS_ANNOT)
    ax1.set_xlim(0.25, 1.03)
    ax1.set_xlabel("AUROC (95% CI)")
    ax1.grid(axis="x", color=tk.C_GRID, lw=0.5)
    leg_handles = [
        Line2D([0], [0], marker="o", color=tk.C_ESM2, lw=0.8, mfc=tk.C_ESM2, mec=tk.C_ESM2, markersize=4, label="MAIN (pass)"),
        Line2D([0], [0], marker="s", color=tk.C_ACCENT, lw=0.8, mfc=tk.C_ACCENT, mec=tk.C_ACCENT, markersize=4, label="MAIN (fail)"),
        Line2D([0], [0], marker="D", color=tk.C_B8, lw=0, mfc=tk.C_B8, mec=tk.C_B8, markersize=4, label="B8"),
        Line2D([0], [0], marker="P", color="#D55E00", lw=0, mfc="white", mec="#D55E00", markersize=5, label="1-B8 (Zn)"),
    ]
    ax1.legend(handles=leg_handles, loc="lower left", bbox_to_anchor=(-0.05, 1.005), ncol=4, fontsize=8.0,
               frameon=False, handlelength=1.0, handletextpad=0.3, columnspacing=0.6)
    tk.panel_letter(fig, "a", 2, 2)
    layers = [0, 8, 16, 25, 33]
    curves = [
        ("TM", ls5[ls5["probe"] == "A"].sort_values("layer")["cv_mean_auroc"].to_numpy(), "o"),
        ("SP", ls5[ls5["probe"] == "B"].sort_values("layer")["cv_mean_auroc"].to_numpy(), "^"),
        ("Active site", [sel["ActSite_x_SP"]["A"]["layer_scan_cv"][str(L)] for L in layers], "s"),
        ("Zn2+ bind", [sel["ZnBind_x_TM"]["A"]["layer_scan_cv"][str(L)] for L in layers], "v"),
        ("Disulfide", [sel["Disulfid_x_TM"]["A"]["layer_scan_cv"][str(L)] for L in layers], "D"),
    ]
    curve_cols = ["#0072B2", "#009E73", "#D55E00", "#CC79A7", "#4A4A4A"]
    curve_ls = ["-", "--", "-", "-.", ":"]
    for j, (lbl, vals, mk) in enumerate(curves):
        ax2.plot(layers, vals, marker=mk, ls=curve_ls[j], lw=1.0, ms=3.0, color=curve_cols[j], label=lbl)
    ax2.set_xticks(layers); ax2.set_xlim(-1, 34)
    ax2.set_ylim(0.64, 1.01)
    ax2.set_xlabel("ESM-2 650M layer")
    ax2.set_ylabel("CV AUROC")
    ax2.grid(axis="y", color=tk.C_GRID, lw=0.5)
    ax2.legend(loc="lower right", ncol=2, fontsize=8.2, frameon=False, handlelength=1.2, columnspacing=1.0)
    tk.panel_letter(fig, "b", 2, 77)
    tk.save_figure(fig, "fig4_extra_feature_pairs")

if __name__ == "__main__":
    funcs = {"fig1": make_fig1, "fig2": make_fig2, "fig3": make_fig3, "fig4": make_fig4, "s1": make_fig_s1, "s2": make_fig_s2, "s3": make_fig_s3}
    args = sys.argv[1:] or list(funcs)
    for a in args:
        funcs[a]()
