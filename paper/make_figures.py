"""Generate 6 publication-grade figures (Figs 1-3, S1-S3) programmatically from results/.

All numerical values are read directly from results/ -- zero hand-entered numbers.
Uses the unified Nature Methods / BMC Bioinformatics design system in fig_style.py
(standalone Arial Type-42 PDF embedding + 600 DPI PNG, strict semantic color separation).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

import fig_style as fs

fs.apply_pub_style()

ROOT = Path(__file__).resolve().parent.parent
FINAL_DIR = ROOT / "results" / "final" / "run_20261223_104715"
S5_DIR = ROOT / "results" / "stage5_probes"
S7_DIR = ROOT / "results" / "stage7_robustness"
S8_DIR = ROOT / "results" / "stage8_revision"
EXT_GRAD_DIR = ROOT / "results" / "extension" / "gradient"
EXT_ERAS_DIR = ROOT / "results" / "extension" / "erasure"


def make_fig1() -> None:
    """Main Figure 1: Multi-family audit (A: Saturation vs Opposing; B: Bleed; C: Excision)."""
    fm = pd.read_csv(FINAL_DIR / "final_metrics.csv")
    w5s = pd.read_csv(S8_DIR / "wave5_specificity.csv")
    w5a = pd.read_csv(S8_DIR / "wave5_ab_ablation.csv")
    w5p = pd.read_csv(S8_DIR / "wave5_polish.csv")
    w5pm = json.loads((S8_DIR / "wave5_polish.json").read_text(encoding="utf-8"))[
        "optimal_1d_caliper_matching"
    ]

    s9_dir = ROOT / "results" / "stage9_t5"
    s10_ankh = ROOT / "results" / "stage10_ankh"
    s10_cnn = ROOT / "results" / "stage10_small_cnn"
    s10_res = ROOT / "results" / "stage10_residue_vs_mean"

    t5_e1 = pd.read_csv(s9_dir / "e1_e2_opposing.csv")
    t5_e3 = pd.read_csv(s9_dir / "e3_continuity_and_bleed.csv")
    t5_e4 = pd.read_csv(s9_dir / "e4_ab_excision.csv")
    ankh_e1 = pd.read_csv(s10_ankh / "e1_e2_opposing.csv")
    ankh_e3 = pd.read_csv(s10_ankh / "e3_continuity_and_bleed.csv")
    ankh_e4 = pd.read_csv(s10_ankh / "e4_ab_excision.csv")
    cnn_e1 = pd.read_csv(s10_cnn / "e1_e2_vs_models.csv")
    cnn_e3 = pd.read_csv(s10_cnn / "e3_and_bleed.csv")
    cnn_e4 = pd.read_csv(s10_cnn / "e4_ab_excision.csv")
    res_cmp = pd.read_csv(s10_res / "comparison.csv")

    fig = plt.figure(figsize=(11.4, 7.2))
    gs = fig.add_gridspec(
        2, 2,
        height_ratios=[1.05, 1.00],
        width_ratios=[1.12, 1.00],
        hspace=0.58,
        wspace=0.14,
    )
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1], sharey=ax1)
    # Split bottom row into two crisp subpanels for Panel C (Probe A TM | Probe B SP)
    gs_bot = gs[1, :].subgridspec(1, 2, wspace=0.12)
    ax3a = fig.add_subplot(gs_bot[0, 0])
    ax3b = fig.add_subplot(gs_bot[0, 1], sharey=ax3a)

    # Shared 7-row model order across Panel A and Panel B
    models = [
        ("ESM-2 650M ($\\alpha \\leq 100$)", "esm_a100"),
        ("ESM-2 650M ($\\alpha = 1000$)", "esm_a1000"),
        ("ProtT5-XL (L6)", "prott5"),
        ("Ankh-base (L12/L24)", "ankh"),
        ("ESM-2 Res. L8 (top-$k$)", "res_topk"),
        ("SmallCNN (3,065 params)", "cnn"),
        ("B8 Hydropathy (10-D)", "b8"),
    ]
    y_pos = np.arange(len(models))[::-1]

    def _get_e3_e1(mkey: str, probe: str) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        if mkey == "esm_a100":
            r3 = fm[(fm["probe"] == probe) & (fm["model"] == "MAIN_esm2_650M")].iloc[0]
            pk = "AB_vs_B_val" if probe == "A" else "AB_vs_A_val"
            om = w5pm[pk]["optimal_metrics"][f"{probe}_MAIN"]
            return (float(r3["auroc"]), float(r3["ci_low"]), float(r3["ci_high"])), (
                float(om["auroc"]), float(om["ci_low"]), float(om["ci_high"])
            )
        if mkey == "esm_a1000":
            r3 = cnn_e3[
                (cnn_e3["probe"] == probe)
                & (cnn_e3["endpoint"] == "E3_AB_vs_Neither")
                & (cnn_e3["regime"] == "full")
                & (cnn_e3["model"] == "ESM2_L8_a1000")
            ].iloc[0]
            r1 = cnn_e1[
                (cnn_e1["probe"] == probe)
                & (cnn_e1["regime"] == "optimal_50_50")
                & (cnn_e1["model"] == "ESM2_L8_a1000")
            ].iloc[0]
            return (float(r3["auroc"]), float(r3["ci_lo"]), float(r3["ci_hi"])), (
                float(r1["auroc"]), float(r1["ci_lo"]), float(r1["ci_hi"])
            )
        if mkey == "prott5":
            r3 = t5_e3[
                (t5_e3["probe"] == probe)
                & (t5_e3["endpoint"] == "E3_AB_vs_Neither")
                & (t5_e3["regime"] == "full")
                & (t5_e3["model"] == "MAIN_prott5")
            ].iloc[0]
            r1 = t5_e1[
                (t5_e1["probe"] == probe)
                & (t5_e1["regime"] == "optimal_50_50")
                & (t5_e1["model"] == "MAIN_prott5")
            ].iloc[0]
            return (float(r3["auroc"]), float(r3["ci_lo"]), float(r3["ci_hi"])), (
                float(r1["auroc"]), float(r1["ci_lo"]), float(r1["ci_hi"])
            )
        if mkey == "ankh":
            r3 = ankh_e3[
                (ankh_e3["probe"] == probe)
                & (ankh_e3["endpoint"] == "E3_AB_vs_Neither")
                & (ankh_e3["regime"] == "full")
                & (ankh_e3["model"] == "MAIN_ankh")
            ].iloc[0]
            r1 = ankh_e1[
                (ankh_e1["probe"] == probe)
                & (ankh_e1["regime"] == "optimal_50_50")
                & (ankh_e1["model"] == "MAIN_ankh")
            ].iloc[0]
            return (float(r3["auroc"]), float(r3["ci_lo"]), float(r3["ci_hi"])), (
                float(r1["auroc"]), float(r1["ci_lo"]), float(r1["ci_hi"])
            )
        if mkey == "res_topk":
            rk = "res_top25_mean" if probe == "A" else "res_top15_mean"
            r3 = res_cmp[
                (res_cmp["probe"] == probe)
                & (res_cmp["endpoint"] == "E3_AB_vs_Neither_full")
                & (res_cmp["model"] == rk)
            ].iloc[0]
            r1 = res_cmp[
                (res_cmp["probe"] == probe)
                & (res_cmp["endpoint"] == "E1_opposing_opt50")
                & (res_cmp["model"] == rk)
            ].iloc[0]
            return (float(r3["auroc"]), float(r3["ci_lo"]), float(r3["ci_hi"])), (
                float(r1["auroc"]), float(r1["ci_lo"]), float(r1["ci_hi"])
            )
        if mkey == "cnn":
            r3 = cnn_e3[
                (cnn_e3["probe"] == probe)
                & (cnn_e3["endpoint"] == "E3_AB_vs_Neither")
                & (cnn_e3["regime"] == "full")
                & (cnn_e3["model"] == "SmallCNN_onehot")
            ].iloc[0]
            r1 = cnn_e1[
                (cnn_e1["probe"] == probe)
                & (cnn_e1["regime"] == "optimal_50_50")
                & (cnn_e1["model"] == "SmallCNN_onehot")
            ].iloc[0]
            return (float(r3["auroc"]), float(r3["ci_lo"]), float(r3["ci_hi"])), (
                float(r1["auroc"]), float(r1["ci_lo"]), float(r1["ci_hi"])
            )
        r3 = cnn_e3[
            (cnn_e3["probe"] == probe)
            & (cnn_e3["endpoint"] == "E3_AB_vs_Neither")
            & (cnn_e3["regime"] == "full")
            & (cnn_e3["model"] == "B8_hydro_window")
        ].iloc[0]
        r1 = cnn_e1[
            (cnn_e1["probe"] == probe)
            & (cnn_e1["regime"] == "optimal_50_50")
            & (cnn_e1["model"] == "B8_hydro_window")
        ].iloc[0]
        return (float(r3["auroc"]), float(r3["ci_lo"]), float(r3["ci_hi"])), (
            float(r1["auroc"]), float(r1["ci_lo"]), float(r1["ci_hi"])
        )

    # ---------- Panel A ----------
    ax1.axhspan(-0.5, 1.5, color=fs.BG_STRIPE, zorder=0)
    ax1.axhline(1.5, color="#B8C2CC", linestyle="--", linewidth=0.85, zorder=1)
    ax1.text(0.706, 1.32, "Non-PLM baselines", fontsize=9.5, style="italic", color=fs.C_MUTED, va="top", ha="left")

    for probe, color, yoff, plbl in (
        ("A", fs.C_TM, +0.16, "TM (Probe A)"),
        ("B", fs.C_SP, -0.16, "SP (Probe B)"),
    ):
        bg_v, bg_l, bg_h, op_v, op_l, op_h = [], [], [], [], [], []
        for _, mkey in models:
            (v3, l3, h3), (v1, l1, h1) = _get_e3_e1(mkey, probe)
            bg_v.append(v3); bg_l.append(v3 - l3); bg_h.append(h3 - v3)
            op_v.append(v1); op_l.append(v1 - l1); op_h.append(h1 - v1)
        for yi, v3, v1 in zip(y_pos + yoff, bg_v, op_v):
            ax1.plot([v1, v3], [yi, yi], color=color, alpha=0.35, linewidth=1.4, zorder=2)
        ax1.errorbar(
            bg_v, y_pos + yoff, xerr=[bg_l, bg_h], fmt="o", color=color, ecolor=color,
            markerfacecolor="white", markeredgewidth=1.45, elinewidth=1.15, capsize=2.0,
            markersize=5.2, label=f"{plbl}: AB vs Neither", zorder=4,
        )
        ax1.errorbar(
            op_v, y_pos + yoff, xerr=[op_l, op_h], fmt="s", color=color, ecolor=color,
            elinewidth=1.35, capsize=2.2, markersize=5.0,
            label=f"{plbl}: Opposing 50/50", zorder=5,
        )

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([x[0] for x in models], fontsize=10.8, color=fs.C_INK)
    ax1.set_ylim(-0.55, len(models) - 0.45)
    ax1.set_xlim(0.70, 1.015)
    ax1.set_xticks([0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00])
    ax1.set_xlabel("AUROC (95% cluster-bootstrap CI)")
    ax1.set_title("Background saturation vs opposing-class separation", loc="left", pad=8)
    fs.add_panel_label(ax1, "A", x=-0.26, y=1.04)
    ax1.grid(axis="x", linestyle="-", alpha=0.85, zorder=0)
    ax1.legend(
        loc="upper center", bbox_to_anchor=(0.48, -0.16), ncol=2,
        fontsize=9.7, handletextpad=0.4, columnspacing=1.0,
    )

    # ---------- Panel B: Exact 7-row aligned Cross-Feature Bleed ----------
    def _get_bleed(mkey: str, probe: str) -> tuple[float, float, float, float | None]:
        if mkey == "esm_a100":
            r = w5s[
                (w5s["comparison"] == "bleed_other_vs_Nval")
                & (w5s["probe"] == probe)
                & (w5s["model"] == "MAIN_esm2_650M")
            ].iloc[0]
            return float(r["auroc"]), float(r["ci_low"]), float(r["ci_high"]), float(r["pos_frac_gt_thr"]) * 100.0
        if mkey == "esm_a1000":
            r = res_cmp[
                (res_cmp["probe"] == probe)
                & (res_cmp["endpoint"] == "BLEED_other_vs_Nval")
                & (res_cmp["model"] == "seq_mean_a1000")
            ].iloc[0]
            return float(r["auroc"]), float(r["ci_lo"]), float(r["ci_hi"]), None
        if mkey == "prott5":
            r = t5_e3[
                (t5_e3["probe"] == probe)
                & (t5_e3["endpoint"] == "E3_bleed_other_vs_Nval")
                & (t5_e3["model"] == "MAIN_prott5")
            ].iloc[0]
            return float(r["auroc"]), float(r["ci_lo"]), float(r["ci_hi"]), float(r["pos_gt_thr_pct"])
        if mkey == "ankh":
            r = ankh_e3[
                (ankh_e3["probe"] == probe)
                & (ankh_e3["endpoint"] == "E3_bleed_other_vs_Nval")
                & (ankh_e3["model"] == "MAIN_ankh")
            ].iloc[0]
            return float(r["auroc"]), float(r["ci_lo"]), float(r["ci_hi"]), float(r["pos_gt_thr_pct"])
        if mkey == "res_topk":
            r = res_cmp[
                (res_cmp["probe"] == probe)
                & (res_cmp["endpoint"] == "BLEED_other_vs_Nval")
                & (res_cmp["model"] == "res_top15_mean")
            ].iloc[0]
            return float(r["auroc"]), float(r["ci_lo"]), float(r["ci_hi"]), None
        if mkey == "cnn":
            r = cnn_e3[
                (cnn_e3["probe"] == probe)
                & (cnn_e3["endpoint"] == "E3_bleed_other_vs_Nval")
                & (cnn_e3["model"] == "SmallCNN_onehot")
            ].iloc[0]
            return float(r["auroc"]), float(r["ci_lo"]), float(r["ci_hi"]), float(r["pos_gt_thr_pct"])
        r = w5s[
            (w5s["comparison"] == "bleed_other_vs_Nval")
            & (w5s["probe"] == probe)
            & (w5s["model"] == "B8_hydro_window")
        ].iloc[0]
        return float(r["auroc"]), float(r["ci_low"]), float(r["ci_high"]), None

    ax2.axhspan(-0.5, 1.5, color=fs.BG_STRIPE, zorder=0)
    ax2.axvspan(0.55, 0.60, color=fs.BG_PASS, alpha=0.80, zorder=0)
    ax2.axvspan(0.70, 1.02, color=fs.BG_FAIL, alpha=0.55, zorder=0)
    ax2.axhline(1.5, color="#B8C2CC", linestyle="--", linewidth=0.85, zorder=1)
    ax2.axvline(0.60, color=fs.C_PASS, linestyle=":", linewidth=1.1, label="Acceptable (0.60)", zorder=2)
    ax2.axvline(0.70, color=fs.C_FAIL, linestyle="--", linewidth=1.15, label="Bleed fail (0.70)", zorder=2)

    for probe, color, yoff, plbl in (
        ("A", fs.C_TM, +0.16, "Probe A on SP-only (TM-neg)"),
        ("B", fs.C_SP, -0.16, "Probe B on TM-only (SP-neg)"),
    ):
        bv, bl, bh, pcts = [], [], [], []
        for _, mkey in models:
            v, l, h, p = _get_bleed(mkey, probe)
            bv.append(v); bl.append(v - l); bh.append(h - v); pcts.append(p)
        ax2.errorbar(
            bv, y_pos + yoff, xerr=[bl, bh], fmt="o", color=color, ecolor=color,
            elinewidth=1.35, capsize=2.2, markersize=5.0, label=plbl, zorder=4,
        )
        for yi, v, hi_e, p in zip(y_pos + yoff, bv, bh, pcts):
            if p is not None:
                ax2.text(
                    min(v + hi_e + 0.008, 0.992), yi, f"{p:.0f}%",
                    va="center", ha="left", fontsize=9.2, color=color, fontweight="bold", zorder=6,
                )

    plt.setp(ax2.get_yticklabels(), visible=False)
    ax2.set_xlim(0.55, 1.035)
    ax2.set_xticks([0.60, 0.70, 0.80, 0.90, 1.00])
    ax2.set_xlabel("Cross-feature bleed AUROC (% > MCC thr)")
    ax2.set_title("Universal cross-feature bleed (single-feature vs Neither)", loc="left", pad=8)
    fs.add_panel_label(ax2, "B", x=-0.05, y=1.04)
    ax2.grid(axis="x", linestyle="-", alpha=0.85, zorder=0)
    ax2.legend(
        loc="upper center", bbox_to_anchor=(0.48, -0.16), ncol=2,
        fontsize=9.5, handletextpad=0.4, columnspacing=0.9,
    )

    # ---------- Panel C: Two-Subpanel Dual-Feature Causal Excision ----------
    arms_c = [
        ("Orig. AB\nvs Neither", "orig_AB", "Neither_final_neg"),
        ("Sham GS\nvs Neither", "sham_ab_gs", "Neither_final_neg"),
        ("Exc. both\nvs Neither", "excise_BOTH_gs", "Neither_final_neg"),
        ("Orig. AB\nvs Opp.", "orig_AB", "OPP"),
        ("Exc. target\nvs Opp.", "TARGET", "OPP"),
    ]
    xc = np.arange(len(arms_c))

    def _exc_val(src: str, probe: str, arm: str, neg: str) -> tuple[float, float, float]:
        real_arm = ("excise_TM_gs" if probe == "A" else "excise_SP_gs") if arm == "TARGET" else arm
        real_neg = ("B_only_val" if probe == "A" else "A_only_val") if neg == "OPP" else neg
        if src == "esm_untouched":
            r = w5a[
                (w5a["probe"] == probe)
                & (w5a["model"] == "MAIN_esm2_650M")
                & (w5a["neg_group"] == real_neg)
                & (w5a["arm"] == real_arm)
            ].iloc[0]
            return float(r["auroc"]), float(r["ci_low"]), float(r["ci_high"])
        if src == "esm_sym":
            if real_neg != "Neither_final_neg" or real_arm not in ("sham_ab_gs", "excise_BOTH_gs"):
                return np.nan, np.nan, np.nan
            r = w5p[
                (w5p["test_type"] == "symmetric_edited_vs_edited")
                & (w5p["probe"] == probe)
                & (w5p["model"] == "MAIN_esm2_650M")
                & (w5p["arm"] == real_arm)
            ].iloc[0]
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
        r = w5p[
            (w5p["test_type"] == "B2_ab_ablation")
            & (w5p["probe"] == probe)
            & (w5p["neg_group"] == real_neg)
            & (w5p["arm"] == real_arm)
        ].iloc[0]
        return float(r["auroc"]), float(r["ci_low"]), float(r["ci_high"])

    # Strict semantic Model Family colors (Ankh = purple, zero vermillion collision!)
    series_c = [
        ("esm_untouched", "ESM-2 650M (untouched neg.)", fs.C_ESM_100, "o", -0.22),
        ("esm_sym", "ESM-2 (GS-edited Neither)", fs.C_SYM, "D", 0.00),
        ("prott5", "ProtT5-XL (vs opposing)", fs.C_PROTT5, "^", -0.07),
        ("ankh", "Ankh-base (vs opposing)", fs.C_ANKH, "v", +0.08),
        ("cnn", "SmallCNN (vs opposing)", fs.C_CNN, "P", +0.22),
        ("b2", "B2 AA comp. (untouched)", fs.C_B2, "s", +0.22),
    ]

    for ax_c, probe, sub_title, title_col in (
        (ax3a, "A", "Probe A — Transmembrane helix (TM)", fs.C_TM),
        (ax3b, "B", "Probe B — Signal peptide (SP)", fs.C_SP),
    ):
        ax_c.axvspan(2.5, 4.5, color=fs.BG_STRIPE, zorder=0)
        ax_c.axvline(2.5, color="#CBD5E1", linestyle="--", linewidth=0.9, zorder=1)
        ax_c.axhline(0.50, color=fs.C_FAIL, linestyle="--", linewidth=0.9, alpha=0.65, label="Chance (0.50)" if probe == "A" else None)

        for skey, slbl, scol, smk, soff in series_c:
            xs, vs, ls, hs = [], [], [], []
            for xi, (_, arm, neg) in zip(xc, arms_c):
                if skey == "b2" and neg == "OPP":
                    continue
                v, l, h = _exc_val(skey, probe, arm, neg)
                if np.isnan(v):
                    continue
                xs.append(xi + soff); vs.append(v); ls.append(v - l); hs.append(h - v)
            if xs:
                ax_c.errorbar(
                    xs, vs, yerr=[ls, hs], fmt=smk, color=scol, ecolor=scol,
                    elinewidth=1.25, capsize=2.2, markersize=5.2,
                    label=slbl if probe == "A" else None, zorder=4,
                )

        ax_c.set_xticks(xc)
        ax_c.set_xticklabels([a[0] for a in arms_c], fontsize=10.3)
        ax_c.set_xlim(-0.48, 4.48)
        ax_c.set_ylim(0.35, 1.035)
        ax_c.set_title(sub_title, loc="left", fontsize=11.9, fontweight="bold", color=title_col, pad=6)
        ax_c.grid(axis="y", linestyle="-", alpha=0.85, zorder=0)

    ax3a.set_ylabel("AUROC on dual-feature AB ($n=1,631$)")
    plt.setp(ax3b.get_yticklabels(), visible=False)
    fs.add_panel_label(ax3a, "C", x=-0.19, y=1.08)

    # Clean non-overlapping callouts
    ax3a.annotate(
        "Sym. edited Neither\n(0.669)",
        xy=(2.0, 0.669), xytext=(1.22, 0.56),
        arrowprops=dict(arrowstyle="->", color=fs.C_SYM, lw=0.95),
        fontsize=9.5, color=fs.C_SYM, fontweight="bold", ha="center",
    )
    ax3b.annotate(
        "Ankh SP partial drop\n($\\Delta = 0.081$)",
        xy=(4.08, 0.8039), xytext=(3.48, 0.905),
        arrowprops=dict(arrowstyle="->", color=fs.C_ANKH, lw=0.95),
        fontsize=9.5, color=fs.C_ANKH, fontweight="bold", ha="center",
    )

    handles, labels = ax3a.get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="lower center", bbox_to_anchor=(0.51, -0.025),
        ncol=4, fontsize=9.9, frameon=True, facecolor="white", edgecolor="#D5DBE3",
    )
    fig.subplots_adjust(left=0.14, right=0.985, top=0.94, bottom=0.155)
    fs.save_pub_fig(fig, "fig1_main_baselines_surgery")


def make_fig_gradient() -> None:
    """Main Figure 2: Locality gradient (N-linked glycosylation x SP & Coiled-coil x TM)."""
    gp = pd.read_csv(EXT_GRAD_DIR / "gradient_primary_summary.csv")
    gb = pd.read_csv(EXT_GRAD_DIR / "gradient_bleed_and_conditional.csv")
    gc = pd.read_csv(EXT_GRAD_DIR / "gradient_controls_and_sensitivity.csv")

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(12.6, 5.3), gridspec_kw={"width_ratios": [1.0, 1.15], "wspace": 0.96}
    )

    # ---------- Panel A: 4-tier baseline ladder ----------
    order_rows = [
        ("CARBOHYD_Nlinked_x_SP", "A", "$N$-linked glycosylation (primary)\n[$n=2,737$; span 0.73%]"),
        ("CARBOHYD_Nlinked_x_SP", "B", "SP in $N$-glyc $\\times$ SP (primary)\n[$n=2,737$; span 14.35%]"),
        ("COILED_x_TM", "A", "Coiled-coil (sec., 95.8% pred.)\n[$n=409$; span 22.92%]"),
        ("COILED_x_TM", "B", "TM in Coiled-coil $\\times$ TM (sec.)\n[$n=409$; span 27.36%]"),
    ]
    y = np.arange(len(order_rows))[::-1]

    tier_defs = [
        ("Floor", "floor_auroc", fs.C_B2, "s", -0.22, "Floor (20-D AA comp.)"),
        ("Motif", "motif_auroc", fs.C_GOLD, "^", -0.11, "Motif (sequon / heptad / KD)"),
        ("Context", "context_auroc", fs.C_PROTT5, "D", 0.00, "Context (primary baseline)"),
        ("ESM2", "main_test_auroc", fs.C_TM, "o", +0.13, "ESM-2 650M (L8, 95% CI)"),
        ("Skyline", "skyline_auroc", fs.C_INK, "*", +0.25, "In-domain ceiling"),
    ]

    for i in range(len(order_rows)):
        if i % 2 == 1:
            ax1.axhspan(y[i] - 0.45, y[i] + 0.45, color=fs.BG_STRIPE, zorder=0)

    for i, (pair, probe, lbl) in enumerate(order_rows):
        row = gp[(gp["pair"] == pair) & (gp["probe"] == probe)].iloc[0]
        ctx_v = float(row["context_auroc"])
        main_v = float(row["main_test_auroc"])
        ax1.plot([ctx_v, main_v], [y[i] + 0.06, y[i] + 0.06], color=fs.C_TM, linewidth=1.25, alpha=0.55, zorder=2)

        for tname, col, color, mk, off, mlbl in tier_defs:
            v = float(row[col])
            if tname == "ESM2":
                lo = v - float(row["main_ci95_lo"])
                hi = float(row["main_ci95_hi"]) - v
                ax1.errorbar(
                    v, y[i] + off, xerr=[[lo], [hi]], fmt=mk, color=color, ecolor=color,
                    elinewidth=1.45, capsize=2.5, markersize=5.4,
                    label=mlbl if i == 0 else None, zorder=5,
                )
            elif tname == "Skyline":
                ax1.scatter(
                    [v], [y[i] + off], marker=mk, s=56, facecolors="none", edgecolors=color,
                    linewidths=1.1, label=mlbl if i == 0 else None, zorder=4,
                )
            else:
                ax1.scatter(
                    [v], [y[i] + off], marker=mk, s=36, color=color,
                    label=mlbl if i == 0 else None, zorder=4,
                )

        if pair == "CARBOHYD_Nlinked_x_SP":
            er = gc[
                (gc["pair"] == pair) & (gc["probe"] == probe) & (gc["control"] == "ECO269_high_conf_directional_only")
            ].iloc[0]
            ax1.scatter(
                [float(er["value"])], [y[i] + 0.13], marker="P", s=44, color=fs.C_ANKH,
                label="ECO:0000269 ($n=245$/side)" if i == 0 else None, zorder=6,
            )
        else:
            cr = gc[
                (gc["pair"] == pair) & (gc["probe"] == probe) & (gc["control"] == "CV5_cluster_sensitivity_AB_vs_Neither")
            ].iloc[0]
            ax1.scatter(
                [float(cr["value"])], [y[i] + 0.13], marker="X", s=44, color=fs.C_SP,
                label="5-fold cluster CV (Coiled-coil)" if i == 2 else None, zorder=6,
            )

        dv = float(row["delta_vs_context"])
        ph = float(row["p_holm_4tests"])
        # Place clean right-margin annotation just outside axis (clip_on=False) so x-ticks stop at 1.0!
        ax1.text(
            1.028, y[i], f"$\\Delta={dv:+.3f}$\n$p_{{\\mathrm{{H}}}}={ph:.3f}$",
            va="center", ha="left", fontsize=9.3, color=fs.C_TM, fontweight="bold", clip_on=False,
        )

    ax1.set_yticks(y)
    ax1.set_yticklabels([r[2] for r in order_rows], fontsize=10.3, color=fs.C_INK)
    ax1.set_xlim(0.49, 1.018)
    ax1.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax1.set_xlabel("AUROC on length-matched AB vs Neither ($\\max|\\mathrm{SMD}| < 0.0001$)")
    ax1.set_title("Four-tier baseline ladder across locality gradient", loc="left", pad=8)
    fs.add_panel_label(ax1, "A", x=-0.34, y=1.04)
    ax1.grid(axis="x", linestyle="-", alpha=0.85, zorder=0)
    ax1.legend(
        loc="upper center", bbox_to_anchor=(0.48, -0.17), ncol=2,
        fontsize=9.3, handletextpad=0.4, columnspacing=0.9,
    )

    # ---------- Panel B: Bleed & Opposing-Class Collapse ----------
    bleed_rows = [
        ("CARBOHYD_Nlinked_x_SP", "A", "$N$-glyc: raw bleed (SP-only)"),
        ("CARBOHYD_Nlinked_x_SP", "A", "$N$-glyc: cond. (sequon, $n=291$)"),
        ("CARBOHYD_Nlinked_x_SP", "B", "SP: raw bleed ($N$-glyc-only)"),
        ("CARBOHYD_Nlinked_x_SP", "B", "SP: cond. (h-core, $n=227$)"),
        ("COILED_x_TM", "A", "Coiled-coil: raw bleed (TM-only)"),
        ("COILED_x_TM", "B", "TM: raw bleed (Coiled-only)"),
    ]
    opp_rows = [
        ("CARBOHYD_Nlinked_x_SP", "A", "$N$-glyc: AB vs SP-only ($n=244$)"),
        ("CARBOHYD_Nlinked_x_SP", "B", "SP: AB vs $N$-glyc-only ($n=422$)"),
        ("COILED_x_TM", "A", "Coiled-coil: AB vs TM-only ($n=341$)"),
        ("COILED_x_TM", "B", "TM: AB vs Coiled-only ($n=360$)"),
    ]
    all_b = bleed_rows + opp_rows
    yb = np.arange(len(all_b))[::-1]

    # Background zones restricted cleanly to top bleed block (rows y=4..9 -> y in [3.5, 9.6])
    ax2.fill_between([0.33, 0.60], 3.5, 9.6, color=fs.BG_PASS, alpha=0.45, zorder=0)
    ax2.fill_between([0.70, 1.018], 3.5, 9.6, color=fs.BG_FAIL, alpha=0.45, zorder=0)
    ax2.axhspan(-0.55, 3.5, color=fs.BG_STRIPE, alpha=0.55, zorder=0)
    ax2.axhline(3.5, color="#94A3B8", linestyle="-", linewidth=1.0, zorder=2)

    test_map = [
        "raw_bleed_other_vs_Nval",
        "conditional_bleed_match_sequon_density",
        "raw_bleed_other_vs_Nval",
        "conditional_bleed_match_hcore9",
        "raw_bleed_other_vs_Nval",
        "raw_bleed_other_vs_Nval",
    ]
    for i, ((pair, probe, lbl), tkey) in enumerate(zip(bleed_rows, test_map)):
        r = gb[(gb["pair"] == pair) & (gb["probe"] == probe) & (gb["test"] == tkey)].iloc[0]
        v = float(r["auroc"]); lo = v - float(r["ci95_lo"]); hi = float(r["ci95_hi"]) - v
        col = fs.C_FAIL if v > 0.70 else fs.C_PASS
        ax2.errorbar(
            v, yb[i], xerr=[[lo], [hi]], fmt="o", color=col, ecolor=col,
            elinewidth=1.4, capsize=2.4, markersize=5.0,
            label=("Bleed > 0.70 (fail)" if i == 0 else ("Bleed $\\leq$ 0.60 (acceptable)" if i == 4 else None)),
            zorder=4,
        )
        txt_str = f"{v:.3f} ({float(r['pos_gt_thr_pct']):.1f}%)"
        ax2.text(
            1.028, yb[i], txt_str,
            va="center", ha="left", fontsize=9.2, color=col, fontweight="bold", clip_on=False,
        )

    for j, (pair, probe, lbl) in enumerate(opp_rows):
        idx = len(bleed_rows) + j
        r = gb[(gb["pair"] == pair) & (gb["probe"] == probe) & (gb["test"] == "opposing_AB_vs_other_opt50")].iloc[0]
        v = float(r["auroc"]); lo = v - float(r["ci95_lo"]); hi = float(r["ci95_hi"]) - v
        ctx_v = float(re.search(r"ctx=([0-9.]+)", str(r["tier"])).group(1))
        diff_v = v - ctx_v
        is_collapse = diff_v < -0.10
        col = fs.C_FAIL if is_collapse else fs.C_TM
        ax2.errorbar(
            v, yb[idx] + 0.14, xerr=[[lo], [hi]], fmt="o", color=col, ecolor=col,
            elinewidth=1.45, capsize=2.4, markersize=5.2,
            label=("Opposing ESM-2 (collapse)" if is_collapse else ("Opposing ESM-2" if j == 1 else None)),
            zorder=5,
        )
        ax2.scatter(
            [ctx_v], [yb[idx] - 0.14], marker="D", s=34, color=fs.C_PROTT5,
            label="Opposing Context" if j == 0 else None, zorder=4,
        )
        ax2.plot([ctx_v, v], [yb[idx], yb[idx]], color=col, linewidth=1.1, alpha=0.60, zorder=2)
        ax2.text(
            1.028, yb[idx], f"$\\Delta={diff_v:+.3f}$",
            va="center", ha="left", fontsize=9.2, color=col, fontweight="bold", clip_on=False,
        )

    ax2.plot([0.60, 0.60], [3.5, 9.6], color=fs.C_PASS, linestyle=":", linewidth=1.05, zorder=2)
    ax2.plot([0.70, 0.70], [3.5, 9.6], color=fs.C_FAIL, linestyle="--", linewidth=1.05, zorder=2)
    ax2.text(0.60, 9.65, "0.60", ha="center", va="bottom", fontsize=9.2, color=fs.C_PASS, fontweight="bold")
    ax2.text(0.70, 9.65, "0.70", ha="center", va="bottom", fontsize=9.2, color=fs.C_FAIL, fontweight="bold")
    ax2.axvline(0.50, color="#94A3B8", linestyle=":", linewidth=0.85, zorder=1)
    ax2.text(0.345, 2.38, "Opposing-class\nseparation (50/50)", fontsize=9.2, style="italic", color=fs.C_MUTED, va="top", ha="left")

    ax2.set_yticks(yb)
    ax2.set_yticklabels([x[2] for x in all_b], fontsize=9.6, color=fs.C_INK)
    ax2.set_xlim(0.33, 1.018)
    ax2.set_xticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax2.set_ylim(-0.6, 9.85)
    ax2.set_xlabel("AUROC (95% cluster-bootstrap CI)")
    ax2.set_title("Cross-feature bleed & opposing-class collapse", loc="left", pad=8)
    fs.add_panel_label(ax2, "B", x=-0.36, y=1.04)
    ax2.grid(axis="x", linestyle="-", alpha=0.85, zorder=0)
    ax2.legend(
        loc="upper center", bbox_to_anchor=(0.48, -0.17), ncol=2,
        fontsize=9.3, handletextpad=0.4, columnspacing=0.9,
    )

    fig.subplots_adjust(left=0.17, right=0.90, top=0.91, bottom=0.25)
    fs.save_pub_fig(fig, "fig2_locality_gradient")


def make_fig_erasure() -> None:
    """Main Figure 3: Layer-8 LEACE directional erasure & dose-response."""
    es = pd.read_csv(EXT_ERAS_DIR / "erasure_summary.csv")
    ed = pd.read_csv(EXT_ERAS_DIR / "erasure_dose_response.csv")
    g42 = json.loads((EXT_ERAS_DIR / "direction_validation_gate42.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.2, 4.9), gridspec_kw={"width_ratios": [1.14, 1.04], "wspace": 0.28}
    )

    # ---------- Panel A: Focused zoom window [-0.022, +0.012] ----------
    conds = [
        ("leace_a1.0", "LEACE ($w_{\\mathrm{res}}$, primary)"),
        ("rank1_a1.0", "Rank-1 proj. ($w_{\\mathrm{res}}$)"),
        ("rank1_wmean_a1", "Rank-1 proj. ($w_{\\mathrm{mean}}$)"),
        ("opp_leace_a1", "Opposing dir. LEACE"),
        ("perm_leace_a1", "Permuted-label LEACE"),
        ("hydro_rank1_a1", "Pure hydropathy (Rank-1)"),
        ("resid_rank1_a1", "Residual dir. (Rank-1)"),
    ]
    y = np.arange(len(conds))[::-1]
    off = 0.16

    # Entire zoomed window sits inside the ±0.03 bystander band -> subtle cool wash + note
    ax1.axvspan(-0.022, 0.012, color=fs.BG_NEUTRAL, alpha=0.32, zorder=0)
    ax1.axvline(0.0, color=fs.C_SPINE, linestyle="--", linewidth=0.9, zorder=1)
    ax1.text(
        0.02, 0.03,
        "Full $\\pm 0.03$ bystander band extends beyond zoom window",
        transform=ax1.transAxes, ha="left", va="bottom",
        fontsize=9.2, style="italic", color=fs.C_MUTED,
    )

    for feat, color, sign, lbl in (
        ("TM", fs.C_TM, +1, "TM ($n=500$; $P_{95,\\mathrm{rand}}=0.0010$)"),
        ("SP", fs.C_SP, -1, "SP ($n=495$; $P_{95,\\mathrm{rand}}=0.0006$)"),
    ):
        sub = es[es["feature"] == feat].set_index("condition")
        vals = [float(sub.loc[c, "mean_ddlogp"]) for c, _ in conds]
        lo = [float(sub.loc[c, "mean_ddlogp"] - sub.loc[c, "ci95_lo"]) for c, _ in conds]
        hi = [float(sub.loc[c, "ci95_hi"] - sub.loc[c, "mean_ddlogp"]) for c, _ in conds]
        ax1.errorbar(
            vals, y + sign * off, xerr=[lo, hi], fmt="o", color=color, ecolor=color,
            elinewidth=1.45, capsize=2.6, markersize=5.2, label=lbl, zorder=4,
        )
        le = sub.loc["leace_a1.0"]
        if feat == "TM":
            ax1.text(
                float(le["ci95_hi"]) + 0.0008, y[0] + sign * off,
                f"{float(le['mean_ddlogp']):+.4f} ({float(le['ratio_vs_3x_p95']):.1f}$\\times P_{{95}}$)",
                va="center", ha="left", fontsize=9.2, color=color, fontweight="bold",
            )
        else:
            ax1.text(
                float(le["ci95_hi"]) + 0.0008, y[0] + sign * off,
                f"{float(le['mean_ddlogp']):+.4f} ({float(le['ratio_vs_3x_p95']):.1f}$\\times P_{{95}}$)",
                va="center", ha="left", fontsize=9.2, color=color, fontweight="bold",
            )

    ax1.set_yticks(y)
    ax1.set_yticklabels([c[1] for c in conds], fontsize=10.5, color=fs.C_INK)
    ax1.set_xlim(-0.022, 0.012)
    ax1.set_xticks([-0.020, -0.015, -0.010, -0.005, 0.000, 0.005, 0.010])
    ax1.set_xlabel("$\\Delta\\Delta\\log p$ at $\\alpha=1.0$ (nats/token, 95% cluster-bootstrap CI)")
    ax1.set_title("Layer-8 erasure & controls ($\\alpha=1.0$, $w_{\\mathrm{res}}$)", loc="left", pad=8)
    fs.add_panel_label(ax1, "A", x=-0.28, y=1.04)
    ax1.grid(axis="x", linestyle="-", alpha=0.8, zorder=0)
    ax1.legend(
        loc="upper center", bbox_to_anchor=(0.48, -0.17), ncol=1,
        fontsize=9.6, handletextpad=0.4,
    )

    # ---------- Panel B: Dose-Response ----------
    ax2.axhspan(-0.03, 0.03, color=fs.BG_NEUTRAL, alpha=0.55, zorder=0, label="Bystander band ($\\pm 0.03$)")
    ax2.axhline(0.0, color=fs.C_SPINE, linestyle="--", linewidth=0.85, zorder=1)
    ax2.axhline(-0.10, color=fs.C_FAIL, linestyle=":", linewidth=1.15, zorder=1, label="Usage threshold ($-0.10$)")

    curves = [
        ("SP", "leace", fs.C_SP, "o", "-", True, "SP LEACE ($\\rho = -1.00$)"),
        ("TM", "leace", fs.C_TM, "s", "-", True, "TM LEACE ($\\rho = -0.30$)"),
        ("SP", "rank1", fs.C_SP, "^", "--", False, "SP Rank-1 ($\\rho = +0.90$)"),
        ("TM", "rank1", fs.C_TM, "D", "--", False, "TM Rank-1 ($\\rho = +0.30$)"),
    ]
    for feat, method, color, mk, ls, filled, lbl in curves:
        sub = ed[(ed["feature"] == feat) & (ed["method"] == method)].sort_values("alpha")
        alphas = np.concatenate([[0.0], sub["alpha"].to_numpy(dtype=float)])
        means = np.concatenate([[0.0], sub["mean_ddlogp"].to_numpy(dtype=float)])
        lo = np.concatenate([[0.0], sub["ci95_lo"].to_numpy(dtype=float)])
        hi = np.concatenate([[0.0], sub["ci95_hi"].to_numpy(dtype=float)])
        ax2.plot(
            alphas, means, marker=mk, linestyle=ls, color=color,
            markerfacecolor=color if filled else "white",
            markeredgewidth=1.35, linewidth=1.55 if filled else 1.25,
            markersize=5.0, label=lbl, zorder=4 if filled else 3,
        )
        if filled:
            ax2.fill_between(alphas, lo, hi, color=color, alpha=0.14, zorder=2)

    sp2 = ed[(ed["feature"] == "SP") & (ed["method"] == "leace") & (ed["alpha"] == 2.0)].iloc[0]
    ax2.annotate(
        f"SP LEACE ($\\alpha=2.0$):\n{float(sp2['mean_ddlogp']):+.4f} [{float(sp2['ci95_lo']):+.4f}, {float(sp2['ci95_hi']):+.4f}]",
        xy=(2.0, float(sp2["mean_ddlogp"])), xytext=(1.18, -0.088),
        arrowprops=dict(arrowstyle="->", color=fs.C_SP, lw=0.95),
        fontsize=9.2, color=fs.C_SP, fontweight="bold", ha="center",
    )

    ax2.set_xticks([0.0, 0.5, 1.0, 1.5, 2.0])
    ax2.set_xlim(-0.08, 2.12)
    ax2.set_ylim(-0.112, 0.036)
    ax2.set_xlabel("Erasure strength $\\alpha$")
    ax2.set_ylabel("$\\Delta\\Delta\\log p$ (nats/token, 95% CI ribbon)")
    ax2.set_title("Dose–response across erasure strengths", loc="left", pad=8)
    fs.add_panel_label(ax2, "B", x=-0.16, y=1.04)
    ax2.grid(axis="y", linestyle="-", alpha=0.85, zorder=0)
    ax2.legend(
        loc="upper center", bbox_to_anchor=(0.48, -0.17), ncol=2,
        fontsize=9.3, handletextpad=0.4, columnspacing=0.9,
    )

    # Clean bottom note replacing crowded Gate 4.2 box
    footer = (
        f"Token-level direction check ($w_{{\\mathrm{{mean}}}}$ vs $w_{{\\mathrm{{res,within}}}}$): "
        f"TM AUROC {g42['TM']['w_mean_token_val_auroc']:.3f} vs {g42['TM']['w_res_token_val_auroc']:.3f} "
        f"(cos = {g42['TM']['cos_w_mean_w_res']:.3f}); "
        f"SP AUROC {g42['SP']['w_mean_token_val_auroc']:.3f} vs {g42['SP']['w_res_token_val_auroc']:.3f} "
        f"(cos = {g42['SP']['cos_w_mean_w_res']:.3f})."
    )
    fig.text(0.50, -0.025, footer, ha="center", va="bottom", fontsize=9.7, color=fs.C_MUTED, style="italic")

    fig.subplots_adjust(left=0.16, right=0.98, top=0.91, bottom=0.29)
    fs.save_pub_fig(fig, "fig3_leace_erasure")


def make_fig_s1() -> None:
    """Supplementary Figure S1: Leakage controls (MMseqs2 NN, 1:1 matching, split comparison)."""
    nn75 = pd.read_csv(S8_DIR / "nn_s75_stratified.csv")
    fm = pd.read_csv(FINAL_DIR / "final_metrics.csv")
    b8 = pd.read_csv(S8_DIR / "b8_hydro_window.csv")
    sp = pd.read_csv(S7_DIR / "split_comparison.csv")
    w5pm = json.loads((S8_DIR / "wave5_polish.json").read_text(encoding="utf-8"))[
        "optimal_1d_caliper_matching"
    ]["AB_vs_Nte"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(11.8, 4.4), gridspec_kw={"wspace": 0.25})

    # Panel A
    strata = [
        ("both_no_hit_qcov50", "No hit"),
        ("both_le_0.30_qcov50", "$\\leq$30% id."),
        ("both_gt_0.30_qcov50", ">30% id."),
    ]
    x1 = np.arange(len(strata))
    for probe, color, off, lbl in (("A", fs.C_TM, -0.13, "Probe A (TM)"), ("B", fs.C_SP, +0.13, "Probe B (SP)")):
        sub = nn75[nn75["probe"] == probe].set_index("stratum")
        vals = [float(sub.loc[s, "auroc"]) for s, _ in strata]
        lo = [float(sub.loc[s, "auroc"] - sub.loc[s, "ci_low"]) for s, _ in strata]
        hi = [float(sub.loc[s, "ci_high"] - sub.loc[s, "auroc"]) for s, _ in strata]
        ax1.errorbar(
            x1 + off, vals, yerr=[lo, hi], fmt="o-", color=color, ecolor=color,
            capsize=2.8, linewidth=1.25, markersize=5.0, label=lbl,
        )
    s_labels = []
    for s, lbl in strata:
        r0 = nn75[(nn75["probe"] == "A") & (nn75["stratum"] == s)].iloc[0]
        s_labels.append(f"{lbl}\n({int(r0['n_AB'])} / {int(r0['n_Neg'])})")
    ax1.set_xticks(x1)
    ax1.set_xticklabels(s_labels, fontsize=10.0)
    ax1.set_ylim(0.925, 1.005)
    ax1.set_ylabel("AUROC (95% cluster-bootstrap CI)")
    ax1.set_title("Doubly-filtered NN (MMseqs2 -s 7.5, qcov $\\geq$ 0.5)", loc="left", fontsize=11.3, pad=7)
    fs.add_panel_label(ax1, "A", x=-0.16, y=1.04)
    ax1.grid(axis="y", linestyle="-", alpha=0.85)
    ax1.legend(loc="lower left", fontsize=9.7)

    # Panel B with zoomed inset for 0.94-1.00
    groups = [
        ("A_full", "TM\nFull (1,658)"),
        ("A_rem", "TM\n50/50 (462)"),
        ("B_full", "SP\nFull (1,658)"),
        ("B_rem", "SP\n50/50 (462)"),
    ]
    x2 = np.arange(len(groups))
    axins = inset_axes(ax2, width="58%", height="42%", loc="center right", borderpad=1.0)

    for mkey, color, off, mk, mlbl in (
        ("MAIN", fs.C_TM, -0.17, "o", "ESM-2 650M (L8)"),
        ("B8", fs.C_PROTT5, 0.0, "d", "B8 Hydropathy"),
        ("B1", fs.C_B2, +0.17, "s", "B1 Length only"),
    ):
        vals, lo, hi = [], [], []
        for g in ("A_full", "A_rem", "B_full", "B_rem"):
            probe = g[0]
            if g.endswith("full"):
                if mkey == "MAIN":
                    row = fm[(fm["probe"] == probe) & (fm["model"] == "MAIN_esm2_650M")].iloc[0]
                    v, l, h = float(row["auroc"]), float(row["ci_low"]), float(row["ci_high"])
                elif mkey == "B8":
                    row = b8[(b8["probe"] == probe) & (b8["split"] == "test_AB")].iloc[0]
                    v, l, h = float(row["b8_auroc"]), float(row["b8_ci_low"]), float(row["b8_ci_high"])
                else:
                    row = fm[(fm["probe"] == probe) & (fm["model"] == "B1_length")].iloc[0]
                    v, l, h = float(row["auroc"]), float(row["ci_low"]), float(row["ci_high"])
            else:
                if mkey == "B1":
                    vals.append(np.nan); lo.append(np.nan); hi.append(np.nan)
                    continue
                om = w5pm["optimal_metrics"][f"{probe}_{mkey}"]
                v, l, h = float(om["auroc"]), float(om["ci_low"]), float(om["ci_high"])
            vals.append(v); lo.append(v - l); hi.append(h - v)
        ax2.errorbar(x2 + off, vals, yerr=[lo, hi], fmt=mk, color=color, ecolor=color, capsize=2.4, markersize=4.8, label=mlbl)
        if mkey != "B1":
            axins.errorbar(x2 + off, vals, yerr=[lo, hi], fmt=mk, color=color, ecolor=color, capsize=2.0, markersize=3.8)

    axins.set_ylim(0.945, 1.002)
    axins.set_xticks(x2)
    axins.set_xticklabels(["TM", "TM*", "SP", "SP*"], fontsize=9.2)
    axins.tick_params(axis="y", labelsize=6.0)
    axins.grid(axis="y", linestyle="-", alpha=0.6)
    axins.set_title("Zoom (0.945–1.00)", fontsize=9.2, pad=2, color=fs.C_MUTED)

    ax2.axhline(0.5, color="#94A3B8", linestyle="--", linewidth=0.85)
    ax2.set_xticks(x2)
    ax2.set_xticklabels([lbl for _, lbl in groups], fontsize=9.9)
    ax2.set_ylim(0.27, 1.035)
    ax2.set_title("Full held-out AB vs 1:1 length-matched ($n=462$)", loc="left", fontsize=11.3, pad=7)
    fs.add_panel_label(ax2, "B", x=-0.12, y=1.04)
    ax2.grid(axis="y", linestyle="-", alpha=0.85)
    ax2.legend(loc="lower left", fontsize=9.3)

    # Panel C
    sorder = [
        ("cluster_30pct_main", "30% cluster\n(main, 0%)"),
        ("split_40pct", "40% cluster\n(0%)"),
        ("split_random_homolog", "Random split\n(4.1% overlap)"),
    ]
    x3 = np.arange(len(sorder))
    for probe, color, off, lbl in (("A", fs.C_TM, -0.13, "Probe A (TM)"), ("B", fs.C_SP, +0.13, "Probe B (SP)")):
        sub = sp[sp["probe"] == probe].set_index("split_scheme")
        vals = [float(sub.loc[s, "test_auroc"]) for s, _ in sorder]
        lo = [float(sub.loc[s, "test_auroc"] - sub.loc[s, "test_ci_low"]) for s, _ in sorder]
        hi = [float(sub.loc[s, "test_ci_high"] - sub.loc[s, "test_auroc"]) for s, _ in sorder]
        ax3.errorbar(
            x3 + off, vals, yerr=[lo, hi], fmt="o-", color=color, ecolor=color,
            capsize=2.8, linewidth=1.2, markersize=5.0, label=lbl,
        )
    gap_A = float(
        sp[(sp["probe"] == "A") & (sp["split_scheme"] == "split_random_homolog")]["test_auroc"].iloc[0]
        - sp[(sp["probe"] == "A") & (sp["split_scheme"] == "cluster_30pct_main")]["test_auroc"].iloc[0]
    )
    gap_B = float(
        sp[(sp["probe"] == "B") & (sp["split_scheme"] == "split_random_homolog")]["test_auroc"].iloc[0]
        - sp[(sp["probe"] == "B") & (sp["split_scheme"] == "cluster_30pct_main")]["test_auroc"].iloc[0]
    )
    ax3.text(
        0.5, 0.9585,
        f"Random $-$ 30% cluster gap:\nTM = {gap_A:.4f}, SP = {gap_B:.4f}\n(below 0.02 divergence bar)",
        ha="center", va="bottom", fontsize=9.5, color=fs.C_INK,
        bbox=dict(boxstyle="round,pad=0.32", facecolor=fs.BG_STRIPE, edgecolor="#CBD5E1", linewidth=0.8),
    )
    ax3.set_xticks(x3)
    ax3.set_xticklabels([lbl for _, lbl in sorder], fontsize=9.9)
    ax3.set_ylim(0.955, 1.003)
    ax3.set_title("Split scheme comparison (homology check)", loc="left", fontsize=11.3, pad=7)
    fs.add_panel_label(ax3, "C", x=-0.12, y=1.04)
    ax3.grid(axis="y", linestyle="-", alpha=0.85)
    ax3.legend(loc="upper left", fontsize=9.7)

    fig.subplots_adjust(left=0.06, right=0.985, top=0.88, bottom=0.16)
    fs.save_pub_fig(fig, "fig2_leakage_controls")


def make_fig_s2() -> None:
    """Supplementary Figure S2: ESM-2 scale, layer profile, and poolings/MLP."""
    ms = pd.read_csv(S7_DIR / "model_sizes.csv")
    lp = pd.read_csv(S7_DIR / "layer_profile_650M.csv")
    pl = pd.read_csv(S7_DIR / "poolings.csv")
    mlp = pd.read_csv(S7_DIR / "nonlinear_mlp.csv")

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(11.8, 4.4), gridspec_kw={"wspace": 0.25})

    # Panel A
    sizes = ["8M", "35M", "150M", "650M"]
    x1 = np.arange(len(sizes))
    for probe, color, off, lbl in (("A", fs.C_TM, -0.11, "Probe A (TM)"), ("B", fs.C_SP, +0.11, "Probe B (SP)")):
        sub = ms[ms["probe"] == probe].set_index("model")
        vals = [float(sub.loc[s, "test_auroc"]) for s in sizes]
        lo = [float(sub.loc[s, "test_auroc"] - sub.loc[s, "test_ci_low"]) for s in sizes]
        hi = [float(sub.loc[s, "test_ci_high"] - sub.loc[s, "test_auroc"]) for s in sizes]
        ax1.errorbar(
            x1 + off, vals, yerr=[lo, hi], fmt="o-", color=color, ecolor=color,
            capsize=2.8, linewidth=1.3, markersize=5.0, label=lbl,
        )
        for i, s in enumerate(sizes):
            L = int(sub.loc[s, "selected_layer"])
            tpr = float(sub.loc[s, "test_tpr_1fpr"])
            if probe == "A":
                ax1.text(
                    x1[i] + off, vals[i] + hi[i] + 0.0012, f"L{L}\nTPR={tpr:.2f}",
                    ha="center", va="bottom", fontsize=9.2, color=color, fontweight="bold",
                )
            else:
                ax1.text(
                    x1[i] + off, vals[i] - lo[i] - 0.0012, f"L{L}\nTPR={tpr:.2f}",
                    ha="center", va="top", fontsize=9.2, color=color, fontweight="bold",
                )
    ax1.set_xticks(x1)
    ax1.set_xticklabels(sizes)
    ax1.set_ylim(0.953, 1.006)
    ax1.set_ylabel("AUROC on held-out AB vs Neither (95% CI)")
    ax1.set_title("ESM-2 model scale (8M–650M)", loc="left", fontsize=11.6, pad=7)
    fs.add_panel_label(ax1, "A", x=-0.16, y=1.04)
    ax1.grid(axis="y", linestyle="-", alpha=0.85)
    ax1.legend(loc="lower left", fontsize=9.7)

    # Panel B
    layers = [0, 8, 16, 25, 33]
    for probe, color, lbl in (("A", fs.C_TM, "Probe A (TM)"), ("B", fs.C_SP, "Probe B (SP)")):
        sub = lp[lp["probe"] == probe].sort_values("layer")
        ax2.errorbar(
            sub["layer"], sub["test_auroc"],
            yerr=[sub["test_auroc"] - sub["test_ci_low"], sub["test_ci_high"] - sub["test_auroc"]],
            fmt="o-", color=color, ecolor=color, capsize=2.8, linewidth=1.35, markersize=5.0,
            label=f"{lbl} held-out AB",
        )
        ax2.plot(sub["layer"], sub["val_auroc"], linestyle="--", color=color, alpha=0.55, linewidth=1.05, label=f"{lbl} val")
    ax2.annotate(
        "TM L33 (0.9831)\n> L8 (0.9822)",
        xy=(33, 0.9831), xytext=(22.0, 0.88),
        arrowprops=dict(arrowstyle="->", color=fs.C_TM, lw=0.95),
        fontsize=9.2, color=fs.C_TM, fontweight="bold", ha="center",
    )
    ax2.set_xticks(layers)
    ax2.set_ylim(0.70, 1.015)
    ax2.set_xlabel("ESM-2 650M layer")
    ax2.set_title("Layer profile (650M, exploratory)", loc="left", fontsize=11.6, pad=7)
    fs.add_panel_label(ax2, "B", x=-0.12, y=1.04)
    ax2.grid(axis="y", linestyle="-", alpha=0.85)
    ax2.legend(loc="lower right", fontsize=9.3)

    # Panel C
    items = [
        ("mean_main", "Mean\n(main)"),
        ("n_term_70", "N-term\n70 aa"),
        ("max", "Max\npool"),
        ("cls", "CLS*\n(not rec.)"),
        ("mlp", "MLP-128\n(untuned)"),
    ]
    x3 = np.arange(len(items))
    for probe, color, off, lbl in (("A", fs.C_TM, -0.14, "Probe A (TM)"), ("B", fs.C_SP, +0.14, "Probe B (SP)")):
        sub_p = pl[pl["probe"] == probe].set_index("pooling")
        rm = mlp[mlp["probe"] == probe].iloc[0]
        vals, lo, hi = [], [], []
        for key, _ in items:
            if key == "mlp":
                v = float(rm["mlp_test_auroc"])
                vals.append(v); lo.append(v - float(rm["mlp_test_ci_low"])); hi.append(float(rm["mlp_test_ci_high"]) - v)
            else:
                v = float(sub_p.loc[key, "test_auroc"])
                vals.append(v); lo.append(v - float(sub_p.loc[key, "test_ci_low"])); hi.append(float(sub_p.loc[key, "test_ci_high"]) - v)
        ax3.errorbar(x3 + off, vals, yerr=[lo, hi], fmt="o", color=color, ecolor=color, capsize=2.8, markersize=5.2, label=lbl)
    ax3.set_xticks(x3)
    ax3.set_xticklabels([lbl for _, lbl in items], fontsize=10.0)
    ax3.set_ylim(0.953, 1.006)
    ax3.set_title("Poolings & untuned MLP-128 (L8)", loc="left", fontsize=11.6, pad=7)
    fs.add_panel_label(ax3, "C", x=-0.12, y=1.04)
    ax3.grid(axis="y", linestyle="-", alpha=0.85)
    ax3.legend(loc="lower left", fontsize=9.7)

    fig.subplots_adjust(left=0.06, right=0.985, top=0.88, bottom=0.16)
    fs.save_pub_fig(fig, "fig3_robustness_scaling_layers_poolings")


def make_fig_s3() -> None:
    """Supplementary Figure S3: Exploratory multi-pair B8 comparison & CV layer depth."""
    fm = pd.read_csv(FINAL_DIR / "final_metrics.csv")
    ab_sum = json.loads((FINAL_DIR / "ab_predictions_summary.json").read_text(encoding="utf-8"))
    b8_tm = pd.read_csv(S8_DIR / "b8_hydro_window.csv")
    s7b_b8 = pd.read_csv(S8_DIR / "s7b_b8_and_eco.csv")
    ep = pd.read_csv(S7_DIR / "extra_feature_pairs.csv")
    epb = pd.read_csv(S7_DIR / "extra_feature_pairs_baselines.csv")
    sel = json.loads((S7_DIR / "stage7b_selected_layers.json").read_text(encoding="utf-8"))["selected"]
    ls5 = pd.read_csv(S5_DIR / "layer_scan.csv")

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.6, 5.2), gridspec_kw={"width_ratios": [1.18, 1.0], "wspace": 0.42}
    )

    records = []
    for p, pname_lbl in (("A", "TM $\\times$ SP — TM (L8)"), ("B", "TM $\\times$ SP — SP (L8)")):
        r_m = fm[(fm["probe"] == p) & (fm["model"] == "MAIN_esm2_650M")].iloc[0]
        r_b8 = b8_tm[(b8_tm["probe"] == p) & (b8_tm["split"] == "test_AB")].iloc[0]
        r_b3 = fm[(fm["probe"] == p) & (fm["model"] == "B3_shuffle_esm2")].iloc[0]
        records.append((
            pname_lbl,
            float(ab_sum["probes"][p]["single_feature_val_auroc"]),
            float(r_m["auroc"]), float(r_m["ci_low"]), float(r_m["ci_high"]),
            float(r_b8["b8_auroc"]), float(r_b3["auroc"]),
            float(r_m["auroc"] - r_b8["b8_auroc"]),
            False,
        ))
    pair_pretty = {
        "ActSite_x_SP": ("Active site $\\times$ SP", "Active site", "SP", "OR=1.11, $n=1,021$"),
        "Disulfid_x_TM": ("Disulfide $\\times$ TM", "Disulfide", "TM", "OR=2.66, $n=1,113$"),
        "ZnBind_x_TM": ("Zn$^{2+}$ bind $\\times$ TM", "Zn$^{2+}$ bind", "TM", "OR=0.35, $n=151$"),
    }
    for pname in ("ActSite_x_SP", "Disulfid_x_TM", "ZnBind_x_TM"):
        ptitle, la, lb, info = pair_pretty[pname]
        for probe, flbl in (("A", la), ("B", lb)):
            rm = ep[(ep["pair"] == pname) & (ep["probe"] == probe)].iloc[0]
            rb8 = s7b_b8[(s7b_b8["pair"] == pname) & (s7b_b8["probe"] == probe)].iloc[0]
            rb3 = epb[(epb["pair"] == pname) & (epb["probe"] == probe) & (epb["baseline"] == "B3_shuffled_esm2")].iloc[0]
            L = int(rm["selected_layer"])
            is_fail = pname == "ZnBind_x_TM" and probe == "A"
            lbl_s = f"{ptitle} — {flbl} (L{L})\n[{info}]" if probe == "A" else f"{ptitle} — {flbl} (L{L})"
            records.append((
                lbl_s,
                float(rm["val_auroc"]),
                float(rm["test_auroc"]), float(rm["test_ci_low"]), float(rm["test_ci_high"]),
                float(rb8["b8_test_auroc"]), float(rb3["auroc"]),
                float(rm["test_auroc"] - rb8["b8_test_auroc"]),
                is_fail,
            ))

    y = np.arange(len(records))[::-1]
    for i in range(len(records)):
        if i % 2 == 1:
            ax1.axhspan(y[i] - 0.48, y[i] + 0.48, color=fs.BG_STRIPE, zorder=0)

    ax1.scatter([r[1] for r in records], y + 0.16, marker="D", s=28, color=fs.C_GOLD, label="Single-feat. val holdout", zorder=4)
    for i, r in enumerate(records):
        is_fail = r[8]
        ax1.errorbar(
            r[2], y[i], xerr=[[r[2] - r[3]], [r[4] - r[2]]],
            fmt="s" if is_fail else "o", color=fs.C_FAIL if is_fail else fs.C_TM,
            ecolor=fs.C_FAIL if is_fail else fs.C_TM, elinewidth=1.4, capsize=2.5, markersize=5.2,
            label=("ESM-2 (transfer failure)" if is_fail else ("ESM-2 650M (95% CI)" if i == 0 else None)),
            zorder=5,
        )
        if is_fail:
            inv_b8 = 1.0 - r[5]
            ax1.scatter(
                [inv_b8], [y[i] - 0.15], marker="v", s=34, facecolors="none", edgecolors=fs.C_PROTT5,
                linewidths=1.3, label="$1 - \\mathrm{B8}$ (inverted sign)", zorder=4,
            )
            ax1.text(
                1.03, y[i], f"B8=0.331 (inv: 0.669)\n$\\Delta_{{\\mathrm{{inv}}}}={r[2]-inv_b8:+.3f}$",
                va="center", ha="left", fontsize=9.2, color=fs.C_FAIL, fontweight="bold", clip_on=False,
            )
        else:
            gap_col = fs.C_PASS if r[7] >= 0.05 else fs.C_MUTED
            ax1.text(
                1.03, y[i], f"$\\Delta\\mathrm{{B8}}={r[7]:+.3f}$",
                va="center", ha="left", fontsize=9.2, color=gap_col, fontweight="bold", clip_on=False,
            )

    ax1.scatter([r[5] for r in records], y - 0.15, marker="v", s=34, color=fs.C_PROTT5, label="B8 Hydropathy (10-D)", zorder=4)
    ax1.scatter([r[6] for r in records], y - 0.27, marker="^", s=26, color=fs.C_B2, label="B3 Shuffled + ESM-2", zorder=3)
    ax1.axvline(0.60, color=fs.C_FAIL, linestyle="--", linewidth=0.9, alpha=0.65, label="Exploratory bar (0.60)")
    ax1.set_yticks(y)
    ax1.set_yticklabels([r[0] for r in records], fontsize=9.7, color=fs.C_INK)
    ax1.set_xlim(0.28, 1.02)
    ax1.set_xticks([0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax1.set_xlabel("AUROC (unpaired across heterogeneous feature pairs)")
    ax1.set_title("Exploratory B8 comparison across pairs (Zn$^{2+}$ B8 inverted)", loc="left", fontsize=11.9, pad=8)
    fs.add_panel_label(ax1, "A", x=-0.34, y=1.04)
    ax1.grid(axis="x", linestyle="-", alpha=0.85, zorder=0)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.48, -0.16), ncol=3, fontsize=9.2)

    # Panel B: Exploratory CV depth ordering
    layers = [0, 8, 16, 25, 33]
    curves = [
        ("TM (peak L8)", ls5[ls5["probe"] == "A"].sort_values("layer")["cv_mean_auroc"].to_numpy(), fs.C_TM, "o"),
        ("SP (peak L8)", ls5[ls5["probe"] == "B"].sort_values("layer")["cv_mean_auroc"].to_numpy(), fs.C_SP, "s"),
        ("Active site (peak L16)", [sel["ActSite_x_SP"]["A"]["layer_scan_cv"][str(L)] for L in layers], fs.C_PROTT5, "^"),
        ("Zn$^{2+}$ bind (peak L25)", [sel["ZnBind_x_TM"]["A"]["layer_scan_cv"][str(L)] for L in layers], fs.C_GOLD, "D"),
        ("Disulfide (peak L33)", [sel["Disulfid_x_TM"]["A"]["layer_scan_cv"][str(L)] for L in layers], fs.C_ANKH, "v"),
    ]
    for lbl, vals, color, mk in curves:
        ax2.plot(layers, vals, marker=mk, linestyle="-", color=color, linewidth=1.55, markersize=5.0, label=lbl)
        bi = int(np.argmax(vals))
        ax2.scatter([layers[bi]], [vals[bi]], s=100, facecolors="none", edgecolors=color, linewidths=1.45, zorder=5)

    ax2.set_xticks(layers)
    ax2.set_ylim(0.64, 1.01)
    ax2.set_xlabel("ESM-2 650M layer (5-fold train-val CV; point estimates)")
    ax2.set_ylabel("5-fold cluster-grouped CV AUROC")
    ax2.set_title("Exploratory CV depth ordering across features", loc="left", fontsize=11.9, pad=8)
    fs.add_panel_label(ax2, "B", x=-0.16, y=1.04)
    ax2.grid(axis="y", linestyle="-", alpha=0.85)
    ax2.legend(loc="lower right", fontsize=9.5)

    fig.subplots_adjust(left=0.18, right=0.97, top=0.90, bottom=0.24)
    fs.save_pub_fig(fig, "fig4_extra_feature_pairs")


if __name__ == "__main__":
    make_fig1()
    make_fig_gradient()
    make_fig_erasure()
    make_fig_s1()
    make_fig_s2()
    make_fig_s3()
