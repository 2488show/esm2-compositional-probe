"""Generate publication-grade Figure 4: independent structural (OPM) and
experimental (ECO:0000269) validation plus OPM-vs-UniProt disagreement profile.

Reads strictly from frozen results/stage11_indep_labels/ (zero numeric drift).
Uses unified Arial Type-42 vector PDF + 600 DPI PNG via paper/fig_style.py.
"""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fig_style as fs

ROOT = Path(__file__).resolve().parent.parent
S11_DIR = ROOT / "results" / "stage11_indep_labels"


def main() -> None:
    fs.apply_pub_style()
    p1 = pd.read_csv(S11_DIR / "p1_opposing.csv")
    p2 = pd.read_csv(S11_DIR / "p2_background_tost.csv")
    p3 = pd.read_csv(S11_DIR / "p3_bleed.csv")
    p4 = pd.read_csv(S11_DIR / "p4_struct_vs_pred.csv")

    models = [
        ("ESM2_L8_a100", "ESM-2 L8 ($\\alpha \\leq 100$)", fs.C_ESM_100, "o"),
        ("ESM2_L8_a1000", "ESM-2 L8 ($\\alpha = 1000$)", fs.C_ESM_1000, "s"),
        ("ProtT5_L6", "ProtT5-XL L6", fs.C_PROTT5, "^"),
        ("Ankh_L12_L24", "Ankh-base L12/24", fs.C_ANKH, "D"),
        ("SmallCNN_onehot", "SmallCNN (3,065 params)", fs.C_CNN, "P"),
        ("B8_hydro_window", "B8 Kyte-Doolittle", fs.C_B8, "v"),
        ("B2_composition", "B2 AA composition", fs.C_B2, "X"),
    ]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.8, 4.9), gridspec_kw={"width_ratios": [1.48, 1.0]}
    )
    fig.subplots_adjust(wspace=0.46, left=0.06, right=0.985, top=0.77, bottom=0.19)

    # ---------- Panel A: Grouped Cleveland Dot-and-CI Plot (no rainbow bars!) ----------
    cohorts = [
        ("OPM TM vs.\nPDB Neither\n(C1, n = 866)", p2, "C1_OPM_TM_vs_PDB_Neither", "A"),
        ("Exp. SP vs.\nNeither\n(C2, n = 848)", p2, "C2_SP_ECO269_vs_Swiss_Neither", "B"),
        ("OPM TM vs.\nExp. SP\n(Opposing, n = 928)", p1, "C3_OPP_OPM_TM_vs_SP_ECO269", "A"),
        ("TM Probe on\nExp. SP\n(Bleed, n = 848)", p3, "C3_BLEED_A_SP_ECO269_vs_Neither", "A"),
    ]

    x_centers = np.arange(len(cohorts), dtype=float)
    n_m = len(models)
    spread = 0.085

    # Subtle background bands distinguishing the 3 contrast regimes
    ax1.axvspan(-0.46, 1.46, color=fs.BG_STRIPE, alpha=0.55, zorder=0)
    ax1.axvspan(2.54, 3.46, color=fs.BG_FAIL, alpha=0.35, zorder=0)
    ax1.axvline(1.50, color="#CBD5E1", linestyle=":", linewidth=0.9, zorder=1)
    ax1.axvline(2.50, color="#CBD5E1", linestyle=":", linewidth=0.9, zorder=1)

    for mi, (mkey, mlabel, mcolor, mk) in enumerate(models):
        off = (mi - (n_m - 1) / 2.0) * spread
        xs, ys, elo, ehi = [], [], [], []
        for ci, (_, df, cname, pr) in enumerate(cohorts):
            row = df[(df["cohort"] == cname) & (df["probe"] == pr) & (df["model"] == mkey)].iloc[0]
            au = float(row["auroc"])
            xs.append(x_centers[ci] + off)
            ys.append(au)
            elo.append(max(0.0, au - float(row["ci95_lo"])))
            ehi.append(max(0.0, float(row["ci95_hi"]) - au))
        ax1.errorbar(
            xs, ys, yerr=[elo, ehi], fmt=mk, color=mcolor, ecolor=mcolor,
            markeredgecolor="white", markeredgewidth=0.45,
            elinewidth=1.05, capsize=1.8, markersize=5.4,
            label=mlabel, zorder=4,
        )

    # 0.70 bleed threshold restricted strictly to Bleed column
    ax1.plot([2.58, 3.42], [0.70, 0.70], color=fs.C_FAIL, linestyle="--", linewidth=1.15, zorder=5)
    ax1.text(
        2.61, 0.718, "0.70 bleed\nthreshold", color=fs.C_FAIL, fontsize=9.2,
        ha="left", va="bottom", fontweight="bold",
    )

    # Clean non-overlapping callout above C2 (without stretching y-axis past 1.05)
    ax1.annotate(
        "Additive TOST ($\\delta = 0.01$):\nall PLMs equiv. to SmallCNN",
        xy=(1.0, 0.996), xytext=(1.0, 0.61),
        arrowprops=dict(arrowstyle="->", color=fs.C_TM, lw=0.85, ls=":"),
        ha="center", va="center", fontsize=9.2, color=fs.C_TM, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#94B5CC", linewidth=0.7),
        zorder=6,
    )

    # Regime subtitles at top of Panel A
    ax1.text(0.50, 1.025, "Background cohorts", ha="center", va="bottom", fontsize=9.9, color=fs.C_MUTED, fontweight="bold")
    ax1.text(2.00, 1.025, "Opposing", ha="center", va="bottom", fontsize=9.9, color=fs.C_MUTED, fontweight="bold")
    ax1.text(3.00, 1.025, "True-label bleed", ha="center", va="bottom", fontsize=9.9, color=fs.C_FAIL, fontweight="bold")

    ax1.set_xticks(x_centers)
    ax1.set_xticklabels([c[0] for c in cohorts], fontsize=10.3)
    ax1.set_xlim(-0.48, 3.78)
    ax1.set_ylim(0.54, 1.06)
    ax1.set_yticks([0.6, 0.7, 0.8, 0.9, 1.0])
    ax1.set_ylabel("AUROC (95% cluster-bootstrap CI)")
    ax1.grid(axis="y", zorder=0)
    ax1.set_title("Independent structural and experimental benchmarks", loc="left", pad=38)
    fs.add_panel_label(ax1, "A", x=-0.10, y=1.18)
    ax1.legend(
        loc="lower center", bbox_to_anchor=(0.48, 1.015), ncol=4,
        frameon=False, handletextpad=0.35, columnspacing=0.85, fontsize=9.5,
    )

    # ---------- Panel B: OPM vs UniProt Disagreement (clean paired horizontal bars) ----------
    y_pos = np.arange(len(models))[::-1]
    bh = 0.35
    groups_b = [
        ("OPMpos_Unineg", "OPM TM / UniProt non-TM (n = 486)", fs.C_TM, +bh / 2.0),
        ("OPMneg_Unipos", "OPM non-TM / UniProt TM (n = 1,344)", fs.C_SP, -bh / 2.0),
    ]

    # Subtle separator highlighting B2 global composition vs local-hydropathy-sensitive models
    ax2.axhline(0.5, color="#CBD5E1", linestyle="--", linewidth=0.85, zorder=1)

    for gkey, glabel, gcolor, off in groups_b:
        vals = [
            float(p4[(p4["disagreement_group"] == gkey) & (p4["model"] == mkey)].iloc[0]["probeA_pred_pos_pct"])
            for mkey, _, _, _ in models
        ]
        bars = ax2.barh(
            y_pos + off, vals, height=bh * 0.90, color=gcolor,
            edgecolor="white", linewidth=0.4, label=glabel, zorder=3,
        )
        for bar, v in zip(bars, vals):
            if v >= 80:
                ax2.text(v - 1.8, bar.get_y() + bar.get_height() / 2.0, f"{v:.1f}%",
                         va="center", ha="right", fontsize=9.2, color="white", fontweight="bold")
            else:
                ax2.text(v + 1.6, bar.get_y() + bar.get_height() / 2.0, f"{v:.1f}%",
                         va="center", ha="left", fontsize=9.2, color=fs.C_INK, fontweight="bold")

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([m[1] for m in models], fontsize=10.1)
    ax2.set_xlim(0, 108)
    ax2.set_xticks([0, 25, 50, 75, 100])
    ax2.set_xlabel("TM probe predicted positive (%)")
    ax2.grid(axis="x", zorder=0)
    ax2.set_title("OPM vs. UniProt disagreement strata", loc="left", pad=38)
    fs.add_panel_label(ax2, "B", x=-0.34, y=1.18)
    ax2.legend(
        loc="lower center", bbox_to_anchor=(0.47, 1.015), ncol=1,
        frameon=False, handlelength=1.15, fontsize=9.6,
    )

    fs.save_pub_fig(fig, "fig4_osf_v2_indep_benchmark")


if __name__ == "__main__":
    main()
