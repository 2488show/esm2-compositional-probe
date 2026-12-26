"""Generate Figure 4: OSF v2 Track B independent structural/experimental benchmark
and P4 disagreement profile. Reads strictly from results/stage11_indep_labels/.

Outputs:
  - paper/figures/fig4_osf_v2_indep_benchmark.pdf
  - paper/figures/fig4_osf_v2_indep_benchmark.png
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
S11_DIR = ROOT / "results" / "stage11_indep_labels"
OUT_DIR = Path(__file__).resolve().parent / "figures"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    p1 = pd.read_csv(S11_DIR / "p1_opposing.csv")
    p2 = pd.read_csv(S11_DIR / "p2_background_tost.csv")
    p3 = pd.read_csv(S11_DIR / "p3_bleed.csv")
    p4 = pd.read_csv(S11_DIR / "p4_struct_vs_pred.csv")

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.1,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    # Colorblind-safe Okabe-Ito-inspired palette
    models_a = [
        ("ESM2_L8_a100", "ESM-2 L8 (α≤100)", "#0072B2"),
        ("ESM2_L8_a1000", "ESM-2 L8 (α=1000)", "#56B4E9"),
        ("ProtT5_L6", "ProtT5-XL L6", "#009E73"),
        ("Ankh_L12_L24", "Ankh-base L12/24", "#CC79A7"),
        ("SmallCNN_onehot", "SmallCNN (3,065 p)", "#E69F00"),
        ("B8_hydro_window", "B8 KD window", "#D55E00"),
        ("B2_composition", "B2 composition", "#7A7A7A"),
    ]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.6, 4.7), gridspec_kw={"width_ratios": [1.58, 1.0]}
    )
    fig.subplots_adjust(wspace=0.31, left=0.06, right=0.985, top=0.73, bottom=0.17)

    # ---------- Panel A: Independent Benchmarks (AUROC + 95% CI) ----------
    cohorts_a = [
        ("C1 OPM TM\nvs PDB Neither\n(n=866)", p2, "C1_OPM_TM_vs_PDB_Neither", "A"),
        ("C2 SP ECO:269\nvs Neither\n(n=848)", p2, "C2_SP_ECO269_vs_Swiss_Neither", "B"),
        ("C3_OPP: OPM TM\nvs SP ECO:269\n(n=928)", p1, "C3_OPP_OPM_TM_vs_SP_ECO269", "A"),
        ("P3 Bleed: Probe A\non SP ECO:269\n(n=848)", p3, "C3_BLEED_A_SP_ECO269_vs_Neither", "A"),
    ]

    n_m = len(models_a)
    width = 0.115
    x_centers = np.arange(len(cohorts_a))

    for mi, (mkey, mlabel, mcolor) in enumerate(models_a):
        offsets = (mi - (n_m - 1) / 2.0) * width
        xs, ys, err_lo, err_hi = [], [], [], []
        for ci, (_, df, cname, pr) in enumerate(cohorts_a):
            row = df[(df["cohort"] == cname) & (df["probe"] == pr) & (df["model"] == mkey)].iloc[0]
            au = float(row["auroc"])
            lo = float(row["ci95_lo"])
            hi = float(row["ci95_hi"])
            xs.append(x_centers[ci] + offsets)
            ys.append(au)
            err_lo.append(max(0.0, au - lo))
            err_hi.append(max(0.0, hi - au))
        ax1.bar(
            xs, ys, width=width * 0.92, color=mcolor, edgecolor="white", linewidth=0.3,
            label=mlabel, zorder=3,
        )
        ax1.errorbar(
            xs, ys, yerr=[err_lo, err_hi], fmt="none", ecolor="#222222",
            elinewidth=0.7, capsize=1.5, capthick=0.7, zorder=4,
        )

    # Dashed 0.70 bleed fail line across Panel A (label placed cleanly in right margin)
    ax1.axhline(0.70, color="#B2182B", linestyle="--", linewidth=1.0, zorder=2)
    ax1.text(
        3.50, 0.70, "0.70 bleed\nfail gate", color="#B2182B", fontsize=6.4,
        ha="left", va="center", fontweight="bold",
    )

    # Concise TOST callout box above C2
    ax1.text(
        1.0, 1.022, "C2 TOST (δ=0.01):\nall PLMs EQUIV to SmallCNN\n(NOT_EQUIV vs B8)",
        ha="center", va="bottom", fontsize=6.3, color="#1F3B4D",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#EDF4F8", edgecolor="#9CB8C9", linewidth=0.6),
    )

    # Subtle vertical separator before P3 Bleed
    ax1.axvline(2.5, color="#CCCCCC", linestyle=":", linewidth=0.9, zorder=1)

    ax1.set_xticks(x_centers)
    ax1.set_xticklabels([c[0] for c in cohorts_a])
    ax1.set_xlim(-0.55, 3.92)
    ax1.set_ylim(0.50, 1.13)
    ax1.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax1.set_ylabel("AUROC (95% cluster-bootstrap CI)")
    ax1.grid(axis="y", color="#EAEAEA", linewidth=0.6, zorder=0)
    ax1.set_title("A. Independent Structural & Experimental Benchmarks", fontweight="bold", pad=38)
    ax1.legend(
        loc="lower center", bbox_to_anchor=(0.48, 1.015), ncol=4,
        frameon=False, handlelength=1.15, columnspacing=0.9, fontsize=7.0,
    )

    # ---------- Panel B: P4 Disagreement Profile ----------
    models_b = models_a[:6]  # 6 models: ESM-2 a100, a1000, ProtT5, Ankh, SmallCNN, B8
    groups_b = [
        ("OPMpos_Unineg", "OPM TM / UniProt No (n=486)", "#4E79A7"),
        ("OPMneg_Unipos", "OPM Non-TM / UniProt TM (n=1,344)", "#E15759"),
    ]
    y_pos = np.arange(len(models_b))[::-1]
    bh = 0.36

    for gi, (gkey, glabel, gcolor) in enumerate(groups_b):
        off = bh / 2.0 if gi == 0 else -bh / 2.0
        vals = []
        for mkey, _, _ in models_b:
            row = p4[(p4["disagreement_group"] == gkey) & (p4["model"] == mkey)].iloc[0]
            vals.append(float(row["probeA_pred_pos_pct"]))
        bars = ax2.barh(
            y_pos + off, vals, height=bh * 0.92, color=gcolor, edgecolor="white",
            linewidth=0.3, label=glabel, zorder=3,
        )
        for bar, v in zip(bars, vals):
            ha = "left" if v < 82 else "right"
            tx = v + 1.4 if v < 82 else v - 1.6
            tc = "#222222" if v < 82 else "white"
            ax2.text(
                tx, bar.get_y() + bar.get_height() / 2.0, f"{v:.1f}%",
                va="center", ha=ha, fontsize=6.7, color=tc, fontweight="bold",
            )

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([m[1] for m in models_b])
    ax2.set_xlim(0, 108)
    ax2.set_xticks([0, 25, 50, 75, 100])
    ax2.set_xlabel("Probe A predicted positive (%)")
    ax2.grid(axis="x", color="#EAEAEA", linewidth=0.6, zorder=0)
    ax2.set_title("B. P4 OPM vs. UniProt Disagreement", fontweight="bold", pad=38)
    ax2.legend(
        loc="lower center", bbox_to_anchor=(0.47, 1.015), ncol=1,
        frameon=False, handlelength=1.2, fontsize=7.2,
    )

    out_pdf = OUT_DIR / "fig4_osf_v2_indep_benchmark.pdf"
    out_png = OUT_DIR / "fig4_osf_v2_indep_benchmark.png"
    fig.savefig(out_pdf)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    print(f"[OK] Saved {out_pdf} and {out_png}")


if __name__ == "__main__":
    main()
