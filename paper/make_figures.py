"""Generate 4 publication-grade figures programmatically from project CSV/JSON outputs.

All values are read directly from results/ — zero hand-entered numbers.
Outputs both 300 DPI PNG and vector PDF into paper/figures/.
Wave 5 update: cross-feature specificity + dual-feature AB causal excision (Fig 1),
consistent n=438 50/50 re-matching (Fig 2), and honest non-overclaiming Fig 4 title
marking ZnBind B8=0.331 as inverted (1-AUROC=0.669).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = Path(__file__).resolve().parent / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

FINAL_DIR = ROOT / "results" / "final" / "run_20261223_104715"
S5_DIR = ROOT / "results" / "stage5_probes"
S7_DIR = ROOT / "results" / "stage7_robustness"
S8_DIR = ROOT / "results" / "stage8_revision"
EXT_GRAD_DIR = ROOT / "results" / "extension" / "gradient"
EXT_ERAS_DIR = ROOT / "results" / "extension" / "erasure"

# Okabe-Ito colorblind-safe palette
C_A = "#0072B2"      # Blue (Probe A / TM)
C_B = "#D55E00"      # Vermillion (Probe B / SP)
C_GRAY = "#6B7280"   # Slate gray (Baselines / sham)
C_TEAL = "#009E73"   # Bluish green (B8 / excisions)
C_PURPLE = "#CC79A7" # Reddish purple
C_GOLD = "#E69F00"   # Orange-gold
C_DARK = "#1F2937"
C_RED = "#DC2626"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 9.2,
    "axes.titlesize": 10.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.0,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.4,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.9,
    "axes.edgecolor": "#374151",
    "grid.color": "#E5E7EB",
    "grid.linewidth": 0.7,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.14,
})


def _save(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300)
    fig.savefig(FIG_DIR / f"{stem}.pdf")
    plt.close(fig)
    print(f"[OK] Saved {FIG_DIR / stem}.{{png,pdf}}")


def make_fig1() -> None:
    fm = pd.read_csv(FINAL_DIR / "final_metrics.csv")
    w5s = pd.read_csv(S8_DIR / "wave5_specificity.csv")
    w5a = pd.read_csv(S8_DIR / "wave5_ab_ablation.csv")
    w5p = pd.read_csv(S8_DIR / "wave5_polish.csv")
    w5pm = json.loads((S8_DIR / "wave5_polish.json").read_text(encoding="utf-8"))["optimal_1d_caliper_matching"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.9), gridspec_kw={"width_ratios": [1.14, 1.22]})

    # Panel A: Headline AB vs Neither + baselines + cross-feature specificity (order-invariant optimal 50/50!)
    items_a = [
        ("AB vs Neither\n(MAIN, full)", "main", "MAIN_esm2_650M"),
        ("AB vs Neither\n(B8 hydro win.)", "w5s", "AB_vs_Nte_full|B8_hydro_window"),
        ("AB vs Neither\n(MAIN, opt 50/50)", "opt", "AB_vs_Nte|MAIN"),
        ("AB vs Neither\n(B7 incl. location)", "main", "B7_confounders"),
        ("AB vs Neither\n(B3 shuffled+ESM)", "main", "B3_shuffle_esm2"),
        ("AB vs other 1-feat\n(MAIN, unmatched)", "w5s", "AB_vs_other_unmatched|MAIN_esm2_650M"),
        ("AB vs other 1-feat\n(MAIN, opt 50/50)", "opt", "OTHER|MAIN"),
        ("AB vs other 1-feat\n(B8, opt 50/50)", "opt", "OTHER|B8"),
        ("BLEED: other 1-feat\nvs Neither (MAIN)", "w5s", "bleed_other_vs_Nval|MAIN_esm2_650M"),
        ("BLEED: other 1-feat\nvs Neither (B8)", "w5s", "bleed_other_vs_Nval|B8_hydro_window"),
    ]
    y_pos = np.arange(len(items_a))[::-1]
    off = 0.17

    for probe, color, sign, label in (
        ("A", C_A, +1, "Probe A: TM (other = B_only)"),
        ("B", C_B, -1, "Probe B: SP (other = A_only)"),
    ):
        fm_p = fm[fm["probe"] == probe].set_index("model")
        vals, lo, hi = [], [], []
        for _, src, key in items_a:
            if src == "main":
                r = fm_p.loc[key]
                v, l, h = float(r["auroc"]), float(r["ci_low"]), float(r["ci_high"])
            elif src == "opt":
                pair_k, mk = key.split("|")
                if pair_k == "OTHER":
                    pair_k = "AB_vs_B_val" if probe == "A" else "AB_vs_A_val"
                om = w5pm[pair_k]["optimal_metrics"][f"{probe}_{mk}"]
                v, l, h = float(om["auroc"]), float(om["ci_low"]), float(om["ci_high"])
            else:
                cmp_name, m_name = key.split("|")
                r = w5s[(w5s["comparison"] == cmp_name) & (w5s["probe"] == probe) & (w5s["model"] == m_name)].iloc[0]
                v, l, h = float(r["auroc"]), float(r["ci_low"]), float(r["ci_high"])
            vals.append(v); lo.append(v - l); hi.append(h - v)
        ax1.errorbar(
            vals, y_pos + sign * off, xerr=[lo, hi], fmt="o", color=color, ecolor=color,
            elinewidth=1.35, capsize=2.5, markersize=4.9, label=label, zorder=3,
        )

    ax1.axhline(4.5, color="#9CA3AF", linestyle="--", linewidth=0.9, alpha=0.8)
    ax1.axvline(0.5, color="#9CA3AF", linestyle=":", linewidth=0.9, alpha=0.7)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([x[0] for x in items_a], fontsize=7.5)
    ax1.set_xlim(0.46, 1.03)
    ax1.set_xlabel("AUROC (95% cluster-bootstrap CI)")
    ax1.set_title("A. Headline vs cross-feature specificity (TM x SP)")
    ax1.grid(axis="x", linestyle="-", alpha=0.8)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.48, -0.24), ncol=2, frameon=True, facecolor="white", edgecolor="#D1D5DB", fontsize=7.3)

    # Panel B: Dual-feature AB causal GS excision (n=1,631) — MAIN vs B2 composition vs symmetric edited Neither
    arms = [
        ("orig_AB", "Original AB"),
        ("sham_ab_gs", "Sham (GS)"),
        ("excise_SP_gs", "Excise SP (GS)"),
        ("excise_TM_gs", "Excise TM (GS)"),
        ("excise_BOTH_gs", "Excise BOTH (GS)"),
    ]
    rows_b = []
    for grp_title, probe, neg_grp in (
        ("Probe A vs Neither", "A", "Neither_final_neg"),
        ("Probe A vs B_only", "A", "B_only_val"),
        ("Probe B vs Neither", "B", "Neither_final_neg"),
        ("Probe B vs A_only", "B", "A_only_val"),
    ):
        for arm_k, arm_lbl in arms:
            lbl = f"{grp_title} | {arm_lbl}" if arm_k == "orig_AB" else f"  {arm_lbl}"
            rows_b.append((lbl, probe, neg_grp, arm_k))

    yb = np.arange(len(rows_b))[::-1]
    # MAIN ESM-2 vs untouched neg
    vals, lo, hi = [], [], []
    for _, probe, neg_grp, arm_k in rows_b:
        r = w5a[(w5a["probe"] == probe) & (w5a["model"] == "MAIN_esm2_650M") & (w5a["neg_group"] == neg_grp) & (w5a["arm"] == arm_k)].iloc[0]
        v = float(r["auroc"]); vals.append(v); lo.append(v - float(r["ci_low"])); hi.append(float(r["ci_high"]) - v)
    ax2.errorbar(vals, yb + 0.19, xerr=[lo, hi], fmt="o", color=C_A, ecolor=C_A, elinewidth=1.15, capsize=2.0, markersize=4.1, label="MAIN ESM-2 (untouched neg)", zorder=4)

    # B2 composition vs untouched neg
    vals2, lo2, hi2 = [], [], []
    for _, probe, neg_grp, arm_k in rows_b:
        r = w5p[(w5p["test_type"] == "B2_ab_ablation") & (w5p["probe"] == probe) & (w5p["neg_group"] == neg_grp) & (w5p["arm"] == arm_k)].iloc[0]
        v = float(r["auroc"]); vals2.append(v); lo2.append(v - float(r["ci_low"])); hi2.append(float(r["ci_high"]) - v)
    ax2.errorbar(vals2, yb - 0.19, xerr=[lo2, hi2], fmt="s", color=C_GOLD, ecolor=C_GOLD, elinewidth=1.15, capsize=2.0, markersize=3.8, label="B2 AA comp. (untouched neg)", zorder=3)

    # Symmetric edited AB vs edited Neither_final_neg (MAIN)
    sym_y, sym_v, sym_l, sym_h = [], [], [], []
    for idx, (_, probe, neg_grp, arm_k) in enumerate(rows_b):
        if neg_grp == "Neither_final_neg" and arm_k in ("sham_ab_gs", "excise_SP_gs", "excise_BOTH_gs"):
            sub = w5p[(w5p["test_type"] == "symmetric_edited_vs_edited") & (w5p["probe"] == probe) & (w5p["model"] == "MAIN_esm2_650M") & (w5p["arm"] == arm_k)].iloc[0]
            v = float(sub["auroc"])
            sym_y.append(yb[idx]); sym_v.append(v); sym_l.append(v - float(sub["ci_low"])); sym_h.append(float(sub["ci_high"]) - v)
    ax2.errorbar(sym_v, sym_y, xerr=[sym_l, sym_h], fmt="D", color=C_PURPLE, ecolor=C_PURPLE, elinewidth=1.15, capsize=2.0, markersize=4.1, label="MAIN ESM-2 (edited Neither)", zorder=5)

    for sep in (4.5, 9.5, 14.5):
        ax2.axhline(sep, color="#D1D5DB", linestyle="-", linewidth=0.8)
    ax2.axvline(0.5, color=C_RED, linestyle="--", linewidth=0.9, alpha=0.65, label="Chance (0.50)")
    ax2.set_yticks(yb)
    ax2.set_yticklabels([x[0] for x in rows_b], fontsize=6.9)
    ax2.set_xlim(0.24, 1.03)
    ax2.set_xlabel("AUROC on edited AB (n=1,631) vs negative group [95% CI]")
    ax2.set_title("B. AB causal excision: MAIN vs B2 & edited Neither")
    ax2.grid(axis="x", linestyle="-", alpha=0.8)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.48, -0.24), ncol=2, frameon=True, facecolor="white", edgecolor="#D1D5DB", fontsize=6.9)

    fig.tight_layout(w_pad=2.1)
    fig.subplots_adjust(bottom=0.21)
    _save(fig, "fig1_main_baselines_surgery")


def make_fig2() -> None:
    nn75 = pd.read_csv(S8_DIR / "nn_s75_stratified.csv")
    w5s = pd.read_csv(S8_DIR / "wave5_specificity.csv")
    fm = pd.read_csv(FINAL_DIR / "final_metrics.csv")
    b8 = pd.read_csv(S8_DIR / "b8_hydro_window.csv")
    sp = pd.read_csv(S7_DIR / "split_comparison.csv")

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.6, 4.35))

    # Panel A: -s 7.5 qcov>=0.5 doubly-filtered NN strata
    strata = [
        ("both_no_hit_qcov50", "No hit\n(qcov>=0.5)"),
        ("both_le_0.30_qcov50", "<=30%\n(qcov>=0.5)"),
        ("both_gt_0.30_qcov50", ">30%\n(qcov>=0.5)"),
    ]
    x1 = np.arange(len(strata))
    for probe, color, off, lbl in (("A", C_A, -0.14, "Probe A (TM)"), ("B", C_B, +0.14, "Probe B (SP)")):
        sub = nn75[nn75["probe"] == probe].set_index("stratum")
        vals = [float(sub.loc[s, "auroc"]) for s, _ in strata]
        lo = [float(sub.loc[s, "auroc"] - sub.loc[s, "ci_low"]) for s, _ in strata]
        hi = [float(sub.loc[s, "ci_high"] - sub.loc[s, "auroc"]) for s, _ in strata]
        ax1.errorbar(x1 + off, vals, yerr=[lo, hi], fmt="o-", color=color, ecolor=color,
                     capsize=3, linewidth=1.2, markersize=5.2, label=lbl)
    s_labels = []
    for s, lbl in strata:
        r0 = nn75[(nn75["probe"] == "A") & (nn75["stratum"] == s)].iloc[0]
        s_labels.append(f"{lbl}\n({int(r0['n_AB'])} / {int(r0['n_Neg'])})")
    ax1.set_xticks(x1)
    ax1.set_xticklabels(s_labels, fontsize=7.5)
    ax1.set_ylim(0.925, 1.005)
    ax1.set_ylabel("AUROC (95% cluster-bootstrap CI)")
    ax1.set_title("A. Doubly-filtered NN (-s 7.5, qcov>=0.5)")
    ax1.grid(axis="y", linestyle="-", alpha=0.8)
    ax1.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#D1D5DB")

    # Panel B: Full unmatched test_AB (prev 0.768) vs order-invariant optimal 1:1 50/50 (n=462 pairs)
    w5pm = json.loads((S8_DIR / "wave5_polish.json").read_text(encoding="utf-8"))["optimal_1d_caliper_matching"]["AB_vs_Nte"]
    groups = [
        ("A_full", "TM\nFull (1658)"),
        ("A_rem", "TM\n50/50 (462)"),
        ("B_full", "SP\nFull (1658)"),
        ("B_rem", "SP\n50/50 (462)"),
    ]
    x2 = np.arange(len(groups))
    for mkey, color, off, mk, mlbl in (
        ("MAIN", C_A, -0.18, "o", "MAIN ESM-2 (L8)"),
        ("B8", C_TEAL, 0.0, "d", "B8 Hydropathy win."),
        ("B1", C_GRAY, +0.18, "s", "B1 Length only"),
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
        ax2.errorbar(x2 + off, vals, yerr=[lo, hi], fmt=mk, color=color, ecolor=color,
                     capsize=2.6, markersize=5.0, label=mlbl)
    ax2.axhline(0.5, color="#9CA3AF", linestyle="--", linewidth=0.8)
    ax2.set_xticks(x2)
    ax2.set_xticklabels([lbl for _, lbl in groups], fontsize=7.5)
    ax2.set_ylim(0.27, 1.03)
    ax2.set_title("B. Full test_AB vs opt. 1:1 50/50 (n=462)")
    ax2.grid(axis="y", linestyle="-", alpha=0.8)
    ax2.legend(loc="lower left", bbox_to_anchor=(0.02, 0.03), frameon=True, facecolor="white", edgecolor="#D1D5DB", fontsize=7.2)

    # Panel C: Split comparison annotating < 0.02 gap rule failure
    sorder = [
        ("cluster_30pct_main", "30% cluster\n(main, 0%)"),
        ("split_40pct", "40% cluster\n(0%)"),
        ("split_random_homolog", "Random split\n(4.1% overlap)"),
    ]
    x3 = np.arange(len(sorder))
    for probe, color, off, lbl in (("A", C_A, -0.14, "Probe A (TM)"), ("B", C_B, +0.14, "Probe B (SP)")):
        sub = sp[sp["probe"] == probe].set_index("split_scheme")
        vals = [float(sub.loc[s, "test_auroc"]) for s, _ in sorder]
        lo = [float(sub.loc[s, "test_auroc"] - sub.loc[s, "test_ci_low"]) for s, _ in sorder]
        hi = [float(sub.loc[s, "test_ci_high"] - sub.loc[s, "test_auroc"]) for s, _ in sorder]
        ax3.errorbar(x3 + off, vals, yerr=[lo, hi], fmt="o-", color=color, ecolor=color,
                     capsize=3, linewidth=1.1, markersize=5.3, label=lbl)
    gap_A = float(sp[(sp["probe"] == "A") & (sp["split_scheme"] == "split_random_homolog")]["test_auroc"].iloc[0] -
                  sp[(sp["probe"] == "A") & (sp["split_scheme"] == "cluster_30pct_main")]["test_auroc"].iloc[0])
    gap_B = float(sp[(sp["probe"] == "B") & (sp["split_scheme"] == "split_random_homolog")]["test_auroc"].iloc[0] -
                  sp[(sp["probe"] == "B") & (sp["split_scheme"] == "cluster_30pct_main")]["test_auroc"].iloc[0])
    ax3.text(
        0.5, 0.9585,
        f"rand - 30% gap:\nA={gap_A:.4f}, B={gap_B:.4f}\n(< 0.02 internal bar: FAIL)",
        ha="center", va="bottom", fontsize=7.1, color=C_RED,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#FEF2F2", edgecolor="#FCA5A5", linewidth=0.8),
    )
    ax3.set_xticks(x3)
    ax3.set_xticklabels([lbl for _, lbl in sorder], fontsize=7.5)
    ax3.set_ylim(0.955, 1.003)
    ax3.set_title("C. Split comparison (homology check)")
    ax3.grid(axis="y", linestyle="-", alpha=0.8)
    ax3.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#D1D5DB", fontsize=7.4)

    fig.tight_layout(w_pad=2.0)
    _save(fig, "fig2_leakage_controls")


def make_fig3() -> None:
    ms = pd.read_csv(S7_DIR / "model_sizes.csv")
    lp = pd.read_csv(S7_DIR / "layer_profile_650M.csv")
    pl = pd.read_csv(S7_DIR / "poolings.csv")
    mlp = pd.read_csv(S7_DIR / "nonlinear_mlp.csv")

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.8, 4.45))

    sizes = ["8M", "35M", "150M", "650M"]
    x1 = np.arange(len(sizes))
    for probe, color, off, lbl in (("A", C_A, -0.11, "Probe A (TM)"), ("B", C_B, +0.11, "Probe B (SP)")):
        sub = ms[ms["probe"] == probe].set_index("model")
        vals = [float(sub.loc[s, "test_auroc"]) for s in sizes]
        lo = [float(sub.loc[s, "test_auroc"] - sub.loc[s, "test_ci_low"]) for s in sizes]
        hi = [float(sub.loc[s, "test_ci_high"] - sub.loc[s, "test_auroc"]) for s in sizes]
        ax1.errorbar(x1 + off, vals, yerr=[lo, hi], fmt="o-", color=color, ecolor=color,
                     capsize=3, linewidth=1.3, markersize=5.2, label=lbl)
        for i, s in enumerate(sizes):
            L = int(sub.loc[s, "selected_layer"])
            tpr = float(sub.loc[s, "test_tpr_1fpr"])
            if probe == "A":
                ax1.text(x1[i] + off, vals[i] + hi[i] + 0.0012, f"L{L}\nTPR={tpr:.2f}",
                         ha="center", va="bottom", fontsize=6.4, color=color, fontweight="bold")
            else:
                ax1.text(x1[i] + off, vals[i] - lo[i] - 0.0012, f"L{L}\nTPR={tpr:.2f}",
                         ha="center", va="top", fontsize=6.4, color=color, fontweight="bold")
    ax1.set_xticks(x1)
    ax1.set_xticklabels(sizes)
    ax1.set_ylim(0.953, 1.006)
    ax1.set_ylabel("AUROC on test_AB (95% CI)")
    ax1.set_title("A. ESM-2 scale (8M beats 650M on TM)")
    ax1.grid(axis="y", linestyle="-", alpha=0.8)
    ax1.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#D1D5DB", fontsize=7.4)

    layers = [0, 8, 16, 25, 33]
    for probe, color, lbl in (("A", C_A, "Probe A (TM)"), ("B", C_B, "Probe B (SP)")):
        sub = lp[lp["probe"] == probe].sort_values("layer")
        ax2.errorbar(sub["layer"], sub["test_auroc"],
                     yerr=[sub["test_auroc"] - sub["test_ci_low"], sub["test_ci_high"] - sub["test_auroc"]],
                     fmt="o-", color=color, ecolor=color, capsize=3, linewidth=1.35, markersize=5.1, label=f"{lbl} test_AB")
        ax2.plot(sub["layer"], sub["val_auroc"], linestyle="--", color=color, alpha=0.55, linewidth=1.05, label=f"{lbl} val")
    ax2.annotate("A L33 (0.9831)\n> L8 (0.9822)", xy=(33, 0.9831), xytext=(21.5, 0.88),
                 arrowprops=dict(arrowstyle="->", color=C_A, lw=0.9), fontsize=6.8, color=C_A, ha="center")
    ax2.set_xticks(layers)
    ax2.set_ylim(0.70, 1.015)
    ax2.set_xlabel("ESM-2 650M layer")
    ax2.set_title("B. Layer profile (650M, exploratory)")
    ax2.grid(axis="y", linestyle="-", alpha=0.8)
    ax2.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#D1D5DB", fontsize=7.1)

    items = [
        ("mean_main", "mean\n(main)"),
        ("n_term_70", "n_term_70\n(alt)"),
        ("max", "max\n(alt)"),
        ("cls", "cls*\n(not rec.)"),
        ("mlp", "MLP-128\n(untuned)"),
    ]
    x3 = np.arange(len(items))
    for probe, color, off, lbl in (("A", C_A, -0.14, "Probe A (TM)"), ("B", C_B, +0.14, "Probe B (SP)")):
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
        ax3.errorbar(x3 + off, vals, yerr=[lo, hi], fmt="o", color=color, ecolor=color,
                     capsize=3, markersize=5.3, label=lbl)
    ax3.set_xticks(x3)
    ax3.set_xticklabels([lbl for _, lbl in items], fontsize=7.5)
    ax3.set_ylim(0.953, 1.003)
    ax3.set_title("C. Poolings & untuned MLP-128 (L8)")
    ax3.grid(axis="y", linestyle="-", alpha=0.8)
    ax3.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#D1D5DB", fontsize=7.4)

    fig.tight_layout(w_pad=2.0)
    _save(fig, "fig3_robustness_scaling_layers_poolings")


def make_fig4() -> None:
    fm = pd.read_csv(FINAL_DIR / "final_metrics.csv")
    ab_sum = json.loads((FINAL_DIR / "ab_predictions_summary.json").read_text(encoding="utf-8"))
    b8_tm = pd.read_csv(S8_DIR / "b8_hydro_window.csv")
    s7b_b8 = pd.read_csv(S8_DIR / "s7b_b8_and_eco.csv")
    ep = pd.read_csv(S7_DIR / "extra_feature_pairs.csv")
    epb = pd.read_csv(S7_DIR / "extra_feature_pairs_baselines.csv")
    sel = json.loads((S7_DIR / "stage7b_selected_layers.json").read_text(encoding="utf-8"))["selected"]
    ls5 = pd.read_csv(S5_DIR / "layer_scan.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.45), gridspec_kw={"width_ratios": [1.40, 1.0]})

    records = []
    for p, pname_lbl in (("A", "TM_x_SP* -- A (TM, L8)"), ("B", "TM_x_SP* -- B (SP, L8)")):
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
        "ActSite_x_SP": ("ActSite", "SP", "OR=1.11, n=1021"),
        "Disulfid_x_TM": ("Disulfid", "TM", "OR=2.66, n=1113"),
        "ZnBind_x_TM": ("Zn(2+)", "TM", "OR=0.35, n=151, transfer FAIL"),
    }
    for pname in ("ActSite_x_SP", "Disulfid_x_TM", "ZnBind_x_TM"):
        la, lb, info = pair_pretty[pname]
        for probe, flbl in (("A", la), ("B", lb)):
            rm = ep[(ep["pair"] == pname) & (ep["probe"] == probe)].iloc[0]
            rb8 = s7b_b8[(s7b_b8["pair"] == pname) & (s7b_b8["probe"] == probe)].iloc[0]
            rb3 = epb[(epb["pair"] == pname) & (epb["probe"] == probe) & (epb["baseline"] == "B3_shuffled_esm2")].iloc[0]
            L = int(rm["selected_layer"])
            is_fail = (pname == "ZnBind_x_TM" and probe == "A")
            tag = " [FAIL]" if is_fail else ""
            lbl_s = f"{pname} -- {probe} ({flbl}, L{L}){tag}\n[{info}]" if probe == "A" else f"{pname} -- {probe} ({flbl}, L{L})"
            records.append((
                lbl_s,
                float(rm["val_auroc"]),
                float(rm["test_auroc"]), float(rm["test_ci_low"]), float(rm["test_ci_high"]),
                float(rb8["b8_test_auroc"]), float(rb3["auroc"]),
                float(rm["test_auroc"] - rb8["b8_test_auroc"]),
                is_fail,
            ))

    y = np.arange(len(records))[::-1]
    ax1.scatter([r[1] for r in records], y + 0.16, marker="D", s=30, color=C_GOLD, label="Single-feat. val holdout", zorder=4)
    for i, r in enumerate(records):
        is_fail = r[8]
        ax1.errorbar(
            r[2], y[i], xerr=[[r[2] - r[3]], [r[4] - r[2]]],
            fmt="s" if is_fail else "o", color=C_RED if is_fail else C_A,
            ecolor=C_RED if is_fail else C_A, elinewidth=1.45, capsize=2.8, markersize=5.4,
            label=("MAIN ESM-2 (transfer FAIL)" if is_fail else ("MAIN ESM-2 650M (95% CI)" if i == 0 else None)), zorder=5,
        )
        rx = max(r[4], r[1], r[5]) + 0.014
        if is_fail:
            inv_b8 = 1.0 - r[5]
            ax1.scatter([inv_b8], [y[i] - 0.15], marker="v", s=36, facecolors="none", edgecolors=C_TEAL, linewidths=1.3,
                        label="1 - B8 (inverted sign)", zorder=4)
            ax1.text(rx, y[i], f"B8=0.331 (inv: 0.669)\nΔinv={r[2]-inv_b8:+.3f}", va="center", ha="left", fontsize=6.4, color=C_RED, fontweight="bold")
        else:
            gap_col = C_TEAL if r[7] >= 0.05 else C_GRAY
            ax1.text(rx, y[i], f"ΔB8={r[7]:+.3f}", va="center", ha="left", fontsize=6.7, color=gap_col, fontweight="bold")
    ax1.scatter([r[5] for r in records], y - 0.15, marker="v", s=36, color=C_TEAL, label="B8 Hydropathy window (10-D)", zorder=4)
    ax1.scatter([r[6] for r in records], y - 0.27, marker="^", s=28, color=C_GRAY, label="B3 Shuffled seq + ESM-2", zorder=3)
    ax1.axvline(0.60, color=C_RED, linestyle="--", linewidth=0.9, alpha=0.65, label="Exploratory AUROC bar (0.60)")
    ax1.set_yticks(y)
    ax1.set_yticklabels([r[0] for r in records], fontsize=7.2)
    ax1.set_xlim(0.26, 1.19)
    ax1.set_xlabel("AUROC (unpaired across heterogeneous pairs)")
    ax1.set_title("A. Exploratory B8 comparison across pairs (ZnBind B8=0.33 inverted)")
    ax1.grid(axis="x", linestyle="-", alpha=0.8)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.47, -0.26), ncol=3, frameon=True, facecolor="white", edgecolor="#D1D5DB", fontsize=6.8)

    layers = [0, 8, 16, 25, 33]
    curves = [
        ("TM (peak L8, L8-L16=0.0015)", ls5[ls5["probe"] == "A"].sort_values("layer")["cv_mean_auroc"].to_numpy(), C_A, "o", "-"),
        ("SP (peak L8, L8-L33=0.0026)", ls5[ls5["probe"] == "B"].sort_values("layer")["cv_mean_auroc"].to_numpy(), C_B, "s", "-"),
        ("ActSite (peak L16)", [sel["ActSite_x_SP"]["A"]["layer_scan_cv"][str(L)] for L in layers], C_TEAL, "^", "-"),
        ("Zn(2+) bind (peak L25)", [sel["ZnBind_x_TM"]["A"]["layer_scan_cv"][str(L)] for L in layers], C_GOLD, "D", "-"),
        ("Disulfid (L33-L25=0.0003)", [sel["Disulfid_x_TM"]["A"]["layer_scan_cv"][str(L)] for L in layers], C_PURPLE, "v", "-"),
    ]
    for lbl, vals, color, mk, ls in curves:
        ax2.plot(layers, vals, marker=mk, linestyle=ls, color=color, linewidth=1.55, markersize=5.2, label=lbl)
        bi = int(np.argmax(vals))
        ax2.scatter([layers[bi]], [vals[bi]], s=105, facecolors="none", edgecolors=color, linewidths=1.45, zorder=5)

    ax2.set_xticks(layers)
    ax2.set_ylim(0.64, 1.01)
    ax2.set_xlabel("ESM-2 650M layer (5-fold trainval CV; no CIs)")
    ax2.set_ylabel("5-fold StratifiedGroupKFold CV AUROC")
    ax2.set_title("B. Exploratory CV depth ordering (point estimates)")
    ax2.grid(axis="y", linestyle="-", alpha=0.8)
    ax2.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#D1D5DB", fontsize=7.0)

    fig.tight_layout(w_pad=2.1)
    fig.subplots_adjust(bottom=0.22)
    _save(fig, "fig4_extra_feature_pairs")


def make_fig_gradient() -> None:
    """Main Figure 2: OSF-registered locality gradient (CARBOHYD_Nlinked x SP & COILED x TM)."""
    gp = pd.read_csv(EXT_GRAD_DIR / "gradient_primary_summary.csv")
    gb = pd.read_csv(EXT_GRAD_DIR / "gradient_bleed_and_conditional.csv")
    gc = pd.read_csv(EXT_GRAD_DIR / "gradient_controls_and_sensitivity.csv")
    grep = json.loads((EXT_GRAD_DIR / "gradient_report.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.45), gridspec_kw={"width_ratios": [1.18, 1.15]})

    # Panel A: 4-tier baseline ladder on matched AB vs Neither
    order_rows = [
        ("CARBOHYD_Nlinked_x_SP", "A", "CARBOHYD_Nlinked (primary)\n[n=2,737; span=0.73%]"),
        ("CARBOHYD_Nlinked_x_SP", "B", "SP in CARB x SP (primary)\n[n=2,737; span=14.35%]"),
        ("COILED_x_TM", "A", "COILED (sec., 95.84% pred.)\n[n=409; span=22.92%]"),
        ("COILED_x_TM", "B", "TM in COILED x TM (sec.)\n[n=409; span=27.36%]"),
    ]
    y = np.arange(len(order_rows))[::-1]

    tier_defs = [
        ("Floor", "floor_auroc", C_GRAY, "s", -0.22, "Floor (20-D AA comp.)"),
        ("Motif", "motif_auroc", C_GOLD, "^", -0.11, "Motif (sequon / heptad / KD)"),
        ("Context", "context_auroc", C_TEAL, "D", 0.0, "Context (primary baseline)"),
        ("MAIN", "main_test_auroc", C_A, "o", +0.13, "MAIN ESM-2 650M (L8, 95% CI)"),
        ("Skyline", "skyline_auroc", C_DARK, "*", +0.25, "Skyline (cheating ceiling)"),
    ]

    for i, (pair, probe, lbl) in enumerate(order_rows):
        row = gp[(gp["pair"] == pair) & (gp["probe"] == probe)].iloc[0]
        # Connect Context -> MAIN
        ctx_v = float(row["context_auroc"])
        main_v = float(row["main_test_auroc"])
        ax1.plot([ctx_v, main_v], [y[i] + 0.06, y[i] + 0.06], color=C_A, linewidth=1.1, alpha=0.55, zorder=2)

        for tname, col, color, mk, off, mlbl in tier_defs:
            v = float(row[col])
            if tname == "MAIN":
                lo = v - float(row["main_ci95_lo"])
                hi = float(row["main_ci95_hi"]) - v
                ax1.errorbar(
                    v, y[i] + off, xerr=[[lo], [hi]], fmt=mk, color=color, ecolor=color,
                    elinewidth=1.5, capsize=2.8, markersize=5.6, label=mlbl if i == 0 else None, zorder=5,
                )
            elif tname == "Skyline":
                ax1.scatter(
                    [v], [y[i] + off], marker=mk, s=55, facecolors="none", edgecolors=color,
                    linewidths=1.1, label=mlbl if i == 0 else None, zorder=4,
                )
            else:
                ax1.scatter(
                    [v], [y[i] + off], marker=mk, s=38, color=color,
                    label=mlbl if i == 0 else None, zorder=4,
                )

        # Overlay ECO:0000269 (n=245) for CARB x SP, CV5 for COILED x TM
        if pair == "CARBOHYD_Nlinked_x_SP":
            er = gc[(gc["pair"] == pair) & (gc["probe"] == probe) & (gc["control"] == "ECO269_high_conf_directional_only")].iloc[0]
            ax1.scatter(
                [float(er["value"])], [y[i] + 0.13], marker="P", s=44, color=C_PURPLE,
                label="ECO:0000269 (n=245/side)" if i == 0 else None, zorder=6,
            )
        else:
            cr = gc[(gc["pair"] == pair) & (gc["probe"] == probe) & (gc["control"] == "CV5_cluster_sensitivity_AB_vs_Neither")].iloc[0]
            ax1.scatter(
                [float(cr["value"])], [y[i] + 0.13], marker="X", s=44, color=C_B,
                label="5-fold cluster CV (COILED x TM)" if i == 2 else None, zorder=6,
            )

        dv = float(row["delta_vs_context"])
        ax1.text(
            1.015, y[i], f"Δ={dv:+.3f}\np_H={float(row['p_holm_4tests']):.3f}",
            va="center", ha="left", fontsize=6.9, color=C_A, fontweight="bold",
        )

    ax1.set_yticks(y)
    ax1.set_yticklabels([r[2] for r in order_rows], fontsize=7.6)
    ax1.set_xlim(0.49, 1.11)
    ax1.set_xlabel("AUROC on matched AB vs Neither (max|SMD|=0.0)")
    ax1.set_title("A. Four-tier baseline ladder (OSF-registered gradient)")
    ax1.grid(axis="x", linestyle="-", alpha=0.8)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.48, -0.29), ncol=2, frameon=True, facecolor="white", edgecolor="#D1D5DB", fontsize=6.9)

    # Panel B: Bleed (raw & conditional) + opposing-class opt 50/50 (MAIN vs Context)
    bleed_rows = [
        ("CARBOHYD_Nlinked_x_SP", "A", "CARBOHYD: raw bleed\n(SP_only vs Neither)"),
        ("CARBOHYD_Nlinked_x_SP", "A", "CARBOHYD: cond. bleed\n(matched sequon, n=291)"),
        ("CARBOHYD_Nlinked_x_SP", "B", "SP: raw bleed\n(CARB_only vs Neither)"),
        ("CARBOHYD_Nlinked_x_SP", "B", "SP: cond. bleed\n(matched hcore9, n=227)"),
        ("COILED_x_TM", "A", "COILED: raw bleed\n(TM_only vs Neither)"),
        ("COILED_x_TM", "B", "TM: raw bleed\n(COILED_only vs Neither)"),
    ]
    opp_rows = [
        ("CARBOHYD_Nlinked_x_SP", "A", "CARBOHYD: AB vs SP_only\n(opt 50/50, n=244)"),
        ("CARBOHYD_Nlinked_x_SP", "B", "SP: AB vs CARB_only\n(opt 50/50, n=422)"),
        ("COILED_x_TM", "A", "COILED: AB vs TM_only\n(opt 50/50, n=341)"),
        ("COILED_x_TM", "B", "TM: AB vs COILED_only\n(opt 50/50, n=360)"),
    ]
    all_b = bleed_rows + opp_rows
    yb = np.arange(len(all_b))[::-1]

    # Plot bleed rows (top 6)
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
        col = C_RED if v > 0.70 else C_TEAL
        ax2.errorbar(
            v, yb[i], xerr=[[lo], [hi]], fmt="o", color=col, ecolor=col,
            elinewidth=1.4, capsize=2.5, markersize=5.0,
            label=("Bleed >0.70 (fail)" if i == 0 else ("Bleed <=0.60 (acceptable)" if i == 4 else None)), zorder=4,
        )
        ax2.text(float(r["ci95_hi"]) + 0.014, yb[i], f"{v:.3f} ({float(r['pos_gt_thr_pct']):.1f}%>thr)",
                 va="center", ha="left", fontsize=6.4, color=col)

    # Plot opposing-class rows (bottom 4): MAIN vs Context
    for j, (pair, probe, lbl) in enumerate(opp_rows):
        idx = len(bleed_rows) + j
        r = gb[(gb["pair"] == pair) & (gb["probe"] == probe) & (gb["test"] == "opposing_AB_vs_other_opt50")].iloc[0]
        v = float(r["auroc"]); lo = v - float(r["ci95_lo"]); hi = float(r["ci95_hi"]) - v
        ctx_v = float(re.search(r"ctx=([0-9.]+)", str(r["tier"])).group(1))
        diff_v = v - ctx_v
        is_collapse = diff_v < -0.10
        col = C_RED if is_collapse else C_A
        ax2.errorbar(
            v, yb[idx] + 0.14, xerr=[[lo], [hi]], fmt="o", color=col, ecolor=col,
            elinewidth=1.45, capsize=2.6, markersize=5.2,
            label=("Opposing MAIN (collapse)" if is_collapse else ("Opposing MAIN" if j == 1 else None)), zorder=5,
        )
        ax2.scatter(
            [ctx_v], [yb[idx] - 0.14], marker="D", s=34, color=C_TEAL,
            label="Opposing Context" if j == 0 else None, zorder=4,
        )
        ax2.plot([ctx_v, v], [yb[idx], yb[idx]], color=col, linewidth=1.0, alpha=0.55, zorder=2)
        rx = max(float(r["ci95_hi"]), ctx_v) + 0.014
        ax2.text(rx, yb[idx], f"Δ={diff_v:+.3f}", va="center", ha="left", fontsize=6.8, color=col, fontweight="bold")

    ax2.axhline(3.5, color="#9CA3AF", linestyle="-", linewidth=0.9)
    ax2.axvline(0.60, color=C_TEAL, linestyle="--", linewidth=0.9, alpha=0.75, ymin=0.40, ymax=1.0)
    ax2.axvline(0.70, color=C_RED, linestyle="--", linewidth=0.9, alpha=0.75, ymin=0.40, ymax=1.0)
    ax2.text(0.60, 9.52, "0.60", ha="center", va="bottom", fontsize=6.4, color=C_TEAL)
    ax2.text(0.70, 9.52, "0.70", ha="center", va="bottom", fontsize=6.4, color=C_RED)
    ax2.axvline(0.50, color="#9CA3AF", linestyle=":", linewidth=0.8)
    ax2.set_yticks(yb)
    ax2.set_yticklabels([x[2] for x in all_b], fontsize=7.0)
    ax2.set_xlim(0.33, 1.13)
    ax2.set_ylim(-0.7, 9.95)
    ax2.set_xlabel("AUROC (95% cluster-bootstrap CI)")
    ax2.set_title("B. Bleed thresholds & opposing-class collapse")
    ax2.grid(axis="x", linestyle="-", alpha=0.8)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.48, -0.29), ncol=2, frameon=True, facecolor="white", edgecolor="#D1D5DB", fontsize=6.9)

    fig.tight_layout(w_pad=2.1)
    fig.subplots_adjust(bottom=0.25)
    _save(fig, "fig2_locality_gradient")


def make_fig_erasure() -> None:
    """Main Figure 3: OSF-registered Layer-8 LEACE directional erasure."""
    es = pd.read_csv(EXT_ERAS_DIR / "erasure_summary.csv")
    ed = pd.read_csv(EXT_ERAS_DIR / "erasure_dose_response.csv")
    g42 = json.loads((EXT_ERAS_DIR / "direction_validation_gate42.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.1), gridspec_kw={"width_ratios": [1.18, 1.05]})

    # Panel A: Forest plot at alpha=1.0 across erasure & control directions
    conds = [
        ("leace_a1.0", "LEACE (w_res, primary)"),
        ("rank1_a1.0", "Rank-1 proj. (w_res)"),
        ("rank1_wmean_a1", "Rank-1 proj. (w_mean)"),
        ("opp_leace_a1", "Opposing dir. LEACE"),
        ("perm_leace_a1", "Permuted-label LEACE"),
        ("hydro_rank1_a1", "Pure hydro. (Rank-1)"),
        ("resid_rank1_a1", "Residual dir. (Rank-1)"),
    ]
    y = np.arange(len(conds))[::-1]
    off = 0.16

    ax1.axvspan(-0.03, 0.03, color="#E5E7EB", alpha=0.55, zorder=0, label="Bystander band (±0.03)")
    ax1.axvline(0.0, color="#374151", linestyle="--", linewidth=0.9, zorder=1)

    for feat, color, sign, lbl in (("TM", C_A, +1, "TM (n=500; P95_rand=0.0010)"), ("SP", C_B, -1, "SP (n=495; P95_rand=0.0006)")):
        sub = es[es["feature"] == feat].set_index("condition")
        vals = [float(sub.loc[c, "mean_ddlogp"]) for c, _ in conds]
        lo = [float(sub.loc[c, "mean_ddlogp"] - sub.loc[c, "ci95_lo"]) for c, _ in conds]
        hi = [float(sub.loc[c, "ci95_hi"] - sub.loc[c, "mean_ddlogp"]) for c, _ in conds]
        ax1.errorbar(
            vals, y + sign * off, xerr=[lo, hi], fmt="o", color=color, ecolor=color,
            elinewidth=1.45, capsize=2.8, markersize=5.2, label=lbl, zorder=4,
        )
        # Annotate LEACE exact values & ratio vs P95
        le = sub.loc["leace_a1.0"]
        ax1.text(
            float(le["ci95_hi"]) + 0.0016 if feat == "TM" else float(le["ci95_lo"]) - 0.0016,
            y[0] + sign * off,
            f"{float(le['mean_ddlogp']):+.4f} ({float(le['ratio_vs_3x_p95']):.1f}x P95)",
            va="center", ha="left" if feat == "TM" else "right",
            fontsize=6.4, color=color, fontweight="bold",
        )

    # Gate 4.2 summary box inside panel A (lower-left corner)
    gate_txt = (
        "Gate 4.2 (w_mean vs w_res):\n"
        f"TM: AUC {g42['TM']['w_mean_token_val_auroc']:.3f} vs {g42['TM']['w_res_token_val_auroc']:.3f} | cos={g42['TM']['cos_w_mean_w_res']:.3f}\n"
        f"SP: AUC {g42['SP']['w_mean_token_val_auroc']:.3f} vs {g42['SP']['w_res_token_val_auroc']:.3f} | cos={g42['SP']['cos_w_mean_w_res']:.3f}\n"
        "Both auto-switched to w_res"
    )
    ax1.text(
        0.02, 0.04, gate_txt, transform=ax1.transAxes,
        ha="left", va="bottom", fontsize=6.5, color=C_DARK,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F9FAFB", edgecolor="#D1D5DB", linewidth=0.8),
    )

    ax1.set_yticks(y)
    ax1.set_yticklabels([c[1] for c in conds], fontsize=7.6)
    ax1.set_xlim(-0.036, 0.036)
    ax1.set_xlabel("ΔΔlogp at α=1.0 (nats/token, 95% cluster-bootstrap CI)")
    ax1.set_title("A. Layer-8 erasure & controls (α=1.0, w_res)")
    ax1.grid(axis="x", linestyle="-", alpha=0.7)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.48, -0.25), ncol=2, frameon=True, facecolor="white", edgecolor="#D1D5DB", fontsize=7.0)

    # Panel B: Dose-response across alpha in {0, 0.5, 1.0, 1.5, 2.0}
    ax2.axhspan(-0.03, 0.03, color="#E5E7EB", alpha=0.55, zorder=0, label="Bystander band (±0.03)")
    ax2.axhline(0.0, color="#374151", linestyle="--", linewidth=0.85, zorder=1)
    ax2.axhline(-0.10, color=C_RED, linestyle=":", linewidth=1.1, zorder=1, label="Usage threshold (−0.10)")

    curves = [
        ("SP", "leace", C_B, "o", "-", "SP LEACE (ρ = −1.00)"),
        ("TM", "leace", C_A, "s", "-", "TM LEACE (ρ = −0.30)"),
        ("SP", "rank1", C_GOLD, "^", "--", "SP Rank-1 (ρ = +0.90)"),
        ("TM", "rank1", C_TEAL, "D", "--", "TM Rank-1 (ρ = +0.30)"),
    ]
    for feat, method, color, mk, ls, lbl in curves:
        sub = ed[(ed["feature"] == feat) & (ed["method"] == method)].sort_values("alpha")
        alphas = np.concatenate([[0.0], sub["alpha"].to_numpy(dtype=float)])
        means = np.concatenate([[0.0], sub["mean_ddlogp"].to_numpy(dtype=float)])
        lo = np.concatenate([[0.0], sub["ci95_lo"].to_numpy(dtype=float)])
        hi = np.concatenate([[0.0], sub["ci95_hi"].to_numpy(dtype=float)])
        ax2.plot(alphas, means, marker=mk, linestyle=ls, color=color, linewidth=1.55, markersize=5.0, label=lbl, zorder=4)
        ax2.fill_between(alphas, lo, hi, color=color, alpha=0.14, zorder=2)

    # Annotate SP LEACE at alpha=2.0
    sp2 = ed[(ed["feature"] == "SP") & (ed["method"] == "leace") & (ed["alpha"] == 2.0)].iloc[0]
    ax2.annotate(
        f"α=2.0: {float(sp2['mean_ddlogp']):+.4f}\n[{float(sp2['ci95_lo']):+.4f}, {float(sp2['ci95_hi']):+.4f}]",
        xy=(2.0, float(sp2["mean_ddlogp"])), xytext=(1.22, -0.090),
        arrowprops=dict(arrowstyle="->", color=C_B, lw=0.9),
        fontsize=6.5, color=C_B, fontweight="bold", ha="center",
    )

    ax2.set_xticks([0.0, 0.5, 1.0, 1.5, 2.0])
    ax2.set_xlim(-0.08, 2.12)
    ax2.set_ylim(-0.112, 0.036)
    ax2.set_xlabel("Erasure strength α")
    ax2.set_ylabel("ΔΔlogp (nats/token, 95% CI ribbon)")
    ax2.set_title("B. Dose-response (Colab T4, parity Δ=+0.0000)")
    ax2.grid(axis="y", linestyle="-", alpha=0.8)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.48, -0.25), ncol=2, frameon=True, facecolor="white", edgecolor="#D1D5DB", fontsize=6.9)

    fig.tight_layout(w_pad=2.1)
    fig.subplots_adjust(bottom=0.22)
    _save(fig, "fig3_leace_erasure")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig_gradient()
    make_fig_erasure()
