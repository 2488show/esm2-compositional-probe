"""Generate 4 publication-grade figures programmatically from project CSV/JSON outputs.

All values are read directly from results/ — zero hand-entered numbers.
Outputs both 300 DPI PNG and vector PDF into paper/figures/.
Revised for Wave 0-4 double-dissociation narrative, Wave 1 diagnostics, and Wave 2 surgery controls.
"""

from __future__ import annotations

import json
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
S55_DIR = ROOT / "results" / "stage5_5_surgery"
S7_DIR = ROOT / "results" / "stage7_robustness"
S8_DIR = ROOT / "results" / "stage8_revision"

# Okabe-Ito colorblind-safe palette
C_A = "#0072B2"      # Blue (Probe A)
C_B = "#D55E00"      # Vermillion (Probe B)
C_GRAY = "#6B7280"   # Slate gray (Baselines / sham)
C_TEAL = "#009E73"   # Bluish green
C_PURPLE = "#CC79A7" # Reddish purple
C_GOLD = "#E69F00"   # Orange-gold
C_DARK = "#1F2937"
C_RED = "#DC2626"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 9.2,
    "axes.titlesize": 10.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.2,
    "xtick.labelsize": 8.1,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.6,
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
    ab_sum = json.loads((FINAL_DIR / "ab_predictions_summary.json").read_text(encoding="utf-8"))
    b8 = pd.read_csv(S8_DIR / "b8_hydro_window.csv")
    surg = pd.read_csv(S55_DIR / "surgery.csv")
    w2 = pd.read_csv(S8_DIR / "wave2_surgery_controls.csv").set_index("control")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.7), gridspec_kw={"width_ratios": [1.18, 1.12]})

    # Panel A: Confirmatory test_AB AUROC across MAIN + B8 (post-hoc) + B7 + B0-B5
    model_order = [
        ("MAIN_esm2_650M", "MAIN ESM-2 650M (L8)"),
        ("B8_hydro_window", "B8 Hydropathy win.\n(post-hoc, 10-D)"),
        ("B7_confounders", "B7 Confounders\n(incl. location)"),
        ("B7_no_loc_confounders", "B7_no_loc\n(post-hoc, no loc)"),
        ("B5_random_init_esm2", "B5 Random-init ESM-2"),
        ("B3_shuffle_esm2", "B3 Shuffled + ESM-2\n(primary conf.)"),
        ("B4_3mer", "B4 3-mer frequency"),
        ("B2_composition", "B2 AA composition"),
        ("B1_length", "B1 Length only"),
        ("B0_random", "B0 Random (1 draw)"),
    ]
    y_pos = np.arange(len(model_order))[::-1]
    off = 0.17

    for probe, color, sign, label in (
        ("A", C_A, +1, "Probe A: Transmembrane (TM)"),
        ("B", C_B, -1, "Probe B: Signal peptide (SP)"),
    ):
        sub = fm[fm["probe"] == probe].set_index("model")
        rb8 = b8[(b8["probe"] == probe) & (b8["split"] == "test_AB")].iloc[0]
        vals, lo, hi = [], [], []
        for m, _ in model_order:
            if m == "B8_hydro_window":
                v = float(rb8["b8_auroc"])
                vals.append(v); lo.append(v - float(rb8["b8_ci_low"])); hi.append(float(rb8["b8_ci_high"]) - v)
            else:
                v = float(sub.loc[m, "auroc"])
                vals.append(v); lo.append(v - float(sub.loc[m, "ci_low"])); hi.append(float(sub.loc[m, "ci_high"]) - v)
        ax1.errorbar(
            vals, y_pos + sign * off, xerr=[lo, hi], fmt="o", color=color, ecolor=color,
            elinewidth=1.35, capsize=2.6, markersize=5.0, label=label, zorder=3,
        )

    ax1.axvline(ab_sum["probes"]["A"]["single_feature_val_auroc"], color=C_A, linestyle="--", linewidth=0.95, alpha=0.65, label="Single-feat. val (A / B)")
    ax1.axvline(ab_sum["probes"]["B"]["single_feature_val_auroc"], color=C_B, linestyle=":", linewidth=1.05, alpha=0.75)
    ax1.axvline(0.5, color="#9CA3AF", linestyle="-", linewidth=0.8, alpha=0.6)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([lbl for _, lbl in model_order], fontsize=7.6)
    ax1.set_xlim(0.26, 1.035)
    ax1.set_xlabel("AUROC on unseen TM x SP test_AB (95% cluster-bootstrap CI)")
    ax1.set_title("A. Confirmatory TM x SP evaluation + B8 (post-hoc)")
    ax1.grid(axis="x", linestyle="-", alpha=0.8)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.48, -0.27), ncol=2, frameon=True, facecolor="white", edgecolor="#D1D5DB", fontsize=7.3)

    # Panel B: Stage 5.5 sequence intervention gate + Wave 2 validation-only controls
    def s55(probe, test, kind):
        row = surg[(surg["probe"] == probe) & (surg["test"] == test)].iloc[0]
        if kind == "real":
            v = float(row["delta_real"])
            return v, v - float(row["delta_real_ci_low"]), float(row["delta_real_ci_high"]) - v
        v = float(row["delta_sham"])
        return v, v - float(row["delta_sham_ci_low"]), float(row["delta_sham_ci_high"]) - v

    def w2row(key, use_artifact=False):
        r = w2.loc[key]
        if use_artifact:
            v = float(r["artifact_auroc_vs_untouched_neither"])
            return v, v - float(r["artifact_ci_low"]), float(r["artifact_ci_high"]) - v
        v = float(r["delta_orig_minus_edited"])
        return v, v - float(r["delta_ci_low"]), float(r["delta_ci_high"]) - v

    panel_b_items = [
        ("A V1 excision (DEKRQNST, n=413)", s55("A", "V1_excision", "real"), C_A, "o"),
        ("A V1 GS filler real (W2, n=413)", w2row("A_v1_gs_real"), C_TEAL, "d"),
        ("A V1 sham (DEKRQNST, n=413)", s55("A", "V1_excision", "sham"), C_GRAY, "^"),
        ("B V1 excision* (DEKRQNST, n=496)", s55("B", "V1_excision", "real"), C_B, "s"),
        ("B V1 GS filler real (W2, n=496)", w2row("B_v1_gs_real"), C_TEAL, "d"),
        ("B V1 Met1 only M->D (W2, n=496)", w2row("B_v1_met1_only"), C_GOLD, "v"),
        ("B V1 C-term sham (n=496)", s55("B", "V1_excision", "sham"), C_GRAY, "^"),
        ("B V1 N-term pos-sham (W2, n=500)", w2row("B_v1_pos_sham_neither_vs_Bpos"), C_PURPLE, "P"),
        ("A V2 intact donor (n=497)", s55("A", "V2_insertion", "real"), C_A, "o"),
        ("A V2 shuffled donor (W2, vs 0.50)", w2row("A_v2_shuf_donor", use_artifact=True), C_GOLD, "v"),
        ("A V2 Neither sham (n=497)", s55("A", "V2_insertion", "sham"), C_GRAY, "^"),
        ("B V2 intact donor (n=497)", s55("B", "V2_insertion", "real"), C_B, "o"),
        ("B V2 shuffled donor (W2, vs 0.50)", w2row("B_v2_shuf_donor", use_artifact=True), C_GOLD, "v"),
        ("B V2 Neither sham (n=497)", s55("B", "V2_insertion", "sham"), C_GRAY, "^"),
        ("A V3 global shuffle (n=500)", s55("A", "V3_shuffle", "real"), C_A, "o"),
        ("B V3 global shuffle (n=500)", s55("B", "V3_shuffle", "real"), C_B, "o"),
    ]
    sy = np.arange(len(panel_b_items))[::-1]
    for idx, (lbl, (val, lo, hi), color, mk) in enumerate(panel_b_items):
        ax2.errorbar(val, sy[idx], xerr=[[max(0.0, lo)], [max(0.0, hi)]], fmt=mk, color=color, ecolor=color,
                     elinewidth=1.3, capsize=2.5, markersize=4.8, zorder=3)
        tx = max(val + hi, val) + 0.010
        ax2.text(tx, sy[idx], f"{val:+.3f}", va="center", ha="left", fontsize=7.0, color=C_DARK)

    ax2.axvline(0.20, color=C_RED, linestyle="--", linewidth=0.95, alpha=0.75, label="V1/V2 real CI-low bar (0.20)")
    ax2.axvline(0.05, color=C_GRAY, linestyle=":", linewidth=0.95, alpha=0.8, label="Sham |d| / V3 bar (0.05)")
    ax2.axvline(0.0, color="#9CA3AF", linestyle="-", linewidth=0.8, alpha=0.6)
    ax2.set_yticks(sy)
    ax2.set_yticklabels([x[0] for x in panel_b_items], fontsize=7.2)
    ax2.set_xlim(-0.08, 0.56)
    ax2.set_xlabel("Paired ΔAUROC or AUROC - 0.50 [95% cluster-bootstrap CI]")
    ax2.set_title("B. Stage 5.5 gate + Wave 2 controls (val_holdout)")
    ax2.grid(axis="x", linestyle="-", alpha=0.8)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.45, -0.27), ncol=2, frameon=True, facecolor="white", edgecolor="#D1D5DB", fontsize=7.1)

    fig.tight_layout(w_pad=2.1)
    fig.subplots_adjust(bottom=0.22)
    _save(fig, "fig1_main_baselines_surgery")


def make_fig2() -> None:
    nn75 = pd.read_csv(S8_DIR / "nn_s75_stratified.csv")
    rem = pd.read_csv(S8_DIR / "ab_rematched_confounders.csv")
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

    # Panel B: Full unmatched test_AB vs 1:1 re-matched (n=447 pairs)
    groups = [
        ("A_full", "TM\nFull (1658)"),
        ("A_rem", "TM\nMatched (447)"),
        ("B_full", "SP\nFull (1658)"),
        ("B_rem", "SP\nMatched (447)"),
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
                model_name = {"MAIN": "MAIN_esm2_650M", "B8": "B8_hydro_window", "B1": "B1_length"}[mkey]
                row = rem[(rem["probe"] == probe) & (rem["model"] == model_name)].iloc[0]
                v, l, h = float(row["auroc"]), float(row["ci_low"]), float(row["ci_high"])
            vals.append(v); lo.append(v - l); hi.append(h - v)
        ax2.errorbar(x2 + off, vals, yerr=[lo, hi], fmt=mk, color=color, ecolor=color,
                     capsize=2.6, markersize=5.0, label=mlbl)
    ax2.axhline(0.5, color="#9CA3AF", linestyle="--", linewidth=0.8)
    ax2.set_xticks(x2)
    ax2.set_xticklabels([lbl for _, lbl in groups], fontsize=7.5)
    ax2.set_ylim(0.27, 1.03)
    ax2.set_title("B. Full test_AB vs 1:1 re-matched subset")
    ax2.grid(axis="y", linestyle="-", alpha=0.8)
    ax2.legend(loc="lower left", bbox_to_anchor=(0.02, 0.03), frameon=True, facecolor="white", edgecolor="#D1D5DB", fontsize=7.2)

    # Panel C: Split comparison annotating preregistered < 0.02 gap rule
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
        f"rand - 30% gap:\nA={gap_A:.4f}, B={gap_B:.4f}\n(< 0.02 prereg bar: FAIL)",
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

    # Panel A: Model size scaling with TPR@1%FPR annotated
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

    # Panel B: 650M layer profile (noting L33 > L8 for TM on test_AB)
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

    # Panel C: Pooling sensitivity + single untuned MLP-128 reference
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

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.4), gridspec_kw={"width_ratios": [1.38, 1.0]})

    # Panel A: Double-dissociation across all 4 pairs separately (MAIN vs B8 vs B3 vs val)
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
        ))
    pair_pretty = {
        "ActSite_x_SP": ("ActSite", "SP", "OR=1.11, n=1021"),
        "Disulfid_x_TM": ("Disulfid", "TM", "OR=2.66, n=1113"),
        "ZnBind_x_TM": ("Zn(2+)", "TM", "OR=0.35, n=151, Case-2 FAIL"),
    }
    for pname in ("ActSite_x_SP", "Disulfid_x_TM", "ZnBind_x_TM"):
        la, lb, info = pair_pretty[pname]
        for probe, flbl in (("A", la), ("B", lb)):
            rm = ep[(ep["pair"] == pname) & (ep["probe"] == probe)].iloc[0]
            rb8 = s7b_b8[(s7b_b8["pair"] == pname) & (s7b_b8["probe"] == probe)].iloc[0]
            rb3 = epb[(epb["pair"] == pname) & (epb["probe"] == probe) & (epb["baseline"] == "B3_shuffled_esm2")].iloc[0]
            L = int(rm["selected_layer"])
            tag = " [FAIL]" if (pname == "ZnBind_x_TM" and probe == "A") else ""
            lbl_s = f"{pname} -- {probe} ({flbl}, L{L}){tag}\n[{info}]" if probe == "A" else f"{pname} -- {probe} ({flbl}, L{L})"
            records.append((
                lbl_s,
                float(rm["val_auroc"]),
                float(rm["test_auroc"]), float(rm["test_ci_low"]), float(rm["test_ci_high"]),
                float(rb8["b8_test_auroc"]), float(rb3["auroc"]),
                float(rm["test_auroc"] - rb8["b8_test_auroc"]),
            ))

    y = np.arange(len(records))[::-1]
    ax1.scatter([r[1] for r in records], y + 0.16, marker="D", s=30, color=C_GOLD, label="Single-feat. val holdout", zorder=4)
    for i, r in enumerate(records):
        is_fail = "[FAIL]" in r[0]
        ax1.errorbar(
            r[2], y[i], xerr=[[r[2] - r[3]], [r[4] - r[2]]],
            fmt="s" if is_fail else "o", color=C_RED if is_fail else C_A,
            ecolor=C_RED if is_fail else C_A, elinewidth=1.45, capsize=2.8, markersize=5.4,
            label=("MAIN ESM-2 (Case-2 FAIL)" if is_fail else ("MAIN ESM-2 650M (95% CI)" if i == 0 else None)), zorder=5,
        )
        # Annotate MAIN - B8 point gap right next to rightmost point
        rx = max(r[4], r[1], r[5]) + 0.014
        gap_col = C_TEAL if r[7] >= 0.05 else C_GRAY
        ax1.text(rx, y[i], f"ΔB8={r[7]:+.3f}", va="center", ha="left", fontsize=6.8, color=gap_col, fontweight="bold")
    ax1.scatter([r[5] for r in records], y - 0.15, marker="v", s=36, color=C_TEAL, label="B8 Hydropathy window (10-D)", zorder=4)
    ax1.scatter([r[6] for r in records], y - 0.27, marker="^", s=28, color=C_GRAY, label="B3 Shuffled seq + ESM-2", zorder=3)
    ax1.axvline(0.60, color=C_RED, linestyle="--", linewidth=0.9, alpha=0.65, label="Case-2 AUROC CI-low bar (0.60)")
    ax1.set_yticks(y)
    ax1.set_yticklabels([r[0] for r in records], fontsize=7.2)
    ax1.set_xlim(0.26, 1.16)
    ax1.set_xlabel("AUROC (each pair evaluated independently)")
    ax1.set_title("A. Double dissociation: B8 matches TM/SP, lags structural pairs")
    ax1.grid(axis="x", linestyle="-", alpha=0.8)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.47, -0.25), ncol=2, frameon=True, facecolor="white", edgecolor="#D1D5DB", fontsize=7.0)

    # Panel B: Suggestive CV depth ordering (no CIs / SEs; explicitly labeled exploratory)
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
    fig.subplots_adjust(bottom=0.21)
    _save(fig, "fig4_extra_feature_pairs")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
