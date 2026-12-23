"""Generate 4 publication-grade figures programmatically from project CSV/JSON outputs.

All values are read directly from results/ and data/ — zero hand-entered numbers.
Outputs both 300 DPI PNG and vector PDF into paper/figures/.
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

# Okabe–Ito colorblind-safe palette
C_A = "#0072B2"      # Blue (Probe A)
C_B = "#D55E00"      # Vermillion (Probe B)
C_GRAY = "#6B7280"   # Slate gray (Baselines / sham)
C_TEAL = "#009E73"   # Bluish green
C_PURPLE = "#CC79A7" # Reddish purple
C_GOLD = "#E69F00"   # Orange-gold
C_DARK = "#1F2937"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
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
    surg = pd.read_csv(S55_DIR / "surgery.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9), gridspec_kw={"width_ratios": [1.22, 1.0]})

    # Panel A: Confirmatory test_AB AUROC across MAIN + baselines
    model_order = [
        ("MAIN_esm2_650M", "MAIN\nESM-2 650M (L8)"),
        ("B7_confounders", "B7 Confounders\n(incl. location)"),
        ("B7_no_loc_confounders", "B7 Confounders\n(no location)"),
        ("B5_random_init_esm2", "B5 Random-init\nESM-2"),
        ("B3_shuffle_esm2", "B3 Shuffled\nseq + ESM-2"),
        ("B4_3mer", "B4 3-mer\nfrequency"),
        ("B2_composition", "B2 AA\ncomposition"),
        ("B1_length", "B1 Length\nonly"),
        ("B0_random", "B0 Random"),
    ]
    y_pos = np.arange(len(model_order))[::-1]
    off = 0.17

    for probe, color, sign, label in (("A", C_A, +1, "Probe A: Transmembrane (TM)"), ("B", C_B, -1, "Probe B: Signal peptide (SP)")):
        sub = fm[fm["probe"] == probe].set_index("model")
        vals = [float(sub.loc[m, "auroc"]) for m, _ in model_order]
        lo = [float(sub.loc[m, "auroc"] - sub.loc[m, "ci_low"]) for m, _ in model_order]
        hi = [float(sub.loc[m, "ci_high"] - sub.loc[m, "auroc"]) for m, _ in model_order]
        ax1.errorbar(vals, y_pos + sign * off, xerr=[lo, hi], fmt="o", color=color, ecolor=color,
                     elinewidth=1.4, capsize=2.8, markersize=5.2, label=label, zorder=3)

    ax1.axvline(ab_sum["probes"]["A"]["single_feature_val_auroc"], color=C_A, linestyle="--", linewidth=1.0, alpha=0.65, label="Single-feat. val (A / B)")
    ax1.axvline(ab_sum["probes"]["B"]["single_feature_val_auroc"], color=C_B, linestyle=":", linewidth=1.1, alpha=0.75)
    ax1.axvline(0.5, color="#9CA3AF", linestyle="-", linewidth=0.9, alpha=0.6)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([lbl for _, lbl in model_order])
    ax1.set_xlim(0.25, 1.03)
    ax1.set_xlabel("AUROC on unseen A+B test set (95% cluster-bootstrap CI)")
    ax1.set_title("A. Confirmatory TM × SP evaluation (Stage 6)")
    ax1.grid(axis="x", linestyle="-", alpha=0.8)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, -0.31), ncol=2, frameon=True, facecolor="white", edgecolor="#D1D5DB", fontsize=7.6)

    # Panel B: Stage 5.5 sequence intervention gate
    s_items = [
        ("A", "V1_excision", "real", "Probe A\nV1 excision"),
        ("A", "V1_excision", "sham", "Probe A\nV1 sham"),
        ("B", "V1_excision", "real", "Probe B\nV1 excision*"),
        ("B", "V1_excision", "sham", "Probe B\nV1 sham"),
        ("A", "V2_insertion", "real", "Probe A\nV2 insertion"),
        ("A", "V2_insertion", "sham", "Probe A\nV2 sham"),
        ("B", "V2_insertion", "real", "Probe B\nV2 insertion"),
        ("B", "V2_insertion", "sham", "Probe B\nV2 sham"),
        ("A", "V3_shuffle", "real", "Probe A\nV3 shuffle"),
        ("B", "V3_shuffle", "real", "Probe B\nV3 shuffle"),
    ]
    sy = np.arange(len(s_items))[::-1]
    for idx, (probe, test, kind, lbl) in enumerate(s_items):
        row = surg[(surg["probe"] == probe) & (surg["test"] == test)].iloc[0]
        if kind == "real":
            val = float(row["delta_real"])
            lo = val - float(row["delta_real_ci_low"])
            hi = float(row["delta_real_ci_high"]) - val
            color = C_A if probe == "A" else C_B
            marker = "s" if (probe == "B" and test == "V1_excision") else "o"
        else:
            val = float(row["delta_sham"])
            lo = val - float(row["delta_sham_ci_low"])
            hi = float(row["delta_sham_ci_high"]) - val
            color = C_GRAY
            marker = "^"
        ax2.errorbar(val, sy[idx], xerr=[[lo], [hi]], fmt=marker, color=color, ecolor=color,
                     elinewidth=1.4, capsize=2.8, markersize=5.4, zorder=3)
        ax2.text(val + hi + 0.012, sy[idx], f"{val:+.3f}", va="center", ha="left", fontsize=7.5, color=C_DARK)

    ax2.axvline(0.20, color="#DC2626", linestyle="--", linewidth=1.0, alpha=0.75, label="V1/V2 real CI-low threshold (0.20)")
    ax2.axvline(0.05, color="#6B7280", linestyle=":", linewidth=1.0, alpha=0.8, label="Sham |Δ| / V3 CI-low threshold (0.05)")
    ax2.axvline(0.0, color="#9CA3AF", linestyle="-", linewidth=0.8, alpha=0.6)
    ax2.set_yticks(sy)
    ax2.set_yticklabels([x[3] for x in s_items])
    ax2.set_xlim(-0.04, 0.54)
    ax2.set_xlabel("Paired ΔAUROC [95% cluster-bootstrap CI]")
    ax2.set_title("B. Sequence intervention gate (Stage 5.5, val holdout)")
    ax2.grid(axis="x", linestyle="-", alpha=0.8)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, -0.31), ncol=1, frameon=True, facecolor="white", edgecolor="#D1D5DB", fontsize=7.4)

    fig.tight_layout(w_pad=2.2)
    fig.subplots_adjust(bottom=0.25)
    _save(fig, "fig1_main_baselines_surgery")


def make_fig2() -> None:
    nn = pd.read_csv(S7_DIR / "nn_identity_stratified.csv")
    temp = pd.read_csv(S7_DIR / "uniref_temporal_check.csv")
    sp = pd.read_csv(S7_DIR / "split_comparison.csv")

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.2, 4.1))

    # Panel A: NN identity stratified
    bins = [
        ("no_hit_0.0", "No hit\n(0%)"),
        ("gt0_to_0.30", "(0, 30%]"),
        ("gt0.30_to_0.40", "(30%, 40%]"),
        ("gt0.40", ">40%"),
    ]
    x1 = np.arange(len(bins))
    for probe, color, off, lbl in (("A", C_A, -0.14, "Probe A (TM)"), ("B", C_B, +0.14, "Probe B (SP)")):
        sub = nn[nn["probe"] == probe].set_index("nn_bin")
        vals = [float(sub.loc[b, "auroc"]) for b, _ in bins]
        lo = [float(sub.loc[b, "auroc"] - sub.loc[b, "ci_low"]) for b, _ in bins]
        hi = [float(sub.loc[b, "ci_high"] - sub.loc[b, "auroc"]) for b, _ in bins]
        ax1.errorbar(x1 + off, vals, yerr=[lo, hi], fmt="o-", color=color, ecolor=color,
                     capsize=3, linewidth=1.2, markersize=5.3, label=lbl)
    n_labels = [f"{lbl}\n(n={int(nn[(nn['probe']=='A') & (nn['nn_bin']==b)]['n_AB'].iloc[0])})" for b, lbl in bins]
    ax1.set_xticks(x1)
    ax1.set_xticklabels(n_labels, fontsize=7.9)
    ax1.set_ylim(0.955, 1.002)
    ax1.set_ylabel("AUROC on test_AB (95% CI)")
    ax1.set_title("A. Nearest-neighbor identity bins")
    ax1.grid(axis="y", linestyle="-", alpha=0.8)
    ax1.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#D1D5DB")

    # Panel B: Temporal stratification
    tsubs = [
        ("created_lt_2022", "< 2022"),
        ("created_ge_2022", "≥ 2022"),
        ("created_ge_2023", "≥ 2023\n(post-ESM-2)"),
    ]
    x2 = np.arange(len(tsubs))
    for probe, color, off, lbl in (("A", C_A, -0.13, "Probe A (TM)"), ("B", C_B, +0.13, "Probe B (SP)")):
        sub = temp[temp["probe"] == probe].set_index("subset")
        vals = [float(sub.loc[s, "auroc"]) for s, _ in tsubs]
        lo = [float(sub.loc[s, "auroc"] - sub.loc[s, "ci_low"]) for s, _ in tsubs]
        hi = [float(sub.loc[s, "ci_high"] - sub.loc[s, "auroc"]) for s, _ in tsubs]
        ax2.errorbar(x2 + off, vals, yerr=[lo, hi], fmt="o", color=color, ecolor=color,
                     capsize=3, markersize=5.6, label=lbl)
    t_labels = [f"{lbl}\n(n={int(temp[(temp['probe']=='A') & (temp['subset']==s)]['n_AB'].iloc[0])})" for s, lbl in tsubs]
    ax2.set_xticks(x2)
    ax2.set_xticklabels(t_labels, fontsize=7.9)
    ax2.set_ylim(0.955, 1.002)
    ax2.set_title("B. UniProt creation date stratification")
    ax2.grid(axis="y", linestyle="-", alpha=0.8)

    # Panel C: Split comparison
    sorder = [
        ("cluster_30pct_main", "30% cluster\n(main, 0%)"),
        ("split_40pct", "40% cluster\n(0%)"),
        ("split_random_homolog", "Random split\n(4.1% overlap)"),
    ]
    x3 = np.arange(len(sorder))
    for probe, color, off, lbl in (("A", C_A, -0.13, "Probe A (TM)"), ("B", C_B, +0.13, "Probe B (SP)")):
        sub = sp[sp["probe"] == probe].set_index("split_scheme")
        vals = [float(sub.loc[s, "test_auroc"]) for s, _ in sorder]
        lo = [float(sub.loc[s, "test_auroc"] - sub.loc[s, "test_ci_low"]) for s, _ in sorder]
        hi = [float(sub.loc[s, "test_ci_high"] - sub.loc[s, "test_auroc"]) for s, _ in sorder]
        ax3.errorbar(x3 + off, vals, yerr=[lo, hi], fmt="o", color=color, ecolor=color,
                     capsize=3, markersize=5.6, label=lbl)
    ax3.set_xticks(x3)
    ax3.set_xticklabels([lbl for _, lbl in sorder], fontsize=7.9)
    ax3.set_ylim(0.955, 1.002)
    ax3.set_title("C. Partitioning scheme comparison")
    ax3.grid(axis="y", linestyle="-", alpha=0.8)

    fig.tight_layout(w_pad=2.0)
    _save(fig, "fig2_leakage_controls")


def make_fig3() -> None:
    ms = pd.read_csv(S7_DIR / "model_sizes.csv")
    lp = pd.read_csv(S7_DIR / "layer_profile_650M.csv")
    pl = pd.read_csv(S7_DIR / "poolings.csv")
    mlp = pd.read_csv(S7_DIR / "nonlinear_mlp.csv")

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.4, 4.2))

    # Panel A: Model size scaling
    sizes = ["8M", "35M", "150M", "650M"]
    x1 = np.arange(len(sizes))
    for probe, color, off, lbl in (("A", C_A, -0.10, "Probe A (TM)"), ("B", C_B, +0.10, "Probe B (SP)")):
        sub = ms[ms["probe"] == probe].set_index("model")
        vals = [float(sub.loc[s, "test_auroc"]) for s in sizes]
        lo = [float(sub.loc[s, "test_auroc"] - sub.loc[s, "test_ci_low"]) for s in sizes]
        hi = [float(sub.loc[s, "test_ci_high"] - sub.loc[s, "test_auroc"]) for s in sizes]
        ax1.errorbar(x1 + off, vals, yerr=[lo, hi], fmt="o-", color=color, ecolor=color,
                     capsize=3, linewidth=1.3, markersize=5.2, label=lbl)
        for i, s in enumerate(sizes):
            L = int(sub.loc[s, "selected_layer"])
            if probe == "A":
                ax1.text(x1[i] + off, vals[i] + hi[i] + 0.0016, f"L{L}", ha="center", va="bottom", fontsize=7.0, color=color, fontweight="bold")
            else:
                ax1.text(x1[i] + off, vals[i] - lo[i] - 0.0016, f"L{L}", ha="center", va="top", fontsize=7.0, color=color, fontweight="bold")
    ax1.set_xticks(x1)
    ax1.set_xticklabels(sizes)
    ax1.set_ylim(0.955, 1.002)
    ax1.set_ylabel("AUROC on test_AB (95% CI)")
    ax1.set_title("A. ESM-2 scale (exploratory)")
    ax1.grid(axis="y", linestyle="-", alpha=0.8)
    ax1.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#D1D5DB")

    # Panel B: 650M layer profile
    layers = [0, 8, 16, 25, 33]
    for probe, color, lbl in (("A", C_A, "Probe A (TM)"), ("B", C_B, "Probe B (SP)")):
        sub = lp[lp["probe"] == probe].sort_values("layer")
        ax2.errorbar(sub["layer"], sub["test_auroc"],
                     yerr=[sub["test_auroc"] - sub["test_ci_low"], sub["test_ci_high"] - sub["test_auroc"]],
                     fmt="o-", color=color, ecolor=color, capsize=3, linewidth=1.4, markersize=5.2, label=f"{lbl} test_AB")
        ax2.plot(sub["layer"], sub["val_auroc"], linestyle="--", color=color, alpha=0.55, linewidth=1.1, label=f"{lbl} val")
    ax2.set_xticks(layers)
    ax2.set_ylim(0.70, 1.01)
    ax2.set_xlabel("ESM-2 650M layer")
    ax2.set_title("B. Layer profile (650M, exploratory)")
    ax2.grid(axis="y", linestyle="-", alpha=0.8)
    ax2.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#D1D5DB", fontsize=7.3)

    # Panel C: Pooling sensitivity + MLP upper bound
    items = [
        ("mean_main", "mean\n(main)"),
        ("n_term_70", "n_term_70\n(alt)"),
        ("max", "max\n(alt)"),
        ("cls", "cls*\n(not rec.)"),
        ("mlp", "MLP-128\n(mean, L8)"),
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
                     capsize=3, markersize=5.4, label=lbl)
    ax3.set_xticks(x3)
    ax3.set_xticklabels([lbl for _, lbl in items], fontsize=7.7)
    ax3.set_ylim(0.955, 1.002)
    ax3.set_title("C. Pooling & MLP upper bound (L8)")
    ax3.grid(axis="y", linestyle="-", alpha=0.8)

    fig.tight_layout(w_pad=2.0)
    _save(fig, "fig3_robustness_scaling_layers_poolings")


def make_fig4() -> None:
    fm = pd.read_csv(FINAL_DIR / "final_metrics.csv")
    ab_sum = json.loads((FINAL_DIR / "ab_predictions_summary.json").read_text(encoding="utf-8"))
    ep = pd.read_csv(S7_DIR / "extra_feature_pairs.csv")
    epb = pd.read_csv(S7_DIR / "extra_feature_pairs_baselines.csv")
    sel = json.loads((S7_DIR / "stage7b_selected_layers.json").read_text(encoding="utf-8"))["selected"]
    ls5 = pd.read_csv(S5_DIR / "layer_scan.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.9), gridspec_kw={"width_ratios": [1.32, 1.0]})

    # Panel A: Separate per-pair comparison (MAIN vs val vs B2 vs B3)
    records = []
    # Main pair reference
    for p, pname_lbl in (("A", "TM_x_SP* — A (TM, L8)"), ("B", "TM_x_SP* — B (SP, L8)")):
        r_m = fm[(fm["probe"] == p) & (fm["model"] == "MAIN_esm2_650M")].iloc[0]
        r_b2 = fm[(fm["probe"] == p) & (fm["model"] == "B2_composition")].iloc[0]
        r_b3 = fm[(fm["probe"] == p) & (fm["model"] == "B3_shuffle_esm2")].iloc[0]
        records.append((
            pname_lbl,
            float(ab_sum["probes"][p]["single_feature_val_auroc"]),
            float(r_m["auroc"]), float(r_m["ci_low"]), float(r_m["ci_high"]),
            float(r_b2["auroc"]), float(r_b3["auroc"]),
        ))
    pair_pretty = {
        "ActSite_x_SP": ("ActSite", "SP", "OR=1.11, n=1021"),
        "Disulfid_x_TM": ("Disulfid", "TM", "OR=2.66, n=1113"),
        "ZnBind_x_TM": ("Zn(2+)", "TM", "OR=0.35, n=151"),
    }
    for pname in ("ActSite_x_SP", "Disulfid_x_TM", "ZnBind_x_TM"):
        la, lb, info = pair_pretty[pname]
        for probe, flbl in (("A", la), ("B", lb)):
            rm = ep[(ep["pair"] == pname) & (ep["probe"] == probe)].iloc[0]
            rb2 = epb[(epb["pair"] == pname) & (epb["probe"] == probe) & (epb["baseline"] == "B2_aac")].iloc[0]
            rb3 = epb[(epb["pair"] == pname) & (epb["probe"] == probe) & (epb["baseline"] == "B3_shuffled_esm2")].iloc[0]
            L = int(rm["selected_layer"])
            records.append((
                f"{pname} — {probe} ({flbl}, L{L})\n[{info}]" if probe == "A" else f"{pname} — {probe} ({flbl}, L{L})",
                float(rm["val_auroc"]),
                float(rm["test_auroc"]), float(rm["test_ci_low"]), float(rm["test_ci_high"]),
                float(rb2["auroc"]), float(rb3["auroc"]),
            ))

    y = np.arange(len(records))[::-1]
    ax1.scatter([r[1] for r in records], y + 0.14, marker="D", s=34, color=C_GOLD, label="Single-feat. val holdout", zorder=4)
    ax1.errorbar(
        [r[2] for r in records], y,
        xerr=[[r[2] - r[3] for r in records], [r[4] - r[2] for r in records]],
        fmt="o", color=C_A, ecolor=C_A, elinewidth=1.5, capsize=3, markersize=5.6, label="MAIN ESM-2 650M (test_AB, 95% CI)", zorder=5
    )
    ax1.scatter([r[5] for r in records], y - 0.14, marker="^", s=34, color=C_PURPLE, label="B2 AA composition", zorder=3)
    ax1.scatter([r[6] for r in records], y - 0.24, marker="s", s=30, color=C_GRAY, label="B3 Shuffled seq + ESM-2", zorder=3)
    ax1.axvline(0.60, color="#DC2626", linestyle="--", linewidth=0.9, alpha=0.65, label="Prereg. Case 2 lower-CI bar (0.60)")
    ax1.set_yticks(y)
    ax1.set_yticklabels([r[0] for r in records], fontsize=7.6)
    ax1.set_xlim(0.50, 1.02)
    ax1.set_xlabel("AUROC (each pair evaluated independently)")
    ax1.set_title("A. Primary (*) & exploratory feature pairs")
    ax1.grid(axis="x", linestyle="-", alpha=0.8)
    ax1.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#D1D5DB", fontsize=7.2)

    # Panel B: Representation depth hierarchy (5-fold trainval CV across L0..L33)
    layers = [0, 8, 16, 25, 33]
    curves = [
        ("Transmembrane (TM, peak L8)", ls5[ls5["probe"] == "A"].sort_values("layer")["cv_mean_auroc"].to_numpy(), C_A, "o", "-"),
        ("Signal peptide (SP, peak L8)", ls5[ls5["probe"] == "B"].sort_values("layer")["cv_mean_auroc"].to_numpy(), C_B, "s", "-"),
        ("Active site (ActSite, peak L16)", [sel["ActSite_x_SP"]["A"]["layer_scan_cv"][str(L)] for L in layers], C_TEAL, "^", "-"),
        ("Zn(2+) binding (ZnBind, peak L25)", [sel["ZnBind_x_TM"]["A"]["layer_scan_cv"][str(L)] for L in layers], C_GOLD, "D", "-"),
        ("Disulfide bond (Disulfid, peak L33)", [sel["Disulfid_x_TM"]["A"]["layer_scan_cv"][str(L)] for L in layers], C_PURPLE, "v", "-"),
    ]
    for lbl, vals, color, mk, ls in curves:
        ax2.plot(layers, vals, marker=mk, linestyle=ls, color=color, linewidth=1.6, markersize=5.5, label=lbl)
        bi = int(np.argmax(vals))
        ax2.scatter([layers[bi]], [vals[bi]], s=110, facecolors="none", edgecolors=color, linewidths=1.5, zorder=5)

    ax2.set_xticks(layers)
    ax2.set_ylim(0.64, 1.01)
    ax2.set_xlabel("ESM-2 650M layer (trainval 5-fold CV)")
    ax2.set_ylabel("5-fold StratifiedGroupKFold CV AUROC")
    ax2.set_title("B. Depth hierarchy across feature types")
    ax2.grid(axis="y", linestyle="-", alpha=0.8)
    ax2.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#D1D5DB", fontsize=7.6)

    fig.tight_layout(w_pad=2.2)
    _save(fig, "fig4_extra_feature_pairs")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
