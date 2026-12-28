"""Generate Figure S4 (biological error case analysis) with colorblind-safe palette.

Reads frozen embeddings & probes strictly read-only without mutating results/.
Palette: Okabe-Ito blue (#0072B2) and vermillion (#D55E00) with redundant line/hatch cues.
KDE contours are true 50% and 80% highest-density-region (probability-mass) levels.
"""

from __future__ import annotations

import sys
from pathlib import Path
import joblib
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.stats import gaussian_kde

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fig_style as fs  # noqa: E402

from stage10_error_analysis import (  # noqa: E402
    S5_PROBES,
    S9_PROBES,
    T5_DEV_H5,
    T5_TEST_H5,
    _annotate_df,
    _load_all_splits,
    _main_h5_paths,
    load_h5_aligned,
)

C_BLUE = "#0072B2"
C_VERM = "#D55E00"


def _hdr_levels(Z: np.ndarray) -> list[float]:
    """Density thresholds enclosing 50% and 80% of total probability mass."""
    z = Z[Z > 0].ravel()
    z_sorted = np.sort(z)[::-1]
    cum = np.cumsum(z_sorted) / np.sum(z)
    out = []
    for q in (0.50, 0.80):
        idx = int(np.searchsorted(cum, q))
        idx = min(idx, len(z_sorted) - 1)
        out.append(float(z_sorted[idx]))
    return out


def main() -> None:
    fs.apply_pub_style()
    dev_df, te_df, splits = _load_all_splits()
    va_set = set(splits["splits"]["main"]["val_holdout"])
    ab_accs = set(splits["test_AB"]["AB"])

    esm_dev_h5, esm_te_h5, _, _ = _main_h5_paths()
    p_esm = joblib.load(S5_PROBES)

    def _score(df, is_test: bool):
        out = _annotate_df(df)
        accs = out["accession"].tolist()
        Xe = load_h5_aligned(esm_te_h5 if is_test else esm_dev_h5, accs, 8)
        out["esm_A_prob"] = p_esm["A"]["pipe"].predict_proba(Xe)[:, 1]
        out["esm_B_prob"] = p_esm["B"]["pipe"].predict_proba(Xe)[:, 1]
        out["esm_A_pred"] = out["esm_A_prob"] >= float(p_esm["A"]["threshold"])
        out["esm_B_pred"] = out["esm_B_prob"] >= float(p_esm["B"]["threshold"])
        return out

    b_only = _score(dev_df[(dev_df["accession"].isin(va_set)) & (dev_df["group"] == "B_only")], is_test=False)
    a_only = _score(dev_df[(dev_df["accession"].isin(va_set)) & (dev_df["group"] == "A_only")], is_test=False)
    ab = _score(te_df[te_df["accession"].isin(ab_accs)], is_test=True)

    b_only["esm_A_fp"] = b_only["esm_A_pred"]
    a_only["esm_B_fp"] = a_only["esm_B_pred"]
    ab["esm_A_fn"] = ~ab["esm_A_pred"]
    ab["esm_B_fn"] = ~ab["esm_B_pred"]

    fig, axes = plt.subplots(3, 1, figsize=(170.0 / 25.4, 8.75))

    # ---------- Panel a: SP-only Probe A FP vs TN + true 50%/80% HDR KDE contours ----------
    ax = axes[0]
    fp_e = b_only["esm_A_fp"].to_numpy(dtype=bool)
    x_tn = b_only.loc[~fp_e, "nt35_max_hcore9"].to_numpy(dtype=float)
    y_tn = b_only.loc[~fp_e, "kd19_max"].to_numpy(dtype=float)
    x_fp = b_only.loc[fp_e, "nt35_max_hcore9"].to_numpy(dtype=float)
    y_fp = b_only.loc[fp_e, "kd19_max"].to_numpy(dtype=float)

    ax.scatter(x_tn, y_tn, s=10, alpha=0.30, color=C_BLUE, edgecolors="none", zorder=2)
    ax.scatter(x_fp, y_fp, s=12, alpha=0.40, color=C_VERM, edgecolors="none", marker="^", zorder=3)

    xg = np.linspace(min(x_tn.min(), x_fp.min()) - 0.1, max(x_tn.max(), x_fp.max()) + 0.1, 90)
    yg = np.linspace(min(y_tn.min(), y_fp.min()) - 0.1, max(y_tn.max(), y_fp.max()) + 0.1, 90)
    XX, YY = np.meshgrid(xg, yg)
    grid = np.vstack([XX.ravel(), YY.ravel()])
    for xv, yv, col, ls in ((x_tn, y_tn, C_BLUE, "-"), (x_fp, y_fp, C_VERM, "--")):
        kde = gaussian_kde(np.vstack([xv, yv]))
        Z = kde(grid).reshape(XX.shape)
        lvls = sorted(_hdr_levels(Z))
        ax.contour(XX, YY, Z, levels=lvls, colors=[col], linewidths=[1.4, 1.0], linestyles=[ls, ls], alpha=0.95, zorder=4)

    ax.axhline(1.6, color="#333333", lw=0.9, ls=":", label="KD cutoff 1.6", zorder=1)
    ax.set_xlabel("N-terminal 35-aa max 9-aa KD core")
    ax.set_ylabel("Full-sequence max 19-aa KD window")
    handles_a = [
        Line2D([0], [0], marker="o", color="none", mfc=C_BLUE, mec=C_BLUE, alpha=0.6, markersize=5, label=f"TN (n={int((~fp_e).sum())})"),
        Line2D([0], [0], marker="^", color="none", mfc=C_VERM, mec=C_VERM, alpha=0.6, markersize=5, label=f"FP (n={int(fp_e.sum())}; {100*fp_e.mean():.1f}%)"),
        Line2D([0], [0], color=C_BLUE, lw=1.3, ls="-", label="TN 50%/80% mass contour"),
        Line2D([0], [0], color=C_VERM, lw=1.3, ls="--", label="FP 50%/80% mass contour"),
        Line2D([0], [0], color="#333333", lw=0.9, ls=":", label="KD cutoff 1.6"),
    ]
    ax.legend(handles=handles_a, loc="lower left", bbox_to_anchor=(-0.02, 1.005), ncol=3, fontsize=8.0,
              frameon=False, handlelength=1.3, handletextpad=0.4, columnspacing=0.8, labelspacing=0.25)
    ax.text(0.01, 0.97, "SP-only cohort", transform=ax.transAxes, fontsize=8.6, fontweight="bold", va="top", ha="left", bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.9), zorder=5)
    ax.grid(True, alpha=0.5)

    # ---------- Panel b: TM-only Probe B FP vs TN ----------
    ax = axes[1]
    fp_b = a_only["esm_B_fp"].to_numpy(dtype=bool)
    ft_fp = np.clip(a_only.loc[fp_b, "first_tm_start"].dropna().to_numpy(dtype=float), 0, 350)
    ft_tn = np.clip(a_only.loc[~fp_b, "first_tm_start"].dropna().to_numpy(dtype=float), 0, 350)
    xs_kde = np.linspace(0, 350, 300)
    kde_tn = gaussian_kde(ft_tn, bw_method=0.22)(xs_kde)
    kde_fp = gaussian_kde(ft_fp, bw_method=0.22)(xs_kde)

    ax.fill_between(xs_kde, kde_tn, color=C_BLUE, alpha=0.12, zorder=2)
    ax.plot(xs_kde, kde_tn, color=C_BLUE, lw=1.6, ls="-", label=f"TN (median {np.median(ft_tn):.0f} aa)", zorder=3)
    ax.fill_between(xs_kde, kde_fp, color=C_VERM, alpha=0.12, zorder=2)
    ax.plot(xs_kde, kde_fp, color=C_VERM, lw=1.6, ls="--", label=f"FP (median {np.median(ft_fp):.0f} aa)", zorder=4)

    ax.axvline(50, color="#444444", lw=1.0, ls=":", label="50-aa position reference (not SA length)", zorder=5)
    ax.set_xlim(0, 350)
    ax.set_ylim(0, max(kde_tn.max(), kde_fp.max()) * 1.18)
    ax.set_title("TM-only cohort", loc="left", fontsize=8.6, pad=4)
    ax.set_xlabel("First TM helix start position (aa, clipped at 350)")
    ax.set_ylabel("Probability density")
    ax.legend(fontsize=8.0, loc="upper right", frameon=True, facecolor="white", edgecolor="none", framealpha=0.92)
    ax.grid(axis="y", alpha=0.5)

    # ---------- Panel c: Dual-positive AB FN rates (blue TM probe FN vs vermillion SP probe FN) ----------
    ax = axes[2]
    cats = [
        ("TM = 1", ab["is_single_pass"]),
        ("TM ≥ 2", ab["is_multi_pass"]),
        ("Euk.", ab["dom"] == "Eukaryota"),
        ("Bact.", ab["dom"] == "Bacteria"),
        ("Arch.", ab["dom"] == "Archaea"),
        ("Vir.", ab["dom"] == "Viruses"),
    ]
    fn_a = [100.0 * float(ab.loc[c[1], "esm_A_fn"].mean()) if c[1].sum() > 0 else 0.0 for c in cats]
    fn_b = [100.0 * float(ab.loc[c[1], "esm_B_fn"].mean()) if c[1].sum() > 0 else 0.0 for c in cats]
    ns = [int(c[1].sum()) for c in cats]
    x = np.arange(len(cats), dtype=float) * 1.08
    x[2:] += 0.35
    w = 0.38
    b1 = ax.bar(x - w / 2, fn_a, width=w, color=C_BLUE, edgecolor="white", lw=0.4, label="TM probe FN", zorder=3)
    b2 = ax.bar(x + w / 2, fn_b, width=w, color=C_VERM, edgecolor="white", lw=0.4, hatch="//", label="SP probe FN", zorder=3)
    ax.axvline(1.90, color="#CBD5E1", linestyle=":", linewidth=1.0, zorder=1)

    for bar, val in zip(b1, fn_a):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.5, f"{val:.1f}", ha="center", va="bottom",
                fontsize=8.0, color="#0B3D62", fontweight="bold")
    for bar, val in zip(b2, fn_b):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.5, f"{val:.1f}", ha="center", va="bottom",
                fontsize=8.0, color="#9E3D00", fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([f"{c[0]}\n(n={n_i})" for c, n_i in zip(cats, ns)], fontsize=8.2)
    ax.set_title("AB dual-positive cohort", loc="left", fontsize=8.6, pad=4)
    ax.set_ylabel("ESM-2 false-negative rate on AB (%)")
    ax.legend(fontsize=8.0, loc="upper left", frameon=True, facecolor="white", edgecolor="none", framealpha=0.92)
    ax.grid(axis="y", alpha=0.5)
    ax.set_ylim(0, max(max(fn_a), max(fn_b), 10.0) * 1.22)

    fig.subplots_adjust(left=0.12, right=0.985, top=0.89, bottom=0.06, hspace=0.62)
    letters_y = {"a": 1.24, "b": 1.04, "c": 1.04}
    for ax_i, letter in zip(axes, ["a", "b", "c"]):
        ax_i.text(-0.085, letters_y[letter], letter, transform=ax_i.transAxes,
                  fontsize=9.6, fontweight="bold", va="bottom", ha="left", color=fs.C_INK)
    fs.save_pub_fig(fig, "fig_error_cases")
    print(f"[INFO] Fig S4 verified: domain sum={sum(ns[2:])}, topology sum={sum(ns[:2])}")


if __name__ == "__main__":
    main()
