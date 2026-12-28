"""Unified design tokens for all manuscript and SI figures (170 mm BMC full width).

Style derived from a survey of comparable PLM/structural-biology figures
(audit/figure_style_research.md): muted pastel group colors, neutral gray
threshold lines, no saturated red lines or red/pink failure blocks, and
redundant encoding by shape / open-filled style / direct labels.

Color encodes ONE dimension: model family (consistent across all figures).
Probe / contrast is encoded by marker shape and open/filled style.
Threshold / reference lines are neutral gray and never used for data points.
"""
from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIG_DIR = Path(__file__).resolve().parent / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

WIDTH_MM = 170.0
MAX_HEIGHT_MM = 225.0
DPI = 600

# Reference palette (Okabe-Ito on white, used for palette_audit comparisons)
OKABE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#000000"]

# Model-family colors (single semantic dimension; muted pastel group tones
# following DeepTMHMM Fig. 2 / LEACE Fig. 4 / InterPLM Fig. 3)
C_ESM2 = "#4A76A8"      # ESM-2 family (650M, alpha variants, residue readout)
C_ESM2_LIGHT = "#9BB7D4"
C_PROTT5 = "#6E9E8A"
C_ANKH = "#8B7BA8"
C_CNN = "#C69A6B"
C_B8 = "#4A4A4A"
C_B2 = "#9A9A9A"
C_B1 = "#BFBFBF"

# Neutral reference / threshold colors (no saturated red, no pink fail blocks)
C_FAIL = "#6E6E6E"      # threshold line (neutral gray dashed)
C_PASS = "#8A8A8A"      # secondary threshold line (neutral gray dotted)
C_ACCENT = "#A65E3A"    # single flagged point only, never a full line or band
C_MUTED = "#4B5563"
C_INK = "#111111"
C_GRID = "#ECECEC"
C_BAND = "#F2F2F2"

# Typography at final 170 mm width (481.89 pt PDF -> 0.97\textwidth = 480.23 pt,
# true insertion scale 0.9965; 8.20 pt -> 8.17 pt effective, all >= 8 pt)
FS_BASE = 8.8
FS_TICK = 8.2
FS_LABEL = 8.3
FS_TITLE = 8.6
FS_PANEL = 9.2
FS_LEGEND = 8.2
FS_ANNOT = 8.2


def apply_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Arial",
        "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "font.size": FS_BASE,
        "axes.titlesize": FS_TITLE,
        "axes.titleweight": "normal",
        "axes.titlepad": 5.0,
        "axes.labelsize": FS_LABEL,
        "axes.labelcolor": C_INK,
        "text.color": C_INK,
        "xtick.labelsize": FS_TICK,
        "ytick.labelsize": FS_TICK,
        "xtick.color": C_INK,
        "ytick.color": C_INK,
        "legend.fontsize": FS_LEGEND,
        "legend.frameon": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.6,
        "axes.edgecolor": C_INK,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,
        "grid.color": C_GRID,
        "grid.linewidth": 0.5,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.dpi": DPI,
    })


def new_figure(width_mm: float = WIDTH_MM, height_mm: float = 140.0):
    """Create a figure with exact 170 mm width and given height (<=225 mm)."""
    apply_style()
    assert abs(width_mm - WIDTH_MM) < 1e-6
    assert height_mm <= MAX_HEIGHT_MM
    return plt.figure(figsize=(width_mm / 25.4, height_mm / 25.4), dpi=DPI)


def add_ax(fig, x_mm: float, y_mm: float, w_mm: float, h_mm: float):
    """Add axes at top-left millimeter coordinates."""
    W = fig.get_figwidth() * 25.4
    H = fig.get_figheight() * 25.4
    ax = fig.add_axes([x_mm / W, 1.0 - (y_mm + h_mm) / H, w_mm / W, h_mm / H])
    return ax


def panel_letter(fig, label: str, x_mm: float, y_mm: float) -> None:
    W = fig.get_figwidth() * 25.4
    H = fig.get_figheight() * 25.4
    fig.text(x_mm / W, 1.0 - y_mm / H, label, fontsize=FS_PANEL, fontweight="bold", color=C_INK, ha="left", va="top")


def audit_fonts(fig, min_pt: float = 8.0) -> float:
    import matplotlib.text as mtext
    sizes = [t.get_fontsize() for t in fig.findobj(mtext.Text) if t.get_text().strip()]
    mn = min(sizes)
    assert mn >= min_pt - 1e-6, f"font below {min_pt} pt: {mn}"
    return mn


def save_figure(fig, stem: str) -> None:
    mn = audit_fonts(fig)
    pdf = FIG_DIR / f"{stem}.pdf"
    png = FIG_DIR / f"{stem}.png"
    fig.savefig(pdf, facecolor="white")
    fig.savefig(png, dpi=DPI, facecolor="white")
    plt.close(fig)
    from PIL import Image
    with Image.open(png) as im:
        im.convert("RGB").save(png, dpi=(DPI, DPI))
    print(f"[OK] {stem}: {fig.get_figwidth()*25.4:.1f}x{fig.get_figheight()*25.4:.1f} mm, min_font={mn:.2f} pt")
