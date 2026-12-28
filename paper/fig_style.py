"""Backward-compatible facade over figure_tokens.py (v3 research-grounded palette).

Current tokens mirror figure_tokens.py; see audit/figure_style_research.md for
the palette/layout/annotation survey and audit/figure_redesign_report.md for
the v2 -> v3 change log. No saturated red threshold lines or pink fail bands.
"""
from __future__ import annotations
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from figure_tokens import *  # noqa: F401,F403
from figure_tokens import apply_style, audit_fonts, save_figure, FIG_DIR, WIDTH_MM

# Legacy aliases (semantic conflicts removed; see module docstring)
C_TM = C_ESM2
C_SP = C_PROTT5
C_ESM_100 = C_ESM2
C_ESM_1000 = C_ESM2
C_PROTT5 = C_PROTT5
C_ANKH = C_ANKH
C_CNN = C_CNN
C_B8 = C_B8
C_B2 = C_B2
C_B1 = C_B1
C_SYM = C_ESM2_LIGHT
C_GOLD = C_ACCENT
C_FAIL = C_FAIL
C_PASS = C_PASS
C_INK = C_INK
C_MUTED = C_MUTED
C_SPINE = C_INK
C_GRID = C_GRID
BG_STRIPE = "#FFFFFF"
BG_NEUTRAL = C_BAND
BG_FAIL = C_BAND
BG_PASS = C_BAND

def apply_pub_style() -> None:
    apply_style()

def add_panel_label(ax, letter: str, x: float = -0.11, y: float = 1.07) -> None:
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=FS_PANEL, fontweight="bold", color=C_INK, va="bottom", ha="left")

def save_pub_fig(fig, stem: str, dpi: int = 600) -> None:
    save_figure(fig, stem)
