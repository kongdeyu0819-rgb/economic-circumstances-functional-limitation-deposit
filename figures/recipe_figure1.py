# -*- coding: utf-8 -*-
"""
Figure 1 - conceptual framework of ordered ASSOCIATIONS (single panel).
First-preview recipe. All text is English. No causal/mechanism vocabulary.

Nodes (exact): X economic circumstances; M1 depression / psychological distress;
M2 hypertension; M3 stroke; Y functional limitation.
Overlays: between-person component decomposition; within-person
fixed-effects / event-history.
Timing: lead | concurrent | lag t-2 (gray, 'within-person variation not identifiable').
Arrows annotated: association / ordered sequence / descriptive only / not causal paths.

Run with the env python that has matplotlib:
  <env>/Scripts/python.exe recipe_figure1.py
"""
import os
from matplotlib import pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "first", "preview.png")

FIG_W, FIG_H, DPI = 14.0, 8.0, 200
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 12,
    "axes.unicode_minus": True,   # proper U+2212 for t-2
})

fig, ax = plt.subplots(figsize=(FIG_W, FIG_H), dpi=DPI)
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
fig.patch.set_facecolor("white")
ax.set_facecolor("white")

INK      = "#1F2D3D"
SUBINK   = "#5A6B7B"
BLUE     = "#2E5E8C"
BLUE_BG  = "#DCE9F7"
AMBER    = "#9A6212"
AMBER_BG = "#FBE9CC"
GREY_BG  = "#E7E9EC"
GREY     = "#7C858F"
NODE_BG  = "#F4F7FA"
NODE_ED  = "#9FB3C8"
Y_BG     = "#DDEDEA"
Y_ED     = "#4E8C82"
ARROW    = "#6E8296"
GREEN_BG = "#E2EFE3"
GREEN    = "#3B6E42"


def box(x, y, w, h, text_lines, face, edge, lw=1.6, radius=0.018,
        text_color=INK, weight="bold", sizes=(13, 11.2)):
    p = FancyBboxPatch((x - w/2, y - h/2), w, h,
                       boxstyle=f"round,pad=0.004,rounding_size={radius}",
                       linewidth=lw, edgecolor=edge, facecolor=face, zorder=2)
    ax.add_patch(p)
    n = len(text_lines)
    if n == 1:
        ax.text(x, y, text_lines[0], ha="center", va="center",
                color=text_color, fontweight=weight, fontsize=sizes[0], zorder=3)
    else:
        # first line is the code label (X / M1 / ... / Y)
        ax.text(x, y + h*0.22, text_lines[0], ha="center", va="center",
                color=text_color, fontweight="bold", fontsize=sizes[0], zorder=3)
        for i, line in enumerate(text_lines[1:]):
            ax.text(x, y - h*0.10 - i*h*0.17, line, ha="center", va="center",
                    color=text_color, fontweight="normal", fontsize=sizes[1], zorder=3)


# ---------------- Title ----------------
ax.text(0.5, 0.965, "Conceptual framework of ordered associations",
        ha="center", va="center", fontsize=20, fontweight="bold", color=INK)
ax.text(0.5, 0.925, "Descriptive association framework \u2014 arrows are not causal paths",
        ha="center", va="center", fontsize=12.5, color=SUBINK, fontstyle="italic")

# ---------------- Node chain ----------------
node_y = 0.745
node_w, node_h = 0.150, 0.170
xs = [0.10, 0.30, 0.50, 0.70, 0.90]
nodes = [
    ["X",  "economic", "circumstances"],
    ["M1", "depression /", "psychological distress"],
    ["M2", "hypertension"],
    ["M3", "stroke"],
    ["Y",  "functional", "limitation"],
]
for i, (x, lines) in enumerate(zip(xs, nodes)):
    is_y = (i == 4)
    box(x, node_y, node_w, node_h, lines,
        Y_BG if is_y else NODE_BG, Y_ED if is_y else NODE_ED,
        lw=2.0 if is_y else 1.6,
        text_color=INK, sizes=(14, 10.6 if i == 1 else 11.2))

# arrows between nodes, each annotated "association"
for i in range(4):
    x0 = xs[i] + node_w/2 + 0.006
    x1 = xs[i+1] - node_w/2 - 0.006
    arr = FancyArrowPatch((x0, node_y), (x1, node_y),
                          arrowstyle="-|>", mutation_scale=16,
                          linewidth=1.8, color=ARROW, zorder=1)
    ax.add_patch(arr)
    ax.text((x0 + x1)/2, node_y + 0.108, "association",
            ha="center", va="center", fontsize=8.5, color=SUBINK, zorder=4)

ax.text(0.5, 0.628, "ordered sequence \u00b7 descriptive only \u00b7 not causal paths",
        ha="center", va="center", fontsize=11, color=SUBINK, fontstyle="italic")

# ---------------- Identification paths overlay ----------------
ax.text(0.5, 0.578, "IDENTIFICATION PATHS (overlay)",
        ha="center", va="center", fontsize=11.5, fontweight="bold", color=INK)

# Band A - between-person
ax.add_patch(FancyBboxPatch((0.06, 0.468), 0.88, 0.076,
                            boxstyle="round,pad=0.004,rounding_size=0.014",
                            linewidth=1.4, edgecolor=BLUE, facecolor=BLUE_BG, zorder=2))
ax.text(0.09, 0.506, "Between-person component decomposition",
        ha="left", va="center", fontsize=13, fontweight="bold", color=BLUE, zorder=3)
ax.text(0.91, 0.506, "variation between persons",
        ha="right", va="center", fontsize=10.5, color=BLUE, zorder=3)

# Band B - within-person
ax.add_patch(FancyBboxPatch((0.06, 0.364), 0.88, 0.076,
                            boxstyle="round,pad=0.004,rounding_size=0.014",
                            linewidth=1.4, edgecolor=AMBER, facecolor=AMBER_BG, zorder=2))
ax.text(0.09, 0.402, "Within-person fixed-effects / event-history",
        ha="left", va="center", fontsize=13, fontweight="bold", color=AMBER, zorder=3)
ax.text(0.91, 0.402, "variation within persons",
        ha="right", va="center", fontsize=10.5, color=AMBER, zorder=3)

# ---------------- Temporal specification chips ----------------
ax.text(0.5, 0.325, "TEMPORAL SPECIFICATION",
        ha="center", va="center", fontsize=11, fontweight="bold", color=INK)

chip_y, chip_w, chip_h = 0.262, 0.225, 0.070
chips = [
    (0.205, "lead", GREEN_BG, GREEN, "-", "≈ 0", GREY, "-"),
    (0.500, "concurrent", BLUE_BG, BLUE, "-", "within-person association", GREY, "-"),
    (0.795, "lag t\u22122", GREY_BG, GREY, "--", "within-person variation not identifiable", GREY, "--"),
]
for cx, label, face, tcol, ls, note, ncol, nls in chips:
    ax.add_patch(FancyBboxPatch((cx - chip_w/2, chip_y - chip_h/2), chip_w, chip_h,
                                boxstyle="round,pad=0.003,rounding_size=0.012",
                                linewidth=1.4, linestyle=ls, edgecolor=tcol,
                                facecolor=face, zorder=2))
    ax.text(cx, chip_y, label, ha="center", va="center",
            fontsize=12.5, fontweight="bold", color=tcol, zorder=3)

ax.text(0.205, 0.202, "≈ 0", ha="center", va="center", fontsize=9.6, color=GREY)
ax.text(0.500, 0.202, "within-person association", ha="center", va="center",
        fontsize=9.6, color=GREY)
ax.text(0.795, 0.202, "within-person variation not identifiable",
        ha="center", va="center", fontsize=9.6, color=GREY, fontstyle="italic")

# ---------------- Footer discipline note ----------------
ax.plot([0.06, 0.94], [0.128, 0.128], color="#D5DCE3", linewidth=1.0, zorder=1)
ax.text(0.5, 0.082, "Association framework \u00b7 descriptive only \u00b7 not causal paths",
        ha="center", va="center", fontsize=10.5, color=SUBINK, fontstyle="italic")

os.makedirs(os.path.dirname(OUT), exist_ok=True)
fig.savefig(OUT, dpi=DPI, facecolor="white", bbox_inches="tight", pad_inches=0.12)
plt.close(fig)
print("WROTE", OUT)
