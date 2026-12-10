#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Figure 2 — UPPER PANEL (panel A) first-preview recipe.

Scope of this round: ONLY the upper panel. Between-person total association and
its direct / sequential decomposition for CHARLS and NHIS, in percentage points
(pp), with 95% confidence-interval error bars. The lower panel (pooled OLS / FE /
Delta-X / event-history OR, OR units) is deliberately NOT drawn here; the design
leaves a clear slot for a stacked panel B when the same recipe is continued.

Read-only input:
  <ANALYSIS_DIR>/分量分解结果_v1.csv
    columns: 队列, 量, 估计, CI下限, CI上限, bootstrap有效次数
    rows used: 量 in {total, direct, seq} for 队列 in {CHARLS, NHIS}

Output (single real PNG):
  <OUT_DIR>/preview.png

Run with an interpreter that has numpy/pandas/matplotlib, e.g.
  C:/Python314/python.exe -B fig2_upper_panel_recipe.py

Author choices carried forward:
  - Units: pp only in this panel; OR is kept in the separate lower panel.
  - Error bars: 95% bootstrap CI (1000 resamples, per source table).
  - Facet tag: "A" with RD (risk difference, pp) measure label.
  - Caveat printed on the figure: associations, not causal effects.
  - Total = direct + sequential (identity verified from the source table).
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

# --- absolute paths (sources are read-only; output is a new, dedicated dir) ---
ANALYSIS_DIR = Path(r"D:\D\我的论文\脑卒中全球卫生\论文写作路线图\论文1\论文1回顾重塑\分析结果")
SRC = ANALYSIS_DIR / "分量分解结果_v1.csv"
OUT_DIR = Path(r"D:\D\我的论文\脑卒中全球卫生\论文写作路线图\论文1\论文1回顾重塑\SJPH投稿图件\preview-nnw2v0wp\first")
OUT = OUT_DIR / "preview.png"

COHORTS = ["CHARLS", "NHIS"]
# key, legend label, colour, marker
SERIES = [
    ("total", "Total association", "#222222", "o"),
    ("direct", "Direct component", "#1F4E79", "s"),
    ("seq", "Sequential component", "#ED7D31", "D"),
]
OFFSETS = [-0.20, 0.00, 0.20]  # x offset within each cohort cluster


def load_values():
    if not SRC.is_file():
        raise FileNotFoundError(SRC)
    df = pd.read_csv(SRC, encoding="utf-8-sig")
    required = {"队列", "量", "估计", "CI下限", "CI上限"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"missing required columns: {sorted(missing)}")
    values = {}
    for cohort in COHORTS:
        for key, _label, _color, _marker in SERIES:
            sub = df[(df["队列"] == cohort) & (df["量"] == key)]
            if len(sub) != 1:
                raise ValueError(f"expected one row for {cohort}/{key}, got {len(sub)}")
            row = sub.iloc[0]
            est = 100.0 * float(row["估计"])       # proportion -> percentage points
            lo = 100.0 * float(row["CI下限"])
            hi = 100.0 * float(row["CI上限"])
            if not (lo <= est <= hi):
                raise ValueError(f"CI does not bracket estimate for {cohort}/{key}")
            values[(cohort, key)] = (est, lo, hi)
    # identity check: total = direct + sequential (small numeric tolerance)
    for cohort in COHORTS:
        t = values[(cohort, "total")][0]
        d = values[(cohort, "direct")][0]
        s = values[(cohort, "seq")][0]
        if abs(t - (d + s)) > 5e-3:
            raise ValueError(f"decomposition identity failed for {cohort}: {t} vs {d}+{s}")
    return values


def main():
    values = load_values()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7.2, 4.8), dpi=300)
    for xi, cohort in enumerate(COHORTS, start=1):
        for (key, label, color, marker), dx in zip(SERIES, OFFSETS):
            est, lo, hi = values[(cohort, key)]
            x = xi + dx
            # Marker first, then the real CI whisker on top so narrow intervals
            # (e.g. NHIS seq, halfwidth 0.06 pp) are not buried by the symbol.
            ax.plot(
                x, est, marker=marker, linestyle="none", color=color,
                markersize=7, markeredgecolor="white", markeredgewidth=0.6,
                zorder=3, label=label if xi == 1 else None,
            )
            ax.errorbar(
                x, est, yerr=[[est - lo], [hi - est]],
                fmt="none", ecolor=color,
                elinewidth=1.8, capsize=5, capthick=1.5, zorder=5,
            )
            ax.annotate(
                f"{est:.2f}", (x, est),
                xytext=(6, 2), textcoords="offset points",
                fontsize=8, color=color, ha="left", va="bottom",
            )

    ax.set_xlim(0.45, 2.65)
    ax.set_ylim(0, 10.6)
    ax.set_xticks([1, 2], COHORTS, fontsize=9)
    ax.set_ylabel("Association with functional limitation (pp)", fontsize=9)
    ax.set_title(
        "A   Between-person total association and decomposition (RD, pp)",
        loc="left", fontsize=10, pad=12,
    )
    ax.tick_params(axis="y", labelsize=8)
    ax.yaxis.grid(True, color="#b0b0b0", linewidth=0.6, alpha=0.35)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    ax.legend(loc="upper left", frameon=False, fontsize=8, borderaxespad=0.4)

    fig.text(
        0.006, 0.055,
        "Associations, not causal effects. Error bars = 95% bootstrap CI (1000 resamples).",
        fontsize=7.5, color="#333333", ha="left",
    )
    fig.text(
        0.006, 0.025,
        "Total = direct + sequential. OR estimates are shown separately in the lower panel (OR units).",
        fontsize=7.5, color="#333333", ha="left",
    )
    fig.subplots_adjust(left=0.11, right=0.985, top=0.87, bottom=0.22)
    fig.savefig(OUT, dpi=300, facecolor="white")
    plt.close(fig)

    print("WROTE", OUT)
    for cohort in COHORTS:
        for key, _label, _color, _marker in SERIES:
            est, lo, hi = values[(cohort, key)]
            print(f"  {cohort:6s} {key:7s} {est:.4f} pp  [{lo:.4f}, {hi:.4f}]")


if __name__ == "__main__":
    main()
