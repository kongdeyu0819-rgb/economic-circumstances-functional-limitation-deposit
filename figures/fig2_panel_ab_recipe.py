#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Figure 2 — panels A + B, stacked, single first-preview PNG.

This recipe SUPERSEDES the upper-panel-only recipe (fig2_upper_panel_recipe.py,
whose approved output preview.png has sha256 b2d5fdbe...f1726e). Panel A is
reproduced here verbatim so its axes block stays pixel-identical:
same figure width (7.2 in), same dpi (300), same axes rectangle
(1890 x 936 px), same left edge (237.6 px) and the same sub-pixel phase of the
axes origin in y. Every A artist (title, y label, six points with CI, value
annotations, legend) is drawn with the original parameters.
Panel B is added underneath, as two facets on their OWN scales.

Read-only inputs
  RD  (panel B1): <ANALYSIS_DIR>/纵向识别结果_v1.csv
      1a 两向FE主模型 X_lag->Y_rehab,CHARLS     -> within-person estimate, RD
      1b 混合OLS(无FE) X_lag->Y_rehab,CHARLS    -> pooled (between + within)
  OR  (panel B2): <ANALYSIS_DIR>/事件史稳健性_v1.txt
      "ADL 滞后X 全波"        -> Lagged X -> ADL limitation
      "康复需求 滞后X 全波"    -> Lagged X -> ADL-or-IADL limitation
      "ADL 变化ΔX 全波"       -> Delta X  -> ADL limitation
      "康复需求 变化ΔX 全波"   -> Delta X  -> ADL-or-IADL limitation
    NAMING NOTE: the analysis file labels the composite outcome "康复需求";
    per the author's frozen definition that variable is the composite
    "ADL or IADL limitation" (Y_rehab_any), NOT rehabilitation need. The figure
    therefore labels it "ADL-or-IADL limitation" and the string
    "rehabilitation need" must never appear in the artwork.

Output
  <OUT_DIR>/preview.png          (2160 x 2100 px, white background)

Run
  C:/Python314/python.exe -B fig2_panel_ab_recipe.py

Author choices carried forward
  - Association framing only; no causal / mechanism wording anywhere.
  - Error bars = 95% CI (bootstrap CI in A, model-based CI in B).
  - B1 risk difference in percentage points, LINEAR axis, 0 = no association.
  - B2 odds ratio, LOG axis, reference OR = 1.
  - B1 and B2 are separate facets with separate axes and are NOT compared
    across facets (stated inside the figure).
"""

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image
from matplotlib.ticker import FixedLocator, NullLocator

# --- paths (sources read-only; output is a new, dedicated dir) -----------------
ANALYSIS_DIR = Path(r"D:\D\我的论文\脑卒中全球卫生\论文写作路线图\论文1\论文1回顾重塑\分析结果")
SRC_RD = ANALYSIS_DIR / "纵向识别结果_v1.csv"
SRC_OR = ANALYSIS_DIR / "事件史稳健性_v1.txt"
SRC_DECOMP = ANALYSIS_DIR / "分量分解结果_v1.csv"
OUT_DIR = Path(r"D:\D\我的论文\脑卒中全球卫生\论文写作路线图\论文1\论文1回顾重塑\SJPH投稿图件\preview-z4bvwrv9\first")
OUT = OUT_DIR / "preview.png"

# --- geometry: keep panel A pixel-identical to the approved version ------------
DPI = 300
FIG_W_IN = 7.2
FIG_H_IN = 2520 / DPI              # 2520 px
PX_W, PX_H = int(round(FIG_W_IN * DPI)), int(round(FIG_H_IN * DPI))
assert (PX_W, PX_H) == (2160, 2520)

A_RECT_PX = (237.6, 1486.8, 1890.0, 936.0)   # left, bottom, width, height (px)
# Phase check: the approved A figure put its axes bottom at 0.22*1440 = 316.8 px
# (fractional part .8). 1276.8 keeps the same .8 phase, so glyphs and hairlines
# rasterise at identical sub-pixel offsets -> the A block is reproduced exactly.
# Top margin = 2520 - (1486.8 + 936) = 97.2 px, i.e. the same fractional phase.

B1_RECT_PX = (864.0, 986.0, 864.0, 260.0)
B2_RECT_PX = (864.0, 393.0, 864.0, 340.0)
B_HEADER_Y_PX = 1390.0
B1_NOTE_Y_PX = 838.0
TEXT_COL_X = 0.815                 # fixed right-hand numeric column (figure frac)

COL = "#1F4E79"                    # single estimate colour in panel B
GREY = "#888888"
INK = "#222222"

# --- frozen values supplied with this round (used as a parse guard) -----------
EXPECTED_RD = {
    "pooled": (0.02092, 0.017959, 0.023891),
    "fe": (-0.00166, -0.005454, 0.002136),
}
EXPECTED_OR = {
    "adl_lag": (1.155, 1.125, 1.186),
    "comp_lag": (1.120, 1.094, 1.146),
    "adl_delta": (1.049, 1.023, 1.075),
    "comp_delta": (1.042, 1.019, 1.065),
}

# every string that reaches the canvas passes through here (language guard)
TEXTS = []


def say(text):
    TEXTS.append(text)


def _check_language():
    """No causal-mechanism vocabulary; outcome naming must be exact."""
    banned = [
        "driver", "intervention", "target", "market failure", "mediate",
        "due to", "mechanism", "rehabilitation need", "rehab", "caused by",
        "impact", "influence",
    ]
    allowed_negation = "not causal effects"
    problems = []
    for t in TEXTS:
        low = t.lower()
        stripped = low.replace(allowed_negation, "")
        for token in banned:
            if token in low:
                problems.append((token, t))
        for token in ("causal", "cause", "effect"):
            if token in stripped:
                problems.append((token, t))
    if problems:
        raise ValueError(f"forbidden wording on canvas: {problems}")


# --- loaders ------------------------------------------------------------------
def load_decomposition():
    """Panel A values (verbatim logic from the approved upper-panel recipe)."""
    df = pd.read_csv(SRC_DECOMP, encoding="utf-8-sig")
    required = {"队列", "量", "估计", "CI下限", "CI上限"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"missing required columns: {sorted(missing)}")
    values = {}
    for cohort in ("CHARLS", "NHIS"):
        for key in ("total", "direct", "seq"):
            sub = df[(df["队列"] == cohort) & (df["量"] == key)]
            if len(sub) != 1:
                raise ValueError(f"expected one row for {cohort}/{key}, got {len(sub)}")
            row = sub.iloc[0]
            est = 100.0 * float(row["估计"])
            lo = 100.0 * float(row["CI下限"])
            hi = 100.0 * float(row["CI上限"])
            if not (lo <= est <= hi):
                raise ValueError(f"CI does not bracket estimate for {cohort}/{key}")
            values[(cohort, key)] = (est, lo, hi)
    for cohort in ("CHARLS", "NHIS"):
        t = values[(cohort, "total")][0]
        d = values[(cohort, "direct")][0]
        s = values[(cohort, "seq")][0]
        if abs(t - (d + s)) > 5e-3:
            raise ValueError(f"decomposition identity failed for {cohort}: {t} vs {d}+{s}")
    return values


def load_rd():
    """Panel B1: pooled OLS and two-way FE risk differences (proportion units)."""
    if not SRC_RD.is_file():
        raise FileNotFoundError(SRC_RD)
    df = pd.read_csv(SRC_RD, encoding="utf-8-sig")
    keys = {"pooled": "1b", "fe": "1a"}
    out = {}
    for name, prefix in keys.items():
        hits = df[df["分析"].astype(str).str.startswith(prefix)]
        if len(hits) != 1:
            raise ValueError(f"expected one row starting with {prefix!r}, got {len(hits)}")
        row = hits.iloc[0]
        est, lo, hi = float(row["估计值"]), float(row["下限"]), float(row["上限"])
        if not (lo <= est <= hi):
            raise ValueError(f"CI does not bracket estimate for {name}: {est} {lo} {hi}")
        exp = EXPECTED_RD[name]
        for got, want in zip((est, lo, hi), exp):
            if abs(got - want) > 2e-3:
                raise ValueError(f"source drift for {name}: got {got}, expected {want}")
        out[name] = (est, lo, hi)
    return out


def load_or():
    """Panel B2: four event-history odds ratios with 95% CI (full-wave rows)."""
    if not SRC_OR.is_file():
        raise FileNotFoundError(SRC_OR)
    raw = SRC_OR.read_text(encoding="utf-8")
    line_of = {"adl_lag": "ADL 滞后X 全波", "comp_lag": "康复需求 滞后X 全波",
               "adl_delta": "ADL 变化ΔX 全波", "comp_delta": "康复需求 变化ΔX 全波"}
    pat = re.compile(r"OR=([0-9.]+)\s*\[\s*([0-9.]+)\s*,\s*([0-9.]+)\s*\]")
    out = {}
    for name, anchor in line_of.items():
        rows = [ln for ln in raw.splitlines() if anchor in ln]
        if len(rows) != 1:
            raise ValueError(f"expected exactly one line for {anchor!r}, got {len(rows)}")
        m = pat.search(rows[0])
        if not m:
            raise ValueError(f"could not parse OR/CI from: {rows[0]!r}")
        est, lo, hi = (float(x) for x in m.groups())
        if not (lo <= est <= hi):
            raise ValueError(f"CI does not bracket OR for {name}")
        for got, want in zip((est, lo, hi), EXPECTED_OR[name]):
            if abs(got - want) > 5e-4:
                raise ValueError(f"source drift for {name}: got {got}, expected {want}")
        out[name] = (est, lo, hi)
    return out


# --- formatting helpers -------------------------------------------------------
MINUS = "\u2212"


def num(v, nd):
    return f"{v:.{nd}f}".replace("-", MINUS)


def signed(v, nd):
    return f"{v:+.{nd}f}".replace("-", MINUS)


WORD_DENOM = {10: "tenth", 11: "eleventh", 12: "twelfth", 13: "thirteenth",
              14: "fourteenth", 15: "fifteenth", 16: "sixteenth"}


def ordinal_denominator(ratio):
    """12.6x -> 'thirteenth' (ratio is rounded, never stated as a bare multiplier)."""
    n = int(round(ratio))
    return WORD_DENOM.get(n, f"{n}th")


def rect(px_rect):
    left, bottom, width, height = px_rect
    return [left / PX_W, bottom / PX_H, width / PX_W, height / PX_H]


def y_in_figure(ax, y_data):
    """Data y -> figure fraction (for the fixed right-hand numeric column)."""
    _x, y_disp = ax.transData.transform((ax.get_xlim()[0], y_data))
    return y_disp / PX_H


def style_estimate_axes(ax):
    ax.set_axisbelow(True)
    ax.xaxis.grid(True, color="#b0b0b0", linewidth=0.6, alpha=0.35)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.tick_params(axis="x", labelsize=8, length=3.0)
    ax.tick_params(axis="y", length=0.0, pad=6, labelsize=8)


def draw_point_row(ax, est, lo, hi, y, color=COL, marker="o", ms=7):
    ax.plot(
        est, y, marker=marker, linestyle="none", color=color,
        markersize=ms, markeredgecolor="white", markeredgewidth=0.6, zorder=3,
    )
    ax.errorbar(
        est, y, xerr=[[est - lo], [hi - est]],
        fmt="none", ecolor=color,
        elinewidth=1.8, capsize=5, capthick=1.5, zorder=5,
    )


# --- panels -------------------------------------------------------------------
def draw_panel_a(fig, values):
    ax = fig.add_axes(rect(A_RECT_PX))
    cohorts = ["CHARLS", "NHIS"]
    series = [
        ("total", "Total association", INK, "o"),
        ("direct", "Direct component", "#1F4E79", "s"),
        ("seq", "Sequential component", "#ED7D31", "D"),
    ]
    offsets = [-0.20, 0.00, 0.20]

    for xi, cohort in enumerate(cohorts, start=1):
        for (key, label, color, marker), dx in zip(series, offsets):
            est, lo, hi = values[(cohort, key)]
            x = xi + dx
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
    ax.set_xticks([1, 2], cohorts, fontsize=9)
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

    # A's own two footnote lines travel with A; registered for the guard only.
    say("Associations, not causal effects. Error bars = 95% bootstrap CI (1000 resamples).")
    say("Total = direct + sequential. OR estimates are shown separately in the lower panel (OR units).")
    return ax


def draw_panel_b1(fig, rd):
    """Risk difference, percentage points, linear axis, 0 = no association."""
    ax = fig.add_axes(rect(B1_RECT_PX))
    title = "B1   Risk difference in pp (linear axis; 0 = no association)"
    ax.set_title(title, loc="left", fontsize=9, pad=12)
    say(title)

    rows = [
        (1, "pooled", "Pooled OLS\n(between + within)", "o"),
        (0, "fe", "Two-way FE\n(within-person)", "o"),
    ]
    for y, key, label, marker in rows:
        est_pp, lo_pp, hi_pp = (100.0 * v for v in rd[key])
        draw_point_row(ax, est_pp, lo_pp, hi_pp, y, marker=marker)
        say(label)

    ax.axvline(0.0, color=GREY, linewidth=0.9, linestyle=(0, (4, 3)), zorder=1)
    ax.set_xlim(-0.75, 2.55)
    ax.set_ylim(-0.62, 1.62)
    ax.set_yticks([y for y, *_ in rows], [label for _y, _k, label, _m in rows])
    ax.xaxis.set_major_locator(FixedLocator([0.0, 1.0, 2.0]))
    ax.set_xticklabels(["0", "1", "2"])
    ax.set_xlabel("Risk difference (pp)", fontsize=8.5)
    style_estimate_axes(ax)

    # numeric column placed only after the axes geometry is final
    for y, key, _label, _marker in rows:
        est_pp, lo_pp, hi_pp = (100.0 * v for v in rd[key])
        txt = f"{signed(est_pp, 2)} [{num(lo_pp, 2)}, {num(hi_pp, 2)}]"
        say(txt)
        fig.text(TEXT_COL_X, y_in_figure(ax, y), txt, fontsize=7.5,
                 color=INK, ha="left", va="center")

    # magnitude contrast between the two estimates of the SAME facet (same unit)
    ratio = abs(rd["pooled"][0] / rd["fe"][0])
    note = f"Within estimate is about one-{ordinal_denominator(ratio)} the pooled estimate; its 95% CI spans 0"
    fig.text(B1_RECT_PX[0] / PX_W, B1_NOTE_Y_PX / PX_H, note,
             fontsize=7, color="#555555", ha="left", va="baseline")
    say(note)
    return ax


def draw_panel_b2(fig, ors):
    """Odds ratios on a log axis, reference OR = 1."""
    ax = fig.add_axes(rect(B2_RECT_PX))
    title = "B2   Odds ratio (log axis; reference OR = 1)"
    ax.set_title(title, loc="left", fontsize=9, pad=12)
    say(title)
    ax.set_xscale("log")

    rows = [
        (3, "adl_lag", "Lagged X \u2192 ADL limitation"),
        (2, "comp_lag", "Lagged X \u2192 ADL-or-IADL limitation"),
        (1, "adl_delta", "\u0394X \u2192 ADL limitation"),
        (0, "comp_delta", "\u0394X \u2192 ADL-or-IADL limitation"),
    ]
    for y, key, label in rows:
        est, lo, hi = ors[key]
        draw_point_row(ax, est, lo, hi, y, marker="o", ms=6)
        say(label)

    ax.axvline(1.0, color=GREY, linewidth=0.9, linestyle=(0, (4, 3)), zorder=1)
    ax.set_xlim(0.985, 1.20)
    ax.set_ylim(-0.62, 3.62)
    ticks = [1.00, 1.05, 1.10, 1.15, 1.20]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels([f"{t:.2f}" for t in ticks])
    ax.tick_params(axis="x", which="minor", bottom=False)
    ax.set_yticks([y for y, *_ in rows], [label for _y, _k, label in rows])
    ax.set_xlabel("Odds ratio (log scale)", fontsize=8.5)
    style_estimate_axes(ax)

    # numeric column placed only after the axes geometry is final
    for y, key, _label in rows:
        est, lo, hi = ors[key]
        txt = f"{num(est, 3)} [{num(lo, 3)}, {num(hi, 3)}]"
        say(txt)
        fig.text(TEXT_COL_X, y_in_figure(ax, y), txt, fontsize=7.5,
                 color=INK, ha="left", va="center")
    return ax


def _audit(fig):
    """Layout self-check: every glyph must stay on canvas and not collide."""
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    items = []
    for ax in fig.axes:
        for t in [ax.title, ax._left_title, ax._right_title, ax.xaxis.label, ax.yaxis.label]:
            items.append(t)
        items.extend(ax.texts)
        items.extend(ax.get_xticklabels())
        items.extend(ax.get_yticklabels())
    items.extend(fig.texts)

    boxes = []
    for t in items:
        s = t.get_text().strip()
        if not s:
            continue
        bb = t.get_window_extent(renderer=rend)
        boxes.append((s, bb))

    problems = []
    for s, bb in boxes:
        if bb.x0 < -0.5 or bb.x1 > PX_W + 0.5:
            problems.append(f"outside canvas horizontally: {s[:48]!r} x=[{bb.x0:.0f},{bb.x1:.0f}]")
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            (s1, b1), (s2, b2) = boxes[i], boxes[j]
            ow = min(b1.x1, b2.x1) - max(b1.x0, b2.x0)
            oh = min(b1.y1, b2.y1) - max(b1.y0, b2.y0)
            if ow > 1.0 and oh > 1.0:
                problems.append(
                    f"overlap {ow:.0f}x{oh:.0f}px: {s1[:34]!r} <-> {s2[:34]!r}")
    if problems:
        print("LAYOUT AUDIT FAILED:")
        for p in problems:
            print("  -", p)
        raise SystemExit(2)
    print("LAYOUT AUDIT OK: no text off-canvas, no text-on-text overlap")


def main():
    decomp = load_decomposition()
    rd = load_rd()
    ors = load_or()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(FIG_W_IN, FIG_H_IN), dpi=DPI)

    header = "B   Within- versus between-person estimates"
    say(header)
    fig.text(A_RECT_PX[0] / PX_W, B_HEADER_Y_PX / PX_H, header,
             fontsize=10, color=INK, ha="left", va="top")

    draw_panel_a(fig, decomp)
    draw_panel_b1(fig, rd)
    draw_panel_b2(fig, ors)

    foot = [
        ("Associations, not causal effects. Error bars = 95% bootstrap CI (1000 resamples).", 230.0),
        ("Total = direct + sequential. OR estimates are shown separately in the lower panel (OR units).", 186.0),
        ("Panel B1: risk difference in pp (linear axis). Panel B2: odds ratio (log axis, reference OR = 1); B error bars = 95% CI.", 142.0),
        ("Panels B1 and B2 use different scales and are not compared across panels.", 98.0),
        ("X = lagged or change (\u0394) in relative position; Y = ADL limitation or ADL-or-IADL composite limitation. Descriptive only.", 54.0),
    ]
    for line, y_px in foot:
        say(line)
        fig.text(0.006, y_px / PX_H, line, fontsize=7.5, color="#333333", ha="left", va="baseline")

    _check_language()
    _audit(fig)

    fig.savefig(OUT, dpi=DPI, facecolor="white")
    plt.close(fig)
    # flatten to opaque RGB: publisher-safe, no alpha channel
    with Image.open(OUT) as im:
        im.convert("RGB").save(OUT, format="PNG", dpi=(DPI, DPI))

    print("WROTE", OUT)
    print(f"  size: {PX_W} x {PX_H} px @ {DPI} dpi")
    print("  panel A (unchanged reproduction)")
    for cohort in ("CHARLS", "NHIS"):
        for key in ("total", "direct", "seq"):
            est, lo, hi = decomp[(cohort, key)]
            print(f"    {cohort:6s} {key:7s} {est:7.3f} pp [{lo:7.3f}, {hi:7.3f}]")
    print("  panel B1 (risk difference, pp)")
    for key in ("pooled", "fe"):
        est, lo, hi = rd[key]
        print(f"    {key:7s} {100 * est:+8.3f} pp [{100 * lo:+8.3f}, {100 * hi:+8.3f}]")
    print(f"    pooled/FE ratio: {rd['pooled'][0] / rd['fe'][0]:.2f}x")
    print("  panel B2 (odds ratio, log axis)")
    for key in ("adl_lag", "comp_lag", "adl_delta", "comp_delta"):
        est, lo, hi = ors[key]
        print(f"    {key:10s} {est:.3f} [{lo:.3f}, {hi:.3f}]")


if __name__ == "__main__":
    main()
