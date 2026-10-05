"""Phase diagrams for the inner-optimizer scaling grid (Appendix G).

Reads results_pow/, results_hr/, results_pow2/ and writes fig_phase.*,
fig_phase_div.*, fig_phase_combined.* (the paper figure), tab_scaling.tex
and tab_scaling_preview.png.
"""

import glob
import json
import statistics as st
import textwrap
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle, Patch, FancyBboxPatch
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap, Normalize, TwoSlopeNorm, PowerNorm
from matplotlib.cm import ScalarMappable
from matplotlib.gridspec import GridSpec

# ------------------------------------------------------------------
# Paper style
# ------------------------------------------------------------------

WIDTH_CM = 16.45  # paper \textwidth in cm
CM_TO_IN = 1 / 2.54

PAPER_FONT = {
    "family": ["Helvetica", "DejaVu Sans", "Arial", "Liberation Sans", "sans-serif"],
}
rc_params = {
    "font.family": PAPER_FONT["family"],
    "font.size": 9,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.5,
    "figure.dpi": 200,
    "savefig.dpi": 200,
}
plt.rcParams.update(rc_params)

# Feasibility: PRGn (colorblind-safe), purple = low, green = high. Truncated
# to [0.15, 0.85] so the endpoints are muted tints.
_prgn_full = matplotlib.colormaps["PRGn"]
CMAP = LinearSegmentedColormap.from_list("prgn_muted", _prgn_full(np.linspace(0.15, 0.85, 256)))
NORM = Normalize(vmin=0, vmax=100)

# Diversity uses the same colormap: green = good (feasible / diverse),
# purple = bad (infeasible / collapsed).
CMAP_DIV = CMAP

# Diversity is bimodal by method: baseline collapsed (~0.01-0.09), inner
# diverse (~0.43-0.89). The power-law norm expands the collapsed range
# (0-0.1 spans about a third of the colors) and compresses 0.3-0.9.
# vmax covers the observed max (~0.893).
NORM_DIV = PowerNorm(gamma=0.5, vmin=0, vmax=0.90)

P_ROWS = [1, 2, 4, 8, 16, 32, 64, 128, 256]
M_VALUES = [1, 2, 4, 8, 16, 32, 64, 128, 256]
M_COL = {m: i for i, m in enumerate(M_VALUES)}  # log-categorical column index, not linear m

# Reference grid size for the figure-size scaling below.
_BASE_ROWS, _BASE_COLS = 6, 7

# Cells not trained: (2,32) and (4,32) could not be certified feasible.
# m=64 is infeasible (hits the phi range ceiling) for p<=32, m=128 for
# p<=64, m=256 for p<=128 (toy.py --certify).
INFEASIBLE = (
    {(2, 32), (4, 32)}
    | {(p, 64) for p in (1, 2, 4, 8, 16, 32)}
    | {(p, 128) for p in (1, 2, 4, 8, 16, 32, 64)}
    | {(p, 256) for p in (1, 2, 4, 8, 16, 32, 64, 128)}
)

# m>p cells are not plotted. The inner optimizer's 0% there is stated in
# the appendix text.
EXCLUDED = {(p, m) for p in P_ROWS for m in M_VALUES if m > p}

# The p=1, m=32 rung uses a redrawn problem instance (problem_seed=1),
# marked with a dagger in the table.
REDRAWN_INSTANCE = {(1, 32)}
DAGGER = "†"

# ------------------------------------------------------------------
# Load data. All result dirs hold the same problem (y_dim=64, s_hidden=128)
# and are merged into one dict.
# ------------------------------------------------------------------

RESULT_DIRS = ["results_pow", "results_hr", "results_pow2"]

data = defaultdict(list)
for _dir in RESULT_DIRS:
    for f in glob.glob(f"{_dir}/*.json"):
        d = json.load(open(f))
        c, fin = d["config"], d["final"]
        data[(c["method"], c["p"], c["m"])].append(fin)

RUN_RUNGS = sorted({(p, m) for (me, p, m) in data} - EXCLUDED)


def rung_stats(meth, p, m):
    vals = data[(meth, p, m)]
    fe = [v["feasibility"] * 100 for v in vals]
    pd_ = [v["pair_dist_y"] for v in vals]
    return {
        "feas_mean": st.mean(fe), "feas_std": st.stdev(fe) if len(fe) > 1 else 0.0,
        "pd_mean": st.mean(pd_), "pd_std": st.stdev(pd_) if len(pd_) > 1 else 0.0,
    }


STATS = {(p, m, meth): rung_stats(meth, p, m) for (p, m) in RUN_RUNGS for meth in ("inner", "baseline")}

# ------------------------------------------------------------------
# Coverage report: every trainable cell must have 10 seeds x 2 methods.
# Counted from the raw JSONs, since RUN_RUNGS would hide a partial cell.
# ------------------------------------------------------------------
print("=" * 78)
print(f"COVERAGE REPORT  ({', '.join(RESULT_DIRS)})  grid {len(P_ROWS)}x{len(M_VALUES)}, "
      f"{len(INFEASIBLE)} hatched, {len(P_ROWS) * len(M_VALUES) - len(INFEASIBLE)} expected data cells")
print("=" * 78)
_missing, _unexpected = [], []
for _p in P_ROWS:
    _row = []
    for _m in M_VALUES:
        _ni = len(data.get(("inner", _p, _m), []))
        _nb = len(data.get(("baseline", _p, _m), []))
        _hatched = (_p, _m) in INFEASIBLE
        if _hatched:
            _row.append("##" if not (_ni or _nb) else "!!")
            if _ni or _nb:
                _unexpected.append((_p, _m, _ni, _nb))
        else:
            ok = (_ni == 10 and _nb == 10)
            _row.append(f"{_ni}{_nb}" if ok else f"X{_ni}/{_nb}")
            if not ok:
                _missing.append((_p, _m, _ni, _nb))
    print(f"p={_p:>4}: " + " ".join(f"{c:>5}" for c in _row))
print("(cell = inner-seeds+baseline-seeds, '##' = hatched/no-data as expected, "
      "'Xn/m' = INCOMPLETE, '!!' = hatched cell unexpectedly has data)")
if _unexpected:
    print("WARNING -- hatched cells with unexpected data (ignored by the plot):")
    for _p, _m, _ni, _nb in _unexpected:
        print(f"  p={_p} m={_m}: inner n={_ni} baseline n={_nb}")
if _missing:
    print(f"FAIL -- {len(_missing)} non-hatched cell(s) missing full seed coverage:")
    for _p, _m, _ni, _nb in _missing:
        print(f"  p={_p} m={_m}: inner n={_ni} baseline n={_nb} (expected 10/10)")
    raise SystemExit(f"plot_phase.py: aborting -- {len(_missing)} data cell(s) incomplete, see report above")
print(f"coverage OK: all {len(P_ROWS) * len(M_VALUES) - len(INFEASIBLE)} non-hatched cells have n=10/10 seeds "
      f"({len(RUN_RUNGS)} tested (p,m) cells total)")


def label(p, m, val, fmt):
    """fmt is a formatter function (fmt_feas/fmt_div). No dagger marks in the figures."""
    return fmt(val)


def text_color(rgba):
    r, g, b = rgba[:3]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    return "white" if lum < 0.5 else "0.15"


def fmt_feas(v):
    return f"{v:.0f}"


def fmt_div(v):
    # values are in [0, 1), drop the leading zero so ".83" fits in the triangle
    s = f"{v:.2f}"
    return s[1:] if s.startswith("0.") else s


# ------------------------------------------------------------------
# Print every plotted cell straight from STATS, independent of the drawing
# code, and check the claim "inner feasible iff m<=p". The claim holds for
# p<=32 and erodes for p>=64, so "VIOLATED" flags in those rows are expected.
# ------------------------------------------------------------------
print(f"{'p':>3} {'m':>3} {'m/p':>6} {'inner feas%':>12} {'base feas%':>12} {'inner pd':>9} {'base pd':>9}  claim")
n_ok = 0
for p, m in RUN_RUNGS:
    i_s, b_s = STATS[(p, m, "inner")], STATS[(p, m, "baseline")]
    claim = "m<=p: 0.93-1.0 expected" if m <= p else "m>p: 0.000 expected"
    ok = (m <= p and i_s["feas_mean"] >= 93.0) or (m > p and i_s["feas_mean"] == 0.0)
    n_ok += ok
    flag = "" if ok else "  ** BOUNDARY CLAIM VIOLATED **"
    print(f"{p:>3} {m:>3} {m/p:>6.3f} {i_s['feas_mean']:>12.3f} {b_s['feas_mean']:>12.3f} "
          f"{i_s['pd_mean']:>9.3f} {b_s['pd_mean']:>9.3f}  {claim}{flag}")
print(f"total rungs: {len(RUN_RUNGS)}  boundary claim holds for {n_ok}/{len(RUN_RUNGS)} rungs")

# ------------------------------------------------------------------
# Grid-cell drawing, shared by all figures.
# ------------------------------------------------------------------

def draw_grid_cells(ax, metric_key, cmap, norm, fmt, fontsize=5.8, equal_aspect=False):
    for p_idx, p in enumerate(P_ROWS):
        for m in M_VALUES:
            x, y = M_COL[m], p_idx
            if (p, m) in RUN_RUNGS:
                s = 0.5
                # y-axis is inverted (p=1 row at top), so corners are named
                # by screen position: smaller data y = screen top.
                screen_TL = (x - s, y - s)
                screen_TR = (x + s, y - s)
                screen_BL = (x - s, y + s)
                screen_BR = (x + s, y + s)
                inner_stat, base_stat = STATS[(p, m, "inner")], STATS[(p, m, "baseline")]
                inner_v, base_v = inner_stat[metric_key], base_stat[metric_key]
                inner_c = cmap(norm(inner_v))
                base_c = cmap(norm(base_v))
                # lower-left triangle (contains screen_BL) = Inner;
                # upper-right triangle (contains screen_TR) = Baseline;
                # divider = TL-BR.
                ax.add_patch(Polygon([screen_TL, screen_BL, screen_BR], closed=True,
                                       facecolor=inner_c, edgecolor="none", zorder=2))
                ax.add_patch(Polygon([screen_TL, screen_TR, screen_BR], closed=True,
                                       facecolor=base_c, edgecolor="none", zorder=2))
                ax.plot([screen_TL[0], screen_BR[0]], [screen_TL[1], screen_BR[1]],
                        color="0.35", linewidth=0.5, zorder=3)
                ax.add_patch(Rectangle((x - s, y - s), 1, 1, facecolor="none", edgecolor="0.35", linewidth=0.6, zorder=3))
                ax.text(x - 0.22, y + 0.22, label(p, m, inner_v, fmt),
                         ha="center", va="center", fontsize=fontsize, color=text_color(inner_c), zorder=4)
                ax.text(x + 0.22, y - 0.22, label(p, m, base_v, fmt),
                         ha="center", va="center", fontsize=fontsize, color=text_color(base_c), zorder=4)
            else:
                # cells without data stay blank, the caption explains them
                pass

    ax.set_xlim(-0.5, len(M_VALUES) - 0.5)
    ax.set_ylim(len(P_ROWS) - 0.5, -0.5)  # invert: p=1 row at top
    ax.set_xticks(range(len(M_VALUES)))
    ax.set_xticklabels([str(m) for m in M_VALUES])
    ax.set_yticks(range(len(P_ROWS)))
    ax.set_yticklabels([f"p={p}" for p in P_ROWS])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0)
    if equal_aspect:
        # square cells; anchor to the top so side-by-side panels stay aligned
        ax.set_aspect("equal", adjustable="box", anchor="N")


def draw_legend_icon(ax_leg, cmap, norm, icon_vals, cbar_label, icon_cy=0.90,
                      show_color_line=True, wrap_width=22, fontsize=7.2, show_hatch=True):
    """Split-cell icon with its caption below it, so it cannot collide with the
    colorbar. icon_cy + icon_s must stay < 1.0 or the icon top is clipped."""
    icon_cx, icon_s = 0.14, 0.075
    assert icon_cy + icon_s < 1.0, "icon top would be clipped at ax_leg's y=1 limit"
    iBL = (icon_cx - icon_s, icon_cy - icon_s)
    iBR = (icon_cx + icon_s, icon_cy - icon_s)
    iTL = (icon_cx - icon_s, icon_cy + icon_s)
    iTR = (icon_cx + icon_s, icon_cy + icon_s)
    ax_leg.add_patch(Polygon([iBL, iBR, iTL], closed=True, facecolor=cmap(norm(icon_vals[0])), edgecolor="none", zorder=2))
    ax_leg.add_patch(Polygon([iBR, iTR, iTL], closed=True, facecolor=cmap(norm(icon_vals[1])), edgecolor="none", zorder=2))
    ax_leg.plot([iTL[0], iBR[0]], [iTL[1], iBR[1]], color="0.35", linewidth=0.6, zorder=3)
    ax_leg.add_patch(Rectangle(iBL, 2 * icon_s, 2 * icon_s, facecolor="none", edgecolor="0.35", linewidth=0.6, zorder=3))

    raw_lines = ["Lower left: Inner", "Upper right: Baseline"]
    if show_color_line:
        raw_lines.append(f"Color = {cbar_label}")
    lines = []
    for rl in raw_lines:
        lines += textwrap.wrap(rl, width=wrap_width)
    text_top = icon_cy - icon_s - 0.04
    ax_leg.text(0.0, text_top, "\n".join(lines), fontsize=fontsize, ha="left", va="top")


def draw_inplace_legend(ax, cmap, norm, icon_vals, fontsize=7.8, show_hatch=False):
    """Split-cell legend drawn in the empty top-right of the panel, anchored in
    data coordinates over the m=128/256 columns (no data for p<=64)."""
    m_lo, m_hi = M_COL[128], M_COL[256]
    # clear of the p=2 row's last data cell (m=16)
    x0, x1 = m_lo - 1.08, m_hi - 0.12
    y0, y1 = -0.13, 1.67
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0,
                                  boxstyle="round,pad=0,rounding_size=0.10",
                                  facecolor="white", edgecolor="0.4",
                                  linewidth=0.6, mutation_aspect=1.0, zorder=8))
    cx = (x0 + x1) / 2

    icon_cy, icon_s = y0 + 0.30, 0.19
    # inverted y-axis: corners named by screen position, as in draw_grid_cells
    sTL = (cx - icon_s, icon_cy - icon_s)
    sTR = (cx + icon_s, icon_cy - icon_s)
    sBL = (cx - icon_s, icon_cy + icon_s)
    sBR = (cx + icon_s, icon_cy + icon_s)
    ax.add_patch(Polygon([sTL, sBL, sBR], closed=True, facecolor=cmap(norm(icon_vals[0])), edgecolor="none", zorder=10))
    ax.add_patch(Polygon([sTL, sTR, sBR], closed=True, facecolor=cmap(norm(icon_vals[1])), edgecolor="none", zorder=10))
    ax.plot([sTL[0], sBR[0]], [sTL[1], sBR[1]], color="0.35", linewidth=0.5, zorder=11)
    ax.add_patch(Rectangle(sTL, 2 * icon_s, 2 * icon_s, facecolor="none", edgecolor="0.35", linewidth=0.5, zorder=11))

    text_lines = ["Lower left:", "Inner", "Upper right:", "Baseline"]
    ax.text(cx, icon_cy + icon_s + 0.05, "\n".join(text_lines),
            ha="center", va="top", fontsize=fontsize, zorder=11, linespacing=1.35)


# ------------------------------------------------------------------
# Standalone figure builder (one grid + one colorbar + one legend).
# ------------------------------------------------------------------

def draw_phase_figure(metric_key, cmap, norm, fmt, icon_vals, cbar_label, out_base):
    # scale the figure with the grid size so the cell size stays fixed
    fig_w_in = WIDTH_CM * (len(M_VALUES) / _BASE_COLS) * CM_TO_IN
    fig_h_in = 4.6 * (len(P_ROWS) / _BASE_ROWS)

    fig = plt.figure(figsize=(fig_w_in, fig_h_in))
    gs = GridSpec(1, 3, figure=fig, width_ratios=[5.0, 0.18, 2.1], wspace=0.35,
                  left=0.08, right=0.975, top=0.86, bottom=0.14)
    ax = fig.add_subplot(gs[0, 0])
    ax_cbar = fig.add_subplot(gs[0, 1])
    ax_leg = fig.add_subplot(gs[0, 2])
    ax_leg.set_xlim(0, 1)
    ax_leg.set_ylim(0, 1)
    ax_leg.axis("off")

    draw_grid_cells(ax, metric_key, cmap, norm, fmt)
    ax.set_xlabel("m  (equality constraints)")

    sm = ScalarMappable(cmap=cmap, norm=norm)
    cbar = fig.colorbar(sm, cax=ax_cbar)
    cbar.set_label(cbar_label, fontsize=8.5)
    cbar.ax.tick_params(labelsize=7.5)

    draw_legend_icon(ax_leg, cmap, norm, icon_vals, cbar_label, icon_cy=0.88)

    fig.savefig(f"{out_base}.png", dpi=200)
    fig.savefig(f"{out_base}.pdf")
    print(f"wrote {out_base}.png and {out_base}.pdf")


draw_phase_figure(
    metric_key="feas_mean", cmap=CMAP, norm=NORM, fmt=fmt_feas,
    icon_vals=(75, 25), cbar_label="Mean Feasibility [%]", out_base="fig_phase",
)

draw_phase_figure(
    metric_key="pd_mean", cmap=CMAP_DIV, norm=NORM_DIV, fmt=fmt_div,
    icon_vals=(0.7, 0.05), cbar_label="Mean Pairwise Distance", out_base="fig_phase_div",
)

# ------------------------------------------------------------------
# Combined figure (paper figure): feasibility left, diversity right, shared
# p axis. Each panel has its own colorbar and in-panel legend.
# ------------------------------------------------------------------

COMBINED_WIDTH_CM = 19.0
# scale with grid size, as in draw_phase_figure
fig_w_in = COMBINED_WIDTH_CM * (len(M_VALUES) / _BASE_COLS) * CM_TO_IN
fig_h_in = 4.2 * (len(P_ROWS) / _BASE_ROWS)  # generous; bbox_inches='tight' crops the real footprint on save (see bottom)

fig = plt.figure(figsize=(fig_w_in, fig_h_in))
# Spacer column (index 2) between cbar_feas and ax_div, otherwise ax_div's
# background paints over the colorbar label.
gs = GridSpec(1, 5, figure=fig, width_ratios=[10.0, 0.20, 0.4, 10.0, 0.20],
              wspace=0.14, left=0.05, right=0.99, top=0.80, bottom=0.12)

ax_feas = fig.add_subplot(gs[0, 0])
ax_cbar_feas = fig.add_subplot(gs[0, 1])
# gs[0, 2] is the blank spacer
ax_div = fig.add_subplot(gs[0, 3], sharey=ax_feas)
ax_cbar_div = fig.add_subplot(gs[0, 4])

draw_grid_cells(ax_feas, "feas_mean", CMAP, NORM, fmt_feas, fontsize=6.5, equal_aspect=True)
draw_grid_cells(ax_div, "pd_mean", CMAP_DIV, NORM_DIV, fmt_div, fontsize=6.5, equal_aspect=True)
plt.setp(ax_div.get_yticklabels(), visible=False)  # shared p-axis: right panel keeps the gridline rows but no row labels
ax_feas.tick_params(axis="x", labelsize=8.5)
ax_div.tick_params(axis="x", labelsize=8.5)

# In-panel legend in the empty top-right corner of each panel.
draw_inplace_legend(ax_feas, CMAP, NORM, (75, 25))
draw_inplace_legend(ax_div, CMAP_DIV, NORM_DIV, (0.7, 0.05))

fig.canvas.draw()  # finalize equal-aspect axes positions before reading/using them below
feas_box, div_box = ax_feas.get_position(), ax_div.get_position()

# Match each colorbar to its equal-aspect panel height, minus the height of
# its title, so the title top-aligns with the panel.
_title_frac = 0.52 / fig_h_in  # ~3 lines @ 8pt + pad, in figure fraction
cf_box = ax_cbar_feas.get_position()
ax_cbar_feas.set_position([cf_box.x0, feas_box.y0, cf_box.width, feas_box.height - _title_frac])
cd_box = ax_cbar_div.get_position()
ax_cbar_div.set_position([cd_box.x0, div_box.y0, cd_box.width, div_box.height - _title_frac])

# x label under each panel
y_label = feas_box.y0 - 0.05
for _box in (feas_box, div_box):
    fig.text((_box.x0 + _box.x1) / 2, y_label, "m  (equality constraints)",
              ha="center", va="top", fontsize=10)

# Colorbar labels as a horizontal title above the bar. A rotated label does
# not fit the short colorbars.
sm_feas = ScalarMappable(cmap=CMAP, norm=NORM)
cbar_feas = fig.colorbar(sm_feas, cax=ax_cbar_feas)
cbar_feas.ax.set_title("Mean\nFeasibility", fontsize=8, pad=6)
cbar_feas.ax.tick_params(labelsize=8)
cbar_feas.ax.yaxis.set_major_formatter(lambda x, _pos: f"{x:.0f}%")

sm_div = ScalarMappable(cmap=CMAP_DIV, norm=NORM_DIV)
cbar_div = fig.colorbar(sm_div, cax=ax_cbar_div)
cbar_div.ax.set_title("Mean\nPairwise\nDistance", fontsize=8, pad=6)
cbar_div.ax.tick_params(labelsize=8)

# bbox_inches='tight' crops the empty space left by the fig_h_in estimate
fig.savefig("fig_phase_combined.png", dpi=200, bbox_inches="tight", pad_inches=0.04)
fig.savefig("fig_phase_combined.pdf", bbox_inches="tight", pad_inches=0.04)
print("wrote fig_phase_combined.png and fig_phase_combined.pdf")

# ------------------------------------------------------------------
# LaTeX table: all trained rungs, grouped by p then m.
# ------------------------------------------------------------------


def fmt_pct(mean, std):
    return f"${mean:.1f} \\pm {std:.1f}$\\%"


def fmt_dist(mean, std):
    return f"${mean:.3f} \\pm {std:.3f}$"


rows_by_p = defaultdict(list)
for p, m in RUN_RUNGS:
    rows_by_p[p].append(m)
for p in rows_by_p:
    rows_by_p[p].sort()

tex_lines = []
tex_lines.append(r"% Generated by plot_phase.py.")
tex_lines.append(r"% Requires \usepackage{booktabs} in the preamble.")
tex_lines.append(r"\begin{table}[t]")
tex_lines.append(r"\centering")
tex_lines.append(
    rf"\caption{{Log-doubling coupling-ratio ladder ($p, m \in \{{1,2,4,\dots,256\}}$, "
    rf"9 rows $\times$ 9 columns; {len(INFEASIBLE)} cells are certified infeasible "
    r"and excluded here -- see Fig.~\ref{fig:phase}/\ref{fig:phase-div} for which), "
    rf"all {len(RUN_RUNGS)} certified-feasible, trained rungs, 10 seeds each (mean "
    r"$\pm$ one standard deviation), single problem regime "
    r"($y_\mathrm{dim}{=}64$, $s_\mathrm{hidden}{=}128$). The boundary $m \le p$ is "
    r"necessary and sufficient for the inner optimizer's feasibility only at "
    r"$p \le 32$ (0.93--1.0 for $m \le p$, effectively 0.000 for $m>p$); at "
    r"$p \ge 64$ this erodes -- inner feasibility declines gradually into the "
    r"42--88\% range as $p,m$ grow into the hundreds, including some $m \le p$ "
    r"rungs (e.g.\ $p{=}256,m{=}256$: 42.1\%). Feasibility evaluated at 2\% of "
    r"the $\phi$ range. $p{=}1,m{=}32$ (marked $\dagger$) uses a redrawn "
    r"problem instance (problem-seed 1). Certified-infeasible rungs are "
    r"shown hatched in Fig.~\ref{fig:phase}/\ref{fig:phase-div}.}"
)
tex_lines.append(r"\label{tab:scaling}")
tex_lines.append(r"\begin{tabular}{cc c cc cc}")
tex_lines.append(r"\toprule")
tex_lines.append(r" & & & \multicolumn{2}{c}{Inner optimizer} & \multicolumn{2}{c}{Single optimizer} \\")
tex_lines.append(r"\cmidrule(lr){4-5} \cmidrule(lr){6-7}")
tex_lines.append(r"$p$ & $m$ & $m/p$ & Feasibility & Pairwise dist. & Feasibility & Pairwise dist. \\")
tex_lines.append(r"\midrule")

for gi, p in enumerate(P_ROWS):
    ms = rows_by_p.get(p, [])
    if not ms:
        continue
    if gi > 0:
        tex_lines.append(r"\addlinespace")
    for i, m in enumerate(ms):
        i_stat, b_stat = STATS[(p, m, "inner")], STATS[(p, m, "baseline")]
        ratio = m / p
        m_cell = f"{m}"
        if (p, m) in REDRAWN_INSTANCE:
            m_cell += r"$^{\dagger}$"
        p_cell = f"{p}" if i == 0 else ""
        tex_lines.append(
            f"{p_cell} & {m_cell} & {ratio:.3g} & "
            f"{fmt_pct(i_stat['feas_mean'], i_stat['feas_std'])} & {fmt_dist(i_stat['pd_mean'], i_stat['pd_std'])} & "
            f"{fmt_pct(b_stat['feas_mean'], b_stat['feas_std'])} & {fmt_dist(b_stat['pd_mean'], b_stat['pd_std'])} \\\\"
        )
tex_lines.append(r"\bottomrule")
tex_lines.append(r"\end{tabular}")
tex_lines.append(r"")
tex_lines.append(r"\vspace{2pt}")
tex_lines.append(
    r"{\footnotesize $^{\dagger}$this rung uses a redrawn problem instance (problem-seed 1) "
    r"instead of the default (problem-seed 0).}"
)
tex_lines.append(r"\end{table}")

with open("tab_scaling.tex", "w") as f:
    f.write("\n".join(tex_lines) + "\n")
print("wrote tab_scaling.tex")

# ------------------------------------------------------------------
# Rough PNG preview of the table.
# ------------------------------------------------------------------

col_labels = ["p", "m", "m/p", "Inner feas [%]", "Inner dist.", "Base feas [%]", "Base dist."]
table_rows = []
for p in P_ROWS:
    ms = rows_by_p.get(p, [])
    for i, m in enumerate(ms):
        i_stat, b_stat = STATS[(p, m, "inner")], STATS[(p, m, "baseline")]
        m_cell = f"{m}" + (DAGGER if (p, m) in REDRAWN_INSTANCE else "")
        table_rows.append([
            f"{p}" if i == 0 else "", m_cell, f"{m/p:.3g}",
            f"{i_stat['feas_mean']:.1f}±{i_stat['feas_std']:.1f}",
            f"{i_stat['pd_mean']:.3f}±{i_stat['pd_std']:.3f}",
            f"{b_stat['feas_mean']:.1f}±{b_stat['feas_std']:.1f}",
            f"{b_stat['pd_mean']:.3f}±{b_stat['pd_std']:.3f}",
        ])

fig2, ax2 = plt.subplots(figsize=(7.0, 0.32 * (len(table_rows) + 2)))
ax2.axis("off")
tbl = ax2.table(cellText=table_rows, colLabels=col_labels, loc="center", cellLoc="center")
tbl.auto_set_font_size(False)
tbl.set_fontsize(8)
tbl.scale(1, 1.35)
for (r, c), cell in tbl.get_celld().items():
    cell.set_edgecolor("0.75")
    cell.set_linewidth(0.5)
    if r == 0:
        cell.set_text_props(fontweight="bold")
        cell.set_facecolor("0.92")
fig2.suptitle("tab_scaling.tex preview (rough matplotlib render -- see .tex for the real artifact)",
              fontsize=8, y=0.995)
fig2.tight_layout()
fig2.savefig("tab_scaling_preview.png", dpi=200, bbox_inches="tight")
print("wrote tab_scaling_preview.png")
