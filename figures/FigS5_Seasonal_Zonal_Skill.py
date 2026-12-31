# =============================================================================
# FigS5_Seasonal_Zonal_Skill.py — Fig. S5 of the paper: when and where FDII_C forecasts are skilful
# =============================================================================
# Seasonal and zonal stratification of the per-init pattern correlation of S2S FDII_C with
# ERA5-Land FDII_C (Fig00 pooled.npz, validation inits >= 2018). Each init/lead sample is
# assigned to the season of its verifying window (init + 5*lead days, meteorological seasons).
# Row (a-d): mean S2S r per zone x lead for DJF / MAM / JJA / SON; numbers = r;
#            hatching = S2S not better than persistence (mean r_S2S - r_Pers <= 0).
# (e) global mean S2S r and gain over persistence by season at leads P1-P4.
# =============================================================================
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
sys.path.insert(0, os.path.dirname(os.path.abspath(globals().get(
    "__file__", os.path.join(os.getcwd(), "_")))))
import fig_common as F  # noqa: E402

# ---- publication-size overrides (AGU full width, 190 mm) ----
PUB_SCALE = 0.4400
PUB_OUT_DIR = os.environ.get("S2S_FD_FIG_OUT", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(globals().get("__file__", os.path.join(os.getcwd(), "_"))))), "figures_out"))
PUB_DPI = 600
def _pf(v):
    return max(6.0, round(v * PUB_SCALE * 2) / 2)
def _map_axes(fig, spec, title=None, label=None, extent=None, _orig=F.map_axes):
    ax = _orig(fig, spec, None, None, extent)
    ax.coastlines("110m", lw=0.25, color="#333333"); ax.spines["geo"].set_linewidth(0.4)
    if title:
        ax.set_title(title, fontsize=_pf(12), fontweight="bold", pad=3)
    if label:
        ax.text(0.0, 1.04, label, transform=ax.transAxes, fontsize=_pf(14), fontweight="bold", va="bottom")
    return ax
def _hcbar(fig, mappable, ax, label, extend="both", ticks=None, pad=0.04, frac=0.05, _orig=F.hcbar):
    cb = _orig(fig, mappable, ax, label, extend, ticks, pad, frac)
    cb.set_label(label, fontsize=_pf(11)); cb.ax.tick_params(labelsize=_pf(9), width=0.5, length=2)
    cb.outline.set_linewidth(0.5)
    return cb
def _panel_label(ax, s, x=-0.10, y=1.06):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=_pf(15), fontweight="bold", va="bottom")
def _style(base=12, _orig=F.style):
    import matplotlib as mpl
    _orig(max(7, round(base * PUB_SCALE)))
    mpl.rcParams.update({"lines.linewidth": 1.0, "lines.markersize": 3.5, "axes.linewidth": 0.6,
                         "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                         "xtick.major.size": 2.5, "ytick.major.size": 2.5, "patch.linewidth": 0.5,
                         "hatch.linewidth": 0.4})
def _save(fig, name):
    import pub_style
    pub_style.harmonize(fig)                 # bold titles, one panel-letter style (as main figures)
    os.makedirs(PUB_OUT_DIR, exist_ok=True)
    p = os.path.join(PUB_OUT_DIR, OUT_NAME)
    fig.savefig(p, dpi=PUB_DPI, bbox_inches="tight")
    print(f"Saved {p}")
F.map_axes, F.hcbar, F.panel_label, F.style, F.save = _map_axes, _hcbar, _panel_label, _style, _save
# ---------------------------------------------------------------------------

# =========================================================
# CONFIG
# =========================================================
OUT_NAME = "FigS5_Seasonal_Zonal_Skill.png"
SEASONS = {"DJF": (12, 1, 2), "MAM": (3, 4, 5), "JJA": (6, 7, 8), "SON": (9, 10, 11)}
SEASON_COLOR = {"DJF": "#0072B2", "MAM": "#009E73", "JJA": "#D55E00", "SON": "#CC79A7"}
ZONES_SHOWN = ["Tropical", "Subtropical", "Temperate", "Cold", "Global"]
VAR, PERS = "C", "Pers"
LINE_LEADS = (1, 2, 3, 4)
CMAP, VMIN, VMAX = "viridis", 0.0, 0.8
MIN_SAMPLES = 60                   # zone/season/lead cells with fewer valid inits are left blank
FIGSIZE = (7.48, 4.62)  # 190 mm wide (publication)


def main():
    F.style(12)
    P = F.load_prepared("pooled.npz")
    vars_, zones = list(P["vars"]), list(P["zones"])
    r = P["r"]                                                    # (var, zone, lead, init)
    leads = P["leads"]
    inits = pd.to_datetime(P["inits"].astype(str))
    vmonth = np.stack([(inits + pd.Timedelta(days=5 * int(L))).month for L in leads])   # (lead, init)
    vi, pi = vars_.index(VAR), vars_.index(PERS)

    mean = {}
    for s, months in SEASONS.items():
        sel = np.isin(vmonth, months)                                 # (lead, init)
        for z in ZONES_SHOWN:
            zi = zones.index(z)
            for li in range(len(leads)):
                a = r[vi, zi, li, sel[li]]; p = r[pi, zi, li, sel[li]]
                n = int(np.isfinite(a).sum())
                mean[(s, z, li)] = ((np.nanmean(a), np.nanmean(a - p), n) if n >= MIN_SAMPLES else (np.nan, np.nan, n))

    fig = plt.figure(figsize=FIGSIZE)
    gs = GridSpec(2, 4, figure=fig, height_ratios=[1, 0.9], hspace=0.40, wspace=0.12)
    gs2 = gs[1, :].subgridspec(1, 2, wspace=0.28)
    for j, s in enumerate(SEASONS):
        ax = fig.add_subplot(gs[0, j])
        M = np.array([[mean[(s, z, li)][0] for li in range(len(leads))] for z in ZONES_SHOWN])
        G = np.array([[mean[(s, z, li)][1] for li in range(len(leads))] for z in ZONES_SHOWN])
        im = ax.imshow(M, cmap=CMAP, vmin=VMIN, vmax=VMAX, aspect="auto")
        for yi in range(M.shape[0]):
            for xi in range(M.shape[1]):
                if np.isfinite(M[yi, xi]):
                    ax.text(xi, yi, f"{M[yi, xi]:.2f}".replace("0.", ".", 1), ha="center", va="center", fontsize=4.5,
                            color="white" if M[yi, xi] < 0.45 else "black")
                if np.isfinite(G[yi, xi]) and not (G[yi, xi] > 0):
                    ax.add_patch(plt.Rectangle((xi - 0.5, yi - 0.5), 1, 1, fill=False, hatch="///",
                                               edgecolor="#d9d9d9", lw=0.4))
        ax.set_xticks(range(len(leads))); ax.set_xticklabels([f"P{L}" for L in leads], fontsize=6)
        ax.set_yticks(range(len(ZONES_SHOWN)))
        ax.set_yticklabels(ZONES_SHOWN if j == 0 else [], fontsize=6)
        ax.set_title(s, fontweight="bold")
        for sp in ax.spines.values():
            sp.set_visible(False)
        F.panel_label(ax, f"({'abcd'[j]})", x=-0.32 if j == 0 else -0.04, y=1.09)
    cax = fig.add_axes([0.92, 0.56, 0.012, 0.30])
    cb = fig.colorbar(im, cax=cax); cb.set_label("Mean pattern r, S2S FDII_C\n(hatched: no gain over persistence)", fontsize=6)

    ax = fig.add_subplot(gs2[0, 0])
    axg = fig.add_subplot(gs2[0, 1])
    for s in SEASONS:
        ax.plot(leads, [mean[(s, "Global", li)][0] for li in range(len(leads))], color=SEASON_COLOR[s],
                marker="o", lw=1.32, label=s)
        axg.plot(leads, [mean[(s, "Global", li)][1] for li in range(len(leads))], color=SEASON_COLOR[s],
                 marker="o", lw=1.32, label=s)
    for a, t, yl in ((ax, "Global: S2S pattern r by season", "Mean pattern r"),
                     (axg, "Global: gain over persistence by season", "Gain over persistence (Δr)")):
        a.axhline(0, color="k", lw=0.4); a.set_xticks(leads); a.set_xticklabels([f"P{L}" for L in leads])
        a.set_xlabel("Lead (pentads)"); a.set_ylabel(yl); a.set_title(t, fontweight="bold")
        a.grid(True, ls=":", alpha=0.5); a.legend(frameon=False, ncol=2, loc="upper right")
    F.panel_label(ax, "(e)", x=-0.12); F.panel_label(axg, "(f)", x=-0.12)
    F.save(fig, OUT_NAME)

    print("Global mean pattern r (gain) by season:")
    for s in SEASONS:
        print(f"  {s}: " + "  ".join(f"P{L} {mean[(s, 'Global', L - 1)][0]:.3f} ({mean[(s, 'Global', L - 1)][1]:+.3f})"
                                     for L in LINE_LEADS) + f"  n={mean[(s, 'Global', 0)][2]}")
    for z in ZONES_SHOWN[:-1]:
        best = max(SEASONS, key=lambda s: mean[(s, z, 1)][0])
        worst = min(SEASONS, key=lambda s: mean[(s, z, 1)][0])
        print(f"  {z}: P2 best {best} {mean[(best, z, 1)][0]:.3f}, worst {worst} {mean[(worst, z, 1)][0]:.3f}")


if __name__ == "__main__":
    main()
