# =============================================================================
# FigS9_GW_Experiments.py — Fig. S9 of the paper: groundwater controlled experiments
# =============================================================================
# One identical reference (no GW) for
# every experiment; GW parameters calibrated on 2016 to Nov 2017 (07), verified 2018-2025.
#  (a) Δr of each experiment vs noGW by lead (09 scores_continuous.csv)
#  (b-d) calibration surface: gain of the lead-mean objective over noGW for every
#        (alpha, w_SD), per GW source (07 sa_gw_v2_surface.csv); star = best set;
#        title gives the best gain with its paired bootstrap 95% interval
# =============================================================================
import os, sys, json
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
PUB_SCALE = 0.4675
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
OUT_NAME = "FigS9_GW_Experiments.png"
EXPS = {"GWpersistence": ("GW persistence", "#0072B2"), "GWdamped": ("GW damped persistence", "#56B4E9"),
        "GWaurora": ("GW Aurora forecast", "#6A3D9A")}
SOURCES = {"aurora": "Aurora forecast", "persistence": "GW persistence", "damped": "GW damped persistence"}
GAIN_SCALE = 1e3                   # surface colours in units of 10^-3 r
GAIN_LIM = 1.0                     # colour limit (x 10^-3)
FIGSIZE = (7.48, 4.41)  # 190 mm wide (publication)


def main():
    F.style(12)
    vd = F.verification_dir()
    sc = pd.read_csv(os.path.join(vd, "scores_continuous.csv"))
    base = sc[sc.experiment == "noGW"].set_index("lead")
    surf = pd.read_csv(os.path.join(F.SA_GW_DIR, "sa_gw_v2_surface.csv"))
    best = json.load(open(os.path.join(F.SA_GW_DIR, "sa_gw_v2_best.json")))["best"]

    fig = plt.figure(figsize=FIGSIZE)
    gs = GridSpec(2, 3, figure=fig, height_ratios=[1, 1], hspace=0.75, wspace=0.12)
    ax = fig.add_subplot(gs[0, :])
    for k, (lab, col) in EXPS.items():
        d = sc[sc.experiment == k].set_index("lead")
        dr = d.r_land - base.r_land
        ax.plot(dr.index, dr.values, color=col, marker="o", lw=1.2, label=lab)
        print(f"{k:18s} Δr vs noGW: min {dr.min():+.4f} max {dr.max():+.4f}")
    ax.axhline(0, color="k", lw=0.48, ls="--")
    ax.set_xticks(range(1, 10)); ax.set_xlabel("Lead (pentads)")
    ax.set_ylabel("Δr (experiment − no GW)")
    ax.set_ylim(-0.01, 0.01)
    ax.set_title("Controlled GW experiments, validation 2018–2025", fontweight="bold")
    ax.grid(True, ls=":", alpha=0.5); ax.legend(ncol=3, fontsize=6, loc="upper right")
    ax.text(0.01, 0.04, "GW persistence and damped persistence: calibration selects α = 0 (identical to no GW)",
            transform=ax.transAxes, fontsize=6, color="0.3")
    F.panel_label(ax, "(a)", x=-0.05)

    for j, (src, lab) in enumerate(SOURCES.items()):
        ax = fig.add_subplot(gs[1, j])
        s = surf[surf.source == src]
        r0 = s[(s.alpha == 0)].r_land.iloc[0]
        piv = s.pivot_table(index="wsd", columns="alpha", values="r_land") - r0
        im = ax.pcolormesh(piv.columns, piv.index, GAIN_SCALE * piv.values, cmap="RdBu_r",
                           vmin=-GAIN_LIM, vmax=GAIN_LIM, shading="nearest")
        b = best[src]
        ax.plot(b["alpha"], b["wsd"], marker="*", ms=9.6, color="gold", mec="k")
        ax.set_xlabel("α (GW modulation strength)"); ax.set_ylabel("w (deficit vs trend)" if j == 0 else "")
        ax.set_yticklabels([]) if j else None
        ax.set_title(f"({'bcd'[j]}) {lab}\nbest gain {GAIN_SCALE * b['gain_over_noGW']:+.2f} "
                     f"[{GAIN_SCALE * b['gain_lo']:+.2f}, {GAIN_SCALE * b['gain_hi']:+.2f}]",
                     fontsize=6, fontweight="bold")
        pass
    cax = fig.add_axes([0.92, 0.11, 0.012, 0.33])
    cb = fig.colorbar(im, cax=cax, extend="both"); cb.set_label("Gain over no GW (×10⁻³ r)\ncalibration 2016–2017")
    F.save(fig, OUT_NAME)


if __name__ == "__main__":
    main()
