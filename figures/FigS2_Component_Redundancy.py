# =============================================================================
# FigS2_Component_Redundancy.py — Fig. S2 of the paper: component redundancy
# =============================================================================
# Inter-component temporal correlation of the component FDII, land mean,
#      ERA5-Land (solid) and S2S (dashed), by lead (08 weights_v2_redundancy.csv)
# =============================================================================
import os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
OUT_NAME = "FigS2_Component_Redundancy.png"
PAIR_COLOR = {"SM-TP": "#332288", "SM-ET": "#882255", "SM-VPD": "#999933",
              "TP-ET": "#88CCEE", "TP-VPD": "#661100", "ET-VPD": "#555555"}
WEIGHTED = {"noGW_weighted": ("no GW", "noGW"), "GWaurora_weighted": ("GW Aurora", "GWaurora")}
FIGSIZE = (4.72, 2.83)  # 120 mm wide (single panel)


def label(pair):
    return "–".join(F.COMP_SHORT[c] for c in pair.split("-"))


def main():
    F.style(12)
    red = pd.read_csv(os.path.join(F.WEIGHTS_DIR, "weights_v2_redundancy.csv"))
    stab = pd.read_csv(os.path.join(F.WEIGHTS_DIR, "weights_v2_stability.csv"))
    sc = pd.read_csv(os.path.join(F.verification_dir(), "scores_continuous.csv"))

    fig, ax = plt.subplots(1, 1, figsize=FIGSIZE)
    for pair, col in PAIR_COLOR.items():
        for who, ls in (("ERA", "-"), ("S2S", "--")):
            d = red[(red.pair == pair) & (red.who == who)].sort_values("lead")
            if len(d):
                ax.plot(d.lead, d.r_land, color=col, ls=ls, lw=1.2, marker="o" if who == "ERA" else None,
                        label=label(pair) if who == "ERA" else None)
    ax.axhline(0, color="k", lw=0.4)
    ax.set_xticks(range(1, 10)); ax.set_xlabel("Lead (pentads)"); ax.set_ylabel("Inter-component r (land mean)")
    ax.set_title("Correlation between FDII components (solid: ERA5-Land, dashed: S2S)", fontweight="bold")
    ax.set_ylim(0, 0.17); ax.legend(ncol=3, fontsize=6, loc="upper center", frameon=False); ax.grid(True, ls=":", alpha=0.5)

    fig.tight_layout()
    F.save(fig, OUT_NAME)
    print("max |r| between components (ERA, any lead):", round(red[red.who == "ERA"].r_land.abs().max(), 3))


if __name__ == "__main__":
    main()
