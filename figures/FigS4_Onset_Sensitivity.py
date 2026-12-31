# =============================================================================
# FigS4_Onset_Sensitivity.py — Fig. S4 of the paper: onset-gate sensitivity
# =============================================================================
# Same pipeline with the onset
# gate at the 80th, 90th (main) and 95th percentile of the 4-pentad drying change
# (steps 06, 08, 09 re-run into <OUT_ROOT>_on80 / <OUT_ROOT>_on95).
#  (a) land-mean r of S2S FDII_C (95% CI) and persistence (dashed)
#  (b) gain over persistence Δr (95% CI)
#  (c) % of cells significantly better than persistence (BH-FDR)
#  (d) ETS of the event FDII_C > 0, forecast (solid) and persistence (dashed)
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
PUB_SCALE = 0.5754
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
OUT_NAME = "FigS4_Onset_Sensitivity.png"
RUNS = {"80th percentile": F.OUT_ROOT + "_on80", "90th percentile (main)": F.OUT_ROOT, "95th percentile": F.OUT_ROOT + "_on95"}
RUN_COLOR = {"80th percentile": "#4393c3", "90th percentile (main)": "#252525", "95th percentile": "#d6604d"}
RUN_MARK = {"80th percentile": "o", "90th percentile (main)": "P", "95th percentile": "s"}
EXPERIMENT = "noGW"
FIGSIZE = (7.48, 5.18)  # 190 mm wide (publication)


def load(root):
    vd = os.path.join(root, "9_Verification")
    c = pd.read_csv(os.path.join(vd, "scores_continuous.csv"))
    e = pd.read_csv(os.path.join(vd, "scores_events.csv"))
    return (c[c.experiment == EXPERIMENT].set_index("lead"), e[e.experiment == EXPERIMENT].set_index("lead"),
            e[e.experiment == "Persistence"].set_index("lead"))


def main():
    F.style(12)
    fig, axs = plt.subplots(2, 2, figsize=FIGSIZE)
    axs = axs.ravel()
    for name, root in RUNS.items():
        c, ef, ep = load(root)
        col, mk, L = RUN_COLOR[name], RUN_MARK[name], c.index.values
        lab = f"{name}, event rate {100 * ef.base_rate.iloc[0]:.1f}%"
        axs[0].fill_between(L, c.r_lo, c.r_hi, color=col, alpha=0.15, lw=0.4)
        axs[0].plot(L, c.r_land, color=col, marker=mk, lw=1.32, label=lab)
        axs[0].plot(L, c.r_persistence, color=col, ls="--", lw=0.84)
        axs[1].fill_between(L, c.delta_lo, c.delta_hi, color=col, alpha=0.15, lw=0.4)
        axs[1].plot(L, c.delta_vs_persistence, color=col, marker=mk, lw=1.32)
        axs[2].plot(L, 100 * c.frac_cells_sig_better_FDR, color=col, marker=mk, lw=1.32)
        axs[3].plot(L, ef.ETS, color=col, marker=mk, lw=1.32)
        axs[3].plot(L, ep.ETS, color=col, ls="--", lw=0.84)
        print(f"{name}: r P1 {c.r_land.iloc[0]:.3f} P4 {c.r_land.iloc[3]:.3f}; gain P1 {c.delta_vs_persistence.iloc[0]:+.3f} "
              f"P4 {c.delta_vs_persistence.iloc[3]:+.3f}; FDR P1 {100 * c.frac_cells_sig_better_FDR.iloc[0]:.0f}%")
    titles = ["Forecast skill (dashed: persistence)", "Gain over persistence", "Cells significantly better (FDR)",
              "Event skill FDII_C > 0 (dashed: persistence)"]
    ylabs = ["Land-mean r", "Δr (forecast − persistence)", "% of evaluated cells", "ETS"]
    for i, ax in enumerate(axs):
        ax.set_title(titles[i], fontweight="bold")
        ax.set_ylabel(ylabs[i]); ax.set_xlabel("Lead (pentads)"); ax.set_xticks(range(1, 10))
        ax.grid(True, ls=":", alpha=0.5)
        F.panel_label(ax, f"({'abcd'[i]})", x=-0.14)
    axs[1].axhline(0, color="k", lw=0.48, ls="--")
    axs[0].legend(loc="upper right", fontsize=6)
    fig.tight_layout()
    F.save(fig, OUT_NAME)


if __name__ == "__main__":
    main()
