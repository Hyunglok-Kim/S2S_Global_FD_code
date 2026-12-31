# =============================================================================
# Fig05_Event_Verification.py — Fig. 5 of the paper: event verification, S2S vs persistence
# =============================================================================
# Publication-size version of Figure_12 (AGU full width, 190 mm). Event: FDII_C > 0,
# validation 2018-2025, 09 outputs (scores_events.csv, scores_alt_definition.csv).
#  (a) ETS  (b) SEDI (95% CI)  (c) POD (solid) and FAR (dashed)
#  (d) Brier skill vs persistence (95% CI)  (e) Brier skill vs climatology (95% CI)
#  (f) alternative definition (SM from >= p40 to <= p20 within 4 pentads): ETS (solid), SEDI (dashed)
# ETS_strat (random hits from each cell's own base rate) differs from ETS by < 0.01; it is
# printed, not plotted.
# =============================================================================
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
sys.path.insert(0, os.path.dirname(os.path.abspath(globals().get(
    "__file__", os.path.join(os.getcwd(), "_")))))
import fig_common as F  # noqa: E402
import pub_style as PS  # noqa: E402  (bold titles, one panel-letter style)

# =========================================================
# CONFIG
# =========================================================
OUT_DIR = os.environ.get("S2S_FD_FIG_OUT", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(globals().get("__file__", os.path.join(os.getcwd(), "_"))))), "figures_out"))
OUT_NAME = "Fig05_Event_Verification.png"
EXPERIMENT = "noGW"
FC_COLOR, PERS_COLOR = "#252525", "#969696"
FIG_W_MM, FIG_H_MM = 190, 112
FONT = 8
LW, MS = 1.4, 3.5
RC = {"font.family": "DejaVu Sans", "font.size": FONT, "axes.titlesize": FONT + 1, "axes.labelsize": FONT,
      "xtick.labelsize": FONT - 1, "ytick.labelsize": FONT - 1, "legend.fontsize": FONT - 1,
      "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
      "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.spines.top": False, "axes.spines.right": False}
DPI = 600


def band(ax, L, lo, hi, col):
    if lo is not None and np.isfinite(lo).any():
        ax.fill_between(L, lo, hi, color=col, alpha=0.2, lw=0)


def main():
    plt.rcParams.update(RC)
    vd = F.verification_dir()
    e = pd.read_csv(os.path.join(vd, "scores_events.csv"))
    f, p = e[e.experiment == EXPERIMENT].set_index("lead"), e[e.experiment == "Persistence"].set_index("lead")
    alt = pd.read_csv(os.path.join(vd, "scores_alt_definition.csv"))
    af, ap = alt[alt.forecast == "S2S"].set_index("lead"), alt[alt.forecast == "Persistence"].set_index("lead")
    L = f.index.values
    get = lambda d, k: d[k].values if k in d else np.full(len(d), np.nan)
    kf = dict(color=FC_COLOR, marker="o", ms=MS, lw=LW)
    kp = dict(color=PERS_COLOR, marker="v", ms=MS, lw=LW)

    fig, axs = plt.subplots(2, 3, figsize=(FIG_W_MM / 25.4, FIG_H_MM / 25.4))
    axs = axs.ravel()

    ax = axs[0]
    ax.plot(L, f.ETS, **kf); ax.plot(L, p.ETS, **kp)
    ax.set_ylabel("ETS"); ax.set_title("Equitable threat score")

    ax = axs[1]
    band(ax, L, get(f, "SEDI_lo"), get(f, "SEDI_hi"), FC_COLOR); band(ax, L, get(p, "SEDI_lo"), get(p, "SEDI_hi"), PERS_COLOR)
    ax.plot(L, f.SEDI, **kf); ax.plot(L, p.SEDI, **kp)
    ax.set_ylabel("SEDI"); ax.set_title("Extremal dependence (SEDI)")

    ax = axs[2]
    ax.plot(L, f.POD, **kf); ax.plot(L, p.POD, **kp)
    ax.plot(L, f.FAR, **{**kf, "ls": "--"}); ax.plot(L, p.FAR, **{**kp, "ls": "--"})
    ax.set_ylim(0, 1); ax.set_ylabel("Rate"); ax.set_title("Detection and false alarms")
    ax.legend(handles=[Line2D([], [], color="0.3", lw=LW, label="POD"),
                       Line2D([], [], color="0.3", lw=LW, ls="--", label="FAR")],
              loc="center right", frameon=False)

    ax = axs[3]
    band(ax, L, get(f, "BSS_pers_lo"), get(f, "BSS_pers_hi"), FC_COLOR)
    ax.plot(L, f.BSS_pers, **kf)
    ax.set_ylabel("BSS"); ax.set_title("Brier skill vs persistence")

    ax = axs[4]
    band(ax, L, get(f, "BSS_clim_lo"), get(f, "BSS_clim_hi"), FC_COLOR)
    ax.plot(L, f.BSS_clim, **kf); ax.plot(L, p.BSS_clim, **kp)
    ax.set_ylabel("BSS"); ax.set_title("Brier skill vs climatology")

    ax = axs[5]
    ax.plot(L, af.ETS, **kf); ax.plot(L, ap.ETS, **kp)
    band(ax, L, get(af, "SEDI_lo"), get(af, "SEDI_hi"), FC_COLOR)
    ax.plot(L, af.SEDI, **{**kf, "ls": "--"}); ax.plot(L, ap.SEDI, **{**kp, "ls": "--"})
    ax.set_ylabel("Score"); ax.set_title("Alternative FD definition")
    ax.legend(handles=[Line2D([], [], color="0.3", lw=LW, label="ETS"),
                       Line2D([], [], color="0.3", lw=LW, ls="--", label="SEDI")],
              loc="upper right", frameon=False)

    for i, ax in enumerate(axs):
        ax.set_xticks(L); ax.axhline(0, color="k", lw=0.5)
        ax.grid(True, ls=":", lw=0.4, alpha=0.6)
        if i >= 3:
            ax.set_xlabel("Lead (pentads)")
        ax.text(-0.17, 1.04, f"({'abcdef'[i]})", transform=ax.transAxes, fontsize=FONT + 1, fontweight="bold")
    fig.legend(handles=[Line2D([], [], label="S2S forecast", **kf), Line2D([], [], label="Persistence", **kp)],
               loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.02), fontsize=FONT)
    fig.tight_layout(rect=(0, 0, 1, 0.96), h_pad=1.0, w_pad=1.2)
    os.makedirs(OUT_DIR, exist_ok=True)
    out = os.path.join(OUT_DIR, OUT_NAME)
    PS.harmonize(fig)
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    print(f"Saved {out}")
    print(f"ETS P1/P4: S2S {f.ETS.iloc[0]:.3f}/{f.ETS.iloc[3]:.3f}, persistence {p.ETS.iloc[0]:.3f}/{p.ETS.iloc[3]:.3f}; "
          f"max |ETS - ETS_strat| S2S {np.max(np.abs(f.ETS - f.ETS_strat)):.3f}, pers {np.max(np.abs(p.ETS - p.ETS_strat)):.3f}")


if __name__ == "__main__":
    main()
