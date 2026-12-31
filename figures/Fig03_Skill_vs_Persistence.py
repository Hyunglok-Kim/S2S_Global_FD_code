# =============================================================================
# Fig03_Skill_vs_Persistence.py — Fig. 3 of the paper: S2S vs persistence by lead
# =============================================================================
# Publication size (AGU full width, 190 mm). All numbers from 09_Verification (validation
# inits >= 2018, fixed cell set, moving-block bootstrap, BH-FDR):
#  (a) land-mean r of S2S FDII_C (95% CI), of persistence (ERA5-Land FDII_C at P0) and the
#      gain Δr = r(S2S) − r(persistence) with 95% CI (former a + b, same axis: all are r)
#  (b) the four components: S2S r (solid, 95% CI) and persistence r (dashed)   (former d)
#  (c) map: number of leads P1–P9 with an FDR-significant gain over persistence (BH-FDR,
#      q = 0.10; 09 maps_skill.nc), with the share of evaluated cells per lead beside it
#      (former c bars, from scores_continuous.csv)
# =============================================================================
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import xarray as xr
from matplotlib.gridspec import GridSpec
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.lines import Line2D
sys.path.insert(0, os.path.dirname(os.path.abspath(globals().get(
    "__file__", os.path.join(os.getcwd(), "_")))))
import fig_common as F  # noqa: E402
import pub_style as PS  # noqa: E402  (bold titles, one panel-letter style)

# =========================================================
# CONFIG
# =========================================================
OUT_DIR = os.environ.get("S2S_FD_FIG_OUT", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(globals().get("__file__", os.path.join(os.getcwd(), "_"))))), "figures_out"))
OUT_NAME = "Fig03_Skill_vs_Persistence.png"
EXPERIMENT = "noGW"                       # main configuration (no groundwater, equal weights)
S2S_COLOR, PERS_COLOR = "#252525", "#969696"
GAIN_COLOR = "#b2182b"
SIG_COLOR = "#4393c3"
COMPS = ["SM", "TP", "ET", "VPD"]
LABEL_NUM_LEADS = (1, 2, 3)               # leads annotated with values in (a)
FIG_W_MM, FIG_H_MM = 190, 150
NSIG_MAX = 5                              # map classes 0..NSIG_MAX-1 and ">= NSIG_MAX" significant leads
NSIG_COLORS = ["#d9d9d9", "#c6dbef", "#6baed6", "#2171b5", "#08519c", "#08306b"]
MAP_BG = "#f0f0f0"
MIN_FD_FREQ = F.MIN_FD_FREQ               # same masking as Fig. 4
HEIGHT_RATIOS = (1.0, 1.25)               # line-plot row, map row
MAP_WIDTH_RATIOS = (3.0, 1.0)             # map, per-lead share bars
FONT = 8
LW, MS = 1.4, 3.5
RC = {"font.family": "DejaVu Sans", "font.size": FONT, "axes.titlesize": FONT + 1, "axes.labelsize": FONT,
      "xtick.labelsize": FONT - 1, "ytick.labelsize": FONT - 1, "legend.fontsize": FONT - 1,
      "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
      "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.spines.top": False, "axes.spines.right": False}
DPI = 600


def main():
    plt.rcParams.update(RC)
    vd = F.verification_dir()
    c = pd.read_csv(os.path.join(vd, "scores_continuous.csv"))
    c = c[c.experiment == EXPERIMENT].sort_values("lead")
    comp = pd.read_csv(os.path.join(vd, "scores_components.csv"))
    L = c.lead.values

    fig = plt.figure(figsize=(FIG_W_MM / 25.4, FIG_H_MM / 25.4))
    gs = GridSpec(2, 2, figure=fig, height_ratios=HEIGHT_RATIOS, hspace=0.38, wspace=0.22)

    # (a) S2S, persistence and the gain on one axis
    ax = fig.add_subplot(gs[0, 0])
    ax.fill_between(L, c.r_lo, c.r_hi, color=S2S_COLOR, alpha=0.18, lw=0)
    ax.plot(L, c.r_land, color=S2S_COLOR, marker="o", ms=MS, lw=LW, label="S2S forecast")
    ax.plot(L, c.r_persistence, color=PERS_COLOR, marker="v", ms=MS, lw=LW, ls="--", label="Persistence")
    ax.fill_between(L, c.delta_lo, c.delta_hi, color=GAIN_COLOR, alpha=0.25, lw=0)
    ax.plot(L, c.delta_vs_persistence, color=GAIN_COLOR, marker="s", ms=MS - 0.5, lw=LW,
            label="Gain Δr (95% CI > 0 at all leads)")
    for l in LABEL_NUM_LEADS:
        row = c[c.lead == l].iloc[0]
        ax.annotate(f"{row.r_land:.2f}", (l, row.r_land), textcoords="offset points", xytext=(5, 2), fontsize=FONT - 1)
        ax.annotate(f"{row.r_persistence:.2f}", (l, row.r_persistence), textcoords="offset points",
                    xytext=(4, 4), fontsize=FONT - 1, color="#636363")
    ax.set_ylabel("Correlation (r)")
    ax.set_title("FDII_C: S2S forecast vs persistence")
    ax.legend(frameon=False, loc="upper right")
    ax_a = ax

    # (b) components
    ax = fig.add_subplot(gs[0, 1])
    for k in COMPS:
        d = comp[comp.comp == k].sort_values("lead")
        col = F.COMP_COLOR[k]
        ax.fill_between(d.lead, d.r_s2s_lo, d.r_s2s_hi, color=col, alpha=0.15, lw=0)
        ax.plot(d.lead, d.r_s2s, color=col, marker=F.COMP_MARK[k], ms=MS - 0.5, lw=LW, label=F.COMP_SHORT[k])
        ax.plot(d.lead, d.r_persistence, color=col, lw=0.9, ls="--")
    ax.set_ylabel("Correlation (r)")
    ax.set_title("FDII components (dashed: persistence)")
    h, lab = ax.get_legend_handles_labels()
    ax.legend(h, lab, frameon=False, loc="upper right", ncol=2, columnspacing=0.8, handlelength=1.5)
    ax_b = ax
    for i, ax in enumerate((ax_a, ax_b)):
        ax.set_xticks(L); ax.set_xlabel("Lead (pentads)")
        ax.axhline(0, color="k", lw=0.5)
        ax.grid(True, ls=":", lw=0.4, alpha=0.6)
        ax.text(-0.14, 1.04, f"({'ab'[i]})", transform=ax.transAxes, fontsize=FONT + 1, fontweight="bold")

    # (c) map: number of leads with a significant gain, and the per-lead share
    import cartopy.crs as ccrs
    clim = F.load_prepared("clim.npz")
    keep2d = F.gridded((clim["freq"] >= MIN_FD_FREQ).astype(np.float32)) > 0.5
    mp = xr.open_dataset(os.path.join(vd, "maps_skill.nc"))
    sig = mp["sig_noGW_vs_persistence"].values > 0                                   # (lead, lat, lon)
    evald = np.isfinite(mp["p_noGW_vs_persistence"].isel(lead=0).values) & keep2d     # 09 evaluated cells
    nsig = np.where(evald, np.minimum(sig.sum(0), NSIG_MAX), np.nan).astype(float)
    lat, lon, _, _ = F.grid()
    w2d = np.cos(np.deg2rad(np.meshgrid(lon, lat)[1]))
    sub = gs[1, :].subgridspec(1, 2, width_ratios=MAP_WIDTH_RATIOS, wspace=0.12)
    axm = fig.add_subplot(sub[0, 0], projection=ccrs.Robinson())
    axm.set_global(); axm.set_facecolor(MAP_BG)
    axm.coastlines(resolution="110m", linewidth=0.25); axm.spines["geo"].set_linewidth(0.5)
    cmap = ListedColormap(NSIG_COLORS); norm = BoundaryNorm(np.arange(-0.5, NSIG_MAX + 1), cmap.N)
    pm = axm.pcolormesh(lon, lat, np.ma.masked_invalid(nsig), cmap=cmap, norm=norm,
                        transform=ccrs.PlateCarree(), shading="auto", rasterized=True)
    axm.set_title("Leads with significant gain over persistence (FDR)")
    labels = [str(i) for i in range(NSIG_MAX)] + [f"≥{NSIG_MAX}"]
    cb = fig.colorbar(pm, ax=axm, orientation="horizontal", pad=0.03, fraction=0.05, aspect=40,
                      ticks=range(NSIG_MAX + 1))
    cb.ax.set_xticklabels(labels); cb.set_label("Number of significant leads (P1–P9)")
    cb.ax.tick_params(length=2); cb.outline.set_linewidth(0.5)
    axm.text(-0.06, 1.04, "(c)", transform=axm.transAxes, fontsize=FONT + 1, fontweight="bold")

    axs_ = fig.add_subplot(sub[0, 1])
    pct = 100 * c.frac_cells_sig_better_FDR.fillna(0)
    bars = axs_.barh(L, pct, color=SIG_COLOR, height=0.65)
    for b_, v in zip(bars, pct):
        axs_.text(v + 1.5, b_.get_y() + b_.get_height() / 2, f"{v:.0f}", va="center", fontsize=FONT - 1)
    axs_.set_yticks(L); axs_.set_yticklabels([f"P{l}" for l in L]); axs_.invert_yaxis()
    axs_.set_xlim(0, 85); axs_.set_xlabel("% of evaluated cells")
    axs_.set_title("Significant cells per lead")
    axs_.grid(True, axis="x", ls=":", lw=0.4, alpha=0.6)

    os.makedirs(OUT_DIR, exist_ok=True)
    p = os.path.join(OUT_DIR, OUT_NAME)
    PS.harmonize(fig)
    fig.savefig(p, dpi=DPI, bbox_inches="tight")
    print(f"Saved {p}")
    tot = np.nansum(w2d * evald)
    print("Area share by number of significant leads (%): " + ", ".join(
        f"{lab_}: {100 * np.nansum(w2d * (nsig == i)) / tot:.1f}" for i, lab_ in enumerate(labels)))


if __name__ == "__main__":
    main()
