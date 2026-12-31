# =============================================================================
# Fig04_Skill_Maps.py — Fig. 4 of the paper: where S2S beats persistence, and for how long
# =============================================================================
# Rows = leads LEAD_ROWS; columns = r of S2S FDII_C, r of persistence (ERA5-Land FDII_C at P0),
# gain r(S2S) − r(persistence) with stippling where the gain is significant (09 BH-FDR,
# q = 0.10, moving-block bootstrap). The horizon map and area-share bars (former m, n) were
# removed: the number of leads with a significant gain is mapped in Fig. 3c.
# Skill fields: Fig00 percell.npz; significance: 09 maps_skill.nc. Cells with ERA5-Land
# FD frequency < MIN_FD_FREQ are masked (as in all skill maps). Significance shares and the horizon use the
# 09 evaluated cell set (cells with a defined p-value, i.e. >= 5 reference events), as Figs 2 and 4.
# =============================================================================
import os
import sys
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.colors import ListedColormap, BoundaryNorm
sys.path.insert(0, os.path.dirname(os.path.abspath(globals().get(
    "__file__", os.path.join(os.getcwd(), "_")))))
import fig_common as F  # noqa: E402
import pub_style as PS  # noqa: E402  (bold titles, one panel-letter style)

# =========================================================
# CONFIG
# =========================================================
OUT_DIR = os.environ.get("S2S_FD_FIG_OUT", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(globals().get("__file__", os.path.join(os.getcwd(), "_"))))), "figures_out"))
OUT_NAME = "Fig04_Skill_Maps.png"
LEAD_ROWS = [1, 2, 3, 4]                 # last row P4 (22% of cells still significant; was P5)
R_MAX = 0.8
DR_MAX = 0.5
MIN_FD_FREQ = F.MIN_FD_FREQ
STIPPLE_EVERY, STIPPLE_FRAC, STIPPLE_SIZE = 8, 0.5, 0.3
HORIZON_MAX = 5                                   # last class = HORIZON_MAX or more pentads
HORIZON_COLORS = ["#d9d9d9", "#c6dbef", "#6baed6", "#2171b5", "#08519c", "#08306b"]
MAP_BG = "#f0f0f0"
FIGSIZE = (190 / 25.4, 170 / 25.4)          # AGU full width
CBAR_ROW = 0.40                             # height of the colour-bar row under the maps (map row = 1)
CBAR_H = 0.008                              # colour-bar thickness (figure fraction)
CBAR_W_FRAC = 0.80                          # colour-bar length / width of the columns it serves
DPI = 600
SIG_CSV = "scores_continuous.csv"            # 09 share of cells with significant gain (as Fig. 3c, S4c)
COLS = [("C", "S2S FDII_C"), ("Pers", "Persistence"), ("gain", "S2S − persistence")]


def map_ax(fig, spec, title, label):
    import cartopy.crs as ccrs
    ax = fig.add_subplot(spec, projection=ccrs.Robinson())
    ax.set_global(); ax.set_facecolor(MAP_BG)
    ax.coastlines(resolution="110m", linewidth=0.25)
    ax.spines["geo"].set_linewidth(0.5)
    ax.set_title(title, fontsize=7.5, fontweight="semibold", pad=2)
    ax.text(-0.02, 1.04, label, transform=ax.transAxes, fontsize=8, fontweight="bold")
    return ax


def pmesh(ax, field2d, cmap, norm=None, vmin=None, vmax=None):
    import cartopy.crs as ccrs
    lat, lon, _, _ = F.grid()
    kw = dict(norm=norm) if norm is not None else dict(vmin=vmin, vmax=vmax)
    return ax.pcolormesh(lon, lat, np.ma.masked_invalid(field2d), cmap=cmap, transform=ccrs.PlateCarree(),
                         shading="auto", rasterized=True, **kw)


def stipple_points(sig, valid, LON, LAT):
    n = STIPPLE_EVERY
    ny, nx = (sig.shape[0] // n) * n, (sig.shape[1] // n) * n
    blk = lambda a: a[:ny, :nx].reshape(ny // n, n, nx // n, n)
    a = blk(sig & valid).sum((1, 3)); b = blk(valid).sum((1, 3))
    hit = (b > 0) & (a >= STIPPLE_FRAC * np.maximum(b, 1))
    return blk(LON).mean((1, 3))[hit], blk(LAT).mean((1, 3))[hit]


def main():
    import cartopy.crs as ccrs
    F.style(7)
    plt.rcParams.update({"axes.linewidth": 0.6, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                         "xtick.major.size": 2, "ytick.major.size": 2})
    pc = F.load_prepared("percell.npz")
    clim = F.load_prepared("clim.npz")
    keep = clim["freq"] >= MIN_FD_FREQ
    keep2d = F.gridded(keep.astype(np.float32)) > 0.5
    msk = lambda a: np.where(keep, a, np.nan)
    mp = xr.open_dataset(os.path.join(F.verification_dir(), "maps_skill.nc"))
    sig = mp["sig_noGW_vs_persistence"].values > 0                     # (lead, lat, lon)
    evald = np.isfinite(mp["p_noGW_vs_persistence"].isel(lead=0).values) & keep2d   # 09 evaluated cells
    sig_tab = pd.read_csv(os.path.join(F.verification_dir(), SIG_CSV))
    sig_tab = sig_tab[sig_tab.experiment == "noGW"].set_index("lead")
    lat, lon, _, _ = F.grid()
    LON, LAT = np.meshgrid(lon, lat)
    w2d = np.cos(np.deg2rad(LAT))

    cm_r = F.fd_cmap(); cm_r.set_under(cm_r(0.0))
    fig = plt.figure(figsize=FIGSIZE)
    gs = GridSpec(len(LEAD_ROWS) + 1, 3, figure=fig, height_ratios=[1] * len(LEAD_ROWS) + [CBAR_ROW],
                  hspace=0.12, wspace=0.03)
    k = 0
    for i, p in enumerate(LEAD_ROWS):
        li = p - 1
        for j, (key, name) in enumerate(COLS):
            ax = map_ax(fig, gs[i, j], f"{name} • P{p}", f"({chr(97 + k)})"); k += 1
            if key == "gain":
                v = F.gridded(msk(pc["r_C"][li] - pc["r_Pers"][li]))
                pm_d = pmesh(ax, v, "RdBu_r", vmin=-DR_MAX, vmax=DR_MAX)
                xs, ys = stipple_points(sig[li], np.isfinite(v), LON, LAT)
                ax.scatter(xs, ys, s=STIPPLE_SIZE, c="k", alpha=0.75, lw=0, transform=ccrs.PlateCarree())
                share = sig_tab.loc[p, "frac_cells_sig_better_FDR"]
                ax.text(0.98, 0.02, f"significant: {100 * share:.0f}% of cells", transform=ax.transAxes, ha="right",
                        fontsize=5.5, bbox=dict(fc="white", ec="none", alpha=0.8, pad=1))
            else:
                pm_r = pmesh(ax, F.gridded(msk(pc[f"r_{key}"][li])), cm_r, vmin=0, vmax=R_MAX)

    # colour bars under the columns they serve: r under columns 1-2, Δr under column 3
    fig.canvas.draw()
    nmap = 3 * len(LEAD_ROWS)
    last = [fig.axes[nmap - 3 + j].get_position() for j in range(3)]        # bottom map row
    y_cb = min(p_.y0 for p_ in last) - 0.012 - CBAR_H
    for (x0, x1), pm, lab in (((last[0].x0, last[1].x1), pm_r, "Correlation r"),
                              ((last[2].x0, last[2].x1), pm_d, "Δr vs persistence (dots: FDR-significant)")):
        wid = CBAR_W_FRAC * (x1 - x0)
        cax = fig.add_axes([x0 + (x1 - x0 - wid) / 2, y_cb, wid, CBAR_H])
        cb = fig.colorbar(pm, cax=cax, orientation="horizontal", extend="both")
        cb.ax.tick_params(labelsize=6, length=2, pad=1); cb.outline.set_linewidth(0.5)
        cb.set_label(lab, fontsize=6.5, labelpad=1.5)

    os.makedirs(OUT_DIR, exist_ok=True)
    p = os.path.join(OUT_DIR, OUT_NAME)
    PS.harmonize(fig)
    fig.savefig(p, dpi=DPI, bbox_inches="tight")
    print(f"Saved {p}")
    tot = np.nansum(w2d * evald)
    for p_ in LEAD_ROWS:
        share = np.nansum(w2d * (sig[p_ - 1] & evald)) / tot
        print(f"  P{p_}: significant gain on {100 * share:.1f}% of evaluated land")

if __name__ == "__main__":
    main()
