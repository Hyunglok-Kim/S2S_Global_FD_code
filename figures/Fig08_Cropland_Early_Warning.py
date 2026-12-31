# =============================================================================
# Fig08_Cropland_Early_Warning.py — Fig. 8 of the paper: cropland early-warning relevance of S2S FDII_C
# =============================================================================
# Publication size (AGU full width). FDII_C only: the earlier FDII_SM / FDII_WC columns were
# dropped (never introduced in the S2S-vs-persistence framing; Fig. 7 shows VPD, not SM, is the
# dominant driver; the hazard row was identical in all three columns).
# Two maps:
#  (a) cropland FD hazard: growing-season FDII_C event frequency (% of growing-season pentads,
#      ERA5-Land, 1986-2025 all years); contour-free, high hazard = top (100 - HAZ_PCT)% of cropland
#  (b) S2S benefit on cropland: ΔSEDI = SEDI(S2S) − SEDI(persistence), growing-season windows,
#      counts pooled over LEADS (validation inits >= 2018); summary shares (crop-area weighted) printed in the panel
# Cropland and growing season: MIRCA2000 v1.1 (cropland_mask.nc: crop fraction >= 0.05 and
# >= 1000 ha; annual crops, months > 0.25 x peak). Also writes the regional table.
# =============================================================================
import os, sys
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch
import cartopy.crs as ccrs
sys.path.insert(0, os.path.dirname(os.path.abspath(globals().get(
    "__file__", os.path.join(os.getcwd(), "_")))))
import fig_common as F  # noqa: E402
import pub_style as PS  # noqa: E402  (bold titles, one panel-letter style)

# =========================================================
# CONFIG
# =========================================================
OUT_DIR = os.environ.get("S2S_FD_FIG_OUT", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(globals().get("__file__", os.path.join(os.getcwd(), "_"))))), "figures_out"))
OUT_NAME = "Fig08_Cropland_Early_Warning.png"
OUT_CSV = "fig07_cropland_regions_C_2map.csv"      # written to F.DATA_DIR (old 3-variant table is kept)
OUT_CURVE_CSV = "fig07_cropland_sedi_by_lead.csv"
VAR, PERS_VAR = "C", "PersC"
LEADS = list(range(4, 10))                     # pooled leads for ΔSEDI (P4–P9)
HAZ_PCT = 75
CLASSES = [("High hazard, S2S better", "#16866f"),
           ("High hazard, S2S not better", "#d95f02"),
           ("Lower hazard, S2S better", "#80b1d3"),
           ("Lower hazard, S2S not better", "#bdbdbd")]
DARK_CLASS_COLORS = ("#16866f", "#d95f02")      # white numbers on these bars
REGIONS = {"N America": (-170, -50, 5, 85), "S America": (-85, -30, -60, 15), "Europe": (-15, 45, 30, 75),
           "Africa": (-20, 55, -35, 38), "S Asia": (45, 100, 0, 40), "E Asia": (100, 150, 5, 60),
           "SE Asia": (90, 155, -15, 25), "Australia": (110, 180, -50, 0)}
# layout (mm): two maps side by side, horizontal colorbar under each
FIG_W_MM = 182
MARGIN_MM, COL_GAP_MM = 2, 4
TITLE_MM = 6
CBAR_GAP_MM, CBAR_H_MM, CBAR_LABEL_MM = 1.5, 2.6, 8
CBAR_W_FRAC = 0.70
HAZ_BOUNDS = [0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0]   # % of growing-season pentads
HAZ_CMAP = "YlOrBr"
DS_BOUNDS = [-1, -0.8, -0.6, -0.4, -0.2, 0, 0.2, 0.4, 0.6, 0.8, 1]
DS_CMAP = "RdBu"                               # blue = S2S better than persistence
MARK_HIGH_BETTER = False                       # dots on high-hazard cropland where ΔSEDI > 0
DOT_STRIDE = 3                                 # thin the dots: every n-th grid cell in lat and lon
DOT_KW = dict(s=0.12, c="k", marker=".", linewidths=0)
NOTE_XY = (0.38, 0.03)                         # in-panel notes (axes fraction): southern ocean
LAT_RANGE = (-57, 78)                          # map extent: no Antarctica
S2S_COLOR, PERS_COLOR = "#252525", "#969696"   # as Fig. 5
WINDOW_SHADE = "#ececec"
TITLE_SIZE, LABEL_SIZE, TICK_SIZE = 7.5, 6.5, 6
COAST_KW = dict(linewidth=0.25, color="0.25")
LAND_BG = "#f2f2f2"                            # non-cropland land
DPI = 600


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": LABEL_SIZE, "axes.linewidth": 0.5,
                         "xtick.labelsize": TICK_SIZE, "ytick.labelsize": TICK_SIZE})
    pc = F.load_prepared("percell.npz")
    clim = F.load_prepared("clim.npz")
    cache = F.Cache(F.CACHE_DIR)
    cm = xr.open_dataset(F.CROP_MASK)
    crop = cm["is_cropland"].values.reshape(-1)[cache.cells] > 0
    area = cm["crop_area_ha"].values.reshape(-1)[cache.cells]
    lsel = [p - 1 for p in LEADS]

    hz = clim["gs_freq"].copy()
    lo, hi = np.nanpercentile(hz[crop & np.isfinite(hz)], [2, 98])
    hz = np.clip((hz - lo) / (hi - lo), 0, 1)
    sf = F.sedi(*(pc[f"gscnt_{VAR}_{s}"][lsel].sum(0) for s in "abcd"))
    sp = F.sedi(*(pc[f"gscnt_{PERS_VAR}_{s}"][lsel].sum(0) for s in "abcd"))
    ds = sf - sp
    common = crop & np.isfinite(hz) & np.isfinite(ds)
    thr = np.nanpercentile(hz[common], HAZ_PCT)
    h = np.where(common, hz, np.nan); d = np.where(common, ds, np.nan)
    cls = np.where(h >= thr, np.where(d > 0, 0, 1), np.where(d > 0, 2, 3)).astype(float); cls[~common] = np.nan
    land = F.gridded(np.where(np.isfinite(clim["freq"]), 0.0, np.nan))

    rows = []
    for rn, (x0, x1, y0, y1) in REGIONS.items():
        r_ = common & (cache.lon >= x0) & (cache.lon <= x1) & (cache.lat >= y0) & (cache.lat <= y1)
        a_ = area[r_]; at = a_.sum()
        row = dict(region=rn, crop_area_Mha=at / 1e6, mean_dSEDI=np.sum(d[r_] * a_) / at if at > 0 else np.nan)
        for ci, (cn, _) in enumerate(CLASSES):
            row[cn] = np.sum(a_[cls[r_] == ci]) / at if at > 0 else np.nan
        rows.append(row)
    tab = pd.DataFrame(rows)

    w_ = area[common]
    hi_m = common & (hz >= thr)
    share_pos = np.sum(area[common & (ds > 0)]) / w_.sum()
    share_hi_pos = np.sum(area[hi_m & (ds > 0)]) / np.sum(area[hi_m])
    mean_ds = np.sum(ds[common] * w_) / w_.sum()

    # ---------------- geometry (mm) ----------------
    from matplotlib import cm as mcm
    from matplotlib.colors import BoundaryNorm as BN
    proj = ccrs.Robinson()
    x0g, x1g = proj.x_limits
    y0g, y1g = (proj.transform_point(0, la, ccrs.PlateCarree())[1] for la in LAT_RANGE)
    map_w = (FIG_W_MM - 2 * MARGIN_MM - COL_GAP_MM) / 2
    map_h = map_w * (y1g - y0g) / (x1g - x0g)
    fig_h = MARGIN_MM + TITLE_MM + map_h + CBAR_GAP_MM + CBAR_H_MM + CBAR_LABEL_MM + MARGIN_MM
    fig = plt.figure(figsize=(FIG_W_MM / 25.4, fig_h / 25.4), facecolor="white")
    rect = lambda x, top_, w, hh: [x / FIG_W_MM, 1 - (top_ + hh) / fig_h, w / FIG_W_MM, hh / fig_h]
    top = MARGIN_MM + TITLE_MM
    lat, lon, _, _ = F.grid()
    lt = f"P{LEADS[0]}–P{LEADS[-1]}"

    def base_map(x):
        a = fig.add_axes(rect(x, top, map_w, map_h), projection=proj)
        a.set_extent([-180, 180, *LAT_RANGE], crs=ccrs.PlateCarree())
        a.pcolormesh(lon, lat, np.ma.masked_invalid(land), cmap=ListedColormap([LAND_BG]),
                     transform=ccrs.PlateCarree(), shading="auto", rasterized=True)
        return a

    def cbar(x, mappable, bounds, label, extend, ticks):
        cw = map_w * CBAR_W_FRAC
        cax = fig.add_axes(rect(x + (map_w - cw) / 2, top + map_h + CBAR_GAP_MM, cw, CBAR_H_MM))
        cb = fig.colorbar(mappable, cax=cax, orientation="horizontal", extend=extend, ticks=ticks)
        cb.set_label(label, fontsize=LABEL_SIZE, labelpad=1.5)
        cb.ax.tick_params(length=1.5, width=0.4, pad=1, labelsize=TICK_SIZE); cb.outline.set_linewidth(0.4)

    # (a) cropland FD hazard
    xa = MARGIN_MM
    ax = base_map(xa)
    nh = BN(HAZ_BOUNDS, plt.get_cmap(HAZ_CMAP).N, extend="max")
    ma = ax.pcolormesh(lon, lat, np.ma.masked_invalid(F.gridded(np.where(common, 100 * clim["gs_freq"], np.nan))),
                       cmap=HAZ_CMAP, norm=nh, transform=ccrs.PlateCarree(), shading="auto", rasterized=True)
    ax.coastlines("110m", **COAST_KW); ax.spines["geo"].set_linewidth(0.5)
    ax.set_title("Flash-drought hazard on cropland (growing season)", fontsize=TITLE_SIZE, fontweight="bold", pad=2)
    ax.text(0, 1, "(a)", transform=ax.transAxes)
    thr_pct = 100 * (lo + thr * (hi - lo))
    ax.text(NOTE_XY[0], NOTE_XY[1], f"high hazard (top {100 - HAZ_PCT}%): ≥ {thr_pct:.2f}%", transform=ax.transAxes,
            fontsize=5.5, color="0.2", ha="left", va="bottom",
            bbox=dict(fc="white", ec="none", alpha=0.85, pad=0.6))
    cbar(xa, ma, HAZ_BOUNDS, "FDII_C event frequency (% of growing-season pentads)", "max",
         [0, 0.5, 1, 2, 3, 4])

    # (b) S2S benefit over persistence
    xb = MARGIN_MM + map_w + COL_GAP_MM
    axb = base_map(xb)
    nd = BN(DS_BOUNDS, plt.get_cmap(DS_CMAP).N)
    mb = axb.pcolormesh(lon, lat, np.ma.masked_invalid(F.gridded(d)), cmap=DS_CMAP, norm=nd,
                        transform=ccrs.PlateCarree(), shading="auto", rasterized=True)
    if MARK_HIGH_BETTER:
        g = F.gridded(np.where(hi_m & (ds > 0), 1.0, np.nan))
        LO2, LA2 = np.meshgrid(lon, lat) if np.ndim(lon) == 1 else (lon, lat)
        sub = (slice(None, None, DOT_STRIDE), slice(None, None, DOT_STRIDE))
        k_ = np.isfinite(g[sub])
        axb.scatter(LO2[sub][k_], LA2[sub][k_], transform=ccrs.PlateCarree(), rasterized=True, **DOT_KW)
    axb.coastlines("110m", **COAST_KW); axb.spines["geo"].set_linewidth(0.5)
    axb.set_title(f"S2S gain over persistence on cropland ({lt})", fontsize=TITLE_SIZE, fontweight="bold", pad=2)
    axb.text(0, 1, "(b)", transform=axb.transAxes)
    axb.text(NOTE_XY[0], NOTE_XY[1], f"S2S better on {100 * share_pos:.0f}% of cropland,\n{100 * share_hi_pos:.0f}% of "
             f"high-hazard cropland\ncrop-area mean ΔSEDI {mean_ds:+.2f}",
             transform=axb.transAxes, fontsize=5.5, color="0.2", ha="left", va="bottom",
            bbox=dict(fc="white", ec="none", alpha=0.85, pad=0.6), linespacing=1.2)
    cbar(xb, mb, DS_BOUNDS, "ΔSEDI (S2S − persistence)", "neither", [-1, -0.5, 0, 0.5, 1])

    os.makedirs(OUT_DIR, exist_ok=True)
    out = os.path.join(OUT_DIR, OUT_NAME)
    PS.harmonize(fig)
    fig.savefig(out, dpi=DPI, facecolor="white")
    print(f"Saved {out}  ({FIG_W_MM} x {fig_h:.0f} mm)")
    plt.close(fig)
    tab.to_csv(os.path.join(F.DATA_DIR, OUT_CSV), index=False)
    print(f"Saved {os.path.join(F.DATA_DIR, OUT_CSV)}")
    w = area[common]
    print(f"  cropland cells {int(common.sum()):,}; P{HAZ_PCT} hazard threshold {thr:.3f}")
    print(f"  crop-area-weighted mean ΔSEDI {np.sum(ds[common] * w) / w.sum():+.3f}, "
          f"positive share {np.sum(w[ds[common] > 0]) / w.sum():.2f}")
    print(tab.round(2).to_string(index=False))
    print(f"  hazard threshold {thr_pct:.2f}% of growing-season pentads; S2S better on "
          f"{100 * share_pos:.0f}% of cropland, {100 * share_hi_pos:.0f}% of high-hazard cropland")

if __name__ == "__main__":
    main()
