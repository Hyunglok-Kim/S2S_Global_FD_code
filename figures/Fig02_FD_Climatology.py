# =============================================================================
# Fig02_FD_Climatology.py — Fig. 2 of the paper: FD climatology (190 mm). Saves into OUT_DIR.
# =============================================================================
# Two columns x four rows:  (a) frequency | (b) severity
#                           (c) intensity | (d) zonal-mean profiles
#                           (e) DJF       | (f) MAM        (seasonal frequency,
#                           (g) JJA       | (h) SON         one shared colour bar)
# Definitions (unique non-overlapping pentad windows 2016-2025, Fig00 clim.npz):
#   frequency  = % of windows with FDII_C > 0
#   intensity  = mean FDII_C over active windows
#   severity   = mean accumulated FDII_C per event (consecutive active windows)
# FDII_C of the ERA5-Land reference; zonal means are cos(lat)-area weighted;
# colour limits are the 2-98th percentiles.
# =============================================================================
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
sys.path.insert(0, os.path.dirname(os.path.abspath(globals().get(
    "__file__", os.path.join(os.getcwd(), "_")))))
import fig_common as F  # noqa: E402
import pub_style as PS  # noqa: E402  (bold titles, one panel-letter style)

# =========================================================
# CONFIG
# =========================================================
OUT_DIR = os.environ.get("S2S_FD_FIG_OUT", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(globals().get("__file__", os.path.join(os.getcwd(), "_"))))), "figures_out"))
OUT_NAME = "Fig02_FD_Climatology.png"
DPI = 600
PCT_RANGE = (2, 98)                 # colour limits = percentiles of the land field
NORM_PCT = (5, 95)                  # normalisation for zonal profiles
GAMMA = 0.7                         # contrast of normalised fields
LAT_BINS = np.arange(-60, 91, 15)   # zonal bins (Antarctica excluded: no land FD)
FREQ_PERCENT = True                 # frequency in % of windows
YEARS_LABEL = "2016–2025"          # init years (late-2025 windows run into Jan 2026)
QTY = F.COMP_LABEL["C"]             # quantity name in panel titles ("FDII_C")
# --- style ---
TITLE_SIZE = 9.0                    # panel titles
LABEL_SIZE = 8.0                    # axis / colour-bar labels
TICK_SIZE = 7.5
LETTER_SIZE = 9.5                   # panel letters (a)-(h)
MAP_BG = "#f7f7f7"                  # map background = lowest colour of the FD colormap
COAST_LW, BORDER_LW = 0.3, 0.1      # coastlines / country borders
SHOW_BORDERS = True                 # country borders (skipped if the 110m shapefile is not cached)
# --- layout in mm (2 columns x 4 rows; figure height follows from the map aspect) ---
FIG_W_MM = 160                      # figure width (fits AGU full width; height ~212 mm)
MARGIN_MM = 2                       # left / right / bottom margin
COL_GAP_MM = 6                      # gap between the two columns
TITLE_MM = 6                        # space above each map for its title
CBAR_ROW_MM = 15                    # space under a map that carries a colour bar (bar + ticks + label)
PLAIN_GAP_MM = 2                    # space under a map without a colour bar
CBAR_GAP_MM, CBAR_H_MM, CBAR_W_FRAC = 2.5, 2.0, 0.62   # colour bar: gap below map, thickness, width / map width
PROFILE_LEFT_MM, PROFILE_W_FRAC = 16, 0.76             # (d) axes: offset in its cell (room for y label), width
SEAS_CBAR_W_MM = 80                 # shared seasonal colour bar width (centred)
PROFILE_COLORS = {"Frequency": "#D55E00", "Severity": "#0072B2", "Intensity": "#009E73"}   # Okabe-Ito


def norm01(x):
    lo, hi = np.nanpercentile(x, NORM_PCT)
    return np.clip((x - lo) / (hi - lo), 0, 1) ** GAMMA


def borders_cached():
    import cartopy
    f = os.path.join(cartopy.config["data_dir"], "shapefiles", "natural_earth", "cultural",
                     "ne_110m_admin_0_boundary_lines_land.shp")
    return os.path.exists(f)


def map_ax(fig, rect, title, title_size, coast_lw, border_lw, bg=MAP_BG):
    """Robinson map: plain background, thin coastlines + borders."""
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    ax = fig.add_axes(rect, projection=ccrs.Robinson())
    ax.set_global()
    ax.set_facecolor(bg)
    ax.coastlines("110m", linewidth=coast_lw, zorder=3)
    if SHOW_BORDERS and borders_cached():
        ax.add_feature(cfeature.BORDERS.with_scale("110m"), linewidth=border_lw, zorder=3)
    ax.spines["geo"].set_linewidth(0.5)
    ax.set_title(title, fontsize=title_size, fontweight="bold", pad=2)
    return ax


def main():
    F.style(7)
    plt.rcParams.update({"axes.linewidth": 0.6, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                         "xtick.major.size": 2, "ytick.major.size": 2})
    plt.rcParams.update({"axes.spines.top": True, "axes.spines.right": True})   # boxed axes
    c = F.load_prepared("clim.npz")
    lat, lon, cells, _ = F.grid()
    scale = 100 if FREQ_PERCENT else 1
    fields = {"Frequency": c["freq"] * scale, "Severity": c["severity"], "Intensity": c["intensity"]}
    units = {"Frequency": "Frequency (% of windows)" if FREQ_PERCENT else "Frequency (fraction)",
             "Severity": f"Severity ({QTY} per event)",
             "Intensity": f"Intensity ({QTY} when active)"}
    cm = F.fd_cmap()

    import cartopy.crs as ccrs
    rob = ccrs.Robinson()
    aspect = (rob.y_limits[1] - rob.y_limits[0]) / (rob.x_limits[1] - rob.x_limits[0])
    W = (FIG_W_MM - 2 * MARGIN_MM - COL_GAP_MM) / 2
    H = W * aspect
    below = [CBAR_ROW_MM, CBAR_ROW_MM, PLAIN_GAP_MM, CBAR_ROW_MM]      # space under map rows 0..3
    tops, y = [], 0.0
    for r in range(4):
        y += TITLE_MM; tops.append(y); y += H + below[r]
    FIG_H_MM = y + MARGIN_MM
    fig = plt.figure(figsize=(FIG_W_MM / 25.4, FIG_H_MM / 25.4))

    def rect(x_mm, top_mm, w_mm, h_mm):            # mm from the top-left -> figure fraction
        return [x_mm / FIG_W_MM, 1 - (top_mm + h_mm) / FIG_H_MM, w_mm / FIG_W_MM, h_mm / FIG_H_MM]

    def cell(r, ccol):
        return rect(MARGIN_MM + ccol * (W + COL_GAP_MM), tops[r], W, H)

    def cbar_under(r, ccol, im, label, w_mm=None):
        w_mm = w_mm or CBAR_W_FRAC * W
        x0 = (MARGIN_MM + ccol * (W + COL_GAP_MM) + (W - w_mm) / 2) if ccol is not None else (FIG_W_MM - w_mm) / 2
        cax = fig.add_axes(rect(x0, tops[r] + H + CBAR_GAP_MM, w_mm, CBAR_H_MM))
        cb = fig.colorbar(im, cax=cax, orientation="horizontal", extend="max")
        cb.ax.tick_params(labelsize=TICK_SIZE, width=0.5, length=2, pad=1)
        cb.outline.set_linewidth(0.5)
        cb.set_label(label, fontsize=LABEL_SIZE, labelpad=1.5)
        return cb

    # (a)-(c) climatology maps
    for i, ((name, v), (r, ccol)) in enumerate(zip(fields.items(), [(0, 0), (0, 1), (1, 0)])):
        ax = map_ax(fig, cell(r, ccol), f"({'abc'[i]}) {name}", TITLE_SIZE, COAST_LW, BORDER_LW)
        vmin, vmax = np.nanpercentile(v, PCT_RANGE)
        pm = F.plot_map(ax, F.gridded(v), cm, vmin, vmax)
        cbar_under(r, ccol, pm, units[name])
        print(f"{name}: land median {np.nanmedian(v):.3f}, colour range {vmin:.3f}-{vmax:.3f}")

    # (d) zonal profiles (area weighted, normalised fields), same height as map (c)
    nf = {k: norm01(v) for k, v in fields.items()}
    lat_c = np.asarray(F.Cache(F.CACHE_DIR).lat)
    w = np.cos(np.deg2rad(lat_c))
    centers = 0.5 * (LAT_BINS[:-1] + LAT_BINS[1:])
    ax_prof = fig.add_axes(rect(MARGIN_MM + W + COL_GAP_MM + PROFILE_LEFT_MM, tops[1], PROFILE_W_FRAC * W, H))
    for k, v in nf.items():
        prof = np.array([F.wnanmean(np.where((lat_c >= a) & (lat_c < b), v, np.nan), w)
                         for a, b in zip(LAT_BINS[:-1], LAT_BINS[1:])])
        ax_prof.plot(prof, centers, color=PROFILE_COLORS[k], lw=1.1, label=k)
    ax_prof.axhline(0, color="k", lw=0.4, alpha=0.5)
    ax_prof.set_xlim(0, 1); ax_prof.set_xticks([0, 0.25, 0.5, 0.75, 1]); ax_prof.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"])
    ax_prof.set_ylim(LAT_BINS[0], LAT_BINS[-1]); ax_prof.set_yticks([-60, -30, 0, 30, 60, 90])
    ax_prof.set_xlabel("Normalized magnitude", fontsize=LABEL_SIZE, labelpad=1.5)
    ax_prof.set_ylabel("Latitude (°)", fontsize=LABEL_SIZE, labelpad=1.5)
    ax_prof.tick_params(labelsize=TICK_SIZE, pad=1.5)
    ax_prof.grid(True, ls=":", lw=0.4, alpha=0.6)
    ax_prof.legend(frameon=True, framealpha=0.9, edgecolor="none", fontsize=TICK_SIZE, loc="upper right",
                   handlelength=1.2, labelspacing=0.3, borderaxespad=0.4)
    ax_prof.set_title("(d) Zonal mean", fontsize=TITLE_SIZE, fontweight="bold", pad=2)

    # (e)-(h) seasonal frequency (common colour scale, one colour bar)
    sf = c["seas_freq"] * scale
    vmin, vmax = np.nanpercentile(sf, PCT_RANGE)
    for i, s in enumerate(c["seasons"]):
        ax = map_ax(fig, cell(2 + i // 2, i % 2), f"({'efgh'[i]}) {s} frequency", TITLE_SIZE,
                    COAST_LW, BORDER_LW)
        pm = F.plot_map(ax, F.gridded(sf[i]), cm, vmin, vmax)
    cbar_under(3, None, pm, f"(e)–(h) {units['Frequency']}", w_mm=SEAS_CBAR_W_MM)
    print(f"Figure size {FIG_W_MM} x {FIG_H_MM:.0f} mm, map {W:.1f} x {H:.1f} mm")

    print(f"ERA5-Land FDII_C climatology, S2S inits {YEARS_LABEL}, "
          f"{int(c['n_windows'])} non-overlapping pentad windows")
    os.makedirs(OUT_DIR, exist_ok=True)
    out = os.path.join(OUT_DIR, OUT_NAME)
    PS.harmonize(fig, title_size=TITLE_SIZE, letter_size=LETTER_SIZE)
    fig.savefig(out, dpi=DPI)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
