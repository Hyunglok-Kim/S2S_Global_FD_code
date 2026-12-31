# =============================================================================
# fig_common.py — shared paths, style and helpers for the manuscript figures
# (not run directly; imported by Fig00_Prepare_Data.py and the figure scripts)
# =============================================================================
# Data: $S2S_FD_DATA/processed (steps 01-12; FD_OUT_ROOT overrides the data root).
# FDII_FIG_DIR / FDII_FIG_DATA override the figure and prepared-data folders (testing).
# Heavy derived fields are computed once
# by Fig00_Prepare_Data.py into <FIG_DIR>/_data/ and read by the plot scripts.
# =============================================================================
import os
import sys
import json
import numpy as np

CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(
    globals().get("__file__", os.path.join(os.getcwd(), "_")))))
CODE_DIR = os.path.join(CODE_DIR, "pipeline")       # pipeline modules
sys.path.insert(0, CODE_DIR)
import fd_common as _C                                   # noqa: E402
from fd_cache import Cache, COMPS, comb_from, to_grid   # noqa: E402,F401

# =========================================================
# CONFIG (shared)
# =========================================================
OUT_ROOT = _C.OUT_ROOT
CACHE_DIR = _C.DIRS["cache"]
VER_DIR = _C.DIRS["verification"]
WEIGHTS_DIR = _C.DIRS["weights"]
SA_GW_DIR = _C.DIRS["sa_gw"]
FIG_DIR = os.environ.get("FDII_FIG_DIR", os.path.join(OUT_ROOT, "Figures_Final"))     # figures (png) go here
DATA_DIR = os.environ.get("FDII_FIG_DATA", os.path.join(OUT_ROOT, "Figures", "_data"))   # prepared fields (Fig00)
CROP_MASK = os.path.join(OUT_ROOT, "0_Inputs", "cropland_mask.nc")         # MIRCA2000 cropland + growing season (0.25 deg)
VAL_START = "20180101"                                       # validation inits (same as 09)
N_LEADS = 9
DPI = 300
MIN_FD_FREQ = 0.005                                          # skill maps: mask cells with ERA5-Land FD in < 0.5% of windows (< ~4 events)

COMP_LABEL = {"SM": "FDII_SM", "TP": "FDII_TP", "ET": "FDII_LHF", "VPD": "FDII_VPD",
              "C": "FDII_C", "WC": "FDII_WC", "Pers": "Persistence"}       # component labels
COMP_SHORT = {"SM": "SM", "TP": "TP", "ET": "LHF", "VPD": "VPD"}
COMP_COLOR = {"SM": "#2166AC", "TP": "#009E73", "ET": "#CC79A7", "VPD": "#E69F00",   # user palette 2026-12-23 (ET key = LHF)
              "C": "#252525", "WC": "#e7298a", "Pers": "#8c8c8c"}
COMP_MARK = {"SM": "o", "TP": "s", "ET": "^", "VPD": "D", "C": "P", "WC": "X", "Pers": "v"}
ZONES = {"Global": (0, 90), "Tropical": (0, 20), "Subtropical": (20, 35),
         "Temperate": (35, 55), "Cold": (55, 90)}               # |lat| bands
ZONE_COLOR = {"Global": "#252525", "Tropical": "#e7298a", "Subtropical": "#e6ab02",
              "Temperate": "#1b9e77", "Cold": "#66a61e"}
ZONE_MARK = {"Global": "P", "Tropical": "o", "Subtropical": "s", "Temperate": "^", "Cold": "D"}


# =========================================================
# HELPERS
# =========================================================
def ensure_dirs():
    os.makedirs(FIG_DIR, exist_ok=True)
    os.makedirs(DATA_DIR, exist_ok=True)


def verification_dir():
    """Latest 09 outputs; falls back to the archived run while 09 is re-running."""
    if os.path.exists(os.path.join(VER_DIR, "scores_continuous.csv")):
        return VER_DIR
    alt = os.path.join(VER_DIR, "prev_run_bc_ci")
    print(f"⚠️ using archived verification outputs in {alt}")
    return alt


def grid():
    m = np.load(os.path.join(CACHE_DIR, "meta.npz"), allow_pickle=True)
    return m["grid_lat"], m["grid_lon"], m["cells"], tuple(m["shape2d"])


def gridded(vals):
    """(cell,) or (k, cell) -> (lat, lon) or (k, lat, lon) with NaN off-land."""
    lat, lon, cells, shp = grid()
    vals = np.asarray(vals, np.float32)
    if vals.ndim == 1:
        return to_grid(vals, cells, shp)
    return np.stack([to_grid(v, cells, shp) for v in vals])


def style(base=12):
    import matplotlib as mpl
    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": base, "axes.titlesize": base + 2,
        "axes.labelsize": base + 1, "xtick.labelsize": base - 1, "ytick.labelsize": base - 1,
        "legend.fontsize": base - 1, "axes.linewidth": 0.9, "savefig.bbox": "tight",
        "axes.spines.top": False, "axes.spines.right": False})


def fd_cmap():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("fd", ["#f7f7f7", "#ffe600", "#ff9d00", "#e31a1c", "#2b0000"])


def map_axes(fig, spec, title=None, label=None, extent=None):
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    ax = fig.add_subplot(spec, projection=ccrs.Robinson())
    if extent:
        ax.set_extent(extent, crs=ccrs.PlateCarree())
    else:
        ax.set_global()
    ax.add_feature(cfeature.OCEAN.with_scale("110m"), facecolor="white", zorder=0)
    ax.add_feature(cfeature.LAND.with_scale("110m"), facecolor="#e6e6e6", zorder=0)
    ax.coastlines("110m", lw=0.4, color="#333333")
    ax.spines["geo"].set_linewidth(0.6)
    if title:
        ax.set_title(title, fontsize=12, fontweight="bold", pad=4)
    if label:
        ax.text(0.0, 1.04, label, transform=ax.transAxes, fontsize=14, fontweight="bold", va="bottom")
    return ax


def plot_map(ax, field2d, cmap, vmin, vmax, norm=None):
    import cartopy.crs as ccrs
    lat, lon, _, _ = grid()
    f = np.ma.masked_invalid(field2d)
    kw = dict(norm=norm) if norm is not None else dict(vmin=vmin, vmax=vmax)
    return ax.pcolormesh(lon, lat, f, cmap=cmap, transform=ccrs.PlateCarree(), shading="auto",
                         rasterized=True, **kw)


def hcbar(fig, mappable, ax, label, extend="both", ticks=None, pad=0.04, frac=0.05):
    cb = fig.colorbar(mappable, ax=ax, orientation="horizontal", pad=pad, fraction=frac, aspect=35,
                      extend=extend, ticks=ticks)
    cb.set_label(label, fontsize=11)
    cb.ax.tick_params(labelsize=9)
    return cb


def panel_label(ax, s, x=-0.10, y=1.06):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=15, fontweight="bold", va="bottom")


def sedi(a, b, c, d):
    """Symmetric Extremal Dependence Index (Ferro & Stephenson 2011) from counts."""
    with np.errstate(invalid="ignore", divide="ignore"):
        H = np.clip(a / (a + c), 1e-6, 1 - 1e-6)
        F = np.clip(b / (b + d), 1e-6, 1 - 1e-6)
        s = (np.log(F) - np.log(H) - np.log(1 - F) + np.log(1 - H)) / \
            (np.log(F) + np.log(H) + np.log(1 - F) + np.log(1 - H))
    s[~((a + c) > 0) | ~((b + d) > 0)] = np.nan
    return s


def percell_r(f, o, m):
    """Pearson r per cell over the init axis; f, o (n, cell), m valid mask."""
    f = np.where(m, f, 0).astype(np.float64)
    o = np.where(m, o, 0).astype(np.float64)
    n = m.sum(0).astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        mf, mo = f.sum(0) / n, o.sum(0) / n
        cov = (f * o).sum(0) / n - mf * mo
        vf = (f * f).sum(0) / n - mf ** 2
        vo = (o * o).sum(0) / n - mo ** 2
        r = cov / np.sqrt(vf * vo)
    r[(vf <= 1e-12) | (vo <= 1e-12) | (n < 10)] = np.nan
    return r.astype(np.float32)


def wnanmean(x, w):
    ok = np.isfinite(x)
    return float(np.sum(np.where(ok, x, 0) * w) / np.sum(w[ok])) if ok.any() else np.nan


def load_prepared(name):
    import xarray as xr
    f = os.path.join(DATA_DIR, name)
    if not os.path.exists(f):
        raise SystemExit(f"❌ {f} missing — run Fig00_Prepare_Data.py first")
    return xr.open_dataset(f) if f.endswith(".nc") else np.load(f, allow_pickle=True)


def save(fig, name):
    ensure_dirs()
    p = os.path.join(FIG_DIR, name)
    fig.savefig(p, dpi=DPI)
    print(f"Saved {p}")
