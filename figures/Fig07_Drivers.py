# Fig07_Drivers.py — Fig. 7 of the paper: drivers (component attribution) of FDII skill,
# 190 x 122 mm, saved into $S2S_FD_FIG_OUT.
# =============================================================================
# Skill loss of component k: loss_k = r(FDII_C) - r(FDII_C without k), per cell,
# mean over the leads of a lead set (09 maps_skill.nc, validation 2018-2025).
#  (a) dominant driver P1-P4, (b) dominant driver P5-P9: component with the largest
#      loss; cells with ERA5-Land FD frequency < MIN_FREQ_PCT are blank, cells with
#      FD but no positive loss are grey
#  (c) regional shares max(loss_k, 0) / sum_k max(loss_k, 0), area-weighted per |lat|
#      zone, one bar per lead set
#  (d) land-mean skill loss vs lead (09 scores_continuous.csv)
# The GW skill-difference map is not part of this figure (GW adds no skill, see 07).
# =============================================================================
import os, sys
import warnings
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch
sys.path.insert(0, os.path.dirname(os.path.abspath(globals().get(
    "__file__", os.path.join(os.getcwd(), "_")))))
import fig_common as F  # noqa: E402
import pub_style as PS  # noqa: E402  (bold titles, one panel-letter style)

warnings.filterwarnings("ignore", category=RuntimeWarning)

# =========================================================
# CONFIG
# =========================================================
OUT_NAME = "Fig07_Drivers.png"
LEAD_SETS = {"P1–P4": [1, 2, 3, 4], "P5–P9": [5, 6, 7, 8, 9]}   # (a), (b) and the bar pairs in (c)
BAR_W = 0.36                        # (c) width of each bar of a pair
LEGEND_XY = (0.5, 0.455)          # driver legend centred under maps (a) and (b), figure fraction
TITLE_PAD_C = 13                    # (c) title above the P1–P4 / P5–P9 bar labels
MIN_FREQ_PCT = 0.1                  # (a), (c): only cells with ERA5-Land FD frequency >= this (% of windows)
NONE_COLOR = "#9e9e9e"              # (a) cells with FD but no component with positive skill loss
FIGSIZE = (190 / 25.4, 122 / 25.4)
HEIGHT_RATIOS = [1.2, 0.6]
HSPACE, WSPACE = 0.16, 0.2
LAT_MIN = -60.0                     # cells south of this (Antarctica) excluded from (a), (c) and the printed shares
ZONES_C = ["Global", "Tropical", "Subtropical", "Temperate", "Cold"]       # keys of F.ZONES (|lat| bands)
ZONE_NAME = {"Global": "Global", "Tropical": "Tropical", "Subtropical": "Subtropical",
             "Temperate": "Mid-lat.", "Cold": "High-lat."}
SHOW_BAR_VALUES = True              # print the weight inside each bar segment of (c)
SHOW_EQUAL_LINE = True              # dotted line at equal weight 0.25 in (c)
DROP_CI = True                      # shade the drop-k experiment CI (r_lo/r_hi) shifted to Δ
# style
DRV_COLOR = {k: F.COMP_COLOR[k] for k in ("SM", "TP", "ET", "VPD")}   # same component colours as Figs 2, S3-S6
DRV_NAME = F.COMP_SHORT             # SM, TP, LHF, VPD
LAND_COLOR = "#efefef"
TITLES = {"a": "Dominant driver of skill, P1–P4",
          "b": "Dominant driver of skill, P5–P9",
          "c": "Share of skill loss by zone",
          "d": "Skill loss from removing a component"}
LINE_MARKER = "s"


# =========================================================
# HELPERS (local)
# =========================================================
def fdii1_rc():
    F.style(7)
    plt.rcParams.update({"axes.spines.top": True, "axes.spines.right": True,
                         "axes.titlesize": 7.5, "axes.labelsize": 7,
                         "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "axes.linewidth": 0.6,
                         "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                         "xtick.major.size": 2, "ytick.major.size": 2})


def fdii1_map(fig, spec):
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    ax = fig.add_subplot(spec, projection=ccrs.Robinson())
    ax.set_global()
    ax.add_feature(cfeature.LAND.with_scale("110m"), facecolor=LAND_COLOR, zorder=0)
    ax.coastlines("110m", linewidth=0.5, zorder=2)
    ax.add_feature(cfeature.BORDERS.with_scale("110m"), linewidth=0.2, edgecolor="gray", zorder=2)
    return ax


def fdii1_title(ax, key, label, y_lab):
    ax.set_title(TITLES[key], fontsize=7.5, fontweight="bold", pad=4)
    ax.text(-0.02, y_lab, label, transform=ax.transAxes, fontsize=9, fontweight="bold", va="top", ha="right")


def driver_shares(mp, leads, has_fd, LAT2):
    """Skill-loss shares (comp, lat, lon), dominant index, mask of cells with a driver,
    mask of FD cells without positive loss."""
    la = [p - 1 for p in leads]
    r_all = mp["r_noGW"].isel(lead=la).values
    loss = np.stack([np.nanmean(r_all - mp[f"r_drop_{k}"].isel(lead=la).values, 0) for k in F.COMPS])
    pos = np.clip(np.nan_to_num(loss), 0, None)
    sh = pos / np.where(pos.sum(0) > 0, pos.sum(0), np.nan)
    base = np.all(np.isfinite(loss), 0) & has_fd & (LAT2 >= LAT_MIN)
    none = base & ~(pos.sum(0) > 0)
    ok = base & ~none
    return sh, np.argmax(np.nan_to_num(sh, nan=-1), 0), ok, none


def main():
    import cartopy.crs as ccrs
    fdii1_rc()
    vd = F.verification_dir()
    mp = xr.open_dataset(os.path.join(vd, "maps_skill.nc"))
    lat, lon = mp["lat"].values, mp["lon"].values
    LAT2 = np.broadcast_to(lat[:, None], (lat.size, lon.size))
    c = F.load_prepared("clim.npz")
    freq = F.gridded(c["freq"] * 100.0)
    assert freq.shape == LAT2.shape
    has_fd = np.nan_to_num(freq) >= MIN_FREQ_PCT
    sc = pd.read_csv(os.path.join(vd, "scores_continuous.csv"))
    cols = np.array([matplotlib.colors.to_rgb(DRV_COLOR[k]) for k in F.COMPS])
    w2 = np.cos(np.deg2rad(LAT2))
    res = {name: driver_shares(mp, leads, has_fd, LAT2) for name, leads in LEAD_SETS.items()}

    fig = plt.figure(figsize=FIGSIZE, facecolor="white")
    gs = GridSpec(2, 2, figure=fig, height_ratios=HEIGHT_RATIOS, hspace=HSPACE, wspace=WSPACE)

    # (a), (b) dominant driver for each lead set
    for (name, (sh, dom, ok, none)), key, spec in zip(res.items(), ("a", "b"), (gs[0, 0], gs[0, 1])):
        rgba = np.ones(dom.shape + (4,)); rgba[..., :3] = cols[dom]; rgba[..., 3] = np.where(ok, 1.0, 0)
        rgba[none, :3] = matplotlib.colors.to_rgb(NONE_COLOR); rgba[none, 3] = 1.0
        ax = fdii1_map(fig, spec)
        ax.imshow(rgba, origin="lower", extent=[lon.min(), lon.max(), lat.min(), lat.max()],
                  transform=ccrs.PlateCarree(), interpolation="nearest", zorder=1)
        fdii1_title(ax, key, f"({key})", 1.08)

    # (c) regional shares, one bar per lead set
    ax = fig.add_subplot(gs[1, 0])
    names = [ZONE_NAME[z] for z in ZONES_C]
    x0 = np.arange(len(ZONES_C))
    offs = (np.arange(len(LEAD_SETS)) - (len(LEAD_SETS) - 1) / 2) * (BAR_W + 0.04)
    for si, (name, (sh, dom, ok, none)) in enumerate(res.items()):
        bottom = np.zeros(len(ZONES_C))
        for ci, k in enumerate(F.COMPS):
            vals = []
            for z in ZONES_C:
                a, b = F.ZONES[z]
                zm = ok & (np.abs(LAT2) >= a) & (np.abs(LAT2) < b)
                vals.append(np.sum(sh[ci][zm] * w2[zm]) / np.sum(w2[zm]))
            ax.bar(x0 + offs[si], vals, bottom=bottom, width=BAR_W, color=DRV_COLOR[k],
                   label=DRV_NAME[k] if si == 0 else None, edgecolor="white", linewidth=0.5)
            if SHOW_BAR_VALUES:
                for x, (v_, b_) in enumerate(zip(vals, bottom)):
                    if v_ >= 0.06:
                        ax.text(x + offs[si], b_ + v_ / 2, f"{v_:.2f}", ha="center", va="center", fontsize=5.5, color="#222222" if k == "ET" else "white")
            bottom += np.array(vals)
        for x in x0:
            ax.text(x + offs[si], 1.02, name.replace("P1–P4", "1–4").replace("P5–P9", "5–9"), ha="center", va="bottom", fontsize=5)
    if SHOW_EQUAL_LINE:
        ax.axhline(0.25, color="k", lw=0.6, ls=":")
    ax.set_xticks(x0); ax.set_xticklabels(names)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Fraction of skill loss", fontsize=6.5)
    ax.tick_params(axis="x", rotation=0, labelsize=6)
    hd, lb = ax.get_legend_handles_labels()
    hd.append(Patch(color=NONE_COLOR)); lb.append("none")
    fig.legend(hd, lb, loc="center", bbox_to_anchor=LEGEND_XY, ncol=len(lb), frameon=True, fontsize=7)
    fdii1_title(ax, "c", "(c)", 1.22)
    ax.set_title(TITLES["c"], fontsize=7.5, fontweight="bold", pad=TITLE_PAD_C)

    # (d) drop-one skill loss
    ax = fig.add_subplot(gs[1, 1])
    base = sc[sc.experiment == "noGW"].set_index("lead")
    for k in F.COMPS:
        d = sc[sc.experiment == f"drop_{k}"].set_index("lead")
        loss = base["r_land"] - d["r_land"]
        if DROP_CI:
            half = 0.5 * (d["r_hi"] - d["r_lo"])
            ax.fill_between(loss.index, loss - half, loss + half, color=DRV_COLOR[k], alpha=0.15, lw=0)
        ax.plot(loss.index, loss.values, color=DRV_COLOR[k], marker=LINE_MARKER, ms=3, lw=1.3,
                label=f"without {DRV_NAME[k]}")
    ax.axvspan(4.5, 9.5, color="0.92", zorder=0, lw=0)
    ax.axhline(0, color="k", lw=0.6, ls="--")
    ax.set_xlim(0.5, 9.5)
    ax.set_xticks(range(1, 10))
    ax.set_xlabel("Lead (pentads)", fontsize=6.5)
    ax.set_ylabel("Δr (all − without component)", fontsize=6.5)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="upper right")
    fdii1_title(ax, "d", "(d)", 1.15)

    os.makedirs(os.environ.get("S2S_FD_FIG_OUT", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(globals().get("__file__", os.path.join(os.getcwd(), "_"))))), "figures_out")), exist_ok=True)
    _out = os.path.join(os.environ.get("S2S_FD_FIG_OUT", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(globals().get("__file__", os.path.join(os.getcwd(), "_"))))), "figures_out")), "Fig07_Drivers.png")
    PS.harmonize(fig)
    fig.savefig(_out, dpi=600, bbox_inches="tight")
    print(f"Saved {_out}")
    for name, (sh, dom, ok, none) in res.items():
        print(f"{name}: share of FD land where each component dominates (area-weighted); "
              f"no positive loss {np.sum(w2[none]) / np.sum(w2[ok | none]):.3f}")
        for ci, k in enumerate(F.COMPS):
            print(f"  {k:4s} {np.sum(w2[ok & (dom == ci)]) / np.sum(w2[ok]):.3f}")


if __name__ == "__main__":
    main()
