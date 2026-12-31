# =============================================================================
# FigS1_Precip_Skewness.py — Fig. S1 of the paper: skewness of the pentad anomalies
# =============================================================================
# Non-overlapping 5-day windows
# of 1986-2015 (4_Standardized z_era), per cell:
#  (a) map of the skewness of the 5-day precipitation z
#  (b) distribution of the per-cell skewness for SM, TP, ET, VPD
#  (c) share of 5-day windows with z < -0.84: 20% if z were normal. The FDII uses
#      empirical percentile thresholds (05), so it does not depend on this.
# =============================================================================
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from tqdm import tqdm
sys.path.insert(0, os.path.dirname(os.path.abspath(globals().get(
    "__file__", os.path.join(os.getcwd(), "_")))))
import fig_common as F  # noqa: E402

# ---- publication-size overrides (AGU full width, 190 mm) ----
PUB_SCALE = 0.4987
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
OUT_NAME = "FigS1_Precip_Skewness.png"
COMPS = ["SM", "TP", "ET", "VPD"]
ZVAR = {"SM": "sm", "TP": "tp", "ET": "lhf", "VPD": "vpd"}
YEARS = (1986, 2015)                 # reference climatology period
STRIDE = 5                           # non-overlapping 5-day windows
Z20 = -0.8416                        # 20th percentile of a standard normal
SKEW_LIM = 3.0
CHUNK = 20000                        # cells per block
STD_DIR = F._C.DIRS["std"]
FIGSIZE = (7.48, 6.48)  # 190 mm wide (publication)
STATS_NPZ = os.path.join(F.DATA_DIR, "fig16_skewness.npz")   # cached statistics (delete to recompute)


def stats(var):
    z = np.load(os.path.join(STD_DIR, f"z_era_{var}.npy"), mmap_mode="r")
    from datetime import date
    r0 = F._C.day_index(date(YEARS[0], 1, 5)); r1 = F._C.day_index(date(YEARS[1], 12, 31))
    rows = np.arange(r0, r1 + 1, STRIDE)
    n = z.shape[1]
    skew = np.full(n, np.nan, np.float32); below = np.full(n, np.nan, np.float32)
    for c0 in tqdm(range(0, n, CHUNK), desc=f"skewness {var}", unit="block"):
        x = np.asarray(z[rows, c0:c0 + CHUNK], np.float64)
        ok = np.isfinite(x); cnt = ok.sum(0)
        with np.errstate(invalid="ignore", divide="ignore"):
            m = np.where(ok, x, 0).sum(0) / cnt
            d = np.where(ok, x - m, 0)
            s2 = (d ** 2).sum(0) / cnt; s3 = (d ** 3).sum(0) / cnt
            skew[c0:c0 + CHUNK] = np.where(cnt > 100, s3 / s2 ** 1.5, np.nan)
            below[c0:c0 + CHUNK] = np.where(cnt > 100, (ok & (x < Z20)).sum(0) / cnt, np.nan)
    return skew, below


def main():
    F.style(12)
    lat = F.Cache(F.CACHE_DIR).lat
    w = np.cos(np.deg2rad(lat))
    if os.path.exists(STATS_NPZ):
        S = np.load(STATS_NPZ)
        res = {k: (S[f"skew_{k}"], S[f"below_{k}"]) for k in COMPS}
    else:
        res = {k: stats(ZVAR[k]) for k in COMPS}
        F.ensure_dirs()
        np.savez(STATS_NPZ, **{f"skew_{k}": v[0] for k, v in res.items()}, **{f"below_{k}": v[1] for k, v in res.items()})
    fig = plt.figure(figsize=FIGSIZE)
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1.35, 1], hspace=0.28, wspace=0.25)
    ax = F.map_axes(fig, gs[0, :], title="Skewness of 5-day precipitation z (1986–2015)", label="(a)")
    pm = F.plot_map(ax, F.gridded(res["TP"][0]), "RdBu_r", -SKEW_LIM, SKEW_LIM)
    F.hcbar(fig, pm, ax, "Skewness", ticks=[-3, -2, -1, 0, 1, 2, 3])
    ax = fig.add_subplot(gs[1, 0])
    bins = np.linspace(-SKEW_LIM, 2 * SKEW_LIM, 61)
    for k in COMPS:
        s = res[k][0]; ok = np.isfinite(s)
        ax.hist(np.clip(s[ok], bins[0], bins[-1]), bins=bins, weights=w[ok] / w[ok].sum(), histtype="step", lw=1.2,
                color=F.COMP_COLOR[k], label=f"{F.COMP_SHORT[k]} (median {np.nanmedian(s):+.2f})")
    ax.axvline(0, color="k", lw=0.48, ls=":")
    ax.set_xlabel("Per-cell skewness"); ax.set_ylabel("Area fraction"); ax.legend(fontsize=6)
    ax.set_title("Skewness by component", fontweight="bold"); F.panel_label(ax, "(b)", x=-0.12)
    ax = fig.add_subplot(gs[1, 1])
    bins = np.linspace(0, 0.4, 41)
    for k in COMPS:
        b = res[k][1]; ok = np.isfinite(b)
        ax.hist(b[ok], bins=bins, weights=w[ok] / w[ok].sum(), histtype="step", lw=1.2, color=F.COMP_COLOR[k],
                label=f"{F.COMP_SHORT[k]} (median {100 * np.nanmedian(b):.0f}%)")
    ax.axvline(0.2, color="k", lw=0.6, ls="--")
    ax.text(0.228, ax.get_ylim()[1] * 0.92, "← 20% if normal", fontsize=6)
    ax.set_xlabel("Share of windows with z < −0.84"); ax.set_ylabel("Area fraction"); ax.legend(fontsize=6, loc="center left")
    ax.set_title("Fixed z threshold vs 20th percentile", fontweight="bold"); F.panel_label(ax, "(c)", x=-0.12)
    F.save(fig, OUT_NAME)
    for k in COMPS:
        s, b = res[k]
        print(f"  {k:3s} median skew {np.nanmedian(s):+.2f}; |skew| > 1 on {100 * np.nansum((np.abs(s) > 1) * w) / np.sum(w[np.isfinite(s)]):.0f}% "
              f"of land; median share z < -0.84: {100 * np.nanmedian(b):.1f}%")


if __name__ == "__main__":
    main()
