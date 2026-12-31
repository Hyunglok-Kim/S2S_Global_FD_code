# =============================================================================
# FigS6_Operational_Skill_Maps.py — Fig. S6 of the paper: operational skill maps with distributions
# =============================================================================
# Maps, each with a KDE strip of its (area-weighted) cell distribution sitting on a
# horizontal colour bar above the map.
# Panels (all S2S vs ERA5-Land, validation inits >= 2018, mean over LEADS):
#  (a) FD detection skill: SEDI of FDII_C > 0 (counts pooled over LEADS)
#  (b) SEDI gain over persistence (FDII_C forecast − persistence forecast)
#  (c) persistence r (ERA5-Land FDII_C at init)
# r = fixed-lead temporal correlation over inits per cell, averaged over LEADS
# =============================================================================
import os, sys
import warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from scipy.stats import gaussian_kde
sys.path.insert(0, os.path.dirname(os.path.abspath(globals().get(
    "__file__", os.path.join(os.getcwd(), "_")))))
import fig_common as F  # noqa: E402

# ---- publication-size overrides (AGU full width, 190 mm) ----
PUB_SCALE = 0.6800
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

warnings.filterwarnings("ignore", category=RuntimeWarning)

# =========================================================
# CONFIG
# =========================================================
OUT_NAME = "FigS6_Operational_Skill_Maps.png"
FIGSIZE = (7.48, 2.52)  # 190 mm wide (publication)
OUTER_HSPACE, OUTER_WSPACE = 0.06, 0.3
STRIP_RATIOS = [0.24, 1]                # strip (KDE + colour bar) : map
STRIP_HSPACE = -0.30                    # negative = strip overlaps the empty top of the Robinson axes
KDE_CB_RATIOS = [1, 0.18]               # KDE : colour bar
LEADS = list(range(1, 10))              # leads averaged / pooled
MIN_FD_FREQ = F.MIN_FD_FREQ             # mask cells with rarer ERA5-Land FD windows
KDE_SAMPLE = 60000
SEED = 0
KDE_HEADROOM = 1.25                     # KDE y-limit = headroom x peak (keeps the peak clear of the title)
VMIN, VMAX = -1.0, 1.0                  # common x-range of every strip / colour bar
CMAP = "RdBu_r"
MEAN_COLOR, MED_COLOR = "#D55E00", "black"
PANELS = [  # key, title, unit tag, KDE colour, colour-bar extend
    ("sedi_C", "(a) S2S detection skill", "[SEDI]", "#4d4d4d", "neither"),
    ("dsedi_C", "(b) SEDI gain over persistence", "[ΔSEDI]", "#4d4d4d", "both"),
    ("r_Pers", "(c) Persistence correlation (r)", "[r]", "#4d4d4d", "neither"),
]


def pooled_sedi(pc, name, lsel):
    a, b, c, d = (pc[f"cnt_{name}_{s}"][lsel].sum(0) for s in "abcd")
    return F.sedi(a, b, c, d)


def fdii1_map(fig, spec):
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    ax = fig.add_subplot(spec, projection=ccrs.Robinson(central_longitude=0))
    ax.set_global()
    ax.add_feature(cfeature.COASTLINE.with_scale("110m"), linewidth=0.4, edgecolor="#111111")
    ax.spines["geo"].set_linewidth(0.5)
    return ax


def main():
    F.style(10)
    pc = F.load_prepared("percell.npz")
    clim = F.load_prepared("clim.npz")
    keep = clim["freq"] >= MIN_FD_FREQ
    lsel = [p - 1 for p in LEADS]
    w = np.cos(np.deg2rad(F.Cache(F.CACHE_DIR).lat))
    fields = {"sedi_C": pooled_sedi(pc, "C", lsel)}
    fields["dsedi_C"] = fields["sedi_C"] - pooled_sedi(pc, "PersC", lsel)
    for k in ("Pers",):
        fields[f"r_{k}"] = np.nanmean(pc[f"r_{k}"][lsel], 0)
    fields = {k: np.where(keep, v, np.nan) for k, v in fields.items()}

    rng = np.random.default_rng(SEED)
    norm = plt.Normalize(VMIN, VMAX)
    x = np.linspace(VMIN, VMAX, 300)
    fig = plt.figure(figsize=FIGSIZE, facecolor="white")
    outer = GridSpec(1, 3, figure=fig, hspace=OUTER_HSPACE, wspace=OUTER_WSPACE)
    for i, (key, title, tag, col, extend) in enumerate(PANELS):
        panel = GridSpecFromSubplotSpec(2, 1, outer[i], height_ratios=STRIP_RATIOS, hspace=STRIP_HSPACE)
        strip = GridSpecFromSubplotSpec(2, 1, panel[0], height_ratios=KDE_CB_RATIOS, hspace=0.0)
        v = fields[key]; ok = np.isfinite(v)
        s = rng.choice(np.flatnonzero(ok), min(KDE_SAMPLE, ok.sum()), replace=False)
        kde = gaussian_kde(v[s], weights=w[s])
        mean, med = F.wnanmean(v, w), np.nanmedian(v)

        ax = fig.add_subplot(strip[0])
        ax.plot(x, kde(x), color=col, lw=0.95)
        ax.fill_between(x, kde(x), color=col, alpha=0.15)
        ax.axvline(mean, color=MEAN_COLOR, ls="--", lw=0.68, label=f"Mean: {mean:+.2f}")
        ax.axvline(med, color=MED_COLOR, ls=":", lw=0.75, label=f"Med: {med:+.2f}")
        ax.legend(loc="best", frameon=False, fontsize=6, handlelength=1.2, borderpad=0.1)
        ax.set_xlim(VMIN, VMAX); ax.set_ylim(0, KDE_HEADROOM * kde(x).max())
        ax.get_yaxis().set_visible(False)
        ax.tick_params(axis="x", which="both", bottom=True, labelbottom=False, length=2.0, width=0.5)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.spines["bottom"].set_linewidth(0.5); ax.spines["bottom"].set_color("#666666")
        ax.patch.set_alpha(0.0)
        ax.set_title(title, fontsize=7, fontweight="bold", pad=4)

        cax = fig.add_subplot(strip[1])
        cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=CMAP), cax=cax, orientation="horizontal",
                          extend=extend, extendfrac=0.03)
        cb.ax.tick_params(labelsize=6, length=2.5, width=0.5, pad=1.5)
        cb.outline.set_linewidth(0.5)
        cax.text(-0.07, 0.5, tag, transform=cax.transAxes, fontsize=6, fontweight="bold",
                 va="center", ha="right", color="#333333")

        mapax = fdii1_map(fig, panel[1])
        F.plot_map(mapax, F.gridded(v), CMAP, VMIN, VMAX)
    F.save(fig, OUT_NAME)
    print(f"Leads P{LEADS[0]}-P{LEADS[-1]}; area-weighted means:")
    for k, v in fields.items():
        print(f"  {k:8s} {F.wnanmean(v, w):+.3f}  (frac > 0: {np.sum(w[v > 0]) / np.sum(w[np.isfinite(v)]):.2f})")


if __name__ == "__main__":
    main()
