# =============================================================================
# FigS8_Component_Memory.py — Fig. S8 of the paper: soil-moisture memory and the persistence of FDII skill
# =============================================================================
# Links the title claim (SM as a persistent source of predictability) to a physical quantity:
# the lagged autocorrelation (memory) of each ERA5-Land component, 1986-2015.
#   ACF_k(lag) = corr( z_k(t), z_k(t + 5*lag days) ) per cell, lag = 1..N_LAG pentads,
#   z = 4_Standardized z_era (seasonal cycle removed); ET uses -z_lhf (sign is irrelevant for r).
# Panels:
#   (a) map of SM memory: ACF_SM at MEM_LAG pentads
#   (b) land-mean (cos-lat) ACF vs lag for SM / TP / LHF / VPD with the 25-75% range
#   (c) cells binned by SM memory -> mean S2S FDII_C r at selected leads (dashed: persistence)
#   (d) each component's own memory -> its own S2S forecast r at lead COMP_LEAD
# Skill fields from Fig00 percell.npz (validation inits >= 2018); cells with ERA5-Land
# FD frequency < MIN_FD_FREQ masked as in Fig. 4. ACF is cached in DATA_DIR/fig18_acf.npz.
# =============================================================================
import os
THREADS = 2
os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, str(THREADS))
import sys
from datetime import date
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from tqdm.auto import tqdm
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
OUT_NAME = "FigS8_Component_Memory.png"
ACF_NPZ = os.path.join(F.DATA_DIR, "fig18_acf.npz")     # cached ACF (delete to recompute)
YEARS = (1986, 2015)
N_LAG = 9                         # lags 1..9 pentads
MEM_LAG = 4                       # memory metric: ACF at 4 pentads (20 days)
COMPS = ["SM", "TP", "ET", "VPD"]
ZVAR = {"SM": "sm", "TP": "tp", "ET": "lhf", "VPD": "vpd"}
SKILL_LEADS = (1, 3, 5, 7)        # lead pentads shown in (c)
COMP_LEAD = 5                     # lead pentad for (d)
BINS = np.round(np.arange(-0.1, 1.0001, 0.1), 2)
MIN_BIN_CELLS = 200
CHUNK = 20000
N_WORKERS = min(16, os.cpu_count() or 1)
MIN_FD_FREQ = F.MIN_FD_FREQ
STD_DIR = F._C.DIRS["std"]
FIGSIZE = (7.48, 5.98)  # 190 mm wide (publication)
LEAD_COLORS = ["#440154", "#3b528b", "#21918c", "#5ec962"]


def acf_block(args):
    var, c0 = args
    z = np.load(os.path.join(STD_DIR, f"z_era_{var}.npy"), mmap_mode="r")
    r0 = F._C.day_index(date(YEARS[0], 1, 5)); r1 = F._C.day_index(date(YEARS[1], 12, 31))
    x = np.asarray(z[r0:r1 + 1, c0:c0 + CHUNK], np.float64)      # all daily rows (5-day windows)
    out = np.full((N_LAG, x.shape[1]), np.nan, np.float32)
    for li, lag in enumerate(range(1, N_LAG + 1)):
        s = 5 * lag
        a, b = x[:-s], x[s:]
        ok = np.isfinite(a) & np.isfinite(b)
        n = ok.sum(0)
        a0, b0 = np.where(ok, a, 0), np.where(ok, b, 0)
        with np.errstate(invalid="ignore", divide="ignore"):
            ma, mb = a0.sum(0) / n, b0.sum(0) / n
            cov = (a0 * b0).sum(0) / n - ma * mb
            va, vb = (a0 * a0).sum(0) / n - ma ** 2, (b0 * b0).sum(0) / n - mb ** 2
            r = cov / np.sqrt(va * vb)
        r[(n < 300) | (va <= 1e-12) | (vb <= 1e-12)] = np.nan
        out[li] = r
    return var, c0, out


def get_acf(ncell):
    if os.path.exists(ACF_NPZ):
        d = np.load(ACF_NPZ)
        return {k: d[k] for k in COMPS}
    acf = {k: np.full((N_LAG, ncell), np.nan, np.float32) for k in COMPS}
    tasks = [(ZVAR[k], c0) for k in COMPS for c0 in range(0, ncell, CHUNK)]
    inv = {v: k for k, v in ZVAR.items()}
    with ProcessPoolExecutor(N_WORKERS) as ex:
        for var, c0, out in tqdm(ex.map(acf_block, tasks), total=len(tasks), desc="ACF blocks", unit="block"):
            acf[inv[var]][:, c0:c0 + out.shape[1]] = out
    F.ensure_dirs()
    np.savez(ACF_NPZ, **acf, lags=np.arange(1, N_LAG + 1))
    return acf


def binned(x, y, w, keep):
    xc = 0.5 * (BINS[1:] + BINS[:-1])
    ym = np.full(xc.size, np.nan)
    for i in range(xc.size):
        sel = keep & np.isfinite(x) & np.isfinite(y) & (x >= BINS[i]) & (x < BINS[i + 1])
        if sel.sum() >= MIN_BIN_CELLS:
            ym[i] = np.sum(y[sel] * w[sel]) / np.sum(w[sel])
    return xc, ym


def main():
    F.style(12)
    cache = F.Cache(F.CACHE_DIR)
    w = cache.w_area
    acf = get_acf(cache.cells.size)
    pc = F.load_prepared("percell.npz")
    clim = F.load_prepared("clim.npz")
    keep = clim["freq"] >= MIN_FD_FREQ
    lags = np.arange(1, N_LAG + 1)
    mem = {k: acf[k][MEM_LAG - 1] for k in COMPS}

    fig = plt.figure(figsize=FIGSIZE)
    gs = GridSpec(2, 3, figure=fig, height_ratios=[1.25, 1], hspace=0.30, wspace=0.32,
                  width_ratios=[1, 1, 1])
    ax = F.map_axes(fig, gs[0, :2],
                    title=f"SM memory: autocorrelation at {MEM_LAG} pentads ({5 * MEM_LAG} days), 1986–2015")
    ax.text(-0.02, 1.07, "(a)", transform=ax.transAxes, fontsize=7.5, fontweight="bold", va="bottom")
    im = F.plot_map(ax, F.gridded(mem["SM"]), "YlGnBu", 0, 1)
    F.hcbar(fig, im, ax, f"ACF of SM z at lag {MEM_LAG} pentads", extend="min", frac=0.05)

    ax = fig.add_subplot(gs[0, 2])
    for k in COMPS:
        a = acf[k]
        ok = np.isfinite(a).all(0)
        mean = np.array([np.sum(a[i, ok] * w[ok]) / np.sum(w[ok]) for i in range(N_LAG)])
        q25, q75 = np.nanpercentile(a[:, ok], [25, 75], axis=1)
        ax.fill_between(lags, q25, q75, color=F.COMP_COLOR[k], alpha=0.15, lw=0.4)
        ax.plot(lags, mean, color=F.COMP_COLOR[k], marker=F.COMP_MARK[k], lw=1.32, label=F.COMP_SHORT[k])
    ax.axhline(0, color="k", lw=0.4); ax.axhline(1 / np.e, color="grey", lw=0.48, ls=":")
    ax.text(N_LAG, 1 / np.e + 0.02, "1/e", ha="right", fontsize=6, color="grey")
    ax.set_xticks(lags); ax.set_xlabel("Lag (pentads)"); ax.set_ylabel("Autocorrelation")
    ax.set_title("Component memory (land)", fontweight="bold"); ax.legend(frameon=False)
    ax.grid(True, ls=":", alpha=0.5); F.panel_label(ax, "(b)", x=-0.32)

    ax = fig.add_subplot(gs[1, 0:2])
    for col, L in zip(LEAD_COLORS, SKILL_LEADS):
        xc, ym = binned(mem["SM"], pc["r_C"][L - 1], w, keep)
        _, yp = binned(mem["SM"], pc["r_Pers"][L - 1], w, keep)
        ax.plot(xc, ym, color=col, marker="o", lw=1.32, label=f"P{L} S2S")
        ax.plot(xc, yp, color=col, lw=0.78, ls="--")
    ax.axhline(0, color="k", lw=0.4)
    ax.set_xlabel(f"SM memory (ACF at {MEM_LAG} pentads)"); ax.set_ylabel("Mean per-cell r of FDII_C")
    ax.set_title("FDII_C skill vs SM memory (dashed: persistence)", fontweight="bold")
    ax.legend(frameon=False, ncol=2); ax.grid(True, ls=":", alpha=0.5); F.panel_label(ax, "(c)", x=-0.10)

    ax = fig.add_subplot(gs[1, 2])
    for k in COMPS:
        xc, ym = binned(mem[k], pc[f"r_{k}"][COMP_LEAD - 1], w, keep)
        ax.plot(xc, ym, color=F.COMP_COLOR[k], marker=F.COMP_MARK[k], lw=1.32, label=F.COMP_SHORT[k])
    ax.axhline(0, color="k", lw=0.4)
    ax.set_xlabel(f"Own memory (ACF at {MEM_LAG} pentads)"); ax.set_ylabel(f"Mean per-cell r at P{COMP_LEAD}")
    ax.set_title(f"Skill vs own memory (P{COMP_LEAD})", fontweight="bold")
    ax.legend(frameon=False); ax.grid(True, ls=":", alpha=0.5); F.panel_label(ax, "(d)", x=-0.32)
    F.save(fig, OUT_NAME)

    print("Land-mean ACF at lags 1/2/4/6 pentads:")
    for k in COMPS:
        print(f"  {k:3s} " + " / ".join(f"{F.wnanmean(acf[k][l - 1], w):.2f}" for l in (1, 2, 4, 6)))
    q = np.nanquantile(mem["SM"][keep], [0.2, 0.8])
    lo, hi = keep & (mem["SM"] <= q[0]), keep & (mem["SM"] >= q[1])
    for L in SKILL_LEADS:
        print(f"  P{L}: FDII_C r in lowest / highest SM-memory quintile "
              f"{F.wnanmean(np.where(lo, pc['r_C'][L - 1], np.nan), w):.3f} / "
              f"{F.wnanmean(np.where(hi, pc['r_C'][L - 1], np.nan), w):.3f}; "
              f"r(memory, skill) across cells "
              f"{np.corrcoef(*[v[keep & np.isfinite(pc['r_C'][L - 1]) & np.isfinite(mem['SM'])] for v in (mem['SM'], pc['r_C'][L - 1])])[0, 1]:.2f}")


if __name__ == "__main__":
    main()
