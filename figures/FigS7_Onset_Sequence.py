# =============================================================================
# FigS7_Onset_Sequence.py — Fig. S7 of the paper: process sequence around flash-drought onset
# =============================================================================
# Composite of the four components around
# observed FD onsets, and how the S2S forecast reproduces them.
# Event (onset at lead ONSET_LEAD of an init): ERA5-Land FDII_C > 0 at P_ONSET and
# = 0 at P_ONSET-1 (both finite). Relative pentad r = 0 is the onset pentad.
#  (a) observed z of SM, TP, ET (= -z_LHF), VPD at r = R_OBS[0]..R_OBS[1]
#      (4_Standardized z_era: 5-day windows ending ONSET_END + 5r days)
#  (b) S2S forecast z from the same inits (leads 1-9, r = 1-ONSET_LEAD .. 9-ONSET_LEAD;
#      solid) with the observed composite (dashed)
#  (c) share of events with each component active (BASE > 0), ERA5-Land (solid)
#      and S2S (dashed)
#  (d) observed SM and VPD composites for the tropics (|lat| < 20) and extratropics
# All inits 2016-2025 (forecasts are independent of the verifying windows).
# =============================================================================
import os, sys
from datetime import timedelta
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
OUT_NAME = "FigS7_Onset_Sequence.png"
ONSET_LEAD = 4                       # onset at this lead (so the S2S forecast covers r = -3..+5)
R_OBS = (-8, 5)                      # observed composite range (relative pentads)
COMPS = ["SM", "TP", "ET", "VPD"]
ZVAR = {"SM": ("sm", 1.0), "TP": ("tp", 1.0), "ET": ("lhf", -1.0), "VPD": ("vpd", 1.0)}   # (file var, sign)
TROP_LAT = 20.0
N_WORKERS = min(24, os.cpu_count() or 1)
STD_DIR = F._C.DIRS["std"]
FIGSIZE = (7.48, 4.99)  # 190 mm wide (publication)

_G = {}


def _init():
    _G["cache"] = F.Cache(F.CACHE_DIR)
    _G["zera"] = {k: np.load(os.path.join(STD_DIR, f"z_era_{v}.npy"), mmap_mode="r") for k, (v, _) in ZVAR.items()}
    _G["zs2s"] = {k: np.load(os.path.join(STD_DIR, f"z_s2s_{v}.npy"), mmap_mode="r") for k, (v, _) in ZVAR.items()}
    _G["trop"] = np.abs(_G["cache"].lat) < TROP_LAT


def do_init(i):
    if not _G:
        _init()
    c, trop = _G["cache"], _G["trop"]
    idx = np.array([i])
    ec = {L: F.comb_from(c.bases("ERA", idx, L))[0][0] for L in (ONSET_LEAD - 2, ONSET_LEAD - 1)}
    ev = np.isfinite(ec[ONSET_LEAD - 1]) & np.isfinite(ec[ONSET_LEAD - 2]) & (ec[ONSET_LEAD - 1] > 0) & (ec[ONSET_LEAD - 2] == 0)
    cells = np.flatnonzero(ev)
    nr_o = R_OBS[1] - R_OBS[0] + 1
    out = {"n": cells.size, "n_trop": int(trop[cells].sum()),
           "obs": np.zeros((len(COMPS), nr_o)), "obs_n": np.zeros((len(COMPS), nr_o)),
           "obs_tr": np.zeros((2, len(COMPS), nr_o)), "obs_tr_n": np.zeros((2, len(COMPS), nr_o)),
           "s2s": np.zeros((len(COMPS), 9)), "s2s_n": np.zeros((len(COMPS), 9)),
           "act": np.zeros((2, len(COMPS), 10)), "act_n": np.zeros((2, len(COMPS), 10))}
    if cells.size == 0:
        return out
    init = F._C.to_date(c.inits[i])
    onset_end = init + timedelta(days=5 * ONSET_LEAD)
    tr = trop[cells]
    for ci, k in enumerate(COMPS):
        sgn = ZVAR[k][1]
        for ri, r in enumerate(range(R_OBS[0], R_OBS[1] + 1)):
            row = F._C.day_index(onset_end + timedelta(days=5 * r))
            if 0 <= row < _G["zera"][k].shape[0]:
                v = sgn * np.asarray(_G["zera"][k][row][cells], np.float64)
                ok = np.isfinite(v)
                out["obs"][ci, ri] += v[ok].sum(); out["obs_n"][ci, ri] += ok.sum()
                for zi, msk in enumerate((tr, ~tr)):
                    o2 = ok & msk
                    out["obs_tr"][zi, ci, ri] += v[o2].sum(); out["obs_tr_n"][zi, ci, ri] += o2.sum()
        zs = sgn * np.asarray(_G["zs2s"][k][i][:, cells], np.float64)          # (lead, ev)
        ok = np.isfinite(zs)
        out["s2s"][ci] += np.where(ok, zs, 0).sum(1); out["s2s_n"][ci] += ok.sum(1)
        b_e = [c.p0(f"ERA_P0_BASE_{k}", idx)[0][cells]] + [c.lead(f"ERA_BASE_{k}", idx, L)[0][cells] for L in range(9)]
        b_s = [np.full(cells.size, np.nan)] + [c.lead(f"S2S_BASE_{k}", idx, L)[0][cells] for L in range(9)]
        for wi, bl in enumerate((b_e, b_s)):
            for li, b in enumerate(bl):
                ok = np.isfinite(b)
                out["act"][wi, ci, li] += (b[ok] > 0).sum(); out["act_n"][wi, ci, li] += ok.sum()
    return out


def main():
    F.style(12)
    cache = F.Cache(F.CACHE_DIR)
    idx = np.flatnonzero(cache.done)
    tot = None
    with ProcessPoolExecutor(N_WORKERS) as ex:
        for o in tqdm(ex.map(do_init, idx, chunksize=4), total=idx.size, desc="Inits", unit="init"):
            tot = o if tot is None else {k: tot[k] + o[k] for k in tot}
    with np.errstate(invalid="ignore", divide="ignore"):
        obs = tot["obs"] / tot["obs_n"]; s2s = tot["s2s"] / tot["s2s_n"]
        act = tot["act"] / tot["act_n"]; otr = tot["obs_tr"] / tot["obs_tr_n"]
    r_obs = np.arange(R_OBS[0], R_OBS[1] + 1)
    r_s2s = np.arange(1, 10) - ONSET_LEAD
    r_act = np.arange(0, 10) - ONSET_LEAD
    print(f"Onset events (cell x init): {int(tot['n']):,} ({100 * tot['n_trop'] / tot['n']:.0f}% tropical)")

    fig, axs = plt.subplots(2, 2, figsize=FIGSIZE)
    axs = axs.ravel()
    lab = {k: F.COMP_SHORT[k] for k in COMPS}
    for ci, k in enumerate(COMPS):
        col, mk = F.COMP_COLOR[k], F.COMP_MARK[k]
        axs[0].plot(r_obs, obs[ci], color=col, marker=mk, lw=1.32, label=lab[k])
        axs[1].plot(r_s2s, s2s[ci], color=col, marker=mk, lw=1.32, label=f"{lab[k]} S2S")
        axs[1].plot(r_obs, obs[ci], color=col, lw=0.78, ls="--")
        axs[2].plot(r_act, 100 * act[0, ci], color=col, marker=mk, lw=1.32, label=f"{lab[k]} ERA5-Land")
        axs[2].plot(r_act[1:], 100 * act[1, ci, 1:], color=col, lw=0.78, ls="--")
    for zi, (zn, ls) in enumerate((("tropics", "-"), ("extratropics", "--"))):
        for k in ("SM", "VPD"):
            ci = COMPS.index(k)
            axs[3].plot(r_obs, otr[zi, ci], color=F.COMP_COLOR[k], ls=ls, lw=1.2, label=f"{lab[k]}, {zn}")
    titles = ["Observed anomalies around onset (ERA5-Land)", f"S2S (solid) vs observed (dashed), init at −{ONSET_LEAD}",
              "Share of events with each component active", "Observed SM and VPD: tropics vs extratropics"]
    ylabs = ["Composite z", "Composite z", "% of onset events", "Composite z"]
    for i, ax in enumerate(axs):
        ax.axvline(0, color="k", lw=0.48, ls=":"); ax.axhline(0, color="k", lw=0.4)
        ax.set_title(titles[i], fontweight="bold", fontsize=6)
        ax.set_xlabel("Pentads relative to onset (0 = onset pentad)"); ax.set_ylabel(ylabs[i])
        ax.grid(True, ls=":", alpha=0.5); ax.legend(fontsize=6, ncol=2)
        F.panel_label(ax, f"({'abcd'[i]})", x=-0.13)
    axs[2].legend(fontsize=6, ncol=1, loc="upper right"); axs[3].set_ylim(-2.6, 4.4)
    fig.tight_layout()
    F.save(fig, OUT_NAME)
    for ci, k in enumerate(COMPS):
        first = r_act[np.argmax(act[0, ci] > 0.5 * np.nanmax(act[0, ci]))]
        print(f"  {k:3s} obs z at r=-4/-1/0/+3: {obs[ci, list(r_obs).index(-4)]:+.2f}/{obs[ci, list(r_obs).index(-1)]:+.2f}/"
              f"{obs[ci, list(r_obs).index(0)]:+.2f}/{obs[ci, list(r_obs).index(3)]:+.2f}; active at r=0: {100 * act[0, ci, ONSET_LEAD]:.0f}% "
              f"(S2S {100 * act[1, ci, ONSET_LEAD]:.0f}%); half-max activity reached at r={first}")


if __name__ == "__main__":
    main()
