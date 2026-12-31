# =============================================================================
# 06  FDII for every initialization (S2S forecast and ERA5-Land reference)
#     -> land-cell cache used by 07-09 (+ optional per-init NetCDF)
# =============================================================================
# Inputs: 04 (standardized z), 05 (thresholds). Nothing from earlier versions.
#
# Time axis per init (14 pentad windows, index j):
#   j = 0..4   observed windows ending init-20, -15, -10, -5, init  (P-4 .. P0)
#   j = 5..13  forecast pentads P1..P9 (valid end init + 5k)
#   S2S series = observed antecedent (ERA5-Land) + S2S pentads; ERA series =
#   ERA5-Land throughout. So P1..P9 all have the 3-4 earlier pentads that the
#   rolling terms need (R1: P1-P3 undefined before).
#
# Components X: SM = z_sm, TP = z_tp, ET = LHF_SIGN*z_lhf, VPD = z_vpd
#   (z of the physical VPD es(T) - es(Td))
#   drought sign s: SM, TP, ET -1 ; VPD +1
#   FD_INT  = max over 3 pentads of s*(X_j - X_j-1) / SC, >= 0
#             SC (INT_SCALE = "own"): robust SD of the component's 1-pentad
#             change for the cell and season (SC_<comp> of 05), so FD_INT is in
#             units of each component's own typical pentad change; "z": raw z
#   onset   : FD_INT kept only where the drying s*(X_j - X_j-ONSET_PENTADS) reaches
#             ONSET_GATE = "percentile" : ON_<comp> of 05, the ONSET_PCT
#             percentile of that change for the cell and season (1986-2015), so
#             the gate is equally strict for every component; "sigma": a fixed
#             MIN_INTENS (1 sigma); None: off
#             (R1: minimum intensification rate, flash vs slow drought)
#   M       = X < threshold (VPD: X > threshold); thresholds of 05 for the valid date
#             TP: no flag in the dry season (TP20_MM < DRY_SEASON_MM)
#   P       = M in 3 consecutive pentads
#   SEV     = mean over 3 pentads of |X|*M
#   BASE    = FD_INT*(1+SEV) where P, else 0
#   valid   : all inputs finite over j-ONSET_PENTADS .. j and not climatologically
#             frozen (ERA5-Land t2m climatology < FROZEN_T_C in any of the last
#             FROZEN_WINDOW pentads; frozen soil) -> else NaN (not 0)
# Groundwater terms (z on the same 14-window axis; observed GLDAS for j <= 4):
#   D = clip(-z, 0, GW_CAP)/GW_CAP ; T = clip(-(z_j - z_j-1), 0, cap)/cap
#   sources: aurora (Aurora-GW forecast), persistence (GLDAS at init held),
#            damped (GLDAS at init x r1^k), obs (GLDAS at the valid date, reference)
#   FDII_v = BASE_v*(1 + alpha*(w*D + (1-w)*T)) is formed in 07-09 from the cache.
# Alternative definition (R1): ALT = SM falls from >= SM40 (any of the previous
#   ALT_WINDOW pentads) to <= SM20.
# Persistence benchmark: ERA_P0_* = the ERA5-Land values at j = 4 (window ending
#   at init: days init-5..init-1), no look-ahead.
#
# Output: <OUT_ROOT>/6_FDII_Cache/ meta.npz, done.npy, <VAR>.npy float16 (init, lead, cell)
#         and (init, cell) for ERA_P0_*;  fdii_nc/FDII_<init>.nc (optional)
# =============================================================================
import os, sys, json, argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import timedelta
import numpy as np
from tqdm.auto import tqdm
sys.path.insert(0, os.path.dirname(os.path.abspath(globals().get("__file__", os.path.join(os.getcwd(), "_")))))
import fd_common as C
from fd_cache import COMPS, VARS_3D, VARS_2D

# =========================================================
# CONFIG
# =========================================================
LHF_SIGN = -1.0
SIGN = {"SM": -1, "TP": -1, "ET": -1, "VPD": +1}
THR = {"SM": "SM20", "TP": "TP20", "ET": "ET20", "VPD": "VPD80"}
N_ANTE = 5                     # observed windows P-4..P0
ONSET_GATE = "percentile"      # "percentile" (ON_<comp> of 05), "sigma" (MIN_INTENS) or None (off)
MIN_INTENS = 1.0               # sigma; used only with ONSET_GATE = "sigma"
ONSET_PENTADS = C.ONSET_PENTADS
ONSET_PCT_USE = int(os.environ.get("FDII_ONSET_PCT", 90))   # 90 = main run (ON_<comp>); 80 / 95 =
                               # sensitivity runs (ON80_/ON95_<comp> of 05), set via env FDII_ONSET_PCT
_on = "ON_" if ONSET_PCT_USE == 90 else f"ON{ONSET_PCT_USE}_"
ON_THR = {k: f"{_on}{k}" for k in ("SM", "TP", "ET", "VPD")}
INT_SCALE = "own"              # "own": FD_INT / SC_<comp> of 05 ; "z": raw z change
SC_THR = {"SM": "SC_SM", "TP": "SC_TP", "ET": "SC_ET", "VPD": "SC_VPD"}
SC_MIN = 0.1                   # floor of SC (z units): near-constant series (e.g. desert TP)
DRY_SEASON_MM = 1.0            # no TP drought flag where the climatological 20th percentile of the
                               # 5-day precipitation (TP20_MM of 05) is below this [mm per pentad]
Z_VARS = ("sm", "tp", "lhf", "vpd")
FROZEN_MASK = True
FROZEN_T_C = 0.0
FROZEN_WINDOW = 4
ALT_WINDOW = 4                 # SM from >= SM40 to <= SM20 within this many pentads
GW_CAP = 3.0
GW_SOURCES = ("aurora", "persistence", "damped")
WRITE_NC = False               # per-init NetCDF (lat/lon) of the S2S and ERA FDII
NC_ALPHA, NC_WSD, NC_GW = 0.2, 0.6, "aurora"    # GW settings used only for the NetCDF
N_WORKERS = min(48, os.cpu_count() or 1)                 # parallel workers

# ---- run control: which inits to compute (None = all) -------------------------
RUN_DATE_RANGE = None          # e.g. ("20170501", "20170610")
RUN_INITS = None               # e.g. ["20180503", "20180507"]; or a text file path
RUN_FILE_RANGE = None          # e.g. (0, 10): first 10 inits

NJ = N_ANTE + C.N_LEADS
J0 = N_ANTE                    # index of P1
_S = {}


def _load():
    """Per-process read-only state."""
    D = C.DIRS
    meta = json.load(open(os.path.join(D["std"], "meta.json")))
    _S["meta"] = meta
    _S["day0"], _S["day0_gw"] = C.to_date(meta["day0"]), C.to_date(meta["day0_gw"])
    _S["inits"] = meta["inits"]
    _S["z"] = {k: np.load(os.path.join(D["std"], f"{k}.npy"), mmap_mode="r") for k in
               [f"z_era_{v}" for v in Z_VARS] + [f"z_s2s_{v}" for v in Z_VARS] + ["z_gwobs", "z_gwfc"]}
    _S["thr"] = {k: np.load(os.path.join(D["threshold"], f"{k}.npy"), mmap_mode="r")
                 for k in ("SM20", "SM40", "TP20", "ET20", "VPD80", "TP20_MM") +
                 (tuple(ON_THR.values()) if ONSET_GATE == "percentile" else ()) +
                 (tuple(SC_THR.values()) if INT_SCALE == "own" else ())}
    _S["thr_years"] = json.load(open(os.path.join(D["threshold"], "meta.json")))["years"]
    _S["t2m_clim"] = np.load(os.path.join(D["std"], "t2m_clim_C.npy"), mmap_mode="r")
    _S["r1"] = np.load(os.path.join(D["std"], "gw_r1.npy"))
    _S["cap"] = json.load(open(os.path.join(D["std"], "gw_trend_cap.json")))["trend_cap"]
    _S["cache"] = {k: np.load(os.path.join(D["cache"], f"{k}.npy"), mmap_mode="r+") for k in VARS_3D + VARS_2D}


def window_ends(init):
    return [init + timedelta(days=5 * (j - N_ANTE + 1)) for j in range(NJ)]


def rows(arr, idx):
    """arr (day, cell) rows idx, NaN outside."""
    out = np.full((len(idx), arr.shape[1]), np.nan, np.float32)
    for i, d in enumerate(idx):
        if 0 <= d < arr.shape[0]:
            out[i] = arr[d]
    return out


def shift(a, k):
    out = np.full_like(a, np.nan)
    out[k:] = a[:-k]
    return out


def roll(a, n, fn):
    s = np.stack([shift(a, k) if k else a for k in range(n)])
    return fn(s, 0)


def components(z, ends):
    """z: dict var -> (NJ, cell). Returns X per component."""
    return {"SM": z["sm"], "TP": z["tp"], "ET": LHF_SIGN * z["lhf"],
            "VPD": z["vpd"]}


def thresholds(ends):
    yrs = _S["thr_years"]                       # reference years of 05 (own-year-out row inside them)
    yr = [yrs.index(d.year) if d.year in yrs else len(yrs) for d in ends]
    bn = [C.pentad_bin(d) for d in ends]
    return {k: np.stack([_S["thr"][k][y, b] for y, b in zip(yr, bn)]).astype(np.float32) for k in _S["thr"]}


def frozen(ends):
    t = np.stack([_S["t2m_clim"][C.doy365(d)] for d in ends])   # clim of the window ending d
    f = t < FROZEN_T_C
    out = f.copy()
    for k in range(1, FROZEN_WINDOW):
        out |= np.vstack([np.zeros((k, f.shape[1]), bool), f[:-k]])
    return out


def base_terms(X, th, fz):
    lag = ONSET_PENTADS if ONSET_GATE else 3
    base = {}
    allfin = np.ones(X["SM"].shape, bool)
    for k in COMPS:
        allfin &= np.isfinite(X[k])
    ok = allfin.copy()
    for k in range(1, lag + 1):                              # finite over j-lag .. j
        ok &= np.vstack([np.zeros((k, ok.shape[1]), bool), allfin[:-k]])
    if FROZEN_MASK:
        ok &= ~fz
    for k in COMPS:
        x, s = X[k], SIGN[k]
        with np.errstate(invalid="ignore"):
            d = s * (x - shift(x, 1))
            if INT_SCALE == "own":
                d = d / np.maximum(th[SC_THR[k]], SC_MIN)
            fi = np.maximum(roll(d, 3, np.max), 0)
            if ONSET_GATE == "percentile":
                fi = np.where(s * (x - shift(x, ONSET_PENTADS)) >= th[ON_THR[k]], fi, 0)
            elif ONSET_GATE == "sigma":
                fi = np.where(s * (x - shift(x, ONSET_PENTADS)) >= MIN_INTENS, fi, 0)
            m = (x > th[THR[k]]) if k == "VPD" else (x < th[THR[k]])
            if k == "TP" and DRY_SEASON_MM:
                m &= th["TP20_MM"] >= DRY_SEASON_MM            # dry season: no precipitation-deficit flag
            pers = roll(m.astype(np.float32), 3, np.sum) >= 3
            sev = roll(np.abs(np.where(m, x, 0)), 3, np.mean)
            b = np.where(pers, fi * (1 + sev), 0)
        base[k] = np.where(ok, np.maximum(b, 0), np.nan).astype(np.float32)
    # alternative definition
    x = X["SM"]
    with np.errstate(invalid="ignore"):
        hi = np.zeros(x.shape, bool)
        prior_fin = np.ones(x.shape, bool)
        for k in range(1, ALT_WINDOW + 1):
            xs, ts = shift(x, k), shift(th["SM40"], k)
            hi |= xs >= ts
            prior_fin &= np.isfinite(xs)
        alt = ((x <= th["SM20"]) & hi).astype(np.float32)
    alt[~(prior_fin & np.isfinite(x) & (~fz if FROZEN_MASK else True))] = np.nan
    return base, alt


def gw_DT(z):
    cap = _S["cap"]
    with np.errstate(invalid="ignore"):
        D = np.clip(-z, 0, GW_CAP) / GW_CAP
        T = np.clip(-(z - shift(z, 1)), 0, cap) / cap
    return D.astype(np.float32), T.astype(np.float32)


def do_init(i):
    if not _S:
        _load()
    s = _S["inits"][i]
    init = C.to_date(s)
    ends = window_ends(init)
    di = [C.day_index(d, _S["day0"]) for d in ends]
    dg = [C.day_index(d, _S["day0_gw"]) for d in ends]
    z = _S["z"]
    era = {v: rows(z[f"z_era_{v}"], di) for v in Z_VARS}
    s2s = {v: np.vstack([era[v][:N_ANTE], np.asarray(z[f"z_s2s_{v}"][i], np.float32)]) for v in era}
    th, fz = thresholds(ends), frozen(ends)
    b_era, alt_era = base_terms(components(era, ends), th, fz)
    b_s2s, alt_s2s = base_terms(components(s2s, ends), th, fz)
    # groundwater
    gobs = rows(z["z_gwobs"], dg)
    g0 = gobs[N_ANTE - 1]
    k = np.arange(1, C.N_LEADS + 1)[:, None]
    gw = {"aurora": np.vstack([gobs[:N_ANTE], np.asarray(z["z_gwfc"][i], np.float32)]),
          "persistence": np.vstack([gobs[:N_ANTE], np.repeat(g0[None], C.N_LEADS, 0)]),
          "damped": np.vstack([gobs[:N_ANTE], g0[None] * _S["r1"][None] ** k])}
    out3 = {}
    for kk in COMPS:
        out3[f"S2S_BASE_{kk}"] = b_s2s[kk][J0:]
        out3[f"ERA_BASE_{kk}"] = b_era[kk][J0:]
    for src, zz in gw.items():
        Dd, Tt = gw_DT(zz)
        out3[f"S2S_GWD_{src}"], out3[f"S2S_GWT_{src}"] = Dd[J0:], Tt[J0:]
    Do, To = gw_DT(gobs)
    out3["ERA_GWD_obs"], out3["ERA_GWT_obs"] = Do[J0:], To[J0:]
    out3["S2S_ALT_PCTDROP_FLAG"], out3["ERA_ALT_PCTDROP_FLAG"] = alt_s2s[J0:], alt_era[J0:]
    out2 = {f"ERA_P0_BASE_{kk}": b_era[kk][J0 - 1] for kk in COMPS}
    out2["ERA_P0_GWD_obs"], out2["ERA_P0_GWT_obs"] = Do[J0 - 1], To[J0 - 1]
    out2["ERA_P0_ALT_PCTDROP_FLAG"] = alt_era[J0 - 1]
    for k_, v in {**out3, **out2}.items():
        _S["cache"][k_][i] = v.astype(np.float16)
    if WRITE_NC:
        write_nc(s, ends, out3)
    stats = dict(init=s, era_valid=float(np.isfinite(out3["ERA_BASE_SM"]).mean()),
                 s2s_valid=float(np.isfinite(out3["S2S_BASE_SM"]).mean()),
                 era_sm_active=float(np.nanmean(out3["ERA_BASE_SM"] > 0)),
                 s2s_sm_active=float(np.nanmean(out3["S2S_BASE_SM"] > 0)))
    return i, stats


def write_nc(s, ends, out3):
    import xarray as xr
    from fd_cache import comb_from
    g = C.load_grid()
    ds = {}
    for who, gws in (("S2S", f"S2S_GW{{}}_{NC_GW}"), ("ERA", "ERA_GW{}_obs")):
        D, T = np.nan_to_num(out3[gws.format("D")]), np.nan_to_num(out3[gws.format("T")])
        mod = 1 + NC_ALPHA * (NC_WSD * D + (1 - NC_WSD) * T)
        comb, fdii = comb_from({k: out3[f"{who}_BASE_{k}"] for k in COMPS}, mod)
        ds[f"{who}_FDII_COMB"] = comb
        for k in COMPS:
            ds[f"{who}_FDII_{k}"] = fdii[k]
        ds[f"{who}_ALT_FLAG"] = out3[f"{who}_ALT_PCTDROP_FLAG"]
    vt = np.array(ends[J0:], dtype="datetime64[D]")
    x = xr.Dataset({k: (("lead", "lat", "lon"), C.to_grid(v, g["cells"])) for k, v in ds.items()},
                   coords={"lead": np.arange(1, C.N_LEADS + 1), "lat": C.LAT, "lon": C.LON,
                           "valid_time": ("lead", vt)},
                   attrs={"init": s, "gw": f"{NC_GW} alpha={NC_ALPHA} w={NC_WSD}"})
    enc = {k: {"zlib": True, "complevel": 4} for k in ds}
    x.to_netcdf(os.path.join(C.DIRS["fdii_nc"], f"FDII_{s}.nc"), encoding=enc)


def select(inits, args):
    sel = list(range(len(inits)))
    rng = args.date_range or RUN_DATE_RANGE
    lst = args.inits or RUN_INITS
    fr = args.file_range or RUN_FILE_RANGE
    if rng:
        sel = [i for i in sel if rng[0] <= inits[i] <= rng[1]]
    if lst:
        if isinstance(lst, str):
            lst = open(lst).read().split()          # one per line or space-separated
        lst = set(lst)
        sel = [i for i in sel if inits[i] in lst]
    if fr:
        sel = sel[fr[0]:fr[1]]
    return sel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date-range", nargs=2)
    ap.add_argument("--inits", help="text file with one YYYYMMDD per line")
    ap.add_argument("--file-range", nargs=2, type=int)
    args, _ = ap.parse_known_args()
    C.ensure_dirs()
    D = C.DIRS["cache"]
    tm = json.load(open(os.path.join(C.DIRS["threshold"], "meta.json")))
    if ONSET_GATE == "percentile" and tm.get("onset_pentads") != ONSET_PENTADS:
        raise SystemExit(f"05 onset thresholds were made for {tm.get('onset_pentads')} pentads, "
                         f"06 uses {ONSET_PENTADS}: rerun 05")
    C.guard_config(D, dict(LHF_SIGN=LHF_SIGN, THR=THR, N_ANTE=N_ANTE, MIN_INTENS=MIN_INTENS,
                           ONSET_GATE=ONSET_GATE, ON_THR=ON_THR, ONSET_PCT_USE=ONSET_PCT_USE, INT_SCALE=INT_SCALE, SC_MIN=SC_MIN, DRY_SEASON_MM=DRY_SEASON_MM,  Z_VARS=Z_VARS,
                           ONSET_PENTADS=ONSET_PENTADS, FROZEN_MASK=FROZEN_MASK, FROZEN_T_C=FROZEN_T_C,
                           FROZEN_WINDOW=FROZEN_WINDOW, ALT_WINDOW=ALT_WINDOW, GW_CAP=GW_CAP, REGION=C.REGION))
    meta = json.load(open(os.path.join(C.DIRS["std"], "meta.json")))
    inits = meta["inits"]
    g = C.load_grid()
    n, nc = len(inits), g["cells"].size
    if not os.path.exists(os.path.join(D, "meta.npz")):
        vt = np.array([[np.datetime64(C.to_date(s) + timedelta(days=5 * (k + 1)), "D") for k in range(C.N_LEADS)]
                       for s in inits])
        np.savez(os.path.join(D, "meta.npz"), inits=np.array(inits), valid_time=vt, lat=g["lat"], lon=g["lon"],
                 cells=g["cells"], shape2d=np.array(C.SHAPE2D), grid_lat=C.LAT, grid_lon=C.LON)
        for k in VARS_3D:
            a = np.lib.format.open_memmap(os.path.join(D, f"{k}.npy"), "w+", np.float16, (n, C.N_LEADS, nc))
            a[:] = np.nan; a.flush(); del a
        for k in VARS_2D:
            a = np.lib.format.open_memmap(os.path.join(D, f"{k}.npy"), "w+", np.float16, (n, nc))
            a[:] = np.nan; a.flush(); del a
        np.save(os.path.join(D, "done.npy"), np.zeros(n, bool))
    done = np.load(os.path.join(D, "done.npy"))
    todo = [i for i in select(inits, args) if not done[i]]
    print(f"Inits: {n} | selected to do: {len(todo)} | land cells: {nc:,}")
    stats = []
    with ProcessPoolExecutor(min(N_WORKERS, max(len(todo), 1))) as ex:
        for i, st in tqdm(ex.map(do_init, todo), total=len(todo), desc="FDII inits", unit="init"):
            done[i] = True; stats.append(st)
            np.save(os.path.join(D, "done.npy"), done)
    if stats:
        import pandas as pd
        df = pd.DataFrame(stats)
        f = os.path.join(D, "init_stats.csv")
        df.to_csv(f, mode="a", header=not os.path.exists(f), index=False)
        print(df[["era_valid", "s2s_valid", "era_sm_active", "s2s_sm_active"]].mean().round(4).to_string())
    print(f"Done: {int(done.sum())}/{n} inits in {D}")


if __name__ == "__main__":
    main()
