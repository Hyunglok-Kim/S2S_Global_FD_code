# =============================================================================
# 05  DROUGHT THRESHOLDS from the standardized ERA5-Land windows (04)
# =============================================================================
# For every land cell, calendar pentad bin b (0..72) and year y:
#   thr[y, b] = percentile of z_obs over the windows ending in bins b +- POOL_BINS
#               of the reference years CLIM_YEARS = 1986-2015 , leaving
#               out year y (rows 0..29 = 1986..2015, used for valid dates inside
#               the base period); last row = all 30 years (used for 2016-2025).
#   TP20_MM    : 20th percentile of the raw 5-day precipitation total [mm]
#                (ERA5-Land, same windows and pooling). 06 sets no TP drought flag
#                where it is < DRY_SEASON_MM (dry season: >= 20% of pentads have
#                (almost) no rain, so a "deficit" below TP20 is drizzle noise).
#   SC_<comp>  : scale of the 1-pentad change X(D) - X(D-5), robust SD
#                = (P84 - P16)/2, same pooling; 06 divides the intensification
#                s*dX by it, so every component's FD_INT is in units of its own
#                typical pentad change (raw z changes are ~3.5x larger for TP and
#                ET than for SM, which let them dominate FDII_C).
# leave-one-year-out is contiguous in time across 31 Dec / 1 Jan (the
#   left-out block = the windows within +- POOL_BINS of the target date, also
#   when they fall in the neighbouring year).
# Empirical percentiles are used, so no normality is assumed (R2: the pentad
# precipitation z is skewed; a fixed z = -0.84 would not be its 20th percentile).
#   SM20, SM40 : soil moisture (z_sm)              -> drought: SM < SM20; ALT uses SM40
#   TP20       : precipitation (z_tp)              -> TP < TP20
#   ET20       : evapotranspiration ET = LHF_SIGN*z_lhf  -> ET < ET20
#   VPD80      : VPD (z of the physical VPD es(T) - es(Td), from 04) -> VPD > VPD80
#   ON_<comp>  : onset gate. Percentile ONSET_PCT of the drying change
#                s*(X(D) - X(D - 5*ONSET_PENTADS days)) of each component
#                (s = -1 SM, TP, ET; +1 VPD), same pooling and years. 06 keeps
#                an onset only where the change reaches it, i.e. the 4-pentad
#                drying is in the top (100 - ONSET_PCT)% of that cell's and
#                season's changes, equally strict for every component (a fixed
#                1 sigma was ~1.3 SD of the 4-pentad change for SM but ~0.7 SD
#                for TP and ET, which passed on ordinary pentad-to-pentad noise).
# Output: <OUT_ROOT>/5_Thresholds/<NAME>.npy  float32 (n_years+1, 73, cell)
# =============================================================================
import os, sys, json
from concurrent.futures import ProcessPoolExecutor
from datetime import timedelta
import numpy as np
from tqdm.auto import tqdm
sys.path.insert(0, os.path.dirname(os.path.abspath(globals().get("__file__", os.path.join(os.getcwd(), "_")))))
import fd_common as C

# =========================================================
# CONFIG
# =========================================================
LHF_SIGN = -1.0               # ECMWF slhf: evaporation is negative -> ET anomaly = -z_lhf
THRESHOLDS = {                # name: (variable, percentile)
    "SM20": ("sm", 20), "SM40": ("sm", 40), "TP20": ("tp", 20),
    "ET20": ("et", 20), "VPD80": ("vpd", 80)}
ONSET_PCT = 90                # onset gate percentile of the drying change 
ONSET_SIGN = {"sm": -1, "tp": -1, "et": -1, "vpd": +1}     # drying direction per component
ONSET_NAMES = {"sm": "ON_SM", "tp": "ON_TP", "et": "ON_ET", "vpd": "ON_VPD"}
THRESHOLDS.update({name: (f"d_{v}", ONSET_PCT) for v, name in ONSET_NAMES.items()})
THRESHOLDS["TP20_MM"] = ("tpmm", 20)   # raw 5-day precipitation percentile (dry-season mask in 06)
ONSET_PCTS_SENS = (80, 95)    # extra onset-gate percentiles for the sensitivity runs : ON<p>_<comp>
for _p in ONSET_PCTS_SENS:
    THRESHOLDS.update({f"ON{_p}_{name[3:]}": (f"d_{v}", _p) for v, name in ONSET_NAMES.items()})
SCALE_PCTS = (16, 84)         # robust SD of the 1-pentad change = (P84 - P16)/2 
SCALE_NAMES = {"sm": "SC_SM", "tp": "SC_TP", "et": "SC_ET", "vpd": "SC_VPD"}
POOL_BINS = 2                 # pentad bin +- 2 (25 days of window ends per year)
LEAVE_ONE_YEAR_OUT = True
CLIM_YEARS = C.CLIM_YEARS    # 1986-2015
CHUNK = 5000
N_WORKERS = min(64, os.cpu_count() or 1)                # parallel workers (~1-2 GB each)


def series(name, c0, c1):
    if name.startswith(("d_", "d1_")):             # drying change over ONSET_PENTADS / 1 pentad
        v = name.split("_", 1)[1]
        lag = C.PENTAD * (C.ONSET_PENTADS if name.startswith("d_") else 1)
        X = series(v, c0, c1)
        out = np.full_like(X, np.nan)
        out[lag:] = ONSET_SIGN[v] * (X[lag:] - X[:-lag])
        return out
    if name == "tpmm":                             # raw 5-day total, days D-5..D-1 (as 04)
        X = C.read_cols(os.path.join(C.DIRS["era_daily"], "tp.npy"), c0, c1).astype(np.float64)
        ok = np.isfinite(X)
        cs = np.concatenate([np.zeros((1, X.shape[1])), np.cumsum(np.where(ok, X, 0), 0)])
        cn = np.concatenate([np.zeros((1, X.shape[1])), np.cumsum(ok, 0)])
        W = np.full(X.shape, np.nan, np.float32)
        W[5:] = np.where(cn[5:-1] - cn[:-6] == 5, cs[5:-1] - cs[:-6], np.nan)
        return W
    z = lambda v: C.read_cols(os.path.join(C.DIRS["std"], f"z_era_{v}.npy"), c0, c1).astype(np.float32)
    if name == "et":
        return LHF_SIGN * z("lhf")
    if name == "vpd":
        return z("vpd")
    return z(name)


def nanpct(X, pcts):
    """Same as np.nanpercentile(X, p, axis=0) (method 'linear') for each p in pcts,
    vectorized over columns: sort once (NaN last), interpolate at (n-1)*p/100."""
    S = np.sort(X, axis=0)
    n = np.isfinite(X).sum(0)
    out = []
    for p in pcts:
        h = (n - 1) * (p / 100.0)
        lo = np.clip(np.floor(h).astype(int), 0, max(X.shape[0] - 1, 0))
        hi = np.clip(lo + 1, 0, max(X.shape[0] - 1, 0))
        a = np.take_along_axis(S, lo[None], 0)[0]
        b = np.take_along_axis(S, hi[None], 0)[0]
        f = h - np.floor(h)
        v = np.where(hi <= n - 1, a + (b - a) * f, a)
        v = np.where(n > 0, v, np.nan)
        out.append(v.astype(np.float32))
    return out


def do_chunk(args):
    c0, c1 = args
    years = CLIM_YEARS
    meta = json.load(open(os.path.join(C.DIRS["std"], "meta.json")))
    n_days = meta["n_days"]
    day0 = C.to_date(meta["day0"])
    dates = [day0 + timedelta(days=d) for d in range(n_days)]
    yr = np.array([d.year for d in dates]); bn = np.array([C.pentad_bin(d) for d in dates])
    base = np.isin(yr, years)                       # only reference-period windows
    byvar = {}                                      # variable -> [(name, pct)]
    for name, (var, pct) in THRESHOLDS.items():
        byvar.setdefault(var, []).append((name, pct))
    for v, name in SCALE_NAMES.items():             # (P16, P84) -> robust SD below
        byvar.setdefault(f"d1_{v}", []).extend([(f"{name}_lo", SCALE_PCTS[0]), (f"{name}_hi", SCALE_PCTS[1])])
    for var, items in byvar.items():
        X = series(var, c0, c1)
        outs = {name: np.full((len(years) + 1, 73, c1 - c0), np.nan, np.float32) for name, _ in items}
        pcts = [p for _, p in items]
        for b in range(73):
            near = np.minimum(np.abs(bn - b), 73 - np.abs(bn - b)) <= POOL_BINS
            sel = np.flatnonzero(near & base)
            Xs, ys = X[sel], yr[sel]
            tc = ys * 73 + bn[sel]                  # continuous pentad index (contiguous across years)
            for i, y in enumerate(years):
                m = np.abs(tc - (y * 73 + b)) > POOL_BINS if LEAVE_ONE_YEAR_OUT else np.ones(ys.size, bool)
                for (name, _), v in zip(items, nanpct(Xs[m], pcts)):
                    outs[name][i, b] = v
            for (name, _), v in zip(items, nanpct(Xs, pcts)):
                outs[name][-1, b] = v
        for v, name in SCALE_NAMES.items():         # robust SD from the two percentiles
            if f"{name}_lo" in outs:
                outs[name] = (outs.pop(f"{name}_hi") - outs.pop(f"{name}_lo")) / 2.0
        for name, out in outs.items():
            C.write_cols(os.path.join(C.DIRS["threshold"], f"{name}.npy"), c0, out)
    return c0


def main():
    C.ensure_dirs()
    D = C.DIRS["threshold"]
    C.guard_config(D, dict(LHF_SIGN=LHF_SIGN, THRESHOLDS=THRESHOLDS, POOL_BINS=POOL_BINS,
                           LEAVE_ONE_YEAR_OUT=LEAVE_ONE_YEAR_OUT, YEARS=CLIM_YEARS, REGION=C.REGION,
                           ONSET_PCT=ONSET_PCT, ONSET_PENTADS=C.ONSET_PENTADS,
                           SCALE_PCTS=SCALE_PCTS, LOYO="contiguous",
                           ONSET_PCTS_SENS=ONSET_PCTS_SENS))
    cells = C.load_grid()["cells"]
    for name in list(THRESHOLDS) + list(SCALE_NAMES.values()):
        f = os.path.join(D, f"{name}.npy")
        if not os.path.exists(f):
            a = np.lib.format.open_memmap(f, "w+", np.float32, (len(CLIM_YEARS) + 1, 73, cells.size))
            a[:] = np.nan; a.flush(); del a
    done_f = os.path.join(D, "done_chunks.json")
    done = set(json.load(open(done_f))) if os.path.exists(done_f) else set()
    chunks = [(c, min(c + CHUNK, cells.size)) for c in range(0, cells.size, CHUNK) if c not in done]
    with ProcessPoolExecutor(N_WORKERS) as ex:
        for c0 in tqdm(ex.map(do_chunk, chunks), total=len(chunks), desc="Thresholds (cell chunks)", unit="chunk"):
            done.add(c0); json.dump(sorted(done), open(done_f, "w"))
    json.dump({"years": CLIM_YEARS, "rows": "reference year (leave-one-year-out) ..., last = all reference years",
               "bins": "pentad bin of the window end date, (doy-1)//5 capped at 72",
               "onset_pct": ONSET_PCT, "onset_pcts_sens": list(ONSET_PCTS_SENS),
               "onset_pentads": C.ONSET_PENTADS},
              open(os.path.join(D, "meta.json"), "w"), indent=1)
    for name in list(THRESHOLDS) + list(SCALE_NAMES.values()):
        a = np.load(os.path.join(D, f"{name}.npy"), mmap_mode="r")
        print(f"  {name:6s} median over cells/bins (all-years row): {np.nanmedian(a[-1]):+.3f}")
    print("Done:", D)


if __name__ == "__main__":
    main()
