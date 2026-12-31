# =============================================================================
# 02  ECMWF S2S (raw GRIB, control forecast, 1.5 deg) -> pentads on land cells
# =============================================================================
# Raw input: RAW_S2S/<folder>/ECMWF_<folder>_<YYYYMM>.grib (folders in SOURCES), all
# Monday/Thursday initializations of the month. GRIB_dataType = "cf": the
# CONTROL forecast (number 0), not an ensemble mean.
#
# Pentad k (k = 1..9) covers forecast days 5k-4..5k, i.e. calendar days
# init+5k-5 .. init+5k-1; its "valid end" is init + 5k days (same convention
# as the ERA5 windows in 04).
#   tp   : accumulated from init (6-hourly steps): P_k = A(120k h) - A(120(k-1) h)  [mm]
#          (the earlier pipeline summed the accumulated 6-h values over each day
#           before differencing, which gave ~4x the precipitation)
#   lhf  : slhf accumulated from init (daily steps): (A(5k d) - A(5(k-1) d)) / (5*86400) [W m-2]
#   t2m, td : daily means (step d = mean over day d) -> mean of days 5k-4..5k [K]
#   sm   : sm100 (0-100 cm, kg m-3) / 1000 -> m3 m-3, mean of days 5k-4..5k
#   vpd  : daily VPD = es(T) - es(Td) [kPa] from the daily-mean t2m and
#          td of the same day (C.vpd_kpa, as for ERA5-Land in 04) -> mean of days 5k-4..5k
# Leg splice (SPLICE_RULES): until ECMWF CY48r1 (inits < 27 Jun 2023)
#   the extended range continued at lower resolution from day D (D = 11 for
#   inits before CY41r2, 8 Mar 2016; D = 16 after). In the raw daily fields
#   sm100 shifts by ~10x its normal day-to-day change at day D-1 -> D (partly
#   back at D -> D+1), the day-D slhf flux spikes (~+20 W m-2) and ~275 coastal
#   coarse cells change land/sea status; t2m, td and tp show no jump. For those inits:
#   sm : days >= D+1 shifted so that day D+1 continues the day D-3..D-1
#        tendency, day D = midpoint of days D-1 and D+1 (per init and coarse
#        cell); coarse cells missing in either leg are set missing for the
#        whole forecast (same nearest-neighbour fill at every lead)
#   lhf: day-D flux replaced by the mean of days D-1 and D+1 (accumulation
#        adjusted from day D on)
# Also written : <v>_d1.npy (init, cell) for v in D1_VARS = the S2S
#   value on forecast day 1 (sm: state, lhf: day-1 mean flux), the model's own
#   initial state used by 04 to correct the ERA5-Land -> S2S join.
# Regridding: coarse-grid NaN (ocean) filled by the nearest value, then bilinear
# to the land cells of 01 (1_Grid/grid.npz).
#
# Output: <OUT_ROOT>/2_S2S_Pentads/{sm,tp,t2m,td,lhf,vpd}.npy  float32 (init, lead, cell)
#         sm_d1.npy, lhf_d1.npy (init, cell), inits.npy (YYYYMMDD strings), done_months.npy
# =============================================================================
import os, sys, glob
from concurrent.futures import ProcessPoolExecutor
from datetime import timedelta
import numpy as np
import xarray as xr
from tqdm.auto import tqdm
sys.path.insert(0, os.path.dirname(os.path.abspath(globals().get("__file__", os.path.join(os.getcwd(), "_")))))
import fd_common as C

# =========================================================
# CONFIG
# =========================================================
SOURCES = {   # our name: (folder, GRIB variable)
    "tp": ("tp_6haccum", "tp"), "lhf": ("lhf_dailyaccum", "slhf"), "t2m": ("t2m_dailymean", "t2m"),
    "td": ("td2m_dailymean", "d2m"), "sm": ("sm100_dailymean", "sm100")}
VARS = ["sm", "tp", "t2m", "td", "lhf"]
DERIVED = {"vpd": ("t2m", "td")}      # daily VPD (kPa) from daily t2m, td 
OUT_VARS = VARS + list(DERIVED)
D1_VARS = ["sm", "lhf"]               # day-1 values for the initial-state correction in 04
N_WORKERS = min(16, os.cpu_count() or 1)
SPLICE_RULES = [("20160308", 11), ("20230627", 16)]   # (inits before this date, first low-resolution day); [] = off
CFGRIB = {"indexpath": ""}


def grib(var, ym):
    folder, _ = SOURCES[var]
    return os.path.join(C.RAW_S2S, folder, f"ECMWF_{folder}_{ym}.grib")


def months():
    return [f"{y}{m:02d}" for y in C.S2S_YEARS for m in range(1, 13)]


def scan(ym):
    """Initialization dates in a month (from the TP file)."""
    f = grib("tp", ym)
    if not os.path.exists(f):
        return ym, []
    with xr.open_dataset(f, engine="cfgrib", backend_kwargs=CFGRIB) as ds:
        return ym, [C.to_date(t).strftime("%Y%m%d") for t in ds["time"].values]


_W = None


def _init(cells):
    global _W
    la, lo = np.meshgrid(C.LAT, C.LON, indexing="ij")
    src_lat = np.linspace(90, -90, 121)
    src_lon = np.arange(0, 360, 1.5)
    _W = C.bilinear_weights(src_lat, src_lon, la.ravel()[cells], lo.ravel()[cells])


def step_index(steps, hours):
    h = (steps / np.timedelta64(1, "h")).astype(int)
    pos = {v: i for i, v in enumerate(h)}
    return [pos.get(x) for x in hours]


def splice_day(init):
    """First low-resolution forecast day for an init (YYYYMMDD), None = no leg change."""
    for until, day in SPLICE_RULES:
        if init < until:
            return day
    return None


def splice(var, x, steps, d):
    """x (step, lat, lon) float64 raw values of one init -> copy spliced at day d."""
    x = x.copy()
    if var == "sm":
        i13, i15, i16, i17 = step_index(steps, [24 * (d - 3), 24 * (d - 1), 24 * d, 24 * (d + 1)])
        if None in (i13, i15, i16, i17):
            return x
        t = (x[i15] - x[i13]) / 2.0                       # leg-A daily tendency
        off = x[i17] - (x[i15] + 2.0 * t)
        late = np.array([i for i, h in enumerate((steps / np.timedelta64(1, "h")).astype(int)) if h >= 24 * (d + 1)])
        x[late] -= off[None]
        x[i16] = 0.5 * (x[i15] + x[i17])
        both = np.isfinite(x[i15]) & np.isfinite(x[i17])      # land in both legs
        x[:, ~both] = np.nan
    elif var == "lhf":                                    # accumulated: A(day)
        a14, a15, a16, a17 = step_index(steps, [24 * (d - 2), 24 * (d - 1), 24 * d, 24 * (d + 1)])
        if None in (a14, a15, a16, a17):
            return x
        f15, f16, f17 = x[a15] - x[a14], x[a16] - x[a15], x[a17] - x[a16]
        excess = f16 - 0.5 * (f15 + f17)
        late = np.array([i for i, h in enumerate((steps / np.timedelta64(1, "h")).astype(int)) if h >= 24 * d])
        x[late] -= excess[None]
    return x


def pentads(var, da, sday=None):
    """da: (step, lat, lon) one init -> (9, lat, lon) pentad fields (raw units)."""
    steps = da["step"].values
    out = np.full((C.N_LEADS,) + da.shape[1:], np.nan, np.float32)
    x = da.values.astype(np.float64)
    if sday and var in ("sm", "lhf"):
        x = splice(var, x, steps, sday)
    for k in range(1, C.N_LEADS + 1):
        if var in ("tp", "lhf"):
            i0, i1 = step_index(steps, [120 * (k - 1), 120 * k])
            if i0 is None or i1 is None:
                continue
            d = x[i1] - x[i0]
            out[k - 1] = np.maximum(d, 0) if var == "tp" else d / (5 * 86400.0)
        else:
            idx = step_index(steps, [24 * d for d in range(5 * k - 4, 5 * k + 1)])
            if any(i is None for i in idx):
                continue
            out[k - 1] = x[idx].mean(0) / (1000.0 if var == "sm" else 1.0)
    d1 = None
    if var == "sm":
        i1 = step_index(steps, [24])[0]
        d1 = (x[i1] / 1000.0).astype(np.float32) if i1 is not None else None
    elif var == "lhf":                                   # day-1 mean flux, same units as the pentads
        i0, i1 = step_index(steps, [0, 24])
        d1 = ((x[i1] - x[i0]) / 86400.0).astype(np.float32) if None not in (i0, i1) else None
    return out, d1


def do_month(args):
    ym, pos = args                     # pos: {init YYYYMMDD: row}
    out_dir = C.DIRS["s2s_pentad"]
    mm = {v: np.load(os.path.join(out_dir, f"{v}.npy"), mmap_mode="r+") for v in OUT_VARS}
    mm_d1 = {v: np.load(os.path.join(out_dir, f"{v}_d1.npy"), mmap_mode="r+") for v in D1_VARS}
    missing = []
    for v in VARS:
        f = grib(v, ym)
        if not os.path.exists(f):
            missing.append(f"{v}:{ym}"); continue
        with xr.open_dataset(f, engine="cfgrib", backend_kwargs=CFGRIB) as ds:
            da_all = ds[SOURCES[v][1]]
            for ti, t in enumerate(ds["time"].values):
                s = C.to_date(t).strftime("%Y%m%d")
                if s not in pos:
                    continue
                p, d1 = pentads(v, da_all.isel(time=ti), splice_day(s))
                for k in range(C.N_LEADS):
                    mm[v][pos[s], k] = C.apply_weights(_W, C.nearest_fill(p[k]), 0.5) \
                        if np.isfinite(p[k]).any() else np.nan
                if v in mm_d1 and d1 is not None and np.isfinite(d1).any():
                    mm_d1[v][pos[s]] = C.apply_weights(_W, C.nearest_fill(d1), 0.5)
    for v, (va, vb) in DERIVED.items():                 # VPD from the daily t2m and td fields
        fa, fb = grib(va, ym), grib(vb, ym)
        if not (os.path.exists(fa) and os.path.exists(fb)):
            missing.append(f"{v}:{ym}"); continue
        with xr.open_dataset(fa, engine="cfgrib", backend_kwargs=CFGRIB) as dsa, \
                xr.open_dataset(fb, engine="cfgrib", backend_kwargs=CFGRIB) as dsb:
            ta, tb = dsa[SOURCES[va][1]], dsb[SOURCES[vb][1]]
            tb_pos = {C.to_date(t).strftime("%Y%m%d"): i for i, t in enumerate(dsb["time"].values)}
            for ti, t in enumerate(dsa["time"].values):
                s = C.to_date(t).strftime("%Y%m%d")
                if s not in pos or s not in tb_pos:
                    continue
                a_ = ta.isel(time=ti)
                b_ = tb.isel(time=tb_pos[s]).sel(step=a_["step"].values)     # same days
                p, _ = pentads(v, a_.copy(data=C.vpd_kpa(a_.values, b_.values)))
                for k in range(C.N_LEADS):
                    mm[v][pos[s], k] = C.apply_weights(_W, C.nearest_fill(p[k]), 0.5) \
                        if np.isfinite(p[k]).any() else np.nan
    for a in mm.values():
        a.flush()
    for a in mm_d1.values():
        a.flush()
    return ym, missing


def main():
    C.ensure_dirs()
    out_dir = C.DIRS["s2s_pentad"]
    C.guard_config(out_dir, dict(YEARS=C.S2S_YEARS, REGION=C.REGION, SOURCES=SOURCES,
                                  SPLICE_RULES=SPLICE_RULES, DERIVED=DERIVED, D1_VARS=D1_VARS))
    cells = C.load_grid()["cells"]
    ifile = os.path.join(out_dir, "inits.npy")
    if os.path.exists(ifile):
        inits = list(np.load(ifile))
    else:
        with ProcessPoolExecutor(N_WORKERS) as ex:
            res = list(tqdm(ex.map(scan, months()), total=len(months()), desc="Scan GRIB inits", unit="month"))
        inits = sorted({s for _, lst in res for s in lst})
        np.save(ifile, np.array(inits))
        for v in OUT_VARS:
            a = np.lib.format.open_memmap(os.path.join(out_dir, f"{v}.npy"), "w+", np.float32,
                                          (len(inits), C.N_LEADS, cells.size))
            a[:] = np.nan; a.flush(); del a
        for v in D1_VARS:
            a = np.lib.format.open_memmap(os.path.join(out_dir, f"{v}_d1.npy"), "w+", np.float32,
                                          (len(inits), cells.size))
            a[:] = np.nan; a.flush(); del a
        np.save(os.path.join(out_dir, "done_months.npy"), np.array([], dtype=str))
    print(f"S2S inits: {len(inits)} ({inits[0]} .. {inits[-1]}) | land cells: {cells.size:,}")
    done = set(np.load(os.path.join(out_dir, "done_months.npy")).tolist())
    row = {s: i for i, s in enumerate(inits)}
    todo = [ym for ym in months() if ym not in done]
    jobs = [(ym, {s: row[s] for s in inits if s.startswith(ym)}) for ym in todo]
    with ProcessPoolExecutor(N_WORKERS, initializer=_init, initargs=(cells,)) as ex:
        for ym, missing in tqdm(ex.map(do_month, jobs), total=len(jobs), desc="S2S months", unit="month"):
            if missing:
                tqdm.write(f"⚠️ missing GRIB: {missing}")
            done.add(ym)
            np.save(os.path.join(out_dir, "done_months.npy"), np.array(sorted(done)))
    print("Done:", out_dir)


if __name__ == "__main__":
    main()
