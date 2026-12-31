# =============================================================================
# 03  GROUNDWATER (raw) -> land cells
# =============================================================================
# Raw inputs ($S2S_FD_DATA/raw):
#   <YYYY>/<YYYY.MM.DD>/GWS_<YYYYMMDD>_00_resampled.nc   GLDAS-GRACE GWS (mm),
#       00 UTC state, 0.25 deg (lat 90..-90, lon -180..179.75), 2003-02 .. 2025-11
#   forecast/<YYYY>_groundwater_prediction.nc            Aurora-conditioned GW
#       forecast, gws(I, lead, lat, lon), I = Mon/Thu init 00 UTC, lead = 0..45
#       daily 00 UTC states (lead 0 = observed state at init), 0.25 deg
#       (lat 90..-89.75, lon 0..359.75)
#
# A pentad window ending on D (ERA days D-5..D-1) is represented by the mean of
# the 00 UTC GW states at the END of those days, D-4 .. D. For forecast pentad k
# (D = init + 5k) these are leads 5k-4 .. 5k, as in the earlier gw_pentad files.
#
# Output: <OUT_ROOT>/3_GW_Pentads/gw_obs_daily.npy  float32 (day, cell), day 0 = 2003-02-01
#         <OUT_ROOT>/3_GW_Pentads/gw_fc.npy         float32 (init, lead, cell), inits of 02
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
DAILY_HOUR = "00"            # GLDAS file of the 00 UTC state (matches the forecast)
N_WORKERS = min(16, os.cpu_count() or 1)
_CELLS = None


def _init(cells):
    global _CELLS
    _CELLS = cells


def cell_rc(cells):
    la, lo = np.meshgrid(C.LAT, C.LON, indexing="ij")
    return la.ravel()[cells], lo.ravel()[cells]


def daily_file(d):
    return os.path.join(C.RAW_GW_DAILY, f"{d:%Y}", f"{d:%Y.%m.%d}", f"GWS_{d:%Y%m%d}_{DAILY_HOUR}_resampled.nc")


def do_days(days):
    out = os.path.join(C.DIRS["gw"], "gw_obs_daily.npy")
    mm = np.load(out, mmap_mode="r+")
    lat_c, lon_c = cell_rc(_CELLS)
    n_missing = 0
    for d in days:
        f = daily_file(d)
        if not os.path.exists(f):
            n_missing += 1; continue
        with xr.open_dataset(f) as ds:
            a = ds["GWS_tavg"].isel(time=0)
            lat, lon = a["lat"].values, a["lon"].values
            r = np.rint((lat[0] - lat_c) / (lat[0] - lat[1])).astype(int)     # lat descending
            c = np.rint((lon_c - lon[0]) / (lon[1] - lon[0])).astype(int) % lon.size
            mm[(d - C.DAY0_GW).days] = a.values[r, c].astype(np.float32)
    mm.flush()
    return len(days), n_missing


def do_fc_year(args):
    path, pos = args                       # pos: {init: row}
    out = os.path.join(C.DIRS["gw"], "gw_fc.npy")
    mm = np.load(out, mmap_mode="r+")
    lat_c, lon_c = cell_rc(_CELLS)
    n = 0
    with xr.open_dataset(path) as ds:
        lat, lon = ds["lat"].values, ds["lon"].values
        r = np.rint((lat[0] - lat_c) / (lat[0] - lat[1])).astype(int)
        c = np.rint(((lon_c % 360) - lon[0]) / (lon[1] - lon[0])).astype(int) % lon.size
        ok = (r >= 0) & (r < lat.size)
        r = np.clip(r, 0, lat.size - 1)
        if C.REGION is not None:                       # read only the rows/cols needed
            rs, cs = slice(r.min(), r.max() + 1), slice(c.min(), c.max() + 1)
            r, c = r - rs.start, c - cs.start
        else:
            rs, cs = slice(None), slice(None)
        inits = [C.to_date(t).strftime("%Y%m%d") for t in ds["I"].values]
        for i, s in enumerate(inits):
            if s not in pos:
                continue
            g = ds["gws"].isel(I=i, lead=slice(1, 5 * C.N_LEADS + 1), lat=rs, lon=cs).values   # leads 1..45
            g = g[:, r, c].reshape(C.N_LEADS, 5, -1).mean(1).astype(np.float32)
            g[:, ~ok] = np.nan
            mm[pos[s]] = g
            n += 1
    mm.flush()
    return os.path.basename(path), n


def main():
    C.ensure_dirs()
    out_dir = C.DIRS["gw"]
    C.guard_config(out_dir, dict(DAILY_HOUR=DAILY_HOUR, REGION=C.REGION, GW_START=C.GW_START, GW_END=C.GW_END))
    cells = C.load_grid()["cells"]
    inits = list(np.load(os.path.join(C.DIRS["s2s_pentad"], "inits.npy")))

    # ---- GLDAS daily observations ------------------------------------------------
    n_days = (C.GW_END - C.GW_START).days + 1
    f_obs = os.path.join(out_dir, "gw_obs_daily.npy")
    if not os.path.exists(os.path.join(out_dir, "done_obs")):
        a = np.lib.format.open_memmap(f_obs, "w+", np.float32, (n_days, cells.size)); a[:] = np.nan; a.flush(); del a
        days = [C.GW_START + timedelta(days=i) for i in range(n_days)]
        chunks = [days[i:i + 60] for i in range(0, n_days, 60)]
        miss = 0
        with ProcessPoolExecutor(N_WORKERS, initializer=_init, initargs=(cells,)) as ex:
            for n, m in tqdm(ex.map(do_days, chunks), total=len(chunks), desc="GLDAS daily", unit="60 days"):
                miss += m
        open(os.path.join(out_dir, "done_obs"), "w").write(f"{n_days} days, {miss} missing files")
        print(f"GLDAS daily: {n_days} days, {miss} missing files")

    # ---- Aurora GW forecast pentads -------------------------------------------------
    f_fc = os.path.join(out_dir, "gw_fc.npy")
    if not os.path.exists(os.path.join(out_dir, "done_fc")):
        a = np.lib.format.open_memmap(f_fc, "w+", np.float32, (len(inits), C.N_LEADS, cells.size))
        a[:] = np.nan; a.flush(); del a
        row = {s: i for i, s in enumerate(inits)}
        files = sorted(glob.glob(os.path.join(C.RAW_GW_FC, "*_groundwater_prediction.nc")))
        jobs = [(f, {s: row[s] for s in inits if s.startswith(os.path.basename(f)[:4])}) for f in files]
        n_tot = 0
        with ProcessPoolExecutor(min(N_WORKERS, len(jobs)), initializer=_init, initargs=(cells,)) as ex:
            for name, n in tqdm(ex.map(do_fc_year, jobs), total=len(jobs), desc="Aurora GW forecast", unit="year"):
                n_tot += n
        open(os.path.join(out_dir, "done_fc"), "w").write(f"{n_tot} inits")
        print(f"GW forecast: {n_tot}/{len(inits)} S2S inits matched")
    print("Done:", out_dir)


if __name__ == "__main__":
    main()
