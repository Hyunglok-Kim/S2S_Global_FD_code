# =============================================================================
# 01  ERA5-Land daily, 0.25 deg, 1986-2025 -> land cells
# =============================================================================
# Raw input (ERA5-Land aggregated to daily values and regridded 0.1 -> 0.25 deg with
# NaN-aware bilinear interpolation; see data/README.md):
#   RAW_ERA_025/<v>_era5_025_1986_2025.nc   v = sm, tp, t2m, d2m, lhf
#   dims (time 14610, lat 721 [90 .. -90], lon 1441 [-180 .. 180]); time index 0
#   = 1986-01-01, one record per CALENDAR day (checked against the 0.1 deg
#   processing for 2018: r >= 0.9995 for every variable, best at lag 0, same
#   means/SDs, same LHF sign).
# Variables (ECMWF units and sign kept; the FDII code flips LHF):
#   sm  m3 m-3 (0-100 cm)   tp mm day-1   t2m, td K   lhf W m-2 (evaporation < 0)
# Land cells: target 0.25 deg cells with >= 50% of the
#   bilinear weight on ERA5-Land 0.1 deg land points, from the raw 0.1 deg file),
#   so S2S/GW regridding and all later steps are unchanged. Cells that are NaN in
#   the 0.25 deg files (coastal points lost by the NaN-aware regridding) take the
#   nearest valid 0.25 deg point if it is within MAX_FILL_DIST grid points;
#   otherwise they stay NaN.
#
# Output: <OUT_ROOT>/1_ERA5L_Daily/{sm,tp,t2m,td,lhf}.npy  float32 (day, cell),
#         day 0 = 1986-01-01;  <OUT_ROOT>/1_Grid/grid.npz
# Re-running skips years already done.
# =============================================================================
import os, sys
from concurrent.futures import ProcessPoolExecutor
from datetime import date
import numpy as np
import xarray as xr
from tqdm.auto import tqdm
sys.path.insert(0, os.path.dirname(os.path.abspath(globals().get("__file__", os.path.join(os.getcwd(), "_")))))
import fd_common as C

# =========================================================
# CONFIG
# =========================================================
YEARS = C.ERA_YEARS                 # 1986-2025
FILES = {"sm": "sm", "tp": "tp", "t2m": "t2m", "td": "d2m", "lhf": "lhf"}   # our name: file prefix
FILE_T0 = date(1986, 1, 1)          # time index 0 of the 0.25 deg files
LAND_FRAC = 0.5                     # land mask (from the 0.1 deg raw file)
LAND_REF = (2018, 0)                # (year, record) of the 0.1 deg file used for the land mask
MAX_FILL_DIST = 1.5                 # grid points; 1.5 = direct or diagonal neighbour
N_WORKERS = min(20, os.cpu_count() or 1)
VARS = list(FILES)
END_DAY = date(2025, 12, 31)


def src_file(v):
    return os.path.join(C.RAW_ERA_025, f"{FILES[v]}_era5_025_1986_2025.nc")


def build_grid():
    """Land cells (bilinear land fraction on the 0.1 deg ERA5-Land grid)."""
    f = os.path.join(C.RAW_ERA, f"ERA5_Land_{LAND_REF[0]}_daily.nc")
    with xr.open_dataset(f) as ds:
        src_lat = ds["lat"].values[:, 0].astype(float)
        src_lon = ds["lon"].values[0, :].astype(float)
    la, lo = np.meshgrid(C.LAT, C.LON, indexing="ij")
    cand = np.flatnonzero(C.region_mask().ravel())
    if C.REGION is None:
        si, sj = slice(None), slice(None)
    else:
        a, b, c, d = C.REGION
        ii = np.flatnonzero((src_lat >= a - 0.5) & (src_lat <= b + 0.5))
        jj = np.flatnonzero((src_lon >= c - 0.5) & (src_lon <= d + 0.5))
        si, sj = slice(ii.min(), ii.max() + 1), slice(jj.min(), jj.max() + 1)
    W = C.bilinear_weights(src_lat[si], src_lon[sj], la.ravel()[cand], lo.ravel()[cand])
    with xr.open_dataset(f) as ds:
        s1 = ds["swvl1_mean"].isel(lat=si, lon=sj, time=LAND_REF[1]).values
    land = np.isfinite(C.apply_weights(W, s1, LAND_FRAC))
    cells = cand[land]
    np.savez(os.path.join(C.DIRS["grid"], "grid.npz"), cells=cells, lat_c=la.ravel()[cells],
             lon_c=lo.ravel()[cells], region=np.array(C.REGION if C.REGION else []),
             lat=C.LAT, lon=C.LON)
    return cells


def source_index(cells):
    """(row, col) in the 0.25 deg files for every cell, with the nearest-valid fill."""
    from scipy import ndimage
    la, lo = np.meshgrid(C.LAT, C.LON, indexing="ij")
    lat_c, lon_c = la.ravel()[cells], lo.ravel()[cells]
    ii = np.round((90.0 - lat_c) / 0.25).astype(int)            # file lat runs 90 -> -90
    jj = np.round((lon_c + 180.0) / 0.25).astype(int) % 1440    # file lon -180 .. 180 (col 1440 unused)
    with xr.open_dataset(src_file("sm")) as ds:
        ok = np.isfinite(ds[list(ds.data_vars)[0]].isel(time=0).values[:, :1440])
    dist, (ni, nj) = ndimage.distance_transform_edt(~ok, return_indices=True)
    d = dist[ii, jj]
    fill = (d > 0) & (d <= MAX_FILL_DIST)
    ri, rj = ii.copy(), jj.copy()
    ri[fill], rj[fill] = ni[ii, jj][fill], nj[ii, jj][fill]
    lost = d > MAX_FILL_DIST
    return ri, rj, lost, int(fill.sum())


_S = {}


def _init(cells):
    _S["ri"], _S["rj"], _S["lost"], _ = source_index(cells)


def do_year(y):
    ri, rj, lost = _S["ri"], _S["rj"], _S["lost"]
    t0 = (date(y, 1, 1) - FILE_T0).days
    t1 = (min(date(y, 12, 31), END_DAY) - FILE_T0).days + 1
    k0 = C.day_index(date(y, 1, 1))
    for v in VARS:
        mm = np.load(os.path.join(C.DIRS["era_daily"], f"{v}.npy"), mmap_mode="r+")
        with xr.open_dataset(src_file(v)) as ds:
            a = ds[list(ds.data_vars)[0]]
            for t in range(t0, t1):
                f = a.isel(time=t).values
                row = f[ri, rj].astype(np.float32)
                row[lost] = np.nan
                mm[k0 + (t - t0)] = row
        mm.flush(); del mm
    n = t1 - t0
    open(os.path.join(C.DIRS["era_daily"], f"done_{y}"), "w").write(str(n))
    return y, n


def main():
    C.ensure_dirs()
    C.guard_config(C.DIRS["era_daily"], dict(SOURCE=C.RAW_ERA_025, YEARS=YEARS, FILES=FILES, LAND_FRAC=LAND_FRAC,
                                             REGION=C.REGION, LAND_REF=LAND_REF, MAX_FILL_DIST=MAX_FILL_DIST))
    gfile = os.path.join(C.DIRS["grid"], "grid.npz")
    cells = np.load(gfile)["cells"] if os.path.exists(gfile) else build_grid()
    _, _, lost, nfill = source_index(cells)
    n_days = C.day_index(END_DAY) + 1
    print(f"Land cells: {cells.size:,} | filled from a neighbour: {nfill:,} | left NaN: {int(lost.sum()):,} | "
          f"days: {n_days} ({C.DAY0} .. {END_DAY}) | region: {C.REGION}")
    for v in VARS:
        f = os.path.join(C.DIRS["era_daily"], f"{v}.npy")
        if not os.path.exists(f):
            a = np.lib.format.open_memmap(f, "w+", np.float32, (n_days, cells.size))
            a[:] = np.nan; a.flush(); del a
    todo = [y for y in YEARS if not os.path.exists(os.path.join(C.DIRS["era_daily"], f"done_{y}"))]
    print(f"Years to process: {len(todo)} ({todo[0] if todo else '-'} .. {todo[-1] if todo else '-'})")
    if not todo:
        return
    with ProcessPoolExecutor(min(N_WORKERS, len(todo)), initializer=_init, initargs=(cells,)) as ex:
        for y, n in tqdm(ex.map(do_year, todo), total=len(todo), desc="ERA5-Land years", unit="year"):
            pass
    print("Done:", C.DIRS["era_daily"])


if __name__ == "__main__":
    main()
