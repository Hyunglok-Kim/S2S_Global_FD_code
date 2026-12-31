# =============================================================================
# 10  EXPORT FDII to NetCDF (one file per init, lat/lon grid) for plotting
# =============================================================================
# Reads the cache of 06 (and the GW parameters of 07) and writes
#   <OUT_ROOT>/6_FDII_NetCDF/FDII_<init>.nc
# with dims (lead 1..9, lat -90..90, lon -180..179.75), coordinate valid_time(lead):
#   S2S_FDII_COMB        S2S combined index, GW from GW_SOURCE with alpha, w
#   S2S_FDII_COMB_noGW   S2S combined index without groundwater
#   S2S_FDII_SM/TP/ET/VPD  S2S component FDII (same GW as S2S_FDII_COMB)
#   ERA_FDII_COMB        ERA5-Land reference (no GW, identical to 07-09 reference)
#   ERA_FDII_SM/TP/ET/VPD  reference components
#   S2S_FD_FLAG, ERA_FD_FLAG   1 = flash drought (COMB > 0), 0 = none, NaN = not evaluable
#   S2S_ALT_FLAG, ERA_ALT_FLAG alternative definition (SM from >= p40 to <= p20)
#   S2S_GW_MOD           groundwater modifier 1 + alpha*(w*D + (1-w)*T)
#   PERSIST_FDII_COMB    persistence forecast: ERA FDII of the window ending at init (2-D)
# NaN = not evaluable (ocean, ice sheet, frozen soil, missing data).
# Can run any time after 07; re-running skips files that exist.
# =============================================================================
import os, sys, json, argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import xarray as xr
from tqdm.auto import tqdm
sys.path.insert(0, os.path.dirname(os.path.abspath(globals().get("__file__", os.path.join(os.getcwd(), "_")))))
import fd_common as C
from fd_cache import Cache, COMPS, comb_from

# =========================================================
# CONFIG
# =========================================================
GW_SOURCE = "aurora"           # "aurora", "persistence", "damped" or "none"
GW_PARAMS = "sa"               # "sa": alpha, w from 07 (7_SA_GW/sa_gw_v2_best.json); "fixed": below
ALPHA_GW, WSD = 0.2, 0.6       # used with GW_PARAMS = "fixed"
OUT_DIR = C.DIRS["fdii_nc"]
COMPLEVEL = 4
N_WORKERS = min(8, os.cpu_count() or 1)
OVERWRITE = False
# run control (None = all inits)
RUN_DATE_RANGE = None          # e.g. ("20180101", "20181231")
RUN_FILE_RANGE = None          # e.g. (0, 10)

_CACHE = None


def gw_params():
    if GW_SOURCE == "none":
        return 0.0, 0.0
    if GW_PARAMS == "sa":
        f = os.path.join(C.DIRS["sa_gw"], "sa_gw_v2_best.json")
        b = json.load(open(f))["best"][GW_SOURCE]
        return float(b["alpha"]), float(b["wsd"])
    return ALPHA_GW, WSD


def do_init(args):
    i, alpha, w = args
    global _CACHE
    if _CACHE is None:
        _CACHE = Cache(C.DIRS["cache"])
    c = _CACHE
    s = str(c.inits[i])
    f = os.path.join(OUT_DIR, f"FDII_{s}.nc")
    if os.path.exists(f) and not OVERWRITE:
        return s, "skip"
    idx = np.array([i])
    out = {}
    s2s, era, nogw, mods, fs2s, fera = [], [], [], [], {k: [] for k in COMPS}, {k: [] for k in COMPS}
    for lead in range(C.N_LEADS):
        mod = c.gw_mod(idx, lead, GW_SOURCE, alpha, w)
        cs, fd = comb_from(c.bases("S2S", idx, lead), mod)
        cn, _ = comb_from(c.bases("S2S", idx, lead), 1.0)
        ce, fe = comb_from(c.bases("ERA", idx, lead), 1.0)
        s2s.append(cs[0]); nogw.append(cn[0]); era.append(ce[0])
        mods.append(np.broadcast_to(mod, cs.shape)[0] if np.ndim(mod) else np.ones(cs.shape[1], np.float32))
        for k in COMPS:
            fs2s[k].append(fd[k][0]); fera[k].append(fe[k][0])
    st = lambda L: np.stack(L).astype(np.float32)
    out["S2S_FDII_COMB"] = st(s2s)
    out["S2S_FDII_COMB_noGW"] = st(nogw)
    for k in COMPS:
        out[f"S2S_FDII_{k}"] = st(fs2s[k])
    out["ERA_FDII_COMB"] = st(era)
    for k in COMPS:
        out[f"ERA_FDII_{k}"] = st(fera[k])
    for who in ("S2S", "ERA"):
        x = out[f"{who}_FDII_COMB"]
        out[f"{who}_FD_FLAG"] = np.where(np.isfinite(x), (x > 0).astype(np.float32), np.nan)
        out[f"{who}_ALT_FLAG"] = np.asarray(c.arr(f"{who}_ALT_PCTDROP_FLAG")[i], np.float32)
    gm = st(mods)
    gm[~np.isfinite(out["S2S_FDII_COMB"])] = np.nan
    out["S2S_GW_MOD"] = gm
    pc, _ = comb_from(c.bases("P0", idx, None), 1.0)
    cells = c.cells
    data = {k: (("lead", "lat", "lon"), C.to_grid(v, cells)) for k, v in out.items()}
    data["PERSIST_FDII_COMB"] = (("lat", "lon"), C.to_grid(pc[0].astype(np.float32), cells))
    ds = xr.Dataset(data, coords={"lead": np.arange(1, C.N_LEADS + 1), "lat": C.LAT, "lon": C.LON,
                                  "valid_time": ("lead", c.valid_time[i].astype("datetime64[ns]")),
                                  "init_time": np.datetime64(f"{s[:4]}-{s[4:6]}-{s[6:]}", "ns")})
    ds.attrs = {"title": "Flash Drought Intensity Index (FDII), ECMWF S2S control forecast vs ERA5-Land",
                "init": s, "gw_source": GW_SOURCE, "gw_alpha": alpha, "gw_wsd": w,
                "lead": "pentad k covers init+5k-5 .. init+5k-1 days; valid_time = end of window (init+5k)",
                "reference": "ERA5-Land FDII without groundwater (as in 07-09)",
                "persistence": "ERA5-Land FDII of the window ending at init (no look-ahead)",
                "nan": "not evaluable: ocean, ice sheet, frozen soil, missing input",
                "source": "S2S_Global_FD_code pipeline/10_Export_NetCDF.py from 6_FDII_Cache"}
    ds["lead"].attrs = {"long_name": "forecast pentad", "units": "pentad"}
    enc = {k: {"zlib": True, "complevel": COMPLEVEL, "dtype": "float32"} for k in data}
    tmp = f + ".tmp"
    ds.to_netcdf(tmp, encoding=enc)
    os.replace(tmp, f)
    return s, "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date-range", nargs=2)
    ap.add_argument("--file-range", nargs=2, type=int)
    args, _ = ap.parse_known_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    alpha, w = gw_params()
    c = Cache(C.DIRS["cache"])
    sel = list(c.select())
    rng = args.date_range or RUN_DATE_RANGE
    fr = args.file_range or RUN_FILE_RANGE
    if rng:
        sel = [i for i in sel if rng[0] <= c.inits[i] <= rng[1]]
    if fr:
        sel = sel[fr[0]:fr[1]]
    print(f"GW: {GW_SOURCE} alpha={alpha} w={w} | inits: {len(sel)} | out: {OUT_DIR}")
    n_ok = 0
    with ProcessPoolExecutor(N_WORKERS) as ex:
        for s, st in tqdm(ex.map(do_init, [(i, alpha, w) for i in sel]), total=len(sel), desc="NetCDF", unit="file"):
            n_ok += st == "ok"
    print(f"Done: {n_ok} written, {len(sel) - n_ok} skipped -> {OUT_DIR}")


if __name__ == "__main__":
    main()
