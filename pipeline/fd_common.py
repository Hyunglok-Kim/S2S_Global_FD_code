# =============================================================================
# fd_common.py — shared paths, grid, dates and regridding for steps 01-12
# - VPD = es(T) - es(Td) (FAO-56; vpd_kpa below; 02 for S2S, 04 for ERA5-Land)
# - onset gate: percentile of each component's own 4-pentad change (05, 06)
# - 30-year ERA5-Land reference climatology (CLIM_YEARS 1986-2015)
# - S2S model climatology aware of the ECMWF day-15 resolution change before
#   CY48r1 (27 Jun 2023) (04)
# (imported by the numbered scripts; not run directly)
# =============================================================================
import os, json
from datetime import date, datetime, timedelta
import numpy as np

# =========================================================
# CONFIG (shared)
# =========================================================
DATA_ROOT = os.environ.get("S2S_FD_DATA", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data"))  # default: <repo>/data
BASE_DIR = DATA_ROOT
RAW_S2S = os.path.join(DATA_ROOT, "raw", "ECMWF_S2S")             # ECMWF control forecast GRIB (1.5 deg), daily
RAW_ERA = os.path.join(DATA_ROOT, "raw", "ERA5L_0p1")             # ERA5-Land daily (0.1 deg); used only for the land mask
RAW_ERA_025 = os.path.join(DATA_ROOT, "raw", "ERA5L_daily_0p25")  # ERA5-Land daily 0.25 deg 1986-2025, one file per year
RAW_GW_FC = os.path.join(DATA_ROOT, "raw", "Aurora_GW_forecast")  # Aurora-MLP GW forecast, yearly
RAW_GW_DAILY = os.path.join(DATA_ROOT, "raw", "GLDAS_CLSM_DA")    # GLDAS-2.2 CLSM GRACE-DA daily, YYYY/YYYY.MM.DD/
OUT_ROOT = os.path.join(DATA_ROOT, "processed")                   # everything is written here

ERA_YEARS = list(range(1986, 2026))     # ERA5-Land years read by 01 (RAW_ERA_025)
CLIM_YEARS = list(range(1986, 2016))    # reference climatology (30 years, all before the S2S period)
S2S_YEARS = list(range(2016, 2026))     # ECMWF S2S years on disk
GW_START, GW_END = date(2003, 2, 1), date(2025, 11, 30)   # GLDAS daily files on disk
DAY0 = date(1986, 1, 1)                 # day index 0 of the ERA daily arrays
DAY0_GW = GW_START                      # day index 0 of the GLDAS daily array
REGION = None                           # None = global; (lat_min, lat_max, lon_min, lon_max) for a test
CAL_END = "20171231"                    # calibration period end (inits)
N_LEADS, PENTAD = 9, 5
ONSET_PENTADS = 4                       # onset gate span (pentads), used by 05 and 06

# environment variables override the output root (FD_OUT_ROOT) and region (FD_REGION)
OUT_ROOT = os.environ.get("FD_OUT_ROOT", OUT_ROOT)
if os.environ.get("FD_REGION"):
    REGION = tuple(float(x) for x in os.environ["FD_REGION"].split(","))

FOLDERS = {                               # key used in the code: folder name under OUT_ROOT
    "grid": "1_Grid", "era_daily": "1_ERA5L_Daily", "s2s_pentad": "2_S2S_Pentads",
    "gw": "3_GW_Pentads", "std": "4_Standardized", "threshold": "5_Thresholds",
    "cache": "6_FDII_Cache", "fdii_nc": "6_FDII_NetCDF", "sa_gw": "7_SA_GW",
    "weights": "8_Weights", "verification": "9_Verification"}
DIRS = {k: os.path.join(OUT_ROOT, v) for k, v in FOLDERS.items()}

# target grid (same as the previous STD files): lat -90..90, lon -180..179.75
LAT = np.round(np.arange(-90, 90.001, 0.25), 2)
LON = np.round(np.arange(-180, 180, 0.25), 2)
SHAPE2D = (LAT.size, LON.size)


def vpd_kpa(t_k, td_k):
    """Vapour pressure deficit (kPa) from air and dewpoint temperature (K):
    es(T) - es(Td), es(x) = 0.6108 exp(17.27 x / (x + 237.3)), x in deg C
    (FAO-56, Allen et al. 1998, Eqs. 11 and 14), >= 0. Applied to DAILY-MEAN
    T and Td, identically for ERA5-Land and S2S."""
    def es(x):
        c = np.asarray(x, np.float64) - 273.15
        return 0.6108 * np.exp(17.27 * c / (c + 237.3))
    return np.maximum(es(t_k) - es(td_k), 0.0)


def ensure_dirs():
    for d in DIRS.values():
        os.makedirs(d, exist_ok=True)


# =========================================================
# DATES
# =========================================================
def doy365(d):
    """0..364; 29 Feb shares 28 Feb's index."""
    if d.month == 2 and d.day == 29:
        d = d - timedelta(days=1)
    return date(2001, d.month, d.day).timetuple().tm_yday - 1


def pentad_bin(d):
    """0..72 from the day of year (as the v1 code: (doy-1)//5, capped)."""
    return min((d.timetuple().tm_yday - 1) // 5, 72)


def to_date(x):
    if isinstance(x, date) and not isinstance(x, datetime):
        return x
    if isinstance(x, datetime):
        return x.date()
    if isinstance(x, str):
        return datetime.strptime(x, "%Y%m%d").date()
    return (date(1970, 1, 1) + timedelta(days=int(np.datetime64(x, "D").astype(np.int64))))


def day_index(d, day0=DAY0):
    return (to_date(d) - day0).days


# =========================================================
# GRID / LAND CELLS
# =========================================================
def region_mask():
    la, lo = np.meshgrid(LAT, LON, indexing="ij")
    if REGION is None:
        return np.ones(SHAPE2D, bool)
    a, b, c, d = REGION
    return (la >= a) & (la <= b) & (lo >= c) & (lo <= d)


def load_grid():
    g = np.load(os.path.join(DIRS["grid"], "grid.npz"))
    return dict(cells=g["cells"], lat=g["lat_c"], lon=g["lon_c"])


def to_grid(vals, cells, shape2d=SHAPE2D):
    g = np.full(vals.shape[:-1] + (shape2d[0] * shape2d[1],), np.nan, np.float32)
    g[..., cells] = vals
    return g.reshape(vals.shape[:-1] + shape2d)


def bilinear_weights(src_lat, src_lon, tgt_lat, tgt_lon):
    """Sparse (n_tgt, n_src) bilinear weights on a regular lat/lon source grid
    (lat ascending or descending, lon periodic over 360). Source index = i*nlon + j."""
    from scipy import sparse
    src_lat = np.asarray(src_lat, float); src_lon = np.asarray(src_lon, float)
    nlat, nlon = src_lat.size, src_lon.size
    flip = src_lat[0] > src_lat[-1]
    la = src_lat[::-1] if flip else src_lat
    lon0, dlon = src_lon[0], src_lon[1] - src_lon[0]
    t_lat = np.clip(np.asarray(tgt_lat, float), la[0], la[-1])
    i0 = np.clip(np.searchsorted(la, t_lat, side="right") - 1, 0, nlat - 2)
    wy = (t_lat - la[i0]) / (la[i0 + 1] - la[i0])
    x = ((np.asarray(tgt_lon, float) - lon0) % 360.0) / dlon
    j0 = np.floor(x).astype(int) % nlon
    j1 = (j0 + 1) % nlon
    wx = x - np.floor(x)
    if flip:
        i0r, i1r = nlat - 1 - i0, nlat - 2 - i0
    else:
        i0r, i1r = i0, i0 + 1
    rows = np.repeat(np.arange(t_lat.size), 4)
    cols = np.stack([i0r * nlon + j0, i0r * nlon + j1, i1r * nlon + j0, i1r * nlon + j1], 1).ravel()
    w = np.stack([(1 - wy) * (1 - wx), (1 - wy) * wx, wy * (1 - wx), wy * wx], 1).ravel()
    return sparse.csr_matrix((w, (rows, cols)), shape=(t_lat.size, nlat * nlon))


def apply_weights(W, field, min_frac=0.5):
    """NaN-aware bilinear: weights renormalized over finite source points;
    NaN where less than min_frac of the weight is finite."""
    x = np.asarray(field, np.float64).ravel()
    ok = np.isfinite(x)
    num = W @ np.where(ok, x, 0)
    den = W @ ok.astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = num / den
    out[den < min_frac] = np.nan
    return out.astype(np.float32)


def nearest_fill(field):
    """Fill NaN by the nearest finite value (used on the coarse S2S grid so that
    coastal target cells are not lost; same purpose as the v1 ffill/bfill)."""
    from scipy import ndimage
    a = np.asarray(field, np.float64)
    bad = ~np.isfinite(a)
    if not bad.any() or bad.all():
        return a
    idx = ndimage.distance_transform_edt(bad, return_distances=False, return_indices=True)
    return a[tuple(idx)]


# =========================================================
# COLUMN (CELL-CHUNK) I/O on .npy files
# =========================================================
# Many processes reading/writing narrow cell slices of the same large memmap
# spend nearly all their time in kernel page-fault handling. These helpers use
# plain pread/pwrite of each row's slice instead.
def _npy_layout(path):
    with open(path, "rb") as f:
        version = np.lib.format.read_magic(f)
        hdr = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
        shape, fortran, dtype = hdr(f)
        assert not fortran, path
        return shape, dtype, f.tell()


def read_cols(path, c0, c1):
    """arr[..., c0:c1] of a C-ordered .npy file (last axis = cells)."""
    shape, dt, off = _npy_layout(path)
    ncol, nrow, n = shape[-1], int(np.prod(shape[:-1])), c1 - c0
    out = np.empty((nrow, n), dt)
    fd = os.open(path, os.O_RDONLY)
    try:
        for r in range(nrow):
            out[r] = np.frombuffer(os.pread(fd, n * dt.itemsize, off + (r * ncol + c0) * dt.itemsize), dt)
    finally:
        os.close(fd)
    return out.reshape(shape[:-1] + (n,))


def write_cols(path, c0, vals):
    """arr[..., c0:c0+n] = vals for a C-ordered .npy file."""
    shape, dt, off = _npy_layout(path)
    ncol = shape[-1]
    v = np.ascontiguousarray(np.asarray(vals, dt).reshape(-1, vals.shape[-1]))
    n = v.shape[1]
    fd = os.open(path, os.O_WRONLY)
    try:
        for r in range(v.shape[0]):
            os.pwrite(fd, v[r].tobytes(), off + (r * ncol + c0) * dt.itemsize)
    finally:
        os.close(fd)


# =========================================================
# MISC
# =========================================================
def guard_config(out_dir, config, name="run_config.json"):
    """Write config on first run; refuse to mix outputs of different configs."""
    os.makedirs(out_dir, exist_ok=True)
    f = os.path.join(out_dir, name)
    config = json.loads(json.dumps(config, default=str))
    if os.path.exists(f):
        old = json.load(open(f))
        diff = {k: (old.get(k), v) for k, v in config.items() if old.get(k) != v}
        if diff:
            raise SystemExit(f"❌ {out_dir} was written with a different configuration: {diff}\n"
                             f"   Delete that folder or restore the settings.")
    else:
        json.dump(config, open(f, "w"), indent=2)


def script_path():
    return os.path.abspath(globals().get("__file__", "interactive_session"))
