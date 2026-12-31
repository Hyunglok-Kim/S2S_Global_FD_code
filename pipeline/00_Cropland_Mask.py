# =============================================================================
# 00  CROPLAND AND GROWING-SEASON MASK (MIRCA2000 v1.1) -> 0.25 deg FDII grid
# =============================================================================
# Input: MIRCA2000 v1.1 (Portmann et al., 2010) in MIRCA_DIR with the original
# sub-folders
#   cell_area_grid/cell_area_ha_05mn.asc.gz
#   monthly_growing_area_grids/MONTHLY_GROWING_AREA_TOTAL_12_HA.FLT.gz
#   monthly_growing_area_grids/crop_<cc>_{rainfed,irrigated}_12.flt.gz  (cc = 01..26)
# Method: 5-arcmin monthly growing areas are remapped conservatively (area
# preserving, sin(lat) overlaps) onto the 0.25 deg grid of fd_common. A cell is
# cropland if crop fraction >= MIN_CROP_FRAC and crop area >= MIN_CROP_HA. A month
# is in the growing season if the growing area of annual crops exceeds GS_FRAC of
# its peak month (and GS_MIN_HA); pentads take the month of their middle day.
# Output: <OUT_ROOT>/0_Inputs/cropland_mask.nc (used by Fig00_Prepare_Data.py and
# Fig08_Cropland.py). Delete the file to rebuild.
# =============================================================================
import os, sys, glob, gzip
import numpy as np
import pandas as pd
import xarray as xr
from scipy import sparse
sys.path.insert(0, os.path.dirname(os.path.abspath(globals().get("__file__", os.path.join(os.getcwd(), "_")))))
import fd_common as C

# =========================================================
# CONFIG
# =========================================================
MIRCA_DIR = os.path.join(C.DATA_ROOT, "raw", "MIRCA2000")
OUT_FILE = os.path.join(C.OUT_ROOT, "0_Inputs", "cropland_mask.nc")
GS_FRAC = 0.25         # month counts as growing season above this share of the peak month
GS_MIN_HA = 10.0       # ... and above this growing area (ha)
MIN_CROP_FRAC = 0.05   # cell counts as cropland above this crop fraction
MIN_CROP_HA = 1000.0   # ... and above this crop area (ha)
ANNUAL_ONLY = True     # growing season from annual crops only
WITH_SPLIT = True      # also read the per-crop files (rainfed / irrigated split)

MIRCA_NCOL, MIRCA_NROW, MIRCA_NMON = 4320, 2160, 12
MIRCA_RES = 1.0 / 12.0
CROP_NAMES = {
    1: "Wheat", 2: "Maize", 3: "Rice", 4: "Barley", 5: "Rye", 6: "Millet",
    7: "Sorghum", 8: "Soybeans", 9: "Sunflower", 10: "Potatoes", 11: "Cassava",
    12: "Sugar cane", 13: "Sugar beet", 14: "Oil palm", 15: "Rape seed",
    16: "Groundnuts", 17: "Pulses", 18: "Citrus", 19: "Date palm",
    20: "Grapes", 21: "Cotton", 22: "Cocoa", 23: "Coffee",
    24: "Others perennial", 25: "Fodder grasses", 26: "Others annual",
}
PERENNIAL_CLASSES = {11, 12, 14, 18, 19, 20, 22, 23, 24, 25}
ANNUAL_CLASSES = sorted(set(range(1, 27)) - PERENNIAL_CLASSES)


def log(msg=""):
    print(msg, flush=True)


# =========================================================
# MIRCA READERS
# =========================================================
def find_mirca(*parts):
    p = os.path.join(MIRCA_DIR, *parts)
    if os.path.exists(p):
        return p
    hits = glob.glob(os.path.join(MIRCA_DIR, "**", parts[-1]), recursive=True)
    if not hits:
        raise FileNotFoundError(f"cannot find {parts[-1]} under {MIRCA_DIR}")
    return hits[0]


def read_asc_gz(path):
    """Read a gzipped ESRI ASCII grid. Returns (array[nrow, ncol], header)."""
    hdr = {}
    with gzip.open(path, "rt") as fh:
        for _ in range(6):
            k, v = fh.readline().split()
            hdr[k.lower()] = float(v)
        nrow, ncol = int(hdr["nrows"]), int(hdr["ncols"])
        arr = pd.read_csv(fh, sep=r"\s+", header=None, dtype=np.float32,
                          engine="c").to_numpy(dtype=np.float64).ravel()
    if arr.size != nrow * ncol:
        raise ValueError(f"{path}: expected {nrow*ncol} values, got {arr.size}")
    arr = arr.reshape(nrow, ncol)
    arr[arr == hdr.get("nodata_value", -9)] = np.nan
    return arr, hdr


def read_mirca_flt_gz(path, row_chunk=240):
    """MIRCA monthly growing-area binary: 12 consecutive float32 per cell,
    cells ordered N->S then W->E. Returns (nrow, ncol, 12) in hectares."""
    out = np.empty((MIRCA_NROW, MIRCA_NCOL, MIRCA_NMON), dtype=np.float32)
    per_row = MIRCA_NCOL * MIRCA_NMON * 4
    with gzip.open(path, "rb") as fh:
        r = 0
        while r < MIRCA_NROW:
            n = min(row_chunk, MIRCA_NROW - r)
            buf = fh.read(per_row * n)
            if len(buf) != per_row * n:
                raise ValueError(f"{path}: truncated at row {r}")
            out[r:r + n] = np.frombuffer(buf, dtype="<f4").reshape(n, MIRCA_NCOL, MIRCA_NMON)
            r += n
    out[~np.isfinite(out)] = 0.0
    out[out < 0] = 0.0
    return out


# =========================================================
# CONSERVATIVE REMAP
# =========================================================
def edges_from_centres(c):
    c = np.asarray(c, dtype=np.float64)
    e = np.empty(c.size + 1)
    e[1:-1] = 0.5 * (c[:-1] + c[1:])
    e[0] = c[0] - 0.5 * (c[1] - c[0])
    e[-1] = c[-1] + 0.5 * (c[-1] - c[-2])
    return e


def overlap_weights(src_edges, tgt_edges):
    """W[i, j] = |overlap(tgt_i, src_j)| / |src_j|, so sums are conserved."""
    s0 = np.minimum(src_edges[:-1], src_edges[1:])
    s1 = np.maximum(src_edges[:-1], src_edges[1:])
    t0 = np.minimum(tgt_edges[:-1], tgt_edges[1:])
    t1 = np.maximum(tgt_edges[:-1], tgt_edges[1:])
    ov = np.clip(np.minimum(t1[:, None], s1[None, :]) -
                 np.maximum(t0[:, None], s0[None, :]), 0.0, None)
    span = (s1 - s0)[None, :]
    return np.where(span > 0, ov / np.where(span > 0, span, 1.0), 0.0)


def align_lon(src_lon, tgt_lon):
    """Target longitudes in the source convention (MIRCA is -180..180).
    Returns (converted_tgt_lon_sorted, sort_order, inverse_order)."""
    t = np.asarray(tgt_lon, dtype=np.float64)
    s_min, s_max = float(np.min(src_lon)), float(np.max(src_lon))
    if s_min < 0.0 and float(np.max(t)) > 180.0:
        t = np.where(t > 180.0, t - 360.0, t)
    elif s_max > 180.0 and float(np.min(t)) < 0.0:
        t = np.where(t < 0.0, t + 360.0, t)
    order = np.argsort(t)
    return t[order], order, np.argsort(order)


def conservative_remap(field, src_lat, src_lon, tgt_lat, tgt_lon):
    """Area-preserving remap of an extensive field (ha); sparse banded weights."""
    wl = sparse.csr_matrix(overlap_weights(
        np.sin(np.deg2rad(edges_from_centres(src_lat))),
        np.sin(np.deg2rad(edges_from_centres(tgt_lat)))))
    t_lon_sorted, _, inv = align_lon(src_lon, tgt_lon)
    wo = sparse.csr_matrix(overlap_weights(edges_from_centres(src_lon),
                                           edges_from_centres(t_lon_sorted))[inv])
    squeeze = field.ndim == 2
    f = (field[:, :, None] if squeeze else field).astype(np.float64)
    ny_s, nx_s, nk = f.shape
    ny_t, nx_t = wl.shape[0], wo.shape[0]
    out = (wl @ f.reshape(ny_s, nx_s * nk)).reshape(ny_t, nx_s, nk)
    out = (wo @ out.transpose(1, 0, 2).reshape(nx_s, ny_t * nk)) \
        .reshape(nx_t, ny_t, nk).transpose(1, 0, 2)
    return out[:, :, 0] if squeeze else out


# =========================================================
# CROPLAND AND GROWING-SEASON MASK
# =========================================================
def build_cropland_mask(tgt_lat, tgt_lon, out_file):
    src_lat = 90.0 - MIRCA_RES * (np.arange(MIRCA_NROW) + 0.5)
    src_lon = -180.0 + MIRCA_RES * (np.arange(MIRCA_NCOL) + 0.5)

    log("Reading cell area")
    cell_ha = np.nan_to_num(read_asc_gz(find_mirca("cell_area_grid", "cell_area_ha_05mn.asc.gz"))[0])
    log("Reading total monthly growing area")
    mga = read_mirca_flt_gz(find_mirca("monthly_growing_area_grids", "MONTHLY_GROWING_AREA_TOTAL_12_HA.FLT.gz"))

    rfd_m = irr_m = annual_m = None
    if WITH_SPLIT or ANNUAL_ONLY:
        log("Reading per-crop files")
        classes = range(1, 27) if WITH_SPLIT else ANNUAL_CLASSES
        rfd_m, irr_m, annual_m = np.zeros_like(mga), np.zeros_like(mga), np.zeros_like(mga)
        for c in classes:
            per_crop = np.zeros_like(mga)
            for kind, acc in (("rainfed", rfd_m), ("irrigated", irr_m)):
                p = os.path.join(MIRCA_DIR, "monthly_growing_area_grids", f"crop_{c:02d}_{kind}_12.flt.gz")
                if not os.path.exists(p):
                    log(f"   missing {os.path.basename(p)}, skipped")
                    continue
                v = read_mirca_flt_gz(p)
                acc += v
                per_crop += v
            if c in ANNUAL_CLASSES:
                annual_m += per_crop
            log(f"   crop {c:02d} {CROP_NAMES[c]:<18}{'annual' if c in ANNUAL_CLASSES else 'perennial'}")

    gs_basis = annual_m if (ANNUAL_ONLY and annual_m is not None) else mga
    peak_src = gs_basis.max(axis=2)
    gs_src = (gs_basis > GS_FRAC * peak_src[:, :, None]) & (gs_basis > GS_MIN_HA)
    gs_weighted = (gs_src * gs_basis)
    del gs_src, peak_src

    log("Conservative remap to the 0.25 deg grid")
    cell_t = conservative_remap(cell_ha, src_lat, src_lon, tgt_lat, tgt_lon)
    mga_t = conservative_remap(mga, src_lat, src_lon, tgt_lat, tgt_lon)
    basis_t = mga_t if gs_basis is mga else conservative_remap(gs_basis, src_lat, src_lon, tgt_lat, tgt_lon)
    gs_area_t = conservative_remap(gs_weighted, src_lat, src_lon, tgt_lat, tgt_lon)
    s, t = mga.sum() / 1e6, mga_t.sum() / 1e6
    log(f"   area check: {s:.2f} Mha -> {t:.2f} Mha ({100 * (t - s) / max(s, 1e-9):+.4f} %)")

    crop_ha = mga_t.max(axis=2)
    basis_peak = basis_t.max(axis=2)
    crop_frac = np.clip(np.where(cell_t > 0, crop_ha / np.maximum(cell_t, 1e-9), 0.0), 0, 1)
    gs_month = ((gs_area_t > GS_FRAC * np.maximum(basis_peak, 1e-9)[:, :, None]) &
                (gs_area_t > GS_MIN_HA)).transpose(2, 0, 1)
    pentads = np.arange(1, 74)
    mid_doy = np.minimum((pentads - 1) * 5 + 3, 365)
    month_of_pentad = pd.DatetimeIndex(
        pd.Timestamp("2001-01-01") + pd.to_timedelta(mid_doy - 1, unit="D")).month.values
    gs_pentad = gs_month[month_of_pentad - 1]

    data = {
        "cell_area_ha": (("lat", "lon"), cell_t),
        "crop_area_ha": (("lat", "lon"), crop_ha),
        "crop_frac": (("lat", "lon"), crop_frac),
        "monthly_growing_area_ha": (("month", "lat", "lon"), mga_t.transpose(2, 0, 1)),
        "gs_month": (("month", "lat", "lon"), gs_month.astype(np.int8)),
        "gs_pentad": (("pentad", "lat", "lon"), gs_pentad.astype(np.int8)),
        "n_gs_months": (("lat", "lon"), gs_month.sum(axis=0).astype(np.int8)),
        "is_cropland": (("lat", "lon"), ((crop_frac >= MIN_CROP_FRAC) & (crop_ha >= MIN_CROP_HA)).astype(np.int8)),
    }
    if rfd_m is not None:
        rfd_t = conservative_remap(rfd_m, src_lat, src_lon, tgt_lat, tgt_lon).max(axis=2)
        irr_t = conservative_remap(irr_m, src_lat, src_lon, tgt_lat, tgt_lon).max(axis=2)
        data["rainfed_area_ha"] = (("lat", "lon"), rfd_t)
        data["irrigated_area_ha"] = (("lat", "lon"), irr_t)
        data["rainfed_frac_of_crop"] = (("lat", "lon"), np.clip(rfd_t / np.maximum(rfd_t + irr_t, 1e-9), 0, 1))
        data["annual_crop_area_ha"] = (("lat", "lon"), basis_peak)

    ds = xr.Dataset(data, coords={"lat": tgt_lat, "lon": tgt_lon, "month": np.arange(1, 13), "pentad": pentads})
    ds.attrs.update(
        source="MIRCA2000 v1.1 (Portmann, Siebert & Doell 2010, GBC 24, GB1011)",
        remap="conservative, sin(lat) latitude overlaps, area preserving",
        gs_basis="annual crop classes only" if (ANNUAL_ONLY and annual_m is not None)
                 else "all crop classes (includes perennials)",
        annual_classes=",".join(map(str, ANNUAL_CLASSES)),
        gs_frac=GS_FRAC, gs_min_ha=GS_MIN_HA, min_crop_frac=MIN_CROP_FRAC, min_crop_ha=MIN_CROP_HA)
    os.makedirs(os.path.dirname(out_file), exist_ok=True)
    ds.to_netcdf(out_file, encoding={v: dict(zlib=True, complevel=4) for v in ds.data_vars})
    n_crop = int(ds["is_cropland"].sum())
    if n_crop == 0:
        raise SystemExit("ERROR: zero cropland cells; MIRCA and target grids are not aligned.")
    log(f"Saved {out_file}: {n_crop:,} cropland cells, {crop_ha.sum() / 1e6:.1f} Mha")


if __name__ == "__main__":
    if os.path.exists(OUT_FILE):
        log(f"Mask exists, nothing to do: {OUT_FILE} (delete it to rebuild)")
    else:
        build_cropland_mask(C.LAT, C.LON, OUT_FILE)
