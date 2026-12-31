# =============================================================================
# fd_cache.py — shared helpers for 04-07 (not run directly)
# =============================================================================
# The land-cell cache written by 04_Collect_Cache.py holds, for every init:
#   3-D (init, lead, cell): S2S_BASE_v, ERA_BASE_v, S2S_GWD_/GWT_<source>,
#                           ERA_GWD_obs, ERA_GWT_obs, S2S/ERA_ALT_PCTDROP_FLAG
#   2-D (init, cell):       ERA_P0_BASE_v, ERA_P0_GWD_obs, ERA_P0_GWT_obs,
#                           ERA_P0_ALT_PCTDROP_FLAG
# as float16 .npy memmaps, plus meta.npz (inits, valid times, cell lat/lon).
# From these any FDII variant is rebuilt here:
#   FDII_v = BASE_v * (1 + alpha*(w*D + (1-w)*T))
#   COMB   = sum_v c_v FDII_v  where ACTIVE >= 2 (else 0), NaN where not evaluable
# with c_v = 0.25 (equal, Eq. 15) or per-cell weights (Eq. 20, same >= 2 gate).
# =============================================================================
import os
import numpy as np

COMPS = ["SM", "TP", "ET", "VPD"]
VARS_3D = ([f"S2S_BASE_{k}" for k in COMPS] + [f"ERA_BASE_{k}" for k in COMPS] +
           [f"S2S_GW{t}_{s}" for s in ("aurora", "persistence", "damped") for t in ("D", "T")] +
           ["ERA_GWD_obs", "ERA_GWT_obs", "S2S_ALT_PCTDROP_FLAG", "ERA_ALT_PCTDROP_FLAG"])
VARS_2D = [f"ERA_P0_BASE_{k}" for k in COMPS] + ["ERA_P0_GWD_obs", "ERA_P0_GWT_obs", "ERA_P0_ALT_PCTDROP_FLAG"]


class Cache:
    def __init__(self, cache_dir):
        self.dir = cache_dir
        m = np.load(os.path.join(cache_dir, "meta.npz"), allow_pickle=True)
        self.inits = m["inits"].astype(str)
        self.valid_time = m["valid_time"]            # (init, lead) datetime64[D]
        self.lat, self.lon = m["lat"], m["lon"]
        self.cells = m["cells"]
        self.shape2d = tuple(m["shape2d"])
        self.done = np.load(os.path.join(cache_dir, "done.npy"))
        self.w_area = np.cos(np.deg2rad(self.lat)).astype(np.float64)
        self.year = np.array([int(s[:4]) for s in self.inits])
        self._mm = {}

    def arr(self, name):
        if name not in self._mm:
            self._mm[name] = np.load(os.path.join(self.dir, f"{name}.npy"), mmap_mode="r")
        return self._mm[name]

    def select(self, lo=None, hi=None):
        """Indices of collected inits with lo <= init <= hi (YYYYMMDD strings)."""
        ok = self.done.copy()
        if lo:
            ok &= self.inits >= lo
        if hi:
            ok &= self.inits <= hi
        return np.flatnonzero(ok)

    # ---- building blocks (float32, one lead at a time) ----------------------
    def lead(self, name, idx, lead):
        return np.asarray(self.arr(name)[idx, lead, :], dtype=np.float32)

    def p0(self, name, idx):
        return np.asarray(self.arr(name)[idx, :], dtype=np.float32)

    def gw_mod(self, idx, lead, source, alpha, w):
        """source: 'none', 'aurora', 'persistence', 'damped', 'obs' (ERA), 'p0obs' (ERA at init)."""
        if source == "none" or alpha == 0:
            return 1.0
        if source == "obs":
            D, T = self.lead("ERA_GWD_obs", idx, lead), self.lead("ERA_GWT_obs", idx, lead)
        elif source == "p0obs":
            D, T = self.p0("ERA_P0_GWD_obs", idx), self.p0("ERA_P0_GWT_obs", idx)
        else:
            D, T = self.lead(f"S2S_GWD_{source}", idx, lead), self.lead(f"S2S_GWT_{source}", idx, lead)
        return 1 + alpha * (w * np.nan_to_num(D) + (1 - w) * np.nan_to_num(T))

    def bases(self, who, idx, lead, comps=COMPS):
        if who == "P0":
            return {k: self.p0(f"ERA_P0_BASE_{k}", idx) for k in comps}
        return {k: self.lead(f"{who}_BASE_{k}", idx, lead) for k in comps}


def comb_from(bases, mod=1.0, weights=None, min_active=2):
    """bases: {comp: (n, cell)}; weights: None (equal 1/len) or {comp: (cell,) or (n, cell)}.
    Returns COMB with NaN where not evaluable, and the per-component FDII."""
    comps = list(bases)
    valid = np.isfinite(bases[comps[0]])
    fdii = {k: np.nan_to_num(bases[k]) * mod for k in comps}
    active = sum((fdii[k] > 0).astype(np.int8) for k in comps)
    if weights is None:
        comb = sum(fdii[k] for k in comps) / len(comps)
    else:
        comb = sum(weights[k] * fdii[k] for k in comps)
    comb = np.where(active >= min_active, comb, 0).astype(np.float32)
    comb[~valid] = np.nan
    for k in comps:
        fdii[k][~valid] = np.nan
    return comb, fdii


# ---- statistics ----------------------------------------------------------------
def block_counts(n, n_boot, block_len, seed=0):
    """Circular moving-block bootstrap: (n_boot, n) resampling counts over the
    (date-sorted) inits; blocks of consecutive inits keep the temporal and
    overlapping-window dependence."""
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(n / block_len))
    C = np.zeros((n_boot, n), np.float64)
    for b in range(n_boot):
        starts = rng.integers(0, n, nb)
        idx = ((starts[:, None] + np.arange(block_len)[None, :]) % n).ravel()[:n]
        np.add.at(C[b], idx, 1)
    return C


def corr_weighted(C, x, y, m):
    """Pearson r per cell under resampling counts C (B, n). x, y: (n, cell), m: valid mask.
    Returns (B, cell). Rows of C = 1 give the plain estimate."""
    x = np.where(m, x, 0).astype(np.float64)
    y = np.where(m, y, 0).astype(np.float64)
    mm = m.astype(np.float64)
    n = C @ mm
    sx, sy = C @ x, C @ y
    sxx, syy, sxy = C @ (x * x), C @ (y * y), C @ (x * y)
    with np.errstate(invalid="ignore", divide="ignore"):
        cov = sxy / n - (sx / n) * (sy / n)
        vx = sxx / n - (sx / n) ** 2
        vy = syy / n - (sy / n) ** 2
        r = cov / np.sqrt(vx * vy)
    r[(vx <= 1e-12) | (vy <= 1e-12) | (n < 10)] = np.nan     # zero-variance / too few samples
    return r


def wmean(a, w, axis=-1):
    """Area-weighted mean ignoring NaN along the cell axis."""
    ok = np.isfinite(a)
    return np.where(ok, a, 0) @ w / (ok @ w) if a.ndim == 2 else np.nansum(a * w) / np.sum(w[ok])


def bh_fdr(p, q):
    """Benjamini-Hochberg: boolean mask of discoveries (NaN p ignored)."""
    p = np.asarray(p, float)
    ok = np.isfinite(p)
    out = np.zeros(p.shape, bool)
    ps = np.sort(p[ok])
    m = ps.size
    if m == 0:
        return out
    below = ps <= q * np.arange(1, m + 1) / m
    if below.any():
        thr = ps[np.max(np.flatnonzero(below))]
        out[ok] = p[ok] <= thr
    return out


def to_grid(vals, cells, shape2d):
    """(..., cell) -> (..., lat, lon) with NaN off the cached cells."""
    g = np.full(vals.shape[:-1] + (shape2d[0] * shape2d[1],), np.nan, np.float32)
    g[..., cells] = vals
    return g.reshape(vals.shape[:-1] + shape2d)
