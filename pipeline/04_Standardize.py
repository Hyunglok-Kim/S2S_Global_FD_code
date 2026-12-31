# =============================================================================
# 04  STANDARDIZATION (ERA5-Land reference, S2S, groundwater) on land cells
# =============================================================================
# vpd = physical VPD (kPa). ERA5-Land: daily es(T) - es(Td) from the
# daily-mean t2m and td (C.vpd_kpa), S2S: the same from 02 (vpd.npy). It is
# standardized like every other variable (replaces the proxy (z_t2m - z_td)/sqrt2).
# the leave-one-year-out pools are contiguous in time across 31 Dec / 1 Jan
# (pool_wrap): the window around a late-December target continues into January of
# the NEXT year, and that block is what is left out (rather than wrapping within the
# same calendar year, so January of the next year (adjacent, overlapping valid
# dates) stayed in the climatology of late-December targets.
# the same correction also for lhf (day-1 mean flux from 02).
# Initial-state correction (IC_CORRECT_VARS, soil moisture): the S2S
# series in 06 is the observed ERA5-Land antecedent (P-4..P0) followed by the
# S2S pentads. IFS and ERA5-Land soil moisture differ at the start (r = 0.59 of
# S2S P1 with ERA5-Land P1), so the join P0 -> P1 looked like a >1 sigma drop in
# ~10% of cases (0.6% in ERA5-Land): spurious FDII_SM onsets at P1-P4, peaking
# at P3. The initial-state error e0 = z_obs(P0) - z_S2S(day 1) is added back
# with the model's own memory:
#   z_SM(k) = z_S2S(k) + b_k * e0,  b_k = regression of z_S2S(k) on z_S2S(day 1)
#   over all inits of the cell (model data only), clipped to [0, 1].
# e0 uses only the state at the initialization (no look-ahead).
# the reference climatology is the 30 years CLIM_YEARS = 1986-2015
# (R2: AMS/WMO recommend >= 30 years), all before the S2S period 2016-2025.
# Reference (ERA5-Land), for every window ending on day D (days D-5..D-1;
# mean, TP = sum):
#   z_obs(D) = (W(D) - mu(doy D)) / sd(doy D)
#   mu, sd   : same-calendar windows of the CLIM_YEARS, pooled over doy +-
#              POOL_DAYS; for a day inside 1986-2015 its own year is left out
#              (leave-one-year-out), days after 2015 use all 30 years
#   Windows are matched exactly to the forecast pentads (no calendar-pentad
#   offset as in v1).
# S2S (control forecast), per init and lead (window end D = init + 5k):
#   z1 = (x_S2S - mu_-y(doy D)) / sd_-y(doy D)       ERA climatology (deseasonalize)
#   z2 = (z1 - m) / s                                lead-dependent MODEL climatology:
#        m, s over the S2S inits at the same lead whose init pentad is within
#        +- POOL_BINS of the target's, other init years (leave-one-year-out).
#        Removes model drift and the scale errors of the raw fields.
#   z3 = m_obs + s_obs * z2                          (S2S_OBS_ADJUST) observed 2016-2025
#        anomaly of the same valid windows (same lead/pentad pooling, other years):
#        z2 has mean 0 over 2016-2025, but the observed z (vs 1986-2015) does not
#        (warming/drying since the base period). z3 puts S2S on the same 1986-2015
#        baseline as the ERA5-Land reference and the antecedent windows, without
#        using the target year.
# Groundwater: the same with GLDAS (2003-2025 climatology, window = mean of the
#   00 UTC states D-4..D) for the reference and the Aurora forecast.
# Extremes are WINSORIZED to +-CLIP (v1 set |z| > 5 to NaN, which discarded
#   26-29% of S2S TP on land); sd < MIN_SD (e.g. no rain, glaciers) -> NaN.
# Also written: climatological ERA5-Land t2m per day of year (frozen-soil mask),
#   GLDAS lag-1 pentad autocorrelation r1 per cell (damped-persistence GW) and
#   the GW trend scale, both from the calibration period only (<= CAL_END).
#
# Output: <OUT_ROOT>/4_Standardized/z_era_<v>.npy (day, cell)   z_s2s_<v>.npy (init, lead, cell)
#         z_gwobs.npy (day_gw, cell)  z_gwfc.npy (init, lead, cell)
#         t2m_clim_C.npy (365, cell)  gw_r1.npy (cell)  meta.json
# =============================================================================
import os, sys, json
from concurrent.futures import ProcessPoolExecutor
from datetime import date, timedelta
import numpy as np
from tqdm.auto import tqdm
sys.path.insert(0, os.path.dirname(os.path.abspath(globals().get("__file__", os.path.join(os.getcwd(), "_")))))
import fd_common as C

# =========================================================
# CONFIG
# =========================================================
VARS = ["sm", "tp", "t2m", "td", "lhf", "vpd"]
ERA_DERIVED = {"vpd": ("t2m", "td")}   # ERA5-Land daily VPD from daily t2m, td (C.vpd_kpa)
SUM_VARS = ["tp"]             # window total instead of mean
POOL_DAYS = 7                 # reference climatology: doy +- 7 (15 windows x other years)
POOL_BINS = 3                 # model climatology: init pentad +- 3 (35 days)
LEAVE_ONE_YEAR_OUT = True
CLIM_YEARS = C.CLIM_YEARS    # reference climatology years (1986-2015)
S2S_OBS_ADJUST = True         # z3 = m_obs + s_obs*z2 (S2S on the 1986-2015 baseline)
CLIP = 5.0                    # winsorize |z| at this value
MIN_SD = 1e-3
MIN_SAMPLES = 30              # model climatology: fewer samples -> NaN
IC_CORRECT_VARS = ["sm", "lhf"]   # initial-state correction of the ERA5-Land -> S2S join ([] = off);
                                 # lhf: avoids spurious ET excess at P3-P4
IC_MIN_PAIRS = 100            # fewer finite (lead, day-1) pairs in a cell -> b_k = 0
CHUNK = 10000                 # cells per task
N_WORKERS = min(16, os.cpu_count() or 1)


# =========================================================
# HELPERS
# =========================================================
def window_values(X, n_days_win=5, total=False, states=False):
    """X (day, cell) -> W (day, cell): window ending on day index d.
    states=False: days d-5..d-1 (fluxes / daily means); states=True: d-4..d."""
    ok = np.isfinite(X)
    cs = np.concatenate([np.zeros((1, X.shape[1])), np.cumsum(np.where(ok, X, 0), 0, dtype=np.float64)])
    cn = np.concatenate([np.zeros((1, X.shape[1])), np.cumsum(ok, 0)])
    W = np.full(X.shape, np.nan, np.float32)
    if states:     # rows d-4..d  -> cs[d+1] - cs[d-4]
        s = cs[5:] - cs[:-5]; n = cn[5:] - cn[:-5]
        W[4:] = np.where(n == 5, s / (1 if total else 5), np.nan)
    else:          # rows d-5..d-1 -> cs[d] - cs[d-5]
        s = cs[5:-1] - cs[:-6]; n = cn[5:-1] - cn[:-6]
        W[5:] = np.where(n == 5, s / (1 if total else 5), np.nan)
    return W


def by_year_doy(W, day0, years):
    """(day, cell) -> (year, 365, cell); 29 Feb dropped (it uses 28 Feb's stats)."""
    out = np.full((len(years), 365, W.shape[1]), np.nan, np.float32)
    yi = {y: i for i, y in enumerate(years)}
    for d in range(W.shape[0]):
        dt = day0 + timedelta(days=d)
        if dt.year in yi and not (dt.month == 2 and dt.day == 29):
            out[yi[dt.year], C.doy365(dt)] = W[d]
    return out


def pool_wrap(a, half):
    """a (year, bin, cell) -> pooled sums over bin +- half, contiguous in time: bins
    before 0 come from the previous year, bins after the last from the next year
    (missing years count as 0)."""
    z = np.zeros_like(a[:1])
    prev = np.concatenate([z, a[:-1]], 0)[:, -half:]
    nxt = np.concatenate([a[1:], z], 0)[:, :half]
    p = np.concatenate([prev, a, nxt], 1)
    c = np.concatenate([np.zeros_like(p[:, :1]), np.cumsum(p, 1)], 1)
    return c[:, 2 * half + 1:] - c[:, :-2 * half - 1]


def pooled_loyo(A, half, circular=True):
    """A (year, bin, cell). Returns mean, sd (year+1, bin, cell): row y = all
    other years (leave-one-year-out), last row = all years; pooled over
    bin +- half (circular)."""
    ok = np.isfinite(A)
    x = np.where(ok, A, 0).astype(np.float64)
    pool = lambda a: pool_wrap(a, half)
    s1, s2, n = pool(x), pool(x * x), pool(ok.astype(np.float64))
    T1, T2, TN = s1.sum(0), s2.sum(0), n.sum(0)
    rows = []
    for y in range(A.shape[0]):
        if LEAVE_ONE_YEAR_OUT:
            rows.append((T1 - s1[y], T2 - s2[y], TN - n[y]))
        else:
            rows.append((T1, T2, TN))
    rows.append((T1, T2, TN))
    mu = np.empty((len(rows),) + T1.shape, np.float32)
    sd = np.empty_like(mu)
    nn = np.empty_like(mu)
    for i, (a, b, m) in enumerate(rows):
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = a / m
            var = (b - m * mean * mean) / (m - 1)
        mu[i], sd[i], nn[i] = mean, np.sqrt(np.maximum(var, 0)), m
    return mu, sd, nn


def standardize(x, mu, sd):
    with np.errstate(invalid="ignore", divide="ignore"):
        z = (x - mu) / sd
    z[~(sd >= MIN_SD)] = np.nan
    return z


def winsor(z):
    return np.clip(z, -CLIP, CLIP) if CLIP else z


def init_stats(v, yi, init_bin, n_years):
    """v (init, cell) at one lead -> mean, sd, n per init over the inits whose init
    pentad is within +- POOL_BINS, other init years (leave-one-year-out)."""
    from scipy import sparse
    G = sparse.csr_matrix((np.ones(yi.size), (yi * 73 + init_bin, np.arange(yi.size))),
                          shape=(n_years * 73, yi.size))              # (year*bin, init) one-hot
    sh = (n_years, 73, v.shape[1])
    ok = np.isfinite(v)
    vv = np.where(ok, v, 0).astype(np.float64)
    A = (G @ vv).reshape(sh); A2 = (G @ (vv * vv)).reshape(sh); N = (G @ ok.astype(np.float64)).reshape(sh)
    pool = lambda a: pool_wrap(a, POOL_BINS)
    s1, s2, n = pool(A), pool(A2), pool(N)
    T1, T2, TN = s1.sum(0), s2.sum(0), n.sum(0)
    m1 = T1[None] - (s1 if LEAVE_ONE_YEAR_OUT else 0)
    m2 = T2[None] - (s2 if LEAVE_ONE_YEAR_OUT else 0)
    mn = TN[None] - (n if LEAVE_ONE_YEAR_OUT else 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = m1 / mn
        sd = np.sqrt(np.maximum((m2 - mn * mean * mean) / (mn - 1), 0))
    return mean[yi, init_bin], sd[yi, init_bin], mn[yi, init_bin]


def model_clim(z1, init_year, init_bin, years, z_obs=None):
    """z1 (init, lead, cell) -> z2 with lead-dependent model climatology; with z_obs
    (observed z of the same valid windows) -> z3 = m_obs + s_obs*z2."""
    yi = np.array([years.index(y) for y in init_year])
    z2 = np.full(z1.shape, np.nan, np.float32)
    for k in range(z1.shape[1]):
        mean_i, sd_i, n_i = init_stats(z1[:, k], yi, init_bin, len(years))
        with np.errstate(invalid="ignore", divide="ignore"):
            z = (z1[:, k] - mean_i) / sd_i
        z[(n_i < MIN_SAMPLES) | ~(sd_i >= MIN_SD)] = np.nan
        if z_obs is not None:
            mo, so, no = init_stats(z_obs[:, k], yi, init_bin, len(years))
            z = mo + so * z
            z[no < MIN_SAMPLES] = np.nan
        z2[:, k] = winsor(z)
    return z2


# =========================================================
# CHUNK WORKER
# =========================================================
def do_chunk(args):
    c0, c1 = args
    D = C.DIRS
    meta = json.load(open(os.path.join(D["std"], "meta.json")))
    inits = [C.to_date(s) for s in meta["inits"]]
    n_init = len(inits)
    era_years, gw_years, clim_years = meta["era_years"], meta["gw_years"], meta["clim_years"]
    day0, day0_gw = C.to_date(meta["day0"]), C.to_date(meta["day0_gw"])
    init_year = [d.year for d in inits]
    init_bin = np.array([C.pentad_bin(d) for d in inits])
    s2s_years = sorted(set(init_year))
    ends = np.array([[C.day_index(d + timedelta(days=5 * (k + 1)), day0) for k in range(C.N_LEADS)] for d in inits])
    ends_gw = np.array([[C.day_index(d + timedelta(days=5 * (k + 1)), day0_gw) for k in range(C.N_LEADS)] for d in inits])

    def rows_for(idx, base, years):
        """day index -> (year row, doy); years outside the climatology use the
        all-years row (last). Works for days beyond the data (late S2S leads)."""
        yr = np.full(idx.shape, len(years), int); dy = np.zeros(idx.shape, int)
        for p in np.ndindex(idx.shape):
            dt = base + timedelta(days=int(idx[p]))
            yr[p] = years.index(dt.year) if dt.year in years else len(years)
            dy[p] = C.doy365(dt)
        return yr, dy

    e0_idx = ends[:, 0] - 5                       # window ending at the init (P0)

    def ic_correct(v, z, mu, sd, z2, c0, c1):
        """Initial-state correction (see header). Returns corrected z2 and seam stats."""
        xa = C.read_cols(os.path.join(D["s2s_pentad"], f"{v}_d1.npy"), c0, c1).astype(np.float32)
        ya, da_ = rows_for(e0_idx, day0, clim_years)
        z1a = standardize(xa, mu[ya, da_], sd[ya, da_])
        zo0 = np.full(z1a.shape, np.nan, np.float32)
        ins = (e0_idx >= 0) & (e0_idx < z.shape[0])
        zo0[ins] = z[e0_idx[ins]]
        z2a = model_clim(z1a[:, None], init_year, init_bin, s2s_years,
                         zo0[:, None] if S2S_OBS_ADJUST else None)[:, 0]
        e0 = zo0 - z2a
        zc = np.full(z2.shape, np.nan, np.float32)
        b_all = []
        for k in range(z2.shape[1]):
            ok = np.isfinite(z2[:, k]) & np.isfinite(z2a)
            n = ok.sum(0)
            a_ = np.where(ok, z2[:, k], 0.0).astype(np.float64); b_ = np.where(ok, z2a, 0.0).astype(np.float64)
            with np.errstate(invalid="ignore", divide="ignore"):
                ma, mb = a_.sum(0) / n, b_.sum(0) / n
                cov = (a_ * b_).sum(0) / n - ma * mb
                var = (b_ * b_).sum(0) / n - mb * mb
                bk = np.clip(np.where((n >= IC_MIN_PAIRS) & (var > 0), cov / var, 0.0), 0.0, 1.0)
            b_all.append(float(np.nanmean(bk)))
            zc[:, k] = winsor(z2[:, k] + bk[None] * np.nan_to_num(e0))
            zc[:, k] = np.where(np.isfinite(e0), zc[:, k], z2[:, k])
        before = np.nanmean(np.abs(z2[:, 0] - zo0)); after = np.nanmean(np.abs(zc[:, 0] - zo0))
        return zc, (float(before), float(after), b_all)

    out = {}
    # ---- ERA reference + S2S ------------------------------------------------------
    for v in VARS:
        if v in ERA_DERIVED:
            va, vb = (C.read_cols(os.path.join(D["era_daily"], f"{u}.npy"), c0, c1) for u in ERA_DERIVED[v])
            X = C.vpd_kpa(va, vb).astype(np.float32); del va, vb
        else:
            X = C.read_cols(os.path.join(D["era_daily"], f"{v}.npy"), c0, c1).astype(np.float32)
        n_days = X.shape[0]
        W = window_values(X, total=v in SUM_VARS)
        mu, sd, _ = pooled_loyo(by_year_doy(W, day0, clim_years), POOL_DAYS)
        yr_d, dy_d = rows_for(np.arange(n_days), day0, clim_years)
        z = winsor(standardize(W, mu[yr_d, dy_d], sd[yr_d, dy_d]))
        C.write_cols(os.path.join(D["std"], f"z_era_{v}.npy"), c0, z)
        if v == "t2m":
            clim = np.nanmean(by_year_doy(W, day0, clim_years), 0) - 273.15
            C.write_cols(os.path.join(D["std"], "t2m_clim_C.npy"), c0, clim)
        xs = C.read_cols(os.path.join(D["s2s_pentad"], f"{v}.npy"), c0, c1).astype(np.float32)
        yr_s, dy_s = rows_for(ends, day0, clim_years)
        z1 = standardize(xs, mu[yr_s, dy_s], sd[yr_s, dy_s])
        zo = np.full(ends.shape + (z.shape[1],), np.nan, np.float32)   # observed z at the same windows
        inside = (ends >= 0) & (ends < n_days)
        zo[inside] = z[ends[inside]]
        z2 = model_clim(z1, init_year, init_bin, s2s_years, zo if S2S_OBS_ADJUST else None)
        if v in IC_CORRECT_VARS:
            z2, seam = ic_correct(v, z, mu, sd, z2, c0, c1)
            out[f"{v}_seam"] = seam
        C.write_cols(os.path.join(D["std"], f"z_s2s_{v}.npy"), c0, z2)
        both = np.isfinite(z2) & np.isfinite(zo)
        out[v] = (float(np.nanmean(z1)), float(np.nanmean(z2[both])), float(np.nanmean(zo[both])))

    # ---- groundwater ---------------------------------------------------------------
    G = C.read_cols(os.path.join(D["gw"], "gw_obs_daily.npy"), c0, c1).astype(np.float32)
    n_gw = G.shape[0]
    Wg = window_values(G, states=True)
    mu, sd, _ = pooled_loyo(by_year_doy(Wg, day0_gw, gw_years), POOL_DAYS)
    yr_g, dy_g = rows_for(np.arange(n_gw), day0_gw, gw_years)
    zg = winsor(standardize(Wg, mu[yr_g, dy_g], sd[yr_g, dy_g]))
    C.write_cols(os.path.join(D["std"], "z_gwobs.npy"), c0, zg)
    xf = C.read_cols(os.path.join(D["gw"], "gw_fc.npy"), c0, c1).astype(np.float32)
    yr_f, dy_f = rows_for(ends_gw, day0_gw, gw_years)
    z1 = standardize(xf, mu[yr_f, dy_f], sd[yr_f, dy_f])
    zf = model_clim(z1, init_year, init_bin, s2s_years)
    C.write_cols(os.path.join(D["std"], "z_gwfc.npy"), c0, zf)
    # damped-persistence coefficient and trend scale (calibration period only)
    cal_last = C.day_index(C.to_date(C.CAL_END), day0_gw)
    zc = zg[:cal_last + 1]
    a_, b_ = zc[5:], zc[:-5]
    ok = np.isfinite(a_) & np.isfinite(b_)
    with np.errstate(invalid="ignore", divide="ignore"):
        am = np.where(ok, a_, 0); bm = np.where(ok, b_, 0); n = ok.sum(0)
        ma, mb = am.sum(0) / n, bm.sum(0) / n
        cov = (am * bm).sum(0) / n - ma * mb
        r1 = cov / np.sqrt(((am ** 2).sum(0) / n - ma ** 2) * ((bm ** 2).sum(0) / n - mb ** 2))
    C.write_cols(os.path.join(D["std"], "gw_r1.npy"), c0, np.clip(np.nan_to_num(r1), 0, 0.999).astype(np.float32))
    drops = -(a_ - b_)[ok & ((b_ - a_) > 0)]
    sample = np.random.default_rng(c0).choice(drops, min(drops.size, 5000), replace=False) if drops.size else drops
    return c0, out, sample


def main():
    C.ensure_dirs()
    D = C.DIRS
    C.guard_config(D["std"], dict(VARS=VARS, SUM_VARS=SUM_VARS, POOL_DAYS=POOL_DAYS, POOL_BINS=POOL_BINS,
                                  LEAVE_ONE_YEAR_OUT=LEAVE_ONE_YEAR_OUT, CLIP=CLIP, MIN_SD=MIN_SD,
                                  MIN_SAMPLES=MIN_SAMPLES, REGION=C.REGION, CLIM_YEARS=CLIM_YEARS,
                                  S2S_OBS_ADJUST=S2S_OBS_ADJUST, IC_CORRECT_VARS=IC_CORRECT_VARS,
                                  IC_MIN_PAIRS=IC_MIN_PAIRS, ERA_DERIVED=ERA_DERIVED))
    cells = C.load_grid()["cells"]
    inits = [str(s) for s in np.load(os.path.join(D["s2s_pentad"], "inits.npy"))]
    n_days = np.load(os.path.join(D["era_daily"], "sm.npy"), mmap_mode="r").shape[0]
    n_gw = np.load(os.path.join(D["gw"], "gw_obs_daily.npy"), mmap_mode="r").shape[0]
    meta = dict(inits=inits, day0=C.DAY0.strftime("%Y%m%d"), day0_gw=C.DAY0_GW.strftime("%Y%m%d"),
                era_years=C.ERA_YEARS, clim_years=CLIM_YEARS, gw_years=list(range(C.GW_START.year, C.GW_END.year + 1)),
                n_days=n_days, n_days_gw=n_gw)
    json.dump(meta, open(os.path.join(D["std"], "meta.json"), "w"), indent=1)
    shapes = {**{f"z_era_{v}": (n_days, cells.size) for v in VARS},
              **{f"z_s2s_{v}": (len(inits), C.N_LEADS, cells.size) for v in VARS},
              "z_gwobs": (n_gw, cells.size), "z_gwfc": (len(inits), C.N_LEADS, cells.size),
              "t2m_clim_C": (365, cells.size), "gw_r1": (cells.size,)}
    for k, sh in shapes.items():
        f = os.path.join(D["std"], f"{k}.npy")
        if not os.path.exists(f):
            a = np.lib.format.open_memmap(f, "w+", np.float32, sh); a[:] = np.nan; a.flush(); del a
    done_f = os.path.join(D["std"], "done_chunks.json")
    done = set(json.load(open(done_f))) if os.path.exists(done_f) else set()
    chunks = [(c, min(c + CHUNK, cells.size)) for c in range(0, cells.size, CHUNK) if c not in done]
    samples, diag = [], []
    with ProcessPoolExecutor(N_WORKERS) as ex:
        for c0, out, smp in tqdm(ex.map(do_chunk, chunks), total=len(chunks), desc="Standardize (cell chunks)",
                                 unit="chunk"):
            done.add(c0); json.dump(sorted(done), open(done_f, "w"))
            samples.append(smp); diag.append(out)
            np.save(os.path.join(D["std"], f"gw_drop_sample_{c0}.npy"), smp)
    allsmp = np.concatenate([np.load(os.path.join(D["std"], f)) for f in os.listdir(D["std"])
                             if f.startswith("gw_drop_sample_")])
    cap = float(np.percentile(allsmp, 99)) if allsmp.size else 1.0
    json.dump({"trend_cap": cap, "n_sample": int(allsmp.size)}, open(os.path.join(D["std"], "gw_trend_cap.json"), "w"))
    if diag:
        print("Mean S2S anomaly (vs 1986-2015): raw (ERA climatology) -> final, and observed ERA5-Land "
              "at the same windows (final should match observed):")
        for v in VARS:
            r_, f_, o_ = (np.nanmean([d[v][i] for d in diag]) for i in range(3))
            print(f"  {v:4s} raw {r_:+.3f} -> final {f_:+.3f} | observed {o_:+.3f}")
    seams = [d[f"{v}_seam"] for v in IC_CORRECT_VARS for d in diag if f"{v}_seam" in d]
    if seams:
        print("Initial-state correction: mean |z_S2S(P1) - z_obs(P0)| before -> after, mean b_k by lead:")
        print(f"  {np.nanmean([s_[0] for s_ in seams]):.3f} -> {np.nanmean([s_[1] for s_ in seams]):.3f} | b_k",
              np.round(np.nanmean([s_[2] for s_ in seams], 0), 3))
    print(f"GW trend cap (99th pct of 5-day z drops, <= {C.CAL_END}): {cap:.3f}")
    print("Done:", D["std"])


if __name__ == "__main__":
    main()
