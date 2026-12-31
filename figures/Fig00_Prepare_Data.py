# =============================================================================
# Fig00_Prepare_Data.py — derived fields for the manuscript figures
# =============================================================================
# Run once after 09_Verification (≈30-60 min); the Figure_XX scripts only plot.
# Reads <OUT_ROOT>/6_FDII_Cache (+ 8_Weights, 9_Verification climatology,
# cropland mask) and writes <FIG_DIR>/_data/:
#
#   percell.npz   per lead (9) x land cell, validation inits (>= VAL_START):
#                 r_<k>       fixed-lead temporal r, S2S vs ERA5-Land, k = SM TP ET VPD
#                             (component FDII, GW-free BASE) and C (equal-weight COMB,
#                             no GW), WC (LOYO-weighted COMB), Pers (ERA at init -> COMB),
#                             PersSM (ERA SM at init -> ERA SM)
#                 cnt_<k>_{a,b,c,d}      per-cell event counts (FDII > 0) for k = C, WC,
#                             SM, PersC, PersWC, PersSM; gscnt_* = growing-season windows only
#                 mean_ERA_C, mean_S2S_C mean FDII_C over the validation inits
#                 gwhi_C, gwlo_C, gwhi_occ, gwlo_occ  ERA FDII_C mean / occurrence for
#                             inits in the upper / lower tercile (per cell) of the initial
#                             groundwater-drought term D (GLDAS, window ending at init)
#   pooled.npz    per init, spatially pooled (cos-lat weighted) scores for Fig. 3:
#                 r, nrmse_num, nrmse_den, bs_f, bs_c  [var, zone, lead, init]
#   clim.npz      ERA5-Land FD climatology 2016-2025 from the non-overlapping chain of
#                 unique pentad windows (as 09 occurrence): freq, intensity, severity,
#                 onsets_per_year, seas_freq (DJF MAM JJA SON), gs_freq (cropland
#                 growing season), years
# Definitions match 09_Verification: reference = ERA5-Land FDII_C without GW,
# common valid samples m = finite(reference) & finite(persistence).
# =============================================================================
import os
THREADS = 8                                   # BLAS threads
os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")   # huge-page compaction is very slow when server RAM is tight
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, str(THREADS))
import sys
import argparse
import numpy as np
import pandas as pd
import xarray as xr
from tqdm.auto import tqdm
sys.path.insert(0, os.path.dirname(os.path.abspath(globals().get(
    "__file__", os.path.join(os.getcwd(), "_")))))
import fig_common as F                        # noqa: E402
from fig_common import Cache, COMPS, comb_from  # noqa: E402

# =========================================================
# CONFIG
# =========================================================
VAL_START = F.VAL_START
LEADS = list(range(F.N_LEADS))
POOL_VARS = ["SM", "TP", "ET", "VPD", "C", "WC", "Pers"]
ZONES = F.ZONES
MIN_POOL_CELLS = 100                          # per-init pooled score needs >= this many cells
GW_TERCILES = (1 / 3, 2 / 3)                  # lower / upper tercile of the initial GW term D
SEASONS = {"DJF": (12, 1, 2), "MAM": (3, 4, 5), "JJA": (6, 7, 8), "SON": (9, 10, 11)}
STEPS = ["percell", "pooled", "clim"]         # parts to (re)compute


# =========================================================
# HELPERS
# =========================================================
def counts(f, o, m, gs=None):
    """Per-cell contingency counts of events f > 0 vs o > 0 on mask m (and gs)."""
    mm = m if gs is None else (m & gs)
    fe, oe = (f > 0) & mm, (o > 0) & mm
    a = (fe & oe).sum(0); b = (fe & ~oe).sum(0); c = (~fe & oe).sum(0)
    d = mm.sum(0) - a - b - c
    return [x.astype(np.float32) for x in (a, b, c, d)]


def pooled_scores(f, o, m, pc, zw):
    """Per-init cos-lat weighted r, NRMSE parts and Brier scores within each zone."""
    out = {}
    fb, ob = (f > 0), (o > 0)
    f0, o0 = np.where(m, f, 0).astype(np.float64), np.where(m, o, 0).astype(np.float64)
    mm = m.astype(np.float64)
    for z, w in zw.items():
        sw, nn = mm @ w, mm @ (w > 0)
        sf, so = f0 @ w, o0 @ w
        sff, soo, sfo = (f0 * f0) @ w, (o0 * o0) @ w, (f0 * o0) @ w
        with np.errstate(invalid="ignore", divide="ignore"):
            cov = sfo / sw - sf * so / sw ** 2
            vf, vo = sff / sw - (sf / sw) ** 2, soo / sw - (so / sw) ** 2
            r = cov / np.sqrt(vf * vo)
        num = sff - 2 * sfo + soo
        den = soo - so ** 2 / np.where(sw > 0, sw, np.nan)
        bsf = (np.where(m, (fb.astype(np.float64) - ob) ** 2, 0)) @ w
        bsc = (np.where(m, (np.nan_to_num(pc) - ob) ** 2, 0)) @ w
        bad = (nn < MIN_POOL_CELLS) | ~(vf > 1e-12) | ~(vo > 1e-12)
        r[bad] = np.nan
        out[z] = (r, num, den, bsf, bsc)
    return out


# =========================================================
# MAIN
# =========================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", nargs="*", default=STEPS)
    args, _ = ap.parse_known_args()
    F.ensure_dirs()
    cache = Cache(F.CACHE_DIR)
    w = cache.w_area
    lat_c = cache.lat
    idx = cache.select(VAL_START)
    n = idx.size
    print(f"Validation inits: {n} ({cache.inits[idx[0]]} .. {cache.inits[idx[-1]]}); cells {cache.cells.size:,}")

    # weights (08, LOYO by init year) as in 09
    W = np.load(os.path.join(F.WEIGHTS_DIR, "weights_v2.npz"), allow_pickle=True)
    if str(W["mode"]) == "loyo":
        yi = np.searchsorted(W["years"], cache.year[idx])
        wts = {k: W["W_loyo"][yi, j].astype(np.float32) for j, k in enumerate(COMPS)}
    else:
        wts = {k: np.broadcast_to(W["W_cal"][j][None, :], (n, cache.cells.size)) for j, k in enumerate(COMPS)}
    tot = sum(wts[k] for k in COMPS)
    wts = {k: wts[k] / np.where(tot > 0, tot, 1) for k in COMPS}

    # cropland growing season per (pentad bin, cell)
    cm = xr.open_dataset(F.CROP_MASK)
    gs_cells = cm["gs_pentad"].values.reshape(73, -1)[:, cache.cells].astype(bool)   # (73, cell)

    p0 = cache.bases("P0", idx, None)
    pers, _ = comb_from(p0)
    pers_wc, _ = comb_from(p0, weights=wts)

    # ---------------- per-cell fields -------------------------------------------
    if "percell" in args.steps:
        L = len(LEADS); nc = cache.cells.size
        out = {}
        def put(name, li, val):
            if name not in out:
                out[name] = np.full((L, nc), np.nan, np.float32)
            out[name][li] = val
        D0 = cache.p0("ERA_P0_GWD_obs", idx)                                   # initial GW drought term
        q_lo, q_hi = np.nanquantile(D0, GW_TERCILES, axis=0)
        hi, lo = D0 >= q_hi[None], D0 <= q_lo[None]
        for li, lead in enumerate(tqdm(LEADS, desc="Per-cell fields", unit="lead")):
            be, bs = cache.bases("ERA", idx, lead), cache.bases("S2S", idx, lead)
            ref, _ = comb_from(be)
            m = np.isfinite(ref) & np.isfinite(pers)
            fc, _ = comb_from(bs)
            fw, _ = comb_from(bs, weights=wts)
            pb = np.array([F._C.pentad_bin(pd.Timestamp(t).date()) for t in cache.valid_time[idx, lead]])
            gs = gs_cells[pb]                                                   # (n, cell)
            put("r_C", li, F.percell_r(fc, ref, m))
            put("r_WC", li, F.percell_r(fw, ref, m))
            put("r_Pers", li, F.percell_r(pers, ref, m))
            for k in COMPS:
                mk = np.isfinite(be[k]) & np.isfinite(p0[k])
                put(f"r_{k}", li, F.percell_r(bs[k], be[k], mk))
                if k == "SM":
                    put("r_PersSM", li, F.percell_r(p0[k], be[k], mk))
            msm = np.isfinite(be["SM"]) & np.isfinite(p0["SM"])
            for name, f_, o_, mm in (("C", fc, ref, m), ("WC", fw, ref, m), ("PersC", pers, ref, m),
                                     ("PersWC", pers_wc, ref, m), ("SM", bs["SM"], be["SM"], msm),
                                     ("PersSM", p0["SM"], be["SM"], msm)):
                for tag, g in (("cnt", None), ("gscnt", gs)):
                    for s, v in zip("abcd", counts(np.nan_to_num(f_), np.nan_to_num(o_), mm, g)):
                        put(f"{tag}_{name}_{s}", li, v)
            put("mean_ERA_C", li, np.nanmean(np.where(m, ref, np.nan), 0))
            put("mean_S2S_C", li, np.nanmean(np.where(m, fc, np.nan), 0))
            with np.errstate(invalid="ignore"):
                for tag, sel in (("gwhi", hi), ("gwlo", lo)):
                    mm = m & sel
                    nn = mm.sum(0)
                    put(f"{tag}_C", li, np.where(nn > 0, np.where(mm, ref, 0).sum(0) / nn, np.nan))
                    put(f"{tag}_occ", li, np.where(nn > 0, ((ref > 0) & mm).sum(0) / nn, np.nan))
            del be, bs, ref, fc, fw, m, gs
        np.savez(os.path.join(F.DATA_DIR, "percell.npz"), **out, leads=np.arange(1, L + 1), n_inits=n)
        print(f"Saved {os.path.join(F.DATA_DIR, 'percell.npz')}")

    # ---------------- pooled per-init scores (Fig. 3) -------------------------------
    if "pooled" in args.steps:
        zw = {z: w * ((np.abs(lat_c) >= a) & (np.abs(lat_c) < b)) for z, (a, b) in ZONES.items()}
        cf = np.load(os.path.join(F.VER_DIR, "_clim_freq_cache.npz"))        # written by 09
        E, Nn = cf["E"], cf["Nn"]
        years = list(np.unique(cache.year)); yv = {y: i for i, y in enumerate(years)}
        E_tot, N_tot = E.sum(0), Nn.sum(0)
        shp = (len(POOL_VARS), len(ZONES), len(LEADS), n)
        arr = {k: np.full(shp, np.nan) for k in ("r", "nrmse_num", "nrmse_den", "bs_f", "bs_c")}
        for li, lead in enumerate(tqdm(LEADS, desc="Pooled scores", unit="lead")):
            be, bs = cache.bases("ERA", idx, lead), cache.bases("S2S", idx, lead)
            ref, _ = comb_from(be)
            m = np.isfinite(ref) & np.isfinite(pers)
            vt = pd.DatetimeIndex(cache.valid_time[idx, lead])
            pc = np.zeros((n, cache.cells.size), np.float32)
            for j in range(n):                                       # LOYO climatological probability (09)
                y, mo = yv.get(vt[j].year), vt[j].month - 1
                num = E_tot[mo] - (E[y, mo] if y is not None else 0)
                den = N_tot[mo] - (Nn[y, mo] if y is not None else 0)
                with np.errstate(invalid="ignore", divide="ignore"):
                    pc[j] = num / den
            fc, _ = comb_from(bs)
            fw, _ = comb_from(bs, weights=wts)
            series = {"C": (fc, ref), "WC": (fw, ref), "Pers": (pers, ref)}
            for k in COMPS:
                series[k] = (np.nan_to_num(bs[k]), np.nan_to_num(be[k]))
            for vi, v in enumerate(POOL_VARS):
                f_, o_ = series[v]
                mm = m if v in ("C", "WC", "Pers") else (m & np.isfinite(be[v]) & np.isfinite(bs[v]))
                res = pooled_scores(f_, o_, mm, pc, zw)
                for zi, z in enumerate(ZONES):
                    for key, val in zip(("r", "nrmse_num", "nrmse_den", "bs_f", "bs_c"), res[z]):
                        arr[key][vi, zi, li] = val
        np.savez(os.path.join(F.DATA_DIR, "pooled.npz"), **arr, vars=np.array(POOL_VARS),
                 zones=np.array(list(ZONES)), leads=np.arange(1, len(LEADS) + 1),
                 inits=cache.inits[idx])
        print(f"Saved {os.path.join(F.DATA_DIR, 'pooled.npz')}")

    # ---------------- ERA FD climatology (Figs. 2 and 8) ---------------------
    if "clim" in args.steps:
        all_idx = cache.select()
        first = {}
        for j in all_idx:
            for lead in range(cache.valid_time.shape[1]):
                d = cache.valid_time[j, lead]
                if not np.isnat(d) and d not in first:
                    first[d] = (j, lead)
        chain, last = [], None
        for d in sorted(first):
            if last is None or (d - last).astype(int) >= 5:
                chain.append(d); last = d
        nc = cache.cells.size
        ev_n = np.zeros(nc); ok_n = np.zeros(nc); int_sum = np.zeros(nc)
        sev_sum = np.zeros(nc); n_ev = np.zeros(nc); run = np.zeros(nc); onset = np.zeros(nc)
        s_ev = np.zeros((4, nc)); s_ok = np.zeros((4, nc)); g_ev = np.zeros(nc); g_ok = np.zeros(nc)
        prev = np.zeros(nc, bool)
        smap = {mo: i for i, ms in enumerate(SEASONS.values()) for mo in ms}
        for d in tqdm(chain, desc="FD climatology (unique windows)", unit="window"):
            j, lead = first[d]
            e = comb_from(cache.bases("ERA", np.array([j]), lead))[0][0]
            ok = np.isfinite(e); ev = (e > 0) & ok
            ev_n += ev; ok_n += ok; int_sum += np.where(ev, e, 0)
            onset += ev & ~prev
            ended = prev & ~ev
            sev_sum += np.where(ended, run, 0); n_ev += ended
            run = np.where(ev, run + np.nan_to_num(e), 0)
            prev = ev
            dt = pd.Timestamp(d)
            si = smap[dt.month]; s_ev[si] += ev; s_ok[si] += ok
            g = gs_cells[F._C.pentad_bin(dt.date())]
            g_ev += ev & g; g_ok += ok & g
        sev_sum += np.where(prev, run, 0); n_ev += prev                 # events still running at the end
        yrs = sorted({pd.Timestamp(d).year for d in chain})
        with np.errstate(invalid="ignore", divide="ignore"):
            res = dict(freq=ev_n / ok_n, intensity=int_sum / ev_n, severity=sev_sum / n_ev,
                       onsets_per_year=onset / (len(chain) * 5 / 365.25), seas_freq=s_ev / s_ok, gs_freq=g_ev / g_ok)
        res = {k: np.where(np.isfinite(v), v, np.nan).astype(np.float32) for k, v in res.items()}
        res["intensity"][ev_n == 0] = np.nan; res["severity"][n_ev == 0] = np.nan
        np.savez(os.path.join(F.DATA_DIR, "clim.npz"), **res, years=np.array(yrs), n_windows=len(chain),
                 seasons=np.array(list(SEASONS)))
        print(f"Saved {os.path.join(F.DATA_DIR, 'clim.npz')} ({len(chain)} windows, {yrs[0]}-{yrs[-1]})")


if __name__ == "__main__":
    main()
