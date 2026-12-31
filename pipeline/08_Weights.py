# =============================================================================
# 08  COMPONENT WEIGHTS AND REDUNDANCY (diagnostics; the paper uses equal weights)
# =============================================================================
# Skill-based component weights, their stability and inter-component redundancy:
#   - skill r_v(cell) = fixed-lead temporal correlation of S2S BASE_v with ERA
#     BASE_v across inits (GW-free components), averaged over LEADS
#   - weight w_v = max(r_v, 0) / sum_v max(r_v, 0); equal weights where no
#     component has positive skill
#   - MODE "loyo": weights for year Y are estimated from all OTHER years
#     (cross-validated, ~9 years of data, no leakage into year Y);
#     MODE "calibration": from inits <= CAL_END only (2 years)
#   - stability: weights from 2016 vs 2017 (calibration halves) and the spread
#     of the leave-one-year-out weights across years
#   - redundancy: temporal correlation between components (ERA and S2S)
# A weighted index (diagnostic only) is built in 09 with the SAME >= 2 active-component gate
# as the equal-weight index (comb_from in fd_cache.py). Drop-one-component
# experiments in 09 give the interaction-aware contribution of each component.
# Output: <cache>/weights_v2.npz (read by 09), weights_v2_maps.nc,
#         weights_v2_stability.csv, weights_v2_redundancy.csv
# =============================================================================
import os, argparse
import numpy as np
import pandas as pd
import xarray as xr
from tqdm.auto import tqdm
import sys
# make fd_cache importable also from a Jupyter / VS Code Interactive Window
sys.path.insert(0, os.path.dirname(os.path.abspath(globals().get("__file__", os.path.join(os.getcwd(), "_")))))
from fd_cache import Cache, COMPS, corr_weighted, wmean, to_grid

# =========================================================
# CONFIG
# =========================================================
import fd_common as _C
BASE_DIR = _C.DATA_ROOT
CACHE_DIR = _C.DIRS["cache"]          # written by 06_FDII.py
CAL_END = "20171116"             # calibration rows end where 07 ends
LEADS = list(range(9))
LOYO_BUFFER = "1116"            # weights for year Y also leave out inits of Y-1 from this
                                # MMDD on (their leads verify in January of Y)
MODE = "loyo"                   # "loyo" or "calibration" (both are always saved; MODE is the one 07 uses)


def weights_from_r(r):
    """r: {comp: (..., cell)} -> {comp: weights}, equal where no positive skill."""
    pos = {k: np.clip(np.nan_to_num(r[k]), 0, None) for k in COMPS}
    tot = sum(pos.values())
    eq = tot <= 0
    return {k: np.where(eq, 1 / len(COMPS), pos[k] / np.where(eq, 1, tot)).astype(np.float32) for k in COMPS}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", default=None)
    args, _ = ap.parse_known_args()
    cache = Cache(args.cache_dir or CACHE_DIR)
    OUT = _C.DIRS["weights"]; os.makedirs(OUT, exist_ok=True)
    idx = cache.select()
    yrs = cache.year[idx]
    years = np.unique(yrs)
    w = cache.w_area
    print(f"Inits: {idx.size}, years {years.min()}-{years.max()}, land cells {cache.cells.size:,}")

    # resampling matrices: row = training set
    ini = cache.inits[idx]
    rows = {f"loyo_{Y}": (yrs != Y) & ~((yrs == Y - 1) & (ini >= f"{Y - 1}{LOYO_BUFFER}")) for Y in years}
    rows["calibration"] = cache.inits[idx] <= CAL_END
    for Y in years[years <= int(CAL_END[:4])]:
        rows[f"cal_{Y}"] = yrs == Y                     # calibration halves (stability)
    names = list(rows)
    C = np.vstack([rows[n] for n in names]).astype(np.float64)

    r_sum = {k: np.zeros((len(names), cache.cells.size)) for k in COMPS}
    r_cnt = {k: np.zeros((len(names), cache.cells.size)) for k in COMPS}
    red = []
    for lead in tqdm(LEADS, desc="Leads", unit="lead"):
        bs = cache.bases("S2S", idx, lead)
        be = cache.bases("ERA", idx, lead)
        for k in COMPS:
            m = np.isfinite(bs[k]) & np.isfinite(be[k])
            r = corr_weighted(C, bs[k], be[k], m)
            ok = np.isfinite(r)
            r_sum[k] += np.where(ok, r, 0)
            r_cnt[k] += ok
        # redundancy: inter-component temporal correlation (all inits)
        one = np.ones((1, idx.size))
        for who, b in (("ERA", be), ("S2S", bs)):
            for i, a in enumerate(COMPS):
                for c in COMPS[i + 1:]:
                    m = np.isfinite(b[a]) & np.isfinite(b[c])
                    rr = corr_weighted(one, b[a], b[c], m)
                    red.append(dict(who=who, lead=lead + 1, pair=f"{a}-{c}", r_land=float(wmean(rr, w)[0]),
                                    frac_cells_r_gt_0_5=float(np.nansum((rr[0] > 0.5) * w) / np.sum(w[np.isfinite(rr[0])]))))
    with np.errstate(invalid="ignore", divide="ignore"):
        r_mean = {k: r_sum[k] / r_cnt[k] for k in COMPS}
    W = weights_from_r(r_mean)                           # {comp: (n_rows, cell)}

    loyo_i = [names.index(f"loyo_{Y}") for Y in years]
    W_loyo = np.stack([W[k][loyo_i] for k in COMPS], 1)  # (year, comp, cell)
    W_cal = np.stack([W[k][names.index("calibration")] for k in COMPS], 0)
    np.savez(os.path.join(OUT, "weights_v2.npz"), years=years, comps=np.array(COMPS),
             W_loyo=W_loyo, W_cal=W_cal, mode=MODE,
             r_loyo=np.stack([r_mean[k][loyo_i] for k in COMPS], 1).astype(np.float32),
             r_cal=np.stack([r_mean[k][names.index("calibration")] for k in COMPS], 0).astype(np.float32))

    # ---- stability ---------------------------------------------------------------
    st = []
    cal_years = [n for n in names if n.startswith("cal_")]
    if len(cal_years) >= 2:
        a, b = names.index(cal_years[0]), names.index(cal_years[1])
        dom_a = np.argmax(np.stack([W[k][a] for k in COMPS]), 0)
        dom_b = np.argmax(np.stack([W[k][b] for k in COMPS]), 0)
        for k in COMPS:
            x, y = W[k][a], W[k][b]
            ok = np.isfinite(x) & np.isfinite(y)
            pc = np.corrcoef(x[ok], y[ok])[0, 1]
            st.append(dict(test=f"{cal_years[0]} vs {cal_years[1]}", comp=k, pattern_r=pc,
                           mean_abs_diff=float(np.sum(np.abs(x - y)[ok] * w[ok]) / w[ok].sum())))
        st.append(dict(test=f"{cal_years[0]} vs {cal_years[1]}", comp="dominant",
                       pattern_r=np.nan, mean_abs_diff=float(np.sum((dom_a != dom_b) * w) / w.sum())))
    for j, k in enumerate(COMPS):
        sd = W_loyo[:, j].std(0)
        st.append(dict(test="LOYO spread across years", comp=k, pattern_r=np.nan,
                       mean_abs_diff=float(np.sum(sd * w) / w.sum())))
    pd.DataFrame(st).to_csv(os.path.join(OUT, "weights_v2_stability.csv"), index=False)
    pd.DataFrame(red).to_csv(os.path.join(OUT, "weights_v2_redundancy.csv"), index=False)

    # ---- maps ----------------------------------------------------------------------
    m = np.load(os.path.join(cache.dir, "meta.npz"), allow_pickle=True)
    ds = xr.Dataset(coords={"year": years, "comp": COMPS, "lat": m["grid_lat"], "lon": m["grid_lon"]})
    ds["W_loyo"] = (("year", "comp", "lat", "lon"), to_grid(W_loyo, cache.cells, cache.shape2d))
    ds["W_cal"] = (("comp", "lat", "lon"), to_grid(W_cal, cache.cells, cache.shape2d))
    ds["W_loyo_sd"] = (("comp", "lat", "lon"), to_grid(W_loyo.std(0), cache.cells, cache.shape2d))
    ds.attrs = {"description": "FDII component weights v2: normalized positive fixed-lead skill of S2S BASE_v "
                               f"vs ERA BASE_v, mean over leads {[l + 1 for l in LEADS]}",
                "dominant_change_note": "see weights_v2_stability.csv"}
    ds.to_netcdf(os.path.join(OUT, "weights_v2_maps.nc"),
                 encoding={v: {"zlib": True, "complevel": 4} for v in ds.data_vars})
    print("Saved weights_v2.npz, weights_v2_maps.nc, weights_v2_stability.csv, weights_v2_redundancy.csv")
    print(pd.DataFrame(st).to_string(index=False))


if __name__ == "__main__":
    main()
