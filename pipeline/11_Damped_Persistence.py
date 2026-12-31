# =============================================================================
# 11  S2S vs damped persistence: alternative persistence benchmarks
# =============================================================================
# Add-on to 09 (does not change any earlier output). The S2S forecast is the
# main configuration (noGW, equal weights). The reference is the same ERA5-Land
# FDII_C, on the same validation inits (>= VAL_START), verified per lead.
#
# Benchmarks (all use only data up to the initialization):
#   Persistence          ERA5-Land FDII_C at P0, held for all leads (= 09)
#   Damped persistence   FDII_C(P0) * rho_k ; rho_k per cell and lead = correlation
#                        of FDII_C(P0) with FDII_C(P_k) over the calibration inits
#                        (< CAL_END), clipped to [0, 1]; cells where it is undefined
#                        take the land-mean rho_k
#   Anomaly persistence  component anomalies X_v(P0) held for P1..P9, FDII_v and
#                        FDII_C recomputed with the 06 code (observed P-4..P0)
#   Logistic regression  statistical initial-state forecast of 12 (if present)
#   Damped anomaly pers. X_v(P0) * ACF_v(k); ACF_v = lag-k pentad autocorrelation
#                        of the ERA5-Land anomaly per cell, 1986-2015 (the cached
#                        ACF of Fig. S8, fig18_acf.npz), clipped to [0, 1]
# Scores (09 definitions, fixed cell set, block bootstrap, BH-FDR):
#   land-mean r of S2S and of each benchmark, gain Δr with 95% CI, % of cells with
#   a significant gain; POD, FAR, ETS, SEDI, BIAS; BSS of S2S relative to each
#   benchmark; MSE skill score of S2S relative to each benchmark (MSESS, pooled
#   area-weighted MSE). Damping matters for MSE; it cannot change r at a fixed lead.
# Outputs: <OUT_ROOT>/11_Damped_Persistence/
#   anom_pers_comb.npy, anom_damped_comb.npy (val init, lead, cell) float16,
#   rho_fdii.npz, scores_continuous.csv, scores_events.csv, maps_skill.nc
# =============================================================================
import os, sys, json, importlib.util
THREADS_PER_WORKER = 8               # BLAS threads per lead worker
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, str(THREADS_PER_WORKER))
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import xarray as xr
from tqdm.auto import tqdm
CODE_DIR = os.path.dirname(os.path.abspath(globals().get(
    "__file__", os.path.join(os.getcwd(), "_"))))
sys.path.insert(0, CODE_DIR)
import fd_common as C
from fd_cache import Cache, COMPS, comb_from, corr_weighted, block_counts, bh_fdr, to_grid

# =========================================================
# CONFIG
# =========================================================
OUT_DIR = os.path.join(C.OUT_ROOT, "11_Damped_Persistence")
ACF_NPZ = os.path.join(C.OUT_ROOT, "Figures", "_data", "fig18_acf.npz")   # component ACF 1986-2015 (written by figures/FigS8_Component_Memory.py)
VAL_START = "20180101"               # validation inits (as 09)
CAL_END = "20171116"                 # calibration inits for rho of FDII_C (as 07)
EXPERIMENT_GW = "none"               # S2S forecast: main configuration (no groundwater)
BENCH = ["Persistence", "Damped persistence", "Anomaly persistence", "Damped anomaly persistence"]
LR_NAME = "Logistic regression"       # from 12_Logistic_Benchmark.py (lr_prob / lr_event); added when present
if os.path.exists(os.path.join(C.OUT_ROOT, "11_Damped_Persistence", "lr_event.npy")):
    BENCH = BENCH + [LR_NAME]
RHO_CLIP = (0.0, 1.0)
N_BOOT = 500
BLOCK_LEN = 16
MIN_REF_EVENTS = 5
FDR_Q = 0.10
CI_Z = 1.959964                      # estimate +- 1.96 bootstrap SD (CI_METHOD "se" of 09)
N_INIT_WORKERS = min(48, os.cpu_count() or 1)                  # step 1 (anomaly benchmarks)
N_LEAD_WORKERS = min(9, os.cpu_count() or 1)                   # step 3 (verification)
Z_VARS = ("sm", "tp", "lhf", "vpd")
ACF_KEY = {"sm": "SM", "tp": "TP", "lhf": "ET", "vpd": "VPD"}

_M = {}                              # 06 module + its state (per process)
_G = {}                              # step 3 shared inputs (fork)


# =========================================================
# STEP 1: anomaly-persistence FDII_C with the 06 code
# =========================================================
def _load06():
    spec = importlib.util.spec_from_file_location("fdii06", os.path.join(CODE_DIR, "06_FDII.py"))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    D = C.DIRS
    meta = json.load(open(os.path.join(D["std"], "meta.json")))
    S = m._S
    S["meta"], S["inits"] = meta, meta["inits"]
    S["day0"] = C.to_date(meta["day0"])
    S["z"] = {f"z_era_{v}": np.load(os.path.join(D["std"], f"z_era_{v}.npy"), mmap_mode="r") for v in Z_VARS}
    S["thr"] = {k: np.load(os.path.join(D["threshold"], f"{k}.npy"), mmap_mode="r")
                for k in ("SM20", "SM40", "TP20", "ET20", "VPD80", "TP20_MM") +
                tuple(m.ON_THR.values()) + tuple(m.SC_THR.values())}
    S["thr_years"] = json.load(open(os.path.join(D["threshold"], "meta.json")))["years"]
    S["t2m_clim"] = np.load(os.path.join(D["std"], "t2m_clim_C.npy"), mmap_mode="r")
    a = np.load(ACF_NPZ)
    _M["acf"] = {v: np.clip(np.nan_to_num(a[ACF_KEY[v]], nan=0.0), *RHO_CLIP).astype(np.float32) for v in Z_VARS}
    _M["mod"] = m
    _M["out"] = {k: np.load(os.path.join(OUT_DIR, f"{k}.npy"), mmap_mode="r+") for k in ("anom_pers_comb", "anom_damped_comb")}


def _anom_init(args):
    row, i = args                                   # row in the output, index in meta inits
    if not _M:
        _load06()
    m, S = _M["mod"], _M["mod"]._S
    init = C.to_date(S["inits"][i])
    ends = m.window_ends(init)
    di = [C.day_index(d, S["day0"]) for d in ends]
    era = {v: m.rows(S["z"][f"z_era_{v}"], di) for v in Z_VARS}
    th, fz = m.thresholds(ends), m.frozen(ends)
    for name, damp in (("anom_pers_comb", False), ("anom_damped_comb", True)):
        ser = {}
        for v in Z_VARS:
            x0 = era[v][m.N_ANTE - 1]
            fc = np.repeat(x0[None], C.N_LEADS, 0)
            if damp:
                fc = fc * _M["acf"][v]
            ser[v] = np.vstack([era[v][:m.N_ANTE], fc]).astype(np.float32)
        base, _ = m.base_terms(m.components(ser, ends), th, fz)
        b = {k: base[k][m.J0:].astype(np.float16).astype(np.float32) for k in COMPS}   # as the 06 cache
        comb, _ = comb_from(b)
        _M["out"][name][row] = comb.astype(np.float16)
    return row


def step1(cache, idx):
    os.makedirs(OUT_DIR, exist_ok=True)
    n, nc = idx.size, cache.cells.size
    done_f = os.path.join(OUT_DIR, "done_anom.npy")
    for k in ("anom_pers_comb", "anom_damped_comb"):
        f = os.path.join(OUT_DIR, f"{k}.npy")
        if not os.path.exists(f):
            a = np.lib.format.open_memmap(f, "w+", np.float16, (n, C.N_LEADS, nc)); a[:] = np.nan; a.flush(); del a
    np.save(os.path.join(OUT_DIR, "val_inits.npy"), cache.inits[idx])
    done = np.load(done_f) if os.path.exists(done_f) else np.zeros(n, bool)
    todo = [(r, int(i)) for r, i in enumerate(idx) if not done[r]]
    print(f"Step 1: anomaly persistence for {len(todo)} of {n} validation inits")
    if todo:
        with ProcessPoolExecutor(min(N_INIT_WORKERS, len(todo))) as ex:
            for r in tqdm(ex.map(_anom_init, todo, chunksize=2), total=len(todo), desc="Anomaly persistence", unit="init"):
                done[r] = True
                if r % 50 == 0:
                    np.save(done_f, done)
        np.save(done_f, done)


# =========================================================
# STEP 2: damping factor of FDII_C (calibration inits)
# =========================================================
def step2(cache):
    f = os.path.join(OUT_DIR, "rho_fdii.npz")
    if os.path.exists(f):
        return np.load(f)["rho"]
    cal = cache.select(None, CAL_END)
    w = cache.w_area
    p0, _ = comb_from(cache.bases("P0", cal, None))
    rho = np.zeros((C.N_LEADS, cache.cells.size), np.float32)
    raw = np.full_like(rho, np.nan)
    for l in tqdm(range(C.N_LEADS), desc="rho of FDII_C (calibration)", unit="lead"):
        ref, _ = comb_from(cache.bases("ERA", cal, l))
        m = np.isfinite(p0) & np.isfinite(ref)
        r = corr_weighted(np.ones((1, cal.size)), p0, ref, m)[0]
        raw[l] = r
        rc = np.clip(r, *RHO_CLIP)
        ok = np.isfinite(rc)
        fill = float(np.sum(rc[ok] * w[ok]) / np.sum(w[ok]))
        rho[l] = np.where(ok, rc, fill)
        print(f"  P{l + 1}: land-mean rho {fill:.3f}; defined in {100 * np.sum(ok * w) / w.sum():.0f}% of land area")
    np.savez(f, rho=rho, rho_raw=raw, n_cal=cal.size, cal_end=CAL_END)
    return rho


# =========================================================
# STEP 3: verification
# =========================================================
def ci(x):
    x = np.asarray(x, np.float64)
    bt = x[1:][np.isfinite(x[1:])]
    if bt.size < 10 or not np.isfinite(x[0]):
        return np.nan, np.nan
    h = CI_Z * np.std(bt, ddof=1)
    return x[0] - h, x[0] + h


def land_mean_fixed(r, w, cells):
    a = np.nan_to_num(r[:, cells])                  # undefined r inside the fixed set = 0 (as 09)
    return a @ w[cells] / w[cells].sum()


def event_counts(f, o, m, w):
    f = (f > 0) & m; o = (o > 0) & m
    a = (f & o) @ w; b = (f & ~o) @ w; c = (~f & o) @ w
    d = (m.astype(np.float64) @ w) - a - b - c
    return a, b, c, d


def event_scores(a, b, c, d):
    with np.errstate(invalid="ignore", divide="ignore"):
        N = a + b + c + d
        H, F = a / (a + c), b / (b + d)
        ar = (a + b) * (a + c) / N
        sedi = (np.log(F) - np.log(H) - np.log(1 - F) + np.log(1 - H)) / \
               (np.log(F) + np.log(H) + np.log(1 - F) + np.log(1 - H))
        return dict(POD=H, FAR=b / (a + b), ETS=(a - ar) / (a + b + c - ar), SEDI=sedi,
                    BIAS=(a + b) / (a + c), BS=(b + c) / N)


def _lead(l):
    g = _G
    cache, idx, w, CB, pers, rho = g["cache"], g["idx"], g["w"], g["CB"], g["pers"], g["rho"]
    ref, _ = comb_from(cache.bases("ERA", idx, l))
    s2s, _ = comb_from(cache.bases("S2S", idx, l))
    fc = {"Persistence": pers, "Damped persistence": pers * rho[l][None],
          "Anomaly persistence": np.asarray(g["ap"][:, l], np.float32),
          "Damped anomaly persistence": np.asarray(g["adp"][:, l], np.float32)}
    if LR_NAME in BENCH:
        fc[LR_NAME] = np.asarray(g["lrp"][:, l], np.float32)          # probability (r, Brier score)
        lr_evt = np.asarray(g["lre"][:, l], np.float32)               # event p >= t
    m = np.isfinite(ref) & np.isfinite(s2s)
    for v in fc.values():
        m &= np.isfinite(v)
    cells = (((ref > 0) & m).sum(0) >= MIN_REF_EVENTS) & (m.sum(0) >= 10)
    s2s = np.where(m, s2s, np.nan)
    r_s = corr_weighted(CB, s2s, ref, m)
    ls = land_mean_fixed(r_s, w, cells)
    mse_s = np.where(m & cells, (np.nan_to_num(s2s) - np.nan_to_num(ref)) ** 2, 0) @ w
    cnt_s = event_counts(s2s, ref, m, w)
    A = [CB @ x for x in cnt_s]
    sc_s = event_scores(*A)
    bs_s = (A[1] + A[2]) / sum(A)
    cont, ev, maps_r, maps_sig = [], [], {"S2S": r_s[0]}, {}
    ev.append(dict(forecast="S2S", lead=l + 1, **{k: v[0] for k, v in sc_s.items()},
                   SEDI_lo=ci(sc_s["SEDI"])[0], SEDI_hi=ci(sc_s["SEDI"])[1],
                   MSE=float((mse_s.sum()) / (np.sum((m & cells) @ w)))))
    for name in BENCH:
        f = np.where(m, fc[name], np.nan)
        r_b = corr_weighted(CB, f, ref, m)
        lb = land_mean_fixed(r_b, w, cells)
        d = ls - lb
        dc = np.nan_to_num(r_s[1:]) - np.nan_to_num(r_b[1:])
        p = (1 + np.sum(~(dc > 0), 0)) / (1 + N_BOOT)
        p[~cells] = np.nan
        sig = bh_fdr(p, FDR_Q) & (np.nan_to_num(r_s[0]) > np.nan_to_num(r_b[0])) & cells
        maps_r[name], maps_sig[name] = r_b[0], sig
        if name == LR_NAME:                                           # probabilistic: no MSE on the FDII scale
            mse_b = np.full_like(mse_s, np.nan); msess = np.full(CB.shape[0], np.nan)
            B = [CB @ x for x in event_counts(np.where(m, lr_evt, np.nan), ref, m, w)]
            o = (ref > 0) & m
            bs_b = (CB @ (np.where(m, (np.nan_to_num(f) - o) ** 2, 0) @ w)) / sum(B)
        else:
            mse_b = np.where(m & cells, (np.nan_to_num(f) - np.nan_to_num(ref)) ** 2, 0) @ w
            msess = 1 - (CB @ mse_s) / (CB @ mse_b)
            B = [CB @ x for x in event_counts(f, ref, m, w)]
            bs_b = (B[1] + B[2]) / sum(B)
        sc_b = event_scores(*B)
        if name == LR_NAME:
            sc_b["BS"] = bs_b                                         # Brier score of the probability
        bss = 1 - bs_s / bs_b
        cont.append(dict(benchmark=name, lead=l + 1, r_s2s=ls[0], r_s2s_lo=ci(ls)[0], r_s2s_hi=ci(ls)[1],
                         r_bench=lb[0], r_bench_lo=ci(lb)[0], r_bench_hi=ci(lb)[1],
                         delta=d[0], delta_lo=ci(d)[0], delta_hi=ci(d)[1], p_delta_le_0=float(np.mean(d[1:] <= 0)),
                         frac_cells_sig_better_FDR=float(np.sum(sig * w) / np.sum(w[np.isfinite(p)])),
                         MSESS_s2s_vs_bench=msess[0], MSESS_lo=ci(msess)[0], MSESS_hi=ci(msess)[1],
                         BSS_s2s_vs_bench=bss[0], BSS_lo=ci(bss)[0], BSS_hi=ci(bss)[1],
                         frac_cells_set=float(np.sum(cells * w) / w.sum()), n_inits=idx.size))
        ev.append(dict(forecast=name, lead=l + 1, **{k: v[0] for k, v in sc_b.items()},
                       SEDI_lo=ci(sc_b["SEDI"])[0], SEDI_hi=ci(sc_b["SEDI"])[1],
                       MSE=float(mse_b.sum() / np.sum((m & cells) @ w))))
    return l, cont, ev, maps_r, maps_sig


def step3(cache, idx, rho):
    _G.update(cache=cache, idx=idx, w=cache.w_area, rho=rho,
              CB=np.vstack([np.ones((1, idx.size)), block_counts(idx.size, N_BOOT, BLOCK_LEN)]),
              pers=comb_from(cache.bases("P0", idx, None))[0],
              ap=np.load(os.path.join(OUT_DIR, "anom_pers_comb.npy"), mmap_mode="r"),
              adp=np.load(os.path.join(OUT_DIR, "anom_damped_comb.npy"), mmap_mode="r"))
    if LR_NAME in BENCH:
        _G.update(lrp=np.load(os.path.join(OUT_DIR, "lr_prob.npy"), mmap_mode="r"),
                  lre=np.load(os.path.join(OUT_DIR, "lr_event.npy"), mmap_mode="r"))
    print("Benchmarks:", BENCH)
    import multiprocessing as mp
    with mp.get_context("fork").Pool(N_LEAD_WORKERS) as pool:
        res = list(tqdm(pool.imap_unordered(_lead, range(C.N_LEADS)), total=C.N_LEADS, desc="Verify leads", unit="lead"))
    res.sort(key=lambda t: t[0])
    cont = [r for t in res for r in t[1]]
    ev = [r for t in res for r in t[2]]
    pd.DataFrame(cont).to_csv(os.path.join(OUT_DIR, "scores_continuous.csv"), index=False)
    pd.DataFrame(ev).to_csv(os.path.join(OUT_DIR, "scores_events.csv"), index=False)
    coords = {"lead": np.arange(1, C.N_LEADS + 1), "lat": C.LAT, "lon": C.LON}
    ds = xr.Dataset(coords=coords)
    tag = lambda s: s.replace(" ", "_")
    for name in ["S2S"] + BENCH:
        ds[f"r_{tag(name)}"] = (("lead", "lat", "lon"), to_grid(np.stack([t[3][name] for t in res]).astype(np.float32),
                                                                cache.cells, cache.shape2d))
    for name in BENCH:
        ds[f"sig_S2S_vs_{tag(name)}"] = (("lead", "lat", "lon"),
                                         to_grid(np.stack([t[4][name] for t in res]).astype(np.float32), cache.cells, cache.shape2d))
    ds["rho_fdii"] = (("lead", "lat", "lon"), to_grid(rho, cache.cells, cache.shape2d))
    ds.attrs = {"description": "fixed-lead temporal r with the ERA5-Land FDII_C (validation inits); sig = one-sided "
                               f"block-bootstrap test of r(S2S) > r(benchmark), BH-FDR q={FDR_Q}",
                "n_boot": N_BOOT, "block_len": BLOCK_LEN, "min_ref_events": MIN_REF_EVENTS}
    ds.to_netcdf(os.path.join(OUT_DIR, "maps_skill.nc"), encoding={v: {"zlib": True, "complevel": 4} for v in ds.data_vars})
    df = pd.DataFrame(cont)
    print("\nLand-mean r of each benchmark:\n", df.pivot(index="benchmark", columns="lead", values="r_bench").round(3).to_string())
    print("\nGain of S2S (Δr):\n", df.pivot(index="benchmark", columns="lead", values="delta").round(3).to_string())
    print("\nMSESS of S2S vs benchmark:\n", df.pivot(index="benchmark", columns="lead", values="MSESS_s2s_vs_bench").round(3).to_string())


def main():
    cache = Cache(C.DIRS["cache"])
    idx = cache.select(VAL_START, None)
    print(f"Validation inits: {idx.size}; land cells {cache.cells.size:,}; output {OUT_DIR}")
    step1(cache, idx)
    rho = step2(cache)
    step3(cache, idx, rho)
    print(f"Saved in {OUT_DIR}")


if __name__ == "__main__":
    main()
