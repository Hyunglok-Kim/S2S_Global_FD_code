# =============================================================================
# 12  Statistical initial-state benchmark: logistic regression
# =============================================================================
# Question: does the S2S forecast beat a statistical forecast that uses ONLY the
# observed state at initialization (no dynamical forecast)?
#
# Target    event at lead k: ERA5-Land FDII_C(P_k) > 0 (the reference of 09/11)
# Predictors (ERA5-Land, known at the initialization):
#   X_v(P0)              standardized anomaly of SM, TP, LHF (as -z_lhf), VPD
#   X_v(P0) - X_v(P-4)   their change over the last 4 pentads (drying)
#   FDII_C(P0)           index at initialization
#   logit(f_clim)        leave-one-year-out climatological event frequency of the
#                        cell and valid month (as the BSS reference of 09)
# Model     one logistic regression per lead and latitude zone (standardized
#           predictors, L2, sklearn), trained leave-one-year-out by INIT YEAR of the
#           validation period: for test year Y, training inits are all inits whose
#           span [init - 25 d, init + 45 d] does not overlap [1 Jan Y - 25 d,
#           31 Dec Y + 45 d]; f_clim of a training row also leaves out the test years
#           (no information from the test year enters the model)
#           N_TRAIN random (init, cell) rows per lead, zone and fold
# Event     p >= t, with t the training quantile that gives the training base rate
#           (frequency bias 1 in training)
# Outputs   <OUT_ROOT>/11_Damped_Persistence/lr_prob.npy, lr_event.npy
#           (val init, lead, cell) float16, lr_coefficients.csv, lr_fit.csv
#           11_Damped_Persistence.py then verifies it as the benchmark
#           "Logistic regression" (probabilistic Brier score, events p >= t).
# =============================================================================
import os, sys, json
THREADS = 4
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, str(THREADS))
from datetime import timedelta, date
import numpy as np
import pandas as pd
from tqdm.auto import tqdm
sys.path.insert(0, os.path.dirname(os.path.abspath(globals().get(
    "__file__", os.path.join(os.getcwd(), "_")))))
import fd_common as C
from fd_cache import Cache, COMPS, comb_from

# =========================================================
# CONFIG
# =========================================================
OUT_DIR = os.path.join(C.OUT_ROOT, "11_Damped_Persistence")
CLIM_NPZ = os.path.join(C.DIRS["verification"], "_clim_freq_cache.npz")   # E, Nn (valid year, month, cell) of 09
VAL_START = "20180101"
LHF_SIGN = -1.0
Z_VARS = {"SM": "sm", "TP": "tp", "ET": "lhf", "VPD": "vpd"}
ANTE_DAYS, LEAD_DAYS = 25, 45          # predictor / target span around an init (buffer of the LOYO folds)
CHANGE_PENTADS = 4                     # X(P0) - X(P-4)
ZONES = [(0, 20), (20, 35), (35, 55), (55, 90)]     # |lat| bands (Fig. 7 zones)
N_TRAIN = 1_500_000                    # training rows per lead, zone and fold
L2_C = 1.0
F_CLIP = 1e-4                          # f_clim clipped to [F_CLIP, 1 - F_CLIP] before the logit
SEED = 0
N_WORKERS = min(9, os.cpu_count() or 1)                          # leads in parallel (fork)
FEAT_NAMES = [f"z_{k}" for k in COMPS] + [f"dz_{k}" for k in COMPS] + ["FDII_C_P0", "logit_fclim"]

_G = {}


def features(cache):
    """(init, 9 static features, cell) float16 from ERA5-Land; cached on disk."""
    f = os.path.join(OUT_DIR, "lr_features.npy")
    if os.path.exists(f):
        return np.load(f, mmap_mode="r")
    meta = json.load(open(os.path.join(C.DIRS["std"], "meta.json")))
    day0 = C.to_date(meta["day0"])
    n, nc = cache.inits.size, cache.cells.size
    out = np.lib.format.open_memmap(f + ".tmp.npy", "w+", np.float16, (n, 9, nc))
    z = {k: np.load(os.path.join(C.DIRS["std"], f"z_era_{v}.npy"), mmap_mode="r") for k, v in Z_VARS.items()}
    p0, _ = comb_from(cache.bases("P0", np.arange(n), None))
    for i in tqdm(range(n), desc="LR features", unit="init"):
        d0 = C.to_date(cache.inits[i])
        i0 = C.day_index(d0, day0); i4 = C.day_index(d0 - timedelta(days=5 * CHANGE_PENTADS), day0)
        for j, k in enumerate(COMPS):
            s = LHF_SIGN if k == "ET" else 1.0
            x0 = s * np.asarray(z[k][i0], np.float32)
            x4 = s * np.asarray(z[k][i4], np.float32)
            out[i, j] = x0; out[i, 4 + j] = x0 - x4
        out[i, 8] = p0[i]
    out.flush(); del out
    os.replace(f + ".tmp.npy", f)
    return np.load(f, mmap_mode="r")


def _lead(l):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    g = _G
    cache, feat, E, Nn, years = g["cache"], g["feat"], g["E"], g["Nn"], g["years"]
    n, nc = cache.inits.size, cache.cells.size
    rng = np.random.default_rng(SEED + l)
    ref, _ = comb_from(cache.bases("ERA", np.arange(n), l))           # (init, cell)
    vt = pd.DatetimeIndex(cache.valid_time[:, l])
    vy = np.array([g["yidx"].get(y, -1) for y in vt.year]); vm = vt.month.values - 1
    E_tot, N_tot = E.sum(0), Nn.sum(0)
    absl = np.abs(cache.lat)
    zone = np.full(nc, -1)
    for zi, (a, b) in enumerate(ZONES):
        zone[(absl >= a) & (absl < b) | ((b == 90) & (absl >= a))] = zi
    val = g["val"]; pos = {int(i): r for r, i in enumerate(val)}
    prob = g["prob"]; evt = g["evt"]
    coef_rows, fit_rows = [], []

    def fclim(ii, cc, excl_years):
        """per row: frequency at cell cc, month of init ii's valid time, leaving out excl_years
        (set of year indices) and the row's own valid year."""
        mo = vm[ii]; y = vy[ii]
        num = E_tot[mo, cc].astype(np.float64); den = N_tot[mo, cc].astype(np.float64)
        for ye in excl_years:
            num -= E[ye, mo, cc]; den -= Nn[ye, mo, cc]
        own = (y >= 0) & ~np.isin(y, list(excl_years))
        num -= np.where(own, E[np.maximum(y, 0), mo, cc], 0)
        den -= np.where(own, Nn[np.maximum(y, 0), mo, cc], 0)
        with np.errstate(invalid="ignore", divide="ignore"):
            f = np.clip(num / den, F_CLIP, 1 - F_CLIP)
        return np.log(f / (1 - f))

    test_years = sorted(set(cache.year[val]))
    for Y in test_years:
        lo = np.datetime64(date(Y, 1, 1) - timedelta(days=ANTE_DAYS))
        hi = np.datetime64(date(Y, 12, 31) + timedelta(days=LEAD_DAYS))
        it = np.array([np.datetime64(C.to_date(s)) for s in cache.inits])
        span_lo, span_hi = it - np.timedelta64(ANTE_DAYS, "D"), it + np.timedelta64(LEAD_DAYS, "D")
        train = np.flatnonzero(cache.done & ((span_hi < lo) | (span_lo > hi)))
        test = np.array([i for i in val if cache.year[i] == Y])
        excl = {g["yidx"][y] for y in (Y, Y + 1) if y in g["yidx"]}
        for zi in range(len(ZONES)):
            zc = np.flatnonzero(zone == zi)
            # ---- training sample
            m = int(N_TRAIN * 1.6)
            ii = train[rng.integers(0, train.size, m)]; cc = zc[rng.integers(0, zc.size, m)]
            X = np.empty((m, 10), np.float32)
            X[:, :9] = np.stack([feat[ii, k, cc] for k in range(9)], 1)
            X[:, 9] = fclim(ii, cc, excl)
            yv = ref[ii, cc]
            ok = np.isfinite(X).all(1) & np.isfinite(yv)
            X, yb = X[ok][:N_TRAIN], (yv[ok][:N_TRAIN] > 0).astype(np.int8)
            sc = StandardScaler().fit(X)
            mdl = LogisticRegression(C=L2_C, max_iter=300).fit(sc.transform(X), yb)
            ptr = mdl.predict_proba(sc.transform(X))[:, 1]
            br = yb.mean()
            t = float(np.quantile(ptr, 1 - br)) if br > 0 else 1.0
            coef_rows.append(dict(lead=l + 1, test_year=Y, zone=f"{ZONES[zi][0]}-{ZONES[zi][1]}",
                                  intercept=float(mdl.intercept_[0]), **dict(zip(FEAT_NAMES, mdl.coef_[0].astype(float)))))
            fit_rows.append(dict(lead=l + 1, test_year=Y, zone=f"{ZONES[zi][0]}-{ZONES[zi][1]}", n_train=int(yb.size),
                                 base_rate=float(br), threshold=t, train_inits=int(train.size)))
            # ---- prediction for the test inits (all cells of the zone)
            for i in test:
                Xt = np.empty((zc.size, 10), np.float32)
                Xt[:, :9] = np.asarray(feat[i][:, zc], np.float32).T
                Xt[:, 9] = fclim(np.full(zc.size, i), zc, {g["yidx"][Y]} if Y in g["yidx"] else set())
                okt = np.isfinite(Xt).all(1)
                p = np.full(zc.size, np.nan, np.float32)
                if okt.any():
                    p[okt] = mdl.predict_proba(sc.transform(Xt[okt]))[:, 1]
                r = pos[int(i)]
                prob[r, l, zc] = p.astype(np.float16)
                evt[r, l, zc] = np.where(np.isfinite(p), (p >= t).astype(np.float32), np.nan).astype(np.float16)
    prob.flush(); evt.flush()
    return l, coef_rows, fit_rows


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    cache = Cache(C.DIRS["cache"])
    val = cache.select(VAL_START, None)
    cf = np.load(CLIM_NPZ)
    years = np.unique(cache.year)
    feat = features(cache)
    feat_ram = np.asarray(feat)                                         # ~7 GB in RAM, shared by fork
    nc = cache.cells.size
    for k in ("lr_prob", "lr_event"):
        f = os.path.join(OUT_DIR, f"{k}.npy")
        a = np.lib.format.open_memmap(f, "w+", np.float16, (val.size, C.N_LEADS, nc)); a[:] = np.nan; a.flush(); del a
    _G.update(cache=cache, feat=feat_ram, E=cf["E"].astype(np.float64), Nn=cf["Nn"].astype(np.float64), years=years,
              yidx={int(y): i for i, y in enumerate(years)}, val=val,
              prob=np.load(os.path.join(OUT_DIR, "lr_prob.npy"), mmap_mode="r+"),
              evt=np.load(os.path.join(OUT_DIR, "lr_event.npy"), mmap_mode="r+"))
    import multiprocessing as mp
    with mp.get_context("fork").Pool(N_WORKERS) as pool:
        res = list(tqdm(pool.imap_unordered(_lead, range(C.N_LEADS)), total=C.N_LEADS, desc="LR by lead", unit="lead"))
    coef = pd.DataFrame([r for t in res for r in t[1]]).sort_values(["lead", "zone", "test_year"])
    fit = pd.DataFrame([r for t in res for r in t[2]]).sort_values(["lead", "zone", "test_year"])
    coef.to_csv(os.path.join(OUT_DIR, "lr_coefficients.csv"), index=False)
    fit.to_csv(os.path.join(OUT_DIR, "lr_fit.csv"), index=False)
    print(coef.groupby("lead")[["intercept"] + FEAT_NAMES].mean().round(2).to_string())
    print(f"Saved in {OUT_DIR}")


if __name__ == "__main__":
    main()
