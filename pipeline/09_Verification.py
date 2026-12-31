# =============================================================================
# 09  VERIFICATION
# =============================================================================
# All forecasts below are verified against ONE reference (ERA FDII_COMB,
# reference GW = REF_GW, identical for every experiment) on the validation
# inits (init >= VAL_START), at each lead separately:
#
#   Persistence  ERA FDII of the window ending at init (ERA_P0; ERA5 days <=
#                init-1): no look-ahead
#   Experiments  S2S FDII_COMB rebuilt from the cache:
#                  noGW, GWpersistence, GWdamped, GWaurora   (GW source only)
#                  *_weighted                                (Eq. 20 weights,
#                                                             same >= 2 gate)
#                  drop_<comp>                               (3-component index:
#                                                             contribution of <comp>)
#   Continuous   fixed-lead temporal correlation per cell over the common valid
#                samples (finite reference AND finite persistence), land mean
#                (cos-lat); cells with zero variance are excluded, not counted
#   Events       event = FDII_COMB > 0 (the FD criterion of the index), for
#                forecasts, persistence and reference alike: POD, FAR, CSI, ETS,
#                SEDI, frequency bias, Brier score of the deterministic event
#                forecast, BSS vs leave-one-year-out climatological frequency
#                (per cell and calendar month) and vs persistence
#   Uncertainty  circular moving-block bootstrap over the date-sorted inits
#                (BLOCK_LEN consecutive inits keep the autocorrelation and the
#                overlap of windows from neighbouring inits); per-cell one-sided
#                test of r(forecast) > r(persistence) with Benjamini-Hochberg FDR
#   ALT def.     the same event scores for the percentile-drop definition
#   Components   S2S BASE_v vs ERA BASE_v and persistence, per lead
#   Occurrence   ERA FD frequency and onset counts from UNIQUE valid dates
#                (each pentad window counted once, however many inits cover it)
#
# Further details:
#   - BLOCK_LEN 16 inits (~8 weeks): FDII windows span 25 days, leads 45 days
#   - land means over ONE fixed cell set per lead: cells with >= MIN_REF_EVENTS
#     reference events (and finite samples); an undefined r inside the set (no
#     forecast / persistence event, in the estimate or a resample) counts as r = 0
#     (no skill) instead of dropping or filling the cell, so every experiment and
#     persistence are averaged over the same cells
#   - common mask also requires a finite S2S forecast
#   - ETS_strat: ETS with random hits from each cell's own base rate (pooled ETS
#     credits knowing where FD is common; Hamill and Juras 2006)
#   - occurrence: years and onsets from finite windows only
# Outputs: <cache>/verification_v2/*.csv, maps_*.nc
# =============================================================================
import os, json, argparse
# ---- CPU limit — must be set before numpy is imported ----------
THREADS_PER_WORKER = 12              # BLAS/OpenMP threads per lead worker; total ~ N_LEAD_WORKERS x this
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = str(THREADS_PER_WORKER)
import numpy as np
import pandas as pd
import xarray as xr
from tqdm.auto import tqdm
import sys
# make fd_cache importable also from a Jupyter / VS Code Interactive Window
sys.path.insert(0, os.path.dirname(os.path.abspath(globals().get("__file__", os.path.join(os.getcwd(), "_")))))
from fd_cache import Cache, COMPS, comb_from, corr_weighted, block_counts, bh_fdr, to_grid

# =========================================================
# CONFIG
# =========================================================
import fd_common as _C
BASE_DIR = _C.DATA_ROOT
CACHE_DIR = _C.DIRS["cache"]          # written by 06_FDII.py
VAL_START, VAL_END = "20180101", None
LEADS = list(range(9))
REF_GW = "none"                     # reference: "none" or "obs" (GLDAS) — identical for all experiments
REF_ALPHA, REF_WSD = 0.2, 0.6       # only for REF_GW = "obs"
GW_PARAMS = "sa"                    # "sa": per-source best from 07 (sa_gw_v2_best.json); "fixed": below
ALPHA_GW, WSD = 0.2, 0.6
EXPERIMENTS = {                     # name: (GW source, weighted, components)
    "noGW":               ("none", False, COMPS),
    "GWpersistence":      ("persistence", False, COMPS),
    "GWdamped":           ("damped", False, COMPS),
    "GWaurora":           ("aurora", False, COMPS),
    "noGW_weighted":      ("none", True, COMPS),
    "GWaurora_weighted":  ("aurora", True, COMPS),
    **{f"drop_{k}": ("none", False, [c for c in COMPS if c != k]) for k in COMPS},
}
CELL_TEST = ["noGW", "GWaurora"]     # experiments with per-cell bootstrap test vs persistence
N_BOOT = 500
BLOCK_LEN = 16                       # consecutive inits per block (~8 weeks)
MIN_REF_EVENTS = 5                   # cells in the land means / tests: >= this many reference events
FDR_Q = 0.10
BOOT_NAN = "point"                   # resample cell with undefined r takes its plain estimate (fixed cell set); "drop" = old
CI_METHOD = "se"                     # "se" estimate +- 1.96*bootstrap SD (always contains the estimate),
                                     # "bc" bias-corrected percentile, or "percentile"
N_LEAD_WORKERS = min(9, os.cpu_count() or 1)                   # leads verified in parallel (forked processes, ~45 GB RAM each); 1 = serial
REUSE_CLIM_FREQ = True               # reuse the saved climatological-frequency step (_clim_freq_cache.npz) if present


# =========================================================
# HELPERS
# =========================================================
def land_mean_fixed(r_a, r_b, w, cells):
    """Area-weighted land mean of (B, cell) correlations over the FIXED cell set `cells`
    (bool, cell); undefined r inside the set = 0 (no skill). Returns (mean_a, mean_b, frac of
    set entries that were undefined in the resamples)."""
    a, b, ww = r_a[:, cells], r_b[:, cells], w[cells]
    bad = ~(np.isfinite(a) & np.isfinite(b))
    a, b = np.nan_to_num(a), np.nan_to_num(b)
    return a @ ww / ww.sum(), b @ ww / ww.sum(), float(bad[1:].mean()) if bad.shape[0] > 1 else 0.0


def land_mean_paired(r_a, r_b, w):
    """Area-weighted land mean of (B, cell) correlations over ONE fixed cell set: cells finite in
    the plain estimate (row 0) of both. A cell whose r is undefined in a resample (no event /
    zero variance in that draw) takes its row-0 value there, so the cell set never changes
    between resamples (BOOT_NAN = "point"). Returns (mean_a, mean_b, frac of resample cells filled)."""
    ok = np.isfinite(r_a[0]) & np.isfinite(r_b[0])
    a, b, ww = r_a[:, ok], r_b[:, ok], w[ok]
    bad = ~(np.isfinite(a) & np.isfinite(b))
    if BOOT_NAN == "point":
        a = np.where(bad, a[0][None], a)
        b = np.where(bad, b[0][None], b)
    else:                                   # "drop" (old behaviour: cell set varies per resample)
        a, b = np.where(bad, np.nan, a), np.where(bad, np.nan, b)
    g = np.isfinite(a) & np.isfinite(b)
    wa = (np.where(g, a, 0) @ ww) / (g @ ww)
    wb = (np.where(g, b, 0) @ ww) / (g @ ww)
    return wa, wb, float(bad[1:].mean()) if bad.shape[0] > 1 else 0.0


def event_counts(f, o, m, w):
    """Per-init area-weighted contingency counts (n,) each."""
    f = (f > 0) & m
    o = (o > 0) & m
    mf = m.astype(np.float64)
    a = (f & o) @ w
    b = (f & ~o) @ w
    c = (~f & o) @ w
    d = (mf @ w) - a - b - c
    return a, b, c, d


def event_scores(a, b, c, d):
    with np.errstate(invalid="ignore", divide="ignore"):
        N = a + b + c + d
        H, F = a / (a + c), b / (b + d)
        ar = (a + b) * (a + c) / N
        sedi = (np.log(F) - np.log(H) - np.log(1 - F) + np.log(1 - H)) / \
               (np.log(F) + np.log(H) + np.log(1 - F) + np.log(1 - H))
        return dict(POD=H, FAR=b / (a + b), CSI=a / (a + b + c), ETS=(a - ar) / (a + b + c - ar),
                    SEDI=sedi, BIAS=(a + b) / (a + c), BS=(b + c) / N)


def ci(x):
    """95% interval from x = [plain estimate, resamples...]: estimate +- 1.96 bootstrap SD when
    CI_METHOD = "se", bias-corrected percentile (Efron BC) when "bc", else the plain percentile interval."""
    x = np.asarray(x, np.float64)
    est, bt = x[0], x[1:]
    bt = bt[np.isfinite(bt)]
    if bt.size < 10 or not np.isfinite(est):
        return np.nan, np.nan
    if CI_METHOD == "se":
        h = 1.959964 * np.std(bt, ddof=1)
        return est - h, est + h
    if CI_METHOD != "bc":
        return np.percentile(bt, 2.5), np.percentile(bt, 97.5)
    from scipy.stats import norm
    f = (np.sum(bt < est) + 0.5 * np.sum(bt == est)) / bt.size
    if f <= 1.0 / bt.size or f >= 1 - 1.0 / bt.size:          # estimate outside the resamples: BC breaks down,
        q = np.percentile(bt, [2.5, 97.5])                     # use the basic (reflected) interval instead
        return 2 * est - q[1], 2 * est - q[0]
    z0 = norm.ppf(np.clip(f, 1.0 / (bt.size + 1), bt.size / (bt.size + 1.0)))
    lo, hi = norm.cdf(2 * z0 + norm.ppf(0.025)), norm.cdf(2 * z0 + norm.ppf(0.975))
    return np.percentile(bt, 100 * lo), np.percentile(bt, 100 * hi)


# =========================================================
# MAIN
# =========================================================
_G = {}


def _verify_lead(li):
    """One lead; reads the shared inputs from _G (inherited by fork). Returns rows and map slices."""
    g = _G
    cache, idx, n, w, CB, pers, p0_bases = g['cache'], g['idx'], g['n'], g['w'], g['CB'], g['pers'], g['p0_bases']
    E, Nn, E_tot, N_tot, yv = g['E'], g['Nn'], g['E_tot'], g['N_tot'], g['yv']
    params, weights, mod_ref_src = g['params'], g['weights'], g['mod_ref_src']
    lead = LEADS[li]
    cont_rows, ev_rows, alt_rows, comp_rows = [], [], [], []
    maps_r, maps_p, maps_sig = {}, {}, {}
    ref, _ = comb_from(cache.bases("ERA", idx, lead), cache.gw_mod(idx, lead, mod_ref_src, REF_ALPHA, REF_WSD))
    base_s = cache.bases("S2S", idx, lead)
    m = np.isfinite(ref) & np.isfinite(pers) & np.isfinite(base_s[COMPS[0]])   # common valid samples
    cells = (((ref > 0) & m).sum(0) >= MIN_REF_EVENTS) & (m.sum(0) >= 10)  # fixed cell set of this lead
    vt = pd.DatetimeIndex(cache.valid_time[idx, lead])
    # climatological probability (leave the valid year out)
    pc = np.zeros((n, cache.cells.size), np.float32)
    for j in range(n):
        y, mo = yv.get(vt[j].year), vt[j].month - 1
        num = E_tot[mo] - (E[y, mo] if y is not None else 0)
        den = N_tot[mo] - (Nn[y, mo] if y is not None else 0)
        with np.errstate(invalid="ignore", divide="ignore"):
            pc[j] = num / den
    o = (ref > 0) & m
    bs_clim_i = (np.where(m, (np.nan_to_num(pc) - o) ** 2, 0)) @ w          # per init
    r_p = corr_weighted(CB, pers, ref, m)
    maps_r["Persistence"] = r_p[0]
    a_p, b_p, c_p, d_p = event_counts(pers, ref, m, w)
    bs_pers_i = b_p + c_p
    o_cell = ((ref > 0) & m).sum(0).astype(np.float64)                # per-cell observed events
    n_cell = m.sum(0).astype(np.float64)
    for ename, (src, weighted, comps) in EXPERIMENTS.items():
        a_, w_ = params.get(src, (0, 0)) if src != "none" else (0, 0)
        mod = cache.gw_mod(idx, lead, src, a_, w_)
        wts = None
        if weighted:
            tot = sum(weights[k] for k in comps)
            wts = {k: weights[k] / np.where(tot > 0, tot, 1) for k in comps}
        fc, _ = comb_from({k: base_s[k] for k in comps}, mod, wts)
        fc = np.where(m, fc, np.nan)
        r_f = corr_weighted(CB, fc, ref, m)
        maps_r[ename] = r_f[0]
        lf, lp, boot_fill = land_mean_fixed(r_f, r_p, w, cells)
        d = lf - lp
        cont_rows.append(dict(experiment=ename, lead=lead + 1, r_land=lf[0], r_lo=ci(lf)[0], r_hi=ci(lf)[1],
                              r_persistence=lp[0], delta_vs_persistence=d[0], delta_lo=ci(d)[0],
                              delta_hi=ci(d)[1], p_delta_le_0=float(np.mean(d[1:] <= 0)),
                              frac_cells_valid=float(np.sum(cells * w) / w.sum()), n_inits=n,
                              frac_cells_r_defined=float(np.sum((cells & np.isfinite(r_f[0])) * w) / np.sum(cells * w)),
                              gw_alpha=a_, gw_wsd=w_, frac_boot_undefined_as_0=boot_fill))
        if ename in CELL_TEST:
            dc = np.nan_to_num(r_f[1:]) - np.nan_to_num(r_p[1:])     # undefined r = 0, as in the land means
            p = (1 + np.sum(~(dc > 0), 0)) / (1 + N_BOOT)
            p[~cells] = np.nan
            sig = bh_fdr(p, FDR_Q) & (np.nan_to_num(r_f[0]) > np.nan_to_num(r_p[0])) & cells
            maps_p[ename], maps_sig[ename] = p, sig
            cont_rows[-1]["frac_cells_sig_better_FDR"] = float(np.sum(sig * w) / np.sum(w[np.isfinite(p)]))
        # events
        a, b, c, d4 = event_counts(fc, ref, m, w)
        f_cell = ((fc > 0) & m).sum(0).astype(np.float64)
        h_cell = ((fc > 0) & (ref > 0) & m).sum(0).astype(np.float64)
        with np.errstate(invalid="ignore", divide="ignore"):         # ETS with per-cell random hits
            ar_c = np.where(n_cell > 0, f_cell * o_cell / n_cell, 0)
            ets_strat = float(((h_cell - ar_c) @ w) / (((f_cell + o_cell - h_cell) - ar_c) @ w))
        A, B, Cc, D = (CB @ a, CB @ b, CB @ c, CB @ d4)
        sc = event_scores(A, B, Cc, D)
        bs = (B + Cc) / (A + B + Cc + D)
        bss_clim = 1 - (B + Cc) / (CB @ bs_clim_i)
        bss_pers = 1 - (B + Cc) / (CB @ bs_pers_i)
        row = dict(experiment=ename, lead=lead + 1, ETS_strat=ets_strat)
        for k, v in sc.items():
            row[k] = v[0]
        row.update(BSS_clim=bss_clim[0], BSS_clim_lo=ci(bss_clim)[0], BSS_clim_hi=ci(bss_clim)[1],
                   BSS_pers=bss_pers[0], BSS_pers_lo=ci(bss_pers)[0], BSS_pers_hi=ci(bss_pers)[1],
                   SEDI_lo=ci(sc["SEDI"])[0], SEDI_hi=ci(sc["SEDI"])[1],
                   base_rate=float(((A + Cc) / (A + B + Cc + D))[0]))
        ev_rows.append(row)
    # persistence event scores
    sc = event_scores(*(CB @ x for x in (a_p, b_p, c_p, d_p)))
    bss_clim = 1 - (CB @ bs_pers_i) / (CB @ bs_clim_i)
    fp_cell = ((pers > 0) & m).sum(0).astype(np.float64)
    hp_cell = ((pers > 0) & (ref > 0) & m).sum(0).astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        arp = np.where(n_cell > 0, fp_cell * o_cell / n_cell, 0)
        ets_strat_p = float(((hp_cell - arp) @ w) / (((fp_cell + o_cell - hp_cell) - arp) @ w))
    row = dict(experiment="Persistence", lead=lead + 1, ETS_strat=ets_strat_p, **{k: v[0] for k, v in sc.items()},
               BSS_clim=bss_clim[0], BSS_clim_lo=ci(bss_clim)[0], BSS_clim_hi=ci(bss_clim)[1],
               SEDI_lo=ci(sc["SEDI"])[0], SEDI_hi=ci(sc["SEDI"])[1])
    ev_rows.append(row)

    # ---- alternative definition (percentile drop) ----
    fa = cache.lead("S2S_ALT_PCTDROP_FLAG", idx, lead)
    oa = cache.lead("ERA_ALT_PCTDROP_FLAG", idx, lead)
    pa = cache.p0("ERA_P0_ALT_PCTDROP_FLAG", idx)
    ma = np.isfinite(fa) & np.isfinite(oa) & np.isfinite(pa)
    for name, f_ in (("S2S", fa), ("Persistence", pa)):
        cnt = [CB @ x for x in event_counts(np.nan_to_num(f_), np.nan_to_num(oa), ma, w)]
        sc = event_scores(*cnt)
        alt_rows.append(dict(forecast=name, lead=lead + 1, **{k: v[0] for k, v in sc.items()},
                             SEDI_lo=ci(sc["SEDI"])[0], SEDI_hi=ci(sc["SEDI"])[1]))

    # ---- components (GW-free BASE) ----
    be = cache.bases("ERA", idx, lead)
    for k in COMPS:
        mk = np.isfinite(be[k]) & np.isfinite(p0_bases[k]) & np.isfinite(base_s[k])
        ck = (((be[k] > 0) & mk).sum(0) >= MIN_REF_EVENTS) & (mk.sum(0) >= 10)
        rf = corr_weighted(CB, base_s[k], be[k], mk)
        rp = corr_weighted(CB, p0_bases[k], be[k], mk)
        lf, lp, _ = land_mean_fixed(rf, rp, w, ck)
        comp_rows.append(dict(comp=k, lead=lead + 1, r_s2s=lf[0], r_s2s_lo=ci(lf)[0], r_s2s_hi=ci(lf)[1],
                              r_persistence=lp[0], delta=lf[0] - lp[0],
                              delta_lo=ci((lf - lp))[0], delta_hi=ci((lf - lp))[1]))
    return li, cont_rows, ev_rows, alt_rows, comp_rows, maps_r, maps_p, maps_sig

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", default=None)
    args, _ = ap.parse_known_args()
    cache = Cache(args.cache_dir or CACHE_DIR)
    out_dir = _C.DIRS["verification"]
    os.makedirs(out_dir, exist_ok=True)
    w = cache.w_area
    idx = cache.select(VAL_START, VAL_END)
    n = idx.size
    print(f"Validation inits: {n} ({cache.inits[idx[0]]} .. {cache.inits[idx[-1]]}); cells {cache.cells.size:,}")

    # ---- GW parameters per source --------------------------------------------
    params = {s: (ALPHA_GW, WSD) for s in ("aurora", "persistence", "damped")}
    sa_file = os.path.join(_C.DIRS["sa_gw"], "sa_gw_v2_best.json")
    if GW_PARAMS == "sa":
        if os.path.exists(sa_file):
            best = json.load(open(sa_file))["best"]
            params = {s: (b["alpha"], b["wsd"]) for s, b in best.items()}
            print("GW parameters from 07:", params)
        else:
            print(f"⚠️ {sa_file} not found — using ALPHA_GW={ALPHA_GW}, WSD={WSD}")

    # ---- weights (06), per init year --------------------------------------------
    wf = os.path.join(_C.DIRS["weights"], "weights_v2.npz")
    weights = None
    if any(e[1] for e in EXPERIMENTS.values()):
        if not os.path.exists(wf):
            raise SystemExit(f"❌ {wf} missing — run 08_Weights.py (or drop the *_weighted experiments)")
        W = np.load(wf, allow_pickle=True)
        if str(W["mode"]) == "loyo":
            yi = np.searchsorted(W["years"], cache.year[idx])
            weights = {k: W["W_loyo"][yi, j] for j, k in enumerate(COMPS)}      # (n, cell)
        else:
            weights = {k: W["W_cal"][j][None, :] for j, k in enumerate(COMPS)}
        print(f"Weights from 08 (mode {W['mode']})")

    # ---- LOYO climatological event frequency (per valid year, month, cell) -------
    years = np.unique(cache.year)
    yv = {y: i for i, y in enumerate(years)}
    clim_file = os.path.join(out_dir, "_clim_freq_cache.npz")
    clim_key = f"{REF_GW}|{REF_ALPHA}|{REF_WSD}|{len(cache.inits)}|{cache.cells.size}|{list(years)}|{LEADS}"
    if REUSE_CLIM_FREQ and os.path.exists(clim_file) and str(np.load(clim_file)["key"]) == clim_key:
        _cf = np.load(clim_file)
        E, Nn = _cf["E"], _cf["Nn"]
        print(f"Climatological frequency reused from {clim_file}")
    else:
        E, Nn = None, None
    all_idx = cache.select()
    if E is None:
      E = np.zeros((len(years), 12, cache.cells.size), np.float32)
      Nn = np.zeros_like(E)
      for lead in tqdm(LEADS, desc="Climatological frequency", unit="lead"):
          ref, _ = comb_from(cache.bases("ERA", all_idx, lead),
                             cache.gw_mod(all_idx, lead, "obs" if REF_GW == "obs" else "none", REF_ALPHA, REF_WSD))
          vt = pd.DatetimeIndex(cache.valid_time[all_idx, lead])
          for j in range(all_idx.size):
              if vt[j].year not in yv:
                  continue
              ok = np.isfinite(ref[j])
              E[yv[vt[j].year], vt[j].month - 1] += (ref[j] > 0) & ok
              Nn[yv[vt[j].year], vt[j].month - 1] += ok
      np.savez(clim_file, E=E, Nn=Nn, key=clim_key)
    E_tot, N_tot = E.sum(0), Nn.sum(0)

    CB = np.vstack([np.ones((1, n)), block_counts(n, N_BOOT, BLOCK_LEN)])     # row 0 = plain estimate
    cont_rows, ev_rows, alt_rows, comp_rows = [], [], [], []
    maps_r = {e: np.full((len(LEADS), cache.cells.size), np.nan, np.float32) for e in list(EXPERIMENTS) + ["Persistence"]}
    maps_sig = {e: np.zeros((len(LEADS), cache.cells.size), np.int8) for e in CELL_TEST}
    maps_p = {e: np.full((len(LEADS), cache.cells.size), np.nan, np.float32) for e in CELL_TEST}

    mod_ref_src = "obs" if REF_GW == "obs" else "none"
    p0_bases = cache.bases("P0", idx, None)
    pers, _ = comb_from(p0_bases, cache.gw_mod(idx, None, "p0obs" if REF_GW == "obs" else "none",
                                               REF_ALPHA, REF_WSD))
    _G.update(cache=cache, idx=idx, n=n, w=w, CB=CB, pers=pers, p0_bases=p0_bases, E=E, Nn=Nn,
              E_tot=E_tot, N_tot=N_tot, yv=yv, params=params, weights=weights, mod_ref_src=mod_ref_src)
    nw = max(1, min(N_LEAD_WORKERS, len(LEADS)))
    print(f"Verifying {len(LEADS)} leads with {nw} parallel workers (N_BOOT={N_BOOT})")
    if nw == 1:
        results = [_verify_lead(li) for li in tqdm(range(len(LEADS)), desc="Verify leads", unit="lead")]
    else:
        import multiprocessing as mp_
        with mp_.get_context("fork").Pool(nw) as pool:
            results = list(tqdm(pool.imap_unordered(_verify_lead, range(len(LEADS))), total=len(LEADS),
                                desc="Verify leads (parallel)", unit="lead"))
    for li, cr, er, ar, kr, mr, mpv, ms in sorted(results, key=lambda t: t[0]):
        cont_rows += cr; ev_rows += er; alt_rows += ar; comp_rows += kr
        for e, v in mr.items():
            maps_r[e][li] = v
        for e in mpv:
            maps_p[e][li], maps_sig[e][li] = mpv[e], ms[e]

    pd.DataFrame(cont_rows).to_csv(os.path.join(out_dir, "scores_continuous.csv"), index=False)
    pd.DataFrame(ev_rows).to_csv(os.path.join(out_dir, "scores_events.csv"), index=False)
    pd.DataFrame(alt_rows).to_csv(os.path.join(out_dir, "scores_alt_definition.csv"), index=False)
    pd.DataFrame(comp_rows).to_csv(os.path.join(out_dir, "scores_components.csv"), index=False)

    # ---- maps ----------------------------------------------------------------------
    meta = np.load(os.path.join(cache.dir, "meta.npz"), allow_pickle=True)
    coords = {"lead": np.array(LEADS) + 1, "lat": meta["grid_lat"], "lon": meta["grid_lon"]}
    mp = xr.Dataset(coords=coords)
    for e, a in maps_r.items():
        mp[f"r_{e}"] = (("lead", "lat", "lon"), to_grid(a, cache.cells, cache.shape2d))
    for e in CELL_TEST:
        mp[f"p_{e}_vs_persistence"] = (("lead", "lat", "lon"), to_grid(maps_p[e], cache.cells, cache.shape2d))
        mp[f"sig_{e}_vs_persistence"] = (("lead", "lat", "lon"),
                                         to_grid(maps_sig[e].astype(np.float32), cache.cells, cache.shape2d))
    mp.attrs = {"description": "fixed-lead temporal correlation with the reference FDII_COMB (validation inits); "
                               f"sig = one-sided block-bootstrap test vs persistence, BH FDR q={FDR_Q}",
                "n_boot": N_BOOT, "block_len": BLOCK_LEN, "min_ref_events": MIN_REF_EVENTS, "ref_gw": REF_GW, "gw_params": json.dumps(params)}
    mp.to_netcdf(os.path.join(out_dir, "maps_skill.nc"), encoding={v: {"zlib": True, "complevel": 4} for v in mp.data_vars})

    # ---- FD occurrence from unique valid dates ---------------------------------
    occurrence(cache, out_dir, w)
    print(f"\nSaved results in {out_dir}")
    df = pd.DataFrame(cont_rows)
    print(df.pivot(index="experiment", columns="lead", values="delta_vs_persistence").round(3).to_string())


def occurrence(cache, out_dir, w):
    """ERA FD (FDII_COMB > 0) frequency and onset counts from unique pentad windows."""
    all_idx = cache.select()
    first = {}                                   # valid date -> (init index, lead)
    for j in all_idx:
        for lead in range(cache.valid_time.shape[1]):
            d = cache.valid_time[j, lead]
            if not np.isnat(d) and d not in first:
                first[d] = (j, lead)
    dates = np.array(sorted(first))
    # non-overlapping chain of windows (each >= 5 days after the previous)
    chain, last = [], None
    for d in dates:
        if last is None or (d - last).astype(int) >= 5:
            chain.append(d); last = d
    ev_sum = np.zeros(cache.cells.size); n_sum = np.zeros(cache.cells.size)
    onset = np.zeros(cache.cells.size); prev = None
    yrs_ok = set()
    for d in tqdm(chain, desc="Occurrence (unique windows)", unit="window"):
        j, lead = first[d]
        ref, _ = comb_from(cache.bases("ERA", np.array([j]), lead))
        e = ref[0]
        ok = np.isfinite(e)
        if not ok.any():
            prev = None
            continue
        yrs_ok.add(int(str(d)[:4]))
        ev = (e > 0) & ok
        ev_sum += ev; n_sum += ok
        if prev is not None:
            onset += ev & prev_ok & ~prev                  # onset only after a finite non-event window
        prev, prev_ok = ev, ok
    yrs = sorted(yrs_ok)
    with np.errstate(invalid="ignore", divide="ignore"):
        freq = ev_sum / n_sum
    meta = np.load(os.path.join(cache.dir, "meta.npz"), allow_pickle=True)
    ds = xr.Dataset(coords={"lat": meta["grid_lat"], "lon": meta["grid_lon"]})
    ds["fd_frequency"] = (("lat", "lon"), to_grid(freq.astype(np.float32), cache.cells, cache.shape2d))
    ds["fd_onsets_per_year"] = (("lat", "lon"),
                                to_grid((onset / max(len(yrs), 1)).astype(np.float32), cache.cells, cache.shape2d))
    ds.attrs = {"description": "ERA FDII_COMB > 0 over a chain of NON-OVERLAPPING unique pentad windows "
                               "(each window counted once regardless of how many inits cover it)",
                "n_unique_windows": len(dates), "n_chain_windows": len(chain),
                "n_init_lead_samples": int(len(all_idx) * cache.valid_time.shape[1]), "years": f"{yrs[0]}-{yrs[-1]}"}
    ds.to_netcdf(os.path.join(out_dir, "fd_occurrence_unique_windows.nc"))
    print(f"Occurrence: {len(all_idx) * cache.valid_time.shape[1]:,} init-lead samples -> "
          f"{len(dates):,} unique windows -> {len(chain):,} non-overlapping windows")


if __name__ == "__main__":
    main()
