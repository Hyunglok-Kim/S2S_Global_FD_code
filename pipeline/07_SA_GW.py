# =============================================================================
# 07  GROUNDWATER PARAMETER CALIBRATION (GW experiments)
# =============================================================================
# Calibration of the GW modifier parameters (alpha, w):
#   - uses CALIBRATION inits only (init <= CAL_END), never the validation years
#   - objective = forecast skill of the index itself: land-mean (cos-lat) fixed-
#     lead temporal correlation of S2S FDII_COMB with the reference FDII_COMB,
#     averaged over LEADS (the reference does not depend on alpha, w when
#     REF_GW = "none", so the target is identical for every parameter set)
#   - full grid alpha in ALPHAS x w_SD in WSDS for every GW source, including
#     alpha = 0 (= no groundwater), so the gain over "no GW" is explicit
#   - reports whether the optimum lies on the grid boundary and how flat the
#     surface is (the parameter sets within SE of the best)
# Uncertainty from PAIRED bootstrap differences (same resampled inits):
#   se_gain = SD of r(best) - r(alpha = 0) -> gain_over_noGW with its 95% interval;
#   "flat" = parameter sets within se_gain of the best (the SD of the best set's own
#   r overstated how many sets are equivalent).
# The (lead, source) grid searches and the per-lead bootstraps run in
# parallel processes (N_TASK_WORKERS, ~10-15 GB each); results are identical to
# the serial loop.
# Output: <cache>/sa_gw_v2_surface.csv and sa_gw_v2_best.json (read by 09).
# =============================================================================
import os, json, argparse
# ---- CPU limit — must be set before numpy is imported ----------
THREADS_PER_WORKER = 4               # BLAS/OpenMP threads per task process
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = str(THREADS_PER_WORKER)
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import pandas as pd
from tqdm.auto import tqdm
import sys
# make fd_cache importable also from a Jupyter / VS Code Interactive Window
sys.path.insert(0, os.path.dirname(os.path.abspath(globals().get("__file__", os.path.join(os.getcwd(), "_")))))
from fd_cache import Cache, comb_from, corr_weighted, wmean, block_counts

# =========================================================
# CONFIG
# =========================================================
import fd_common as _C
BASE_DIR = _C.DATA_ROOT
CACHE_DIR = _C.DIRS["cache"]          # written by 06_FDII.py
CAL_START, CAL_END = None, "20171116"   # last init whose lead-9 window ends by 31 Dec 2017
                                        # (no overlap with the validation targets from Jan 2018)
SOURCES = ["aurora", "persistence", "damped"]
ALPHAS = np.round(np.arange(0.0, 1.01, 0.1), 2)
WSDS = np.round(np.arange(0.0, 1.01, 0.1), 2)
LEADS = list(range(9))          # 0-based: P1..P9
REF_GW = "none"                 # reference formulation (identical for all parameter sets)
REF_ALPHA, REF_WSD = 0.2, 0.6   # used only if REF_GW = "obs"
N_BOOT = 100                    # block bootstrap of the objective (uncertainty of the best)
BLOCK_LEN = 16                  # ~8 weeks; FDII windows span 25 days + leads to 45 days
N_TASK_WORKERS = min(27, os.cpu_count() or 1)             # parallel (lead, source) tasks: 9 leads x 3 sources (~10-15 GB each)


_G = {}


def _setup(cache_dir):
    """Per-process state (forked workers)."""
    cache = Cache(cache_dir)
    idx = cache.select(CAL_START, CAL_END)
    _G.update(cache=cache, idx=idx, w=cache.w_area, C1=np.ones((1, idx.size)),
              CB=block_counts(idx.size, N_BOOT, BLOCK_LEN))


def _ref(lead):
    cache, idx = _G["cache"], _G["idx"]
    ref, _ = comb_from(cache.bases("ERA", idx, lead),
                       cache.gw_mod(idx, lead, "obs" if REF_GW == "obs" else "none", REF_ALPHA, REF_WSD))
    return ref


def grid_task(lead, src):
    """All (alpha, w) sets of one GW source at one lead -> rows."""
    cache, idx, w, C1 = _G["cache"], _G["idx"], _G["w"], _G["C1"]
    ref = _ref(lead)
    base_s = cache.bases("S2S", idx, lead)
    D = np.nan_to_num(cache.lead(f"S2S_GWD_{src}", idx, lead))
    T = np.nan_to_num(cache.lead(f"S2S_GWT_{src}", idx, lead))
    rows = []
    for a in ALPHAS:
        for ws in (WSDS if a > 0 else [WSDS[0]]):          # alpha = 0: w irrelevant
            fc, _ = comb_from(base_s, 1 + a * (ws * D + (1 - ws) * T))
            m = np.isfinite(fc) & np.isfinite(ref)
            r = corr_weighted(C1, fc, ref, m)               # (1, cell)
            rows.append(dict(source=src, alpha=a, wsd=ws, lead=lead + 1, r_land=wmean(r, w)[0]))
    return rows


def boot_task(lead, picks):
    """Block-bootstrap land-mean r of the best set of each source at one lead."""
    cache, idx, w, CB = _G["cache"], _G["idx"], _G["w"], _G["CB"]
    ref = _ref(lead)
    base_s = cache.bases("S2S", idx, lead)
    out = {}
    fc0, _ = comb_from(base_s, 1.0)                                  # alpha = 0 (no GW)
    r0 = wmean(corr_weighted(CB, fc0, ref, np.isfinite(fc0) & np.isfinite(ref)), w)
    for src, (a, ws) in picks.items():
        fc, _ = comb_from(base_s, cache.gw_mod(idx, lead, src, a, ws))
        out[src] = (wmean(corr_weighted(CB, fc, ref, np.isfinite(fc) & np.isfinite(ref)), w), r0)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", default=None)
    args, _ = ap.parse_known_args()
    cache = Cache(args.cache_dir or CACHE_DIR)
    OUT = _C.DIRS["sa_gw"]; os.makedirs(OUT, exist_ok=True)
    idx = cache.select(CAL_START, CAL_END)
    print(f"Calibration inits: {idx.size} ({cache.inits[idx[0]]} .. {cache.inits[idx[-1]]})")
    w = cache.w_area
    C1 = np.ones((1, idx.size))
    CB = block_counts(idx.size, N_BOOT, BLOCK_LEN)

    ctx = mp.get_context("fork")
    rows = []
    tasks = [(lead, src) for lead in LEADS for src in SOURCES]
    with ProcessPoolExecutor(min(N_TASK_WORKERS, len(tasks)), mp_context=ctx, initializer=_setup,
                             initargs=(cache.dir,)) as ex:
        futs = [ex.submit(grid_task, lead, src) for lead, src in tasks]
        for f in tqdm(as_completed(futs), total=len(futs), desc="Grid (lead x source)", unit="task"):
            rows.extend(f.result())

    df = pd.DataFrame(rows)
    surf = df.groupby(["source", "alpha", "wsd"], as_index=False)["r_land"].mean()
    # alpha = 0 is the same for every w: broadcast for the table
    zero = surf[surf.alpha == 0]
    surf = pd.concat([surf[surf.alpha > 0]] +
                     [zero.assign(wsd=ws) for ws in WSDS], ignore_index=True).sort_values(["source", "alpha", "wsd"])
    out_csv = os.path.join(OUT, "sa_gw_v2_surface.csv")
    surf.to_csv(out_csv, index=False)

    # bootstrap (block) of the lead-mean objective for the best set of each source
    picks = {src: surf[surf.source == src].loc[surf[surf.source == src].r_land.idxmax()] for src in SOURCES}
    boot = {src: np.zeros(N_BOOT) for src in SOURCES}
    boot0 = np.zeros(N_BOOT)
    pk = {src: (float(b.alpha), float(b.wsd)) for src, b in picks.items()}
    with ProcessPoolExecutor(min(N_TASK_WORKERS, len(LEADS)), mp_context=ctx, initializer=_setup,
                             initargs=(cache.dir,)) as ex:
        futs = [ex.submit(boot_task, lead, pk) for lead in LEADS]
        for f in tqdm(as_completed(futs), total=len(futs), desc="Bootstrap best", unit="lead"):
            res = f.result()
            for src, (v, v0) in res.items():
                boot[src] += v / len(LEADS)
            boot0 += next(iter(res.values()))[1] / len(LEADS)

    best = {}
    for src in SOURCES:
        s = surf[surf.source == src]
        b = picks[src]
        se = float(np.std(boot[src]))
        dg = boot[src] - boot0                                   # paired: best minus no GW
        se_gain = float(np.std(dg))
        flat = s[s.r_land >= b.r_land - se_gain]
        r0 = float(s[s.alpha == 0].r_land.iloc[0])
        best[src] = dict(alpha=float(b.alpha), wsd=float(b.wsd), r_land=float(b.r_land), se=se,
                         r_land_noGW=r0, gain_over_noGW=float(b.r_land - r0), se_gain=se_gain,
                         gain_lo=float(b.r_land - r0 - 1.96 * se_gain), gain_hi=float(b.r_land - r0 + 1.96 * se_gain),
                         p_gain_le_0=float(np.mean(dg <= 0)),
                         alpha_on_boundary=bool(b.alpha in (ALPHAS.min(), ALPHAS.max())),
                         wsd_on_boundary=bool(b.alpha > 0 and b.wsd in (WSDS.min(), WSDS.max())),
                         n_sets_within_1se_paired=int(len(flat)), n_sets=int(len(s)),
                         alpha_range_within_1se=[float(flat.alpha.min()), float(flat.alpha.max())],
                         wsd_range_within_1se=[float(flat.wsd.min()), float(flat.wsd.max())])
    meta = dict(calibration=[cache.inits[idx[0]], cache.inits[idx[-1]]], n_inits=int(idx.size),
                objective="land-mean fixed-lead temporal r(S2S COMB, ERA COMB), mean over leads",
                ref_gw=REF_GW, leads=[l + 1 for l in LEADS], alphas=ALPHAS.tolist(), wsds=WSDS.tolist())
    out_json = os.path.join(OUT, "sa_gw_v2_best.json")
    json.dump({"meta": meta, "best": best}, open(out_json, "w"), indent=2)
    print(f"\nSaved {out_csv}\nSaved {out_json}")
    for src, b in best.items():
        print(f"  {src:12s} best alpha={b['alpha']:.1f} wsd={b['wsd']:.1f}  r={b['r_land']:.4f} "
              f"(noGW {b['r_land_noGW']:.4f}, gain {b['gain_over_noGW']:+.4f} [{b['gain_lo']:+.4f}, {b['gain_hi']:+.4f}]); "
              f"boundary alpha={b['alpha_on_boundary']} w={b['wsd_on_boundary']}; "
              f"{b['n_sets_within_1se_paired']}/{b['n_sets']} sets within 1 paired SE")


if __name__ == "__main__":
    main()
