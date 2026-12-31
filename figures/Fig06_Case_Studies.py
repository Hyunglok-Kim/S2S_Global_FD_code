# =============================================================================
# Fig06_Case_Studies.py — Fig. 6 of the paper: forecasts of documented
# flash droughts in the validation period, S2S vs persistence.
# =============================================================================
# Layout: one COLUMN per case (wide regional map with country / state borders), ROWS =
#   Observed (ERA5-Land) | S2S P1 | S2S P2 | S2S P3 | Persistence.
# Target window per case is chosen objectively: the verifying window (lead P2 of a validation
# init, in the case's year and months) with the largest ERA5-Land FD area (FDII_C > 0) inside the
# study box. The same window is then shown as forecast from successively earlier inits (the init
# whose window end is closest to the target, |Δ| <= MAX_DT days) and as persistence (ERA5-Land
# FDII_C at the init of the P3 forecast). Scores (inside the black study box): pattern r with the
# observed field, POD and FAR of FD cells. FDII_C as in 09_Verification (no GW, equal weights).
# =============================================================================
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
sys.path.insert(0, os.path.dirname(os.path.abspath(globals().get(
    "__file__", os.path.join(os.getcwd(), "_")))))
import fig_common as F  # noqa: E402
import pub_style as PS  # noqa: E402  (bold titles, one panel-letter style)

# =========================================================
# CONFIG
# =========================================================
OUT_DIR = os.environ.get("S2S_FD_FIG_OUT", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(globals().get("__file__", os.path.join(os.getcwd(), "_"))))), "figures_out"))
OUT_NAME = "Fig06_Case_Studies.png"
DPI = 600
CASES = [  # title, study box (lon0, lon1, lat0, lat1), map extent (lon0, lon1, lat0, lat1), year, months
    # Europe case and box chosen objectively by Scan_Europe_Case.py (largest FD area in a 20x12° box,
    # May-Sep 2018-2025, domain 10°W-40°E; top EU/Scandinavian event, see fig05_europe_scan.csv)
    ("Scandinavia–Baltic 2018", (14.0, 34.0, 54.0, 66.0), (-12.0, 45.0, 35.0, 71.0), 2018, (5, 6, 7, 8, 9)),
    ("Yangtze basin 2022", (100.0, 123.0, 24.0, 36.0), (92.0, 128.0, 18.0, 42.0), 2022, (7, 8, 9)),
    ("US Midwest 2023", (-105.0, -82.0, 33.0, 49.0), (-113.0, -73.0, 25.0, 52.0), 2023, (5, 6, 7, 8)),
]
SELECT_LEAD = 1                    # lead index used to pick the target window (P2)
FC_LEADS = (0, 1, 2)               # forecast rows (lead indices: P1, P2, P3)
PERS_OF = 2                        # persistence = ERA5-Land at the init of the lead-index-2 (P3) forecast
MAX_DT = 2                         # days tolerance when matching a target window
VMAX = 4.0                         # common colour-scale top (FDII_C) for all panels
PANEL_ASPECT = 0.65                # height / width of every map panel (extents are widened to match)
METRIC_BOX = dict(fc="#d9d9d9", ec="#737373", lw=0.4, alpha=0.95, pad=1.0)   # grey box behind the scores
# --- layout (mm) ---
FIG_W_MM = 180
MARGIN_L_MM, MARGIN_R_MM = 6, 2    # left margin holds the (vertical) row labels
COL_GAP_MM, ROW_GAP_MM = 3, 2.5
HEAD_MM = 9                        # column headers (case name + target date)
CBAR_MM = 13                       # colour bar + its label at the bottom
FS_HEAD, FS_ROW, FS_TXT, FS_TICK = 7, 6.5, 5.5, 5.5
FS_INIT = 7.0                       # "init DD Mon" label, top-right of each forecast panel
BORDER_LW, COAST_LW, STATE_LW, BOX_LW = 0.35, 0.4, 0.15, 0.9
LAND, OCEAN = "#f2f2f2", "white"

def comb_one(cache, who, i, L):
    return F.comb_from(cache.bases(who, np.array([i]), L))[0][0]


def scores(f, o, box):
    ok = box & np.isfinite(f) & np.isfinite(o)
    if ok.sum() < 20:
        return np.nan, np.nan, np.nan
    r = np.corrcoef(f[ok], o[ok])[0, 1] if f[ok].std() > 0 and o[ok].std() > 0 else np.nan
    fe, oe = f[ok] > 0, o[ok] > 0
    a, b, c = (fe & oe).sum(), (fe & ~oe).sum(), (~fe & oe).sum()
    return r, a / (a + c) if a + c else np.nan, b / (a + b) if a + b else np.nan


def map_panel(fig, rect, extent, show_states):
    ax = fig.add_axes(rect, projection=ccrs.PlateCarree())
    ax.set_extent(extent, crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor=LAND, zorder=0)
    ax.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor=OCEAN, zorder=0)
    ax.coastlines("50m", lw=COAST_LW, color="0.25", zorder=3)
    ax.add_feature(cfeature.BORDERS.with_scale("50m"), lw=BORDER_LW, edgecolor="0.25", zorder=3)
    if show_states:
        ax.add_feature(cfeature.STATES.with_scale("50m"), lw=STATE_LW, edgecolor="0.45", zorder=3)
    ax.spines["geo"].set_linewidth(0.5)
    return ax


def main():
    F.style(7)
    cache = F.Cache(F.CACHE_DIR)
    idx_val = cache.select(F.VAL_START)
    vt = cache.valid_time.astype("datetime64[D]")
    lat, lon = cache.lat, cache.lon
    cmap = F.fd_cmap()
    row_names = ["Observed (ERA5-Land)"] + [f"S2S lead P{L + 1}" for L in FC_LEADS] + ["Persistence"]
    nrow = len(row_names)

    # geometry: equal column widths, row heights from the regional aspect (tallest case)
    W = (FIG_W_MM - MARGIN_L_MM - MARGIN_R_MM - (len(CASES) - 1) * COL_GAP_MM) / len(CASES)
    def fit_extent(e):                 # widen lon or lat range (about the centre) to PANEL_ASPECT
        x0_, x1_, y0_, y1_ = e
        cx, cy, w_, h_ = (x0_ + x1_) / 2, (y0_ + y1_) / 2, x1_ - x0_, y1_ - y0_
        if h_ / w_ < PANEL_ASPECT:
            h_ = w_ * PANEL_ASPECT
        else:
            w_ = h_ / PANEL_ASPECT
        return (cx - w_ / 2, cx + w_ / 2, cy - h_ / 2, cy + h_ / 2)
    H = W * PANEL_ASPECT
    FIG_H_MM = HEAD_MM + nrow * H + (nrow - 1) * ROW_GAP_MM + CBAR_MM
    fig = plt.figure(figsize=(FIG_W_MM / 25.4, FIG_H_MM / 25.4))

    def rect(x, top, w, h):
        return [x / FIG_W_MM, 1 - (top + h) / FIG_H_MM, w / FIG_W_MM, h / FIG_H_MM]

    f2 = lambda v: f"{v + 0.0:.2f}".replace("-0.00", "0.00") if np.isfinite(v) else "–"
    im = None
    for ci, (name, (x0, x1, y0, y1), extent, yr, months) in enumerate(CASES):
        extent = fit_extent(extent)
        box = (lon >= x0) & (lon <= x1) & (lat >= y0) & (lat <= y1)
        cand = [i for i in idx_val if cache.year[i] == yr and pd.Timestamp(vt[i, SELECT_LEAD]).month in months]
        best, best_a = None, -1
        for i in cand:
            o = comb_one(cache, "ERA", i, SELECT_LEAD)
            a = np.nanmean((o > 0)[box & np.isfinite(o)])
            if a > best_a:
                best, best_a = i, a
        T = vt[best, SELECT_LEAD]
        obs = comb_one(cache, "ERA", best, SELECT_LEAD)
        panels = [(obs, None, None)]
        pers = None
        for L in FC_LEADS:
            dt = np.abs((vt[idx_val, L] - T).astype(int))
            j = idx_val[np.argmin(dt)]
            if dt.min() > MAX_DT:
                panels.append((np.full_like(obs, np.nan), None, "no init")); continue
            fc = comb_one(cache, "S2S", j, L)
            panels.append((fc, scores(fc, obs, box), pd.Timestamp(str(cache.inits[j]))))
            if L == PERS_OF:
                pers = (F.comb_from(cache.bases("P0", np.array([j]), None))[0][0], pd.Timestamp(str(cache.inits[j])))
        panels.append((pers[0], scores(pers[0], obs, box), pers[1]))
        print(f"{name}: target window ending {T} (observed FD area {100 * best_a:.0f}% of box)")

        xl = MARGIN_L_MM + ci * (W + COL_GAP_MM)
        for ri, (fld, sc, ini) in enumerate(panels):
            top = HEAD_MM + ri * (H + ROW_GAP_MM)
            ax = map_panel(fig, rect(xl, top, W, H), extent, show_states=name.startswith("US"))
            im = F.plot_map(ax, F.gridded(fld), cmap, 0, VMAX)
            ax.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], color="k", lw=BOX_LW,
                    transform=ccrs.PlateCarree(), zorder=4)
            k = ri * len(CASES) + ci
            ax.text(0.015, 0.975, f"({chr(97 + k)})", transform=ax.transAxes, ha="left", va="top",
                    fontsize=FS_TXT + 0.5, fontweight="bold", zorder=6,
                    bbox=dict(fc="white", ec="none", alpha=0.85, pad=0.5))
            if isinstance(ini, pd.Timestamp):
                ax.text(0.985, 0.975, f"init {ini:%d %b}", transform=ax.transAxes, ha="right", va="top",
                        fontsize=FS_INIT, fontweight="semibold", zorder=6,
                        bbox=dict(fc="white", ec="none", alpha=0.85, pad=0.6))
            if sc is not None:
                if not np.any(fld[box] > 0):
                    txt = "no flash drought at init" if ri == len(panels) - 1 else "no flash drought forecast (POD = 0)"
                else:
                    txt = f"r = {f2(sc[0])}   POD = {f2(sc[1])}   FAR = {f2(sc[2])}"
                ax.text(0.5, 0.03, txt, transform=ax.transAxes, ha="center", va="bottom", fontsize=FS_TXT,
                        fontweight="semibold", color="black", zorder=6, bbox=METRIC_BOX)
                print(f"   row {ri}: r={sc[0]:.2f} POD={sc[1]:.2f} FAR={sc[2]:.2f}")
            if ci == 0:
                fig.text((MARGIN_L_MM - 2.5) / FIG_W_MM, 1 - (HEAD_MM + ri * (H + ROW_GAP_MM) + H / 2) / FIG_H_MM,
                         row_names[ri], ha="center", va="center", rotation=90, fontsize=FS_ROW, fontweight="bold")
        nm = name.rsplit(" ", 1)[0]
        fig.text((xl + W / 2) / FIG_W_MM, 1 - 1.0 / FIG_H_MM,
                 f"{nm}\nwindow ending {pd.Timestamp(T):%d %b %Y}", ha="center", va="top",
                 fontsize=FS_HEAD, fontweight="bold", linespacing=1.25)

    # shared colour bar
    cb_w = 80
    cax = fig.add_axes(rect((FIG_W_MM - cb_w) / 2 + (MARGIN_L_MM - MARGIN_R_MM) / 2,
                            FIG_H_MM - CBAR_MM + 2.5, cb_w, 2.2))
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", extend="max")
    cb.ax.tick_params(labelsize=FS_TICK, width=0.5, length=2, pad=1); cb.outline.set_linewidth(0.5)
    cb.set_label("FDII_C (flash-drought intensity; 0 = no flash drought)", fontsize=FS_ROW, labelpad=1.5)
    # (black-box study area explained in the caption)

    os.makedirs(OUT_DIR, exist_ok=True)
    out = os.path.join(OUT_DIR, OUT_NAME)
    PS.harmonize(fig)
    fig.savefig(out, dpi=DPI)
    print(f"Saved {out}  ({FIG_W_MM} x {FIG_H_MM:.0f} mm)")


if __name__ == "__main__":
    main()
