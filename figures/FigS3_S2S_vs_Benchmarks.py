# =============================================================================
# FigS3_S2S_vs_Benchmarks.py — S2S vs four persistence benchmarks (11_Damped_Persistence)
# =============================================================================
# Fig D1 (190 mm): (a) land-mean r of S2S FDII_C (95% CI) and of each benchmark
#   (b) gain Δr = r(S2S) − r(benchmark), 95% CI  (c) % of cells with a significant gain
#   (BH-FDR)  (d) SEDI of the event FDII_C > 0  (e) MSE skill score of S2S relative to
#   each benchmark (not defined for the logistic probability)  (f) BSS of S2S relative
#   to each benchmark (95% CI)
# Fig D2 (190 mm): maps of the FDII_C damping factor rho at four leads
# Fig D3 (190 mm): (a) land-mean damping factors: rho of FDII_C (calibration) and lag-k
#   ACF of the component anomalies (1986-2015)  (b) logistic-regression coefficients
# =============================================================================
import os
import sys
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm
sys.path.insert(0, os.path.dirname(os.path.abspath(globals().get(
    "__file__", os.path.join(os.getcwd(), "_")))))
import fig_common as F  # noqa: E402
import pub_style as PS  # noqa: E402

# =========================================================
# CONFIG
# =========================================================
DATA_DIR = os.path.join(F.OUT_ROOT, "11_Damped_Persistence")
ACF_NPZ = os.path.join(F.DATA_DIR, "fig18_acf.npz")
OUT_DIR = os.environ.get("S2S_FD_FIG_OUT", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(globals().get("__file__", os.path.join(os.getcwd(), "_"))))), "figures_out"))
OUT_D1, OUT_D2 = "FigS3_S2S_vs_Benchmarks.png", "FigD2_FDII_Damping_Factor_Maps.png"
OUT_D3 = "FigD3_Damping_and_LR_Predictors.png"
FEAT_LABEL = {"z_SM": "SM(P0)", "z_TP": "TP(P0)", "z_ET": "LHF(P0)", "z_VPD": "VPD(P0)",
              "dz_SM": "ΔSM", "dz_TP": "ΔTP", "dz_ET": "ΔLHF", "dz_VPD": "ΔVPD",
              "FDII_C_P0": "FDII_C(P0)", "logit_fclim": "logit f_clim"}
S2S_COLOR = "#252525"
BENCH_STYLE = {                                  # colour, marker, line style, short label
    "Persistence":                ("#969696", "v", "--", "Persistence (FDII_C held)"),
    "Damped persistence":         ("#2166ac", "o", "--", "Damped persistence (FDII_C × ρ)"),
    "Anomaly persistence":        ("#e08214", "s", ":", "Anomaly persistence"),
    "Damped anomaly persistence": ("#762a83", "D", ":", "Damped anomaly persistence"),
    "Logistic regression":        ("#1b7837", "^", "-.", "Logistic regression (initial state)"),
}
COMPS = ["SM", "TP", "ET", "VPD"]
MAP_LEADS = [1, 2, 4, 6]
RHO_BOUNDS = [0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0]
LAT_RANGE = (-57, 78)
FIG_W_MM, FIG_H_MM = 190, 120
MAP_H_MM = 105
FONT = 8
LW, MS = 1.3, 3.2
RC = {"font.family": "DejaVu Sans", "font.size": FONT, "axes.titlesize": FONT + 1, "axes.labelsize": FONT,
      "xtick.labelsize": FONT - 1, "ytick.labelsize": FONT - 1, "legend.fontsize": FONT - 1.5,
      "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
      "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.spines.top": False, "axes.spines.right": False}
DPI = 600


def fig_d1():
    c = pd.read_csv(os.path.join(DATA_DIR, "scores_continuous.csv"))
    e = pd.read_csv(os.path.join(DATA_DIR, "scores_events.csv"))
    s = c[c.benchmark == "Persistence"].sort_values("lead")
    L = s.lead.values

    fig, axs = plt.subplots(2, 3, figsize=(FIG_W_MM / 25.4, FIG_H_MM / 25.4))
    axs = axs.ravel()
    # (a) r
    ax = axs[0]
    ax.fill_between(L, s.r_s2s_lo, s.r_s2s_hi, color=S2S_COLOR, alpha=0.18, lw=0)
    ax.plot(L, s.r_s2s, color=S2S_COLOR, marker="P", ms=MS + 0.5, lw=LW + 0.2, label="S2S forecast", zorder=5)
    for b, (col, mk, ls, lab) in BENCH_STYLE.items():
        d = c[c.benchmark == b].sort_values("lead")
        ax.plot(d.lead, d.r_bench, color=col, marker=mk, ms=MS, lw=LW, ls=ls, label=lab,
                mfc="none" if b == "Damped persistence" else col)
    ax.set_ylabel("Correlation (r)"); ax.set_title("FDII_C skill")
    # (b) gain
    ax = axs[1]
    for b, (col, mk, ls, lab) in BENCH_STYLE.items():
        d = c[c.benchmark == b].sort_values("lead")
        ax.fill_between(d.lead, d.delta_lo, d.delta_hi, color=col, alpha=0.15, lw=0)
        ax.plot(d.lead, d.delta, color=col, marker=mk, ms=MS, lw=LW, ls=ls,
                mfc="none" if b == "Damped persistence" else col)
    ax.set_ylabel("Δr (S2S − benchmark)"); ax.set_title("Gain of S2S over each benchmark")
    # (c) % significant
    ax = axs[2]
    for b, (col, mk, ls, lab) in BENCH_STYLE.items():
        d = c[c.benchmark == b].sort_values("lead")
        ax.plot(d.lead, 100 * d.frac_cells_sig_better_FDR, color=col, marker=mk, ms=MS, lw=LW, ls=ls,
                mfc="none" if b == "Damped persistence" else col)
    ax.set_ylabel("% of evaluated cells"); ax.set_title("S2S significantly better (FDR)")
    ax.set_ylim(bottom=0)
    # (d) SEDI
    ax = axs[3]
    d = e[e.forecast == "S2S"].sort_values("lead")
    ax.fill_between(d.lead, d.SEDI_lo, d.SEDI_hi, color=S2S_COLOR, alpha=0.18, lw=0)
    ax.plot(d.lead, d.SEDI, color=S2S_COLOR, marker="P", ms=MS + 0.5, lw=LW + 0.2, zorder=5)
    for b, (col, mk, ls, lab) in BENCH_STYLE.items():
        d = e[e.forecast == b].sort_values("lead")
        ax.plot(d.lead, d.SEDI, color=col, marker=mk, ms=MS, lw=LW, ls=ls,
                mfc="none" if b == "Damped persistence" else col)
    ax.set_ylabel("SEDI"); ax.set_title("Event skill (FDII_C > 0)")
    # (e) MSESS
    ax = axs[4]
    for b, (col, mk, ls, lab) in BENCH_STYLE.items():
        d = c[c.benchmark == b].sort_values("lead")
        ax.fill_between(d.lead, d.MSESS_lo, d.MSESS_hi, color=col, alpha=0.15, lw=0)
        ax.plot(d.lead, d.MSESS_s2s_vs_bench, color=col, marker=mk, ms=MS, lw=LW, ls=ls,
                mfc="none" if b == "Damped persistence" else col)
    ax.set_ylabel("MSESS (S2S vs benchmark)"); ax.set_title("MSE skill of S2S vs benchmark")
    # (f) BSS of S2S relative to each benchmark
    ax = axs[5]
    for b, (col, mk, ls, lab) in BENCH_STYLE.items():
        d = c[c.benchmark == b].sort_values("lead")
        if d.empty:
            continue
        ax.fill_between(d.lead, d.BSS_lo, d.BSS_hi, color=col, alpha=0.15, lw=0)
        ax.plot(d.lead, d.BSS_s2s_vs_bench, color=col, marker=mk, ms=MS, lw=LW, ls=ls,
                mfc="none" if b == "Damped persistence" else col)
    ax.set_ylabel("BSS (S2S vs benchmark)"); ax.set_title("Brier skill of S2S vs benchmark")
    for i, ax in enumerate(axs):
        ax.set_xticks(L)
        if i >= 3:
            ax.set_xlabel("Lead (pentads)")
        ax.axhline(0, color="k", lw=0.5)
        ax.grid(True, ls=":", lw=0.4, alpha=0.6)
        ax.text(-0.2, 1.04, f"({'abcdef'[i]})", transform=ax.transAxes, fontsize=FONT + 1, fontweight="bold")
    h, lab = axs[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.02), fontsize=FONT - 1)
    fig.tight_layout(h_pad=1.0, w_pad=1.2, rect=(0, 0.08, 1, 1))
    PS.harmonize(fig)
    p = os.path.join(OUT_DIR, OUT_D1)
    fig.savefig(p, dpi=DPI, bbox_inches="tight"); plt.close(fig)
    print(f"Saved {p}")
    for b in BENCH_STYLE:
        d = c[c.benchmark == b].sort_values("lead")
        if d.empty:
            continue
        print(f"{b:28s} r P1/P4/P9 {d.r_bench.iloc[0]:.3f}/{d.r_bench.iloc[3]:.3f}/{d.r_bench.iloc[8]:.3f} | "
              f"Δr {d.delta.iloc[0]:+.3f}/{d.delta.iloc[3]:+.3f}/{d.delta.iloc[8]:+.3f} | "
              f"MSESS {d.MSESS_s2s_vs_bench.iloc[0]:+.2f}/{d.MSESS_s2s_vs_bench.iloc[3]:+.2f}/{d.MSESS_s2s_vs_bench.iloc[8]:+.2f}")


def fig_d2():
    import cartopy.crs as ccrs
    ds = xr.open_dataset(os.path.join(DATA_DIR, "maps_skill.nc"))
    cmap = plt.get_cmap("YlGnBu", len(RHO_BOUNDS) - 1)
    norm = BoundaryNorm(RHO_BOUNDS, cmap.N)
    fig = plt.figure(figsize=(FIG_W_MM / 25.4, MAP_H_MM / 25.4))
    gs = fig.add_gridspec(2, 2, hspace=0.12, wspace=0.03)
    for i, l in enumerate(MAP_LEADS):
        ax = fig.add_subplot(gs[i // 2, i % 2], projection=ccrs.Robinson())
        ax.set_extent([-180, 180, *LAT_RANGE], crs=ccrs.PlateCarree())
        ax.coastlines("110m", lw=0.3, color="#333333")
        ax.spines["geo"].set_linewidth(0.5)
        f = ds["rho_fdii"].sel(lead=l).values
        im = ax.pcolormesh(ds.lon, ds.lat, np.ma.masked_invalid(f), cmap=cmap, norm=norm,
                           transform=ccrs.PlateCarree(), shading="auto", rasterized=True)
        ax.set_title(f"Damping factor ρ of FDII_C, P{l}")
        ax.text(0.0, 1.03, f"({'abcd'[i]})", transform=ax.transAxes, fontsize=FONT + 1, fontweight="bold")
    cax = fig.add_axes([0.3, 0.06, 0.4, 0.022])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=RHO_BOUNDS)
    cb.set_label("ρ = corr(FDII_C at P0, FDII_C at lead), calibration inits 2016–2017, clipped to [0, 1]")
    cb.ax.tick_params(labelsize=FONT - 1.5)
    PS.harmonize(fig)
    p = os.path.join(OUT_DIR, OUT_D2)
    fig.savefig(p, dpi=DPI, bbox_inches="tight"); plt.close(fig)
    print(f"Saved {p}")


def fig_d3():
    rho = np.load(os.path.join(DATA_DIR, "rho_fdii.npz"))["rho"]
    acf = np.load(ACF_NPZ)
    w = np.cos(np.deg2rad(F.Cache(F.CACHE_DIR).lat))
    L = np.arange(1, rho.shape[0] + 1)
    fig, axs = plt.subplots(1, 2, figsize=(FIG_W_MM / 25.4, 62 / 25.4))
    ax = axs[0]
    ax.plot(L, rho @ w / w.sum(), color=BENCH_STYLE["Damped persistence"][0], marker="o", mfc="none", ms=MS,
            lw=LW + 0.2, label="ρ of FDII_C (2016–2017)")
    for k in COMPS:
        a = np.clip(np.nan_to_num(acf[k]), 0, 1)
        ax.plot(acf["lags"], a @ w / w.sum(), color=F.COMP_COLOR[k], marker=F.COMP_MARK[k], ms=MS - 0.6, lw=0.9,
                label=f"ACF {F.COMP_SHORT[k]} (1986–2015)")
    ax.set_ylim(0, 1); ax.set_ylabel("Land-mean damping factor"); ax.set_title("Damping factors")
    ax.legend(frameon=False, loc="upper right", handlelength=1.6)
    ax = axs[1]
    f = os.path.join(DATA_DIR, "lr_coefficients.csv")
    if os.path.exists(f):
        cf = pd.read_csv(f)
        g = cf.groupby("lead")[list(FEAT_LABEL)].mean()
        cols = {"z_SM": F.COMP_COLOR["SM"], "z_TP": F.COMP_COLOR["TP"], "z_ET": F.COMP_COLOR["ET"], "z_VPD": F.COMP_COLOR["VPD"],
                "dz_SM": F.COMP_COLOR["SM"], "dz_TP": F.COMP_COLOR["TP"], "dz_ET": F.COMP_COLOR["ET"], "dz_VPD": F.COMP_COLOR["VPD"],
                "FDII_C_P0": "#252525", "logit_fclim": "#969696"}
        for k, lab in FEAT_LABEL.items():
            ax.plot(g.index, g[k], color=cols[k], lw=LW if not k.startswith("dz") else 0.9,
                    ls="-" if not k.startswith("dz") else "--", marker="o" if not k.startswith("dz") else None,
                    ms=MS - 1, label=lab)
        ax.legend(frameon=False, ncol=2, loc="center left", bbox_to_anchor=(1.0, 0.5), handlelength=1.8)
    ax.set_ylabel("Standardized coefficient"); ax.set_title("Logistic regression predictors (mean over zones, folds)")
    for i, ax in enumerate(axs):
        ax.set_xticks(L); ax.set_xlabel("Lead (pentads)")
        ax.axhline(0, color="k", lw=0.5); ax.grid(True, ls=":", lw=0.4, alpha=0.6)
        ax.text(-0.15, 1.04, f"({'ab'[i]})", transform=ax.transAxes, fontsize=FONT + 1, fontweight="bold")
    fig.tight_layout(w_pad=1.5)
    PS.harmonize(fig)
    p = os.path.join(OUT_DIR, OUT_D3)
    fig.savefig(p, dpi=DPI, bbox_inches="tight"); plt.close(fig)
    print(f"Saved {p}")


def main():
    plt.rcParams.update(RC)
    os.makedirs(OUT_DIR, exist_ok=True)
    fig_d1()
    fig_d2()
    fig_d3()


if __name__ == "__main__":
    main()
