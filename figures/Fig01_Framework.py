# =============================================================================
# Fig01_Framework.py — Fig. 1 of the paper: framework of the study (schematic)
# =============================================================================
# Redrawn from the original FIG_1_FRAMEWORK.png (same three-panel layout and
# colours) to match the final pipeline:
#  (a) inputs: ECMWF S2S control forecast, ERA5-Land reference and thresholds,
#      MIRCA2000 cropland (groundwater enters only the supplementary GW_MOD test, Fig. S9: not drawn)
#  (b) flash-drought index: 4 steps (FD-INT with onset gate, threshold M, persistence P,
#      severity SEV) -> FDII_v = FD-INT (1 + SEV) P -> FDII_C (1/4 sum, N >= 2) -> event
#      (1/4 sum, N >= 2), event = FDII_C > 0 (no skill-weighted index)
#  (c) verification and applications: S2S vs benchmarks, skill metrics and
#      significance, sources of skill, GW experiments, cropland
# Drawn in mm on one axis; output PNG (600 dpi) and PDF.
# =============================================================================
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

# =========================================================
# CONFIG
# =========================================================
OUT_DIR = os.environ.get("S2S_FD_FIG_OUT", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(globals().get("__file__", os.path.join(os.getcwd(), "_"))))), "figures_out"))
OUT_NAME = "Fig01_Framework"
W_MM, H_MM = 196, 143             # (a) and (c) bands both 28 mm high; width includes a right-hand lane (x ~192) for the cropland link
DPI = 600
FS_TITLE, FS_TEXT, FS_FORM, FS_PANEL = 7.0, 6.7, 6.6, 8.2
FS_REF = 6.0                       # figure references (grey, italic)
FONT = "Liberation Sans"           # Helvetica metrics, as in the original draw.io figure
LW_BOX, LW_ARROW = 1.0, 1.7        # box border and arrow width (pt), original style
BOX_R, ARROW_R = 3.0, 1.6
GAP_MAX = 2.2                      # max extra gap between items in a box (mm)          # corner radius of boxes / arrow elbows (mm)
HEAD_L, HEAD_W = 2.3, 2.1          # arrowhead length / width (mm), draw.io "classic" (notched)
COL = {"band_a": "#eff8ff", "band_b": "#fbf9f2", "band_c": "#f0f8ee",              # sampled from the original
       "band_a_edge": "#9fb7d6", "band_b_edge": "#8c8c8c", "band_c_edge": "#8c8c8c",
       "strip_a": "#dae8fc", "strip_b": "#fff2cc", "strip_c": "#d5e8d4",
       "edge_a": "#6c8ebf", "edge_b": "#d6b656", "edge_c": "#82b366",
       "form": "#fff2cc", "form_edge": "#d6b656", "chip": "#dae8fc", "chip_edge": "#6c8ebf",
       "green": "#d5e8d4", "green_edge": "#82b366", "text": "#000000"}
PT = 0.3528                                    # mm per point


def lh(fs):
    return fs * PT * 1.28                      # line height in mm


def band(ax, y0, y1, fill, strip, edge, label, band_edge="#8c8c8c"):
    ax.add_patch(Rectangle((11, y0), W_MM - 12, y1 - y0, facecolor=fill, edgecolor=band_edge, lw=0.8, ls=(0, (4, 3))))
    ax.add_patch(Rectangle((1, y0), 9, y1 - y0, facecolor=strip, edgecolor=edge, lw=1.0))
    ax.text(5.5, (y0 + y1) / 2, label, rotation=90, ha="center", va="center", fontsize=FS_PANEL,
            fontweight="bold", linespacing=1.45)


def box(ax, x, y, w, h, items, dashed=False, fc="white"):
    """Rounded box (x, y = lower-left, mm). items: list of (kind, content), drawn top-down and
    centred vertically. kinds: 'title', 'text', 'form' (yellow box), 'chips' (list), 'green'."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={BOX_R}", facecolor=fc,
                                edgecolor="black", lw=LW_BOX, ls=(0, (3, 1.6)) if dashed else "-"))
    hs = []
    for k, c in items:
        if k == "title":
            hs.append(lh(FS_TITLE) * (c.count("\n") + 1) + 0.4)
        elif k in ("text",):
            hs.append(lh(FS_TEXT) * (c.count("\n") + 1) + 0.5)
        elif k in ("form", "green"):
            hs.append(lh(FS_FORM) * (c.count("\n") + 1) + 2.0)
        elif k == "chips":
            hs.append(4.8)
        elif k == "ref":
            hs.append(lh(FS_REF) + 0.6)
    gap = max(0.0, min(GAP_MAX, (h - sum(hs) - 2.0) / (len(hs) + 1)))   # spread items like the original
    ytop = y + h / 2 + (sum(hs) + gap * (len(hs) - 1)) / 2
    cx = x + w / 2
    for (k, c), hh in zip(items, hs):
        yc = ytop - hh / 2
        if k == "title":
            ax.text(cx, yc, c, ha="center", va="center", fontsize=FS_TITLE, fontweight="bold", linespacing=1.15)
        elif k == "text":
            ax.text(cx, yc, c, ha="center", va="center", fontsize=FS_TEXT, linespacing=1.2)
        elif k in ("form", "green"):
            fw = w - 4
            ax.add_patch(FancyBboxPatch((cx - fw / 2, yc - hh / 2 + 0.5), fw, hh - 1.0,
                                        boxstyle="round,pad=0,rounding_size=1.5",
                                        facecolor=COL["form"] if k == "form" else COL["green"],
                                        edgecolor=COL["form_edge"] if k == "form" else COL["green_edge"], lw=0.8))
            ax.text(cx, yc, c, ha="center", va="center", fontsize=FS_FORM, linespacing=1.25)
        elif k == "ref":
            ax.text(cx, yc, c, ha="center", va="center", fontsize=FS_REF, style="italic", color="#555555")
        elif k == "chips":
            n = len(c); cw = min(10.5, (w - 4) / n - 1.0); gap = 1.0
            x0 = cx - (n * cw + (n - 1) * gap) / 2
            for i, s in enumerate(c):
                xx = x0 + i * (cw + gap)
                ax.add_patch(FancyBboxPatch((xx, yc - 1.75), cw, 3.5, boxstyle="round,pad=0,rounding_size=0.8",
                                            facecolor=COL["chip"], edgecolor=COL["chip_edge"], lw=0.8))
                ax.text(xx + cw / 2, yc, s, ha="center", va="center", fontsize=FS_TEXT - 0.3)
        ytop -= hh + gap
    return dict(x=x, y=y, w=w, h=h, l=(x, y + h / 2), r=(x + w, y + h / 2), t=(x + w / 2, y + h), b=(x + w / 2, y))


def arrow(ax, pts, dashed=False):
    """Orthogonal connector through pts (mm): rounded elbows (radius ARROW_R) and a filled, notched
    draw.io-style 'classic' arrowhead whose tip touches the last point."""
    import numpy as np
    from matplotlib.path import Path
    from matplotlib.patches import PathPatch, Polygon
    P = [np.array(p, float) for p in pts]
    d = P[-1] - P[-2]; d /= np.linalg.norm(d); n = np.array([-d[1], d[0]])
    tip = P[-1]
    P[-1] = tip - d * HEAD_L * 0.75                       # line stops inside the head
    verts, codes = [P[0]], [Path.MOVETO]
    for i in range(1, len(P) - 1):
        u = P[i] - P[i - 1]; v = P[i + 1] - P[i]
        r = min(ARROW_R, np.linalg.norm(u) / 2, np.linalg.norm(v) / 2)
        a_ = P[i] - u / np.linalg.norm(u) * r; b_ = P[i] + v / np.linalg.norm(v) * r
        verts += [a_, P[i], b_]; codes += [Path.LINETO, Path.CURVE3, Path.CURVE3]
    verts.append(P[-1]); codes.append(Path.LINETO)
    ax.add_patch(PathPatch(Path(verts, codes), fill=False, edgecolor="black", lw=LW_ARROW,
                           ls=(0, (3, 1.6)) if dashed else "-", capstyle="butt", joinstyle="round"))
    head = [tip, tip - d * HEAD_L + n * HEAD_W / 2, tip - d * HEAD_L * 0.72, tip - d * HEAD_L - n * HEAD_W / 2]
    ax.add_patch(Polygon(head, closed=True, facecolor="black", edgecolor="black", lw=0.3, joinstyle="miter"))


def line(ax, pts):
    xs, ys = zip(*pts)
    ax.plot(xs, ys, color="black", lw=LW_ARROW, solid_capstyle="butt", solid_joinstyle="round")


def main():
    plt.rcParams.update({"font.family": FONT, "mathtext.fontset": "custom", "mathtext.rm": FONT,
                         "mathtext.it": f"{FONT}:italic", "mathtext.bf": f"{FONT}:bold", "text.color": COL["text"]})
    fig = plt.figure(figsize=(W_MM / 25.4, H_MM / 25.4))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W_MM); ax.set_ylim(0, H_MM); ax.axis("off")

    # ---------------- bands ----------------
    band(ax, 112, 142, COL["band_a"], COL["strip_a"], COL["edge_a"], "(a)\nINPUT DATASETS", COL["band_a_edge"])
    band(ax, 33, 110, COL["band_b"], COL["strip_b"], COL["edge_b"], "(b) PENTAD-SCALE\nFD EVOLUTION MODULE")
    band(ax, 1, 31, COL["band_c"], COL["strip_c"], COL["edge_c"], "(c)\nVERIFICATION")

    # ---------------- (a) input datasets ----------------
    yA, hA = 114, 26
    a1 = box(ax, 13, yA, 54, hA, [("title", "S2S FORECASTS\n(Atmospheric & Land-Surface Forcing)"),
                                   ("text", "Standardized Pentad Anomalies"),
                                   ("chips", ["SM", "TP", "LHF", "VPD"]),
                                   ("text", "(ECMWF Control / ERA5-Land Reference)")])
    a2 = box(ax, 70, yA, 54, hA, [("title", "PENTAD-SPECIFIC\nCLIMATOLOGICAL THRESHOLDS"),
                                   ("text", "ERA5-Land Climatology (1986–2015)"),
                                   ("chips", ["TH_SM", "TH_TP", "TH_LHF", "TH_VPD"]),
                                   ("text", "Thresholds for each pentad (1–73)")])
    a3 = box(ax, 127, yA, 32, hA, [("title", "GW MEMORY PROXY\n(GLDAS-GRACE)"),
                                    ("chips", ["GW_SD", "GW_DR"]),
                                    ("text", "(Aurora-MLP Forecast)")])
    a4 = box(ax, 162, yA, 26, hA, [("title", "CROPLAND\n(MIRCA2000)"),
                                    ("text", "Annual Crops"),
                                    ("text", "Growing-Season\nMask")])

    # ---------------- (b) pentad-scale FD evolution module ----------------
    y1, h1 = 75, 32
    w1, g1 = 39.5, 5.0
    xs = [13 + i * (w1 + g1) for i in range(4)]
    b1 = box(ax, xs[0], y1, w1, h1, [("title", "1. FD INTENSIFICATION\n(FD-INT)"),
                                      ("text", "Fastest 1-pentad drying\nwithin 3 pentads"),
                                      ("form", r"FD-INT = max[(X$_t$ − X$_{t-1}$) × s / σ$_Δ$," + "\n" +
                                       "rolling max(3)] ≥ 0" + "\n" + r"σ$_Δ$ = (Q$_{84}$ − Q$_{16}$)/2"),   # original style
                                      ("text", r"Onset: s(X$_t$ − X$_{t-4}$) ≥ Q$_{90}$")])   # notation of Methods 3.2
    b2 = box(ax, xs[1], y1, w1, h1, [("title", "2. DROUGHT THRESHOLD\nEXCEEDANCE"),
                                      ("text", "Pentad-level detection"),
                                      ("form", "SM < TH_SM     TP < TH_TP\nLHF < TH_LHF   VPD > TH_VPD"),
                                      ("text", "Output: Binary mask (1/0)")])
    b3 = box(ax, xs[2], y1, w1, h1, [("title", "3. PERSISTENCE\n(3-PENTAD)"),
                                      ("text", "3-consecutive pentads\nmust satisfy threshold"),
                                      ("form", "Persistence = 1 if\nsum(mask, 3 pentads) ≥ 3\nelse 0"),
                                      ("text", "Output: Persistence mask (1/0)")])
    b4 = box(ax, xs[3], y1, w1, h1, [("title", "4. SEVERITY (SEV)"),
                                      ("text", "Mean magnitude of anomaly\nbeyond the threshold"),
                                      ("form", "SEV = mean(|X| · mask)\nover 3 pentads"),
                                      ("text", "Variables: SM | TP | LHF | VPD")])
    y2, h2 = 55, 16.5
    b6 = box(ax, 40, y2, 66, h2, [("title", "6. VARIABLE SPECIFIC FDII"),
                                   ("form", r"FDII$_v$ = FD-INT$_v$ × DRO-SEV$_v$  (if > 0, else 0)"),
                                   ("text", "Variables: SM | TP | LHF | VPD")])
    b5 = box(ax, 118, y2, 70, h2, [("title", "5. DROUGHT SEVERITY TERM (DRO-SEV)"),
                                    ("text", "Severity applied where drought persists"),
                                    ("form", "DRO-SEV = (1 + SEV) × Persistence"),
                                    ("text", "Variables: SM | TP | LHF | VPD")])
    y3, h3 = 35, 17
    b8 = box(ax, 13, y3, 47, h3, [("title", "8. FD FLAG"),
                                   ("text", "FD_FLAG = 1 if FDII_C > 0"),
                                   ("text", "(forecast, reference\nand benchmarks)")])
    b7 = box(ax, 66, y3, 64, h3, [("title", "7. COMBINED INDEX (FDII_C)"),
                                   ("form", r"FDII_C = Σ FDII$_v$ / 4  (if ACTIVE_COUNT ≥ 2)" + "\n" +
                                    r"ACTIVE_COUNT = number of FDII$_v$ > 0"),
                                   ("text", r"Sensitivity: FDII$_v$ → FDII$_v^{GW}$")])
    bg = box(ax, 136, y3, 52, h3, [("title", "GW SENSITIVITY (GW_MOD)"),
                                    ("form", r"GW_MOD = 1 + α[w·GW$_{SD}$ + (1−w)·GW$_{DR}$]"),
                                    ("text", r"FDII$_v^{GW}$ = FDII$_v$ × GW_MOD"),
                                    ("text", "Main index: α = 0 (no GW term)")], dashed=True)

    # ---------------- (c) forecast verification and application module ----------------
    yC, hC, gC = 3, 26, 5.0
    wC = [46, 36, 34, 44]
    xC = [13]
    for w in wC[:-1]:
        xC.append(xC[-1] + w + gC)
    c1 = box(ax, xC[0], yC, wC[0], hC, [("title", "FD FORECAST VERIFICATION\n(Fixed Lead, P1–P9)"),
                                         ("text", "S2S vs ERA5-Land (835 inits)"),
                                         ("form", "Benchmarks: Persistence,\nDamped & anomaly persistence,\nLogistic regression")])
    c2 = box(ax, xC[1], yC, wC[1], hC, [("title", "SKILL &\nSIGNIFICANCE"),
                                         ("text", "r,  Δr = r(S2S) − r(bench.)"),
                                         ("text", "Block bootstrap\n+ BH-FDR (q = 0.10)")])
    c3 = box(ax, xC[2], yC, wC[2], hC, [("title", "EVENT SKILL"),
                                         ("text", "POD | FAR | ETS | SEDI"),
                                         ("text", "BSS vs persistence\n& climatology")])
    c4 = box(ax, xC[3], yC, wC[3], hC, [("title", "EARLY WARNING\nBEYOND PERSISTENCE"),
                                         ("text", "Skill horizon (P1–P9)"),
                                         ("green", "Sources of skill (drop-one)\nCropland early warning\nGW sensitivity (Δr vs α = 0)")])

    # ---------------- arrows ----------------
    arrow(ax, [(a1["b"][0] - 10, yA), (a1["b"][0] - 10, y1 + h1)])                                  # S2S -> 1
    arrow(ax, [(a1["b"][0] + 14, yA), (a1["b"][0] + 14, 111), (b2["t"][0] - 6, 111), (b2["t"][0] - 6, y1 + h1)])
    arrow(ax, [(a2["b"][0], yA), (a2["b"][0], 111), (b2["t"][0] + 6, 111), (b2["t"][0] + 6, y1 + h1)])  # thresholds -> 2
    for u, v in ((b1, b2), (b2, b3), (b3, b4)):
        arrow(ax, [u["r"], v["l"]])
    arrow(ax, [(b3["b"][0], y1), (b3["b"][0], 73), (b5["t"][0] - 14, 73), (b5["t"][0] - 14, y2 + h2)])  # 3 -> 5
    arrow(ax, [(b4["b"][0], y1), (b4["b"][0], y2 + h2)])                                            # 4 -> 5
    arrow(ax, [(b1["b"][0], y1), (b1["b"][0], y2 + h2 / 2), b6["l"]])                              # 1 -> 6
    arrow(ax, [b5["l"], b6["r"]])                                                                   # 5 -> 6
    arrow(ax, [(b6["b"][0], y2), (b6["b"][0], 53.5), (b7["t"][0], 53.5), (b7["t"][0], y3 + h3)])    # 6 -> 7
    arrow(ax, [b7["l"], b8["r"]])                                                                   # 7 -> 8
    arrow(ax, [bg["l"], b7["r"]], dashed=True)                                                      # GW_MOD -> 7 (sensitivity)
    arrow(ax, [(b8["b"][0], y3), (b8["b"][0], 32), (c1["t"][0], 32), (c1["t"][0], yC + hC)])       # 8 -> (c)
    for u, v in ((c1, c2), (c2, c3), (c3, c4)):
        arrow(ax, [u["r"], v["l"]])
    gw_lane = 190.3                                # GW proxy -> GW_MOD (inner right-hand lane, dashed)
    arrow(ax, [a3["b"], (a3["b"][0], 111), (gw_lane, 111), (gw_lane, bg["r"][1]), bg["r"]], dashed=True)
    lane = 193.0                                   # cropland mask -> cropland early warning (outer right-hand lane)
    arrow(ax, [a4["r"], (lane, a4["r"][1]), (lane, yC + 5.5), (188, yC + 5.5)], dashed=True)

    os.makedirs(OUT_DIR, exist_ok=True)
    for ext in ("png", "pdf"):
        p = os.path.join(OUT_DIR, f"{OUT_NAME}.{ext}")
        fig.savefig(p, dpi=DPI)
        print(f"Saved {p}")


if __name__ == "__main__":
    main()
