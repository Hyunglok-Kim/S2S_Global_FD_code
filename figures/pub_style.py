# =============================================================================
# pub_style.py — one panel-title / panel-letter convention for all manuscript figures
# =============================================================================
# harmonize(fig) is called just before saving (Fig0*, and FigS* through the
# generated F.save override). It
#  * makes every axes title bold, TITLE_SIZE pt (centre / left / right titles);
#  * moves a leading "(a) " out of a title into a separate panel letter;
#  * draws every panel letter "(x)" bold, LETTER_SIZE pt, at the top-left of its panel:
#    left edge = leftmost of the axes and its y-axis decorations, top = top of the title
#    (letters of panels without a title, e.g. map panels, keep their position).
# =============================================================================
import re

# =========================================================
# CONFIG
# =========================================================
TITLE_SIZE = 7.5
LETTER_SIZE = 8.0
TITLE_WEIGHT = LETTER_WEIGHT = "bold"
LETTER_GAP_PT = 3.0          # minimum gap between the letter and the start of a left-reaching title
LETTER_RE = re.compile(r"^\(([a-z])\)$")
PREFIX_RE = re.compile(r"^\(([a-z])\)\s+(.*)$", re.S)


def _titles(ax):
    return [t for t in (ax.title, ax._left_title, ax._right_title) if t.get_text()]


def harmonize(fig, title_size=None, letter_size=None):
    """title_size / letter_size override TITLE_SIZE / LETTER_SIZE for one figure."""
    ts_ = title_size or TITLE_SIZE
    ls_ = letter_size or LETTER_SIZE
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    pt = fig.dpi / 72.0
    for ax in list(fig.axes):
        letters = [t for t in ax.texts if LETTER_RE.match(t.get_text().strip())]
        titles = _titles(ax)
        for t in titles:                                   # "(a) Title" -> letter + "Title"
            m = PREFIX_RE.match(t.get_text())
            if m:
                t.set_text(m.group(2))
                letters.append(ax.text(0, 0, f"({m.group(1)})"))
            t.set_fontsize(ts_); t.set_fontweight(TITLE_WEIGHT)
        if not letters:
            continue
        for lt in letters:
            lt.set_fontsize(ls_); lt.set_fontweight(LETTER_WEIGHT)
        if not titles:                                     # untitled panel: keep position
            continue
        fig.canvas.draw()
        box = ax.get_window_extent(r)
        x0 = box.x0
        lb = letters[0].get_window_extent(r)
        lw, lh = lb.width, lb.height
        tb = [t.get_window_extent(r) for t in titles]
        top = max(b.y1 for b in tb)
        try:
            yb = ax.yaxis.get_tightbbox(r)
            if yb is not None and yb.width > 0 and ax.yaxis.get_visible():
                x0 = min(x0, yb.x0)
                top = max(top, yb.y1 + lh + 1.0 * pt)     # letter must clear tick / axis labels
        except Exception:
            pass
        tx0 = min(b.x0 for b in tb)
        x0 = min(x0, tx0 - lw - LETTER_GAP_PT * pt)
        (xf, yf) = inv.transform((x0, top)); xf = max(xf, 0.002)
        for lt in letters:
            lt.remove()
            fig.text(xf, yf, lt.get_text(), ha="left", va="top", fontsize=ls_, fontweight=LETTER_WEIGHT)
    return fig
