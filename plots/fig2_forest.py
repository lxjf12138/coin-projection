"""Figure 2 (column width): the prefix forest of the running example and why reading ahead does not help.

  (a) the forest after "I need" (the illustrative step of Figure 3, same probabilities): the walk picks a tree
      (blue), stops or goes at each node it reaches (orange marker, filled by its stop probability q_v, with the
      mass M(v) above and q_v below), and picks a child (green);
  (b) the construction behind Theorem 1: the sender's call on its history (solid) gives the law of the next token,
      under which the key allows both ␣an and ␣another; how the model continues either (dashed) is never queried,
      and a model that agrees on the solid part can continue ␣an with o, t, h, e, r and both into the same bytes.

Symbols follow Figure 3: neutral strings are outlined white chips (Figure 3 fills survivors green and passed strings
grey, which need a key), dashed outlines are strings a model may choose, and orange belongs to the stop decisions.
Probabilities are illustrative; M, q and the entropy split are computed and checked below, as are the layout rules
(no label touches another label, a chip or an edge; nothing leaves the canvas).
Usage: .venv-fig/bin/python -I plots/fig2_forest.py [out.pdf] [preview.png]
"""
import math, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Circle, FancyBboxPatch, PathPatch, Wedge
from matplotlib.path import Path
from matplotlib.transforms import Bbox

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "figures", "fig2_forest.pdf")
PNG = sys.argv[2] if len(sys.argv) > 2 else None

LIB = "/usr/share/fonts/truetype/liberation/"
for f in ["LiberationSans-Regular.ttf", "LiberationSans-Bold.ttf", "LiberationSans-Italic.ttf"]:
    font_manager.fontManager.addfont(LIB + f)
font_manager.fontManager.addfont("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
plt.rcParams.update({"font.family": ["Liberation Sans", "DejaVu Sans"], "pdf.fonttype": 42, "font.size": 7.5,
                     "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans",
                     "mathtext.it": "Liberation Sans:italic", "mathtext.bf": "Liberation Sans:bold",
                     "mathtext.default": "it"})

# ---------------- the illustrative step (as in Figure 3) ----------------
P = {" to": .30, " help": .10, " some": .10, " something": .10,
     " a": .20, " all": .05, " an": .05, " another": .06, " answer": .04}
assert abs(sum(P.values()) - 1) < 1e-12
S = list(P)
pfx = lambda v, w: v != w and w.startswith(v)
parent = {w: max((v for v in S if pfx(v, w)), key=len, default=None) for w in S}
kids = {v: [w for w in S if parent[w] == v] for v in S}
M = {v: P[v] + sum(P[w] for w in S if pfx(v, w)) for v in S}
NODES = [v for v in S if kids[v]]
Q = {v: P[v] / M[v] for v in NODES}
ROOTS = [v for v in S if parent[v] is None]
h2 = lambda q: -q * math.log2(q) - (1 - q) * math.log2(1 - q)
H = lambda ps: -sum(x * math.log2(x) for x in ps if x > 0)
H_stop = sum(M[v] * h2(Q[v]) for v in NODES)
H_root = H(M[r] for r in ROOTS)
H_str = H(P.values())
H_branch = sum((M[v] - P[v]) * H([M[c] / (M[v] - P[v]) for c in kids[v]]) for v in NODES)
assert abs(H_root + H_branch + H_stop - H_str) < 1e-12                      # Lemma 1
assert abs(M[" a"] - .40) < 1e-12 and abs(Q[" a"] - .5) < 1e-12           # the numbers quoted in Section 3
assert round(H_stop, 2) == 0.74 and round(H_str, 2) == 2.84
print(f"H_root {H_root:.3f}  H_branch {H_branch:.3f}  H_stop {H_stop:.3f}  H_str {H_str:.3f}")

# ---------------- style ----------------
C_ROOT, C_BRANCH, C_STOP = "#0072B2", "#009E73", "#D55E00"                  # as in Figures 3 and 4
C_INK, C_GREY, C_FAINT = "#1A1A1A", "#5E5E5E", "#9A9A9A"
E_CHIP, E_RULE, E_LINK = "#B4BCC6", "#C9CED4", "#A8A8A8"
W, HT = 3.03, 1.92
fig = plt.figure(figsize=(W, HT), dpi=300)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, HT)
ax.axis("off")
R = fig.canvas.get_renderer()
FT, FS, FN = 8.0, 7.3, 7.0
BH = 0.135
DASH = (0, (2.2, 1.4))
labels, solids, paths = [], [], []           # text to check; chips and markers (boxes); edges (sampled curves)


def tw(s, size=FS, weight="normal", style="normal"):
    t = ax.text(0, 0, s, fontsize=size, fontweight=weight, fontstyle=style)
    w = t.get_window_extent(R).width / fig.dpi
    t.remove()
    return w


def txt(x, y, s, size=FS, color=C_INK, ha="left", weight="normal", style="normal", z=5, check=True):
    t = ax.text(x, y, s, fontsize=size, color=color, ha=ha, va="center", fontweight=weight, fontstyle=style,
                zorder=z)
    if check:
        labels.append((s, t))
    return t


def chip(x, y, s, dashed=False, size=FS, col=C_INK):
    """A string: outlined white chip (dashed: a token that a model may choose but nobody queried)."""
    w = tw(s, size) + 0.08
    ax.add_patch(FancyBboxPatch((x, y - BH / 2), w, BH, boxstyle="round,pad=0,rounding_size=0.022",
                                fc="white", ec=C_GREY if dashed else E_CHIP, lw=0.7, ls=DASH if dashed else "-",
                                zorder=3))
    txt(x + 0.04, y - 0.004, s, size, col, z=4, check=False)
    solids.append((s, (x, y - BH / 2, x + w, y + BH / 2)))
    return x + w


def curve(x1, y1, x2, y2, color, lw=1.0, ls="-", z=1):
    xm = (x1 + x2) / 2
    pts = [(x1, y1), (xm, y1), (xm, y2), (x2, y2)]
    pp = Path(pts, [Path.MOVETO] + [Path.CURVE4] * 3)
    ax.add_patch(PathPatch(pp, fc="none", ec=color, lw=lw, ls=ls, zorder=z, capstyle="round"))
    paths.append(pp)


def line(xs, ys, color, lw=0.7, ls="-", z=1):
    ax.plot(xs, ys, color=color, lw=lw, ls=ls, zorder=z, solid_capstyle="butt")
    paths.append(Path(list(zip(xs, ys))))


def marker(x, y, q, r=0.040):
    """Stop decision: an orange disc filled by its stop probability q (Figure 3: filled = stop, open = go)."""
    ax.add_patch(Circle((x, y), r, fc="white", ec="none", zorder=6))
    if q > 0:
        ax.add_patch(Wedge((x, y), r, 90, 90 + 360 * q, fc=C_STOP, ec="none", zorder=7))
    ax.add_patch(Circle((x, y), r, fc="none", ec=C_STOP, lw=0.6, zorder=8))
    solids.append(("marker", (x - r, y - r, x + r, y + r)))


name = lambda v: v.replace(" ", "␣")
f2 = lambda x: f"{x:.2f}".lstrip("0")
frac = lambda x: "1/2" if abs(x - .5) < 1e-9 else "1/3" if abs(x - 1 / 3) < 1e-9 else f2(x)

# =============== (a) the forest ===============
YT = HT - 0.075
txt(0.0, YT, "(a) Drawing a token walks down the forest", FT, weight="bold")
RS = 0.160
y_top = YT - 0.18
rows = {" all": y_top, " another": y_top - RS, " answer": y_top - 2 * RS}
rows[" an"] = (rows[" another"] + rows[" answer"]) / 2
rows[" a"] = (rows[" all"] + rows[" an"]) / 2
rows[" some"] = rows[" something"] = rows[" answer"] - RS * 1.10
rows[" to"] = rows[" some"] - 0.225
rows[" help"] = rows[" to"] - RS
ROOT_LAB = "“I need”"
X_START = tw(ROOT_LAB, FN, style="italic") + 0.08
X_ROOT, DX, LAB = X_START + 0.27, 0.20, 0.115           # root fan width, marker-to-child run, label offset
y_start = (rows[" a"] + rows[" help"]) / 2
txt(X_START - 0.05, y_start, ROOT_LAB, FN, C_GREY, ha="right", style="italic")
ax.add_patch(Circle((X_START, y_start), 0.024, fc=C_INK, ec="none", zorder=4))
ends, marks = {}, {}


def place(v, x0):
    e = chip(x0, rows[v], name(v))
    txt(e + 0.03, rows[v] - 0.004, f2(P[v]), FN, C_GREY)
    ends[v] = e + 0.03 + tw(f2(P[v]), FN)
    return ends[v]


def grow(v, x0):
    e = place(v, x0)
    if kids[v]:
        xr = e + 0.13
        marks[v] = xr
        line([e + 0.02, xr - 0.040], [rows[v], rows[v]], E_LINK)
        marker(xr, rows[v], Q[v])
        for c in kids[v]:
            curve(xr + 0.040, rows[v], xr + DX - 0.02, rows[c], C_BRANCH)
            grow(c, xr + DX)


for r in ROOTS:
    curve(X_START + 0.02, y_start, X_ROOT - 0.025, rows[r], C_ROOT)
for r in [" a", " some", " to", " help"]:
    grow(r, X_ROOT)
for v, xr in marks.items():                    # M above and q below each stop decision, clear of the edges to the right
    txt(xr + 0.03, rows[v] + LAB, f"M = {f2(M[v])}", FN, C_GREY, ha="right")
    txt(xr + 0.03, rows[v] - LAB, f"q = {frac(Q[v])}", FN, C_GREY, ha="right")
assert max(ends.values()) <= W - 0.02, f"forest too wide: {max(ends.values()):.3f}"

# legend, in the free corner right of ␣to and ␣help
LEG = [("root", "which tree"), ("stop", "stop or go"), ("branch", "which child")]
LT = 0.23                                                                     # symbol column
LX = W - 0.02 - LT - max(tw(s, FN) for _, s in LEG)
LS = 0.125
ly0 = rows[" to"] + 0.045
for i, (kind, s) in enumerate(LEG):
    y = ly0 - i * LS
    if kind == "stop":
        marker(LX + 0.09, y, 0.5, 0.036)
    else:
        line([LX, LX + 0.18], [y, y], C_ROOT if kind == "root" else C_BRANCH, lw=1.0, z=2)
    txt(LX + LT, y, s, FN, C_INK)
assert LX >= max(ends[" to"], ends[" help"]) + 0.3, "legend too close to the trees of ␣to and ␣help"

# =============== (b) the construction behind Theorem 1 ===============
YRULE = rows[" help"] - 0.115
line([0.0, W], [YRULE, YRULE], E_RULE, lw=0.6, z=0)
YB = YRULE - 0.105
txt(0.0, YB, "(b) Reading on does not help", FT, weight="bold")
ya, yb = YB - 0.175, YB - 0.345
ym = (ya + yb) / 2
e0 = tw(ROOT_LAB, FN, style="italic")
txt(0.0, ym, ROOT_LAB, FN, C_GREY, style="italic")
x1 = e0 + 0.22
curve(e0 + 0.04, ym, x1 - 0.015, ya, C_INK, lw=0.9)
curve(e0 + 0.04, ym, x1 - 0.015, yb, C_INK, lw=0.9)
ea = chip(x1, ya, "␣an")
GAP = 0.035
xa = ea + 0.07
line([ea + 0.005, xa - 0.005], [ya, ya], C_GREY, ls=DASH)
for ch in "other":                                                            # single-byte tokens chosen by the model
    xa = chip(xa, ya, ch, dashed=True, size=FN) + GAP
eb = chip(x1, yb, "␣another")
xe = max(xa - GAP + 0.07, eb + 0.07)
line([eb + 0.005, xe - 0.005], [yb, yb], C_GREY, ls=DASH)
line([xa - GAP + 0.005, xe - 0.005], [ya, ya], C_GREY, ls=DASH)
for y in (ya, yb):                                                            # the same bytes from here on
    xend = chip(xe, y, "␣…", dashed=True, size=FN)
xs = xend + 0.07
line([xs, xs + 0.03, xs + 0.03, xs], [ya + 0.05, ya + 0.05, yb - 0.05, yb - 0.05], C_GREY, z=2)
txt(xs + 0.07, ym + 0.055, "same", FN, C_GREY)
txt(xs + 0.07, ym - 0.055, "text", FN, C_GREY)
assert xs + 0.07 + tw("same", FN) <= W - 0.02, f"panel (b) too wide: {xs + 0.07 + tw('same', FN):.3f}"
yl = yb - 0.155
line([0.0, 0.18], [yl, yl], C_INK, lw=0.9)
txt(0.23, yl, "queried", FN, C_GREY)
xl = 0.23 + tw("queried", FN) + 0.20
line([xl, xl + 0.18], [yl, yl], C_GREY, ls=DASH)
txt(xl + 0.23, yl, "never queried; a model may choose it", FN, C_GREY)
assert xl + 0.23 + tw("never queried; a model may choose it", FN) <= W - 0.02, "legend (b) too wide"
print("lowest text at", round(yl - 0.046, 3), "| legend x", round(LX, 3), "| forest right", round(max(ends.values()), 3))
assert yl - 0.046 >= 0.01, "figure too short"

# ---------------- layout checks ----------------
fig.canvas.draw()
inch = lambda e: Bbox.from_extents(e.x0 / fig.dpi, e.y0 / fig.dpi, e.x1 / fig.dpi, e.y1 / fig.dpi)
ext = [(s, inch(t.get_window_extent(R))) for s, t in labels]
TOL = 0.004
for i in range(len(ext)):                                                    # no two labels may overlap
    for j in range(i + 1, len(ext)):
        a, b = ext[i][1], ext[j][1]
        if a.x0 < b.x1 - TOL and b.x0 < a.x1 - TOL and a.y0 < b.y1 - TOL and b.y0 < a.y1 - TOL:
            raise AssertionError(f"labels overlap: {ext[i][0]!r} / {ext[j][0]!r}")
for s, a in ext:                                                             # nor touch a chip, a marker or an edge
    for s2, (x0, y0, x1_, y1_) in solids:
        assert not (a.x0 < x1_ - TOL and x0 < a.x1 - TOL and a.y0 < y1_ - TOL and y0 < a.y1 - TOL), \
            f"label {s!r} overlaps {s2!r}"
    for pp in paths:
        for (px, py) in pp.interpolated(60).vertices:
            assert not (a.x0 - 0.01 < px < a.x1 + 0.01 and a.y0 + TOL < py < a.y1 - TOL), \
                f"edge crosses label {s!r} at ({px:.3f}, {py:.3f})"
for t_ in fig.findobj(matplotlib.text.Text):
    if t_.get_visible() and t_.get_text().strip():
        e_ = t_.get_window_extent(R)
        assert e_.x0 >= -0.5 and e_.x1 <= fig.bbox.x1 + 0.5 and e_.y0 >= -0.5 and e_.y1 <= fig.bbox.y1 + 0.5, \
            f"label off the canvas: {t_.get_text()!r}"
fig.savefig(OUT)
if PNG:
    fig.savefig(PNG, dpi=300)
print("wrote", OUT)
