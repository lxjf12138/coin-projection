"""Figure 3 (method): one step of coin projection on a small illustrative forest, from the key's cut to the receiver.

  (a) the prefix forest of the next strings v after "I need" with their probabilities p(v) (four trees, a three-level
      chain), the stop coins of key K with their stop probabilities q_v, and the cut they place (orange): the walk
      stops where the cut lies, so the survivors are prefix-free;
  (b) the coder input under K and under another key K', its expectation over keys (the model's law p), and SyncPool's
      coder input (the tree masses only); every tree keeps its mass under every key;
  (c) the sender: the message, drawn as a point of an interval coder, lands in the segment of a survivor, here ␣an;
      only ␣an is sent at this step, and later steps write "other ...";
  (d) the receiver: the only survivor of K that begins the unread text "␣another ..." is ␣an, although
      retokenization would read ␣another; the segment of ␣an gives back the message prefix it fixes.

Probabilities are illustrative; every number drawn is computed and checked below (survivor law, exactness).
Usage: .venv-fig/bin/python -I plots/fig3_flow.py [out.pdf] [preview.png]
"""
import itertools, math, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, PathPatch, Polygon, Rectangle
from matplotlib.path import Path

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "figures", "fig3_flow.pdf")
PNG = sys.argv[2] if len(sys.argv) > 2 else None

LIB = "/usr/share/fonts/truetype/liberation/"
for f in ["LiberationSans-Regular.ttf", "LiberationSans-Bold.ttf", "LiberationSans-Italic.ttf"]:
    font_manager.fontManager.addfont(LIB + f)
font_manager.fontManager.addfont("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
plt.rcParams.update({"font.family": ["Liberation Sans", "DejaVu Sans"], "pdf.fonttype": 42, "font.size": 7.5})

# ---------------- the illustrative step ----------------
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


def survivors(c):
    """Survivor law (eq. 2) for coin vector c (True = stop)."""
    out = {}
    for w in S:
        anc = [a for a in NODES if pfx(a, w)]
        if any(c[a] for a in anc) or (w in NODES and not c[w]):
            continue
        out[w] = M[w] * math.prod(M[a] / (M[a] - P[a]) for a in anc)
    return out


avg = dict.fromkeys(S, 0.0)
for bits in itertools.product([False, True], repeat=len(NODES)):
    c = dict(zip(NODES, bits))
    pr = math.prod(Q[v] if c[v] else 1 - Q[v] for v in NODES)
    sv = survivors(c)
    assert abs(sum(sv.values()) - 1) < 1e-12
    for w, x in sv.items():
        avg[w] += pr * x
assert all(abs(avg[w] - P[w]) < 1e-12 for w in S)          # Proposition 1(c): exact over keys
K = {" a": False, " an": True, " some": True}               # the key of the figure
K2 = {" a": True, " an": False, " some": False}             # another key
SK, SK2 = survivors(K), survivors(K2)
TREES = [" a", " some", " to", " help"]                     # roots, in the order drawn
for sv in (SK, SK2):                                        # Proposition 1(b): every tree keeps its mass
    for r in TREES:
        assert abs(sum(x for w, x in sv.items() if w == r or pfx(r, w)) - M[r]) < 1e-12
assert abs((1 - Q[" a"]) * Q[" an"] * SK[" an"] - P[" an"]) < 1e-12
H = lambda ps: -sum(x * math.log2(x) for x in ps if x > 0)
print("survivors K:", {w: round(x, 3) for w, x in SK.items()})
print("survivors K':", {w: round(x, 3) for w, x in SK2.items()})
print(f"H_root {H(M[r] for r in TREES):.3f}  H_stop {sum(M[v] * H([Q[v], 1 - Q[v]]) for v in NODES):.3f}  H {H(P.values()):.3f}")

# ---------------- style ----------------
plt.rcParams.update({"mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans",
                     "mathtext.it": "Liberation Sans:italic", "mathtext.bf": "Liberation Sans:bold",
                     "mathtext.default": "it"})
C_KEY, C_MSG, C_INK, C_GREY, C_FAINT = "#D55E00", "#009E73", "#1A1A1A", "#5E5E5E", "#9A9A9A"
F_MSG, F_PASS, F_GONE = "#C6E6DA", "#E2E6EC", "#FFFFFF"
F_SEG, F_SEG2, F_SYNC = "#C6E6DA", "#E3F2EC", "#DCE1E8"
E_EDGE, E_TREE, E_RULE = "#AEB6C0", "#CBD1D8", "#C9CED4"
W, HT = 6.3, 2.56
fig = plt.figure(figsize=(W, HT), dpi=300)             # measure text at print resolution
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, HT)
ax.axis("off")
R = fig.canvas.get_renderer()
FT, FS, FC, FN = 8.0, 7.5, 7.5, 7.0                         # titles, body, chips, numbers and small labels


def tw(s, size=FS, weight="normal", style="normal"):
    t = ax.text(0, 0, s, fontsize=size, fontweight=weight, fontstyle=style)
    w = t.get_window_extent(R).width / fig.dpi
    t.remove()
    return w


def txt(x, y, s, size=FS, color=C_INK, ha="left", weight="normal", style="normal", z=5, va="center", mask=None):
    bb = dict(fc=mask, ec="none", pad=0.6) if mask else None
    ax.text(x, y, s, fontsize=size, color=color, ha=ha, va=va, fontweight=weight, fontstyle=style, zorder=z, bbox=bb)


def title(x, y, s):
    txt(x, y, s, FT, weight="bold")


name = lambda v: v.replace(" ", "␣")
f2 = lambda x: f"{x:.2f}".lstrip("0") if x < 1 else f"{x:.2f}"
frac = lambda x: "1/2" if abs(x - .5) < 1e-9 else "1/3" if abs(x - 1 / 3) < 1e-9 else f2(x)
BH = 0.145                                                  # chip height
CHIP = {"msg": (F_MSG, "none", "-", C_INK), "pass": (F_PASS, "none", "-", C_INK),
        "sent": (C_MSG, "none", "-", "white"), "gone": (F_GONE, "#B0B0B0", (0, (2.0, 1.3)), C_FAINT)}


def chip(x, y, s, kind, size=FC):
    w = tw(s, size) + 0.09
    fc, ec, ls, col = CHIP[kind]
    ax.add_patch(FancyBboxPatch((x, y - BH / 2), w, BH, boxstyle="round,pad=0,rounding_size=0.025",
                                fc=fc, ec=ec, lw=0.7, ls=ls, zorder=3))
    txt(x + 0.045, y - 0.004, s, size, col, z=4, weight="bold" if kind == "sent" else "normal")
    return x + w


def curve(x1, y1, x2, y2, color=E_EDGE, lw=0.7, z=1):
    xm = (x1 + x2) / 2
    ax.add_patch(PathPatch(Path([(x1, y1), (xm, y1), (xm, y2), (x2, y2)], [Path.MOVETO] + [Path.CURVE4] * 3),
                           fc="none", ec=color, lw=lw, zorder=z))


def coin(x, y, stop, r=0.045):
    ax.add_patch(Circle((x, y), r, fc=C_KEY if stop else "white", ec=C_KEY, lw=0.9, zorder=6))


def arrowhead(x, y, dx, dy, color, size=0.06):
    """A filled triangle with its tip at (x, y), pointing along (dx, dy)."""
    n = math.hypot(dx, dy)
    ux, uy = dx / n, dy / n
    bx, by = x - ux * size, y - uy * size
    ax.add_patch(Polygon([(x, y), (bx - uy * size * 0.45, by + ux * size * 0.45),
                          (bx + uy * size * 0.45, by - ux * size * 0.45)], closed=True, fc=color, ec="none", zorder=6))


RULE = dict(color=E_RULE, lw=0.6, zorder=0, solid_capstyle="butt")
TOP = HT - 0.005
WA = 3.30                                                   # top row: (a) | (b)
XA0, XA1 = 0.0, WA
XB0, XB1 = WA + 0.16, W
YMID = 0.935                                                # the rule between the rows
YT1 = TOP - 0.085                                           # titles of the top row
YT2 = YMID - 0.115                                          # titles of the bottom row
ax.plot([XA1 + 0.08, XA1 + 0.08], [YMID + 0.07, TOP - 0.02], **RULE)
ax.plot([0.0, W], [YMID, YMID], **RULE)

# =============== (a)  the forest, the coins of key K and their cut ===============
title(XA0, YT1, "(a) The key cuts the forest")
yc = YT1 - 0.19
x = XA0
txt(x, yc, "“I need”", FS, style="italic")
x += tw("“I need”", FS, style="italic") + 0.05
txt(x, yc, r"→ model → next strings $v$ with probabilities $p(v)$", FS, C_GREY)

RS, TG = 0.20, 0.11
PAD = {" a": (0.11, 0.11), " some": (0.17, 0.17), " to": (0.17, 0.17), " help": (0.17, 0.17)}
rows = {}
y = yc - 0.17 - PAD[" a"][0]
rows[" all"], rows[" another"], rows[" answer"] = y, y - RS, y - 2 * RS
rows[" an"] = (rows[" another"] + rows[" answer"]) / 2
rows[" a"] = (rows[" all"] + rows[" an"]) / 2
rows[" some"] = rows[" something"] = rows[" to"] = rows[" help"] = rows[" answer"] - PAD[" a"][1] - TG - PAD[" some"][0]
KIND = {w: ("msg" if w in SK else "pass" if any(pfx(w, s) for s in SK) else "gone") for w in S}
ends, coins, starts = {}, {}, {}


def place(v, x0):
    """Draw string v at x0 with p(v); return where its outgoing edge starts."""
    starts[v] = x0
    e = chip(x0, rows[v], name(v), KIND[v])
    txt(e + 0.03, rows[v] - 0.004, f2(P[v]), FN, C_FAINT if KIND[v] == "gone" else C_GREY)
    ends[v] = e + 0.03 + tw(f2(P[v]), FN)
    return ends[v]


DX = 0.19                                                   # coin to child
IN = 0.07                                                   # tree box inset


def tree(r, x0):
    e = place(r, x0 + IN)
    if kids[r]:
        xc = e + 0.13
        coins[r] = xc
        ax.plot([e + 0.02, xc], [rows[r], rows[r]], color=E_EDGE, lw=0.7, zorder=2)
        for c_ in kids[r]:
            curve(xc, rows[r], xc + DX, rows[c_])
            e2 = place(c_, xc + DX)
            if kids[c_]:
                xc2 = e2 + 0.13
                coins[c_] = xc2
                ax.plot([e2 + 0.02, xc2], [rows[c_], rows[c_]], color=E_EDGE, lw=0.7, zorder=2)
                for g in kids[c_]:
                    curve(xc2, rows[c_], xc2 + DX, rows[g])
                    place(g, xc2 + DX)
    members = [w for w in S if w == r or pfx(r, w)]
    return max(ends[w] for w in members) + IN


BOX = {}
right = tree(" a", XA0)
BOX[" a"] = (XA0, right, rows[" all"], rows[" answer"])
x = XA0
for r in (" some", " to", " help"):
    right = tree(r, x)
    BOX[r] = (x, right + (0.06 if r != " some" else 0), rows[r], rows[r])
    x = BOX[r][1] + 0.065
assert x - 0.065 <= XA1 + 1e-9, f"forest row too wide: {x - 0.065:.3f}"
for r, (xa_, xb_, yt, yb) in BOX.items():                   # one outlined box per tree: the forest
    pt, pb = PAD[r]
    ax.add_patch(FancyBboxPatch((xa_, yb - pb), xb_ - xa_, yt - yb + pt + pb,
                                boxstyle="round,pad=0,rounding_size=0.03", fc="white", ec=E_TREE, lw=0.6, zorder=1))
for v, xc in coins.items():
    coin(xc, rows[v], K[v])
    txt(xc + 0.045, rows[v] + 0.10, "stop" if K[v] else "go", FN, C_KEY, ha="right")
    txt(xc + 0.045, rows[v] - 0.10, f"q = {frac(Q[v])}", FN, C_GREY, ha="right")

# the cut of K, tree by tree: just after every survivor (after the coin where a survivor stopped)
cut_x = {w: (coins[w] + 0.10) if w in coins else ends[w] + 0.055 for w in SK}
CUT = dict(color=C_KEY, lw=1.1, ls=(0, (3.0, 1.6)), zorder=5)
for r in TREES:
    xa_, xb_, yt, yb = BOX[r]
    xx = max(cut_x[w] for w in SK if w == r or pfx(r, w))
    assert xa_ + 0.05 < xx < xb_ - 0.06, f"cut of {r!r} too close to its box"
    ax.plot([xx, xx], [yt + PAD[r][0] - 0.035, yb - PAD[r][1] + 0.035], **CUT)

# legend, to the right of the tree of ␣a
LX = BOX[" a"][1] + 0.17
LS = 0.127
ly = rows[" all"] + PAD[" a"][0] - 0.05
coin(LX + 0.045, ly, True, 0.04)
txt(LX + 0.12, ly, "stop", FN, C_KEY)
coin(LX + 0.45, ly, False, 0.04)
txt(LX + 0.525, ly, "go", FN, C_KEY)
ax.plot([LX, LX + 0.17], [ly - LS, ly - LS], **CUT)
txt(LX + 0.22, ly - LS, r"cut of $K$", FN, C_KEY)
for i, (kind, lab) in enumerate((("msg", "survivor"), ("pass", "passed"), ("gone", "cut off"))):
    yy = ly - (2 + i) * LS
    fc, ec, ls, _ = CHIP[kind]
    ax.add_patch(FancyBboxPatch((LX, yy - 0.045), 0.17, 0.09, boxstyle="round,pad=0,rounding_size=0.02",
                                fc=fc, ec=ec, lw=0.7, ls=ls, zorder=3))
    txt(LX + 0.22, yy, lab, FN, C_GREY)
assert ly - 4 * LS - 0.045 >= rows[" answer"] - PAD[" a"][1] - 1e-9, "legend taller than the tree of ␣a"

# =============== (b)  the coder input: per key, over keys, SyncPool ===============
title(XB0, YT1, "(b) The coder’s input")
SX, SW, SH = XB0, XB1 - XB0 - 0.03, 0.135
LEX = [" a", " all", " an", " another", " answer", " some", " something", " to", " help"]
order_of = lambda sv: sorted(sv, key=LEX.index)
blabels = []                                                # labels in (b), kept clear of the tree borders


def strip(y, segs, fill, labels=True, size=FN, hl=None):
    """segs: list of (label, mass), each label inside its segment; hl: segment drawn in the survivor tone."""
    x, spans = SX, {}
    for lab, m in segs:
        w = m * SW
        ax.add_patch(Rectangle((x, y - SH / 2), w - 0.014, SH, fc=F_SEG if lab == hl and hl else fill,
                               ec="none", zorder=2))
        spans[lab] = (x, x + w - 0.014)
        if labels and lab:
            assert tw(lab, size) + 0.015 < w - 0.014, f"label {lab!r} does not fit its segment"
            txt(x + (w - 0.014) / 2, y - 0.004, lab, size, C_INK, ha="center")
        x += w
    return spans


def label2(y, s):
    blabels.append(ax.text(SX, y + 0.13, s, fontsize=FS, color=C_INK, ha="left", va="center", zorder=5))


sy = [YT1 - 0.34, YT1 - 0.685, YT1 - 1.03, YT1 - 1.44]
strip(sy[0], [(name(w), SK[w]) for w in order_of(SK)], F_SEG)
label2(sy[0], r"key $K$:  $\tilde{P}_c$")
strip(sy[1], [(name(w), SK2[w]) for w in order_of(SK2)], F_SEG)
label2(sy[1], r"key $K$′:  $\tilde{P}_{c\mathrm{′}}$")
sp = strip(sy[2], [(name(w), P[w]) for w in order_of(P)], F_SEG2, labels=False, hl=name(" an"))
label2(sy[2], r"over all keys:  $\mathbb{E}_c\,\tilde{P}_c = p$")
xa_an = sp[name(" an")][0]                                  # ␣an survives under 1/2 x 1/3 of the keys, then gets .30
blabels.append(ax.text(xa_an, sy[2] - 0.135, f"␣an:  1/2 × 1/3 × {f2(SK[' an'])} = {f2(P[' an'])}",
                       fontsize=FN, color=C_GREY, ha="left", va="center", zorder=5))
strip(sy[3], [("", M[r]) for r in TREES], F_SYNC, labels=False)
x = SX
for r in TREES:
    txt(x + M[r] * SW / 2, sy[3] - 0.004, f2(M[r]), FN, C_INK, ha="center")
    x += M[r] * SW
label2(sy[3], r"SyncPool:  tree masses $M(r)$")
fig.canvas.draw()
lab_ext = [(e.x0 / fig.dpi, e.x1 / fig.dpi, e.y0 / fig.dpi, e.y1 / fig.dpi)
           for e in (t_.get_window_extent(R) for t_ in blabels)]
x = SX
for r in TREES[:-1]:                                        # tree borders line up across all four strips,
    x += M[r] * SW                                          # broken where a label crosses them
    xb = x - 0.007
    lo, hi = sy[3] - SH / 2 - 0.02, sy[0] + SH / 2 + 0.02
    cuts = sorted((y0 - 0.025, y1 + 0.025) for x0, x1, y0, y1 in lab_ext if x0 - 0.03 < xb < x1 + 0.03)
    for y0, y1 in cuts + [(hi, hi)]:
        if y0 > lo:
            ax.plot([xb, xb], [lo, min(y0, hi)], color="#9AA3AE", lw=0.55, ls=(0, (1.2, 1.4)), zorder=1)
        lo = max(lo, y1)

# =============== (c) sender  -> text ->  (d) receiver ===============
GC = 0.36                                                   # gap between (c) and (d), holds the text arrow
WC = (W - GC) / 2
XC0, XC1 = 0.0, WC
XD0, XD1 = WC + GC, W
MW = WC - 0.03
LO = {w: sum(SK[u] for u in order_of(SK)[:i]) for i, w in enumerate(order_of(SK))}
MSG = 0.375                                                 # the message as a binary fraction 0.0110...
assert LO[" an"] <= MSG < LO[" an"] + SK[" an"]


def fixed_prefix(lo, hi):
    """Bits shared by every binary fraction in [lo, hi)."""
    out = ""
    a, b = lo, hi - 1e-12
    while int(a * 2) == int(b * 2):
        out += str(int(a * 2))
        a, b = a * 2 - int(a * 2), b * 2 - int(b * 2)
    return out


PREFIX = fixed_prefix(LO[" an"], LO[" an"] + SK[" an"])
assert MSG >= 0 and format(int(MSG * 16), "04b").startswith(PREFIX)


def mini(x0, y, hl):
    x = x0
    for w in order_of(SK):
        ww = SK[w] * MW
        on = w == hl
        ax.add_patch(Rectangle((x, y - 0.06), ww - 0.012, 0.12, fc=C_MSG if on else F_SEG, ec="none", zorder=2))
        lab = name(w)
        if on:
            txt(x + (ww - 0.012) / 2, y - 0.004, lab, FN, "white", ha="center", weight="bold")
        elif tw(lab, FN) + 0.04 < ww:
            txt(x + (ww - 0.012) / 2, y - 0.004, lab, FN, C_GREY, ha="center")
        x += ww


title(XC0, YT2, "(c) Sender")
y1 = YT2 - 0.19
txt(XC0, y1, "message", FS, C_GREY)
txt(XC0 + tw("message", FS) + 0.07, y1, "0 1 1 0 …", FS, C_MSG, weight="bold")
txt(XC1, y1, r"interval coder on $\tilde{P}_c$", FN, C_GREY, ha="right")
y2 = y1 - 0.19
mini(XC0, y2, " an")
xm = XC0 + MSG * MW
ax.add_patch(Polygon([(xm - 0.035, y2 + 0.12), (xm + 0.035, y2 + 0.12), (xm, y2 + 0.07)], closed=True,
                     fc=C_INK, ec="none", zorder=5))
y3 = y2 - 0.20
txt(XC0, y3, "text", FS, C_GREY)
x = XC0 + tw("text", FS) + 0.10
txt(x, y3, "“I need", FS, C_INK, style="italic")
x_hist = x + tw("“I need", FS, style="italic") / 2
x += tw("“I need", FS, style="italic") + 0.10
x0_tok = x
x = chip(x, y3, "␣an", "sent")
x_tok = (x0_tok + x) / 2
x_later = x + 0.15
txt(x_later, y3, "other …”", FS, C_FAINT, style="italic")
x_later += tw("other …”", FS, style="italic") / 2
y4 = y3 - 0.14
txt(x_hist, y4, "history", FN, C_GREY, ha="center")
txt(x_tok, y4, "this step", FN, C_MSG, ha="center")
txt(x_later, y4, "later steps", FN, C_FAINT, ha="center")

# the text travels from (c) to (d)
ya = y2
ax.plot([XC1 + 0.07, XD0 - 0.09], [ya, ya], color=C_GREY, lw=0.9, zorder=6)
arrowhead(XD0 - 0.05, ya, 1, 0, C_GREY, 0.06)
txt((XC1 + XD0) / 2 - 0.01, ya + 0.09, "text", FN, C_GREY, ha="center")

title(XD0, YT2, "(d) Receiver")
txt(XD0, y1, "unread text", FS, C_GREY)
txt(XD0 + tw("unread text", FS) + 0.06, y1, "“␣another …”", FS, style="italic")
yb = y1 - 0.19
lab = r"begins with only one survivor of $K$:"
txt(XD0, yb, lab, FS, C_GREY)
xe_ = chip(XD0 + tw(lab, FS) + 0.06, yb, "␣an", "msg")
txt(xe_ + 0.06, yb, "not ␣another", FN, C_GREY)
assert xe_ + 0.06 + tw("not ␣another", FN) <= XD1 - 0.02, "receiver line too wide"
yc2 = yb - 0.20
mini(XD0, yc2, " an")
yd = yc2 - 0.17
lab = "the segment of ␣an gives the message prefix"
txt(XD0, yd, lab, FS, C_GREY)
txt(XD0 + tw(lab, FS) + 0.06, yd, PREFIX, FS, C_MSG, weight="bold")
print("panel (a) forest row ends at", round(max(b[1] for b in BOX.values()), 3), "of", WA,
      "| legend at", round(LX, 3), "| bottom row lowest y", round(min(y4, yd) - 0.07, 3))

fig.canvas.draw()
for t_ in fig.findobj(matplotlib.text.Text):                # no label may be clipped by the canvas
    if t_.get_visible() and t_.get_text().strip():
        e_ = t_.get_window_extent(R)
        assert e_.x0 >= -0.5 and e_.x1 <= fig.bbox.x1 + 0.5 and e_.y0 >= -0.5 and e_.y1 <= fig.bbox.y1 + 0.5, \
            f"label off the canvas: {t_.get_text()!r}"
fig.savefig(OUT)
if PNG:
    fig.savefig(PNG, dpi=300)
print("wrote", OUT)
