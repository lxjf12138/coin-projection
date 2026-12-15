"""Data figures of the coin paper in matplotlib (TrueType fonts only):
Figure 2 (entropy decomposition per top-k, with a key that marks the three decisions on part of the
illustrative forest of Figure 3) and Figure 4 (predicted vs measured gain).

Both read the files that make_figs.py writes into results/tables/, so run make_figs.py first:
  .venv/bin/python -I plots/make_figs.py
  .venv-fig/bin/python -I plots/fig_plots.py [preview_dir]
Outputs: figures/fig2_decomp.pdf, figures/fig4_predict.pdf (and PNG previews if preview_dir is given).
COIN_GEN / COIN_FIG override the input and output directories (the smoke fixture renders into /tmp).
Palette validated with dataviz/scripts/validate_palette.js (--mode light --pairs all).
"""
import csv, math, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import FixedLocator, NullFormatter

HERE = os.path.dirname(os.path.abspath(__file__))
GEN = os.environ.get("COIN_GEN", os.path.join(HERE, "..", "results", "tables"))
FIG = os.environ.get("COIN_FIG", os.path.join(HERE, "..", "figures"))
PREVIEW = sys.argv[1] if len(sys.argv) > 1 else None

LIB = "/usr/share/fonts/truetype/liberation/"
for f in ["LiberationSans-Regular.ttf", "LiberationSans-Bold.ttf", "LiberationSans-Italic.ttf"]:
    font_manager.fontManager.addfont(LIB + f)
plt.rcParams.update({
    "font.family": "Liberation Sans", "pdf.fonttype": 42, "font.size": 7.5,
    "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans", "mathtext.it": "Liberation Sans:italic",
    "mathtext.bf": "Liberation Sans:bold", "mathtext.cal": "Liberation Sans:italic", "mathtext.default": "it",
    "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "xtick.major.size": 2.0, "ytick.major.size": 2.0, "xtick.minor.size": 1.2, "ytick.minor.size": 1.2,
    "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
    "axes.edgecolor": "#555555", "xtick.color": "#555555", "ytick.color": "#555555",
    "xtick.labelcolor": "#1A1A1A", "ytick.labelcolor": "#1A1A1A",
    "legend.frameon": False, "legend.handlelength": 1.1, "legend.handleheight": 0.8,
})
MODELS = [
    ("llama", "EN", "Llama-3.1-8B", "Llama-3.1"),
    ("qwen", "ZH", "Qwen3-8B-Base", "Qwen3-8B"),
    ("llmjp", "JA", "llm-jp-3-7.2b", "llm-jp-3"),
]
C_ROOT, C_BRANCH, C_STOP = "#0072B2", "#009E73", "#D55E00"
# Validated 3-language categorical palette (ALL CHECKS PASS on light surface, CVD deutan >= 10.7, tritan >= 8.4)
C_LANG = {"EN": "#0072B2", "ZH": "#B5651D", "JA": "#9E3D76"}
MARK = {"EN": "o", "ZH": "s", "JA": "^"}
INK, MUTED = "#1A1A1A", "#5A5A5A"
H = lambda s: rf"$H_{{\mathrm{{{s}}}}}$"


def table(name):
    with open(os.path.join(GEN, name)) as fh:
        return list(csv.DictReader(fh, delimiter=" "))


def save(fig, name):
    fig.set_dpi(300)                                      # measure at print resolution (100-dpi hinting overestimates)
    fig.canvas.draw()
    box = fig.bbox
    for t_ in fig.findobj(matplotlib.text.Text):          # no label may be clipped by the canvas
        if t_.get_visible() and t_.get_text().strip():
            e_ = t_.get_window_extent()
            assert e_.x0 >= box.x0 - 0.5 and e_.x1 <= box.x1 + 0.5 and e_.y0 >= box.y0 - 0.5 and e_.y1 <= box.y1 + 0.5, \
                f"{name}: label off the canvas: {t_.get_text()!r}"
    fig.savefig(os.path.join(FIG, name + ".pdf"))
    if PREVIEW:
        fig.savefig(os.path.join(PREVIEW, name + ".png"), dpi=300)
    plt.close(fig)
    print("wrote", name)


# ---------------- Figure 3 of the paper (file fig2_decomp): decomposition of H_str per top-k ----------------
# Top: three panels of stacked bars (one per model). Bottom: a one-row key of the three terms.
FW, FH = 6.3, 1.45
KEY_H = 0.22                                    # height of the key strip, in inches
fig = plt.figure(figsize=(FW, FH), dpi=300)       # measure text at print resolution
L, R, GAP = 0.058, 0.992, 0.032
B, T = (KEY_H + 0.33) / FH, 1 - 0.205 / FH
w = (R - L - 2 * GAP) / 3
# gutter right of the Full bar, in bar slots, just wide enough for the widest budget label
_r = fig.canvas.get_renderer()
_lw = []
for tag, *_ in MODELS:
    _d = table(f"decomp_{tag}.dat")[-1]
    for s_, wt in ((f"SyncPool {100 * float(_d['root']):.0f}%", "normal"),
                   (f"coin {100 * (float(_d['root']) + float(_d['branch'])):.0f}%", "bold")):
        t_ = fig.text(0, 0, s_, fontsize=7.0, fontweight=wt)
        _lw.append(t_.get_window_extent(_r).width / fig.dpi)
        t_.remove()
WP = w * FW                                      # panel width, inches
_slot = (WP - max(_lw) - 0.02) / (6 - 1 + 0.33 + 0.10 + 0.54)
GUT = WP / _slot - (6 - 0.13)
gutter = []
for i, (tag, lang, name, _) in enumerate(MODELS):
    rows = table(f"decomp_{tag}.dat")
    ax = fig.add_axes([L + i * (w + GAP), B, w, T - B])
    x = list(range(len(rows)))
    root = [float(r["root"]) for r in rows]
    branch = [float(r["branch"]) for r in rows]
    stop = [float(r["stop"]) for r in rows]
    coin = [a + b for a, b in zip(root, branch)]
    kw = dict(width=0.66, edgecolor="white", linewidth=0.55, zorder=3)
    ax.bar(x, root, color=C_ROOT, **kw)
    ax.bar(x, branch, bottom=root, color=C_BRANCH, **kw)
    ax.bar(x, stop, bottom=coin, color=C_STOP, **kw)
    # Budgets read off the Full-vocabulary bar: everything below a tick is what that design hands the coder
    rf, cf = root[-1], coin[-1]
    x0, x1 = x[-1] + 0.33, x[-1] + 0.33 + GUT - 0.22
    for y in (rf, cf):
        ax.plot([x0, x1], [y, y], color="#6E6E6E", lw=0.5, zorder=4, solid_capstyle="butt", clip_on=False)
    lab = dict(ha="left", fontsize=7.0, color=INK, zorder=5, clip_on=False)
    gutter.append((i, ax.text(x0 + 0.10, rf - 0.022, f"SyncPool {100 * rf:.0f}%", va="top", **lab)))
    gutter.append((i, ax.text(x0 + 0.10, cf - 0.022, f"coin {100 * cf:.0f}%", va="top", fontweight="bold", **lab)))
    gutter.append((i, ax.text(x0 + 0.10, cf + 0.012, f"stop {100 * (1 - cf):.0f}%", va="bottom", **lab)))
    ax.set_xticks(x, [r["k"] for r in rows])
    ax.set_xlim(-0.54, len(rows) - 0.67 + GUT)
    ax.set_ylim(0, 1)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_yticklabels(["0", "25", "50", "75", "100"] if i == 0 else [])
    ax.tick_params(axis="x", length=0, pad=2.2)
    ax.tick_params(axis="y", pad=1.5)
    ax.hlines([0.25, 0.5, 0.75, 1.0], -0.54, x[-1] + 0.33, color="#EAEAEA", lw=0.4, zorder=0)
    for s_ in ["top", "right"]:
        ax.spines[s_].set_visible(False)
    ax.spines["bottom"].set_bounds(-0.54, x[-1] + 0.33)
    ax.set_title(f"{lang}  ·  {name}", fontsize=7.6, fontweight="bold", pad=4.0, color=INK)
    if i == 1:
        ax.set_xlabel("top-$k$ vocabulary truncation", labelpad=1.8, color=INK, x=(x[-1] + 0.87) / 2 / (len(rows) - 0.13 + GUT))
    if i == 0:
        ax.set_ylabel(f"share of {H('str')} (%)", labelpad=2.0, color=INK)

# ---- the key: one row, each term in the colour of its bars (the forest itself is drawn in Figure 2 of the paper) ----
from matplotlib.patches import Rectangle
kx = fig.add_axes([0, 0, 1, KEY_H / FH])
kx.set_xlim(0, FW)
kx.set_ylim(0, KEY_H)
kx.axis("off")
KF = 7.5
ENT = [(C_ROOT, f"Root {H('root')}: which tree"),
       (C_BRANCH, f"Branch {H('branch')}: which child"),
       (C_STOP, f"Stop {H('stop')}: stop or go")]
widths = []
for _, a_ in ENT:
    t_ = kx.text(0, 0, a_, fontsize=KF)
    widths.append(t_.get_window_extent(fig.canvas.get_renderer()).width / fig.dpi)
    t_.remove()
SW, SG, EG = 0.11, 0.06, 0.20                     # swatch width, swatch-label gap, gap between entries (inches)
total = sum(SW + SG + w_ for w_ in widths) + EG * (len(ENT) - 1)
assert total <= FW - 0.06, f"key too wide: {total:.2f} in"
x_ = (FW - total) / 2
y_ = KEY_H / 2
for (c_, a_), w_ in zip(ENT, widths):
    kx.add_patch(Rectangle((x_, y_ - 0.045), SW, 0.09, fc=c_, ec="none", zorder=3))
    kx.text(x_ + SW + SG, y_, a_, fontsize=KF, color=INK, va="center", ha="left", zorder=5)
    x_ += SW + SG + w_ + EG

fig.canvas.draw()
for i, t_ in gutter:                              # budget labels stay clear of the next panel and of the edge
    right = t_.get_window_extent(_r).x1 / fig.dpi
    limit = (L + (i + 1) * (w + GAP)) * FW - 0.15 if i < 2 else FW - 0.04
    assert right <= limit, f"budget label {t_.get_text()!r} ends at {right:.3f} in, limit {limit:.3f}"
print(f"fig2_decomp: gutter {GUT:.2f} slots, slot {_slot:.3f} in")
save(fig, "fig2_decomp")


# ---------------- Figure 4: predicted vs measured gain ----------------
# Hollow markers per model and k, filled at the full vocabulary; the crowded 1.0-1.35x corner is repeated,
# enlarged, in an inset below the band (the region no point can reach, since every point lies inside the band).
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle as _Rect
fig = plt.figure(figsize=(3.03, 1.72))
ax = fig.add_axes([0.145, 0.210, 0.835, 0.765])


def finite_rows(tag):
    """Gain points with a finite estimate and interval; a dropped point is reported, never drawn silently."""
    out = []
    for r in table(f"predict_{tag}.dat"):
        vals = [float(r[a]) for a in ("pred", "meas", "eminus", "eplus")]
        if all(math.isfinite(v) for v in vals):
            out.append(r)
        else:
            print(f"[warn] fig4: {tag} k={r['k']} not finite ({vals}); point omitted")
    return out


_all = [finite_rows(t) for t, *_ in MODELS]
_v = [float(r[a]) for rows in _all for r in rows for a in ("pred", "meas")]
_v += [float(r["meas"]) + float(r["eplus"]) for rows in _all for r in rows]
_v += [float(r["meas"]) - float(r["eminus"]) for rows in _all for r in rows]
LO, HI = min(0.88, 0.9 * min(_v)), max(2.2, 1.12 * max(_v))
TICKS = [t for t in (1, 2, 4, 8, 16, 32) if LO <= t <= HI]
BAND = 0.10     # every cell lies within 10% of its prediction; checked below
_dev = max(abs(float(r["meas"]) / float(r["pred"]) - 1) for rows in _all for r in rows)
assert _dev < BAND, f"a point leaves the band: max deviation {_dev:.3f}"
print(f"fig4: max |measured/predicted - 1| = {_dev:.3f}")
ZORD = {"EN": 3, "JA": 4, "ZH": 5}
MS = {"EN": 3.6, "ZH": 3.4, "JA": 4.0}


def panel(a_, lo, hi, ms_scale=1.0, cap=1.4, mew=0.8):
    a_.fill_between([lo, hi], [lo * (1 - BAND), hi * (1 - BAND)], [lo * (1 + BAND), hi * (1 + BAND)],
                    color="#E4E4E4", lw=0, zorder=0.5)
    a_.plot([lo, hi], [lo, hi], color="#7A7A7A", lw=0.65, ls=(0, (3.2, 2.0)), zorder=1)
    for (tag, lang, name, short), rows in zip(MODELS, _all):
        c = C_LANG[lang]
        for r in rows:
            full = r["k"] == "Full"
            x_, y_ = float(r["pred"]), float(r["meas"])
            if not (lo <= x_ <= hi and lo <= y_ <= hi):
                continue
            a_.errorbar([x_], [y_], yerr=[[float(r["eminus"])], [float(r["eplus"])]], color=c, ls="none",
                        elinewidth=0.6, capsize=cap, capthick=0.6, marker=MARK[lang], ms=MS[lang] * ms_scale,
                        mfc=c if full else "white", mec=c, mew=mew, zorder=ZORD[lang] + (0.5 if full else 0))
    a_.set_xlim(lo, hi)
    a_.set_ylim(lo, hi)


panel(ax, LO, HI)
ax.set_xscale("log")
ax.set_yscale("log")
for a in (ax.xaxis, ax.yaxis):
    a.set_major_locator(FixedLocator(TICKS))
    a.set_minor_locator(FixedLocator([m for m in (3, 5, 6, 7, 12, 24) if LO <= m <= HI]))
    a.set_minor_formatter(NullFormatter())
ax.set_xticklabels([f"{t}×" for t in TICKS])
ax.set_yticklabels([f"{t}×" for t in TICKS])
ax.set_xlim(LO, HI)
ax.set_ylim(LO, HI)
ax.grid(which="major", color="#EAEAEA", lw=0.4, zorder=0)
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)
ax.tick_params(pad=1.8)
ax.set_xlabel(f"predicted gain  ({H('str')} − {H('stop')}) / {H('root')}", labelpad=2.0, color=INK)
ax.set_ylabel("measured utilization ratio", labelpad=2.0, color=INK)
ax.text(4.5, 4.5 * 1.24, "$y = x$ ± 10%", fontsize=7.0, color=MUTED, rotation=27.5, ha="center", va="bottom",
        rotation_mode="anchor")
hand = [Line2D([], [], ls="none", marker=MARK[lang], ms=MS[lang], mfc="white", mec=C_LANG[lang], mew=0.8,
               label=f"{lang} ({short})") for tag, lang, name, short in MODELS]
hand.append(Line2D([], [], ls="none", marker="o", ms=3.6, mfc="#5A5A5A", mec="#5A5A5A", mew=0.8,
                   label="full vocabulary"))
leg = ax.legend(handles=hand, loc="lower right", fontsize=7.0, handlelength=0.9, handletextpad=0.35,
                labelspacing=0.28, borderaxespad=0.3, borderpad=0.25, labelcolor=INK, frameon=True)
leg.get_frame().set(facecolor="white", edgecolor="none", alpha=1.0)

# the inset: the crowded corner, linear, in the empty space above the band
ZLO, ZHI = 0.98, 1.40
zs = [(float(r["pred"]), float(r["meas"])) for rows in _all for r in rows]
inner = [(x_, y_) for x_, y_ in zs if x_ < ZHI and y_ < ZHI]
assert all(ZLO <= x_ and ZLO <= y_ for x_, y_ in inner), "a point below the inset range"
assert all(x_ > ZHI * 1.12 or y_ > ZHI * 1.12 for x_, y_ in zs if (x_, y_) not in inner), "a point near the inset edge"
ux = lambda u: 0.145 + 0.835 * u                            # main-axes fraction -> figure fraction
uy = lambda u: 0.210 + 0.765 * u
ins = fig.add_axes([ux(0.10), uy(0.565), ux(0.39) - ux(0.10), uy(0.975) - uy(0.565)])
panel(ins, ZLO, ZHI, ms_scale=0.85, cap=1.1, mew=0.65)
ins.set_xticks([1.1, 1.2, 1.3])
ins.set_yticks([1.1, 1.2, 1.3])
ins.set_xticklabels([])                                     # on y = x the y ticks suffice
ins.yaxis.tick_right()
ins.set_yticklabels(["1.1×", "1.2×", "1.3×"], fontsize=7.0)
ins.tick_params(pad=1.2, length=1.6)
ins.grid(which="major", color="#EFEFEF", lw=0.4, zorder=0)
for s_ in ins.spines.values():
    s_.set_color("#9A9A9A")
    s_.set_linewidth(0.5)
ax.add_patch(_Rect((ZLO, ZLO), ZHI - ZLO, ZHI - ZLO, fc="none", ec="#9A9A9A", lw=0.5, zorder=6))
fig.canvas.draw()
rend = fig.canvas.get_renderer()
inv = ax.transData.inverted()


def data_box(artist):
    bb = artist.get_window_extent(rend) if hasattr(artist, "get_frame") else artist.get_tightbbox(rend)
    (x0_, y0_), (x1_, y1_) = inv.transform((bb.x0, bb.y0)), inv.transform((bb.x1, bb.y1))
    return x0_, y0_, x1_, y1_


# inset and legend stay clear of the band and of every point and error bar of the main panel
for nm, art, side in (("inset", ins, "above"), ("legend", leg, "below")):
    x0_, y0_, x1_, y1_ = data_box(art)
    if side == "above":
        assert y0_ > x1_ * (1 + BAND) * 1.02, f"{nm} reaches the band"
    else:
        assert y1_ < x0_ * (1 - BAND) * 0.98, f"{nm} reaches the band"
    for rows in _all:
        for r in rows:
            x_, y_ = float(r["pred"]), float(r["meas"])
            assert not (x0_ < x_ < x1_ and y0_ < y_ + float(r["eplus"]) and y_ - float(r["eminus"]) < y1_), \
                f"{nm} hides a point at {x_:.2f}"
# connect the marked corner to the inset
from matplotlib.patches import ConnectionPatch
for (xa_, ya_), (xb_, yb_) in [((ZLO, ZHI), (0.0, 0.0)), ((ZHI, ZHI), (1.0, 0.0))]:
    fig.add_artist(ConnectionPatch((xa_, ya_), (xb_, yb_), "data", "axes fraction", axesA=ax, axesB=ins,
                                   color="#B0B0B0", lw=0.45, zorder=0.6))
    # the connector (a straight segment in log space) passes no point or error bar outside the marked corner
    xe_, ye_ = inv.transform(ins.transAxes.transform((xb_, yb_)))
    for rows in _all:
        for r in rows:
            x_, y_ = float(r["pred"]), float(r["meas"])
            if x_ <= ZHI * 1.02 or not min(xa_, xe_) < x_ < max(xa_, xe_):
                continue
            t = math.log(x_ / xa_) / math.log(xe_ / xa_)
            ly = math.exp(math.log(ya_) * (1 - t) + math.log(ye_) * t)
            assert not (y_ - float(r["eminus"])) * 0.96 < ly < (y_ + float(r["eplus"])) * 1.04, \
                f"connector crosses the point at x={x_:.2f}"
save(fig, "fig4_predict")
