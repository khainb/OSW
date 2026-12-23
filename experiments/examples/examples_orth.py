"""When is an orthonormal basis optimal?  Two pairs in the plane.

Column 1: Gaussian pair (orthonormal basis optimal).  Column 2: mu uniform on a regular
triangle and nu = -mu (orthonormal basis not optimal).

For a pair that is invariant under a rotation of order k >= 3, OSW^2 = 2 max_theta F(theta):
Lambda = max F * I is dual feasible with trace 2 max F, and the rotation-symmetrised measure
of mass 2 on the maximisers has S = I and attains it.

Usage: python examples_orth.py <out_stem>
"""
import sys
from itertools import permutations
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse

out = sys.argv[1]
MAROON, GREY_D, GREY_M, GREY_L, SAND = "#500000", "#332C2C", "#707070", "#A7A7A7", "#D6D3C4"
phis = np.linspace(0, np.pi, 7201)
deg = np.rad2deg(phis)


def unit(p):
    return np.array([np.cos(p), np.sin(p)])


def orth_best(F):
    v = np.array([F(p) + F(p + np.pi / 2) for p in phis[: len(phis) // 2 + 1]])
    i = v.argmax()
    return v[i], phis[i]


# ---- Gaussian pair: N(0, I) and N(0, S2), S2 with axes rotated by 25 degrees and std 2.2, 0.6
rot = np.deg2rad(25)
R = np.array([[np.cos(rot), -np.sin(rot)], [np.sin(rot), np.cos(rot)]])
S2 = R @ np.diag([2.2 ** 2, 0.6 ** 2]) @ R.T


def F_gauss(p):
    t = unit(p)
    return (1.0 - np.sqrt(t @ S2 @ t)) ** 2


w2_gauss = (2.2 - 1) ** 2 + (0.6 - 1) ** 2            # Bures distance, Sigma_1 = I
og, pg = orth_best(F_gauss)
osw_gauss = w2_gauss                                    # Gaussian proposition: frame = eigenvectors of A
dirs_gauss = [rot, rot + np.pi / 2]
assert abs(sum(F_gauss(p) for p in dirs_gauss) - w2_gauss) < 1e-12 and abs(og - w2_gauss) < 1e-4


# ---- regular polygons, nu = -mu
def polygon(k):
    a = np.pi / 2 + 2 * np.pi * np.arange(k) / k
    X = np.c_[np.cos(a), np.sin(a)]
    Y = -X

    def F(p):
        t = unit(p)
        return np.mean((np.sort(X @ t) - np.sort(Y @ t)) ** 2)

    Fv = np.array([F(p) for p in phis])
    w2 = min(np.mean(np.sum((X - Y[list(s)]) ** 2, 1)) for s in permutations(range(k)))
    best = min(permutations(range(k)), key=lambda s: np.mean(np.sum((X - Y[list(s)]) ** 2, 1)))
    peaks = [phis[i] for i in range(1, len(phis) - 1) if Fv[i] >= Fv[i - 1] and Fv[i] >= Fv[i + 1] and Fv[i] > Fv.max() - 1e-9]
    osw = 2 * Fv.max()
    o, po = orth_best(F)
    assert osw <= w2 + 1e-9
    return dict(X=X, Y=Y, F=F, Fv=Fv, w2=w2, osw=osw, orth=o, porth=po, peaks=peaks, plan=best, k=k)


tri = polygon(3)
for name, e in (("triangle", tri),):
    print(f"{name}: maxSW2={e['Fv'].max():.4f} orth={e['orth']:.4f} OSW2={e['osw']:.4f} W2={e['w2']:.4f} "
          f"peaks(deg)={np.round(np.rad2deg(e['peaks']), 1)} orth_dir={np.rad2deg(e['porth']):.1f}")
print(f"gaussian: orth={og:.4f} OSW2={osw_gauss:.4f} W2={w2_gauss:.4f} orth_dir={np.rad2deg(pg):.1f}")

plt.rcParams.update({"font.size": 8, "font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
                     "mathtext.fontset": "stix", "pdf.fonttype": 42, "axes.linewidth": 0.8})
fig, ax = plt.subplots(2, 2, figsize=(4.6, 3.35), gridspec_kw={"height_ratios": [1.15, 1]})


def lines(a, dirs, r, **kw):
    for p in dirs:
        d = r * unit(p)
        a.plot([-d[0], d[0]], [-d[1], d[1]], **kw)


# top row: the pairs
a = ax[0, 0]
for s, (wd, ht, an, col, ls) in enumerate([(2, 2, 0, MAROON, "-"), (4.4, 1.2, 25, GREY_D, "--")]):
    for sc in (1.0, 0.5):
        a.add_patch(Ellipse((0, 0), wd * sc, ht * sc, angle=an, fill=(s == 0 and sc == 1.0), facecolor=MAROON, alpha=None,
                            edgecolor=col, lw=1.0, ls=ls, zorder=2) if s else
                    Ellipse((0, 0), wd * sc, ht * sc, angle=an, facecolor=MAROON, alpha=0.18 if sc == 1.0 else 0.0, lw=0, zorder=1))
        if s == 0:
            a.add_patch(Ellipse((0, 0), wd * sc, ht * sc, angle=an, fill=False, edgecolor=MAROON, lw=1.0, zorder=2))
lines(a, dirs_gauss, 2.6, color=MAROON, lw=0.8, ls=":")
a.plot([], [], color=MAROON, lw=1.0, label=r"$\mu$"); a.plot([], [], color=GREY_D, lw=1.0, ls="--", label=r"$\nu$")
a.set_xlim(-2.7, 2.7); a.set_ylim(-2.1, 2.1)
a.set_title("Gaussian", fontsize=8)
for a, e, title in ((ax[0, 1], tri, "Triangle"),):
    t = np.linspace(0, 2 * np.pi, 361)
    a.plot(np.cos(t), np.sin(t), color=SAND, lw=0.8)
    lines(a, e["peaks"], 1.3, color=MAROON, lw=0.8, ls=":")
    for i, j in enumerate(e["plan"]):
        a.annotate("", xy=e["Y"][j], xytext=e["X"][i], arrowprops=dict(arrowstyle="->", color=GREY_M, lw=0.8, shrinkA=3, shrinkB=3))
    a.scatter(*e["X"].T, s=24, color=MAROON, zorder=3, label=r"$\mu$")
    a.scatter(*e["Y"].T, s=24, color="white", edgecolor=GREY_D, linewidth=1.0, marker="s", zorder=3, label=r"$\nu$")
    a.set_xlim(-1.75, 1.75); a.set_ylim(-1.36, 1.36)
    a.set_title(title, fontsize=8)
for a in ax[0]:
    a.set_aspect("equal"); a.axis("off")
    a.legend(loc="upper left", frameon=False, fontsize=7.5, handletextpad=0.3, borderpad=0, handlelength=1.2, labelspacing=0.2)

# bottom row: one-dimensional costs and the directions used
cases = [(F_gauss, np.array([F_gauss(p) for p in phis]), dirs_gauss, [1, 1], pg, og, osw_gauss, w2_gauss),
         (tri["F"], tri["Fv"], tri["peaks"], [2 / 3] * 3, tri["porth"], tri["orth"], tri["osw"], tri["w2"])]
wtxt = [r"$1$", r"$\frac{2}{3}$"]
for n, (a, (F, Fv, dirs, w, po, o, osw, w2)) in enumerate(zip(ax[1], cases)):
    top = Fv.max()
    a.fill_between(deg, 0, Fv, color=SAND, alpha=0.6, lw=0)
    a.plot(deg, Fv, color=GREY_D, lw=1.0)
    od = np.rad2deg(np.mod([po, po + np.pi / 2], np.pi))
    a.scatter(od, [F(np.deg2rad(x)) for x in od], s=34, facecolor="white", edgecolor=GREY_D, linewidth=1.0, marker="D", zorder=3,
              label="best orthonormal basis", clip_on=False)
    dd = np.rad2deg(np.mod(dirs, np.pi))
    a.scatter(dd, [F(np.deg2rad(x)) for x in dd], s=15, color=MAROON, zorder=4, label=r"$\mathrm{OSW}_2$, weights " + wtxt[n], clip_on=False)
    a.set_xlim(0, 180); a.set_xticks([0, 45, 90, 135, 180]); a.set_ylim(0, top * 1.9)
    a.set_xlabel(r"Direction $\theta$ (degrees)", labelpad=1)
    a.text(0.03, 0.97, f"o-$\\mathrm{{OSW}}_2^2$ = {o:.2f}\n$\\mathrm{{OSW}}_2^2$ = {osw:.2f}\n$W_2^2$ = {w2:.2f}", transform=a.transAxes, ha="left", va="top",
           fontsize=7, color=GREY_D, linespacing=1.25)
    a.text(0.97, 0.97, r"$\mathrm{OSW}_2$ weights " + wtxt[n], transform=a.transAxes, ha="right", va="top", fontsize=7, color=MAROON)
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
ax[1, 0].set_ylabel(r"$W_2^2(g_\theta\sharp\mu,g_\theta\sharp\nu)$", labelpad=2)
h, l = ax[1, 0].get_legend_handles_labels()
fig.tight_layout(pad=0.3, w_pad=0.9, h_pad=0.6, rect=(0, 0.07, 1, 1))
fig.legend(h, [r"Directions of o-$\mathrm{OSW}_2$", r"Directions of $\mathrm{OSW}_2$"], loc="lower center", ncol=2, frameon=False,
           fontsize=7.5, handletextpad=0.2, columnspacing=2.0, borderpad=0)
fig.savefig(out + ".pdf"); fig.savefig(out + ".png", dpi=300)
