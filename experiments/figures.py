"""The figures of the experiments, from the result files (experiments that have not been run are skipped).

Usage: python experiments/figures.py <out_dir> [results_root=experiments]        (<results_root>/<folder>/results/*.json)
    clouds_<case>       Figures 2, 3, 13, 14    flows in R^2 (all six are drawn, four are in the paper)
    flow_curves_*       Figures 4, 12           distance to the Wasserstein flow and remaining W_2^2
    recolor_<pair>      Figures 6, 16           color transfer
    rates_null, _shift  Figures 7, 8            sample complexity
    time                Figure 10               running time
    num_projections     Figure 9                number of projections
    tightness_time      Figure 11               tightness against time
Figure 1 is drawn by examples/examples_orth.py, and Figures 5 and 15 by flow/render.py.
"""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "flow"))
import seeds
MAROON, BROWN, G1, G2, G3 = "#500000", "#A0522D", "#2B2B2B", "#707070", "#A7A7A7"
# distance: (label with L projections, colour, line style, marker); baselines in greys, ours in brown (linear) and maroon
STYLE = dict(SW=(r"SW", G3, ":", "v"), EBSW=(r"EBSW", G3, "--", "^"), dSW=(r"$d\cdot$SW", G2, ":", "<"),
             maxSW=(r"Max-SW", G2, "--", ">"), maxdSW=(r"Max-$d$-SW", G2, "-.", "x"), Obs=(r"Observable ($K=5$)", G1, "--", "D"),
             oOSW=(r"o-OSW", G1, "-", "s"), OSW_d=(r"OSW$_{2,d}$", BROWN, ":", "P"), OSW_2d=(r"OSW$_{2,2d}$", BROWN, "--", "p"),
             OSW_md=(r"OSW$_{2,d(d+1)/2}$", BROWN, "-", "h"), OSWdist=(r"OSW$^{\mathrm{dist}}_{\mathrm{Lip},L}$ ($K=5$)", MAROON, "--", "d"),
             OSWnet1=(r"OSW$^{\mathrm{net}}_{\mathrm{Lip},1}$", MAROON, ":", "o"), OSWnet=(r"OSW$^{\mathrm{net}}_{\mathrm{Lip},L}$", MAROON, "-", "o"),
             W2=("Wasserstein", "black", "-", "*"))
FLOW = dict(sw="SW", ebsw="EBSW", dsw="dSW", maxsw="maxSW", maxdsw="maxdSW", obs="Obs", oosw="oOSW", oswd="OSW_d", osw="OSW_md",
            nl="OSWdist", obsnet="OSWnet1", nlnet="OSWnet")
PLANAR = ("rot3_30", "tri_rings", "blob_square", "nested_star", "moons", "rings")
COLORS = ("color_s3_t3", "color_starry_night_ste_victoire")
# the flows of the main text and of the appendix: (title, result file)
MAIN = [("Three Blobs", "flow2d_rot3_30"), ("Three Discs", "flow2d_tri_rings"), ("Square with a Center", "flow2d_blob_square"),
        ("Bunny to Armadillo", "bunny_armadillo"), ("Houses to Hats", "color_s3_t3")]
APPENDIX = [("Nested Stars", "flow2d_nested_star"), ("Moons", "flow2d_moons"), ("Rings", "flow2d_rings"),
            ("Armadillo to Bunny", "armadillo_bunny"), ("Starry Night to Sainte-Victoire", "color_starry_night_ste_victoire")]
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "mathtext.fontset": "stix", "font.size": 9,
                     "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})


def st(m, markers=True):
    _, c, ls, mk = STYLE[m]
    return dict(color=c, ls=ls, lw=1.6 if c in (MAROON, BROWN) else 1.1, **(dict(marker=mk, ms=3.5, mew=0.6) if markers else {}))


def load(root, rel):
    p = Path(root) / rel
    return json.load(open(p)) if p.exists() else None


def save(fig, out, name, axes, ncol=None):
    """One legend for the figure: on the right, or below with ncol columns."""
    h = {}
    for a in np.ravel(axes):
        for x, l in zip(*a.get_legend_handles_labels()): h.setdefault(l, x)
    fig.tight_layout()
    kw = dict(loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=ncol) if ncol else dict(loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.legend(h.values(), h.keys(), frameon=False, fontsize=8, **kw)
    for e in ("pdf", "png"): fig.savefig(Path(out) / (name + "." + e), dpi=250, bbox_inches="tight")
    plt.close(fig); print("ok", name)


def num_projections(root, out):
    R = load(root, "simulation/results/num_projections.json")
    if not R: return
    fig, a = plt.subplots(figsize=(4.2, 2.8)); W = R["W2"]
    for m, v in R["ref"].items(): a.axhline(v / W, label=STYLE[m][0], **st(m, False))
    for m, q in (("OSW_md", R["linear"]), ("OSWdist", R["nonlinear"]["dist"]), ("OSWnet", R["nonlinear"]["net"])):
        L = sorted(q, key=int)
        a.plot([int(l) for l in L], [q[l]["value"] / W for l in L], label=r"OSW$_{2,L}$" if m == "OSW_md" else STYLE[m][0], **st(m))
    a.set_xscale("log"); t = [int(l) for l in R["linear"]]; a.set_xticks(t, [str(x) for x in t]); a.minorticks_off()
    a.set_xlabel("Number of projections $L$"); a.set_ylabel(r"Ratio to $W_2^2$"); save(fig, out, "num_projections", a)


def tightness_time(root, out):
    Rs = [(d, load(root, "simulation/results/budget_d%d.json" % d)) for d in (10, 50)]; Rs = [(d, R) for d, R in Rs if R]
    if not Rs: return
    fig, ax = plt.subplots(1, len(Rs), figsize=(3.2 * len(Rs), 2.7), squeeze=False)
    for a, (d, R) in zip(ax[0], Rs):
        for part in ("linear", "nonlinear"):
            for m in R[0][part][next(iter(R[0][part]))]["values"]:
                Bs = list(R[0][part])
                a.plot([np.mean([q[part][b]["time"][m] for q in R]) for b in Bs], [np.mean([q[part][b]["values"][m] / q["W2"] for q in R]) for b in Bs],
                       label=STYLE[m][0], **st(m))
        a.plot(np.mean([q["time_W2"] for q in R]), 1.0, color="black", marker="*", ms=9, ls="none", label="Wasserstein")
        a.set_xscale("log"); a.set_title("$d=%d$" % d); a.set_xlabel("Time (seconds)"); a.set_ylabel(r"Ratio to $W_2^2$")
    save(fig, out, "tightness_time", ax)


def rates(root, out):
    for s, ttl in (("null", "Same Gaussian"), ("shift", "Two Gaussians")):
        Rs = [(d, load(root, "sample_complexity/results/%s_d%d.json" % (s, d))) for d in (2, 10, 50)]; Rs = [(d, R) for d, R in Rs if R]
        if not Rs: continue
        fig, ax = plt.subplots(1, len(Rs), figsize=(2.5 * len(Rs), 2.6), squeeze=False)
        for a, (d, R) in zip(ax[0], Rs):
            ns = sorted({q["n"] for q in R}); big = max(ns)
            for m in list(STYLE)[:-1] + ["W2_emp"]:
                V = [[q["values"][m] for q in R if q["n"] == n and m in q["values"]] for n in ns]
                if not all(V): continue
                # population value: 0 for the same Gaussian; for two Gaussians with commuting covariances it is W_2^2 for the
                # linear OSW and o-OSW, W_2^2 / d for max-d-SW and max_i (1 - s_i)^2 = 1 for max-SW; the other distances, whose
                # population value is not known in closed form, are not shown
                pop = R[0]["pop"]
                known = dict.fromkeys(STYLE, 0.0) | {"W2_emp": 0.0} if s == "null" else dict(W2_emp=pop, oOSW=pop, OSW_d=pop, OSW_2d=pop, OSW_md=pop, maxdSW=pop / d, maxSW=1.0)
                if m not in known: continue
                ref = known[m]
                key = "W2" if m == "W2_emp" else m
                a.plot(ns, [np.mean(np.abs(np.array(v) - ref)) for v in V], label=STYLE[key][0], **st(key))
            a.set_xscale("log"); a.set_yscale("log"); a.set_title("$d=%d$" % d); a.set_xlabel("Number of samples $n$")
        ax[0, 0].set_ylabel("Mean absolute error"); save(fig, out, "rates_" + s, ax, 5)


def timing(root, out):
    R = load(root, "timing/results/time.json")
    if not R: return
    ds = sorted({q["d"] for q in R}); fig, ax = plt.subplots(1, len(ds), figsize=(3.2 * len(ds), 2.7), squeeze=False)
    for a, d in zip(ax[0], ds):
        for m in STYLE:
            ns = sorted({q["n"] for q in R if q["d"] == d and m in q["time"]})
            if ns: a.plot(ns, [np.mean([q["time"][m] for q in R if q["d"] == d and q["n"] == n]) for n in ns], label=STYLE[m][0], **st(m))
        a.set_xscale("log"); a.set_yscale("log"); a.set_title("$d=%d$" % d); a.set_xlabel("Number of samples $n$"); a.set_ylabel("Time (seconds)")
    save(fig, out, "time", ax)


def flow_curves(root, out, cases, name):
    """Distance to the Wasserstein flow and remaining W_2^2 of every loss: mean and range over the seeds."""
    F = [(t, str(Path(root) / "flow/results" / c)) for t, c in cases]; F = [(t, p) for t, p in F if Path(p + ".json").exists()]
    if not F: return
    fig, ax = plt.subplots(2, len(F), figsize=(max(1.75 * len(F), 3), 3.5), squeeze=False)
    for (t, p), (a, b) in zip(F, ax.T):
        R, by = seeds.load(p); a.set_title(t, fontsize=9)
        for m, qs in by.items():
            qs = list(qs.values()); k = FLOW[m]; c = sorted(int(x) for x in qs[0]["w2"])
            for z, x, V, mk in ((a, np.arange(1, len(qs[0]["traj"])), np.array([q["traj"][1:] for q in qs]), False), (b, c, np.array([[q["w2"][str(i)] for i in c] for q in qs]), True)):
                z.plot(x, V.mean(0), label=STYLE[k][0], **st(k, mk))
                if len(qs) > 1: z.fill_between(x, V.min(0), V.max(0), color=STYLE[k][1], alpha=0.12, lw=0)
        T = np.arange(1, len(qs[0]["traj"])); b.plot(T, (1 - R["eta"]) ** (2 * T), color="black", lw=1.0, label="Wasserstein")
        a.set_yscale("log"); b.set_yscale("log"); b.set_ylim(1e-4, 1.6); b.set_xlabel("Step")
    ax[0, 0].set_ylabel("Distance to the Wasserstein flow"); ax[1, 0].set_ylabel(r"Remaining $W_2^2$ ratio"); save(fig, out, name, ax, 5)


def clouds(root, out, steps=(0, 5, 10, 20, 50, 100)):
    """The clouds of a flow in R^2: one column per loss (the median seed), one row per step, the target in light grey."""
    for c in PLANAR:
        p = str(Path(root) / "flow/results" / ("flow2d_" + c))
        if not Path(p + ".json").exists(): continue
        R, by = seeds.load(p); steps = [t for t in steps if str(t) in R["ot"]]; Y = np.array(R["Y"]); S = {m: qs[seeds.median_seed(qs)]["snaps"] for m, qs in by.items()}
        cols = ["ot"] + list(S); lim = 1.1 * np.abs(np.concatenate([Y, np.array(R["ot"][str(steps[0])])])).max()
        fig, ax = plt.subplots(len(steps), len(cols), figsize=(7.4, 7.4 / len(cols) * len(steps) + 0.3))
        for j, m in enumerate(cols):
            k = "W2" if m == "ot" else FLOW[m]
            for i, t in enumerate(steps):
                a = ax[i, j]; P = np.array((R["ot"] if m == "ot" else S[m])[str(t)])
                a.scatter(*Y.T, s=0.12, c="#C9C9C9", lw=0, rasterized=True); a.scatter(*P.T, s=0.12, c=STYLE[k][1], lw=0, rasterized=True)
                a.set(xlim=(-lim, lim), ylim=(-lim, lim), aspect="equal", xticks=[], yticks=[])
                for s in a.spines.values(): s.set_visible(True); s.set_linewidth(0.3)
                if i == 0: a.set_title(STYLE[k][0].replace(" ($K", "\n($K"), fontsize=6.5, pad=2)
                if j == 0: a.set_ylabel("Step %d" % t, fontsize=6.5, labelpad=2)
        fig.subplots_adjust(0.03, 0.005, 0.998, 1 - 0.28 / fig.get_figheight(), 0.04, 0.04)
        for e in ("pdf", "png"): fig.savefig(Path(out) / ("clouds_%s.%s" % (c, e)), dpi=400)
        plt.close(fig); print("ok clouds", c)


def recolor(root, out, step=10):
    """The source image with the colours of the flow of every loss (the median seed) at one step."""
    for c in COLORS:
        p = str(Path(root) / "flow/results" / c)
        if not Path(p + ".npz").exists(): continue
        Z = {0: np.load(p + ".npz", allow_pickle=False)}; _, by = seeds.load(p)
        if "ot_%d" % step not in Z[0].files: continue
        lab, img = Z[0]["labels"], Z[0]["source_image"]
        P = [("Source", img), ("Target", Z[0]["target_image"]), ("Wasserstein", Z[0]["ot_%d" % step][lab])]
        for m, qs in by.items():
            s = seeds.median_seed(qs)
            if s not in Z: Z[s] = np.load(seeds.path(p, s) + ".npz", allow_pickle=False)
            P.append((STYLE[FLOW[m]][0], Z[s]["%s_%d" % (m, step)][lab]))
        nc = 5; nr = -(-len(P) // nc); fig, ax = plt.subplots(nr, nc, figsize=(7.2, 7.2 / nc * nr * img.shape[0] / img.shape[1] * 1.25), squeeze=False)
        for a in ax.flat: a.axis("off")
        for a, (t, I) in zip(ax.flat, P): a.imshow(np.clip(I, 0, 1).reshape(I.shape)); a.set_title(t, fontsize=8, pad=2)
        fig.subplots_adjust(0, 0, 1, 0.95, 0.03, 0.18)
        for e in ("pdf", "png"): fig.savefig(Path(out) / ("recolor_%s.%s" % (c, e)), dpi=250, bbox_inches="tight")
        plt.close(fig); print("ok recolor", c)


if __name__ == "__main__":
    out = Path(sys.argv[1]); root = sys.argv[2] if len(sys.argv) > 2 else HERE; out.mkdir(parents=True, exist_ok=True)
    num_projections(root, out); tightness_time(root, out); rates(root, out); timing(root, out)
    flow_curves(root, out, MAIN, "flow_curves_main"); flow_curves(root, out, APPENDIX, "flow_curves_app"); clouds(root, out); recolor(root, out)
