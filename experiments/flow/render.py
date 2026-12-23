"""Figures 5 and 15: the flows between the Bunny and the Armadillo, rendered with Mitsuba (spheres on a glossy floor).

Two blocks of losses; one column per loss (its median seed, flow/seeds.py) and one row per step.
Usage: python flow/render.py <flow_prefix> <out_stem> [samples per pixel=48] [picture width in pixels=480]
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mitsuba as mi
import numpy as np

import seeds

mi.set_variant("scalar_rgb")
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"], "mathtext.fontset": "stix",
                     "font.size": 9, "pdf.fonttype": 42})
GREY, DARK, STEPS = (0.44, 0.44, 0.44), "#332C2C", (10, 20, 100)
# loss: (title, color of the spheres), in the order of the figure
LOSSES = dict(
    ot=("Wasserstein", (0.08, 0.08, 0.10)), sw=(r"$\mathrm{SW}_2$", (0.10, 0.28, 0.62)), ebsw=(r"$\mathrm{EBSW}_2$", (0.08, 0.55, 0.55)),
    dsw=(r"$d\cdot\mathrm{SW}_2$", (0.25, 0.55, 0.80)), maxsw=(r"max-$\mathrm{SW}_2$", (0.08, 0.42, 0.26)),
    maxdsw=(r"max-$d$-$\mathrm{SW}_2$", (0.85, 0.42, 0.04)), obs=("Observable\n($K=5$)", (0.38, 0.18, 0.55)),
    oosw=(r"o-$\mathrm{OSW}_2$", (0.85, 0.32, 0.42)), oswd=(r"$\mathrm{OSW}_{2,3}$", (0.70, 0.25, 0.25)), osw=(r"$\mathrm{OSW}_{2,6}$", (0.314, 0.0, 0.0)),
    nl=("$\\mathrm{OSW}^{\\mathrm{dist}}_{\\mathrm{Lip},6}$\n($K=5$)", (0.80, 0.60, 0.04)),
    obsnet=(r"$\mathrm{OSW}^{\mathrm{net}}_{\mathrm{Lip},1}$", (0.80, 0.30, 0.65)), nlnet=(r"$\mathrm{OSW}^{\mathrm{net}}_{\mathrm{Lip},6}$", (0.45, 0.72, 0.20)))

prefix, stem = sys.argv[1:3]
SPP = int(sys.argv[3]) if len(sys.argv) > 3 else 48
W = int(sys.argv[4]) if len(sys.argv) > 4 else 480
_, by = seeds.load(prefix)
pick = {m: seeds.median_seed(qs) for m, qs in by.items()}
Z = {s: np.load(seeds.path(prefix, s) + ".npz", allow_pickle=False) for s in {0, *pick.values()}}
both = np.concatenate([Z[0]["source"], Z[0]["target"]])
center, scale = both.mean(0), (both.max(0) - both.min(0)).max()        # one normalization for the whole flow


def render(P, color):
    """Picture of a cloud with z up."""
    T = mi.ScalarTransform4f
    floor = float(((both - center) / scale)[:, 2].min()) - 0.02
    scene = dict(type="scene", integrator=dict(type="path", max_depth=8),
                 sensor=dict(type="perspective", fov=17, to_world=T().look_at(origin=[3, -3.4, 2.2], target=[0, 0, -0.05], up=[0, 0, 1]),
                             sampler=dict(type="independent", sample_count=SPP),
                             film=dict(type="hdrfilm", width=W, height=int(0.8 * W), rfilter=dict(type="gaussian"))),
                 floor=dict(type="rectangle", to_world=T().translate([0, 0, floor]).scale([10, 10, 1]),
                            bsdf=dict(type="roughplastic", distribution="ggx", alpha=0.05, int_ior=1.46,
                                      diffuse_reflectance=dict(type="rgb", value=[1, 1, 1]))),
                 light=dict(type="rectangle", to_world=T().look_at(origin=[-4, 4, 20], target=[0, 0, 0], up=[0, 0, 1]).scale([10, 10, 1]),
                            emitter=dict(type="area", radiance=dict(type="rgb", value=[6, 6, 6]))))
    material = dict(type="diffuse", reflectance=dict(type="rgb", value=list(color)))
    for i, p in enumerate((P - center) / scale):
        scene["p%d" % i] = dict(type="sphere", center=[float(x) for x in p], radius=0.014, bsdf=material)
    img = mi.render(mi.load_dict(scene))
    return np.asarray(mi.Bitmap(img).convert(mi.Bitmap.PixelFormat.RGB, mi.Struct.Type.UInt8, srgb_gamma=True))


columns = [m for m in LOSSES if m == "ot" or m in pick] + [None]                 # None: the target
nc = -(-len(columns) // 2)
FW, TOP, LEFT = 7.4, 0.32, 0.2                                                   # inches
cell = (FW - LEFT) / nc; ch = 0.8 * cell; FH = 2 * (TOP + len(STEPS) * ch)
fig = plt.figure(figsize=(FW, FH))
for c, m in enumerate(columns):
    b, j = divmod(c, nc)
    top = FH - b * (TOP + len(STEPS) * ch) - TOP
    target = render(Z[0]["target"], GREY) if m is None else None
    for r, t in enumerate(STEPS):
        ax = fig.add_axes([(LEFT + j * cell) / FW, (top - (r + 1) * ch) / FH, cell / FW, ch / FH]); ax.set_axis_off()
        ax.imshow(target if m is None else render(Z[pick.get(m, 0)]["%s_%d" % (m, t)], LOSSES[m][1]))
        if r == 0:
            ax.set_title("Target" if m is None else LOSSES[m][0], fontsize=8, pad=1.5, color=DARK)
        if j == 0:
            fig.text(0.09 / FW, (top - (r + 0.5) * ch) / FH, "Step %d" % t, rotation=90, va="center", ha="center", fontsize=8, color=DARK)
    print("column", m or "target", flush=True)
fig.savefig(stem + ".pdf", dpi=450); fig.savefig(stem + ".png", dpi=200)
