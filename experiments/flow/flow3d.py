"""Gradient flows in R^3 (Figures 4, 5, 6, 12, 15, 16, Tables 1, 5, 6): see flow/run.py.

Cases: bunny_armadillo, armadillo_bunny, or color:<source image>:<target image> (images of data/images).  The particles
at the steps shown are written to <out_prefix>.npz.
Usage: python -I flow/flow3d.py <case> <out_prefix> [n=10000] [eta=0.1] [steps=100] [seed=0]
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import os
import numpy as np
from common import LR_SCALE, save, to_device
from pairs import palette, shape
import run
import seeds

case, prefix, n, eta, steps, seed = run.arguments()
out = seeds.path(prefix, seed)
if case.startswith("color:"):
    (X0, labels, img), (Y, _, img_t) = (palette(name, n) for name in case.split(":")[1:])
    extra, app = dict(labels=labels.astype(np.int32), source_image=img, target_image=img_t), "color"
else:
    (X0, Y), extra, app = (shape(name, n) for name in case.split("_")), {}, "shapes"
X0, Y = to_device(X0), to_device(Y)
F = run.Flow(X0, Y, eta, steps, seed, LR_SCALE[app])
R = F.resume(out + ".json", case) or dict(case=case, settings=F.settings, n=n, eta=eta, steps=steps, W0=F.W0, time_ot=F.time_ot, losses={})
snaps = dict(np.load(out + ".npz", allow_pickle=False)) if os.path.exists(out + ".npz") else {}
snaps.update(source=X0.cpu().numpy(), target=Y.cpu().numpy(), **extra, **{"ot_%d" % t: F.wasserstein(t).cpu().numpy() for t in F.show})
for m in F.losses:
    if m not in R["losses"]:
        R["losses"][m], s = F.run(m)
        snaps.update({"%s_%d" % (m, t): P for t, P in s.items()})
        np.savez_compressed(out + ".tmp.npz", **snaps); os.replace(out + ".tmp.npz", out + ".npz")       # before the json
        save(out + ".json", R)
