"""Gradient flows in R^2 (Figures 2, 3, 4, 12-14, Tables 1, 5, 6): see flow/run.py.  Cases: pairs.PLANAR.
3000 particles are stored at the steps shown.

Usage: python -I flow/flow2d.py <case> <out_prefix> [n=10000] [eta=0.1] [steps=100] [seed=0]
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from common import LR_SCALE, save, to_device
from pairs import planar
import run
import seeds

case, prefix, n, eta, steps, seed = run.arguments()
out = seeds.path(prefix, seed) + ".json"
X0, Y = (to_device(Z) for Z in planar(case, n))
F = run.Flow(X0, Y, eta, steps, seed, LR_SCALE["flow2d"])
keep = np.random.default_rng(1).choice(n, min(n, 3000), replace=False)
R = F.resume(out, case) or dict(case=case, settings=F.settings, n=n, W0=F.W0, eta=eta, time_ot=F.time_ot, Y=Y.cpu().numpy()[keep].tolist(), methods={},
                          ot={str(t): F.wasserstein(t).cpu().numpy()[keep].tolist() for t in F.show})
for m in F.losses:
    if m not in R["methods"]:
        r, snaps = F.run(m)
        R["methods"][m] = dict(r, snaps={str(t): P[keep].tolist() for t, P in snaps.items()}); save(out, R)
