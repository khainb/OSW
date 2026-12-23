"""The seeds of the flows.  Seed 0 runs every loss and is the timed run (<out>.json); seeds 1 and 2 run the losses with a
random start or random directions on the same data (<out>_s1.json, <out>_s2.json).  Numbers are means and ranges over the
seeds; a picture shows, for every loss, the seed with the median distance to the Wasserstein flow."""
import json
import os

import numpy as np

SEEDS = (0, 1, 2)


def path(prefix, seed):
    return str(prefix) + ("_s%d" % seed if seed else "")


def losses(R):
    return R.get("losses") or R.get("methods")         # flow3d.py, flow2d.py


def load(prefix):
    """The result of seed 0, and {loss: {seed: result}}."""
    R = json.load(open(path(prefix, 0) + ".json"))
    by = {m: {0: q} for m, q in losses(R).items()}
    for s in SEEDS[1:]:
        if os.path.exists(path(prefix, s) + ".json"):
            for m, q in losses(json.load(open(path(prefix, s) + ".json"))).items():
                if m in by:
                    by[m][s] = q
        else:
            print("%s: seed %d has not been run" % (os.path.basename(str(prefix)), s))
    return R, by


def median_seed(qs):
    """The seed with the median distance to the Wasserstein flow, averaged over the steps."""
    order = sorted(qs, key=lambda s: np.mean(qs[s]["traj"]))
    return order[(len(order) - 1) // 2]
