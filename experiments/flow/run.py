"""The loop shared by flow2d.py and flow3d.py.

Update: X <- X + eta v, v = -(n/2) grad_X loss, with the loss solved again at every step (osw/flow.py).  Reference: the
Wasserstein flow with the same step, X^W_t = X_0 + (1 - (1 - eta)^t) (Y[sigma] - X_0), sigma the optimal assignment.
Stored per loss: traj[t] = mean_i ||X_t(i) - X^W_t(i)||^2 / W_2^2(mu, nu) at every step, w2[t] = W_2^2(X_t, nu) / W_2^2(mu, nu)
at the steps CHECK, and the time per step.
"""
import json
import os
import sys
import time

import torch

from osw import exact, linear as LN
from osw.flow import LOSSES, RANDOM, FlowLoss

torch.set_default_dtype(torch.float64)
CHECK, SHOW = (1, 5, 10, 20, 30, 50, 75, 100), (0, 5, 10, 20, 50, 100)


class Flow:
    def __init__(self, X0, Y, eta, steps, seed, lr_scale):
        self.X0, self.Y, self.eta, self.steps, self.seed, self.lr_scale = X0, Y, eta, steps, seed, lr_scale
        self.settings = dict(seed=seed, n=len(X0), eta=eta, steps=steps, lr_scale=lr_scale)
        self.losses = RANDOM if seed else LOSSES
        self.show = [t for t in SHOW if t <= steps]
        t = time.perf_counter(); sigma, self.W0 = exact.assignment(X0, Y); self.time_ot = time.perf_counter() - t
        self.D0 = Y[sigma] - X0
        print("n = %d, W2^2 = %.5f, exact OT %.1fs" % (len(X0), self.W0, self.time_ot), flush=True)

    def wasserstein(self, t):
        return self.X0 + (1 - (1 - self.eta) ** t) * self.D0

    def run(self, name):
        """Returns the result of one loss and {step: particles} at the steps shown."""
        loss, X, traj, w2, snaps, t_step = FlowLoss(name, self.X0.shape[1], self.seed, self.lr_scale), self.X0.clone(), [], {}, {}, 0.0
        for it in range(self.steps + 1):
            traj.append(float(((X - self.wasserstein(it)) ** 2).sum(1).mean()) / self.W0)
            if it in CHECK:
                w2[it] = exact.assignment(X, self.Y)[1] / self.W0
            if it in self.show:
                snaps[it] = X.cpu().numpy()
            if it < self.steps:
                t = LN.clock(X.device); v, _ = loss.velocity(X, self.Y); t_step += LN.clock(X.device) - t
                X = X + self.eta * v
        print("%-7s" % name, "traj", " ".join("%d:%.4f" % (c, traj[c]) for c in w2), "| w2", " ".join("%d:%.4f" % x for x in w2.items()),
              "| %.2fs per step" % (t_step / self.steps), flush=True)
        return dict(traj=traj, w2=w2, time_per_step=t_step / self.steps), snaps

    def resume(self, path, case):
        """The result file of an interrupted run of the same case with the same settings, or None."""
        if not os.path.exists(path):
            return None
        R = json.load(open(path))
        if (R["case"], R["settings"]) != (case, self.settings):
            sys.exit("%s was computed for %s with the settings %s: move it away first" % (path, R["case"], R["settings"]))
        return R


def arguments():
    """<case> <out_prefix> [n=10000] [eta=0.1] [steps=100] [seed=0]"""
    a = sys.argv[1:] + [None] * 6
    return a[0], a[1], int(a[2] or 10000), float(a[3] or 0.1), int(a[4] or 100), int(a[5] or 0)
