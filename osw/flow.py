r"""Every distance as the loss of a gradient flow X <- X + eta v, v = -(n/2) grad_X loss(X, Y).

The loss is solved again at every step with the solvers and budgets of suite.evaluate.  The first step uses the same start
as a fixed pair; every later step starts from the solution of the previous one.  SW, dSW and EBSW draw new directions at
every step.

    sw, ebsw, dsw, maxsw, maxdsw, obs, oosw     the baselines, as in suite
    oswd, osw                                   OSW with d and with m_d = d(d+1)/2 linear projections
    nl, obsnet, nlnet                           OSWdist, OSWnet1, OSWnet of suite
"""
import torch

from . import linear as LN, sliced as S
from .nonlinear import Slicer
from .suite import SW_DIRS, n_functions

LOSSES = ("sw", "ebsw", "dsw", "maxsw", "maxdsw", "obs", "oosw", "oswd", "osw", "nl", "obsnet", "nlnet")
RANDOM = ("sw", "ebsw", "dsw", "osw", "obs", "nl", "obsnet", "nlnet")       # random start or random directions
PROJECT = dict(maxsw=LN.to_sphere, oosw=LN.to_orthogonal, maxdsw=LN.to_orthogonal, oswd=LN.to_ball, osw=LN.to_ball)


class FlowLoss:
    def __init__(self, name, d, seed=0, lr_scale=1.0):
        self.name, self.d, self.seed, self.A = name, d, seed, None
        self.g = torch.Generator().manual_seed(seed)
        L = n_functions(d)
        model = dict(obs=("dist", 1), nl=("dist", L), obsnet=("net", 1), nlnet=("net", L)).get(name)
        self.model = Slicer(*model, seed, lr_scale) if model else None

    def _start(self, X, Y):
        if self.name == "osw":
            return LN.tight_frame(self.d * (self.d + 1) // 2, self.d, self.seed, X.device)
        frame = S.gaussian_frame(X, Y)
        return LN.start_direction(X, Y, frame) if self.name == "maxsw" else frame

    def velocity(self, X, Y):
        """(velocity, value) at the particles X against the target Y."""
        if self.model:
            return self.model.velocity(X, Y)
        Xr = X.detach().requires_grad_(True)
        if self.name in ("sw", "dsw", "ebsw"):
            f = S.slice_costs(S.random_directions(SW_DIRS, self.d, self.g, X.device), Xr, Y)
            val = S.ebsw_weights(f) @ f if self.name == "ebsw" else f.mean() * (self.d if self.name == "dsw" else 1)
        else:
            A0 = self._start(X, Y) if self.A is None else self.A
            self.A = LN.ascent(X, Y, A0, PROJECT[self.name], LN.smoothness(X, Y))["A"]
            val = S.slice_costs(self.A, Xr, Y).sum() / (self.d if self.name == "maxdsw" else 1)
        gx, = torch.autograd.grad(val, Xr)
        return -(len(X) / 2) * gx, float(val)
