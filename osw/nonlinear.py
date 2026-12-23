r"""OSW with nonlinear projection functions and the observable Wasserstein distance.

A map G = (G_1, ..., G_L): R^d -> R^L that is 1-Lipschitz for the Euclidean norms gives a lower bound,

    sum_l W_2^2(G_l # mu, G_l # nu) <= W_2^2(mu, nu),

and it is trained to maximize the left-hand side.  Two classes: "dist" (distance.py; L = 1 is the observable Wasserstein
distance) and "net" (network.py).

Training, the same in every application.  The samples are centred and scaled to unit mean squared norm (a flow keeps the
centring and the scale of its first step).  The model with one function is trained first; for L > 1, L - 1 functions are then
added and all are trained together.  Each stage is Adam, stopped when the value has not improved by more than RTOL
(relative) in PATIENCE checks in a row (one check every CHECK steps), or after max_steps steps.  In a flow, the first step
has both stages, and every later step continues from the previous model, and from the moments of Adam, with one stage.

The random starts are drawn in the default dtype of torch, so they depend on torch.set_default_dtype.
"""
import torch

from .distance import DistanceFunctions
from .network import NetworkFunctions

MAX_STEPS, RTOL, CHECK, PATIENCE = 500, 1e-3, 50, 4
K_ANCHORS = 5


def train(model, X, Y, max_steps):
    """One stage of Adam; the model keeps its state at the last improvement of more than RTOL.  Returns (value, steps, converged)."""
    with torch.no_grad():
        best = float(model.value(X, Y))
    state, calm, step = model.state(), 0, 0
    model.prepare(X, Y)
    while calm < PATIENCE and step < max_steps:
        for _ in range(CHECK):
            model.step()
        step += CHECK
        with torch.no_grad():
            v = float(model.value(X, Y))
        if v > best * (1 + RTOL):
            best, state, calm = v, model.state(), 0
        else:
            calm += 1
    model.load(state)
    return best, step, calm >= PATIENCE


class Slicer:
    """L projection functions of class cls ("dist" or "net").  fit(X, Y) trains them on a pair of samples: the first call
    starts the model, the next ones continue from it."""

    def __init__(self, cls, L, seed=0, lr_scale=1.0):
        assert cls in ("dist", "net"), cls
        self.cls, self.L, self.seed, self.lr_scale, self.model, self.norm = cls, L, seed, lr_scale, None, None

    def _scaled(self, X, Y):
        if self.norm is None:
            Z = torch.cat([X, Y]); c = Z.mean(0, keepdim=True)
            self.norm = (c, float(((Z - c) ** 2).sum(1).mean().sqrt().clamp_min(1e-12)))
        c, sc = self.norm
        return (X - c) / sc, (Y - c) / sc

    def fit(self, X, Y, max_steps=MAX_STEPS):
        """Returns (value, steps, converged).  X and Y have the same size, which is fixed for a network."""
        assert X.shape == Y.shape, "X and Y must have the same shape"
        X, Y = self._scaled(X, Y)
        first = 0
        if self.model is None:
            Z, g = torch.cat([X, Y]), torch.Generator().manual_seed(self.seed)
            self.model = DistanceFunctions.start(Z, K_ANCHORS, g) if self.cls == "dist" else NetworkFunctions.start(X, Y, self.seed)
            self.model.set_optimizer(self.lr_scale)
            if self.L > 1:
                _, first, _ = train(self.model, X, Y, max_steps)
                self.model = self.model.expand(Z, self.L, g) if self.cls == "dist" else self.model.expand(X.shape[1], self.L, self.seed)
                self.model.set_optimizer(self.lr_scale)
        v, steps, converged = train(self.model, X, Y, max_steps)
        return v * self.norm[1] ** 2, first + steps, converged

    def velocity(self, X, Y, max_steps=MAX_STEPS):
        """Fit at the current particles X, then the velocity -(n/2) grad_X of the value.  Returns (velocity, value)."""
        v, _, _ = self.fit(X, Y, max_steps)
        X = X.detach().requires_grad_(True)
        gx, = torch.autograd.grad(self.model.value(*self._scaled(X, Y)) * self.norm[1] ** 2, X)
        return -(len(X) / 2) * gx, v
