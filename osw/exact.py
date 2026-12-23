"""Exact optimal transport (network simplex of POT, on the CPU).  Reference only: never used inside a sliced distance."""
import numpy as np
import ot
import torch

MAX_ITER = 50_000_000


def w2(X, Y):
    """Exact W_2^2 between two samples (torch or numpy, uniform weights), cost matrix included."""
    X, Y = (Z.cpu().numpy() if torch.is_tensor(Z) else Z for Z in (X, Y))
    return float(ot.emd2(ot.unif(len(X)), ot.unif(len(Y)), ot.dist(X, Y), numItermax=MAX_ITER))


def assignment(X, Y):
    """Optimal assignment sigma between two samples of the same size, and W_2^2 = mean_i ||X_i - Y_sigma(i)||^2."""
    a = np.full(len(X), 1 / len(X))
    plan = ot.emd(a, a, ot.dist(X.cpu().numpy(), Y.cpu().numpy()), numItermax=MAX_ITER)
    sigma = torch.as_tensor(plan.argmax(1), device=X.device)
    return sigma, float(((X - Y[sigma]) ** 2).sum(1).mean())


def cost(C):
    """Optimal transport cost of a cost matrix (torch) with uniform weights."""
    return float(ot.emd2(ot.unif(C.shape[0]), ot.unif(C.shape[1]), C.cpu().numpy(), numItermax=MAX_ITER))
