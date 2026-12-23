r"""Optimal transport dataset distance (Alvarez-Melis and Fusi, 2020) and its Euclidean embedding.

Ground cost between labelled points: c((x, y), (x', y')) = ||x - x'||^2 / 2 + W_2^2(alpha_y, alpha_y') / 2, with alpha_y the
empirical measure of the class y.  Embedding: a(x, y) = (x, e(y)) / sqrt(2), where the distances ||e(y) - e(y')|| are the
sums over an orthonormal basis of the one-dimensional W_2^2 between the classes (at most W_2^2(alpha_y, alpha_y')), and e comes
from classical multidimensional scaling.  Every sliced distance between embedded samples is then a lower bound of OTDD (both squared).
"""
import numpy as np
import torch

from . import exact
from .sliced import DT


def _w2_1d(P, Q):
    """Sum over the columns of W_2^2 between the empirical measures of P (n, D) and Q (m, D), sorted columns."""
    n, m, dev = len(P), len(Q), P.device
    t = torch.unique(torch.cat([torch.arange(n + 1, dtype=DT, device=dev) / n, torch.arange(m + 1, dtype=DT, device=dev) / m]))
    w, mid = t[1:] - t[:-1], (t[1:] + t[:-1]) / 2
    i, j = torch.clamp((mid * n).long(), max=n - 1), torch.clamp((mid * m).long(), max=m - 1)
    return (w[:, None] * (P[i] - Q[j]) ** 2).sum(0).sum()


def _classes(X1, y1, X2, y2):
    (c1, I1), (c2, I2) = torch.unique(y1, return_inverse=True), torch.unique(y2, return_inverse=True)
    return [X1[I1 == k] for k in range(len(c1))], [X2[I2 == k] for k in range(len(c2))], I1, I2


def distance(X1, y1, X2, y2):
    """Exact squared OTDD, i.e. the optimal cost for c, between two labelled samples."""
    K1, K2, I1, I2 = _classes(X1, y1, X2, y2)
    W = torch.tensor([[exact.cost(torch.cdist(a, b) ** 2) for b in K2] for a in K1], dtype=DT, device=X1.device)
    return exact.cost(torch.cdist(X1, X2) ** 2 / 2 + W[I1][:, I2] / 2)


def embed(X1, y1, X2, y2):
    """The embedded samples (a(x, y)) of the two data sets."""
    K1, K2, I1, I2 = _classes(X1, y1, X2, y2)
    classes = K1 + K2; K = len(classes)
    U = torch.linalg.eigh(torch.stack([torch.atleast_2d(torch.cov(c.T)) for c in classes if len(c) > 1]).mean(0))[1]
    P = [torch.sort(c @ U, 0).values for c in classes]
    D2 = torch.zeros(K, K, dtype=DT, device=X1.device)
    for a in range(K):
        for b in range(a + 1, K):
            D2[a, b] = D2[b, a] = _w2_1d(P[a], P[b])
    J = torch.eye(K, dtype=DT, device=X1.device) - 1.0 / K
    w, V = torch.linalg.eigh(-0.5 * J @ D2 @ J)
    E = V * w.clamp_min(0).sqrt()
    return torch.cat([X1, E[:len(K1)][I1]], 1) / np.sqrt(2), torch.cat([X2, E[len(K1):][I2]], 1) / np.sqrt(2)
