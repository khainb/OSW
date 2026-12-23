"""Distances with linear projections: max-SW, o-OSW (= d * max-d-SW) and OSW_{2,L}.

    maximize sum_l W_2^2(a_l # mu, a_l # nu) over the rows a_l of A (L, d), with
        max-SW      L = 1, ||a|| = 1                    (to_sphere)
        o-OSW       L = d, A orthogonal                 (to_orthogonal)
        OSW_{2,L}   ||A||_op <= 1                       (to_ball)

All of them use one projected gradient ascent with backtracking (ascent), from one start.
"""
import time

import torch

from . import sliced as S

MAX_ITER, RTOL, PATIENCE = 1000, 1e-5, 5
K_OPT = 200           # for d > K_OPT the frame methods are optimized in the span of K_OPT directions (see suite)


def clock(device):
    """Wall clock after the pending GPU work has finished."""
    if str(device).startswith("cuda"):
        torch.cuda.synchronize(device)
    return time.perf_counter()


# ---- projections onto the three feasible sets
def _svd(A):          # small dense SVDs are much faster on the CPU
    return (Z.to(A.device) for Z in torch.linalg.svd(A.cpu(), full_matrices=False))


def to_sphere(A):
    return A / A.norm(dim=-1, keepdim=True).clamp_min(1e-300)


def to_orthogonal(A):
    U, _, Vh = _svd(A)
    return U @ Vh


def to_ball(A):
    U, s, Vh = _svd(A)
    return (U * s.clamp(max=1.0)) @ Vh


# ---- ascent
def value_and_gradient(A, X, Y):
    """sum_l W_2^2(a_l # mu, a_l # nu) and its gradient in A (closed form through the sorts)."""
    px, ix = torch.sort(X @ A.T, 0)
    py, iy = torch.sort(Y @ A.T, 0)
    r = px - py
    Rx, Ry = torch.zeros_like(r).scatter_(0, ix, r), torch.zeros_like(r).scatter_(0, iy, r)
    return float((r * r).mean(0).sum()), (2.0 / len(X)) * (Rx.T @ X - Ry.T @ Y)


def smoothness(X, Y):
    """Inverse of the first step size: 4 * largest eigenvalue of the pooled covariance."""
    Z = torch.cat([X - X.mean(0), Y - Y.mean(0)])
    return 4 * float(torch.linalg.eigvalsh(Z.T @ Z / len(Z)).max())


def ascent(X, Y, A0, project, lip, max_iter=MAX_ITER):
    """Projected gradient ascent from A0.  A step that decreases the value is halved and tried again; after an accepted
    step the step size is multiplied by 1.5.  Stops after PATIENCE iterations in a row with a relative improvement of at
    most RTOL, or after max_iter iterations.  Returns dict(value, A, iters, converged)."""
    A = project(A0.clone())
    val, G = value_and_gradient(A, X, Y)
    s, calm, it = 1.0 / max(lip, 1e-12), 0, 0
    while True:
        An = project(A + s * G)
        vn, Gn = value_and_gradient(An, X, Y)
        tiny = s < 1e-16
        if vn < val and not tiny:
            s *= 0.5
            continue
        gain = vn - val
        if vn >= val:
            A, val, G = An, vn, Gn
        it += 1
        calm = calm + 1 if gain <= RTOL * max(abs(val), 1e-12) else 0
        if calm >= PATIENCE or tiny:
            return dict(value=val, A=A, iters=it, converged=True)
        if it >= max_iter:
            return dict(value=val, A=A, iters=it, converged=False)
        s *= 1.5


# ---- starts
def start_direction(X, Y, frame):
    """Start of max-SW: the direction with the largest cost among the Gaussian frame and the mean difference."""
    dm = X.mean(0) - Y.mean(0)
    D = torch.cat([frame, (dm / dm.norm())[None]]) if float(dm.norm()) > 0 else frame
    return D[S.slice_costs(D, X, Y).argmax()][None]


def tight_frame(L, d, seed, device):
    """Start of OSW_{2,L} with L > d: a random L x d matrix with A^T A = I."""
    g = torch.Generator().manual_seed(seed + 7919 * L)
    return to_orthogonal(torch.randn(L, d, generator=g, dtype=S.DT)).to(device)
