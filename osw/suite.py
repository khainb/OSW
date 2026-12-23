r"""evaluate(X, Y): every distance of the paper on a pair of samples of the same size (torch, float64), with its time.

    SW, EBSW, dSW   SW_DIRS random directions, the same for the three (dSW = d * SW)
    maxSW, maxdSW   max-SW, max-d-SW (= o-OSW / d)
    Obs             observable Wasserstein distance: one distance-to-point function with K = 5 anchors
    oOSW            o-OSW, an orthonormal basis
    OSW_d, OSW_2d, OSW_md      OSW with d, 2d and m_d = d(d+1)/2 linear projections; OSW_md only for 4 <= d <= MD_MAX,
                    and OSW_2d has d + K_OPT projections for d > K_OPT = 200 (see below)
    OSWdist, OSWnet            OSW with several distance-to-point functions, or a network with several outputs
    OSWnet1                    OSW with a network with one output

All values are squared distances.  Every optimized distance is ONE run from ONE start, and the value of that run is
returned.  Starts: max-SW the best direction of the Gaussian frame and the mean difference; o-OSW and OSW_d the Gaussian
frame; OSW_2d and OSW_md a random tight frame; the nonlinear models random (nonlinear.py).

High dimension.  OSWdist and OSWnet have n_functions(d) = min(2d, K_NL) functions.  For d > K_NL they act on the K_NL
directions of the o-OSW basis with the largest costs, and the other d - K_NL directions stay linear projections.  For
d > linear.K_OPT the ascents of o-OSW and OSW work in the same way on K_OPT directions of the Gaussian frame.

The time of a distance includes what it is started from.
"""
import torch

from . import linear as LN, sliced as S
from .nonlinear import MAX_STEPS, Slicer

SW_DIRS, MD_MAX, K_NL = 1000, 10, 10
LINEAR = ("maxSW", "maxdSW", "oOSW", "OSW_d", "OSW_2d", "OSW_md")
NONLINEAR = ("Obs", "OSWdist", "OSWnet1", "OSWnet")
ALL = ("SW", "EBSW", "dSW") + LINEAR + NONLINEAR


def n_functions(d):
    """Number of nonlinear projection functions of OSWdist and OSWnet."""
    return min(2 * d, K_NL)


def top_rows(B, X, Y, k):
    """The k rows of the orthonormal basis B with the largest costs, and the sum of the costs of the other rows."""
    f = S.slice_costs(B, X, Y)
    top = torch.argsort(f, descending=True)[:k]
    return B[top], float(f.sum() - f[top].sum())


def osw_more(X, Y, L, lip, seed=0, max_iter=LN.MAX_ITER):
    """OSW_{2,L} with L > d from a random tight frame."""
    return LN.ascent(X, Y, LN.tight_frame(L, X.shape[1], seed, X.device), LN.to_ball, lip, max_iter)


def o_osw(X, Y, frame, lip, project=LN.to_orthogonal, max_iter=LN.MAX_ITER):
    """o-OSW (or OSW_{2,d} with project=to_ball) from the Gaussian frame; "A" is the full d x d matrix."""
    d = X.shape[1]
    f = S.slice_costs(frame, X, Y)
    order = torch.argsort(f, descending=True)
    top, rest = order[:LN.K_OPT], order[LN.K_OPT:].sort().values
    B = frame[top]
    r = LN.ascent(X @ B.T, Y @ B.T, torch.eye(len(B), dtype=S.DT, device=X.device), project, lip, max_iter)
    r["value"] += float(f.sum() - f[top].sum())
    r["A"] = torch.cat([r["A"] @ B, frame[rest]]) if d > len(B) else r["A"] @ B
    return r


def evaluate(X, Y, seed=0, methods=ALL, lr_scale=1.0, max_iter=LN.MAX_ITER, max_steps=MAX_STEPS):
    """Returns (values, info): info has dict(time, iters, converged) per distance.  lr_scale multiplies the learning
    rates of Adam; max_iter and max_steps are the budgets of an ascent and of a training stage."""
    if X.shape != Y.shape or len(X) < 2 or X.dtype != S.DT or Y.dtype != S.DT:
        raise ValueError("X and Y must be float64 tensors of the same shape (n, d), n >= 2")
    if set(methods) - set(ALL):
        raise ValueError("unknown methods: %s" % sorted(set(methods) - set(ALL)))
    X, Y = X.detach(), Y.detach()
    dev, d = X.device, X.shape[1]
    values, info = {}, dict(time={}, iters={}, converged={})

    def put(name, value, time, iters=0, converged=True):
        if name in methods:
            values[name] = float(value); info["time"][name] = time; info["iters"][name] = iters; info["converged"][name] = converged

    def timed(f):
        t = LN.clock(dev); r = f()
        return r, LN.clock(dev) - t

    if {"SW", "EBSW", "dSW"} & set(methods):
        def slices():
            f = S.slice_costs(S.random_directions(SW_DIRS, d, torch.Generator().manual_seed(seed), dev), X, Y)
            return float(f.mean()), float((S.ebsw_weights(f) * f).sum())
        (sw, ebsw), t = timed(slices)
        put("SW", sw, t); put("EBSW", ebsw, t); put("dSW", d * sw, t)

    high = d > K_NL and bool({"OSWdist", "OSWnet"} & set(methods))
    if high or set(LINEAR) & set(methods):
        (frame, lip), t0 = timed(lambda: (S.gaussian_frame(X, Y), LN.smoothness(X, Y)))
        if "maxSW" in methods:
            r, t = timed(lambda: LN.ascent(X, Y, LN.start_direction(X, Y, frame), LN.to_sphere, lip, max_iter))
            put("maxSW", r["value"], t0 + t, r["iters"], r["converged"])
        if high or {"oOSW", "maxdSW"} & set(methods):
            orth, t = timed(lambda: o_osw(X, Y, frame, lip, max_iter=max_iter)); t_orth = t0 + t
            put("oOSW", orth["value"], t_orth, orth["iters"], orth["converged"])
            put("maxdSW", orth["value"] / d, t_orth, orth["iters"], orth["converged"])
        if "OSW_d" in methods:
            r, t = timed(lambda: o_osw(X, Y, frame, lip, LN.to_ball, max_iter))
            put("OSW_d", r["value"], t0 + t, r["iters"], r["converged"])
        Xs, Ys, rest = X, Y, 0.0
        if d > LN.K_OPT:
            B, rest = top_rows(frame, X, Y, LN.K_OPT); Xs, Ys = X @ B.T, Y @ B.T
        md = d * (d + 1) // 2
        for name, L in (("OSW_2d", 2 * Xs.shape[1]), ("OSW_md", md if d <= MD_MAX and md > 2 * d else None)):
            if L and name in methods:
                r, t = timed(lambda: osw_more(Xs, Ys, L, lip, seed, max_iter))
                put(name, r["value"] + rest, t0 + t, r["iters"], r["converged"])

    def fit(name, cls, L, Xb, Yb, rest=0.0, t0=0.0):
        if name in methods:
            (v, steps, converged), t = timed(lambda: Slicer(cls, L, seed, lr_scale).fit(Xb, Yb, max_steps))
            put(name, v + rest, t0 + t, steps, converged)

    fit("Obs", "dist", 1, X, Y)
    fit("OSWnet1", "net", 1, X, Y)
    Xb, Yb, rest, t0 = X, Y, 0.0, 0.0
    if high:
        B, rest = top_rows(orth["A"], X, Y, K_NL); Xb, Yb, t0 = X @ B.T, Y @ B.T, t_orth
    fit("OSWdist", "dist", n_functions(d), Xb, Yb, rest, t0)
    fit("OSWnet", "net", n_functions(d), Xb, Yb, rest, t0)
    return values, info
