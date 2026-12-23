"""Figure 9: the number of projections, on one pair of mixtures of three Gaussians in R^10.

OSW_{2,L} for L = 1, ..., m_d: for L < d, the ascent starts at the L rows of the o-OSW basis with the largest costs; for
L >= d, as in osw/suite.py.  Nonlinear OSW with L functions for L <= d.
Usage: python -I simulation/num_projections.py <out_json> [n=10000] [d=10]
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import N, LR_SCALE, exact_w2, save, to_device
from osw import linear as LN, sliced as S, suite
from osw.nonlinear import Slicer
from pairs import mixtures

out = sys.argv[1]
n = int(sys.argv[2]) if len(sys.argv) > 2 else N
d = int(sys.argv[3]) if len(sys.argv) > 3 else 10
X, Y = (to_device(Z) for Z in mixtures(d, n))
W, tW = exact_w2(X, Y)
ref, _ = suite.evaluate(X, Y, methods=("SW", "EBSW", "dSW", "maxSW", "maxdSW", "oOSW", "Obs"), lr_scale=LR_SCALE["mixtures"])
frame, lip = S.gaussian_frame(X, Y), LN.smoothness(X, Y)
basis = suite.o_osw(X, Y, frame, lip)["A"]
linear = {}
for L in sorted({1, 2, d // 2, d, 3 * d // 2, 2 * d, 3 * d, d * (d + 1) // 2}):
    if L < d:
        r = LN.ascent(X, Y, suite.top_rows(basis, X, Y, L)[0], LN.to_ball if L > 1 else LN.to_sphere, lip)
    elif L == d:
        r = suite.o_osw(X, Y, frame, lip, LN.to_ball)
    else:
        r = suite.osw_more(X, Y, L, lip)
    linear[L] = dict(value=r["value"], iters=r["iters"])
    print("linear L=%d %.4f (%d iterations)" % (L, r["value"] / W, r["iters"]), flush=True)
nonlinear = dict(dist={}, net={})
for cls in nonlinear:
    for L in sorted({1, 2, d // 2, d}):
        v, steps, _ = Slicer(cls, L, lr_scale=LR_SCALE["mixtures"]).fit(X, Y)
        nonlinear[cls][L] = dict(value=v, steps=steps)
        print("%s L=%d %.4f (%d steps)" % (cls, L, v / W, steps), flush=True)
save(out, dict(d=d, n=n, W2=W, time_W2=tW, ref=ref, linear=linear, nonlinear=nonlinear))
