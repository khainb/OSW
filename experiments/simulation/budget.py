"""Figure 11: tightness against time.  Every optimized distance with several budgets on every fifth pair of the family.
The budget of the nonlinear models is the number of Adam steps per training stage.

Usage: python -I simulation/budget.py <d> <out_json> [n=10000]
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import N, LR_SCALE, exact_w2, load, save, to_device, warm_up
from osw import suite
from pairs import family

ITERATIONS, STEPS = (20, 50, 100, 200, 500, 1000), (100, 200, 500, 1000, 2000)
d, out = int(sys.argv[1]), sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else N
records = load(out, d=d, n=n)
warm_up(d)
for i, (kind, X, Y) in enumerate(family(d, n)[::5]):
    if i < len(records):
        continue
    X, Y = to_device(X), to_device(Y)
    W, tW = exact_w2(X, Y)
    r = dict(pair=5 * i, kind=kind, d=d, n=n, W2=W, time_W2=tW, linear={}, nonlinear={})
    for part, methods, budgets, name in (("linear", suite.LINEAR, ITERATIONS, "max_iter"), ("nonlinear", suite.NONLINEAR, STEPS, "max_steps")):
        for b in budgets:
            v, info = suite.evaluate(X, Y, methods=methods, lr_scale=LR_SCALE["mixtures"], **{name: b})
            r[part][str(b)] = dict(values=v, time=info["time"], iters=info["iters"])
    records.append(r); save(out, records)
    print(i, kind, "exact %.1fs" % tW, {k: round(x / W, 3) for p, b in (("linear", "1000"), ("nonlinear", "500")) for k, x in r[p][b]["values"].items()}, flush=True)
