"""Figure 10: running time on two mixtures of three Gaussians in R^d, d in {10, 50}.
Exact W_2^2 is computed for n <= 10000 (the cost matrix of n = 100000 does not fit in memory).  Needs an idle machine.

Usage: python -I timing/run_time.py <out_json> [reps=3] [n_max=100000]
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import LR_SCALE, exact_w2, load, save, to_device, warm_up
from osw import suite
from pairs import mixtures

out = sys.argv[1]
reps = int(sys.argv[2]) if len(sys.argv) > 2 else 3
n_max = int(sys.argv[3]) if len(sys.argv) > 3 else 100000
records = load(out)
done = {(r["n"], r["d"], r["rep"]) for r in records}
for d in (10, 50):
    warm_up(d)
    for n in (1000, 10000, 100000):
        for rep in range(reps):
            if n > n_max or (n, d, rep) in done:
                continue
            X, Y = (to_device(Z) for Z in mixtures(d, n, 100 + 2 * rep))
            v, info = suite.evaluate(X, Y, seed=rep, lr_scale=LR_SCALE["mixtures"])
            if n <= 10000:
                v["W2"], info["time"]["W2"] = exact_w2(X, Y)
            records.append(dict(n=n, d=d, rep=rep, value=v, **info)); save(out, records)
            print(n, d, rep, " ".join("%s %.2fs" % kv for kv in info["time"].items()), flush=True)
