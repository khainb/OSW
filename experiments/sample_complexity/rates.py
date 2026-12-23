"""Figures 7 and 8: sample complexity of every distance between two independent samples of size n.

    null     mu = nu = N(0, I_d)
    shift    mu = N(0, I_d), nu = N(0, diag(s_1^2, ..., s_d^2)), s_i geometric from 0.5 to 2; W_2^2 = sum_i (1 - s_i)^2
The nonlinear models are run on the first reps_nl repetitions.
Usage: python -I sample_complexity/rates.py <null|shift> <d> <out_json> [reps=10] [reps_nl=5] [n_max=10000]
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from common import DEVICE, LR_SCALE, load, save
from osw import exact, suite

setting, d, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
reps, reps_nl, n_max = (int(sys.argv[k]) if len(sys.argv) > k else v for k, v in ((4, 10), (5, 5), (6, 10000)))
s = dict(null=torch.ones(d, dtype=torch.float64), shift=torch.tensor(np.geomspace(0.5, 2.0, d)))[setting]
records = [r for r in load(out, setting=setting, d=d) if r["rep"] >= reps_nl or "Obs" in r["values"]]
done = {(r["n"], r["rep"]) for r in records}
for n in [n for n in (100, 300, 1000, 3000, 10000) if n <= n_max]:
    for rep in range(reps):
        if (n, rep) in done:
            continue
        g = torch.Generator().manual_seed(dict(null=7_000_000, shift=9_000_000)[setting] + 10_000 * d + 100 * rep + n)
        X = torch.randn(n, d, generator=g, dtype=torch.float64).to(DEVICE)
        Y = (torch.randn(n, d, generator=g, dtype=torch.float64) * s).to(DEVICE)
        methods = [m for m in suite.ALL if rep < reps_nl or m not in suite.NONLINEAR]
        v, info = suite.evaluate(X, Y, seed=rep, methods=methods, lr_scale=LR_SCALE["mixtures"])
        v["W2_emp"] = exact.w2(X, Y)
        records.append(dict(setting=setting, d=d, n=n, rep=rep, pop=float(((1 - s) ** 2).sum()), values=v, iters=info["iters"],
                            converged=info["converged"])); save(out, records)
        print(setting, d, n, rep, " ".join("%s %.4f" % kv for kv in v.items()), flush=True)
