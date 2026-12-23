"""Tables 2 and 3: tightness, rank agreement with W_2^2 and time of every distance on the family of 50 pairs in R^d.

Usage: python -I simulation/tightness.py <d> <out_json> [n=10000] [n_pairs=50]
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import N, LR_SCALE, exact_w2, load, save, to_device, warm_up
from osw import suite
from pairs import family

d, out = int(sys.argv[1]), sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else N
n_pairs = int(sys.argv[4]) if len(sys.argv) > 4 else 50
records = load(out, d=d, n=n)
warm_up(d)
for i, (kind, X, Y) in enumerate(family(d, n)[:n_pairs]):
    if i < len(records):
        continue
    X, Y = to_device(X), to_device(Y)
    W, tW = exact_w2(X, Y)
    v, info = suite.evaluate(X, Y, lr_scale=LR_SCALE["mixtures"])
    records.append(dict(pair=i, kind=kind, d=d, n=n, W2=W, time_W2=tW, values=v, **info)); save(out, records)
    print("%2d %-12s exact %.1fs |" % (i, kind, tW), " ".join("%s %.3f (%.1fs)" % (k, v[k] / W, info["time"][k]) for k in v), flush=True)
