"""Shared by the experiments: the device, the learning-rate scales, the exact reference with its time, the warm-up."""
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch  # noqa: E402
from osw import exact, suite  # noqa: E402

N = 10_000                                             # samples per measure
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# scale of the learning rate of Adam, one per application, the same for every model: the best of 1, 3, 10
LR_SCALE = dict(flow2d=3.0, shapes=3.0, color=3.0, mixtures=3.0, otdd=10.0)


def to_device(a):
    return torch.as_tensor(a, dtype=torch.float64, device=DEVICE)


def exact_w2(X, Y):
    """Exact W_2^2 and its time, cost matrix included."""
    t = time.perf_counter()
    W = exact.w2(X, Y)
    return W, time.perf_counter() - t


def warm_up(d):
    """Run every solver once on a small pair, so that the first timed pair does not pay for the start of the GPU."""
    from pairs import mixtures
    X, Y = (to_device(Z) for Z in mixtures(d, 256))
    suite.evaluate(X, Y, max_iter=5, max_steps=50)


def load(path, **expected):
    """The records of an interrupted run (an empty list if there is none).  Stops if a record has other settings."""
    records = json.load(open(path)) if os.path.exists(path) else []
    for r in records:
        other = {k: r[k] for k, v in expected.items() if k in r and r[k] != v}
        if other:
            sys.exit("%s was computed with other settings %s: move it away first" % (path, other))
    return records


def save(path, records):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(str(path) + ".tmp", "w") as f:          # an interrupted save leaves the old file
        json.dump(records, f)
    os.replace(str(path) + ".tmp", path)
