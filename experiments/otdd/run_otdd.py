"""Table 4: optimal transport dataset distance (OTDD) between subsets of MNIST or CIFAR-10.

Twelve pairs of labelled subsets with 500 to 2000 samples, alternately with the same and with random class proportions.
Every distance is computed on the embedded samples (osw/otdd.py), and the exact OTDD is the reference.
Usage: python -I otdd/run_otdd.py <MNIST|CIFAR10> <data_root> <out_json> [n_pairs=12] [pca_dim=0 (no PCA)]
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
import torchvision
from common import DEVICE, LR_SCALE, load, save, to_device
from osw import exact, otdd, suite

name, root, out = sys.argv[1:4]
n_pairs = int(sys.argv[4]) if len(sys.argv) > 4 else 12
pca_dim = int(sys.argv[5]) if len(sys.argv) > 5 else 0

ds = dict(MNIST=torchvision.datasets.MNIST, CIFAR10=torchvision.datasets.CIFAR10)[name](root, train=True, download=False)
if name == "MNIST":
    X, y = ds.data.float().div(255).sub(0.1307).div(0.3081).reshape(len(ds), -1), ds.targets
else:
    X, y = torch.tensor(ds.data).float().div(255), torch.tensor(ds.targets)
    X = ((X - torch.tensor([0.4914, 0.4822, 0.4465])) / torch.tensor([0.2470, 0.2435, 0.2616])).permute(0, 3, 1, 2).reshape(len(ds), -1)
if pca_dim:
    torch.manual_seed(0)
    X = X - X.mean(0)
    X = X @ torch.pca_lowrank(X, q=pca_dim, center=False, niter=4)[2]

g, labels = np.random.default_rng(0), y.numpy()


def subsets(k):
    """The indices of the two subsets of pair k (even: random subsets; odd: random class proportions)."""
    n = int(g.choice([500, 1000, 1500, 2000]))
    perm = g.permutation(len(X))
    if k % 2 == 0:
        return perm[:n], perm[n:2 * n]
    used, idx = np.zeros(len(X), bool), []
    for _ in range(2):
        counts = np.maximum(np.round(g.dirichlet(np.ones(10)) * n).astype(int), 30)
        counts[np.argmax(counts)] += n - counts.sum()
        sel = []
        for c in range(10):
            i = perm[(labels[perm] == c) & (~used[perm])][:counts[c]]
            used[i] = True
            sel.append(i)
        idx.append(np.concatenate(sel))
    m = min(len(i) for i in idx)
    return idx[0][:m], idx[1][:m]


records = load(out, dataset=name, pca_dim=pca_dim)
for k in range(n_pairs):
    i, j = subsets(k)                                  # drawn also for the finished pairs, to keep the random stream
    if k < len(records):
        continue
    data = to_device(X[i]), y[i].to(DEVICE), to_device(X[j]), y[j].to(DEVICE)
    W = otdd.distance(*data)
    A, B = otdd.embed(*data)
    v, info = suite.evaluate(A, B, methods=[m for m in suite.ALL if m != "OSW_md"], lr_scale=LR_SCALE["otdd"])
    records.append(dict(dataset=name, pca_dim=pca_dim, pair=k, kind="imbalanced" if k % 2 else "iid", n=len(i), d=A.shape[1], OTDD=W, W2_aug=exact.w2(A, B), values=v, **info))
    save(out, records)
    print(k, len(i), "OTDD %.2f |" % W, " ".join("%s %.4f" % (m, v[m] / W) for m in v), flush=True)
