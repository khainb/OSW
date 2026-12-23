# Optimal Sliced Wasserstein

Code for the paper "Optimal Sliced Wasserstein via Slicing Measures".

Optimal Sliced Wasserstein (OSW) is the tightest lower bound of the Wasserstein distance over all slicing
measures, and it is computed by sorting one-dimensional projections.

```
osw/            the distances (library)
experiments/    the experiments of the paper; scripts call the library and save results
requirements.txt
```

## Installation

```bash
pip install -r requirements.txt
```

The library needs no installation: every script adds the repository root to `sys.path`. A GPU is used when available.

## Quick example

```python
import torch
from osw import suite

X = torch.randn(2000, 10, dtype=torch.float64)
Y = 2.0 * torch.randn(2000, 10, dtype=torch.float64) + 1.0
values, info = suite.evaluate(X, Y, lr_scale=3.0)       # every distance of the paper, one run from one start each
for name, v in values.items():
    print("%-8s %.4f   %.2fs" % (name, v, info["time"][name]))
```

Run it from the root of the repository. `lr_scale` multiplies the learning rate of the nonlinear models; the paper uses 3, and
10 for the dataset distances.

## Protocol

Every optimized distance is one run from one start with a fixed maximal budget, and the value of that run is reported.
A run stops earlier when its value no longer improves.

| Distance | Start | Maximal budget |
|---|---|---|
| max-SW | best direction among the Gaussian frame and the mean difference | 1000 ascent iterations |
| o-OSW, max-d-SW, OSW with d projections | the Gaussian frame | 1000 ascent iterations |
| OSW with more than d projections | a random tight frame | 1000 ascent iterations |
| observable Wasserstein (K = 5 anchors) | K random sample points | 500 Adam steps |
| nonlinear OSW, network with one output | a random network | 500 Adam steps |
| nonlinear OSW with L functions (distance-to-point, network) | as the model with one function | two stages of 500 Adam steps: one function, then all L |

Nonlinear OSW has L = min(2d, 10) projection functions. In dimension above 10 they are trained on the span of the 10
directions of the o-OSW basis with the largest costs, and the other directions stay linear projections. The gradient
flows use the same solvers at every step and continue from the solution of the previous step. SW, d.SW and energy-based
SW use 1000 random directions. The learning rate of Adam has one scale per application, shared by all
distances trained with Adam (`LR_SCALE` in `experiments/common.py`): the one among 1, 3 and 10 with the largest values. The
flows of the losses with a random part are run with three seeds.

## Library (`osw/`)

| Module | Content |
|---|---|
| `suite` | `evaluate(X, Y)`: every distance of the paper on a pair of samples, with its time |
| `flow` | `FlowLoss`: every distance as the loss of a gradient flow, with the same solvers |
| `sliced` | one-dimensional costs by sorting, weights of energy-based SW, Gaussian frame |
| `linear` | max-SW, o-OSW and OSW with linear projections: one projected gradient ascent |
| `nonlinear` | OSW with 1-Lipschitz projection functions and the observable Wasserstein distance: training |
| `distance`, `network` | the two classes of projection functions: distance-to-point functions and 1-Lipschitz networks |
| `otdd` | optimal transport dataset distance and its Euclidean embedding |
| `exact` | exact optimal transport (POT), reference only |

## Data

Data are read from `data/` and are not part of the repository.

| File | Content | How to get it |
|---|---|---|
| `data/shapes/bunny.obj` | triangle mesh of the Stanford Bunny (OBJ) | converted from the Stanford model; exact file from the author |
| `data/shapes/armadillo.pts` | surface points of the Stanford Armadillo, one `x y z` per line | converted from the Stanford model; exact file from the author |
| `data/images/starry_night.jpg` | van Gogh, The Starry Night | any public-domain reproduction |
| `data/images/ste_victoire.jpg` | Cezanne, Mont Sainte-Victoire | any public-domain reproduction |
| `data/images/s3.bmp`, `t3.bmp` | source and target photographs of the pair Houses to Hats (Figure 6) | from the author |
| `data/mnist` | MNIST | `python -c "import torchvision; torchvision.datasets.MNIST('data/mnist', download=True)"` |
| `data/cifar10` | CIFAR-10 | `python -c "import torchvision; torchvision.datasets.CIFAR10('data/cifar10', download=True)"` |

The colors of the images depend on the image files, so another reproduction of a painting gives slightly different numbers.

## Reproducing the paper

```bash
bash experiments/run_all.sh            # every experiment, more than a day on one GPU
bash experiments/run_all.sh B A        # only the listed experiments
bash experiments/run_all.sh figures    # the figures and tables, written to experiments/output
```

`experiments/README.md` lists the script of every figure and table. Running times are
comparable only when the machine does nothing else.

The random seeds are fixed, but the results might change slightly on another GPU or another version of PyTorch.

## Citation

```bibtex
@article{nguyen2026optimal,
  title={Optimal Sliced Wasserstein via Slicing Measures},
  author={Nguyen, Khai},
  year={2026}
}
```
