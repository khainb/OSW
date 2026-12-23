r"""1-Lipschitz networks G: R^d -> R^L: DEPTH linear layers with nearly orthonormal weights (Bjorck iterations), and GroupSort
activations (sort within pairs of features).

Training uses the orthonormal weights as they are.  Every reported value and every gradient of a flow divides the output by
the product of the exact spectral norms of the layers, so that G is 1-Lipschitz whatever the accuracy of the iterations.
Adam runs in float32 (GPUs are slow in float64); the values are computed with the same weights in the precision of the data.
"""
import copy
import math

import torch
import torch.nn as nn

DEPTH, WIDTH, BJORCK, LR = 3, 64, 20, 3e-4


class Layer(nn.Module):
    def __init__(self, d_in, d_out, g):
        super().__init__()
        self.weight = nn.Parameter((torch.randn(d_out, d_in, generator=g) / math.sqrt(d_in)).float())
        self.bias = nn.Parameter(torch.zeros(d_out, dtype=torch.float32))

    def orthonormal(self):
        W = self.weight / (self.weight.norm() + 1e-30)
        for _ in range(BJORCK):
            W = 1.5 * W - 0.5 * (W @ (W.T @ W) if W.shape[0] >= W.shape[1] else (W @ W.T) @ W)
        return W


class LipschitzNet(nn.Module):
    def __init__(self, d, L, seed, width=WIDTH):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        dims = [d] + [width] * (DEPTH - 1) + [L]
        self.layers = nn.ModuleList([Layer(p, q, g) for p, q in zip(dims, dims[1:])])

    def forward(self, h):
        bound = 1.0
        for k, layer in enumerate(self.layers):
            if k:
                a, b = h[..., 0::2], h[..., 1::2]
                h = torch.cat([torch.maximum(a, b), torch.minimum(a, b)], dim=-1)
            W = layer.orthonormal()
            h = h @ W.T + layer.bias
            if not self.training:
                bound = bound * torch.linalg.matrix_norm(W, ord=2)
        return h if self.training else h / (bound * (1.0 + (1e-12 if h.dtype == torch.float64 else 1e-5)))


def cost(PX, PY):
    return torch.mean((torch.sort(PX, 0).values - torch.sort(PY, 0).values) ** 2, dim=0).sum()


class Stepper:
    """Adam steps on loss(Z), Z a static copy of the samples.  A step is hundreds of tiny GPU kernels (the Bjorck
    iterations), so its time is spent launching them.  On a GPU the step is captured once as a CUDA graph and replayed:
    same kernels, same arithmetic, one launch.  The first WARM steps run eagerly on a side stream, as the capture needs."""
    WARM = 3
    SIDE = {}                                                            # one side stream per GPU

    def __init__(self, opt, loss, Z):
        self.opt, self.loss, self.Z, self.graph, self.done = opt, loss, Z.clone(), None, 0

    def _step(self):
        loss = self.loss(self.Z)
        self.opt.zero_grad(set_to_none=True); loss.backward(); self.opt.step()

    def __call__(self):
        if not self.Z.is_cuda:
            self._step()
        else:
            with torch.cuda.device(self.Z.device):
                self._cuda_step()

    def _cuda_step(self):
        if self.graph is not None:
            self.graph.replay()
        elif self.done < self.WARM:
            side = self.SIDE[self.Z.device] = self.SIDE.get(self.Z.device) or torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                self._step()
            torch.cuda.current_stream().wait_stream(side)
            self.done += 1
        else:
            torch.cuda.synchronize()
            self.opt.zero_grad(set_to_none=True)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):                   # recorded, not run
                self.loss(self.Z).backward(); self.opt.step()
            self.graph.replay()


class NetworkFunctions:
    """A LipschitzNet and Adam on its parameters; the same interface as distance.DistanceFunctions."""

    def __init__(self, net):
        self.net, self.stepper = net, None

    @classmethod
    def start(cls, X, Y, seed):
        """One output, random weights, and one Adam step at the base learning rate, kept if it increases the value."""
        X, Y = X.float(), Y.float()
        m = cls(LipschitzNet(X.shape[1], 1, seed).to(X.device))
        v, state = float(m.value(X, Y).detach()), m.state()
        m.net.train()
        opt = torch.optim.Adam(m.net.parameters(), lr=LR)
        P = m.net(torch.cat([X, Y])); (-cost(P[:len(X)], P[len(X):])).backward(); opt.step()
        if not float(m.value(X, Y).detach()) > v:
            m.load(state)
        return m

    def expand(self, d, L, seed):
        """The trained network with L - 1 new outputs, orthogonal to the trained one, on the same hidden features."""
        new, g = LipschitzNet(d, L, seed).to(self.net.layers[0].weight.device), torch.Generator().manual_seed(seed + 1)
        with torch.no_grad():
            for a, b in zip(new.layers[:-1], self.net.layers[:-1]):
                a.weight.copy_(b.weight); a.bias.copy_(b.bias)
            W, b = self.net.layers[-1].weight, self.net.layers[-1].bias
            new.layers[-1].weight.copy_(torch.cat([W, 1e-3 * W.norm() * torch.randn(L - 1, W.shape[1], generator=g).to(W)]))
            new.layers[-1].bias.copy_(torch.cat([b, b.new_zeros(L - 1)]))
        return NetworkFunctions(new)

    def set_optimizer(self, lr_scale):
        self.opt = torch.optim.Adam(self.net.parameters(), lr=LR * lr_scale, capturable=next(self.net.parameters()).is_cuda)

    def value(self, X, Y):
        """sum_l W_2^2(G_l # mu, G_l # nu) for the certified map, in the precision of the data."""
        net = copy.deepcopy(self.net).to(X.dtype).eval()
        return cost(net(X), net(Y))

    def prepare(self, X, Y):
        """Put the samples in the stepper (made at the first use, its graph is reused at the later steps of a flow)."""
        Z, n, net = torch.cat([X, Y]).float(), len(X), self.net
        self.net.train()
        if self.stepper is None:
            def loss(Z):
                P = net(Z)
                return -cost(P[:n], P[n:])
            self.stepper = Stepper(self.opt, loss, Z)
        else:
            self.stepper.Z.copy_(Z)

    def step(self):
        self.stepper()

    def state(self):
        return copy.deepcopy(self.net.state_dict())

    def load(self, state):
        self.net.load_state_dict(state)
