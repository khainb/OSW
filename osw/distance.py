r"""Distance-to-point projection functions: L functions composed with one contraction,

    G_l(z) = f_l(A_l z / ||A||_op),   f_l(u) = min_{i <= K} sigmoid(s_{l,i}) ||u - a_{l,i}||,   A = (A_1; ...; A_L).

||G(z) - G(z')||_2 <= ||A (z - z')||_2 / ||A||_op <= ||z - z'||_2, so G is 1-Lipschitz for every parameter value.  With
L = 1 the matrix A is fixed to the identity, and G is the projection function of the observable Wasserstein distance
(Lopes dos Santos, Mauri, Mio, Needham, 2026).
"""
import torch

LR_ANCHORS, LR_A = 0.05, 0.01


class DistanceFunctions:
    """The parameters A (L, d, d), a (L, K, d), s (L, K), and Adam on them."""

    def __init__(self, A, a, s):
        self.par = (A, a, s)

    @staticmethod
    def _random(Z, L, K, g):
        """K anchors per function at random rows of Z, s ~ 2 + 0.5 N(0, 1)."""
        a = Z[torch.randint(len(Z), (L * K,), generator=g).to(Z.device)].reshape(L, K, -1).clone()
        return a, (2.0 + 0.5 * torch.randn(L, K, generator=g)).to(Z)

    @classmethod
    def start(cls, Z, K, g):
        """One function with A = I."""
        return cls(torch.eye(Z.shape[1], dtype=Z.dtype, device=Z.device)[None].clone(), *cls._random(Z, 1, K, g))

    def expand(self, Z, L, g):
        """The trained function and L - 1 new ones (A_l near 0)."""
        A1, a1, s1 = (t.detach() for t in self.par)
        d = Z.shape[1]
        a, s = self._random(Z, L - 1, a1.shape[1], g)
        A = 1e-3 * torch.randn(L - 1, d, d, generator=g).to(Z) / d ** 0.5
        return DistanceFunctions(torch.cat([A1, A]), torch.cat([a1, a]), torch.cat([s1, s]))

    def set_optimizer(self, lr_scale):
        A, a, s = self.par
        groups = [dict(params=[a, s], lr=LR_ANCHORS * lr_scale)]
        if len(A) > 1:
            groups.append(dict(params=[A], lr=LR_A * lr_scale))
        for g in groups:
            for t in g["params"]:
                t.requires_grad_(True)
        self.opt = torch.optim.Adam(groups)

    def __call__(self, Z):
        """(L, m): the function values at the rows of Z (m, d)."""
        A, a, s = self.par
        M = A.reshape(-1, A.shape[2])
        norm = torch.linalg.eigvalsh(M.T @ M)[-1].clamp_min(1e-30).sqrt() * (1 + 1e-6)
        U = torch.einsum("nd,led->lne", Z, A / norm)
        return (torch.sigmoid(s)[:, None, :] * torch.cdist(U, a)).min(2).values

    def value(self, X, Y):
        """sum_l W_2^2(G_l # mu, G_l # nu)."""
        f, n = self(torch.cat([X, Y])), len(X)
        return ((torch.sort(f[:, :n], 1).values - torch.sort(f[:, n:], 1).values) ** 2).mean(1).sum()

    def prepare(self, X, Y):
        self.data = (X, Y)

    def step(self):
        loss = -self.value(*self.data)
        self.opt.zero_grad(set_to_none=True); loss.backward(); self.opt.step()

    def state(self):
        return [t.detach().clone() for t in self.par]

    def load(self, state):
        with torch.no_grad():
            for t, k in zip(self.par, state):
                t.copy_(k)
