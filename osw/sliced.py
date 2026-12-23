"""One-dimensional costs by sorting, energy-based weights, and the Gaussian frame."""
import torch

DT = torch.float64


def slice_costs(A, X, Y):
    """W_2^2(a_l # mu, a_l # nu) for every row a_l of A (L, d); X, Y: samples (n, d) of the same size."""
    return ((torch.sort(X @ A.T, 0).values - torch.sort(Y @ A.T, 0).values) ** 2).mean(0)


def random_directions(L, d, generator, device):
    """L directions, uniform on the sphere; the CPU generator gives the same directions on every device."""
    A = torch.randn(L, d, dtype=DT, generator=generator).to(device)
    return A / A.norm(dim=1, keepdim=True)


def ebsw_weights(f):
    """Weights of energy-based SW with the exponential energy: softmax of the one-dimensional costs."""
    return torch.softmax(f, 0)


def psd_sqrt(S):
    w, V = torch.linalg.eigh(S)
    return (V * w.clamp_min(0).sqrt()) @ V.T


def gaussian_frame(X, Y, eps=1e-6):
    """Orthonormal rows: eigenvectors of the optimal linear map between the Gaussian fits of the two samples (the first
    covariance is regularized by eps times the average variance)."""
    d = X.shape[1]
    S1, S2 = torch.atleast_2d(torch.cov(X.T)), torch.atleast_2d(torch.cov(Y.T))
    S1 = S1 + eps * (torch.trace(S1) + torch.trace(S2)) / (2 * d) * torch.eye(d, dtype=DT, device=X.device)
    w, V = torch.linalg.eigh(S1); w = w.clamp_min(1e-300)          # two point masses: S1 = 0
    r, ri = (V * w.sqrt()) @ V.T, (V / w.sqrt()) @ V.T
    A = ri @ psd_sqrt(r @ S2 @ r) @ ri
    return torch.linalg.eigh((A + A.T) / 2)[1].T.contiguous()
