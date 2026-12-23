"""The pairs of measures of the experiments (numpy arrays, fixed seeds).

    mixtures(d, n, seed)      two mixtures of three Gaussians in R^d
    family(d, n)              50 pairs in R^d: shifts, scalings, rotations, mixtures, Student's t
    planar(case, n)           the pairs of the flows in R^2
    shape(name, n)            points on the surface of the Stanford Bunny or Armadillo
    palette(image, n)         the colors of an image
"""
import numpy as np
from scipy import linalg, stats

from common import ROOT


# ------------------------------------------------------------------------------------------------ mixtures in R^d
def mixture(seed, n, d):
    g = np.random.default_rng(seed)
    C = 2.0 * g.normal(size=(3, d))
    k = g.integers(0, 3, n)
    return C[k] + 0.5 * g.normal(size=(n, d))


def mixtures(d, n, seed=11):
    return mixture(seed, n, d), mixture(seed + 1, n, d)


# ------------------------------------------------------------------------------------------------ family of 50 pairs
COUNTS = dict(shift=10, iso=5, aniso=5, rot=10, gmm_move=5, gmm_reweight=5, t_vs_gauss=10)


def family(d, n):
    """[(kind, X, Y), ...]; the target population W_2^2 of every pair is d * exp(U), U uniform on [log 0.1, log 2]."""
    g = np.random.default_rng(10_000 + 100 * d)
    out = []
    for kind, count in COUNTS.items():
        for _ in range(count):
            T = d * float(np.exp(g.uniform(np.log(0.1), np.log(2.0))))
            out.append((kind, *_pair(kind, d, n, T, g)))
    return out


def _unit(v):
    return v / np.linalg.norm(v)


def _rotation(g, d):
    Q, R = np.linalg.qr(g.normal(size=(d, d)))
    return Q * np.sign(np.diag(R))


def _covariance(g, d):
    """Random covariance with trace d and eigenvalue ratios up to 16."""
    lam = np.exp(g.uniform(np.log(0.25), np.log(4.0), d))
    lam *= d / lam.sum()
    Q = _rotation(g, d)
    return (Q * lam) @ Q.T


def _gaussian(g, n, m, C):
    e, V = np.linalg.eigh(C)
    return m + g.normal(size=(n, len(m))) @ (V * np.sqrt(np.maximum(e, 0))).T


def _bures(S1, S2):
    """W_2^2 between the centred Gaussians with covariances S1 and S2."""
    r = np.real(linalg.sqrtm(S1))
    return float(np.trace(S1 + S2 - 2 * np.real(linalg.sqrtm(r @ S2 @ r))))


def _t_gauss(nu):
    """int_0^1 q_t(u) q_N(u) du for the quantiles of the unit-variance Student's t and of N(0, 1)."""
    z = np.linspace(-40, 40, 400001)
    u = 1 / (1 + np.exp(-z))
    du = u * (1 - u) * (z[1] - z[0])
    qt, qn = stats.t.ppf(u, nu) * np.sqrt((nu - 2) / nu), stats.norm.ppf(u)
    ok = np.isfinite(qt) & np.isfinite(qn) & (du > 0)
    return float(np.sum(qt[ok] * qn[ok] * du[ok]))


def _pair(kind, d, n, T, g):
    """One pair with population W_2^2 equal to T (approximately T for the mixtures)."""
    zero = np.zeros(d)
    if kind == "shift":                                # the same covariance, means at distance sqrt(T)
        C = _covariance(g, d)
        m = np.sqrt(T) * _unit(g.normal(size=d))
        return _gaussian(g, n, zero, C), _gaussian(g, n, m, C)
    if kind == "iso":                                  # one scaling for all directions
        C = _covariance(g, d)
        s = 1 + np.sqrt(T / np.trace(C))
        return _gaussian(g, n, zero, C), _gaussian(g, n, zero, s * s * C)
    if kind == "aniso":                                # N(0, I) against one scaling per direction of a random basis
        v = g.uniform(0, 1, d)
        v[g.integers(d)] = 1.0
        s = 1 + np.sqrt(T / np.sum(v ** 2)) * v
        Q = _rotation(g, d)
        return _gaussian(g, n, zero, np.eye(d)), _gaussian(g, n, zero, (Q * s ** 2) @ Q.T)
    if kind == "rot":                                  # d // 2 planes, each rotated by its own angle
        kappa, h = np.exp(g.uniform(np.log(4), np.log(16))), d // 2
        lam = np.ones(d)
        lam[:h] = kappa
        Q = _rotation(g, d)
        C1 = (Q * lam) @ Q.T
        P = np.eye(d)
        for k, phi in enumerate(g.uniform(np.pi / 8, np.pi / 2, h)):
            c, s = np.cos(phi), np.sin(phi)
            P[np.ix_([k, h + k], [k, h + k])] = [[c, -s], [s, c]]
        R = Q @ P @ Q.T
        C2 = R @ C1 @ R.T
        scale = T / _bures(C1, C2)
        return _gaussian(g, n, zero, scale * C1), _gaussian(g, n, zero, scale * C2)
    if kind in ("gmm_move", "gmm_reweight"):           # three Gaussians: one centre moves, or mass moves between two
        C = 3.0 * g.normal(size=(3, d))
        w = g.dirichlet(4 * np.ones(3))
        w2, C2 = w.copy(), C.copy()
        if kind == "gmm_move":
            k = int(g.integers(3))
            C2[k] = C[k] + np.sqrt(T / w[k]) * _unit(g.normal(size=d))
        else:
            i, j = g.choice(3, 2, replace=False)
            m = g.uniform(0.5, 0.9) * w[i]
            w2[i] -= m
            w2[j] += m
            f = np.sqrt(T / (m * np.sum((C[i] - C[j]) ** 2)))
            C, C2 = f * C, f * C2

        def sample(w, C):
            k = g.choice(3, n, p=w)
            return C[k] + 0.5 * g.normal(size=(n, d))
        return sample(w, C), sample(w2, C2)
    if kind == "t_vs_gauss":                           # rotated product of Student's t against N(0, r^2 I)
        nu = int(g.choice([3, 4, 6, 10]))
        B = _t_gauss(nu)
        r = B + np.sqrt(max(B * B - 1 + T / d, 0.0))
        Q = _rotation(g, d)
        X = g.standard_t(nu, size=(n, d)) * np.sqrt((nu - 2) / nu)
        return X @ Q.T, r * g.normal(size=(n, d))
    raise ValueError(kind)


# ------------------------------------------------------------------------------------------------ flows in R^2
PLANAR = ("rot3_30", "tri_rings", "blob_square", "nested_star", "moons", "rings")


def planar(case, n):
    g = np.random.default_rng(0)
    circle = lambda a: np.column_stack([np.cos(a), np.sin(a)])                           # noqa: E731

    def blobs(turn):
        """Three blobs on the vertices of a regular triangle turned by `turn` degrees."""
        a = 2 * np.pi * np.arange(3) / 3 + np.pi / 2 + np.deg2rad(turn)
        return circle(a)[np.arange(n) % 3] + 0.08 * g.standard_normal((n, 2))

    def ring(r):
        a = g.uniform(0, 2 * np.pi, n)
        return (r[:, None] + 0.03 * g.standard_normal((n, 1))) * circle(a)

    def outline(k, radii, turn=0.0):
        """The outline of a polygon with k vertices at the given radii."""
        V = circle(2 * np.pi * np.arange(k) / k + np.pi / 2 + turn) * np.resize(radii, k)[:, None]
        e = g.integers(0, k, n); u = g.uniform(0, 1, (n, 1))
        return (1 - u) * V[e] + u * V[(e + 1) % k] + 0.02 * g.standard_normal((n, 2))

    def moons():
        t = g.uniform(0, np.pi, n)
        P = np.where((np.arange(n) % 2 == 0)[:, None], circle(t), np.column_stack([1 - np.cos(t), 0.5 - np.sin(t)]))
        return P - np.array([0.5, 0.25]) + 0.05 * g.standard_normal((n, 2))

    half = np.arange(n) % 2 == 0
    if case == "rot3_30":                              # Three Blobs: against the triangle turned by 30 degrees
        return blobs(0.0), blobs(30.0)
    if case == "tri_rings":                            # Three Discs: each disc against a ring around its centre
        C = 1.5 * np.array([[0, 1], [-0.87, -0.5], [0.87, -0.5]])[np.arange(n) % 3]
        a, r = g.uniform(0, 2 * np.pi, n), 0.6 * np.sqrt(g.uniform(0, 1, n))
        return C + r[:, None] * circle(a), C + ring(np.full(n, 0.6))
    if case == "blob_square":                          # Square with a Center: 30% of the mass at the centre
        Y = outline(4, [1.3], np.pi / 4)
        X = outline(4, [1.3], np.pi / 4)
        c = np.arange(n) % 10 < 3
        X[c] = 0.05 * g.standard_normal((int(c.sum()), 2))
        return X, Y
    if case == "nested_star":                          # Nested Stars: a small and a large star against the star between
        Y = outline(10, [1.5, 0.6])
        return outline(10, [1.5, 0.6]) * np.where(half, 0.5, 1.5)[:, None], Y
    if case == "moons":                                # Moons: against the moons turned by 90 degrees
        X = moons()
        return X, moons() @ np.array([[0.0, 1.0], [-1.0, 0.0]])
    if case == "rings":                                # Rings: a small and a large ring against the ring between
        X = ring(np.where(half, 0.5, 1.5))
        return X, ring(np.full(n, 1.0))
    raise ValueError(case)


# ------------------------------------------------------------------------------------------------ flows in R^3
def shape(name, n):
    """n points of the surface of "bunny" or "armadillo", z up and facing the camera of flow/render.py, centred and
    scaled to the unit ball."""
    g = np.random.default_rng(0)
    if name == "bunny":                                # uniform on the triangles of the mesh
        V, F = [], []
        for line in open(ROOT / "data" / "shapes" / "bunny.obj"):
            if line.startswith("v "):
                V.append([float(x) for x in line.split()[1:4]])
            elif line.startswith("f "):
                F.append([int(x.split("/")[0]) - 1 for x in line.split()[1:4]])
        a, b, c = np.asarray(V)[np.asarray(F)].transpose(1, 0, 2)
        area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
        t = g.choice(len(F), n, p=area / area.sum())
        u, v = g.uniform(size=(2, n))
        flip = u + v > 1
        u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
        P = a[t] + u[:, None] * (b[t] - a[t]) + v[:, None] * (c[t] - a[t])
        R = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    else:
        P = np.loadtxt(ROOT / "data" / "shapes" / "armadillo.pts", usecols=(0, 1, 2))
        P = P[g.choice(len(P), n, replace=False)]
        s = np.sqrt(0.5)
        R = np.array([[-s, s, 0.0], [-s, -s, 0.0], [0.0, 0.0, 1.0]]) @ np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
    P = P @ R.T
    P = P - P.mean(0)
    return P / np.linalg.norm(P, axis=1).max()


def palette(name, n):
    """The colors of an image of data/images: the n centres of k-means on its pixels, in [0, 1]^3.  Returns
    (palette (n, 3), label of every pixel (h, w), image (h, w, 3))."""
    from PIL import Image
    from sklearn.cluster import MiniBatchKMeans
    img = np.asarray(Image.open(ROOT / "data" / "images" / name).convert("RGB"), dtype=np.float64) / 255.0
    km = MiniBatchKMeans(n_clusters=n, batch_size=4 * n, n_init=1, random_state=0).fit(img.reshape(-1, 3))
    return km.cluster_centers_, km.predict(img.reshape(-1, 3)).reshape(img.shape[:2]), img
