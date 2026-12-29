"""Dual-space (n x n) geometry for per-sample gradients. Never forms d x d objects."""

import math

import numpy as np


def gram(X, dtype="float32"):
    """X: (n, d) float32 array or memmap. Returns (n, n) Gram in the requested dtype."""
    A = np.asarray(X, dtype=np.float32)
    G = A @ A.T
    return G.astype(dtype)


def numeric_gate(X, G, pairs=512, seed=20261229, tol=1e-5):
    """Recompute random Gram entries in float64 and report the worst relative deviation."""
    n = G.shape[0]
    rng = np.random.default_rng(seed)
    i = rng.integers(0, n, pairs)
    j = rng.integers(0, n, pairs)
    worst = 0.0
    scale = float(np.max(np.abs(G)))
    for a, b in zip(i, j):
        x = np.asarray(X[a], dtype=np.float64)
        y = np.asarray(X[b], dtype=np.float64)
        ref = float(x @ y)
        worst = max(worst, abs(ref - float(G[a, b])))
    rel = worst / scale if scale > 0 else float("inf")
    if rel > tol:
        raise ArithmeticError(f"Gram numeric gate failed: {rel:.3e}")
    return dict(pairs=int(pairs), max_abs=worst, scale=scale, relative=rel)


def full_gate(X, G, rows=None, tol=1e-5):
    """Recompute the Gram of the selected rows in float64 and compare element-wise."""
    n = G.shape[0]
    rows = np.arange(n) if rows is None else np.asarray(rows)
    A = np.asarray(X[rows], dtype=np.float64)
    ref = A @ A.T
    obs = np.asarray(G[np.ix_(rows, rows)], dtype=np.float64)
    scale = float(np.max(np.abs(ref)))
    dev = float(np.max(np.abs(ref - obs)))
    rel = dev / scale if scale > 0 else float("inf")
    if rel > tol:
        raise ArithmeticError(f"Gram float64 gate failed: {rel:.3e}")
    return dict(rows=int(len(rows)), max_abs=dev, scale=scale, relative=rel)

def centered_from(G):
    """Gc = (X - mu)(X - mu)^T from G alone. c_i = x_i . mu."""
    n = G.shape[0]
    c = G.sum(1) / n
    m = float(G.sum()) / (n * n)
    Gc = G - c[:, None] - c[None, :] + m
    return Gc, c


def perp_from(G):
    """Gram of the gradients with the common mean direction mu removed.

    c_i = g_i . mu and mu^2 = mean(G), so P g_i = g_i - (c_i/mu^2) mu has Gram
    G - outer(c, c)/mu^2. Using c.c instead of mu^2 would subtract the wrong direction.
    """
    n = G.shape[0]
    c = G.sum(1) / n
    mu2 = float(G.sum()) / (n * n)
    if not mu2 > 0:
        raise ValueError("Zero mean direction")
    return G - np.outer(c, c) / mu2


def spectrum(G):
    lam, V = np.linalg.eigh(np.asarray(G, dtype=np.float64))
    lam = np.maximum(lam[::-1], 0.0)
    return lam, V[:, ::-1].copy()


def energy_share(lam, k):
    total = float(lam.sum())
    if not total > 0:
        return float("nan")
    return float(lam[:min(k, len(lam))].sum() / total)


def effective_rank(lam):
    pos = lam[lam > 0]
    if not len(pos):
        return float("nan")
    p = pos / pos.sum()
    return float(np.exp(-(p * np.log(p)).sum()))


def mp_median(gamma, points=20001):
    """Median of the non-zero part of the Marchenko-Pastur law with ratio gamma=d/n."""
    if not gamma > 0:
        raise ValueError("gamma must be positive")
    lo = (1.0 - math.sqrt(gamma)) ** 2
    hi = (1.0 + math.sqrt(gamma)) ** 2
    if not hi > lo:
        return float("nan")
    th = np.linspace(0.0, math.pi / 2, points)
    t = lo + (hi - lo) * np.sin(th) ** 2
    dt = 2.0 * (hi - lo) * np.sin(th) * np.cos(th)
    dens = (np.sqrt(np.maximum((hi - t) * (t - lo), 0.0))
            / (2.0 * math.pi * gamma * np.maximum(t, 1e-300)) * dt)
    cdf = np.cumsum(dens)
    total = float(cdf[-1])
    if not total > 0:
        return float("nan")
    return float(np.interp(0.5, cdf / total, t))


def _mp_grid(ratio, points=20001):
    if not 0 < ratio < 1:
        raise ValueError("ratio must be in (0, 1)")
    lo = (1.0 - math.sqrt(ratio)) ** 2
    hi = (1.0 + math.sqrt(ratio)) ** 2
    th = np.linspace(0.0, math.pi / 2, points)
    t = lo + (hi - lo) * np.sin(th) ** 2
    dt = 2.0 * (hi - lo) * np.sin(th) * np.cos(th)
    dens = (np.sqrt(np.maximum((hi - t) * (t - lo), 0.0))
            / (2.0 * math.pi * ratio * np.maximum(t, 1e-300)) * dt)
    cdf = np.cumsum(dens)
    total = float(cdf[-1])
    if not total > 0:
        raise ValueError("Degenerate Marchenko-Pastur grid")
    return cdf / total, t


def mp_quantiles(ratio, qs, points=20001):
    """Quantiles of the non-zero Marchenko-Pastur law with ratio = n/d."""
    cdf, t = _mp_grid(ratio, points)
    return np.interp(np.asarray(qs, dtype=np.float64), cdf, t)


def mp_top_share(n, d, k):
    """Expected top-k energy share under an isotropic null with n samples in d dimensions."""
    qs = (np.arange(n, 0, -1) - 0.5) / n
    lam = mp_quantiles(n / d, qs)
    return float(lam[:min(k, n)].sum() / lam.sum())


def mp_rank(lam_gram, n, d, r_max):
    """MGP bulk-edge rank estimate on the eigenvalues of a (centred) n x n Gram."""
    gamma = d / n
    m = mp_median(gamma)
    lam = np.maximum(np.asarray(lam_gram, dtype=np.float64), 0.0) / n
    med = float(np.median(lam))
    sigma2 = med / m if m > 0 else float("nan")
    tau = sigma2 * (1.0 + math.sqrt(gamma)) ** 2
    spikes = int((lam > tau).sum()) if tau > 0 else 0
    return dict(gamma=float(gamma), m_gamma=m, median_lambda=med, sigma2=float(sigma2),
                tau=float(tau), spikes=spikes, r_max=int(r_max),
                saturated=bool(spikes >= r_max), rank_cap=int(n - 1),
                r=int(min(r_max, spikes)))


def clip_rank(lam, r, rel=1e-8):
    top = float(lam[0]) if len(lam) else 0.0
    if not top > 0:
        return 0
    return int(min(r, int((lam > top * rel).sum()), len(lam)))


def coefficients(M, V, lam, r):
    r = clip_rank(lam, r)
    if r == 0:
        return np.zeros((0, M.shape[1]))
    return (V[:, :r] / np.sqrt(lam[:r])).T @ M


def mean_dot(cross):
    """g_i . mu for each row of cross, where mu is the mean of the n pool gradients."""
    return np.asarray(cross, dtype=np.float64).sum(1) / cross.shape[1]


def split_components(G, c, V, lam, r, centered):
    """In-subspace / residual inner products of the raw gradients g_i.

    For a centred basis W (V/sqrt(lam)), W^T W = I on mu-perp, so g_i = P g_i + (g_i . mu_hat) mu_hat
    with P g_i = W (W^T (g_i - mu)). The coefficients therefore need g_i - mu, i.e. G - c,
    not G itself; omitting that term overstates the projection by (g_i . mu_hat)^2.
    """
    M = G - c[None, :] if centered else G
    C = coefficients(M, V, lam, r)
    A = C.T @ C
    return C, A, G - A


def retention(cross, V, lam, r, norm2, shift=None):
    """Squared projection ratio of held-out gradients onto a subspace built from the pool.

    For a centred basis W = V/sqrt(lam), W has zero column sums (the centred Gram has zero
    row sums), so W @ (cross - shift) == W @ cross: the shift term cancels and the result is
    the plain projection ratio on the original gradients. shift is accepted only to keep the
    call sites explicit.
    """
    r = clip_rank(lam, r)
    if r == 0:
        return np.zeros(cross.shape[0])
    W = (V[:, :r] / np.sqrt(lam[:r])).T
    M = cross - np.asarray(shift)[:, None] if shift is not None else cross
    coef = M @ W.T
    out = (coef ** 2).sum(1) / np.maximum(norm2, 1e-300)
    if not np.all(np.isfinite(out)) or float(np.max(out)) > 1.001:
        raise ArithmeticError("Retention above 1: rank-deficient subspace")
    return out


def overlap(G12, V1, lam1, r1, V2, lam2, r2):
    """Squared cosines of the principal angles between two subspaces."""
    r1, r2 = clip_rank(lam1, r1), clip_rank(lam2, r2)
    if r1 == 0 or r2 == 0:
        return np.zeros(0)
    W1 = (V1[:, :r1] / np.sqrt(lam1[:r1])).T
    W2 = (V2[:, :r2] / np.sqrt(lam2[:r2])).T
    s = np.linalg.svd(W1 @ G12 @ W2.T, compute_uv=False)
    return np.sort(np.minimum(s ** 2, 1.0))[::-1]


def gini(values):
    x = np.sort(np.asarray(values, dtype=np.float64))
    n = len(x)
    if n == 0 or not x.sum() > 0:
        return float("nan")
    idx = np.arange(1, n + 1)
    return float((2.0 * (idx * x).sum() / (n * x.sum())) - (n + 1.0) / n)


def eff_samples(shares):
    s = np.asarray(shares, dtype=np.float64)
    s = s[s > 0]
    return float(1.0 / (s ** 2).sum()) if len(s) else float("nan")


def random_subspace_retention(cross, lam, V, r, norm2, draws=200, seed=20261229):
    """Null: mean holdout retention of r random orthonormal directions in the pool's span.

    Directions are drawn inside span(V[:, :k]) with the same orthonormal basis as the real
    estimator (u_j = X^T v_j / sqrt(lam_j)). Only eigenvalues above the clipped rank threshold
    enter k; otherwise numerical noise eigenvalues would be divided by a near-zero sqrt(lam)
    and the coordinates would blow up.
    """
    k = clip_rank(lam, len(lam))
    r = min(clip_rank(lam, r), k)
    if r == 0 or k < r:
        return dict(mean=float("nan"), sd=float("nan"), q95=float("nan"), max=float("nan"),
                    draws=int(draws))
    X = np.asarray(cross, dtype=np.float64) @ V[:, :k]
    X = X / np.sqrt(lam[:k])[None, :]
    w = 1.0 / np.maximum(np.asarray(norm2, dtype=np.float64), 1e-300)
    rng = np.random.default_rng(seed)
    means = np.empty(draws, dtype=np.float64)
    for i in range(draws):
        Q, _ = np.linalg.qr(rng.standard_normal((k, r)))
        means[i] = float((((X @ Q) ** 2).sum(1) * w).mean())
    return dict(mean=float(means.mean()), sd=float(means.std(ddof=1)) if draws > 1 else 0.0,
                q95=float(np.quantile(means, 0.95)), max=float(means.max()), draws=int(draws))


def null_overlap(k, d):
    """Expected mean squared cosine between a fixed k-dim subspace and a random one."""
    return float(k) / float(d)
