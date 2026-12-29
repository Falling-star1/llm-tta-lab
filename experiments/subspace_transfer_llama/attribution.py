"""Attribution of the shared subspace to samples, PPL groups and block factors."""

import numpy as np

from geometry import clip_rank, split_components, spectrum, overlap, retention


def per_sample(G, c, V, lam, r, centered):
    """rho_i = in-subspace share of ||g_i||^2; s_i = share of the subspace energy."""
    C, A, R = split_components(G, c, V, lam, r, centered)
    dg = np.maximum(np.diag(G), 1e-300)
    diag_a = np.maximum(np.diag(A), 0.0)
    total = float(diag_a.sum())
    s = diag_a / total if total > 0 else np.zeros_like(diag_a)
    return dict(C=C, A=A, R=R, rho=diag_a / dg, s=s, in_norm2=diag_a,
                out_norm2=np.maximum(np.diag(R), 0.0), rank=int(clip_rank(lam, r)))


def concentration(s, ks=(1, 5, 10, 25, 50, 64, 128)):
    order = np.sort(np.asarray(s, dtype=np.float64))[::-1]
    total = float(order.sum())
    top = {}
    for k in ks:
        if k <= len(order) and total > 0:
            top[str(k)] = float(order[:k].sum() / total)
    pos = order[order > 0]
    return dict(top=top, eff_n=float(1.0 / (pos ** 2).sum()) if len(pos) else float("nan"),
                gini=float(_gini(order)))


def _gini(x):
    x = np.sort(np.asarray(x, dtype=np.float64))
    n = len(x)
    if n == 0 or not x.sum() > 0:
        return float("nan")
    idx = np.arange(1, n + 1)
    return (2.0 * (idx * x).sum() / (n * x.sum())) - (n + 1.0) / n


def subset_sufficiency(G_pool, c_pool, V_full, lam_full, r, s, ks, cross, hold_norm2,
                       centered, draws=200, seed=20261229):
    """Rebuild the subspace from a subset of the pool and score it on the holdout."""
    rng = np.random.default_rng(seed)
    n = G_pool.shape[0]
    out = {}
    for frac in ks:
        k = max(int(round(frac * n)), 2)
        picks = {"oracle": np.sort(np.argsort(s)[::-1][:k])}
        out[str(frac)] = dict(k=int(k), rules={})
        for tag, ix in picks.items():
            out[str(frac)]["rules"][tag] = _subset_score(
                G_pool, c_pool, V_full, lam_full, r, ix, cross, hold_norm2, centered)
        draws_scores = []
        for _ in range(draws):
            ix = np.sort(rng.choice(n, size=k, replace=False))
            draws_scores.append(_subset_score(
                G_pool, c_pool, V_full, lam_full, r, ix, cross, hold_norm2, centered))
        out[str(frac)]["random"] = _summarise(draws_scores)
    return out


def centered_cross(G_pool, ix):
    """Inner products between centred subset gradients and centred pool gradients.

    <g_i - mu_sub, g_j - mu_pool> = G_ij - (g_i.mu_pool) - (mu_sub.g_j) + mu_sub.mu_pool,
    all four terms readable from G_pool[ix, :] alone.
    """
    M = G_pool[ix, :]
    return (M - M.mean(1, keepdims=True) - M.mean(0, keepdims=True) + M.mean())


def _subset_score(G_pool, c_pool, V_full, lam_full, r, ix, cross, hold_norm2, centered):
    G_sub = G_pool[np.ix_(ix, ix)]
    if centered:
        c_sub = G_sub.sum(1) / len(ix)
        m_sub = float(G_sub.sum()) / (len(ix) ** 2)
        G_use = G_sub - c_sub[:, None] - c_sub[None, :] + m_sub
    else:
        G_use = G_sub
    lam, V = spectrum(G_use)
    G12 = centered_cross(G_pool, ix) if centered else G_pool[ix, :]
    ov = overlap(G12, V, lam, r, V_full, lam_full, r)
    shift = cross[:, ix].sum(1) / len(ix) if centered else None
    rr = retention(cross[:, ix], V, lam, r, hold_norm2, shift=shift)
    return dict(overlap=float(ov.mean()) if len(ov) else float("nan"),
                overlap_top1=float(ov[0]) if len(ov) else float("nan"),
                retention=float(rr.mean()),
                rank=int(clip_rank(lam, r)))


def _summarise(scores):
    keys = scores[0].keys()
    out = {}
    for k in keys:
        vals = np.array([s[k] for s in scores], dtype=np.float64)
        out[k] = dict(mean=float(vals.mean()), sd=float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
                      q95=float(np.quantile(vals, 0.95)), min=float(vals.min()), max=float(vals.max()))
    return out


def group_summary(G, A, R, groups):
    """Per-group shares of in-subspace / residual energy and coherence of group sums."""
    out = {}
    trace_a, trace_r = float(np.trace(A)), float(np.trace(R))
    for name, ix in groups.items():
        ix = np.asarray(ix, dtype=int)
        if not len(ix):
            continue
        one = np.zeros(G.shape[0])
        one[ix] = 1.0
        a_self = float(one @ A @ one)
        r_self = float(one @ R @ one)
        g_self = float(one @ G @ one)
        out[name] = dict(n=int(len(ix)),
                         in_share=float(np.diag(A)[ix].sum() / trace_a) if trace_a > 0 else float("nan"),
                         out_share=float(np.diag(R)[ix].sum() / trace_r) if trace_r > 0 else float("nan"),
                         mean_rho=float(np.mean(np.diag(A)[ix] / np.maximum(np.diag(G)[ix], 1e-300))),
                         sum_in_norm2=a_self, sum_out_norm2=r_self,
                         sum_in_fraction=float(a_self / g_self) if g_self > 0 else float("nan"))
    names = list(out)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            one_a = np.zeros(G.shape[0])
            one_a[groups[a]] = 1.0
            one_b = np.zeros(G.shape[0])
            one_b[groups[b]] = 1.0
            na, nb = out[a]["sum_in_norm2"], out[b]["sum_in_norm2"]
            if na > 0 and nb > 0:
                out[a].setdefault("sum_in_cos", {})[b] = float(one_a @ A @ one_b / np.sqrt(na * nb))
    return out


def pairwise_cosine(G):
    d = np.sqrt(np.maximum(np.diag(G), 1e-300))
    return G / np.outer(d, d)


def block_coherence(X, offsets, sizes, shapes, pool):
    """Leading output-side (u1) and input-side (v1) factor coherence across samples."""
    rows = np.asarray(pool, dtype=int)
    out = []
    for name, off, size, shape in zip(range(len(offsets)), offsets, sizes, shapes):
        out_dim, rank = shape
        B = np.asarray(X[rows, off:off + size], dtype=np.float32).reshape(len(rows), out_dim, rank)
        U, S, Vh = np.linalg.svd(B, full_matrices=False)
        u1, v1 = U[:, :, 0], Vh[:, 0, :]
        out.append(dict(index=int(name), out_dim=int(out_dim), rank=int(rank),
                        u1=float(_mean_abs_cos(u1)), v1=float(_mean_abs_cos(v1)),
                        s1_over_s2=float(np.mean(S[:, 0] / np.maximum(S[:, 1], 1e-12)))))
    return out


def _mean_abs_cos(M):
    A = np.asarray(M, dtype=np.float64)
    A = A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-300)
    G = A @ A.T
    n = G.shape[0]
    total = float(np.abs(G).sum() - np.abs(np.diag(G)).sum())
    return total / (n * (n - 1))
