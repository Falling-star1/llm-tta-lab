"""Transferability of the LCoTTA and MGP subspace estimators to LLM LoRA gradients."""

import math

import numpy as np

from geometry import (centered_from, mp_median, mp_rank, overlap, retention, spectrum)


def constants(ns=(32, 64, 128, 256, 512, 768), ds=(2048, 16384, 18432, 663552)):
    rows = []
    for n in ns:
        for d in ds:
            gamma = d / n
            rows.append(dict(n=int(n), d=int(d), gamma=float(gamma),
                             mp_median=float(mp_median(gamma)),
                             edge_factor=float((1.0 + math.sqrt(gamma)) ** 2),
                             rank_cap=int(n - 1),
                             queue_mb=float(n * d * 4 / 2 ** 20),
                             gram_gflop=float(2.0 * n * n * d / 1e9)))
    return rows


def mgp_on_gram(G_centered, n, d, r_max, cross=None, norm2=None, V_full=None, lam_full=None):
    """Apply the MGP bulk-edge rank rule to one Gram block and score the resulting rank."""
    lam, V = spectrum(G_centered)
    info = mp_rank(lam, n, d, r_max)
    info["rank_cap"] = int(n - 1)
    info["degenerate"] = bool(info["r"] == 0)
    if cross is not None and info["r"] > 0:
        rr = retention(cross, V, lam, info["r"], norm2, shift=cross.sum(1) / n)
        info["retention"] = float(rr.mean())
        if V_full is not None:
            ov = overlap(np.asarray(G_centered, dtype=np.float64), V, lam, info["r"],
                         V_full, lam_full, info["r"])
            info["overlap"] = float(ov.mean()) if len(ov) else float("nan")
    else:
        info["retention"] = 0.0
    return info


def half_split_retention(G, r, centered=True):
    """Retention on the second half of the pool from a subspace built on the first half."""
    n = G.shape[0] // 2
    G_a = G[:n, :n]
    if centered:
        c = G_a.sum(1) / n
        m = float(G_a.sum()) / (n * n)
        G_use = G_a - c[:, None] - c[None, :] + m
    else:
        G_use = G_a
    lam, V = spectrum(G_use)
    cross = G[n:, :n]
    norm2 = np.diag(G)[n:]
    shift = cross.sum(1) / n if centered else None
    return float(retention(cross, V, lam, r, norm2, shift=shift).mean())


def sensitivity_r(G_pool, cross, hold_norm2, r_max=50, centered=True):
    """Holdout retention as a function of the fixed rank r (LCoTTA-style fixed rank)."""
    G_use = centered_from(G_pool)[0] if centered else G_pool
    lam, V = spectrum(G_use)
    shift = cross.sum(1) / G_pool.shape[0] if centered else None
    out = []
    for r in range(1, r_max + 1):
        out.append(dict(r=int(r),
                        retention=float(retention(cross, V, lam, r, hold_norm2, shift=shift).mean()),
                        energy_share=float(lam[:r].sum() / lam.sum())))
    return out


def queue_simulation(G_stream, ks=(10, 25, 50, 100), r=20, step=8, centered=True):
    """Fixed-theta estimator behaviour: build U from the last k gradients, score the next block.

    A centred window of k gradients spans rank at most k-1, so the requested rank is
    clipped to the window's rank: a real estimator would return a degenerate basis instead.
    """
    n = G_stream.shape[0]
    diag = np.diag(G_stream)
    rows = []
    for k in ks:
        r_eff = min(r, k - 1 if centered else k)
        if r_eff < 1:
            continue
        previous = None
        for t in range(k, n - step + 1, step):
            ix = np.arange(t - k, t)
            G_w = G_stream[np.ix_(ix, ix)]
            if centered:
                c = G_w.sum(1) / k
                m = float(G_w.sum()) / (k * k)
                G_use = G_w - c[:, None] - c[None, :] + m
            else:
                G_use = G_w
            lam, V = spectrum(G_use)
            cross_w = G_stream[np.arange(t, t + step)][:, ix]
            shift = cross_w.sum(1) / k if centered else None
            rr = retention(cross_w, V, lam, r_eff, diag[t:t + step], shift=shift)
            item = dict(k=int(k), t=int(t), r=int(r_eff), retention=float(rr.mean()))
            if previous is not None:
                p_ix, p_V, p_lam = previous
                M = G_stream[np.ix_(p_ix, ix)]
                if centered:
                    M = M - M.mean(1, keepdims=True) - M.mean(0, keepdims=True) + M.mean()
                ov = overlap(M, p_V, p_lam, r_eff, V, lam, r_eff)
                item["drift_overlap"] = float(ov.mean()) if len(ov) else float("nan")
            previous = (ix, V, lam)
            rows.append(item)
    return rows


def summarise_queue(rows):
    out = {}
    for k in sorted({r["k"] for r in rows}):
        sel = [r for r in rows if r["k"] == k]
        ret = np.array([r["retention"] for r in sel], dtype=np.float64)
        drift = np.array([r["drift_overlap"] for r in sel if "drift_overlap" in r], dtype=np.float64)
        out[str(k)] = dict(windows=len(sel), rank=int(sel[0]["r"]),
                           retention_mean=float(ret.mean()),
                           retention_min=float(ret.min()), retention_max=float(ret.max()),
                           drift_mean=float(drift.mean()) if len(drift) else float("nan"),
                           drift_min=float(drift.min()) if len(drift) else float("nan"))
    return out
