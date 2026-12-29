"""Label-free pre-backward features and the pre-registered selection rules."""

import numpy as np

from geometry import overlap, retention, spectrum


def rankdata(x):
    x = np.asarray(x, dtype=np.float64)
    order = np.argsort(x, kind="stable")
    ranks = np.empty(len(x), dtype=np.float64)
    ranks[order] = np.arange(1, len(x) + 1, dtype=np.float64)
    return ranks


def pearson(a, b):
    a = np.asarray(a, dtype=np.float64) - np.mean(a)
    b = np.asarray(b, dtype=np.float64) - np.mean(b)
    den = np.sqrt((a @ a) * (b @ b))
    return float(a @ b / den) if den > 0 else float("nan")


def spearman(a, b):
    return pearson(rankdata(a), rankdata(b))


def partial(a, b, controls):
    """Pearson correlation of a and b after linear removal of controls."""
    Z = np.column_stack([np.ones(len(a))] + [np.asarray(c, dtype=np.float64) for c in controls])
    ra = a - Z @ np.linalg.lstsq(Z, a, rcond=None)[0]
    rb = b - Z @ np.linalg.lstsq(Z, b, rcond=None)[0]
    return pearson(ra, rb)


def quartile_groups(values):
    """Index groups for the four quartiles of values (ties broken by position)."""
    v = np.asarray(values, dtype=np.float64)
    order = np.argsort(v, kind="stable")
    return {f"Q{i + 1}": order[i * len(v) // 4:(i + 1) * len(v) // 4] for i in range(4)}


def rule_masks(ce, quartile, threshold=3.0):
    """Label-free rules. Mirrors both directions tested by the pre-registered amendment:
    the low-PPL side (LCoTTA/ET-style) and the high-PPL side (TLM's base_ce>3 gate)."""
    ce = np.asarray(ce, dtype=np.float64)
    low = np.zeros(len(ce), dtype=bool)
    low[quartile["Q1"]] = True
    high = np.zeros(len(ce), dtype=bool)
    high[quartile["Q4"]] = True
    masks = {
        "low_ppl_quartile": low,
        "high_ppl_quartile": high,
        "ce_le_3": ce <= threshold,
        "ce_ge_3": ce >= threshold,
        "full": np.ones(len(ce), dtype=bool),
    }
    return masks


def length_matched_random(tokens, target_mask, draws=200, seed=20261229):
    """Random subsets whose token-length decile histogram matches target_mask as closely
    as the pool allows (shortfall is filled from the remaining non-target items)."""
    tokens = np.asarray(tokens, dtype=np.float64)
    target = np.asarray(target_mask, dtype=bool)
    edges = np.quantile(tokens, np.linspace(0.0, 1.0, 11))
    bins = np.clip(np.searchsorted(edges, tokens, side="right") - 1, 0, 9)
    need = {b: int(((bins == b) & target).sum()) for b in range(10)}
    pool = {b: np.where((bins == b) & ~target)[0] for b in range(10)}
    size = int(target.sum())
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(draws):
        pick, used = [], np.zeros(len(tokens), dtype=bool)
        for b, count in need.items():
            if count == 0 or not len(pool[b]):
                continue
            take = min(count, len(pool[b]))
            chosen = rng.choice(pool[b], size=take, replace=False)
            pick.append(chosen)
            used[chosen] = True
        chosen_count = sum(len(x) for x in pick)
        if chosen_count < size:
            rest = np.where(~target & ~used)[0]
            if len(rest) >= size - chosen_count:
                pick.append(rng.choice(rest, size=size - chosen_count, replace=False))
        out.append(np.sort(np.concatenate(pick)) if pick else np.array([], dtype=int))
    return out


def same_size_random(n, size, draws=200, seed=20261229):
    rng = np.random.default_rng(seed)
    return [np.sort(rng.choice(n, size=size, replace=False)) for _ in range(draws)]


def score_subset(G_pool, V_full, lam_full, r, ix, cross, hold_norm2, centered):
    G_sub = G_pool[np.ix_(ix, ix)]
    if centered:
        c_sub = G_sub.sum(1) / len(ix)
        m_sub = float(G_sub.sum()) / (len(ix) ** 2)
        G_use = G_sub - c_sub[:, None] - c_sub[None, :] + m_sub
    else:
        G_use = G_sub
    lam, V = spectrum(G_use)
    if centered:
        M = G_pool[ix, :]
        G12 = M - M.mean(1, keepdims=True) - M.mean(0, keepdims=True) + M.mean()
    else:
        G12 = G_pool[ix, :]
    ov = overlap(G12, V, lam, r, V_full, lam_full, r)
    shift = cross[:, ix].sum(1) / len(ix) if centered else None
    rr = retention(cross[:, ix], V, lam, r, hold_norm2, shift=shift)
    return dict(overlap=float(ov.mean()) if len(ov) else float("nan"),
                retention=float(rr.mean()), n=int(len(ix)))


def summarise(scores):
    out = {}
    for key in ("overlap", "retention"):
        vals = np.array([s[key] for s in scores], dtype=np.float64)
        out[key] = dict(mean=float(vals.mean()), sd=float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
                        q95=float(np.quantile(vals, 0.95)), min=float(vals.min()), max=float(vals.max()))
    return out


def selection_curve(G_pool, V_full, lam_full, r, ce, cross, hold_norm2,
                    centered, fractions=(0.1, 0.25, 0.5, 0.75, 1.0), draws=200):
    """Retention of the subspace rebuilt from a fraction of the pool, ranked by input CE.

    Both directions are reported: `low_ppl` takes the lowest-CE prefix, `high_ppl` the highest.
    """
    ce = np.asarray(ce, dtype=np.float64)
    asc = np.argsort(ce, kind="stable")
    desc = asc[::-1]
    n = len(asc)
    rows = {}
    for frac in fractions:
        k = max(int(round(frac * n)), 2)
        row = dict(k=int(k))
        for tag, order in (("low_ppl", asc), ("high_ppl", desc)):
            ix = np.sort(order[:k])
            row[tag] = score_subset(G_pool, V_full, lam_full, r, ix, cross, hold_norm2, centered)
        row["random"] = summarise([
            score_subset(G_pool, V_full, lam_full, r, jx, cross, hold_norm2, centered)
            for jx in same_size_random(n, k, draws=draws)])
        rows[str(frac)] = row
    return rows
