"""Analysis of the v2 consensus-subspace collection.

Everything here works on question-level Gram matrices (n x n, n = 1152) and never
materialises a d x d matrix: the pool subspace, the held-out retention, the per-sample
attribution and the batch-64 comparison are all functions of inner products.
"""

import json
import os
from itertools import combinations

import numpy as np

import attribution
import contracts
import estimators
import features
from geometry import (centered_from, effective_rank, energy_share, mp_rank, mp_top_share,
                      numeric_gate, overlap, random_subspace_retention, retention, spectrum)

SETTINGS = (("source", "input"), ("source", "prefix"),
            ("milestone", "input"), ("milestone", "prefix"))
ENERGY_KS = (1, 2, 5, 10, 20, 32, 64, 128)
R_LIST = (1, 5, 10, 20, 32, 50)
R_MAIN = 20
R_MAX = 64
DRAWS = 200
SUB_FRACS = (0.1, 0.25, 0.5)
SCREEN_FRACS = (0.25, 0.5)
TOP_FRAC = 0.25
SEED = 20261229
BLOCK = 128


def read_records(path):
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            rows.append(json.loads(line))
    rows.sort(key=lambda row: row["index"])
    return rows


def pairs_of(records, role):
    idx = [row["index"] for row in records if row["role"] == role]
    if len(idx) % 2:
        raise ValueError("role %s has an odd question count" % role)
    pairs = np.asarray(idx, dtype=np.int64).reshape(-1, 2)
    if not np.all(pairs[:, 1] - pairs[:, 0] == 1):
        raise ValueError("role %s is not laid out as consecutive question pairs" % role)
    return pairs


def selector(pairs, width):
    M = np.zeros((len(pairs), width), dtype=np.float64)
    rows = np.arange(len(pairs))
    M[rows, pairs[:, 0]] = 0.5
    M[rows, pairs[:, 1]] = 0.5
    return M


def batch_gram(Gq, rows, cols=None):
    left = selector(rows, Gq.shape[0])
    if cols is None:
        return left @ Gq @ left.T
    return left @ Gq @ selector(cols, Gq.shape[1]).T


def question_gram(path, cache, tag):
    target = os.path.join(cache, "gq_%s.npy" % tag)
    if os.path.exists(target):
        return np.load(target)
    X = np.load(path, mmap_mode="r")
    n = X.shape[0]
    G = np.empty((n, n), dtype=np.float64)
    for i in range(0, n, BLOCK):
        A = np.asarray(X[i:i + BLOCK], dtype=np.float32)
        for j in range(i, n, BLOCK):
            block = (A @ np.asarray(X[j:j + BLOCK], dtype=np.float32).T).astype(np.float64)
            G[i:i + BLOCK, j:j + BLOCK] = block
            if j != i:
                G[j:j + BLOCK, i:i + BLOCK] = block.T
    np.save(target, G)
    return G


def question_cross(path_a, path_b, cache, tag):
    target = os.path.join(cache, "gq12_%s.npy" % tag)
    if os.path.exists(target):
        return np.load(target)
    Xa, Xb = np.load(path_a, mmap_mode="r"), np.load(path_b, mmap_mode="r")
    n = Xa.shape[0]
    G = np.empty((n, Xb.shape[0]), dtype=np.float64)
    for i in range(0, n, BLOCK):
        A = np.asarray(Xa[i:i + BLOCK], dtype=np.float32)
        for j in range(0, Xb.shape[0], BLOCK):
            G[i:i + BLOCK, j:j + BLOCK] = (
                A @ np.asarray(Xb[j:j + BLOCK], dtype=np.float32).T).astype(np.float64)
    np.save(target, G)
    return G


def half_overlap(Gp, r):
    """Overlap between the subspaces of the two halves of the pool."""
    h = Gp.shape[0] // 2
    G1 = Gp[:h, :h]
    G2 = Gp[h:2 * h, h:2 * h]
    c1 = G1.sum(1) / h
    c2 = G2.sum(1) / h
    G1c = G1 - c1[:, None] - c1[None, :] + float(G1.sum()) / (h * h)
    G2c = G2 - c2[:, None] - c2[None, :] + float(G2.sum()) / (h * h)
    lam1, V1 = spectrum(G1c)
    lam2, V2 = spectrum(G2c)
    C = Gp[h:2 * h, :h]
    Cc = C - C.mean(0, keepdims=True) - C.mean(1, keepdims=True) + C.mean()
    ov = overlap(Cc, V1, lam1, r, V2, lam2, r)
    return dict(mean=float(ov.mean()) if len(ov) else float("nan"),
                top1=float(ov[0]) if len(ov) else float("nan"),
                null=float(min(r, h - 1)) / float(Gp.shape[0]))


def agreement(s_a, s_b, frac=TOP_FRAC):
    a, b = np.asarray(s_a, dtype=np.float64), np.asarray(s_b, dtype=np.float64)
    k = max(int(round(frac * len(a))), 1)
    top_a = set(np.argsort(a)[::-1][:k].tolist())
    top_b = set(np.argsort(b)[::-1][:k].tolist())
    both = top_a & top_b
    return dict(spearman=features.spearman(a, b),
                top_frac=float(frac), top_shared=int(len(both)),
                top_jaccard=float(len(both) / len(top_a | top_b)),
                top_recall=float(len(both) / k))


def analyse_setting(records, Gq, pairs, dim):
    n_pool = len(pairs["pool"])
    Gp = batch_gram(Gq, pairs["pool"])
    hold = batch_gram(Gq, pairs["holdout"])
    extra = batch_gram(Gq, pairs["extra"])
    hold_norm2, extra_norm2 = np.diag(hold).copy(), np.diag(extra).copy()
    cross_hold = batch_gram(Gq, pairs["holdout"], pairs["pool"])
    cross_extra = batch_gram(Gq, pairs["extra"], pairs["pool"])
    Gpc, c = centered_from(Gp)
    lam, V = spectrum(Gpc)
    lam_raw, _ = spectrum(Gp)

    out = dict(n_pool=int(n_pool), dim=int(dim), n_hold=int(len(pairs["holdout"])),
               n_extra=int(len(pairs["extra"])))
    for tag, lam_use in (("centered", lam), ("raw", lam_raw)):
        out[tag] = dict(
            lam_head=[float(x) for x in lam_use[:10]],
            energy={str(k): energy_share(lam_use, k) for k in ENERGY_KS},
            effective_rank=effective_rank(lam_use),
            mp=mp_rank(lam_use, len(Gp), dim, R_MAX),
            mp_top={str(k): mp_top_share(len(Gp), dim, k) for k in ENERGY_KS},
            random_share={str(r): float(r) / float(dim) for r in R_LIST},
        )
    out["holdout_retention"] = {
        str(r): float(retention(cross_hold, V, lam, r, hold_norm2).mean()) for r in R_LIST}
    out["random_in_span"] = {
        str(r): random_subspace_retention(cross_hold, lam, V, r, hold_norm2, draws=DRAWS, seed=SEED)
        for r in (5, 10, 20, 50)}
    out["half_overlap"] = half_overlap(Gp, R_MAIN)

    att = attribution.per_sample(Gp, c, V, lam, R_MAIN, True)
    out["attribution"] = dict(
        rank=int(att["rank"]),
        concentration=attribution.concentration(att["s"], ks=(1, 5, 10, 25, 50, 64, 128)),
        subset=attribution.subset_sufficiency(Gp, c, V, lam, R_MAIN, att["s"], SUB_FRACS,
                                              cross_hold, hold_norm2, True, draws=DRAWS, seed=SEED),
    )
    rho_extra = retention(cross_extra, V, lam, R_MAIN, extra_norm2)
    out["out_of_sample"] = dict(
        rho_mean=float(rho_extra.mean()), rho_median=float(np.median(rho_extra)),
        rho_full_rank=float(retention(cross_extra, V, lam, len(Gp) - 1, extra_norm2).mean()))

    mgp = estimators.mgp_on_gram(Gpc, len(Gp), dim, R_MAX, cross=cross_hold, norm2=hold_norm2)
    mgp["random_in_span"] = (random_subspace_retention(cross_hold, lam, V, mgp["r"], hold_norm2,
                                                       draws=DRAWS, seed=SEED) if mgp["r"] > 0 else None)
    out["mgp"] = mgp
    out["sensitivity_r"] = estimators.sensitivity_r(Gp, cross_hold, hold_norm2, r_max=50)
    out["half_split"] = {str(r): estimators.half_split_retention(Gp, r) for r in (5, 10, 20, 50)}

    ctx = dict(Gp=Gp, c=c, V=V, lam=lam, cross_hold=cross_hold, hold_norm2=hold_norm2,
               cross_extra=cross_extra, extra_norm2=extra_norm2, s=att["s"],
               rho_extra=rho_extra, dim=dim)
    return out, ctx


def screen(records, pairs, ctx, dataset, seed=SEED):
    """Feature correlations and tail-selection rules. Features come from the source state."""
    values = {name: np.asarray([row[name] for row in records], dtype=np.float64)
              for name in features.MEASURED}
    for name in features.TEXT:
        values[name] = np.asarray([dataset[row["source_index"]][name] for row in records],
                                  dtype=np.float64)
    pool_batch = {name: features.batch_mean(vals, pairs["pool"]) for name, vals in values.items()}
    extra_batch = {name: features.batch_mean(vals, pairs["extra"]) for name, vals in values.items()}
    corr = {name: dict(in_sample=features.spearman(pool_batch[name], ctx["s"]),
                       out_of_sample=features.spearman(extra_batch[name], ctx["rho_extra"]))
            for name in features.ALL}

    n = ctx["Gp"].shape[0]
    draws = {}

    def random_sets(k):
        if k not in draws:
            rng = np.random.default_rng(seed + k)
            draws[k] = [np.sort(rng.choice(n, size=k, replace=False)) for _ in range(DRAWS)]
        return draws[k]

    rules = {}
    for name in features.ALL:
        for frac in SCREEN_FRACS:
            for side in ("high", "low"):
                mask = features.tail_mask(pool_batch[name], frac, side)
                ix = np.sort(np.flatnonzero(mask))
                score = attribution._subset_score(ctx["Gp"], ctx["c"], ctx["V"], ctx["lam"], R_MAIN,
                                                  ix, ctx["cross_hold"], ctx["hold_norm2"], True)
                rand = attribution._summarise([
                    attribution._subset_score(ctx["Gp"], ctx["c"], ctx["V"], ctx["lam"], R_MAIN, j,
                                              ctx["cross_hold"], ctx["hold_norm2"], True)
                    for j in random_sets(len(ix))])
                rules["%s_%s_%d" % (name, side, int(round(frac * 100)))] = dict(
                    k=int(len(ix)), score=score, random=rand)
    return dict(correlations=corr, rules=rules)


def batch64_section(path_dir, records, pairs, dim, pool_ctx, q_dir):
    path = os.path.join(path_dir, "grads_input_b64.npy")
    X64 = np.load(path, mmap_mode="r")
    X64 = np.asarray(X64, dtype=np.float32)
    n64 = X64.shape[0]
    G64 = (X64 @ X64.T).astype(np.float64)
    G64c, _ = centered_from(G64)
    lam64, V64 = spectrum(G64c)
    out = dict(batches=int(n64), dim=int(dim))
    out["centered"] = dict(
        lam_head=[float(x) for x in lam64[:10]],
        energy={str(k): energy_share(lam64, k) for k in ENERGY_KS},
        effective_rank=effective_rank(lam64),
        mp=mp_rank(lam64, n64, dim, R_MAX),
        mp_top={str(k): mp_top_share(n64, dim, k) for k in ENERGY_KS},
        random_share={str(r): float(r) / float(dim) for r in R_LIST})
    Xq = np.load(os.path.join(q_dir, "grads_input.npy"), mmap_mode="r")
    total = Xq.shape[0]
    cross_q = np.empty((n64, total), dtype=np.float64)
    for i in range(0, total, BLOCK):
        cross_q[:, i:i + BLOCK] = (X64 @ np.asarray(Xq[i:i + BLOCK], dtype=np.float32).T)
    cross_pool = cross_q @ selector(pairs["pool"], total).T
    ov = overlap(cross_pool, V64, lam64, R_MAIN, pool_ctx["V"], pool_ctx["lam"], R_MAIN)
    out["overlap_with_pool"] = dict(mean=float(ov.mean()) if len(ov) else float("nan"),
                                    top1=float(ov[0]) if len(ov) else float("nan"),
                                    null=float(R_MAIN) / float(dim))
    return out


def write_summary(path, report):
    lines = ["# consensus_subspace_v2 分析摘要", ""]
    lines.append("## 各设置的池子空间（r=20，`pool` 256 条批梯度，`holdout` 128 条）")
    lines.append("")
    lines.append("| 设置 | 有效秩 | top5 能量 | MP 零模 top5 | MP 秩 | 留出保留 r20 | 同分布零模 r20 | 逐样本前 10 占比 | 有效样本数 |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for tag, block in report["settings"].items():
        c = block["centered"]
        att = block["attribution"]
        lines.append("| %s | %.2f | %.4f | %.4f | %d | %.5f | %.5f | %.4f | %.2f |" % (
            tag, c["effective_rank"], c["energy"]["5"], c["mp_top"]["5"], c["mp"]["r"],
            block["holdout_retention"]["20"], block["random_in_span"]["20"]["mean"],
            att["concentration"]["top"]["10"], att["concentration"]["eff_n"]))
    lines.append("")
    lines.append("## 跨设置主子空间重叠（平均平方余弦，r=20）")
    lines.append("")
    lines.append("| 对比 | 平均 | 最大 | 随机方向 |")
    lines.append("|---|---|---|---|")
    for tag, block in report["cross_overlap"].items():
        lines.append("| %s | %.4f | %.4f | %.6f |" % (
            tag, block["mean"], block["top1"], block["null"]))
    lines.append("")
    lines.append("## 逐样本贡献的一致性（`milestone` 状态）")
    lines.append("")
    for tag, block in report["agreement"].items():
        lines.append("- %s：Spearman %.3f，前四分之一重合 %d 条，Jaccard %.3f" % (
            tag, block["spearman"], block["top_shared"], block["top_jaccard"]))
    lines.append("")
    lines.append("## 特征与贡献的相关（`milestone`，特征取自 `source` 状态）")
    lines.append("")
    for tag, block in report["screening"].items():
        lines.append("### %s" % tag)
        lines.append("")
        lines.append("| 特征 | 池内 Spearman | 池外 Spearman |")
        lines.append("|---|---|---|")
        for name, corr in block["correlations"].items():
            lines.append("| %s | %.3f | %.3f |" % (name, corr["in_sample"], corr["out_of_sample"]))
        lines.append("")
    lines.append("## 按特征尾部筛批后的留出保留（`milestone`）")
    lines.append("")
    for tag, block in report["screening"].items():
        lines.append("### %s" % tag)
        lines.append("")
        lines.append("| 规则 | 批数 | 保留 | 同规模随机均值 | 随机 q95 |")
        lines.append("|---|---|---|---|---|")
        for name, rule in block["rules"].items():
            lines.append("| %s | %d | %.5f | %.5f | %.5f |" % (
                name, rule["k"], rule["score"]["retention"], rule["random"]["retention"]["mean"],
                rule["random"]["retention"]["q95"]))
        lines.append("")
    if report.get("batch64"):
        b64 = report["batch64"]
        lines.append("## batch 64 参照（`milestone`，78 批，仅 input 损失）")
        lines.append("")
        lines.append("- 有效秩 %.2f，top5 能量 %.4f，MP 秩 %d，与 batch 2 池子空间重叠 %.4f（随机 %.6f）" % (
            b64["centered"]["effective_rank"], b64["centered"]["energy"]["5"],
            b64["centered"]["mp"]["r"], b64["overlap_with_pool"]["mean"],
            b64["overlap_with_pool"]["null"]))
        lines.append("")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


def run(out, source, milestone, batch64):
    os.makedirs(out, exist_ok=True)
    cache = os.path.join(out, "cache")
    os.makedirs(cache, exist_ok=True)
    dirs = {"source": source, "milestone": milestone}
    records = {state: read_records(os.path.join(path, "records.jsonl"))
               for state, path in dirs.items()}
    key = lambda rows: [(row["index"], row["source_index"], row["role"]) for row in rows]
    if key(records["source"]) != key(records["milestone"]):
        raise ValueError("source and milestone collections are not aligned question by question")
    with open(os.path.join(source, "layout.json"), encoding="utf-8") as handle:
        layout = json.load(handle)
    pairs = {role: pairs_of(records["source"], role) for role in ("pool", "holdout", "extra")}
    dims = {"source": int(layout["sizes"]["B"]), "milestone": int(layout["total"])}

    grams, paths = {}, {}
    for state in ("source", "milestone"):
        for loss in contracts.LOSSES:
            tag = "%s_%s" % (state, loss)
            paths[tag] = os.path.join(dirs[state], "grads_%s.npy" % loss)
            grams[tag] = question_gram(paths[tag], cache, tag)
            print("[analyse] gram %s" % tag, flush=True)
    crosses = {}
    for a, b in combinations([("%s_%s" % s) for s in SETTINGS], 2):
        crosses["%s|%s" % (a, b)] = question_cross(paths[a], paths[b], cache, "%s__%s" % (a, b))
        print("[analyse] cross %s|%s" % (a, b), flush=True)

    report = dict(numeric=dict())
    probe = np.load(paths["milestone_input"], mmap_mode="r")
    report["numeric"]["gate"] = numeric_gate(probe, grams["milestone_input"], pairs=256, tol=1e-3)

    settings, contexts = {}, {}
    for tag in ["%s_%s" % s for s in SETTINGS]:
        state, loss = tag.split("_")
        block, ctx = analyse_setting(records[state], grams[tag], pairs, dims[state])
        settings[tag], contexts[tag] = block, ctx
        print("[analyse] setting %s done" % tag, flush=True)
    report["settings"] = settings

    report["cross_overlap"] = {}
    for a, b in combinations(["%s_%s" % s for s in SETTINGS], 2):
        G12 = batch_gram(crosses["%s|%s" % (a, b)], pairs["pool"], pairs["pool"])
        ov = overlap(G12, contexts[a]["V"], contexts[a]["lam"], R_MAIN,
                     contexts[b]["V"], contexts[b]["lam"], R_MAIN)
        report["cross_overlap"]["%s vs %s" % (a, b)] = dict(
            mean=float(ov.mean()) if len(ov) else float("nan"),
            top1=float(ov[0]) if len(ov) else float("nan"),
            null=float(R_MAIN) / float(min(contexts[a]["dim"], contexts[b]["dim"])))
    print("[analyse] cross overlap done", flush=True)

    report["agreement"] = {
        "milestone input vs prefix": agreement(contexts["milestone_input"]["s"],
                                               contexts["milestone_prefix"]["s"]),
        "source input vs prefix": agreement(contexts["source_input"]["s"],
                                            contexts["source_prefix"]["s"]),
        "source vs milestone input": agreement(contexts["source_input"]["s"],
                                               contexts["milestone_input"]["s"]),
    }

    dataset_rows = contracts.load_records()
    dataset = {}
    for row in dataset_rows.values():
        dataset[row["source_index"]] = features.text_features(row)
    report["screening"] = {}
    for loss in contracts.LOSSES:
        tag = "milestone_%s" % loss
        report["screening"][tag] = screen(records["source"], pairs, contexts[tag], dataset)
        print("[analyse] screening %s done" % tag, flush=True)

    if batch64:
        report["batch64"] = batch64_section(batch64, records["milestone"], pairs, dims["milestone"],
                                            contexts["milestone_input"], dirs["milestone"])
        print("[analyse] batch64 done", flush=True)

    with open(os.path.join(out, "report.json"), "w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=1)
    write_summary(os.path.join(out, "summary.md"), report)
    print("[analyse] written to %s" % out, flush=True)
    return 0
