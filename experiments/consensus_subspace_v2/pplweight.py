"""Perplexity-gradient counterpart of the qlevel analysis.

For one question, grad PPL = PPL * grad CE, so the perplexity-gradient Gram is
diag(PPL) @ G @ diag(PPL). This script rewrites the cached question Gram with the
per-question weight exp(CE) of the same state and loss, then repeats the qlevel numbers.
"""
import argparse
import json
import os

import numpy as np

import attribution
import features
from geometry import (centered_from, effective_rank, energy_share,
                      random_subspace_retention, retention, spectrum)

SETTINGS = (("source", "input"), ("source", "prefix"), ("milestone", "input"), ("milestone", "prefix"))
R_MAIN = 20
R_LIST = (5, 10, 20, 50)
KS = (1, 5, 10, 25, 50, 128, 256)
SEED = 20261229


def read_records(path):
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            rows.append(json.loads(line))
    rows.sort(key=lambda row: row["index"])
    return rows


def role_index(rows, role):
    return np.asarray([row["index"] for row in rows if row["role"] == role], dtype=int)


def analyse(Gq, rows, weight):
    d = np.exp(np.asarray(weight, dtype=np.float64))
    pool, hold, extra = (role_index(rows, role) for role in ("pool", "holdout", "extra"))
    Gp = np.asarray(Gq[np.ix_(pool, pool)], dtype=np.float64) * np.outer(d[pool], d[pool])
    norm2 = np.diag(np.asarray(Gq, dtype=np.float64)) * d ** 2
    hold_norm2, extra_norm2 = norm2[hold], norm2[extra]
    cross_hold = np.asarray(Gq[np.ix_(hold, pool)], dtype=np.float64) * np.outer(d[hold], d[pool])
    cross_extra = np.asarray(Gq[np.ix_(extra, pool)], dtype=np.float64) * np.outer(d[extra], d[pool])
    n = len(pool)
    out = dict(n_pool=int(n), ppl_min=float(d.min()), ppl_median=float(np.median(d)),
               ppl_max=float(d.max()), ppl_share_top10=float(
                   np.sort(d[pool] ** 2)[::-1][:10].sum() / (d[pool] ** 2).sum()))
    for mode in ("raw", "centered"):
        if mode == "centered":
            G_use, c = centered_from(Gp)
        else:
            G_use, c = Gp, np.zeros(n)
        lam, V = spectrum(G_use)
        s = attribution.per_sample(Gp, c, V, lam, R_MAIN, mode == "centered")["s"]
        out[mode] = dict(
            effective_rank=effective_rank(lam),
            energy={str(k): energy_share(lam, k) for k in (1, 5, 20, 50)},
            holdout_retention={str(r): float(retention(cross_hold, V, lam, r, hold_norm2).mean())
                               for r in R_LIST},
            random_in_span={str(r): random_subspace_retention(cross_hold, lam, V, r, hold_norm2,
                                                              draws=200, seed=SEED)
                            for r in (5, 20)},
            extra_retention=float(retention(cross_extra, V, lam, R_MAIN, extra_norm2).mean()),
            concentration=attribution.concentration(s, ks=KS),
            spearman_share_vs_norm=features.spearman(s, norm2[pool]),
        )
    return out


def write_summary(path, report):
    lines = ["# 困惑度梯度口径（逐题乘 PPL）——题目级对照", ""]
    lines.append("权重 `d_i = exp(CE_i)`（同一状态、同一损失的 CE），Gram 记作 `diag(d) G diag(d)`。")
    lines.append("")
    lines.append("| 设置 | 口径 | 有效秩 | top5 | top20 | 留出保留 r20 | 随机方向 r20 | 池外保留 r20 | top10 占比 | 有效样本数 |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for tag, modes in report["settings"].items():
        for mode in ("raw", "centered"):
            b = modes[mode]
            lines.append("| %s | %s | %.2f | %.4f | %.4f | %.5f | %.5f | %.4f | %.4f | %.2f |" % (
                tag, mode, b["effective_rank"], b["energy"]["5"], b["energy"]["20"],
                b["holdout_retention"]["20"], b["random_in_span"]["20"]["mean"], b["extra_retention"],
                b["concentration"]["top"]["10"], b["concentration"]["eff_n"]))
    lines.append("")
    lines.append("权重概览（每题 PPL 的最小 / 中位 / 最大；池内平方权重前 10 占比）：")
    for tag, modes in report["settings"].items():
        lines.append("%s: %.2f / %.2f / %.2f ; 前 10 占比 %.4f" % (
            tag, modes["ppl_min"], modes["ppl_median"], modes["ppl_max"], modes["ppl_share_top10"]))
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--source-records", required=True)
    parser.add_argument("--milestone-records", required=True)
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    records = {"source": read_records(args.source_records),
               "milestone": read_records(args.milestone_records)}
    report = dict(settings={})
    for state, loss in SETTINGS:
        tag = "%s_%s" % (state, loss)
        rows = records[state]
        Gq = np.load(os.path.join(args.cache, "gq_%s.npy" % tag), mmap_mode="r")
        weight = [row["%s_ce" % loss] for row in rows]
        report["settings"][tag] = analyse(Gq, rows, weight)
        print("[pplweight] %s done" % tag, flush=True)
    with open(os.path.join(args.out, "report.json"), "w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=1)
    write_summary(os.path.join(args.out, "summary.md"), report)
    print("[pplweight] written to %s" % args.out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
