"""Question-level recomputation from the cached v2 question Gram.

The v2 report grouped questions in pairs. This script reads the cached 1152x1152
question-level Gram of consensus-v2-analyze3 and repeats the subspace and attribution
numbers with one question per sample, on both the raw and the mean-removed Gram, so the
gap between the v1 (concentrated) and v2 (uniform) attribution can be traced to pairing
versus removal of the common mean direction.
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


def analyse(Gq, rows):
    pool, hold, extra = (role_index(rows, role) for role in ("pool", "holdout", "extra"))
    Gp = np.asarray(Gq[np.ix_(pool, pool)], dtype=np.float64)
    diag = np.diag(np.asarray(Gq, dtype=np.float64))
    hold_norm2, extra_norm2 = diag[hold], diag[extra]
    cross_hold = np.asarray(Gq[np.ix_(hold, pool)], dtype=np.float64)
    cross_extra = np.asarray(Gq[np.ix_(extra, pool)], dtype=np.float64)
    n = len(pool)
    out = dict(n_pool=int(n), n_hold=int(len(hold)), n_extra=int(len(extra)))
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
            lam_head=[float(x) for x in lam[:8]],
            holdout_retention={str(r): float(retention(cross_hold, V, lam, r, hold_norm2).mean())
                               for r in R_LIST},
            random_in_span={str(r): random_subspace_retention(cross_hold, lam, V, r, hold_norm2,
                                                              draws=200, seed=SEED)
                            for r in (5, 20)},
            extra_retention=float(retention(cross_extra, V, lam, R_MAIN, extra_norm2).mean()),
            concentration=attribution.concentration(s, ks=KS),
            spearman_share_vs_norm=features.spearman(s, diag[pool]),
        )
    return out


def write_summary(path, report):
    lines = ["# consensus_subspace_v2 题目级复算（一题一样本，512 题池）", ""]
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
    lines.append("口径说明：`raw` 用未去均值的题目 Gram，`centered` 先减掉池内共同的平均方向；")
    lines.append("`holdout_retention` 是把池子空间套到没参与计算的留出题上的平均覆盖，`random_in_span`")
    lines.append("是同维随机方向在同一留出集上的覆盖。`v1` 用的是单题梯度、池 512 题。")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--records", required=True)
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rows = read_records(args.records)
    report = dict(settings={})
    for state, loss in SETTINGS:
        tag = "%s_%s" % (state, loss)
        Gq = np.load(os.path.join(args.cache, "gq_%s.npy" % tag), mmap_mode="r")
        report["settings"][tag] = analyse(Gq, rows)
        print("[qlevel] %s done" % tag, flush=True)
    with open(os.path.join(args.out, "report.json"), "w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=1)
    write_summary(os.path.join(args.out, "summary.md"), report)
    print("[qlevel] written to %s" % args.out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
