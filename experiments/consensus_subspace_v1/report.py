"""CPU analysis for consensus_subspace_v1: groups A (structure), B (attribution),
C (pre-backward features and selection), D (estimator transferability)."""

import csv
import json
import math
from pathlib import Path

import numpy as np

import attribution as att
import estimators as est
import features as fea
import geometry as geo

DIM = 663552
PRIMARY_R = 20
PAPER_R = 25
R_LIST = (1, 5, 10, 20, 25, 50)
KS_FRACS = (0.05, 0.10, 0.25)
ENERGY_KS = (1, 5, 10, 20, 25, 50, 100)
FEATURES = ("ce", "ppl", "tokens", "nll_std", "nll_max", "digits", "punct", "upper", "unique", "repeat3")


def jsonable(value):
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, (np.floating, np.integer)):
        return float(value) if isinstance(value, np.floating) else int(value)
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    return value


def load_source(source):
    source = Path(source)
    X = np.load(source / "gradients.npy", mmap_mode="r", allow_pickle=False)
    samples = [json.loads(line) for line in (source / "samples.jsonl").read_text().splitlines()]
    settings = json.loads((source / "settings.json").read_text())
    params = json.loads((source / "parameters.json").read_text())
    if X.dtype != np.float32 or X.shape[1] != DIM or X.shape[0] != len(samples):
        raise ValueError("Gradient matrix shape or dtype")
    if settings["stage"] != "collect":
        raise ValueError("Analysis requires the collect stage")
    offsets, sizes, shapes = [], [], []
    for item in params["layout"]:
        if item["offset"] is not None:
            offsets.append(item["offset"])
            sizes.append(int(np.prod(item["shape"])))
            shapes.append(tuple(item["shape"]))
    if len(offsets) != 72 or sum(sizes) != DIM:
        raise ValueError("Block layout")
    if [s["source_index"] for s in samples] != settings["order"]:
        raise ValueError("Sample order")
    return X, samples, settings, offsets, sizes, shapes


def write_csv(path, rows, keys=None):
    rows = list(rows)
    if not rows:
        Path(path).write_text("", encoding="utf8")
        return
    keys = keys or list(rows[0])
    with Path(path).open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for row in rows:
            w.writerow({k: row.get(k, "") for k in keys})


def _center(M):
    c = M.sum(1) / M.shape[0]
    m = float(M.sum()) / (M.shape[0] ** 2)
    return M - c[:, None] - c[None, :] + m


def _spectra(M):
    lam, V = geo.spectrum(M)
    return dict(lam=lam, V=V,
                energy={str(k): geo.energy_share(lam, k) for k in ENERGY_KS},
                eff_rank=geo.effective_rank(lam))


def group_a(G, pool, hold, diag):
    G_pool = G[np.ix_(pool, pool)]
    Gc_pool, c_pool = geo.centered_from(G_pool)
    Gp_pool = geo.perp_from(G_pool)
    cross = G[np.ix_(hold, pool)]
    hold_norm2 = diag[hold]
    n = len(pool)
    d_pool = np.sqrt(np.maximum(np.diag(G_pool), 1e-300))
    d_hold = np.sqrt(np.maximum(diag[hold], 1e-300))
    G_unit = G_pool / np.outer(d_pool, d_pool)
    cross_unit = cross / np.outer(d_hold, d_pool)
    unit_norm2 = np.ones_like(hold_norm2)

    out = dict(n_pool=int(n), n_holdout=int(len(hold)))
    out["spectra"] = {}
    for name, M in (("raw", G_pool), ("centered", Gc_pool), ("perp", Gp_pool), ("unit", G_unit)):
        sp = _spectra(M)
        out["spectra"][name] = dict(energy=sp["energy"], eff_rank=sp["eff_rank"],
                                    mp_global=geo.mp_rank(sp["lam"], n, DIM, 32))

    out["halves"] = {}
    h1, h2 = pool[: n // 2], pool[n // 2:]
    for name in ("raw", "centered", "unit"):
        M1 = G[np.ix_(h1, h1)]
        M2 = G[np.ix_(h2, h2)]
        if name == "centered":
            M1, M2 = _center(M1), _center(M2)
        elif name == "unit":
            u1 = np.sqrt(np.maximum(np.diag(M1), 1e-300))
            u2 = np.sqrt(np.maximum(np.diag(M2), 1e-300))
            M1 = M1 / np.outer(u1, u1)
            M2 = M2 / np.outer(u2, u2)
        lam1, V1 = geo.spectrum(M1)
        lam2, V2 = geo.spectrum(M2)
        G12 = G[np.ix_(h1, h2)]
        if name == "unit":
            G12 = G12 / np.outer(u1, u2)
        out["halves"][name] = {}
        for k in (1, 5, 10, 25):
            ov = geo.overlap(G12, V1, lam1, k, V2, lam2, k)
            out["halves"][name][str(k)] = float(ov.mean()) if len(ov) else float("nan")

    out["retention"] = {}
    mu2 = float(G_pool.sum()) / (n * n)
    cross_perp = cross - np.outer(geo.mean_dot(cross), c_pool) / mu2
    for name, M, cross_m, norm_m in (
            ("raw", G_pool, cross, hold_norm2),
            ("centered", Gc_pool, cross, hold_norm2),
            ("perp", Gp_pool, cross_perp, hold_norm2),
            ("unit", G_unit, cross_unit, unit_norm2)):
        lam, V = geo.spectrum(M)
        shift = geo.mean_dot(cross) if name == "centered" else None
        out["retention"][name] = {}
        for r in R_LIST:
            rr = geo.retention(cross_m, V, lam, r, norm_m, shift=shift)
            out["retention"][name][str(r)] = float(rr.mean())
    return out, dict(G_pool=G_pool, Gc_pool=Gc_pool, c_pool=c_pool, Gp_pool=Gp_pool,
                     G_unit=G_unit, cross=cross, hold_norm2=hold_norm2,
                     cross_unit=cross_unit, unit_norm2=unit_norm2,
                     shift_hold=geo.mean_dot(cross))


def group_b(parts, ce):
    G_pool = parts["G_pool"]
    c_pool = parts["c_pool"]
    groups = fea.quartile_groups(ce)
    out, per_sample = {}, {}
    for name, base, centered, cross_m, norm_m in (
            ("centered", G_pool, True, parts["cross"], parts["hold_norm2"]),
            ("raw", G_pool, False, parts["cross"], parts["hold_norm2"]),
            ("unit", parts["G_unit"], False, parts["cross_unit"], parts["unit_norm2"])):
        M = _center(base) if centered else base
        lam, V = geo.spectrum(M)
        res = att.per_sample(base, c_pool, V, lam, PRIMARY_R, centered)
        s, rho = res["s"], res["rho"]
        per_sample[name] = dict(rho=rho, s=s)
        cos = att.pairwise_cosine(base)
        within = {}
        for qname, ix in groups.items():
            sub = cos[np.ix_(ix, ix)]
            k = len(ix)
            within[qname] = float((sub.sum() - np.trace(sub)) / (k * (k - 1)))
        cross_cos = {}
        qnames = list(groups)
        for i, a in enumerate(qnames):
            for b in qnames[i + 1:]:
                cross_cos[f"{a}-{b}"] = float(cos[np.ix_(groups[a], groups[b])].mean())
        out[name] = dict(
            rank=int(res["rank"]),
            concentration=att.concentration(s),
            rho_mean=float(rho.mean()), rho_median=float(np.median(rho)),
            rho_by_quartile={q: float(rho[ix].mean()) for q, ix in groups.items()},
            s_by_quartile={q: float(s[ix].sum()) for q, ix in groups.items()},
            cos_within=within, cos_between=cross_cos,
            groups=att.group_summary(base, res["A"], res["R"], groups),
            subset=att.subset_sufficiency(base, c_pool, V, lam, PRIMARY_R, s, KS_FRACS,
                                          cross_m, norm_m, centered),
        )
    return out, per_sample, groups


def group_c(G_pool, cross, hold_norm2, samples_pool, groups, per_sample, r=PRIMARY_R):
    out = {}
    cols = {name: np.array([s[name] for s in samples_pool], dtype=np.float64) for name in FEATURES}
    lam, V = geo.spectrum(_center(G_pool))
    s = per_sample["centered"]["s"]
    rho = per_sample["centered"]["rho"]
    assoc = {}
    for name, values in cols.items():
        assoc[name] = dict(spearman_s=fea.spearman(values, s), spearman_rho=fea.spearman(values, rho))
    controls = [np.log(np.maximum(cols["tokens"], 1.0)), cols["tokens"]]
    assoc["ce"]["partial_s_given_length"] = fea.partial(cols["ce"], s, controls)
    assoc["ce"]["partial_rho_given_length"] = fea.partial(cols["ce"], rho, controls)
    out["association"] = assoc
    out["quartile_cutoffs"] = {q: dict(ce_min=float(cols["ce"][ix].min()),
                                       ce_max=float(cols["ce"][ix].max()),
                                       tokens_mean=float(cols["tokens"][ix].mean()),
                                       rho_mean=float(rho[ix].mean()),
                                       s_sum=float(s[ix].sum())) for q, ix in groups.items()}
    masks = fea.rule_masks(cols["ce"], groups)
    rules = {}
    for name, mask in masks.items():
        ix = np.where(mask)[0]
        if len(ix) < 2:
            rules[name] = dict(n=int(len(ix)), skipped=True)
            continue
        score = fea.score_subset(G_pool, V, lam, r, ix, cross, hold_norm2, True)
        baseline = fea.summarise([fea.score_subset(G_pool, V, lam, r, jx, cross, hold_norm2, True)
                                  for jx in fea.same_size_random(G_pool.shape[0], len(ix))])
        rules[name] = dict(n=int(len(ix)), score=score, random=baseline)
    low = masks["low_ppl_quartile"]
    length_matched = fea.summarise([
        fea.score_subset(G_pool, V, lam, r, ix, cross, hold_norm2, True)
        for ix in fea.length_matched_random(cols["tokens"], low)])
    rules["length_matched_random"] = dict(n=int(low.sum()), random=length_matched)
    out["rules"] = rules
    out["selection_curve"] = fea.selection_curve(G_pool, V, lam, r, cols["ce"], cross,
                                                 hold_norm2, True)
    return out, cols


def source_em(source_jsonl, order):
    """Offline diagnostic only: Source EM per source_index. Never used for selection."""
    path = Path(source_jsonl)
    if not path.is_file():
        return None
    metrics = {}
    for line in path.read_text(encoding="utf8").splitlines():
        row = json.loads(line)
        metrics[int(row["source_index"])] = row
    out = {}
    for i in order:
        row = metrics.get(i, {})
        out[i] = float(row.get("score", float("nan")))
    return out


def group_d(X, G, G_pool, cross, hold_norm2, offsets, sizes, pool, out_dir, blocks=True):
    out = dict(constants=est.constants())
    Gc_pool, _ = geo.centered_from(G_pool)
    lam_pool, V_pool = geo.spectrum(Gc_pool)
    out["mgp_global"] = est.mgp_on_gram(Gc_pool, len(pool), DIM, 32, cross, hold_norm2,
                                        V_pool, lam_pool)
    out["mgp_global_at_n32"] = est.mgp_on_gram(_center(G_pool[:32, :32]), 32, DIM, 32)
    out["lcotta"] = {}
    shift_hold = geo.mean_dot(cross)
    for r in (PRIMARY_R, PAPER_R):
        rr = geo.retention(cross, V_pool, lam_pool, r, hold_norm2, shift=shift_hold)
        out["lcotta"][str(r)] = dict(r=int(r), retention=float(rr.mean()))
    out["sensitivity_r"] = est.sensitivity_r(G_pool, cross, hold_norm2, centered=True)
    out["sensitivity_r_raw"] = est.sensitivity_r(G_pool, cross, hold_norm2, centered=False)
    out["queue"] = est.summarise_queue(est.queue_simulation(G, ks=(10, 25, 50, 100),
                                                            r=PRIMARY_R, step=8))
    if blocks:
        per_block = []
        Gb = np.empty((len(offsets), G.shape[0], G.shape[0]), dtype=np.float64)
        for b, (off, size) in enumerate(zip(offsets, sizes)):
            A = np.asarray(X[:, off:off + size], dtype=np.float32)
            Gb[b] = (A @ A.T).astype(np.float64)
        for b, (off, size) in enumerate(zip(offsets, sizes)):
            sub = Gb[b][np.ix_(pool, pool)]
            info = est.mgp_on_gram(_center(sub), len(pool), size, 32)
            info["index"] = int(b)
            info["d"] = int(size)
            info["energy_share"] = float(np.trace(sub) / np.trace(G_pool))
            info["half_retention_at_mp_rank"] = (est.half_split_retention(Gb[b][np.ix_(pool, pool)], info["r"])
                                                 if info["r"] > 0 else 0.0)
            info["half_retention_at_20"] = est.half_split_retention(Gb[b][np.ix_(pool, pool)], PRIMARY_R)
            info["as_is_n32"] = est.mgp_on_gram(_center(sub[:32, :32]), 32, size, 32)
            per_block.append(info)
        out["blocks"] = per_block
        np.save(Path(out_dir) / "block_grams.npy", Gb.astype(np.float32), allow_pickle=False)
    return out


def verdicts(R):
    a = R["A"]
    centered_ret5 = a["retention"]["centered"]["5"]
    half5 = a["halves"]["centered"]["5"]
    structure = bool(centered_ret5 >= 0.20 and half5 >= 0.45)
    full_ret = a["retention"]["centered"][str(PRIMARY_R)]
    sub = R["B"]["centered"]["subset"]
    top = sub[str(KS_FRACS[1])]
    subset_ok = bool(top["rules"]["oracle"]["retention"] >= 0.8 * full_ret
                     and top["rules"]["oracle"]["retention"] > top["random"]["retention"]["q95"])
    rules = R["C"]["rules"]
    best, best_score = None, -1.0
    for name, item in rules.items():
        if "score" in item and item["score"]["retention"] > best_score:
            best, best_score = name, item["score"]["retention"]
    random_q95 = rules[best]["random"]["retention"]["q95"] if best else float("nan")
    selection_ok = bool(best is not None and best_score >= 0.7 * full_ret
                        and best_score > random_q95)
    d = R["D"]
    lc = d["lcotta"][str(PRIMARY_R)]
    mgp = d["mgp_global"]
    estimator_ok = bool(lc["retention"] >= 0.8 * full_ret and not mgp["degenerate"])
    return dict(
        structure=dict(ok=structure, centered_retention_top5=centered_ret5,
                       half_overlap_top5=half5, thresholds=dict(retention=0.20, half=0.45)),
        subset_sufficiency=dict(ok=subset_ok, oracle_top10=top["rules"]["oracle"]["retention"],
                                random_q95=top["random"]["retention"]["q95"],
                                full_pool=full_ret),
        prefilter=dict(ok=selection_ok, best_rule=best, best_retention=best_score,
                       random_q95=random_q95, full_pool=full_ret),
        estimator=dict(ok=estimator_ok, lcotta_r20=lc["retention"], mgp_rank=mgp["r"],
                       mgp_degenerate=mgp["degenerate"], full_pool=full_ret),
        negative_exit=("structure_failed" if not structure
                       else ("online_only" if not selection_ok else "prefilter_supported")),
    )


def write_report(out, R):
    a, b, c, d, v = R["A"], R["B"], R["C"], R["D"], R["verdicts"]
    lines = ["# consensus_subspace_v1 · 分析报告", ""]
    lines.append(f"- 池 n={a['n_pool']}，留出 n={a['n_holdout']}，维度 d={DIM}，主秩 r={PRIMARY_R}")
    lines.append(f"- Gram 数值闸门：{R['gate']}")
    lines.append("")
    lines.append("## A 组 · 结构")
    lines.append("")
    lines.append("| 口径 | top-1 | top-5 | top-10 | top-25 | 有效秩 | MP 秩(全局) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for name in ("raw", "centered", "perp", "unit"):
        sp = a["spectra"][name]
        e = sp["energy"]
        lines.append(f"| {name} | {e['1']:.4f} | {e['5']:.4f} | {e['10']:.4f} | {e['25']:.4f} | "
                     f"{sp['eff_rank']:.2f} | {sp['mp_global']['r']} |")
    lines.append("")
    lines.append("留出覆盖（均值）：")
    lines.append("")
    lines.append("| 口径 | " + " | ".join(f"r={r}" for r in R_LIST) + " |")
    lines.append("|---|" + "---:|" * len(R_LIST))
    for name in ("raw", "centered", "perp", "unit"):
        lines.append(f"| {name} | " + " | ".join(f"{a['retention'][name][str(r)]:.4f}" for r in R_LIST) + " |")
    lines.append("")
    lines.append("池拆半重合（主角余弦平方均值）：")
    lines.append("")
    lines.append("| 口径 | k=1 | k=5 | k=10 | k=25 |")
    lines.append("|---|---:|---:|---:|---:|")
    for name in ("raw", "centered", "unit"):
        h = a["halves"][name]
        lines.append(f"| {name} | {h['1']:.4f} | {h['5']:.4f} | {h['10']:.4f} | {h['25']:.4f} |")
    lines.append("")
    lines.append("## B 组 · 归属（中心化，r=%d）" % PRIMARY_R)
    lines.append("")
    for name in ("centered", "raw", "unit"):
        item = b[name]
        conc = item["concentration"]
        lines.append(f"### {name}")
        lines.append("")
        lines.append(f"- 逐题通过率 ρ：均值 {item['rho_mean']:.4f}，中位 {item['rho_median']:.4f}")
        lines.append(f"- 能量份额集中度：top-10 {conc['top'].get('10', float('nan')):.4f}，"
                     f"有效样本数 {conc['eff_n']:.1f}，Gini {conc['gini']:.4f}")
        lines.append(f"- 按 PPL 四分位的 ρ：" + "，".join(
            f"{q} {val:.4f}" for q, val in item["rho_by_quartile"].items()))
        lines.append(f"- 按 PPL 四分位的 s 合计：" + "，".join(
            f"{q} {val:.4f}" for q, val in item["s_by_quartile"].items()))
        lines.append(f"- 组内平均余弦：" + "，".join(
            f"{q} {val:.4f}" for q, val in item["cos_within"].items()))
        lines.append(f"- 组间平均余弦：" + "，".join(
            f"{k} {val:.4f}" for k, val in item["cos_between"].items()))
        lines.append("- 分组的两法方向构成：" + "，".join(
            f"{q}: in_share {g['in_share']:.4f} / out_share {g['out_share']:.4f}"
            for q, g in item["groups"].items()))
        lines.append("")
        for frac, sub in item["subset"].items():
            orc = sub["rules"]["oracle"]
            rnd = sub["random"]
            lines.append(f"- 子集 {frac}（k={sub['k']}）：oracle 覆盖 {orc['retention']:.4f} "
                         f"（重合 {orc['overlap']:.4f}）；随机 覆盖 {rnd['retention']['mean']:.4f} "
                         f"（95分位 {rnd['retention']['q95']:.4f}）")
        lines.append("")
    lines.append("## C 组 · 前置特征与筛选")
    lines.append("")
    lines.append("| 特征 | Spearman(s) | Spearman(ρ) |")
    lines.append("|---|---:|---:|")
    for name in FEATURES:
        item = c["association"][name]
        lines.append(f"| {name} | {item['spearman_s']:.4f} | {item['spearman_rho']:.4f} |")
    lines.append("")
    lines.append(f"- 控制长度后 CE 与 s 的偏相关：{c['association']['ce']['partial_s_given_length']:.4f}；"
                 f"与 ρ：{c['association']['ce']['partial_rho_given_length']:.4f}")
    lines.append("")
    lines.append("| 规则 | 选取数 | 留出覆盖 | 同规模随机均值 | 随机95分位 |")
    lines.append("|---|---:|---:|---:|---:|")
    for name, item in c["rules"].items():
        if "score" in item:
            lines.append(f"| {name} | {item['n']} | {item['score']['retention']:.4f} | "
                         f"{item['random']['retention']['mean']:.4f} | {item['random']['retention']['q95']:.4f} |")
        elif "random" in item:
            lines.append(f"| {name} | {item['n']} | - | {item['random']['retention']['mean']:.4f} | "
                         f"{item['random']['retention']['q95']:.4f} |")
    lines.append("")
    lines.append("选择率–覆盖曲线（按输入 CE 排序取前 q）：")
    lines.append("")
    lines.append("| 比例 | 选取数 | 低 PPL 覆盖 | 随机均值 | 随机95分位 |")
    lines.append("|---:|---:|---:|---:|---:|")
    for frac, row in c["selection_curve"].items():
        lines.append(f"| {frac} | {row['k']} | {row['low_ppl']['retention']:.4f} | "
                     f"{row['random']['retention']['mean']:.4f} | {row['random']['retention']['q95']:.4f} |")
    lines.append("")
    if "source_em" in c:
        lines.append(f"- 离线诊断（Source EM × PPL 四分位，仅事后分析）：{c['source_em']}")
        lines.append("")
    lines.append("## D 组 · 估计器可迁移性")
    lines.append("")
    lines.append("### 几何常数")
    lines.append("")
    lines.append("| n | d | γ | MP 中位数 | 体边系数 | 秩上限 | 队列 MB | Gram GFLOP |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|")
    for row in d["constants"]:
        lines.append(f"| {row['n']} | {row['d']} | {row['gamma']:.1f} | {row['mp_median']:.4f} | "
                     f"{row['edge_factor']:.1f} | {row['rank_cap']} | {row['queue_mb']:.1f} | "
                     f"{row['gram_gflop']:.1f} |")
    lines.append("")
    lines.append("### 代入实测谱")
    lines.append("")
    mg = d["mgp_global"]
    lines.append(f"- MGP（全局中心化，n={a['n_pool']}，d={DIM}）：γ={mg['gamma']:.1f}，"
                 f"σ̂²={mg['sigma2']:.3e}，τ={mg['tau']:.3e}，spike={mg['spikes']}，r̂={mg['r']}，"
                 f"留出覆盖 {mg['retention']:.4f}")
    m32 = d["mgp_global_at_n32"]
    lines.append(f"- MGP 原样（n=32 缓冲）：γ={m32['gamma']:.1f}，τ={m32['tau']:.3e}，r̂={m32['r']}")
    for r, item in d["lcotta"].items():
        lines.append(f"- LCoTTA 固定秩 r={r}（居中）：留出覆盖 {item['retention']:.4f}")
    lines.append("")
    lines.append("### 队列模拟（θ₀ 固定）")
    lines.append("")
    lines.append("| k | 实际秩 | 窗口数 | 覆盖均值 | 覆盖最小 | 覆盖最大 | 相邻窗口重合均值 |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|")
    for k, item in d["queue"].items():
        lines.append(f"| {k} | {item['rank']} | {item['windows']} | {item['retention_mean']:.4f} | "
                     f"{item['retention_min']:.4f} | {item['retention_max']:.4f} | "
                     f"{item['drift_mean']:.4f} |")
    lines.append("")
    if "blocks" in d:
        ranks = [b["r"] for b in d["blocks"]]
        lines.append(f"- 逐块 MGP（n={a['n_pool']}）：r̂ 分布 min={min(ranks)} max={max(ranks)} "
                     f"median={float(np.median(ranks)):.1f}，退化块数 {sum(1 for x in ranks if x == 0)}/72")
        asis = [b["as_is_n32"]["r"] for b in d["blocks"]]
        lines.append(f"- 逐块 MGP 原样 n=32：r̂ 分布 min={min(asis)} max={max(asis)}，"
                     f"退化块数 {sum(1 for x in asis if x == 0)}/72")
        lines.append("")
    lines.append("## 判据结论")
    lines.append("")
    for key, item in v.items():
        if isinstance(item, dict):
            detail = {k: val for k, val in item.items() if k != "ok"}
            lines.append(f"- **{key}**：ok={item['ok']}；{detail}")
        else:
            lines.append(f"- **{key}**：{item}")
    lines.append("")
    (Path(out) / "REPORT.md").write_text("\n".join(lines), encoding="utf8")


def analyze(source, out, figures=False, blocks=True, source_cache=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    X, samples, settings, offsets, sizes, shapes = load_source(source)
    n = X.shape[0]
    roles = settings["roles"]
    pool = np.arange(*roles["pool"])
    hold = np.arange(*roles["holdout"])
    G = geo.gram(X)
    gate = geo.numeric_gate(X, G)
    diag = np.diag(G).copy()
    np.save(out / "gram.npy", G.astype(np.float32), allow_pickle=False)

    A, parts = group_a(G, pool, hold, diag)
    samples_pool = [samples[i] for i in pool]
    ce_pool = np.array([s["ce"] for s in samples_pool], dtype=np.float64)
    B, per_sample, groups = group_b(parts, ce_pool)
    C, cols = group_c(parts["G_pool"], parts["cross"], parts["hold_norm2"], samples_pool,
                      groups, per_sample)
    if source_cache:
        em = source_em(source_cache, [s["source_index"] for s in samples_pool])
        if em is not None:
            vals = np.array([em[s["source_index"]] for s in samples_pool], dtype=np.float64)
            C["source_em"] = {q: float(np.nanmean(vals[ix])) for q, ix in groups.items()}
            C["source_em"]["overall"] = float(np.nanmean(vals))
    D = group_d(X, G, parts["G_pool"], parts["cross"], parts["hold_norm2"],
                offsets, sizes, pool, out, blocks=blocks)

    R = dict(protocol=settings["protocol"], experiment_id=settings["experiment_id"],
             order_sha=settings["order_sha"], n=int(n), gate=gate, A=A, B=B, C=C, D=D)
    R["verdicts"] = verdicts(R)

    np.save(out / "attribution_centered.npy",
            np.stack([per_sample["centered"]["rho"], per_sample["centered"]["s"],
                      per_sample["raw"]["rho"], per_sample["raw"]["s"]], 1).astype(np.float64),
            allow_pickle=False)
    rows = []
    for i, s in enumerate(samples_pool):
        rows.append(dict(source_index=s["source_index"], row=int(pool[i]), ce=s["ce"], ppl=s["ppl"],
                         tokens=s["tokens"], nll_std=s["nll_std"], nll_max=s["nll_max"],
                         digits=s["digits"], punct=s["punct"], upper=s["upper"], unique=s["unique"],
                         repeat3=s["repeat3"], norm=s["norm"],
                         rho_centered=float(per_sample["centered"]["rho"][i]),
                         s_centered=float(per_sample["centered"]["s"][i]),
                         rho_raw=float(per_sample["raw"]["rho"][i]),
                         s_raw=float(per_sample["raw"]["s"][i]),
                         rho_unit=float(per_sample["unit"]["rho"][i]),
                         s_unit=float(per_sample["unit"]["s"][i])))
    write_csv(out / "attribution.csv", rows)
    write_csv(out / "estimator_constants.csv", D["constants"])
    write_csv(out / "blocks.csv", D.get("blocks", []))
    write_csv(out / "sensitivity.csv",
              [dict(mode="centered", **r) for r in D["sensitivity_r"]]
              + [dict(mode="raw", **r) for r in D["sensitivity_r_raw"]])
    write_csv(out / "selection_curve.csv",
              [dict(frac=f, k=row["k"], low_ppl=row["low_ppl"]["retention"],
                    random_mean=row["random"]["retention"]["mean"],
                    random_q95=row["random"]["retention"]["q95"])
               for f, row in C["selection_curve"].items()])
    write_csv(out / "spectra.csv",
              [dict(mode=name, k=k, energy=val)
               for name, item in A["spectra"].items() for k, val in item["energy"].items()])
    write_csv(out / "retention.csv",
              [dict(mode=name, r=r, retention=val)
               for name, item in A["retention"].items() for r, val in item.items()])
    write_csv(out / "halves.csv",
              [dict(mode=name, k=k, overlap=val)
               for name, item in A["halves"].items() for k, val in item.items()])
    (out / "analysis.json").write_text(
        json.dumps(jsonable(R), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")
    write_report(out, R)
    if figures:
        _figures(out, R, parts, cols)
    return R


def _figures(out, R, parts, cols):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # optional dependency
        (out / "figures.txt").write_text(f"figures skipped: {exc}", encoding="utf8")
        return
    G_pool = parts["G_pool"]
    lam_raw, _ = geo.spectrum(G_pool)
    lam_c, _ = geo.spectrum(_center(G_pool))
    lam_p, _ = geo.spectrum(geo.perp_from(G_pool))
    fig, ax = plt.subplots(figsize=(6, 4))
    for name, lam in (("raw", lam_raw), ("centered", lam_c), ("perp", lam_p)):
        share = np.cumsum(lam) / max(float(lam.sum()), 1e-300)
        ax.plot(np.arange(1, 51), share[:50], label=name)
    ax.set_xlabel("rank")
    ax.set_ylabel("cumulative energy share")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "spectrum.png", dpi=120)
    plt.close(fig)

    curve = R["C"]["selection_curve"]
    keys = list(curve)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot([float(k) for k in keys], [curve[k]["low_ppl"]["retention"] for k in keys],
            marker="o", label="low PPL prefix")
    ax.plot([float(k) for k in keys], [curve[k]["random"]["retention"]["mean"] for k in keys],
            marker="s", label="same-size random")
    ax.set_xlabel("selection fraction")
    ax.set_ylabel("holdout retention")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "selection_curve.png", dpi=120)
    plt.close(fig)

    order = np.argsort(cols["ce"])
    cos = att.pairwise_cosine(G_pool)[np.ix_(order, order)]
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cos, vmin=-1.0, vmax=1.0, cmap="coolwarm")
    fig.colorbar(im, ax=ax)
    ax.set_title("pairwise cosine of g_i (rows ordered by input CE)")
    fig.tight_layout()
    fig.savefig(out / "cosine_order.png", dpi=120)
    plt.close(fig)
