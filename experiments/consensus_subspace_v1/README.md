# consensus_subspace_v1 · 实验一（共性分析）

对应研究总纲（PR #24）、Issue #14 与 #25–#31 的实验一线。执行定义见 [PROTOCOL.md](PROTOCOL.md)。
2026-12-29 完成采集（`consensus-v1-collect768-20261229-06`）与分析（`consensus-v1-analyze-20261229-11`）；
2026-12-30 依独立复审做了分析侧修订（PROTOCOL 第 8 节，v1.1），采集数据不变。

## 文件与入口

| 文件 | 职责 |
|---|---|
| `contracts.py` | 冻结指纹、裸题编码、派生样本计划（`pool 512 / holdout 256 / reserved 512`）与模型快照校验 |
| `capture.py` | 严格确定性配置、Kaiming A + 零 B 的 LoRA、`CE×1024 → FP64×PPL` 反传、逐块梯度与特征 |
| `geometry.py` | 对偶空间（n×n）几何：Gram、中心化/去均值轴、谱、MP 体边定秩、留出覆盖、主角重合 |
| `attribution.py` | 逐题 ρ/s、集中度、子集充分性、分组两法构成、块内 SVD 因子相干性 |
| `features.py` | 反传前特征、预注册筛选规则、选择率–覆盖曲线 |
| `estimators.py` | LCoTTA 居中 PCA 与 MGP MP 体边判据的迁移、几何常数表、r/k 敏感性、队列模拟 |
| `report.py` | A/B/C/D 四组分析编排、CSV/JSON/图与 `REPORT.md` |
| `run.py` | 入口：`smoke32` / `collect`（GPU，需 labctl 租约）、`analyze`（CPU） |

## 运行顺序

服务器 release 目录与请求 JSON 放代码目录外，经 `labctl plan` 校验后再 `run`。以下路径按本次实际值替换。

```bash
# 1) 冒烟：32 题，36 次反传（32 + 2 重复 + 2 直接 PPL 对照），单卡
python run.py smoke32 \
  --model /data/chuwenjing/models/Qwen2.5-3B-Instruct \
  --train /data/chuwenjing/tta_offline/tlm_inputs_v1/gsm8k_5k/inputs.jsonl \
  --contract /data/chuwenjing/lab/requests/gs1-smoke32-20261223-27-01/model_contract.json \
  --ids /data/chuwenjing/lab/requests/gs1-smoke32-20261223-27-01/candidate_ids.json \
  --out /data/chuwenjing/lab/runs/<smoke-id>/output

# 2) 正式采集：768 题各 1 次反传（pool 512 + holdout 256），单卡约 40 分钟
python run.py collect <同上四个输入> --out /data/chuwenjing/lab/runs/<collect-id>/output

# 3) CPU 分析：A/B/C/D 四组，约 15–30 分钟（逐块 Gram 占一半）
python run.py analyze \
  --source /data/chuwenjing/lab/runs/<collect-id>/output \
  --out /data/chuwenjing/lab/runs/<analyze-id>/output \
  --source-cache /data/chuwenjing/results/source/qwen3b__gsm8k_5k/source.jsonl \
  --figures
```

`--source-cache` 只用于离线诊断（Source EM × PPL 四分位），**不进入任何选择规则**；缺文件时该项自动跳过。
`--skip-blocks` 可跳过逐块 Gram（省一半时间，D18/D19 的逐块部分将缺失）。

## 门槛（脚本内置，不通过即停）

- 冒烟：首题手算 CE 差 ≤1e-5；同尺度重复相对 L2 ≤0.001；直接 PPL×128 对照余弦 ≥0.9999 且相对 L2 ≤0.05；72 块有限非零；参数指纹前后一致；记录条数与计划逐条相符。
- 采集：每题 1 次反传、`CE/PPL` 一致、块有限非零、参数指纹一致。
- 分析：Gram 数值闸门（512 对随机元素与 FP64 直算比对，最大相对偏差 ≤1e-5）。

## 产物

`settings.json`（含 `order`、`roles`、`order_sha`、代码清单）、`gradients.npy`（768×663552 FP32）、`samples.jsonl`（CE/PPL/长度/NLL 统计/文本特征/范数）、`checks.jsonl`、`parameters.json`、`final.json`、`block_norms.npy`、`block_layout.json`、`artifacts.json`、`metrics.json`。

分析产物：`analysis.json`、`REPORT.md`、`gram.npy`、`attribution.csv`、`spectra.csv`、`retention.csv`、`null_retention.csv`、`halves.csv`、`selection_curve.csv`、`sensitivity.csv`、`blocks.csv`、`estimator_constants.csv`、`attribution_centered.npy`（有 matplotlib 时另出 `spectrum.png`、`selection_curve.png`、`cosine_order.png`）。

## 与 gs1 的口径差异（写报告时必须带上）

1. **LoRA A 用 Kaiming**（对齐冻结的 TLM 基线），gs1 用的是 Gaussian；`∇_B` 依赖 A，两批数据不可混比。
2. **反传标量是 CE×1024**，梯度再在 FP64 里乘回 `PPL`；不对 `PPL` 本身反传（#29 已证 FP16 `MulBackward` 溢出）。
3. 冒烟的直接 PPL 对照只取前 2 题（#29/#30 已证 3208 走 CE 路径正常、直接 PPL 路径 NaN）。
