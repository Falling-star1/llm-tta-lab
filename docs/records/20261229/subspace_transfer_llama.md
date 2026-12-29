# 实验二：主子空间迁移验证 · Llama-3.2-3B / GSM8K（2026-12-29 启动）

目的：把 `consensus_subspace_v2`（Qwen2.5-3B-Instruct / gsm8k_5k）整套口径原样搬到 Llama-3.2-3B-Instruct / gsm8k_5k，检验「交叉熵（对数困惑度）梯度里存在少数可迁移主方向」是否跨模型成立。代码目录 `experiments/subspace_transfer_llama/`，口径见其 `PROTOCOL.md`。

## 1. 冻结输入与口径

| 项 | 值 |
|---|---|
| 模型 | `/data/chuwenjing/models/Llama-3.2-3B-Instruct` |
| 模板 | llama3：`<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n{content}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n`（无 system 段） |
| 停止符 / PAD | `(128008, 128009)` / `128009` |
| 数据集 | `gsm8k_5k/inputs.jsonl`（sha `40df0e26…`，与 v2 同一份） |
| 基线 | `results/tlm/llama3b__gsm8k_5k`（EM 0.905）；`input_tokens.json` sha `63cc6cc6…`；`adaptation.json` sha `d2f2da57…`；`step-2500` 适配器 sha `d4be8be2…` |
| 选题 | 排除 llama `adaptation.json` 前 2510 条已见题（余 2490），按冻结哈希抽样 `pool 512 / holdout 256 / extra 384`；`plan_seed=17729589166264181616` |
| 参数 | 112 个可训练张量（28 层 × q/v × A/B），layout `A=1376256, B=917504, total=2293760` |
| 损失 | `input`（移位 CE 均值）与 `prefix`（自生成 80 token 前缀 CE 均值）；两状态 θ₀ / θ_t（step-2500） |

## 2. 运行

| 阶段 | experiment_id | 状态 | 说明 |
|---|---|---|---|
| plan | `subspace-llama-plan-20261229` | SUCCEEDED | 1152 题 token 指纹全部一致，最长 209 token，无截断 |
| smoke | `subspace-llama-smoke-20261229` | SUCCEEDED | source：CE 相对误差 2.4e-4、A 块梯度严格 0；重算两次完全一致；手算 CE 差 3.7e-7 / 5.8e-8；装载 112 个张量；峰值 7205 MiB；生成 6.0–6.1 s/题、反传 0.4 s/题。milestone 的 CE 与 `base_ce` 不同属正常（与 v2 冒烟同现象，v2 为 0.63、本模型 0.40） |
| collect source | `subspace-llama-source-20261229` | RUNNING（GPU 0） | 1152 题 × 2 损失，梯度 1152 × 2293760 |
| collect milestone | `subspace-llama-milestone-20261229` | RUNNING（GPU 1） | 同上 |
| analyze | 待建 | 待启动 | `report.py` 与 v2 相同（CPU） |

release：`/data/chuwenjing/lab/releases/subspace-transfer-llama-20261229/`；代码 commit `a7a17b2`；请求 `/data/chuwenjing/lab/requests/subspace-llama-{plan,smoke,source,milestone}-20261229.json`。

## 3. 与实验一的关系

- 实验一第一步（`consensus-v2-qlevel-20261229`）：v1/v2 的样本贡献差异来自损失口径（v1 存 `PPL·∇CE`、v2 存 CE），不是配对或去均值；CE 口径题目级留出保留 0.64–0.96。
- 本实验若在 Llama 上得到同量级留出保留，则「少数方向可迁移」跨模型成立。
