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

## 4. 分析结果（`subspace-llama-analyze-20261229`，2026-12-29，CPU 13 min 完成：SUCCEEDED）

池 = 256 条批梯度、留出 = 128 条批梯度、额外 = 192 条（每批 2 题，1 152 题）。

| 设置 | 有效秩 | top5 能量 | MP 秩 | 留出保留 r20 | 同维随机 r20 | top10 占比 | 有效样本数 |
|---|---|---|---|---|---|---|---|
| source_input | 161.5 | 0.200 | 64（饱和） | 0.655 | 0.0557 | 0.0771 | 231.2 |
| source_prefix | 167.1 | 0.177 | 64（饱和） | 0.387 | 0.0385 | 0.1288 | 176.0 |
| milestone_input | 137.1 | 0.238 | 64（饱和） | 0.613 | 0.0549 | 0.0738 | 229.0 |
| milestone_prefix | 117.8 | 0.288 | 64（饱和） | 0.467 | 0.0427 | 0.2554 | 49.9 |

跨设置主子空间重叠（平均平方余弦，r=20）：source_input vs source_prefix 0.0665；source_input vs milestone_input 0.1735；source_input vs milestone_prefix 0.0452；source_prefix vs milestone_input 0.0380；source_prefix vs milestone_prefix 0.0926；milestone_input vs milestone_prefix 0.0965（同维随机 2.2e-5 / 0.9e-5）。

逐题贡献一致性（milestone）：input vs prefix Spearman −0.088（前四分之一重合 7 条），source 侧 −0.182（9 条）；source vs milestone input 0.641（28 条）。

特征相关（贡献对特征，`milestone_input`，池内 / 池外）：prompt_tokens −0.917 / −0.679，input_nll_std 0.871 / 0.621，text_chars −0.894 / −0.681，input_nll_max 0.646 / 0.481，input_ce 0.584 / 0.269，prefix_ce −0.207 / −0.197；`milestone_prefix` 侧最高只有 prefix_ce 0.309（池外 −0.130），不稳定。

按特征筛批：88 条规则里只有两条勉强超过同规模随机的 95 分位——`prefix_nll_max_high_50` 0.577（q95 0.570，milestone_input）、`operator_chars_high_50` 0.4232（q95 0.4228，milestone_prefix），其余都不超过随机均值。

与 Qwen（v2）对照：

- 相同：可迁移的少数方向存在（留出保留为同维随机的 10–12 倍）；两种损失的主子空间近乎正交、逐题贡献排序不相关；逐题贡献在多数设置下均匀（有效样本 176–231/256，除 milestone_prefix 50）；按特征筛批没有可用规则；MGP 的自动定维再次饱和（四个设置都顶到上限 64）。
- 不同：强度弱于 Qwen（留出保留 0.39–0.66 对 0.64–0.93；有效秩 118–167 对 46–141）；特征与贡献的相关更强（prompt_tokens −0.917、input_nll_std 0.871，Qwen 为 −0.40 / 0.36），但即便如此筛批仍不奏效。

结论：「交叉熵（对数困惑度）梯度中存在少数可迁移主方向」跨模型成立（Qwen2.5-3B 与 Llama-3.2-3B，`input` 与 `prefix` 两种损失），强度因模型而异；实验一对 Qwen 得到的其余判断（两种损失近乎正交、贡献均匀、特征筛样无可用规则、MP 定维失效）在 Llama 上也成立。
