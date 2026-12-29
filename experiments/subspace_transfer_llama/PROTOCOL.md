# subspace_transfer_llama：实验二（主子空间迁移验证）· Llama-3.2-3B / GSM8K 复现

目标：把 `consensus_subspace_v2`（Qwen2.5-3B-Instruct / gsm8k_5k）整套口径原样搬到另一个模型族上，
检验「交叉熵（=对数困惑度）梯度里存在少数可迁移主方向」是否跨模型成立。

## 冻结输入

| 项 | 值 |
|---|---|
| 模型 | `/data/chuwenjing/models/Llama-3.2-3B-Instruct` |
| 模板 | llama3：`<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n{content}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n`，无 system 段（与 `model_contract.json` 的 `template=llama3`、`system=null` 对应） |
| 停止符 / PAD | `(128008, 128009)` / `128009` |
| 数据集 | `/data/chuwenjing/tta_offline/tlm_inputs_v1/gsm8k_5k/inputs.jsonl`（sha `40df0e26…`，与 v2 同一份） |
| 基线状态 | `results/tlm/llama3b__gsm8k_5k`：`adaptation.json`（5000 步）、`input_tokens.json`（5000 条 token 指纹）、`trainer/milestones/step-2500` |
| 选题 | 排除 llama 自己 `adaptation.json` 前 2510 条已见题，从剩余题按冻结哈希抽样：`pool 512 / holdout 256 / extra 384` |

## 与 v2 完全一致的部分

- 两个状态：θ₀（新建 LoRA，B=0）与 θ_t（载入冻结基线的 `step-2500` 适配器）；
- 两种损失：`input`（题目文本上的移位 CE 均值）与 `prefix`（自生成 80 token 前缀上的 CE 均值）；
- 梯度对全部 LoRA 参数（A 与 B）取，batch = 2 相邻两题成一批；
- 分析（`report.py`，CPU）：留出保留、随机方向对照、跨损失/跨状态主子空间重叠、逐题贡献与特征相关、按特征筛批、MGP 估计器（预期在本规模仍会饱和）。

## 差异（模型相关）

- `capture.attach_lora` 的 trainable 张量数由 `contracts.EXPECTED_TRAINABLE`（Llama：28 层 × q/v × A/B = 112；Qwen 为 144）校验；
- `contracts.derive_plan` 不再排除 v1 用过的 `candidate_ids`（那是 Qwen 侧的题集，与本模型无关）。

## 运行（pending）

见 `docs/实验记录.md`「实验二」小节与 GitHub Issue。
