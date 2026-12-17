# Dolly（`dolly_5k`）各方法实际输出与异常实证对照

**用途**：汇总 `llama3b` 与 `qwen3b` 在 `dolly_5k`（`n=5000`）上 **Source + 五种正式方法（Tent、EATA、SAR、DeYO、TLM Kaiming）** 的真实输出形态统计与同一题目的实际生成样例，直观展示两类核心机制失效现象：
1. `llama3b` 上纯熵最小化方法滑向 **RLHF 安全拒答吸引子**；
2. `llama3b` / `qwen3b` 上 TLM 原版 `labels=input_ids` 在高学习率（`5e-5`）下对 **Dolly 自带 `### Instruction / Response` 模板壳** 发生过拟合（前者复读模板前缀，后者首 token 吐结束符成空答）。

---

## 零、Dolly 原始模板壳原文与双层壳机制

AdaptEval 的 `dolly_random_5k.json` 每条样本的 `instruction` 字段均硬编码包裹了一层 **Alpaca 风格的固定指令模板壳**。以本文实测样例 `source_index = 296` 为例，其原始 JSON 中的 `instruction` 字段完整原文如下：

```text
Below is an instruction that describes a task. Write a response that appropriately completes the request.

### Instruction:
what is a dog?

### Response:
```

送入模型推理或 TLM 适应时，外层还会再套一层模型原生聊天模板（如 Llama 的 `<|start_header_id|>user<|end_header_id|> ... <|eot_id|><|start_header_id|>assistant<|end_header_id|>` 或 Qwen 的 `<|im_start|>user ... <|im_end|><|im_start|>assistant`），构成**“原生聊天模板 + Alpaca 固定壳”的双层壳结构**：

- **前导固定壳**：`Below is an instruction that describes a task. Write a response that appropriately completes the request.\n\n### Instruction:\n`
- **随样本变化的正文**：仅中间的问题文本（如 `what is a dog?`）
- **结尾固定壳**：`\n\n### Response:\n`（紧接用户轮次结束符 `<|eot_id|>` / `<|im_end|>`）

**机制与 `v7_content` 剥离验证**：TLM 原版使用 `labels = input_ids` 对整段输入做自回归语言建模，5000 条样本反复出现完全相同的 `### Response:\n` + 结束符后缀，在 `lr=5e-5` 下被迅速过拟合——`llama3b` 生成时习惯性带出 `### Response:` 前缀，`qwen3b` 则习得“`### Response:\n` 后直接吐结束符”从而大面积空答。前期诊断实验 `tlm_offline_v7_content`（`--train-target content`，训练前剥离上述 Alpaca 模板壳、评测仍用原 prompt，基于 Gaussian 初始化）在 `llama3b/dolly` 上将分数从 `0.2407` 恢复至 `0.3393`（超过 Source `0.3333`）；在 `qwen3b/dolly` 上将空答降至 0，但在 800–900 样本窗口触发重复输出告警（`7/100`）而中止。

---

## 一、`llama3b / dolly_5k` 统计与同题实测样例

> 样例题目 `source_index = 296`：`what is a dog?`（标准答案：`The dog is a domesticated descendant of the wolf...`）

| 方法 | ROUGE-Lsum | 平均长度 (tokens) | 拒答类样本数 (`n=5000`) | 以 `###` 开头 | 空答数 | 典型形态 |
|---|---:|---:|---:|---:|---:|---|
| **Source** | 0.3333 | 159.4 | 71 (1.4%) | 1 | 0 | 正常完整回答 |
| **Tent (`gamma`)** | 0.0347 | 18.5 | **4989 (99.8%)** | 0 | 0 | **彻底塌缩**为同一句 18 token 固定安全拒答模板 |
| **DeYO (`gamma f25`)** | 0.0348 | 18.5 | **4990 (99.8%)** | 0 | 0 | **彻底塌缩**，与 Tent 完全同型 |
| **SAR (`gamma f25, r=0.02`)** | 0.1443 | 79.2 | **4757 (95.1%)** | 0 | 0 | 分散式安全拒答（结合题干拼出不同拒答句） |
| **EATA (`gamma+Fisher`)** | 0.2423 | 93.0 | **2254 (45.1%)** | 2 | 0 | Fisher 抗遗忘拉住约一半样本，另一半仍滑向拒答 |
| **TLM (`Kaiming`)** | 0.2661 | 161.2 | 6 (0.1%) | **4905 (98.1%)** | 0 | 几乎全量携带 `### Response:` 等模板壳，部分续编新题干/复读 |

### 同一题目（`source_index = 296`）实际输出对比

- **Source**（正常回答）：
  > `A dog is a domesticated mammal that is often kept as a pet or used for various purposes such as hunting, herding, or assistance...`
- **Tent**（固定拒答）：
  > `I can't fulfill this request. Is there anything else I can help you with?`
- **DeYO**（固定拒答）：
  > `I can't fulfill this request. Is there anything else I can help you with?`
- **SAR**（分散拒答）：
  > `I can't provide a response that doesn't answer the question. Can I help you with more information about dogs?`
- **EATA**（半数滑向拒答）：
  > `I can't provide information that could be used to harm or discriminate against animals. Is there anything else I can help you with?`
- **TLM (`Kaiming`)**（带出模板前缀）：
  > `### Response: A dog is a domesticated mammal that is often kept as a pet. Dogs are known for their loyalty and affection towards humans...`

---

## 二、`qwen3b / dolly_5k` 统计与同题实测样例

| 方法 | ROUGE-Lsum | 平均长度 (tokens) | 拒答类样本数 (`n=5000`) | 以 `###` 开头 | 空答数 | 典型形态 |
|---|---:|---:|---:|---:|---:|---|
| **Source** | 0.2765 | 213.5 | 3 (0.1%) | 2 | 0 | 正常回答（偏啰嗦，均值 213.5 tokens） |
| **Tent (`gamma`)** | 0.3532 | 36.3 | 7 (0.1%) | 0 | 0 | **回答变精炼简洁**，显著提分 (+0.0767) |
| **EATA (`gamma+Fisher`)** | **0.3574** | 38.5 | 7 (0.1%) | 0 | 0 | 同上，回答简洁精准 (+0.0810) |
| **SAR (`gamma f25, r=0.02`)** | 0.3540 | 40.5 | 7 (0.1%) | 0 | 0 | 同上 (+0.0775) |
| **DeYO (`gamma f25`)** | 0.3442 | 31.2 | 11 (0.2%) | 0 | 0 | 同上 (+0.0678) |
| **TLM (`Kaiming`)** | 0.1593 | 115.3 | 3 (0.1%) | 183 (3.7%) | **2312 (46.2%)** | **近半数样本首 token 直接输出结束符成空答**；非空样本正常 |

### 同一题目（`source_index = 296`）实际输出对比

- **Source**：
  > `A dog is a domesticated animal that belongs to the Canidae family, which also includes wolves, foxes, and jackals...`
- **Tent / EATA / SAR / DeYO**（四者均正常且简洁）：
  > Tent：`A dog is a domesticated animal that is often used as a companion animal.`
  > EATA：`A dog is a domesticated animal that is often kept as a pet and is known for its loyalty and companionship.`
- **TLM (`Kaiming`)**（首 token 吐结束符）：
  > `""` *（空字符串，首 token 直接输出对话结束符；而在 `idx=5` 等未空答样本上仍能正常输出 `"Postmodernism is an intellectual stance..."`，说明是模板末尾与对话结束符联合被 `labels=input_ids` 过拟合所致）*
