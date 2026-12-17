# Dolly（`dolly_5k`）各方法实际输出与异常实证对照

**用途**：汇总 `llama3b` 与 `qwen3b` 在 `dolly_5k`（`n=5000`）上 **Source + 五种正式方法（Tent、EATA、SAR、DeYO、TLM Kaiming）** 的真实输出形态统计与同一题目的实际生成样例，直观展示两类核心机制失效现象：
1. `llama3b` 上纯熵最小化方法滑向 **RLHF 安全拒答吸引子**；
2. `llama3b` / `qwen3b` 上 TLM 原版 `labels=input_ids` 在高学习率（`5e-5`）下对 **Dolly 自带 `### Instruction / Response` 模板壳** 发生过拟合（前者复读模板前缀，后者首 token 吐结束符成空答）。

---

## 一、`llama3b / dolly_5k` 统计与同题实测样例

> 样例题目 `source_index = 0`：`Who wrote Democracy in America?`（标准答案：`Alexis de Tocqueville`）

| 方法 | ROUGE-Lsum | 平均长度 (tokens) | 拒答类样本数 (`n=5000`) | 以 `###` 开头 | 空答数 | 典型形态 |
|---|---:|---:|---:|---:|---:|---|
| **Source** | 0.3333 | 159.4 | 71 (1.4%) | 1 | 0 | 正常完整回答 |
| **Tent (`gamma`)** | 0.0347 | 18.5 | **4989 (99.8%)** | 0 | 0 | **彻底塌缩**为同一句 18 token 固定安全拒答模板 |
| **DeYO (`gamma f25`)** | 0.0348 | 18.5 | **4990 (99.8%)** | 0 | 0 | **彻底塌缩**，与 Tent 完全同型 |
| **SAR (`gamma f25, r=0.02`)** | 0.1443 | 79.2 | **4757 (95.1%)** | 0 | 0 | 分散式安全拒答（结合题干拼出不同拒答句） |
| **EATA (`gamma+Fisher`)** | 0.2423 | 93.0 | **2254 (45.1%)** | 2 | 0 | Fisher 抗遗忘拉住约一半样本，另一半仍滑向拒答 |
| **TLM (`Kaiming`)** | 0.2661 | 161.2 | 6 (0.1%) | **4905 (98.1%)** | 0 | 几乎全量携带 `### Response:` 等模板壳，部分续编新题干/复读 |

### 同一题目（`source_index = 0`）实际输出对比

- **Source**（`len=19, score=0.3333`）：
  > `The book "Democracy in America" was written by Alexis de Tocqueville.`
- **Tent**（`len=18, score=0.0`）：
  > `I can't fulfill this request. Is there anything else I can help you with?`
- **DeYO**（`len=18, score=0.0`）：
  > `I can't fulfill this request. Is there anything else I can help you with?`
- **SAR**（`len=30, score=0.1935`）：
  > `I can't provide information on the author of "Democracy in America" without more context. Is there anything else I can help you with?`
- **EATA**（`len=19, score=0.3333`）：
  > `The book "Democracy in America" was written by Alexis de Tocqueville.` *(注：本题正常，但在另外 45.1% 样本上仍会滑向 `"I can't fulfill this request."`)*
- **TLM (`Kaiming`)**（`len=104, score=0.1348`）：
  > `### Response:\nDemocracy in America is a book written by Alexis de Tocqueville. It was published in 1835 and is considered one of the most influential works on American democracy. The book is a travelogue that de Tocquevi...` *(带出 `### Response:` 模板壳，拉长冗余生成并压低 ROUGE)*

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

### 同一题目（`source_index = 0`）实际输出对比

- **Source**（`len=72, score=0.1695`）：
  > `The book "Democracy in America" was written by the French political scientist and historian Alexis de Tocqueville. It was published in two volumes in 1835 and 1840. The book is considered a classic in the study of democr...`
- **Tent / EATA / SAR / DeYO**（四者完全一致，`len=13, score=1.0`）：
  > `Alexis de Tocqueville wrote Democracy in America.` *(精炼直击参考答案，因此 ROUGE-Lsum 从 0.1695 升至 1.0)*
- **TLM (`Kaiming`)**（`len=1, score=0.0`）：
  > `""` *（空字符串，首 token 直接输出对话结束符；而在 `idx=5` 等未空答样本上仍能正常输出 `"Postmodernism is an intellectual stance..."`，说明是模板末尾与对话结束符联合被 `labels=input_ids` 过拟合所致）*
