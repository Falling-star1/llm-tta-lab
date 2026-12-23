# llm-tta-lab · 大语言模型测试时自适应

在 AdaptEval 基准（Geography / Dolly / GSM8K，各 5000 条）与两款 3B 指令模型（Llama-3.2-3B-Instruct、Qwen2.5-3B-Instruct）上构建无坍塌的 LLM-TTA 统一基线（Source + Tent / EATA / SAR / DeYO / TLM），并在此基础上开展长程/终身测试时自适应方法探索（当前主要参考 **MGP**、**LCoTTA** 与 **TLM**）。

## 当前阶段

研究进展 · [大创研究路线](docs/research/README.md) · [实验一：梯度主子空间与进度](docs/research/experiment-01/README.md)

- **基线复现已完成（30/30 格全部 `OK`，零坍塌）**：四类熵最小化基线统一适配 RMSNorm `gamma`（FP32），TLM 对齐官方代码默认 Kaiming 初始化；Dolly 统一剥离 AdaptEval 冗余 Alpaca 模板壳（`dolly_clean_5k`），消除原带壳下的拒答坍塌与模板/空答过拟合。
- **权威分数不在此页重复维护**，一律以 [基线总表](docs/基线总表.md) 为准；任务进度见 [GitHub Projects 看板](https://github.com/users/Falling-star1/projects/1)。

## 核心文档（日常只需看这 5 份）

| 文档 | 内容 |
|---|---|
| [docs/基线总表.md](docs/基线总表.md) | **唯一权威成绩表**：五方法 × 六格最新分数、质量状态、标定值与产物路径 |
| [docs/实验记录.md](docs/实验记录.md) | 历次实验的数字、归因排查与负结果记录 |
| [docs/复现协议.md](docs/复现协议.md) | 冻结口径：数据版本、适配面、80/512 预算、各方法超参与评测规范 |
| [docs/文献与方法核对.md](docs/文献与方法核对.md) | 论文原文 → 官方代码 → 本项目实现的差异考据 |
| [docs/环境与运行.md](docs/环境与运行.md) | 服务器环境、激活方式与运行入口 |

其他参考：[原始记录与校验 JSON](docs/records/) · [Agent 与协作约定](AGENTS.md) · [团队看板](https://github.com/users/Falling-star1/projects/1)。

## 仓库结构

```text
docs/            现行权威文档与 records/ 原始记录
local_repro/     自建基线代码只读快照（含哈希清单，服务器改动后同步）
experiments/     阶段性研究实验协议与脚本
scripts/         仓库完整性校验（verify_repository.py）与 CPU 测试入口
tests/           labctl 等工具单元测试
offline_tta/     [历史冻结档案] 早期离线交付包与 TLM 诊断脚本，SHA256SUMS 保持原样
archive/         [历史冻结档案] 早期主线快照、旧交接及 2026-12-22 归档的旧文档
```

> **日常开发无需阅读 `offline_tta/` 与 `archive/`**，两目录仅作历史可追溯档案并受完整性校验保护。模型权重、数据集、checkpoint 与完整预测保留在服务器，不提交至 Git。

## 本地校验

```bash
python scripts/verify_repository.py                       # 校验归档哈希、Python 语法与文档链接
python -m unittest discover -s tests -p test_labctl.py    # 校验 labctl 实验入口
```
