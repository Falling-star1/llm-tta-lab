# llm-tta-lab · 仓库与 Agent 协作约定

## 1. 任务与实验入口

- **任务追踪**：唯一入口为 [GitHub Projects 看板](https://github.com/users/Falling-star1/projects/1) 与仓库 Issues。新实验启动前建 Issue 并移入「进行中」，结束后在 Issue 留言交接（release/请求路径、指标、结论、下一步）并及时关闭或变更看板状态。
- **规范启动（`labctl`）**：新实验代码放独立 `lab/releases/<ver>/`，请求 JSON 放代码目录外，经 `labctl.py plan` 校验后再 `run`。`experiment_id` 全局唯一，失败任务亦不复用 ID；MLflow 断连后用 `sync` 补同步，不重跑训练。
- **GPU 与环境约束**：启动前核查卡占用与运行中进程，不得抢卡、kill 他人进程或修改正在运行的 release；不将模型权重、数据集、checkpoint、完整预测或凭据提交至 Git。

## 2. 复现与科研硬约束

- **严禁参考答案泄漏**：参考答案绝不进入适应损失、样本筛选、标定或超参选择。
- **冻结包不可变**：`offline_tta/` 与 `archive/` 中的冻结快照及 `SHA256SUMS` 不得篡改；新改动始终放新目录/新版本。
- **质量与失败留痕**：退出码 0 不等于结果有效，必须同时记录 `quality_status` 与异常占比；失败或坍塌结果保留并如实记录。

## 3. 文档联动同步清单（防止脱节）

每次实验或协议变更收尾时，按影响范围同步更新对应文档，不得只改一处：

| 变更类型 | 必须同步更新的文件 |
|---|---|
| 任意实验完成 / 阶段排查结束 | `docs/实验记录.md`、`docs/records/<YYYYMMDD>/`、对应 GitHub Issue 与看板状态 |
| 主基线分数或方法配置变动 | 上述项 + **`docs/基线总表.md`** |
| 数据版本、适配面、超参或评测口径变动 | 上述项 + **`docs/复现协议.md`**（若涉及论文/官方代码差异，同步改 `docs/文献与方法核对.md`） |
| 阶段目标或仓库顶层结构变动 | 上述项 + **`README.md`** |

## 4. 提交前校验

- 文档或脚本变动后运行 `python scripts/verify_repository.py`（检查冻结哈希、Python 语法与全库相对链接，确保零断链）；
- 改动 `labctl` 或相关工具时运行 `python -m unittest discover -s tests -p test_labctl.py`。
