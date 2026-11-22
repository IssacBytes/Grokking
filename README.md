# Grokking

Group 15：模加法 Grokking 复现与初始化尺度实验。

## 目录用途

| 目录 | 内容 |
|---|---|
| `src/grokking/` | 模型、训练、实验规划、指标汇总及绘图代码 |
| `configs/` | 首次运行、完整复现、Extension A 配置 |
| `results/` | 每个实验的原始配置、metrics.csv 和 checkpoint |
| `reports/` | 单独的训练曲线和分析汇总 |
| `milestone1/` | 原有阶段材料 |
| `milestone2/` | 当前手工编辑的 MD 和它直接引用的 assets 图片 |
| `references/figures/` | 重建论文对照图所需的来源页面 |
| `doc/` | 原有论文与文献核查材料，本地保留、Git 忽略 |
| `tests/` | 数据、模型、训练、实验规划及指标测试 |

Milestone 2 文稿只有 `milestone2/milestone2_notes.md` 这一份，代码不会重写它。
对照图只保存在 `milestone2/assets/paper_vs_ours_stacked.png`。
VS Code 中打开 MD 后按 `Ctrl+Shift+V` 预览；移动文稿时带上 `assets/`。

## 环境

从仓库根目录执行，先安装 uv。依赖保留 Python 3.14、PyTorch 2.10.0 / CUDA 12.6：

```powershell
uv sync --group dev
uv run python -m pytest -q
```

`uv sync` 会安装 `src/` 下的包。训练默认使用 CUDA，CPU 检查可传 `--device cpu`。
论文拼图脚本使用 Windows Arial 字体。更换 PyTorch/CUDA 版本时记录环境差异。

## 实验流程

先预览配置，默认不启动训练；确认运行时加 `--execute`：

```powershell
uv run python -m grokking.experiments --config configs/replication.json
uv run python -m grokking.experiments --config configs/extension_init_scale.json
```

复现 12 runs，尺度实验 15 runs，共享 3 个 baseline，总计 24 个唯一运行。
已有 `results/replication/fraction_0.30/seed_0/` 为完成的首次运行，会自动跳过。
规划器读取 checkpoint 的实际步数，并核对截至该步的评估日志。checkpoint 到达目标步数且日志完整时才跳过；超前或未写完的尾行由续跑入口清理。
未完成运行需显式加 `--resume`，配置冲突不会覆盖。

单独训练：

```powershell
uv run python -m grokking.train --seed 1 --fraction 0.3 --steps 40000
uv run python -m grokking.train --seed 1 --fraction 0.3 --init-scale 2 --steps 40000
```

输出目录由 fraction、seed 和 init-scale 决定，也可用 `--output-dir` 指定。
所有 seeds 使用固定数据划分；alpha=1 与 baseline 共用目录。
恢复时保持同一配置并加 `--resume`。当前只保留最新 checkpoint；历史 checkpoint 保存策略尚未实现。
`--resume` 可延长 `--steps`，并同步更新保存的预算；目标步数不能小于 checkpoint 已完成的步数。
恢复会按 checkpoint 原子替换日志，去除超前或未写完的记录；延长预算时，旧终点不在固定评估间隔上的记录也会移除。
原始 config 中的 `output_dir` 是运行时的历史路径，不因仓库整理而改写。

汇总结果：

```powershell
uv run python -m grokking.analysis.summarize
uv run python -m grokking.analysis.summarize --results-dir results/extension_init_scale --output reports/extension_init_scale/summary.csv
```

未达到阈值的字段为空；不要当成零或 40,000。Extension 汇总的 alpha=1 baseline 来自 replication。
两份汇总 CSV 的 `run` 列均使用 `/`，路径相对于生成该表时的 `--results-dir`。
例如，扩展表的 `../replication/fraction_0.30/seed_0` 指向共享基线。旧版 Windows 汇总表使用 `\`，在 Linux 或 macOS 上读旧表时，先将其替换为 `/`。

Extension A 的配对分析：

```powershell
uv run python -m grokking.analysis.extension
```

读取 12 个扩展 run 和 3 个共享 alpha=1 baseline，写出
`reports/extension_init_scale/per_run.csv`、`paired_summary.csv`、`paired_changes.csv`、
`censored.csv`、`tables.md` 和 `data_checks.md`。
未达到阈值的 run 保持空值；不按 0 或 40,000 处理。
`n_complete` 与 `n_paired` 分开，train/test 阈值变化使用各自的 pair count；
`alpha=0.25` 的 censored runs 单独列出。

复现部分的跨 seed 统计、early stopping 和最终分析仍待复现 owner 完成。

## 更新 Milestone 2 图表

```powershell
uv run python -m grokking.milestone2.plot
uv run python -m grokking.milestone2.compare
```

第一个命令更新 `reports/milestone2/accuracy_seed0.png`，第二个更新 MD 的 assets 对照图。
两个命令均不修改 MD 正文。它们仅服务于记录的 30% / seed 0 / 40,000-step 实验。
正式运行的原始日志、配置和 checkpoint 保留；旧 smoke 记录、PDF 生成器和 MD 自动生成模板已删除。

## 来源

- [Nanda et al. (2023)](https://arxiv.org/abs/2301.05217)，Figure 2 / Section 3。
- [作者代码 commit 23d2c64](https://github.com/mechanistic-interpretability-grokking/progress-measures-paper/tree/23d2c64dd1f8a5ca65efaf27e15c2b2cd47dedf1)，用于 Milestone 1 记录的结构和初始化/优化器配置。
- [课程 topic card](https://github.com/IssacBytes/Grokking/releases/download/Readings/grokking-card.pdf)；课程生成器为 `src/grokking/data/grokking_data.py`。

初次运行来自组员的 `Project-share(1).zip`。Codex 协助仓库整理、配置入口和检查；
团队应另外说明原始实验/报告中的 AI 使用情况。
