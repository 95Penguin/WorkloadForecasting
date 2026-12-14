# V12 复现说明

在项目根目录使用 Python 3.11。需要已校验的输入、V5 双头和单头检查点、V5 验证表和 V10 的逐次结果。仅使用既有 75 个划分。默认将结果写入 results/v12。程序不修改原始 V9。

```sh
.venv/bin/python -m experiments.study_v12 --workers 2
.venv/bin/python -m experiments.reporting.summary_v12
.venv/bin/python -m experiments.budget_v12 --workers 2
.venv/bin/python -m experiments.runtime_v12
.venv/bin/python -m unittest discover -s tests
.venv/bin/python -m unittest discover -s archive
```

study_v12 按划分重新拟合五种检索器，记录组件移除和半衰期回放。summary_v12 将 V9、V5、单头和冻结反馈四项对照与原有结果核对。pairs.csv 中正数代表完整模型胜出。budget_pairs.csv 中 gain_vs_default 正数代表变体改善，两表分母不同。runtime_v12 统计每组第一个划分的批量回放摊销时间和进程峰值内存。

单独运行以下命令可以检查 V11 的进度。中间表只收齐两个适配版的三种子划分，最终表以 experiments.baselines_v11 --scope full 为准。

```sh
.venv/bin/python -m experiments.progress_v11
```
