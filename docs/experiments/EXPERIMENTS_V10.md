# 检索对照、可靠性分析及外部基线复验

在项目根目录执行。V10 需要本地数据、第五轮检查点与第九轮 control_runs.csv。用 Python 3.11。训练和结果目录均沿用既有协议，新增代码不改写 V5 至 V9 的模型与汇总表。

```sh
.venv/bin/python -m experiments.audit_v10 --workers 3
.venv/bin/python -m experiments.reporting.summary_v10
.venv/bin/python -m experiments.reporting.plot_v10
.venv/bin/python -m unittest discover -s tests
```

调试使用 --scope pilot，结果写入 results/v10/pilot，正式汇总只读取 results/v10。trials.csv 记录每个划分用验证期选择的距离和参数。pairs.csv 中的正数表示 candidate 相对 reference 误差降低。strata_pairs.csv 记录分歧和有效候选数分层的配对输率差。滚动库与冻结训练库比较时使用 rolling_matched 对 fixed_bank，以平衡可用日期数。

## 五分钟模型对照

下面的命令需要 V10 结果、V4 的近期回归和树模型缓存，以及可选的 KAE 源码。existing 使用六种已有神经基线的 25 个划分。pilot 仅用三个划分、种子 42。full 要求八种神经模型在 25 个划分、三个种子的检查点预测全部齐备，任何一项缺失都会停止汇总。原始基线输出与接入近期回归的冷启动结果分开保存。V9 和同修正单头仅出现在冷启动表。

```sh
.venv/bin/python -m experiments.baselines_v11 --scope existing
.venv/bin/python -m experiments.baselines_v11 --scope pilot
.venv/bin/python train.py --scope core --models patch kae --seeds 42 7 2026 --workers 3 --resume
.venv/bin/python -m experiments.baselines_v11 --scope full
```

新增的训练结果按原格式保存到 results/v4/neural，版本与种子相符时 --resume 跳过已完成的文件。重新汇总请用 experiments.baselines_v11。旧 evaluate.py 继续遵守 V4 的试跑设置。
