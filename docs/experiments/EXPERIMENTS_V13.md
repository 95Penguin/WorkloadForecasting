# V13 新服务复验与 V14 论文图表

V9 的参数、模型结构和预测协议保持冻结。V11 是五分钟数据上的全量外部对照，V12 是消融与参数实验，V13 增加 240 个新服务和检索基线，V14 只汇总和制图。版本号表示实验轮次。

## 运行环境和输入

使用项目根目录的 Python 3.11。此次运行版本为 Python 3.11.15、PyTorch 2.14.1、NumPy 2.4.6、pandas 3.1.2、LightGBM 4.6.0、Matplotlib 3.11.2。先按 [数据说明](../../data/README.md)、[V10 与 V11](EXPERIMENTS_V10.md) 和 [V12](EXPERIMENTS_V12.md) 准备旧实验。汇总需要 results/v4 的 compact、tree 和 neural 缓存及 metrics.csv，results/v10/runs.csv、results/review/select_one.csv、results/cold_audit/folds.csv 及 results/v12/means.csv。归档包包含上述历史表，预测缓存留在项目本地。

重建新服务时把评估方案放在 results/v13/protocol.md，并指定存放 edges.csv 和三个 edge_features_part*.json 的 ChronoGraph 原始目录。重建会重新生成 data/external/replication/chronograph.npz 和 results/v13/manifest.json。已有该文件和匹配清单时跳过重建。保留原始协议文本的字节内容以通过哈希核对。

```sh
.venv/bin/python -m experiments.holdout_v13 /path/to/chronograph
```

[SARAF 论文](https://arxiv.org/abs/2606.04135)的[上游实现](https://github.com/ShiqiaoZhou/SARAF/tree/7b49aa8aabb38e8fe63adbc3146b1890958bf3ca)独立存放，脚本核验其中两份源码的 SHA-256。仅在该目录尚不存在时执行以下安装命令。

```sh
git clone https://github.com/ShiqiaoZhou/SARAF.git .cache/SARAF
git -C .cache/SARAF checkout --detach 7b49aa8aabb38e8fe63adbc3146b1890958bf3ca
```

## 运行顺序

前三条命令的数字为并发进程数。树模型重训 290 个半小时服务，五分钟数据复用旧树模型。其余两项各覆盖 315 个划分。训练脚本按文件名跳过已有结果，若更换数据、模型或评估方案，请用独立目录重新运行以免混用缓存。汇总核对旧划分的数值、真实负载、测试起点和验证选参。计时取 9 个模型各自选出的配置，单次重训后回放 11 轮，结果随机器和后台负载变化。

```sh
.venv/bin/python -m experiments.trees_v13 1
.venv/bin/python -m experiments.main_v13 1
.venv/bin/python -m experiments.saraf_v13 2
.venv/bin/python -m experiments.reporting.summary_v13
.venv/bin/python -m experiments.efficiency_v13
.venv/bin/python -m experiments.baselines_v11 --scope full
.venv/bin/python -m experiments.reporting.figures_v14
.venv/bin/python -m experiments.reporting.tables_v14
.venv/bin/python -m unittest discover -s tests
.venv/bin/python -m unittest discover -s archive
```

## 结果与解释

- results/v11/full 有 25 个划分的原始基线、冷启动指标及训练选择记录。V14 在 100 个重复条目上交叉核对两轮结果，保留 14 个冷启动方法的完整矩阵。
- results/v13/verified 中 runs 按种子记录，folds 对同划分种子取平均，means 对划分等权，pairs 记录相对 V9 的配对结果，choices 记录验证选择。pairs 中正值说明 V9 的误差更低。置信区间用 10,000 次配对重采样，仅作描述。
- raw 表示基线直接输出，cold 从测试起点开始累计已到期误差，warm 从验证后半开始累计。冷启动仍使用训练好的模型及历史负载。模型可见的历史库与校正参数数量存在差异。
- results/v14 包含七组 PDF 和 PNG、五分钟结果表、服务分层表和案例轨迹。报告及 protocol.md 为人工记录，训练脚本不会生成这些文字。若仅复查已发布数字，可直接解压 results/paper_results.zip 并查看 v14/report.md。重画案例曲线需本机逐窗口预测缓存。
