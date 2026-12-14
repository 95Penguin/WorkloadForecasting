# WorkloadForecasting

微服务请求负载的 12 步预测实验。定版模型为 **V16**。五分钟数据预测未来一小时，ChronoGraph 半小时数据预测未来六小时。项目按服务分别训练，适用于历史回放。

[最终模型](models/final.py) · [训练与回测](experiments/paper/benchmark.py) · [数据说明](data/README.md) · [实验索引](docs/experiments/README.md) · [基线实现](baselines/README.md)

## 快速运行

在仓库根目录使用 Python 3.11 和 CPU。示例在合成序列上用三个种子拟合并验证 V16，不需要原始数据、模型权重或上游仓库。

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python demo.py
python -m unittest discover -s tests
```

## 模型

1. [近期回归](models/predictor.py)利用最近 24 个观测，为每个步长生成稳健岭回归参考。
2. [双头检索](models/ranked_retrieval.py)比较最近八个观测与过去七天的同期片段。两个评分头分别选择适合迁移绝对水平和变化量的日期，变化量以最近三点均值为锚。
3. [权重校正](models/consistency.py)只用已到期的误差逐步更新组合权重，并利用历史候选之间的分歧修正权重。这一版本也是 V9 对照。
4. [条件修正](models/guard_v16.py)比较完整预测与验证期选出的单路历史策略。对上调和下调分别估计历史收益，扣除额外高峰短缺，仅在净收益为正时采用修正。近期标准化误差越大，修正幅度越小。模型选择规则见[实验方案](docs/experiments/V16-protocol.md)。

## 真实数据回测

按[输入清单](data/README.md)准备文件。以下各范围均从输入序列重新拟合 V9 和 V16，无需旧预测缓存。默认结果在 `results/v16/<scope>/`，分别保存种子、划分及数据集均值。默认线程数可用 `--workers` 调整。

```sh
python -m experiments.paper.benchmark --scope core --workers 2
python -m experiments.paper.benchmark --scope all --workers 2
```

| 范围 | 输入和划分 |
|---|---|
| core | MQPS、Humas、MicroSS 共 25 个时间划分 |
| all | core 加 ChronoGraph 开发组的 50 个服务 |
| review | 另 240 个 ChronoGraph 服务，需要[重建步骤](docs/experiments/README.md) |
| complete | all 与 review 共 315 个划分，单列复查组 |

冷启动和验证期预热分开汇报。两个协议均用验证数据选模型及历史参考。冷启动只在测试时开始累计反馈。预热沿用验证后半段的底层反馈，V16 的外层修正每段均从零开始。每个预测步长只在对应真实值到达后更新。滑动窗口相互重叠。

## 目录

| 目录 | 内容 |
|---|---|
| [models](models/) | 最终预测、检索、在线权重和消融实现 |
| [experiments/paper](experiments/paper/) | 定版模型回测和论文主表 |
| [experiments/reporting](experiments/reporting/) | 历史结果汇总、图表和归档工具 |
| [experiments](experiments/) | 保留原训练路径的历史版本与控制实验 |
| [docs/experiments](docs/experiments/) | 实验协议、依赖与复现步骤 |
| [baselines](baselines/) · [configs](configs/) | 基线、配置与训练预算 |
| [utils](utils/) · [tests](tests/) | 加载、切分、指标与测试 |
| [archive](archive/) · [research](research/) | 早期实验与探索脚本 |

源码仓库不含负载序列、预测缓存、训练权重、第三方源码或本地论文。部分历史实验与测试依赖本地快照及可选的 KAE-Informer、SARAF 源码，详见实验索引。
