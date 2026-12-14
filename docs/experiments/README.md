# 复现索引

所有命令均在仓库根目录执行。优先使用[定版训练与评估](../../experiments/paper/benchmark.py)。若只需运行示例，见[首页](../../README.md)。

## 重建额外的 240 个服务

先准备两个 ChronoGraph 开发子集，见[输入说明](../../data/README.md)。将下面的原始目录替换为包含 edges.csv 与全部三个 edge_features_part*.json 的本地路径。协议文件用于输入完整性核验。已存在本地协议时先比对，避免覆盖原方案。

```sh
mkdir -p results/v13
test -f results/v13/protocol.md || cp docs/experiments/V13-protocol.md results/v13/protocol.md
python -m experiments.holdout_v13 /path/to/chronograph
python -m experiments.paper.benchmark --scope complete --workers 4
```

## 历史实验与控制组

| 轮次 | 复现内容 |
|---|---|
| [V4–V5](legacy.md) | 基线、检索器及检查点 |
| [V6–V7](EXPERIMENTS_V6.md) | 编码、训练预算与记忆衰减 |
| [V8–V9](EXPERIMENTS_V8.md) | 步长检索及分歧修正 |
| [V10–V11](EXPERIMENTS_V10.md) | 同候选比较与五分钟基线扩展 |
| [V12](EXPERIMENTS_V12.md) | 消融、敏感性及开销 |
| [V13–V14](EXPERIMENTS_V13.md) | 服务复验、SARAF 适配与图表 |
| [V15](V15-protocol.md) | 自适应历史迁移与时间复验 |
| [V16](V16-protocol.md) | 分方向修正和最终模型选择 |

## 时间复验与历史对账

以下命令用于复查旧实验。需要 V13 的逐窗口 main 缓存、V13 输入清单和协议、V13 已核验的逐种子表、V10 至 V14 旧表，以及原始分片。第三方模型与旧表不随 Git 仓库分发。已有本地数据时按阶段运行。若只需 V16 原时段评分，首页的 benchmark 命令可独立运行。

```sh
mkdir -p results/v15
test -f results/v15/protocol.md || cp docs/experiments/V15-protocol.md results/v15/protocol.md
test -f results/v15/protocol.sha256 || cp docs/experiments/V15-protocol.sha256 results/v15/protocol.sha256
python -m experiments.selection_probe
python -m experiments.extend_v15 /path/to/chronograph
python -m experiments.cache_v15 --workers 4
python -m experiments.study_v15 dev review april late
python -m experiments.reporting.report_v15
python -m experiments.may_v16 --workers 4
python -m experiments.final_v16
python -m experiments.paper.benchmark --scope complete --workers 4 --verify
python -m experiments.paper.tables
```

旧归档中的汇总脚本已归入 experiments.reporting。V15 复查脚本依赖原工作区内的 protocol.sha256，用于确认实验代码与协议未被替换。主表 paper_cold.csv 统一使用冷启动结果，横线代表没有运行相应模型。paper_pairs.csv 包含各场景下 V16 相对对照的改善率，正值表示 V16 误差较低。Humas 与 MicroSS 各只有一条业务序列，不据其多个时间段计算跨服务区间。

V15 与 V16 的后续时段沿用相同服务。5 月中间时段曾用于反馈预热，其评分属于补充分析。按服务聚合时，20 和 30 个服务合为一个开发组。原 240 个服务单列复查，后续时段每段覆盖同一批 290 个服务。各组不能简单相加为独立服务数。
