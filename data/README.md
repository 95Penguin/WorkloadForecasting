# 实验输入清单

公开仓库仅提供下列输入的来源、放置位置和 SHA256SUMS 清单。原始数据和处理后的快照请自行从相应发布方获取或构建。原始数据仍归相应发布方，公开分享前请核实许可。以下三个 5 分钟数据集由 [datasets.py](../utils/datasets.py) 加载，保留各自原始粒度，按代码统一聚合。

| 文件 | 含义 | 覆盖与处理 |
|---|---|---|
| app0.csv 至 app9.csv | [MQPS 公开子集](https://github.com/kae-informer/KAE-Informer/tree/main/part_of_MQPS) | 10 条应用负载，取 21 天共同区间，1 分钟 QPS 取 5 分钟均值 |
| humas.csv | [Humas](https://github.com/Humas2023/Humas) 的 MS0 应用级记录 | 85 天，5 分钟 total_qps，缺失保留 |
| micross.csv | [GAIA MicroSS](https://github.com/CloudWise-OpenSource/GAIA-DataSet) 仿真入口 Root Request 的分钟计数快照 | 2021 年 7 月 2–18 日及 20–31 日分别建模，按 5 分钟求和。快照来自已有 root_requests_1m.csv，未包含上游原始调用链 |
| external/chronograph.csv | [ChronoGraph](https://github.com/bit-ml/ChronoGraph) 探索组 | 20 个目标服务，种子 42 |
| external/holdout/chronograph.csv | ChronoGraph 第二组（已参与方法开发） | 从探索组以外抽取 30 个目标服务，种子 2026 |

## ChronoGraph 的口径

按每条边的 steps 重排 requests_total，按目标服务求入边之和。仅作为调用负载代理量，不转换为 QPS。固定使用 2025 年起前 100 天连续的 4800 个半小时格，避开 5 月缺测。前 60 天至少一半时间格大于零、训练标准差大于 1e−8 才入选。共 405 个有入边的目标服务，290 个通过筛选。两组均已用于探索性回测，服务不重叠，时间区间相同，仍可能共享调用链。

默认复跑只读两个小样本。若需从原始分片重新生成，向 [extract_external.py](../archive/extract_external.py) 传入含 edges.csv 和三个 edge_features_part*.json 的目录。第二组另加 --holdout。原始分片体量大，未复制到项目。主目录和两个子目录各有 SHA256SUMS。测试会自动核验所有输入。
