# 基线的实现与边界

当前代码只处理单变量、直接预测未来 12 步。所有时间范围按原生采样点计。模型名对应下表实现，论文中应标注单变量或小型适配，完整上游工程及其最佳指标均未复现。

| 模型 | 本项目代码 | 验证集选择范围 | 模型来源与差异 |
|---|---|---|---|
| Linear | [linear.py](linear.py) | 888、288 点 | 一个全连接层 |
| DLinear | [linear.py](linear.py) | 888、288 点 | [LTSF-Linear](https://github.com/cure-lab/LTSF-Linear)，单变量、核 25、双线性头，初始均值权重 |
| NLinear | [linear.py](linear.py) | 888、288 点 | 同上，减去最后观测并在输出端加回 |
| CycleNet | [cycle.py](cycle.py) | 888 点，线性头、64 维 ReLU 头 | [CycleNet](https://github.com/ACAT-SCUT/CycleNet)，以 288 格为周期学习轮廓，使用窗口标准化 |
| LSTM | [lstm.py](lstm.py) | 48 点配 16 维、96 点配 32 维 | PyTorch 单层，末隐状态直接预测 12 步 |
| RAFT | [raft.py](raft.py) | 96、288 点 | [参考实现](https://github.com/archon159/RAFT)，CPU 适配，池化因子 4、2、1，Pearson 前 20 近邻、温度 0.1，按各自末点中心化后续轨迹。仅检索训练字典，训练查询禁止匹配输入或目标重叠的候选。训练内可用非重叠的后续训练片段，部署评估只访问训练字典 |
| PatchTST | [patch.py](patch.py) | 宽度 16 单层双头、宽度 32 双层四头 | [PatchTST](https://github.com/yuqinie98/PatchTST) 的本地小型改写。888 点，块长 48，步幅 24，PyTorch Transformer 编码层 |
| KAE-Informer | [kae.py](kae.py) | 时序及事件分支宽度 16、32 | [上游版本与代码来源](../vendor/kae/README.md)。训练段拟合 Prophet 日周期，22 点残差序列，前三日 DTW 搜索，单层双头及简化的辅助损失 |
| LightGBM | [tree.py](../experiments/tree.py) | 每个步长 7、15 叶 | 近期负载、日内相位、最多七天的前段与对应步长的同期值及变化量。历史不足保留缺失。每步回归相对近三点均值的变化，200 轮上限、早停 18，单线程确定性训练 |
| SARAF | [saraf_v13.py](../experiments/saraf_v13.py) | 半日配 10 个近邻、一日配 20 个近邻 | [上游模型](https://github.com/ShiqiaoZhou/SARAF/tree/7b49aa8aabb38e8fe63adbc3146b1890958bf3ca)，单变量，训练字典，CPU 批量检索 |

## 选参规则

[训练入口](../train.py) 读取[配置](../configs/baselines.json)。每个划分、模型和种子都拟合两套配置。Adam、批量 256，最多 80 轮，验证 MAE 连续 8 轮无改善则停止。除 KAE 的定制目标外，训练损失为 MSE。验证 MAE 决定降学习率、检查点和配置。各模型按自己的输入构造样本，但测试起点完全相同。配置只覆盖部分参数，第二套配置可能同时改变长度和容量，无法由两者差值单独推断某一因素的效果。

每个已选模型保留预测、起点、种子、两套配置的验证误差轨迹、轮数和参数量。没有保存网络权重。训练脚本、模型代码、公共工具、网格或数据摘要改变时，旧神经缓存失效。训练和汇总都会核对本地数据。V4 的结果与旧缓存分目录存放。

主组对每个划分先求三个种子的指标均值，再按划分等权。seed_std 是各个种子跨划分均值的样本标准差。V4 的 PatchTST 与 KAE 试跑使用种子 42。V11 已完成三个五分钟数据源的 25 个划分、三个种子和每组两套配置。第三轮 KNN、DTW-KNN、LightGBM、RAFT 和五分支结果均由历史缓存复核。对应实现见 [targeted_v3.py](../archive/targeted_v3.py) 和 [fallback_v2.py](../archive/fallback_v2.py)。

## 比较时需要留意

各基线定义的可见历史不同。单独预测、共同冷启动反馈、使用验证集预热的反馈分别报告。七天 LightGBM 可读取相同跨度的历史，七天等权与原始距离对照进一步保持校正结构相同。严格的分量结论优先依据后两种对照。累计反馈采用离线滚动回放，不能推导生产环境的真实吞吐量、告警收益或扩缩容效果。
