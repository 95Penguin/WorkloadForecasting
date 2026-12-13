# WorkloadForecasting

微服务请求负载的多步预测实验。模型将未来 12 步的负载预测拆成近期回归、历史水平参考和历史变化量参考。两种历史参考各自学习相似日期的权重，再按已观测到的预测误差更新组合系数。

[第六、七轮实验与复现命令](EXPERIMENTS_V6.md) · [第八、九轮实验与复现命令](EXPERIMENTS_V8.md)

## 快速运行

使用 Python 3.11 和 CPU。下列命令从零开始训练和回测合成序列，不需要下载业务数据、外部模型或检查点。示例数据仅用于检查流程，临时训练文件会自动清理。

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python demo.py
python -m unittest discover -s tests -v
```

## 方法

1. 从同一服务的最近 24 个观测拟合逐步稳健岭回归，得到局部参考 B。
2. [检索器](models/ranked_retrieval.py) 读取此前最多七天的同期片段。根据数值、形态、近期均值、首尾变化及一阶差分五种距离，用共享编码层和两个评分头分别为候选日期加权。一个头读取历史绝对值 F，另一个读取变化量并平移到当前水平，得到 A。
3. [在线校正](models/transfer.py) 在每个预测步长估计非负权重 u、v，约束 u + v ≤ 1。最终输出 B + u(F − B) + v(A − B)。第 h 步的真实值到达后才更新对应的误差统计。

## 数据与完整实验

本仓库提供代码、配置、测试和输入摘要。原始数据、历史实验表、预测轨迹、模型权重与第三方网络源码未随仓库发布。[数据说明](data/README.md) 列出了来源和目录约定。精确回放要求输入与摘要一致。ChronoGraph 使用半小时入边调用量，其他数据使用五分钟粒度。

准备好相应输入后，在项目根目录执行下列命令。前三个数据集的快速验证使用 --scope pilot，完整实验使用 --scope all。测试阶段读取固定检查点。最后一条示例命令需要先生成 controls 预测文件。

```sh
python -m experiments.retrieval --scope all --workers 3
python -m experiments.retrieval --scope all --test --workers 3
python -m experiments.retrieval_controls
python predict_v5.py --dataset MQPS --series app0 --fold 1
```

[配置](configs/retrieval.json) 包含三个种子和四种网络设置。--resume 复用兼容的检查点。以 python -m experiments.runtime_v5 运行单线程分段计时，需要三个主数据集。汇总脚本会与历史表逐折对齐，依赖 research/retrieval/folds.csv 和 results/v4/folds.csv。如需复建，先用 python -m research.retrieval.probe 生成验证对照，并依次运行旧版实验。

```sh
python -m experiments.retrieval_summary validation
python -m experiments.retrieval_summary test
python -m experiments.retrieval_report
```

## 基线与历史版本

[基线说明](baselines/README.md) 记录了各模型的轻量适配、数据范围与训练预算。train.py、旧版基线测试和部分历史实验要求额外准备 [KAE-Informer 的指定版本](vendor/kae/README.md)。取得对应版本后运行 python prepare_kae.py /path/to/KAE-Informer，其中传入的目录应直接包含 models 和 utils。该工具在本地校验并调整六个文件的导入路径。未准备该组件时，测试发现会跳过依赖它的旧基线测试。

archive 保留早期实验脚本，使用相对符号链接访问相同的输入和输出目录。早期模型与第五轮的训练方式不同。predict_v5.py 加载检索权重并重建局部回归和在线状态，只用于历史回测。
