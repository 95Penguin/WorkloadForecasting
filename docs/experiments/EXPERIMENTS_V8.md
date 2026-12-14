# 步长感知检索与可靠性校正的复验

第八轮比较三种检索器。第五轮双头每个用途共用一组日期权重。blocks 将未来 12 步按四步一段分配评分头。smooth 用归一化步长乘各候选的可学习斜率，再加该候选的基础得分。三种方案分别使用 112、108、110 个检索参数。

第九轮保留原有的逐步长反馈权重。[精简实现](../../models/consistency.py) 读取两组检索概率和候选轨迹，计算各自的加权标准差 s。对每个预测步长，按已经到期的观测计算近期回归的指数加权绝对误差 e。历史源的权重乘以 exp((e−s)/(e+s+ε))，近期回归的权重不变，之后三路重新归一化。当尚无反馈时跳过修正。s 反映历史候选分歧，不能直接当成预测误差或置信区间。

## 运行

在项目根目录用 Python 3.11。需要第五轮已生成的本地检查点、输入数据和汇总表。完整的末尾对账还需要本地 results/cold_audit/folds.csv，由 [冷启动对照脚本](../../experiments/cold_audit.py) 使用第四、五轮缓存生成。原始数据与历史缓存不随代码分发。

```sh
python -m experiments.cold_audit
python -m experiments.probe_v8
python -m experiments.horizon_v8 --workers 3
python -m experiments.reliability_v9 --workers 3
python -m experiments.horizon_v8 --test --workers 3
python -m experiments.reliability_v9 --test --workers 3
python -m experiments.check_v9
python -m experiments.summary_v9
python predict_v9.py --dataset MQPS --series app0 --fold 1
python predict_v9.py --dataset MQPS --series app0 --fold 1 --cold
python -m unittest discover -s tests
```

第五轮检索器按验证期前半段早停，V8 使用相同设置。V8 验证指标评估验证期后半段。V9 的可学习对照在后半段中再分训练和回放两部分，去除目标跨界窗口。V9 所有变体在最后四分之一比较。测试回放时可学习对照在验证后半段拟合，整段测试期间系数固定。固定修正无需拟合这一步。

probe_v8 中的最佳历史日期用验证真值事后确定，只用于动机分析。check_v9 使用已经回测过的服务，含同参数单头、交换双头、固定增减权重、等权估计分歧和上一日分歧等对照。已回测服务不能充当全新留出服务。

另可执行 `python -m experiments.scale_probe`，在验证期后半段比较加性、平方根比例和比例迁移，结果写入 results/cold_audit/validation_runs.csv。
