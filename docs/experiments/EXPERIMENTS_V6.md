# 检索编码与在线反馈的对照实验

使用项目根目录的 Python 3.11 环境及数据快照。需先完成第五轮的训练与测试，保留 results/v5/checkpoints 和两张 runs 表。新代码只写入 results/v6 和 results/v7。原始输入、各轮权重与结果不在源码仓库内。

## 第六轮检索

[输入和训练配置](../../configs/v6.json) · [编码与辅助目标](../../models/siamese_v6.py) · [训练和回放](../../experiments/encode_v6.py)

从项目根目录按顺序运行。--resume 在代码、配置和训练验证输入相同的情况下复用权重。仅调试可在训练和回放两处加 --scope pilot，完整汇总需要全部 75 个划分。

```sh
for group in ablate cnn gain
do
    .venv/bin/python -m experiments.encode_v6 "$group" --workers 3 --resume
done
.venv/bin/python -m experiments.summary_v6 validation
for group in ablate cnn gain
do
    .venv/bin/python -m experiments.encode_v6 "$group" --workers 3 --stage test
done
.venv/bin/python -m experiments.summary_v6 test
.venv/bin/python -m experiments.budget_v6
```

每个划分单独保存三种子结果。ablate 依次重新训练第五轮双头基准及五个移除单个特征的版本。cnn 比较共享、分开的卷积，以及分别追加人工特征的版本。gain 只对原双头和带人工特征的双编码模型施加额外组合误差损失，权重使用训练段五个时间块上的滞后代理估计，不需要未来测试标签。budget_v6 将早停尚未触发的配置用原种子从头跑到最多 80 轮，并检查训练轨迹的前缀。

## 第七轮反馈

[遗忘系数与快慢预测组合](../../models/memory_v7.py) · [单独回放](../../experiments/feedback_v7.py)

```sh
.venv/bin/python -m experiments.feedback_v7
.venv/bin/python -m experiments.compare_v6
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m unittest discover -s archive -v
```

第七轮读取第五轮的普通双头检查点，独立研究遗忘周期和反馈策略。每个预测步长只接收对应真实观测已到达的误差。compare_v6 从两轮 CSV 生成相对误差表和总览图，图中中文字体使用 macOS 的 Hiragino Sans GB 或 STHeiti Light。

主要输出为 results/v6/test_pairs.csv、results/v6/validation_pairs.csv、results/v6/budget80/pairs.csv 和 results/v7/summary.csv。gain 表示相对参照模型的平均 zMAE 降幅，以百分比为单位。wins 表示逐划分先合并随机种子后，平均误差严格更低的划分数。
