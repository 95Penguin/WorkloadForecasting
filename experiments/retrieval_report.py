"""Regenerate the Chinese research note and paired ablation diagram from V5 CSV files."""
import os
from pathlib import Path
import numpy as np
import pandas as pd
from experiments.retrieval_summary import ORDER,NAMES,OUT,ROOT
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.cache/mpl'))
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

LABELS=['MQPS','Humas','MicroSS','CG20','CG30']


def diagram(ctrl):
    for file in ('/System/Library/Fonts/Hiragino Sans GB.ttc','/System/Library/Fonts/STHeiti Light.ttc'):
        if Path(file).is_file():
            mpl.rcParams['font.family']=font_manager.FontProperties(fname=file).get_name()
            break
    mpl.rcParams.update({'font.size':11,'axes.unicode_minus':False,'pdf.fonttype':42})
    fig,axes=plt.subplots(1,2,figsize=(10,4.5),sharey=True)
    fig.subplots_adjust(top=.75,bottom=.18,left=.13,right=.96,wspace=.12)
    fig.text(.03,.9,'不同负载序列需要哪一种历史参考？',color='#162F42',weight='bold',fontsize=17)
    for j,(key,title) in enumerate([('no_change','加入历史变化量'),('no_level','加入历史绝对值')]):
        ax=axes[j]
        values=ctrl.xs(key,level=1).loc[ORDER,'gain']
        colors=['#097F79' if x>=0 else '#C55733' for x in values]
        ax.barh(range(5),values,color=colors,height=.48)
        ax.set_xlim(-6,44)
        ax.set_ylim(4.5,-.5)
        ax.set_yticks(range(5),LABELS)
        ax.set_title(title,loc='left',color='#162F42',pad=12)
        ax.spines[:].set_visible(False)
        ax.set_xticks([0,10,20,30,40])
        ax.grid(axis='x',color='#E4ECF1')
        ax.set_axisbelow(True)
        ax.axvline(0,color='#758894',lw=1)
        ax.tick_params(length=0,pad=6,colors='#405770')
        for i,x in enumerate(values):
            ax.text(max(x,0)+.8,i,f'{x:+.2f}%',va='center',color=colors[i])
    fig.text(.03,.035,'相对移除该参考后的 zMAE 降幅。正值表示加入后误差降低。保留同一网络，重新计算在线权重。',color='#435975',fontsize=10)
    for typ in ['png','pdf']:
        fig.savefig(OUT/('ablation.'+typ),dpi=160)
    plt.close(fig)


def table(data):
    header='| 方法或对照 | '+' | '.join(LABELS)+' |\n|---|---:|---:|---:|---:|---:|'
    return '\n'.join([header]+['| '+name+' | '+' | '.join(row)+' |' for name,row in data])


def main():
    summary=pd.read_csv(OUT/'test_summary.csv').set_index(['dataset','model'])
    ctrl=pd.read_csv(OUT/'controls_summary.csv').set_index(['dataset','comparison'])
    diagram(ctrl)
    pairs=pd.read_csv(OUT/'test_pairs.csv').set_index(['dataset','model','reference'])
    validation=pd.read_csv(OUT/'validation_summary.csv').set_index(['dataset','model'])
    def values(frame,keys):
        return table([(NAMES[k],[f"{frame.loc[(d,k),'z_mae']:.6f}" for d in ORDER]) for k in keys])
    def row(r):
        return f'{r.gain:+.2f}% ({int(r.wins)}/{int(r.folds)})'
    def comparison(models):
        return table([(name,[row(pairs.loc[d,left,right]) for d in ORDER]) for name,left,right in models])
    def ablation(models):
        return table([(title,[row(ctrl.loc[(d,k),:]) for d in ORDER]) for title,k in models])
    def detail(k,fmt):
        return [format(summary.loc[(d,'dual'),k],fmt) for d in ORDER]
    report=f"""# 第五轮 · 同一段历史该怎样用于负载预测？

**候选方案采用双头检索和已有的在线联合校正。暂不加入排序辅助损失。** 双头相对第四轮在 64/75 个测试划分降低 zMAE，相对同参数的单头为 51/75。MQPS 上单头已获得大部分收益。已有服务和时间段此前多次被用于方法探索，本轮为回测，未接触其余 240 个服务。

## 研究问题与技术方案

第四轮用同一套日期权重提取历史绝对值和变化量，两条历史参考曲线只差一个常数。这里让同一批日期按两种用途分别评分。例如，当前负载从 180 升到 200，历史甲从 80 升到 100，历史乙从 198 升到 201。甲更接近本次涨幅，乙更接近当前水平。两种读法各自使用哪些日期，取决于训练数据。

1. 每次读取近 24 点做稳健回归，输出近期预测 B。取此前最多七天的同期八点作为候选，缺少完整前段的日期屏蔽。使用旧实验相同的时间网格、有效窗口和历史缺失处理。
2. [检索网络](../../models/ranked_retrieval.py) 比较原始值、去水平形态、近三点均值、首尾变化与一阶差分五种距离。用训练中位数缩放后做 log1p。共享一层 SiLU 编码，每个评分头在候选日期间做 softmax。单头宽 16，双头宽 14，均有 112 个检索参数，局部回归另计。
3. 第一头读取历史绝对值 F。第二头读取各日后续相对该日前段的增量，加回当前水平得到 A。两个输出都预测同一个未来负载，训练损失为两路 MAE 分别按训练段参考误差缩放后取均值。增量与绝对值共用真实目标，区别在于历史参考的构造。排序实验再加入系数 0.2 的列表交叉熵，软标签按每个历史候选的整段误差生成，只访问训练标签。
4. [在线校正](../../models/transfer.py) 延续 B + u(F−B) + v(A−B)。逐预测步长用已经到期的误差估计 u、v，约束非负且和不超过 1，半衰期六小时。各组校正规则相同，权重随各自实际误差更新。

## 验证后半段的预选

{values(validation,['shape','separate','single','dual','single_rank','dual_rank'])}

验证前半段用于选回归正则和神经网络检查点，剔除目标跨边界的调参窗口。后半段共 37,348 个窗口，从冷启动回放。五组里双头加排序仅在 CG20 平均误差更低，因此选普通双头作为主要候选。全部四种网络随后冻结，在相同测试期回放。五个非神经对照与[原验证探针](../../research/retrieval/README.md)逐折核对。

## 已有测试期的结果

{values(summary,NAMES)}

zMAE 越低越好。固定规则用原始距离选水平、去水平距离选增量。单系数和双系数分别为两种用途共享或独立拟合原始与去水平匹配的混合比例。测试期沿用验证后半段积累的反馈，起点与第四轮一致。共 87,640 个重叠窗口，每条序列独立训练。前三组每步 5 分钟，预测 1 小时。CG20、CG30 每步 30 分钟，预测 6 小时。Humas 与 MicroSS 各只有一条业务序列。

{comparison([('双头相对原五分支','dual','old5'),('双头相对 V4','dual','shape'),('双头相对双系数','dual','separate'),('双头相对单头','dual','single'),('双头加排序相对双头','dual_rank','dual')])}

先平均每个划分的三个种子指标，再对划分等权。正号为平均 zMAE 降幅，括号为胜出划分数。不能把相对 V4 的所有收益归给双头。单头与双头的直接比较才控制了网络参数量及输入特征，隐藏宽度仍有差别。MQPS 相对单头只有 8/20 个划分改善。相对原五分支，MicroSS 平均仍有退步。

## 两个头有没有分工？

![逐组去分量对照](ablation.png)

{ablation([('将两头的日期权重对调','swap'),('两头权重取均值后共用','tied'),('移除增量参考','no_change'),('移除绝对值参考','no_level'),('移除近期预测','no_local'),('冻结测试起点权重','frozen')])}

表中数字为正常双头相对各行对照的改善。交换或均分日期权重后，仍按原规则回放校正。去掉一路时剩余两路重新估计权重。网络参数均不重训，所以结果体现已训练模型的分工，不代表重新训练单路模型的上限。

{table([('首选日期不同的窗口比例',detail('disagree','.1%')),('历史绝对值平均权重',detail('level_weight','.1%')),('历史变化量平均权重',detail('change_weight','.1%')),('近四步 zMAE',detail('near','.5f')),('中四步 zMAE',detail('middle','.5f')),('远四步 zMAE',detail('far','.5f')),('三个种子均值间标准差',detail('seed_std','.6f'))])}

交换两头使 61/75 个划分退步。MQPS、Humas 更依赖增量，MicroSS 更依赖绝对值。两组 ChronoGraph 的均值都受益于保留两类参考。相比冻结校正，在线更新改善 50/75 个划分。不能由此断言两类参考对每个服务都必要。

## 训练与复验边界

共 75 个划分 × 4 种神经设置 × 3 个种子，完成 900 次训练。种子为 42、7、2026，AdamW，批量 512，学习率 0.012，最多 32 轮，耐心 6 轮，所有模型按相同的双路缩放 MAE 选择检查点。普通双头 225 次训练有 28 次最佳轮次在第 32 轮。排序监督只验证了一种软标签和权重，结果不能否定所有排序方法。

下一步建议先冻结模型，再用未参与方法选择的服务复验。对服务间依赖、重复时间段、小样本和输入粒度差异单独说明。目前不能据此声称跨系统泛化或实际扩缩容收益。

[验证记录](validation_runs.csv) · [测试记录](test_runs.csv) · [测试汇总](test_summary.csv) · [成对改善与中位数](test_pairs.csv) · [干预明细](controls.csv) · [干预汇总](controls_summary.csv) · [矢量图](ablation.pdf)
"""
    (OUT/'report.md').write_text(report)
    print(OUT/'report.md')


if __name__=='__main__':
    main()
