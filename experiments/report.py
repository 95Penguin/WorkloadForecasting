"""Build the compact comparison and paired audit from evaluate.py outputs."""
import numpy as np
import pandas as pd
from utils.protocol import OUT

ORDER = ['MQPS','Humas','MicroSS','ChronoGraph','ChronoGraph30']
SHORT = ['MQPS','Humas','MicroSS','CG20','CG30']


def table(header,rows):
    def row(values):
        return '| '+' | '.join(map(str,values))+' |'
    return '\n'.join([row(header),row(['---']+['---:']*(len(header)-1)),*(row(r) for r in rows)])


def main():
    from experiments.training_audit import audit
    gains_by_net=audit(OUT)
    training=pd.read_csv(OUT/'training.csv')
    selected=training[training.selected]
    folds=pd.read_csv(OUT/'folds.csv')
    means=folds[folds.group=='all'].pivot(index=['dataset','series','fold'],columns='model',values='z_mae')
    means=means.groupby(level=0).mean().reindex(ORDER)
    pairs=pd.read_csv(OUT/'pairs.csv')
    pair=pairs[pairs.method=='transfer.joint'].set_index(['dataset','reference'])
    def scores(mapping,core=False):
        n=3 if core else 5
        return table(['模型']+SHORT[:n],[[title]+[f'{x:.6f}' for x in means[key][:n]] for key,title in mapping])
    def gains(keys):
        def element(ds,k):
            r=pair.loc[(ds,k)]
            return f'{r.gain_pct:+.2f}% ({int(r.wins)}/{int(r.folds)})'
        return table(['相对下列对照']+SHORT,[[label]+[element(d,k) for d in ORDER] for k,label in keys])
    train_rows=[]
    for name,g in selected.groupby('model'):
        train_rows.append([name,len(g),int((g.best_epoch==g.epoch_limit).sum()),
                           round(g.best_epoch.median(),1),int(g.params.min()),int(g.params.max())])
    overall=[('v3.fallback','原五分支'),('v3.hedge','五分支 Hedge'),
             ('compact.conditional','第一版双预测器，分歧分组'),('compact.feedback','第一版去分组'),
             ('references.selected','验证集选单一参考'),('transfer.aligned','只迁移变化量＋近期预测'),
             ('transfer.absolute','只用历史绝对值＋近期预测'),('transfer.joint','联合校正')]
    controls=[('transfer.uniform7','七天等权'),('transfer.raw7','按原始水平匹配'),
              ('transfer.shape3','仅三天候选'),('transfer.frozen','冻结校正权重'),
              ('transfer.aligned','仅迁移变化量'),('transfer.no_local','去掉近期回归')]
    mainset=[('net.linear','Linear'),('net.nlinear','NLinear'),('net.dlinear','DLinear'),
             ('net.cycle','CycleNet'),('net.lstm','LSTM'),('net.raft','RAFT 适配版'),('tree7','七天 LightGBM')]
    trial=folds[(folds.group=='all') & ((folds.series=='app0') | (folds.series=='MS0') |
          (folds.series=='login_jul02')) & (folds.fold==1)]
    pilot=trial.pivot(index='model',columns='dataset',values='z_mae').loc[['net.patch','net.kae','transfer.joint'],ORDER[:3]]
    weights=pd.read_csv(OUT/'weights.csv').groupby('dataset')[['local','absolute','aligned']].mean().reindex(ORDER)
    text=f"""# 第四轮实验 · 历史负载该迁移绝对值还是变化量？

本轮为探索性回测。75 个已有划分中有 25 个五分钟划分，另有 50 个半小时服务划分。CG20、CG30 均已参与方法分析，不作为独立留出验证。未访问剩余服务。

## 从五分支到一次校正

比较同一测试起点的 zMAE，越小越好。先对同一划分的种子等权，再对划分等权。各列独立比较。旧五分支从第三轮缓存重新评分，并核对原始逐折结果。

{scores(overall)}

第一版双预测器先做局部回归和历史回归，再按候选轨迹分歧分组拟合权重。第二次实验用验证集从昨日值、三日均值、三日平均变化量、历史匹配回归四者中选一个参考。额外的直接变化量对照没有参与这个选择。第三次实验移除历史回归，以同一套匹配权重同时估计绝对值和变化量，与近期回归进行一次约束校正。三次探索均使用相同的旧划分。没有逐数据集挑选测试最优版本。

![联合校正与原五分支的逐划分比较](paired.png)

[逐划分数值](paired_folds.csv) · [矢量图](paired.pdf)

## 联合校正的消融

正号表示联合校正降低了平均 zMAE。括号内为逐划分胜出数。一个服务内的重复窗口或多个时间划分不能视作独立服务。

{gains([('v3.fallback','原五分支')]+controls)}

{scores(controls+[('transfer.joint','联合校正')])}

## 各类信息的平均权重

{table(['数据','近期回归','历史绝对值','对齐后变化量'],[[d]+[f'{v:.1%}' for v in row] for d,row in zip(SHORT,weights.to_numpy())])}

先对每个划分的测试时刻和 12 步求均值，再按划分等权。权重描述模型行为，不能据此证明某种负载机制具有因果作用。

## 扩展基线

主组每种神经模型用 42、7、2026 三个种子。每个种子在两套配置中按验证 MAE 选优。LightGBM 按步长选叶数和轮次，用确定性训练。不同模型的输入范围、参数与适配差异见[基线说明](../../baselines/README.md)。

{scores(mainset+[('transfer.joint','联合校正，验证期预热')],True)}

上述神经模型和树模型的独立输出没有在线校正。下一表统一从测试开始累计已到期误差，所有模型使用相同的近期回归预测和 6 小时半衰期。基础模型各加一项校正权重，联合校正同时估计两项权重，候选信息和自由度仍有区别。

{scores([('cold.'+k.removeprefix('net.'),label) for k,label in mainset]+[('cold.aligned','只迁移变化量'),('cold.joint','联合校正')],True)}

### 两个较慢模型仅做配对试跑

仅使用 MQPS app0、Humas MS0、MicroSS login_jul02 的第一个时间划分和种子 42。下面三行使用完全相同的测试窗口，不可与上面的全量均值混用。

{table(['模型']+ORDER[:3],[[name]+[f'{x:.6f}' for x in row] for name,row in zip(['PatchTST 适配版','KAE-Informer 适配版','联合校正'],pilot.to_numpy())])}

### 新旧基线的配对变化

下表为新版相对各自旧版的平均 zMAE 降幅，正数表示新版改善。RAFT 与第三轮比较，其余与第二轮比较。每组逐服务、逐折、逐种子匹配。新旧协议同时调整训练时长、学习率调度和选参范围，不能只把结果归因于某个参数。

{table(['模型']+SHORT[:3],[[name]+[f'{gains_by_net.loc[name,d]:+.2f}%' for d in ORDER[:3]] for name in gains_by_net.index])}

[新旧基线误差与改善次数](baseline_audit.csv)

### 训练审计

共 {len(training)} 次候选训练，选出 {len(selected)} 组配置。共有 {int((selected.best_epoch==80).sum())} 组被选配置的最佳验证结果仍在第 80 轮，无法声称所有模型均已收敛。

{table(['模型','选中次数','最佳轮次等于80','最佳轮次中位数','最少参数','最多参数'],train_rows)}

[完整训练表](training.csv) · [树模型选参](tree_trials.csv) · [分场景汇总](summary.csv) · [逐折结果](folds.csv) · [逐种子结果](metrics.csv) · [配对胜出与中位数](pairs.csv) · [校正权重](weights.csv) · [历史参考选择](choices.csv)

## 结论边界

联合校正相对七天等权的收益在 MQPS、Humas 上较明确，MicroSS 很小。与直接按原始数值匹配相比，去水平匹配在两个 ChronoGraph 组都落后。两个组的联合校正相对冻结权重均值改善，但逐服务改善的中位数为负，收益集中在部分服务。不能据此宣称所有服务都需要分组、去水平或动态融合。

保留原五分支作为对照。若研究重点是五分钟预测，优先复验简单的变化量迁移。若同时覆盖半小时服务，将联合校正作为候选，固定规则后再验证。当前结果不支持凭测试集为每个数据集指定不同模型。
"""
    (OUT/'report.md').write_text(text)
    print(OUT/'report.md')


if __name__=='__main__':
    main()
