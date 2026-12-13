# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.6"]
# ///
"""One report for development experiments, ablations and the disjoint test."""
import csv
import numpy as np
from evaluate_v2 import OUT,NETS,SEEDS

CORE = ['MQPS','Humas','MicroSS']
ALL = CORE+['ChronoGraph','ChronoGraph30']
NAMES = dict(zip(ALL, CORE+['探索 20','留出 30']))
MODELS = {'pilot':'上一轮方案','yesterday_online':'昨日同期＋校正','daily_mean_online':'三日均值＋校正',
          'delta_mean_online':'历史变化量＋校正','context_online':'无显式匹配回归＋校正',
          'multi_online':'原多尺度匹配＋校正','shift_online':'偏移匹配＋校正',
          'shift_full':'偏移匹配＋MLP 门控＋校正','simple':'仅三个简单分支动态融合',
          'no_match':'四分支，不含匹配','with_single':'五分支，单尺度',
          'with_multi':'五分支，原多尺度','with_zero':'五分支，偏移限制为零',
          'frozen':'五分支，固定外层权重','fallback':'五分支，动态权重'}


def read(name):
    with (OUT/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))


def main():
    records = read('summary')+read('fallback_summary')+read('holdout_summary')
    tab = {(r['dataset'],r['model'],r['group']):r for r in records}
    assert len(tab)==len(records)
    train = read('training')
    assert len(set((r['dataset'],r['series'],r['fold'],r['model'],r['seed']) for r in train))==len(train)==600
    details = read('fallback_metrics')+read('holdout_metrics')
    def value(d,m,k='z_mae',g='all'):
        return float(tab[d,m,g][k])
    def gain(d,m,b):
        return 100*(1-value(d,m)/value(d,b))
    def fmt(d,m):
        return f"{value(d,m):.6f}" if (d,m,'all') in tab else '—'
    def contrast(d,b):
        def vals(m):
            return {(r['series'],r['fold']):float(r['z_mae']) for r in details if
                    r['dataset']==d and r['group']=='all' and r['model']==m}
        y,x = vals('fallback'),vals(b)
        assert y.keys()==x.keys()
        a = np.array([[x[k],y[k]] for k in x])
        wins = (a[:,0]>a[:,1]).sum()
        label = f"{gain(d,'fallback',b):+.3f}%（{wins}/{len(a)}）"
        if d=='ChronoGraph30':
            rng = np.random.default_rng(42)
            resamples = a[rng.integers(0,len(a),(10000,len(a)))].mean(axis=1)
            lo,hi=np.percentile(100*(1-resamples[:,1]/resamples[:,0]),[2.5,97.5])
            label += f" [{lo:+.3f}%, {hi:+.3f}%]"
        return label

    lines=['# 研究点一 · 第二轮预测实验','',
           '## 结果怎么读','',
           '前三组每 5 分钟预测未来 12 步，共 25 个划分、40,240 个重叠窗口。探索 20 和留出 30 分别使用 ChronoGraph 的 20 和 30 个服务，每 30 分钟预测未来 12 步。两种时间粒度分别比较，不能横向比较绝对精度。',
           '', '第一轮后设计的偏移匹配和双时间尺度反馈先在前三组及探索 20 上运行。看到弱周期场景的简单基线表现后，追加了五分支融合。只有留出 30 是后者的服务留出复验。这些服务各自使用前 60 天训练、中间 20 天验证、末 20 天测试。时间与探索组相同，可能存在服务间依赖。','',
           '## 主要对照 · zMAE 越低越好','',
           '|方案|MQPS|Humas|MicroSS|探索 20|留出 30|','|---|---:|---:|---:|---:|---:|']
    for m,title in MODELS.items():
        lines.append('|'+title+'|'+'|'.join(fmt(d,m) for d in ALL)+'|')
    lines += ['','校正指基础预测和近端回归分支之间的在线误差校正。三条简单分支为昨天同期、三天同期均值、三天同期变化量。第四条加入相同历史观测的稳健回归。第五条加入历史匹配。外层固定权重的对照仍保留内层在线校正。破折号表示未运行。','',
              '## 贡献拆分','',
              '以五分支动态融合为实验组，表内是相对对应对照的 zMAE 降幅及胜出划分数。正数越大越好。留出组附按服务配对重采样 10,000 次的百分位区间，反映服务抽样敏感性。该区间未处理服务间相关性。','',
              '|数据|相对固定外层权重|相对无匹配|相对零偏移|','|---|---:|---:|---:|']
    for d in ALL:
        lines.append('|'+NAMES[d]+'|'+'|'.join(contrast(d,b) for b in ['frozen','no_match','with_zero'])+'|')
    lines += ['','## 动态融合的指标','',
              '|数据|zMAE|zRMSE|MAE|RMSE|MASE|MAPE %|WAPE %|高峰低估 %|','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for d in ALL:
        vals = [value(d,'fallback',k) for k in ['z_mae','z_rmse','mae','rmse','mase','mape_pct','wape_pct']]
        vals.append(value(d,'fallback','under_pct','future_peak'))
        lines.append('|'+NAMES[d]+'|'+'|'.join(f"{x:,.5f}" for x in vals)+'|')
    lines += ['','MAE 和 RMSE 在 MQPS、Humas 中的单位为 QPS，在 MicroSS 为每五分钟请求数，ChronoGraph 为入边负载代理值。MASE 以训练段昨天同期预测的 MAE 为分母。ChronoGraph 某些服务存在零或极小真值，MAPE 排除绝对真值不超过 1e−8 的点，建议同时看 WAPE。','',
              '## 同一预测时长及场景 · 五分支动态融合','',
              '|数据|15 分钟|30 分钟|60 分钟|高波动|高偏移|高偏移窗口数|最少窗口的划分|',
              '|---|---:|---:|---:|---:|---:|---:|---:|']
    for d in ALL:
        vals=[]
        for g in ['lead_15min','lead_30min','lead_60min','volatile','high_shift']:
            vals.append(f"{value(d,'fallback','weighted_z_mae',g):.5f}" if (d,'fallback',g) in tab else '—')
        high = tab[d,'fallback','high_shift']
        lines.append('|'+NAMES[d]+'|'+'|'.join(vals)+f"|{high['windows']}|{high['min_windows']}|")
    lines += ['','本表按有效预测点数加权，前面各主表为各划分等权。高峰低估只在实际负载超过训练段 P90 的点上计算，阈值仅用于事后评价。空场景不记零分。MicroSS 高偏移子集有一个划分只有 4 个窗口，解读时需谨慎。','',
              '## 三种随机种子下的神经网络基线','',
              '各单元为 zMAE 的种子均值 ± 样本标准差。先对每个种子下各时间划分等权，再对种子聚合。校正版本共享同一局部分支与反馈公式。','',
              '|模型|MQPS|Humas|MicroSS|','|---|---:|---:|---:|']
    for name in NETS:
        for m in (name,name+'_online'):
            lines.append('|'+m+'|'+'|'.join(f"{value(d,m):.5f} ± {value(d,m,'z_mae_sd'):.5f}" for d in CORE)+'|')
    lines += ['','## 计算成本','',
              '|网络|参数量|训练秒数中位数|单次前向毫秒中位数|最佳轮次达到 24 的次数|',
              '|---|---:|---:|---:|---:|']
    for m in NETS:
        arr=[r for r in train if r['model']==m]
        assert len(arr)==75
        sec,ms = [np.median([float(r[k]) for r in arr]) for k in ['train_seconds','forward_ms']]
        lines.append(f"|{m}|{arr[0]['params']}|{sec:.3f}|{ms:.3f}|{sum(r['best_epoch']=='24' for r in arr)}/75|")
    lines += ['','计时为本机 CPU 实测，训练并发可能影响结果。网络前向耗时不含数据准备，KAE 和 PatchTST 使用轻量适配。部分模型的最佳轮次仍在训练上限，不能认为都已充分调优。','',
              '单起点偏移匹配＋MLP 门控版本有 2,119 个线性及门控参数。五分支版本有 3,768 个回归及先验系数。两者都不含归一化统计量、距离带宽和在线状态。下表测量已标准化输入和已更新误差状态下的检索、回归、融合开销，各取首条序列第一折，预热 5 次并计时 100 次。未计入数据加载和反馈状态更新。','',
              '|数据|MLP 中位毫秒|MLP P95 毫秒|五分支中位毫秒|五分支 P95 毫秒|','|---|---:|---:|---:|---:|']
    for r in read('latency'):
        lines.append(f"|{r['dataset']}|{float(r['median_ms']):.3f}|{float(r['p95_ms']):.3f}|{float(r['fallback_median_ms']):.3f}|{float(r['fallback_p95_ms']):.3f}|")
    lines += ['','[实现说明与复跑命令](../../VALIDATION.md) · [主表](summary.csv) · [动态融合](fallback_summary.csv) · [服务留出](holdout_summary.csv) · [训练记录](training.csv)']
    (OUT/'comparison.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__=='__main__':
    main()
