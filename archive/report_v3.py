# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.6"]
# ///
"""Create reproducible main tables, including fold-level comparisons."""
from mechanisms_v3 import ROOT
import csv
import numpy as np
from collections import defaultdict
from analyze_v3 import save

DS=['MQPS','Humas','MicroSS','ChronoGraph','ChronoGraph30']
NAMES=['MQPS','Humas','MicroSS','CG 20','CG 30']
LABELS=dict(zip(DS,NAMES))
MODELS={'knn':'KNN','dtw_knn':'DTW-KNN','raft':'RAFT 适配版','lightgbm':'LightGBM',
        'equal':'五分支等权','inverse_mae':'衰减误差倒数','hedge':'累计误差 Hedge',
        'daily_mean_online':'三日同期均值＋校正','shift_online':'匹配回归＋校正',
        'simple':'三条简单分支','no_match':'四分支无匹配','compact':'精简三分支',
        'raw_groups_3':'五分支无内层校正','fallback':'原五分支动态融合'}


def read(name):
    with (ROOT/(name+'.csv')).open() as file:
        return list(csv.DictReader(file))


def main():
    audit=read('partitions')
    summary=read('summary')
    table={(r['dataset'],r['model'],r['group']):r for r in summary}
    assert len(table)==len(summary) and len(audit)==75
    def val(d,m,k='z_mae'):
        return float(table[d,m,'all'][k])
    lines=['# 第三轮实验 · 历史匹配与动态融合','',
           '主表按划分等权计算 zMAE，越小越好。原五分支沿用第二轮参数。新增对照和敏感性分析均为探索性实验，未用各测试集的最优设置替换原方案。','',
           '## 数据覆盖','',
           '|数据|负载序列|划分数|测试窗口|预测粒度|','|---|---:|---:|---:|---|']
    for d in DS:
        rr=[r for r in audit if r['dataset']==d]
        count=len({r['series'] for r in rr}) if d!='MicroSS' else 1
        lines.append(f"|{LABELS[d]}|{count}|{len(rr)}|{sum(int(r['test_n']) for r in rr):,}|{30 if d.startswith('Chrono') else 5} 分钟 × 12 步|")
    lines+=['','Humas 为 MS0 一条 85 天序列的三次滚动评估。MicroSS 为同一个入口的两段连续记录，共 29 天。CG 20 和 CG 30 为 ChronoGraph 原探索组和原服务留出组。第三轮已经使用两组做探索，不能再把 CG 30 作为本轮选参后的独立验证。重叠窗口不代表独立样本。','',
            '## 针对性基线','',
            '|方法|MQPS|Humas|MicroSS|CG 20|CG 30|','|---|---:|---:|---:|---:|---:|']
    for m,label in MODELS.items():
        for k in ([m,m+'_online'] if m in ['knn','dtw_knn','raft','lightgbm'] else [m]):
            name=label+('＋校正' if m!=k else '')
            lines.append('|'+name+'|'+'|'.join(f"{val(d,k):.6f}" for d in DS)+'|')
    lines+=['','校正表示与最近 24 点的局部回归预测做同样的到期误差校正。等权、倒数、Hedge 和原方案共享相同的五个校正后输入。RAFT 使用三个种子均值，完整指标和种子标准差见 [summary.csv](summary.csv)。','',
            '### 五分支相对指定对照的 zMAE 降幅及胜出数','',
            '正数表示五分支改善。先对同一划分不同种子的指标取均值，再统计逐划分胜出次数。','',
            '|数据|LightGBM＋校正|RAFT＋校正|Hedge|精简三分支|','|---|---:|---:|---:|---:|']
    by=defaultdict(list)
    for r in read('metrics'):
        if r['group']=='all':
            by[r['dataset'],r['model'],r['series'],r['fold']].append(float(r['z_mae']))
    pairs=[]
    for d in DS:
        keys=[(r['series'],r['fold']) for r in audit if r['dataset']==d]
        def scores(m):
            return np.array([np.mean(by[d,m,s,i]) for s,i in keys])
        orig=scores('fallback')
        cells=[]
        for k in ['lightgbm_online','raft_online','hedge','compact']:
            other=scores(k)
            gain=100*(1-orig.mean()/other.mean())
            cells.append(f"{gain:+.2f}%（{sum(orig<other)}/{len(keys)}）")
            pairs.append(dict(dataset=d,baseline=k,folds=len(keys),wins=int(sum(orig<other)),
                         mean_gain_pct=gain,median_fold_gain_pct=np.median(100*(1-orig/other))))
        lines.append('|'+LABELS[d]+'|'+'|'.join(cells)+'|')
    save('paired',pairs)
    lines+=['','## 研究动机','',
        '![日周期和历史分歧](figures/01_motivation.png)','',
        '|数据|日滞后相关中位数|前段相近窗口|低分歧迁移误差|高分歧迁移误差|近远期最优分支不同的天数|相邻有效日赢家变更比例|',
        '|---|---:|---:|---:|---:|---:|---:|']
    why=read('motivation')
    balance=[]
    for d in DS:
        rr=[r for r in why if r['dataset']==d]
        total=lambda k:sum(int(r[k]) for r in rr)
        avg=lambda k:np.nanmean([float(r[k]) for r in rr])
        lines.append(f"|{LABELS[d]}|{np.median([float(r['daily_r']) for r in rr]):.3f}|{total('close_n')}|{avg('low_error'):.5f}|{avg('high_error'):.5f}|{total('near_far_differ')}/{total('days')}|{100*total('changes')/total('pairs'):.1f}%|")
        balance.append(f"|{LABELS[d]}|{sum(int(r['balanced_n_per_group'])>0 for r in rr)}/{len(rr)}|{total('balanced_n_per_group')}|{avg('proxy_high')/avg('proxy_low'):.2f} 倍|{100*(1-avg('full_low')/avg('base_low')):+.2f}%|{100*(1-avg('full_high')/avg('base_high')):+.2f}%|")
    lines+=['','前段相近指历史三天中第二近的距离未超过训练段 P25。误差为直接迁移最相似两条轨迹平均变化量的 zMAE。分歧按这两条历史轨迹在后续 12 步的平均绝对距离划分。日赢家按真实误差事后判定，分支确有差异并不意味着能提前选中赢家。','',
            '### 控制前段相似度和近期波动后的对照','',
            '|数据|可比划分|每组平衡权重总和|高分歧 / 低分歧迁移误差|低分歧时增加匹配的收益|高分歧时增加匹配的收益|',
            '|---|---:|---:|---:|---:|---:|',*balance,'',
            '在相近窗口内按两项协变量的训练四分位分成 16 格。每格两组至少各有 3 个窗口，按较小组数量加权，再对有效划分等权。收益为五分支相对无匹配四分支的 zMAE 降幅。分组关联不能推出因果关系。','',
            '![相似历史举例](figures/02_examples.png)','','![时变权重](figures/03_feedback.png)','',
            '## 单因素敏感性','',
            '![参数扫描](figures/04_sensitivity.png)','',
            '下表列出测试集上的最低误差设置，仅用于诊断。括号内为相对该组参考配置的 zMAE 降幅。','',
            '|变化因素与参考值|MQPS|Humas|MicroSS|CG 20|CG 30|','|---|---:|---:|---:|---:|---:|']
    sensitivity=read('sensitivity')
    for key,title,default in [('days','候选天数，3','3'),('scales','尺度，全部','all'),
            ('radius','搜索半径，30 分钟','30'),('groups','步长组数，3','3'),
            ('decay','外层半衰期，24 小时','24'),('beta','外层系数，24','24'),
            ('inner','内层单半衰期，参照 2＋12 小时',None),('raw_groups','未校正分组，3','3')]:
        cells=[]
        for d in DS:
            options={r['setting']:float(r['z_mae']) for r in sensitivity if r['dataset']==d and r['factor']==key}
            ref=options[default] if default else val(d,'fallback')
            best=min(options,key=options.get)
            label={'all':'全','long':'长','short':'短','medium':'中','pair':'短长'}.get(best,best)
            cells.append(f"{label}（{100*(1-options[best]/ref):+.2f}%）")
        lines.append('|'+title+'|'+'|'.join(cells)+'|')
    lines+=['','历史天数改变新增候选信号的参考范围，基础三天上下文固定。该分支所有深度都用相同七天预热，MicroSS 只有第一段符合条件。尺度实验固定背景，不叠加偏移搜索。各行的参考值不同，不能把收益相加。','',
            '### 同一训练范围下，候选历史 3 天与 7 天比较','',
            '|数据|3 天 zMAE|7 天 zMAE|平均降幅|逐划分降幅中位数|改善划分数|',
            '|---|---:|---:|---:|---:|---:|']
    rows=read('sensitivity_folds')
    for d in DS:
        def depth(k):
            return {(r['series'],r['fold']):float(r['z_mae']) for r in rows
                    if r['dataset']==d and r['factor']=='days' and r['setting']==str(k)}
        a,b=depth(3),depth(7)
        assert a.keys()==b.keys()
        x,y=np.array([[a[k],b[k]] for k in a]).T
        lines.append(f'|{LABELS[d]}|{x.mean():.6f}|{y.mean():.6f}|{100*(1-y.mean()/x.mean()):.2f}%|{np.median(100*(1-y/x)):.2f}%|{sum(y<x)}/{len(x)}|')
    lines+=['','## 追加实验 · 上周同日和更多候选的区别','',
            '|数据|前 1、2、3、6 天|前 1、2、3、7 天|前 6 天|前 7 天|仅第 7 天|7 天等权|',
            '|---|---:|---:|---:|---:|---:|---:|']
    week=read('weekly_controls')
    for d in DS[:3]:
        vals=[np.mean([float(r['z_mae']) for r in week if r['variant']==k and r['dataset']==d])
              for k in ['days_1236','days_1237','days_6','days_7','lag7','equal7']]
        lines.append('|'+d+'|'+'|'.join(f'{v:.6f}' for v in vals)+'|')
    lines+=['','等权和仅第七天只替换新增的历史变化量特征，基础回归仍能读取前三天。该实验在看到历史天数敏感性后追加，需独立复验。','',
            '[口径、限制和复跑说明](../../STUDY.md) · [分段明细](partitions.csv) · [各参数结果](sensitivity.csv) · [研究动机明细](motivation.csv) · [模型明细](metrics.csv)']
    (ROOT/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__=='__main__':
    main()
