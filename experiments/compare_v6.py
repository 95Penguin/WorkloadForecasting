"""Aggregate the retrieval and feedback studies. Positive gain means lower zMAE."""
from pathlib import Path
import os
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/v6'
MEM=ROOT/'results/v7'
ORDER=['MQPS','Humas','MicroSS','ChronoGraph','ChronoGraph30']
LABELS=['MQPS','Humas','MicroSS','CG20','CG30']
METHODS=dict(baseline='原双头',drop_raw='去原始距离',drop_shape='去形态距离',drop_level='去均值差',
             drop_slope='去首尾变化差',drop_diff='去差分距离',siamese='共享卷积',siamese_plus='共享卷积＋人工特征',
             split='分开编码',split_plus='分开编码＋人工特征',baseline_gain='原双头＋收益辅助',
             split_plus_gain='分开编码＋人工特征＋收益辅助')
FEEDBACK={'h0.5':'0.5 小时','h1':'1 小时','h2':'2 小时','h6':'6 小时','h12':'12 小时',
          'h24':'24 小时','tuned':'验证集选固定周期','hedge':'累计误差 Hedge','equal':'三路等权',
          'drift':'统计量调节遗忘','learned':'学习调节遗忘','equal_mix':'快慢等权','gate_mix':'学习快慢比例'}


def paired(df,model,base):
    rows=[]
    for d in ORDER:
        x=df.loc[d]
        left,right=x[model],x[base]
        rows.append(dict(dataset=d,model=model,reference=base,z_mae=left.mean(),
                         gain=100*(1-left.mean()/right.mean()),median=100*(1-left/right).median(),
                         wins=int((left<right).sum()),folds=len(left)))
    return rows


def chart(matrix,memory):
    os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.cache/mpl'))
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.colors import LinearSegmentedColormap
    for path in ['/System/Library/Fonts/Hiragino Sans GB.ttc','/System/Library/Fonts/STHeiti Light.ttc']:
        if Path(path).exists():
            mpl.rcParams['font.family']=font_manager.FontProperties(fname=path).get_name()
            break
    mpl.rcParams.update({'font.size':10,'pdf.fonttype':42,'axes.unicode_minus':False})
    fig,axes=plt.subplots(1,2,figsize=(14.1,7.1))
    fig.subplots_adjust(left=.164,right=.98,wspace=.46,bottom=.16,top=.727)
    cmap=LinearSegmentedColormap.from_list('errors',['#9D311E','#FAD6C5','#F3F6F9','#ACDDD7','#076A61'])
    fig.text(.027,.932,'同一批服务上，哪些改动降低了预测误差？',color='#162F42',fontsize=18,weight='bold')
    fig.text(.027,.875,'各格为平均 zMAE 相对降幅（%）。绿色为改善，橙色为退步。颜色在 ±3% 处饱和。',color='#36556C',fontsize=11)
    for ax,df,labels,title in [
        (axes[0],matrix,{k:v for k,v in METHODS.items() if k!='baseline'},'检索器改动 · 相对原双头'),
        (axes[1],memory,{k:v for k,v in FEEDBACK.items() if k not in ('h6','equal')},'反馈改动 · 相对 6 小时半衰期')]:
        a=df.loc[list(labels),ORDER].to_numpy()
        ax.imshow(a,cmap=cmap,vmin=-3,vmax=3,aspect='auto')
        ax.set_xticks(range(5),LABELS)
        ax.xaxis.tick_top()
        ax.set_yticks(range(len(a)),list(labels.values()))
        ax.tick_params(length=0,pad=6,colors='#29475A')
        ax.spines[:].set_visible(False)
        ax.set_title(title,pad=14,loc='left',fontsize=12,weight='bold',color='#183448')
        for i,j in np.ndindex(a.shape):
            ax.text(j,i,f'{a[i,j]:+.2f}',va='center',ha='center',
                    color='white' if abs(a[i,j])>=2.25 else '#142F44')
    fig.text(.027,.072,'检索实验上限 32 轮。反馈实验冻结原检索器。每组先平均三个种子，再平均划分。CG20 与 CG30 的预测时长为 6 小时，其余为 1 小时。',color='#36556C')
    for ext in ('png','pdf'):
        fig.savefig(OUT/f'overview.{ext}',dpi=150)
    plt.close(fig)


def table(matrix,labels,spec='+.3f'):
    rows=['| 方案 | '+' | '.join(LABELS)+' |','|---|---:|---:|---:|---:|---:|']
    for key,text in labels.items():
        vals=[format(v,spec) for v in matrix.loc[key,ORDER]]
        rows.append('| '+text+' | '+' | '.join(vals)+' |')
    return '\n'.join(rows)


def limits(data):
    return data.groupby('model').best_epoch.apply(lambda x:int((x==80).sum()))


def main():
    p=pd.read_csv(OUT/'test_pairs.csv')
    base=p[p.reference=='baseline'].pivot(index='model',columns='dataset',values='gain')
    fb=pd.read_csv(MEM/'summary.csv')
    memory=fb.pivot(index='method',columns='dataset',values='gain_6')
    chart(base,memory)
    records=pd.read_csv(OUT/'budget80/runs.csv')
    k=['dataset','series','fold']
    grouped=records.groupby(k+['model']).z_mae.mean().unstack()
    df=pd.DataFrame([row for name in METHODS if name!='baseline' for row in paired(grouped,name,'baseline')])
    df.to_csv(OUT/'budget80/pairs.csv',index=False)
    extended=df.pivot(index='model',columns='dataset',values='gain')
    lab={k:v for k,v in METHODS.items() if k!='baseline'}
    full=pd.read_csv(OUT/'test_summary.csv').pivot(index='model',columns='dataset',values='z_mae')
    print('80 epoch sensitivity, gains against the same budget')
    print(extended.loc[lab.keys(),ORDER].round(3))
    print(limits(records))
    print('extended',records.extended.sum())
    for name,arr,mapping in [('test',base,lab),('budget80',extended,lab),('memory',memory,FEEDBACK)]:
        dst=MEM if name=='memory' else OUT
        (dst/f'{name}_table.md').write_text(table(arr,mapping)+'\n')
    (OUT/'absolute_table.md').write_text(table(full,METHODS,'.6f')+'\n')


if __name__=='__main__':
    main()
