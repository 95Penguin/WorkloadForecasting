"""Show all paired changes, including losses. Fold means are not independent tests."""
import os
from pathlib import Path
from utils.protocol import ROOT, OUT
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.cache/mpl'))
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from experiments.report import ORDER, SHORT


def render(folder):
    for file in ('/System/Library/Fonts/Hiragino Sans GB.ttc','/System/Library/Fonts/STHeiti Light.ttc'):
        if Path(file).is_file():
            mpl.rcParams['font.family']=font_manager.FontProperties(fname=file).get_name()
            break
    mpl.rcParams.update({'axes.unicode_minus':False,'font.size':11,'pdf.fonttype':42})
    df=pd.read_csv(folder/'folds.csv')
    all_scores=df[df.group=='all'].pivot(index=['dataset','series','fold'],columns='model',values='z_mae')
    x=all_scores[['v3.fallback','transfer.joint']].copy()
    x['gain_pct']=100*(1-x['transfer.joint']/x['v3.fallback'])
    x.to_csv(folder/'paired_folds.csv')
    fg='#18324B'
    green='#087F78'
    red='#C05D36'
    fig,ax=plt.subplots(figsize=(10,5.2))
    fig.subplots_adjust(left=.13,right=.77,bottom=.21,top=.81)
    fig.text(.028,.92,'联合校正与原五分支的逐划分对比',fontsize=17,color=fg,weight='bold')
    fig.text(.028,.855,'每个圆点代表一个划分。菱形按两种方法的平均 zMAE 计算相对降幅。',color='#516478')
    ax.axvline(0,color='#698197',linewidth=1)
    ax.set_axisbelow(True)
    ax.grid(axis='x',color='#E4EAF0')
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=8,colors=fg)
    ax.set_yticks(range(5),SHORT)
    ax.set_ylim(4.5,-.5)
    ax.set_xlabel('相对降幅（%）    向左为误差增加，向右为误差下降',color=fg,labelpad=10)
    for pos,label in [(1.04,'平均降幅'),(1.22,'改善数')]:
        ax.text(pos,1.03,label,transform=ax.transAxes,ha='center',color=fg)
    for i,ds in enumerate(ORDER):
        subset=x.loc[ds]
        a=subset.gain_pct.sort_values().to_numpy()
        improvement=100*(1-subset['transfer.joint'].mean()/subset['v3.fallback'].mean())
        # Repeating vertical offsets only prevent overlaps.
        jitter=np.resize([-.11,.12,-.21,.22,.03],len(a))
        ax.scatter(a,i+jitter,c=np.where(a>=0,green,red),s=34,alpha=.82,edgecolors='white',lw=.45)
        ax.scatter(improvement,i,marker='D',color=fg,s=68,edgecolors='white',lw=.8,zorder=3)
        ax.text(1.04,i,f'{improvement:+.2f}%',transform=ax.get_yaxis_transform(),
                ha='center',va='center',color=green if improvement>=0 else red)
        ax.text(1.22,i,f'{(a>0).sum()} / {len(a)}',transform=ax.get_yaxis_transform(),
                ha='center',va='center',color=fg)
    fig.text(.028,.028,'CG20 和 CG30 为两个服务组。Humas 与 MicroSS 各来自一条业务序列，多个划分不代表多个独立服务。',fontsize=9,color='#516478')
    for ext in ['png','pdf']:
        fig.savefig(folder/f'paired.{ext}',dpi=165)
    plt.close(fig)


if __name__=='__main__':
    render(OUT)
