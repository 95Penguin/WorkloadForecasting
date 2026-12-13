# /// script
# requires-python = ">=3.11"
# dependencies = ["matplotlib>=3.9","numpy==2.4.6"]
# ///
"""Reproducible figures, PNG previews and vector PDFs. No external chart assets."""
from pathlib import Path
import csv
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.lines import Line2D
from mechanisms_v3 import ROOT,CACHE
from datasets import mqps
from forecast import make_windows

DEST=ROOT/'figures'
DS=['MQPS','Humas','MicroSS','ChronoGraph','ChronoGraph30']
NAMES=['MQPS','Humas','MicroSS','CG 20','CG 30']
INK='#142D44'
GREY='#47647C'
C=['#006C73','#D06A2D','#3874BA','#994476','#8E7600']
BRANCH=['昨日同期','三日均值','三日变化量','无匹配回归','多尺度匹配']
for file in ['/System/Library/Fonts/Hiragino Sans GB.ttc','/System/Library/Fonts/STHeiti Light.ttc']:
    if Path(file).exists():
        fm.fontManager.addfont(file)
        mpl.rcParams['font.family']=fm.FontProperties(fname=file).get_name()
        break
mpl.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,
    'axes.spines.left':False,'axes.edgecolor':'#B5C8D0','text.color':INK,'xtick.color':GREY,
    'ytick.color':GREY,'axes.labelcolor':GREY,'axes.titlecolor':INK,'axes.unicode_minus':False,
    'pdf.fonttype':42})


def read(name):
    with (ROOT/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))


def setup(title,subtitle,r=1,c=2,h=5.5):
    fig,axes=plt.subplots(r,c,figsize=(13,h),squeeze=False)
    fig.subplots_adjust(left=.07,right=.97,top=1-1.45/h,bottom=.72/h,wspace=.26,hspace=.58)
    fig.text(.045,1-.43/h,title,fontsize=19,weight='bold')
    fig.text(.045,1-.78/h,subtitle,fontsize=11,color=GREY)
    for ax in axes.flat:
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#E3EBEF')
        ax.tick_params(length=0,pad=6)
    return fig,axes.ravel()


def save(fig,name,note):
    fig.text(.045,.16/fig.get_figheight(),note,color=GREY,fontsize=9)
    DEST.mkdir(exist_ok=True,parents=True)
    for ext in ['png','pdf']:
        fig.savefig(DEST/(name+'.'+ext),dpi=170,facecolor='white')
    plt.close(fig)


def motivating():
    rr=read('motivation')
    fig,(a,b)=setup('日周期强度与历史变化量的可迁移性','每个点对应一个训练划分。右图比较前段相似时，两条历史轨迹在后续 12 步分歧大小与直接迁移误差的关系。')
    a.set_title('训练段相隔一天的相关系数',loc='left')
    b.set_title('高分歧组误差 ÷ 低分歧组误差',loc='left')
    for i,d in enumerate(DS):
        rs=[r for r in rr if r['dataset']==d]
        y=np.array([float(r['daily_r']) for r in rs])
        a.scatter(i+np.linspace(-.13,.13,len(y)),y,color=C[i],s=28,alpha=.72)
        a.plot([i-.21,i+.21],[np.median(y)]*2,lw=2.5,color=INK)
        for j,(k1,k2) in enumerate([('low_error','high_error'),('proxy_low','proxy_high')]):
            vals=np.array([[float(r[k1]),float(r[k2])] for r in rs])
            vals=vals[np.isfinite(vals).all(1)]
            ratio=vals[:,1].mean()/vals[:,0].mean()
            x=i+(-.18 if j==0 else .18)
            b.bar(x,ratio,width=.33,color=[C[0],C[1]][j],label=['原分组','控制波动和相似度后'][j] if i==0 else None)
            b.text(x,ratio+.04,f'{ratio:.2f}',ha='center',fontsize=9)
    a.set_ylim(min(a.get_ylim()[0],0),1.06)
    b.set_ylim(0,b.get_ylim()[1]*1.25)
    b.axhline(1,ls='--',color=GREY,lw=1)
    b.legend(frameon=False,ncol=2,loc='upper left',fontsize=10)
    for ax in [a,b]: ax.set_xticks(range(5),NAMES)
    save(fig,'01_motivation','CG 20、CG 30 为两组 ChronoGraph 服务。黑线为中位数。右图只统计两组均有数据的划分。直接迁移误差不等同于完整模型误差。')


def time_example():
    # Preselected by file order. Both examples chosen from similar histories
    # near within-group median disagreement, without looking at future errors.
    s=next(mqps())
    w=make_windows(s.values,s.splits[0])
    now=w.recent-w.recent[:,:3].mean(1,keepdims=True)
    past=w.prefixes-w.levels[:,:,None]
    d=np.abs(now[:,None]-past).mean(2)
    order=d.argsort(1)[:,:2]
    second=np.sort(d,1)[:,1]
    close=second<=np.quantile(second[w.train],.25)
    deltas=np.take_along_axis(w.paths-w.levels[:,:,None],order[:,:,None],1)
    spread=np.abs(deltas[:,0]-deltas[:,1]).mean(1)
    high=spread>np.median(spread[w.train&close])
    fig,axes=setup('当两段历史都与现在相似，后续会怎样？','MQPS · app0 · 第一折。所有轨迹均扣除各自最近 15 分钟均值，纵轴为训练标准差单位。')
    for j,ax in enumerate(axes):
        use=np.flatnonzero(close&w.test&(high==j))
        i=use[np.argmin(np.abs(spread[use]-np.median(spread[use])))]
        when=str(s.start+np.timedelta64(int(w.origins[i]*5),'m')).replace('T',' ')
        ax.axvline(0,color=GREY,ls='--',lw=1)
        for m,k in enumerate(order[i]):
            y=np.r_[past[i,k,::-1],deltas[i,m]]
            ax.plot(np.arange(-7,13)*5,y,linewidth=2,color=C[m],label=f'前 {k+1} 天')
        ax.plot(np.arange(-7,13)*5,np.r_[now[i,::-1],w.target[i]-w.recent[i,:3].mean()],color=INK,lw=2,label='当前真实轨迹')
        ax.set_title(['低分歧','高分歧'][j]+'   '+when,loc='left')
        ax.set_xlabel('相对预测时刻的分钟数')
        ax.legend(frameon=False,fontsize=9,ncol=3,loc='upper left')
    lim=max(abs(v) for ax in axes for v in ax.get_ylim())
    for ax in axes: ax.set_ylim(-lim*1.05,lim*1.45)
    save(fig,'02_examples','0 分钟右侧的当前真实轨迹仅用于事后评价。各组选择历史分歧最接近本组中位数的样本，未按预测误差挑选。')


def traces():
    rr=[r for r in read('daily_trace') if r['dataset']=='Humas' and r['group']=='3']
    days=np.array([int(r['day']) for r in rr])
    fig,(a,b)=setup('同一服务中的预测误差与权重如何变化','Humas · MS0 · 预测第 9 至 12 步。按测试日汇总，竖线区分三次独立拟合。',2,1,7.4)
    for ax,title,key in [(a,'各分支当日 zMAE','mae'),(b,'各分支当日平均权重','weight')]:
        for j,label in enumerate(BRANCH):
            ax.plot(days,[float(r[f'{key}_{j}']) for r in rr],label=label,lw=1.7,color=C[j])
        ax.set_title(title,loc='left')
        for pos in [56.5,70.5]:ax.axvline(pos,lw=.9,color=GREY,ls='--')
        ax.set_xlim(days.min(),days.max())
    a.legend(ncol=5,frameon=False,fontsize=9)
    b.set_xlabel('序列第几天')
    save(fig,'03_feedback','权重由已经到期的误差更新。日均权重与当日误差仅展示共变关系，不用于判定因果。')


def sensitivity():
    rr=read('sensitivity')
    fig,axs=setup('参数变化对测试误差的影响','每条线与同数据集的默认设置比较。正值代表 zMAE 变大，所有曲线均为单因素扫描。',2,3,8.6)
    for ax,(factor,default,title,order) in zip(axs,[
        ('beta','24','外层温度系数',None),('groups','3','预测步长分组数',None),
        ('decay','24','外层误差半衰期（小时）',None),('radius','30','时间搜索半径（分钟）',None),
        ('days','3','候选历史天数',None),('scales','all','匹配尺度组合',['short','medium','long','pair','all'])]):
        for i,d in enumerate(DS):
            v={r['setting']:float(r['z_mae']) for r in rr if r['factor']==factor and r['dataset']==d}
            labels=order or sorted(v,key=int)
            ax.plot([int(x) for x in labels] if not order else range(5),
                    [100*(v[k]/v[default]-1) for k in labels],marker='o',ms=3,lw=1.5,color=C[i],label=NAMES[i])
        if order:ax.set_xticks(range(5),['短','中','长','短长','全部'])
        ax.axhline(0,color=GREY,lw=.7)
        ax.set_title(title,loc='left')
        ax.set_ylabel('相对变化 %')
    fig.legend(handles=axs[0].lines[:5],labels=NAMES,loc='upper right',bbox_to_anchor=(.975,.9),ncol=5,frameon=False,fontsize=9)
    save(fig,'04_sensitivity','尺度比较关闭偏移搜索。历史天数实验使用共同七天预热，剔除训练期不足七天的一折。ChronoGraph 仅测试 0、30、60 分钟半径。')


def main():
    motivating()
    time_example()
    traces()
    sensitivity()


if __name__=='__main__':
    main()
