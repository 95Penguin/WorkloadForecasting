"""Create vector figures, source tables and rule-selected case studies."""
import os
from pathlib import Path
from utils.protocol import ROOT
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.cache/mpl'))
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import ScalarFormatter
import pandas as pd
import numpy as np
R=ROOT/'results'
D=R/'v13'
OUT=R/'v14'
OUT.mkdir(exist_ok=True)
INK='#18344C'
TEAL='#07796E'
BLUE='#365F9C'
ORANGE='#B34F21'
GREY='#536B78'
GROUPS=['MQPS','Humas','MicroSS','ChronoGraph','ChronoGraph30']
LABELS=['MQPS','Humas','MicroSS','CG20','CG30']
mpl.rcParams.update({'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,
 'axes.spines.left':False,'axes.spines.bottom':False,'font.size':10,'axes.labelcolor':INK,
 'xtick.color':GREY,'ytick.color':GREY,'text.color':INK,'axes.titlecolor':INK,'axes.titleweight':'bold',
 'legend.frameon':False,'axes.axisbelow':True,'axes.grid':False,'xtick.major.size':0,'ytick.major.size':0})


def save(fig,name):
    for ext in ['pdf','png']:
        fig.savefig(OUT/(name+'.'+ext),dpi=195,bbox_inches='tight',pad_inches=.15)
    plt.close(fig)


def architecture():
    fig,ax=plt.subplots(figsize=(12,4.4))
    ax.set(xlim=(0,12),ylim=(0,4.4))
    ax.axis('off')
    def box(x,y,w,h,txt,tint,edge):
        obj=FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.035,rounding_size=.09',
                           lw=1.1,ec=edge,fc=tint)
        ax.add_patch(obj)
        ax.text(x+w/2,y+h/2,txt,ha='center',va='center',linespacing=1.36,fontsize=9.6)
    def arrow(points):
        xs,ys=zip(*points)
        ax.plot(xs[:-1],ys[:-1],color=GREY,lw=1.1)
        ax.annotate('',xy=points[-1],xytext=points[-2],arrowprops=dict(arrowstyle='-|>',color=GREY,lw=1.1))
    def normal(x,y,w,h,t): box(x,y,w,h,t,'#EFF4F7','#92AABB')
    def branch(x,y,w,h,t): box(x,y,w,h,t,'#E7F6F4',TEAL)
    def feedback(x,y,w,h,t): box(x,y,w,h,t,'#FFF1E8',ORANGE)
    normal(.08,1.8,1.5,.86,'Observed load\nthrough time t')
    normal(2.02,3.22,2,.78,'Local regression\nlast 24 samples')
    normal(2.02,1.43,2,1.14,'Same-time prefixes\n8 samples each\nup to 7 days')
    branch(4.4,1.43,1.72,1.14,'Shared features\nTwo date scores')
    branch(6.56,2.12,1.86,.7,'Absolute levels')
    branch(6.56,1.12,1.86,.7,'Aligned changes')
    feedback(6.56,.05,1.86,.67,'Matured errors')
    feedback(8.92,1.39,1.82,1.6,'Lead-wise weights\n+\nspread adjustment')
    normal(11.08,1.68,.82,.97,'12-step\noutput')
    arrow([(1.62,2.26),(1.8,2.26),(1.8,3.61),(1.99,3.61)])
    arrow([(1.62,2.04),(1.99,2.04)])
    arrow([(4.05,3.61),(9.83,3.61),(9.83,3.02)])
    arrow([(4.05,2),(4.37,2)])
    arrow([(6.16,2.25),(6.52,2.47)])
    arrow([(6.16,1.75),(6.52,1.47)])
    arrow([(8.46,2.47),(8.89,2.47)])
    arrow([(8.46,1.47),(8.89,1.72)])
    arrow([(8.46,.385),(9.83,.385),(9.83,1.35)])
    arrow([(10.78,2.17),(11.05,2.17)])
    ax.text(2.0,.42,'Each lead updates only when its target is observed.',color=GREY,fontsize=9)
    save(fig,'01_method')


def sensitivity():
    z=pd.read_csv(R/'v12/means.csv').query("group=='all'").pivot(index='dataset',columns='model',values='z_mae')
    fig,axes=plt.subplots(1,3,figsize=(11.2,3.45))
    fig.subplots_adjust(bottom=.28,wspace=.24)
    for a,(cols,x,title) in zip(axes,[(['days3','days5','full'],[3,5,7],'Historical days'),
                         (['prefix4','full','prefix16'],[4,8,16],'Prefix length (steps)'),
                         (['hours3','full','hours12'],[3,6,12],'Feedback half-life (h)')]):
        a.axhline(0,color='#8599A5',lw=.9)
        for ds,label,col,mark in zip(GROUPS,LABELS,[TEAL,BLUE,ORANGE,'#8760A8','#AB7A04'],'os^Dv'):
            a.plot([0,1,2],100*(z.loc[ds,cols].values/z.loc[ds,'full']-1),color=col,
                   marker=mark,label=label,linewidth=1.5,markersize=4)
        a.set_xticks([0,1,2],x)
        a.set_xlim(-.15,2.15)
        a.set_xlabel(title)
        a.grid(axis='y',color='#E3EBEE')
    axes[0].set_ylabel('Change in zMAE vs. default (%)')
    fig.legend(*axes[0].get_legend_handles_labels(),ncol=5,loc='lower center')
    save(fig,'02_sensitivity')


def gains(tables):
    z=pd.read_csv(tables/'pairs.csv').query("dataset=='CGnew'").set_index(['protocol','reference'])
    labels=[('warm','select','Validation-selected readout'),('warm','single','Shared ranking'),
            ('warm','no_tilt','Without spread correction'),('warm','rule','Validation-selected distance'),
            ('warm','pooled','Joint candidate pool'),('cold','tree_delta','LightGBM + change'),
            ('cold','saraf','SARAF adaptation')]
    fig,ax=plt.subplots(figsize=(9.3,3.8))
    ax.axvline(0,color=GREY,lw=1)
    ax.grid(axis='x',color='#E3EBEE')
    ax.set_yticks(range(len(labels)),[c for a,b,c in labels])
    ax.set_ylim(len(labels)-.5,-.65)
    for j,(protocol,model,_) in enumerate(labels):
        a=z.loc[(protocol,model)]
        col=TEAL if protocol=='warm' else BLUE
        ax.hlines(j,a.lo,a.hi,color=col,lw=2.3)
        ax.plot(a.z_mae,j,'o',color=col,ms=6)
        ax.plot(a['median'],j,marker='D',mec=INK,mfc='white',ms=4)
        ax.text(1.02,j,f'{a.z_mae:+.2f}%   {int(a.wins):3d}/240',transform=ax.get_yaxis_transform(),va='center',fontsize=9)
    ax.axhline(4.5,ls=':',color='#93A7AE')
    ax.set_xlabel('Reduction in mean zMAE (%)   •   Positive favors V9')
    ax.set_title('New services   /   Paired resampling intervals',loc='left',pad=12)
    ax.text(1.02,1.015,'Mean      Wins',transform=ax.transAxes,weight='bold',fontsize=9)
    ax.text(0,-.24,'Circles: mean reduction, 95% service bootstrap. Diamonds: median reduction. Teal: warm start. Blue: cold start.',
            transform=ax.transAxes,fontsize=8,color=GREY)
    save(fig,'03_new_services')


def cases(tables):
    df=pd.read_csv(tables/'folds.csv').query("dataset=='CGnew' and protocol=='warm'")
    scores=df.pivot(index='series',columns='model',values='z_mae')
    delta=100*(1-scores.v9/scores['select'])
    fig,axes=plt.subplots(1,2,figsize=(11,3.7))
    fig.subplots_adjust(bottom=.28,wspace=.23)
    rows=[]
    for ax,sign in zip(axes,[1,-1]):
        group=delta[sign*delta>0]
        for name in (group-group.median()).abs().sort_values().index:
            with np.load(D/'main'/f'CGnew_{name}_1.npz') as z:
                ix=np.arange(0,len(z['y']),12)
                v=z['v9_42']
                c=z['select_42']
                y=z['y']
                margin=(abs(y[ix]-c[ix])-abs(y[ix]-v[ix])).mean(1)
                pool=margin[margin*sign>0]
                if not len(pool):
                    continue
                j=ix[np.argmin(np.where(margin*sign>0,abs(margin-np.median(pool)),np.inf))]
                def raw(a): return a[j]*z['scale']+z['mean']
                vals=[raw(y),raw(v),raw(c)]
                for a,tag,col,marker in zip(vals,['Observed','V9','Validation choice'],[INK,TEAL,ORANGE],['o','s','^']):
                    ax.plot(np.arange(1,13)/2,a,marker=marker,label=tag,color=col,ms=3.6,lw=1.7)
                for h in range(12):
                    rows.append(dict(service=name,seed=42,origin=int(z['t'][j]),lead=h+1,group_gain=delta[name],
                       chosen=str(z['select_name_42']),actual=vals[0][h],v9=vals[1][h],selected=vals[2][h],
                       local_weight=z['weights'][j,h,0],level_weight=z['weights'][j,h,1],change_weight=z['weights'][j,h,2]))
                ax.set_title(('Improvement' if sign>0 else 'Failure')+f'   /   {name}',loc='left',pad=12)
                ax.set_xlabel('Forecast horizon (h)')
                ax.set_xticks([.5,1,2,3,4,5,6])
                ax.grid(axis='y',color='#E3EBEE')
                break
    axes[0].set_ylabel('Inbound load (original units)')
    fig.legend(*axes[0].get_legend_handles_labels(),ncol=3,loc='lower center')
    assert len(rows)==24
    pd.DataFrame(rows).to_csv(OUT/'case_points.csv',index=False)
    save(fig,'04_examples')


def coverage(tables):
    d=pd.read_csv(tables/'folds.csv').query("dataset=='CGnew' and protocol=='warm'")
    s=d.pivot(index='series',columns='model',values='z_mae')
    sel=pd.read_csv(tables/'choices.csv').query("dataset=='CGnew'")
    count=(sel['select']=='no_level').groupby(sel.series).sum()
    s['select_change_votes']=count
    s['group']=np.where(count==3,'Change',np.where(count==0,'Level','Mixed'))
    s['gain']=100*(1-s.v9/s['select'])
    s.to_csv(OUT/'service_effects.csv')
    fig,ax=plt.subplots(figsize=(9,3.2))
    offset=0
    for group,color in zip(['Level','Mixed','Change'],[BLUE,'#9075AF',TEAL]):
        g=s[s.group==group].gain.sort_values()
        ax.bar(np.arange(len(g))+offset,g,color=color,width=.92,label=f'{group} ({len(g)})')
        offset+=len(g)
    ax.axhline(0,color=INK,lw=.8)
    ax.set_xticks([])
    ax.set_ylabel('zMAE reduction (%)')
    ax.set_xlabel('Services grouped by validation readout and sorted by reduction')
    ax.legend(ncol=3,loc='lower left',bbox_to_anchor=(0,1))
    save(fig,'05_readouts')


if __name__=='__main__':
    import sys
    architecture()
    sensitivity()
    if '--design' not in sys.argv:
        tables=D/'verified'
        gains(tables)
        cases(tables)
        coverage(tables)
