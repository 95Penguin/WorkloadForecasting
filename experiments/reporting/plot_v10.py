"""Plot paired zMAE gains and disagreement diagnostics from the verified tables."""
from utils.protocol import ROOT
import os
os.environ.setdefault("MPLCONFIGDIR",str(ROOT/".cache/mpl"))
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT=ROOT/'results/v10'
GROUPS=['MQPS','Humas','MicroSS','ChronoGraph','ChronoGraph30']
LABELS=['MQPS','Humas','MicroSS','CG20','CG30']


def main():
    mpl.rcParams.update({'pdf.fonttype':42,'font.size':10,'axes.spines.right':False,
        'axes.spines.left':False,'axes.spines.top':False,'axes.spines.bottom':False,
        'text.color':'#18334b','axes.labelcolor':'#18334b','xtick.color':'#41526a',
        'ytick.color':'#41526a'})
    pairs=pd.read_csv(OUT/'pairs.csv')
    pick=pairs.query("protocol=='warm' and group=='all' and candidate=='v9'")
    gaps=pd.read_csv(OUT/'strata_pairs.csv')
    gap=gaps.query("left=='high' and min_points==1").pivot(index='dataset',columns='branch',
        values='loss_rate_gap_pp').loc[GROUPS]
    fig,ax=plt.subplots(1,2,figsize=(11.4,4.4))
    fig.subplots_adjust(left=.083,right=.975,bottom=.24,top=.76,wspace=.29)
    for a,title in zip(ax,['A   Retrieval with the same candidate pool','B   When do historical forecasts lose?']):
        a.set_title(title,loc='left',fontsize=12,fontweight='bold',pad=36,color='#18334b')
        a.set_yticks(range(5),LABELS)
        a.set_ylim(4.5,-.5)
        a.tick_params(length=0,pad=5)
        a.set_axisbelow(True)
        a.grid(axis='x',color='#e1e8ec')
        a.axvline(0,color='#52677b',lw=.85)
    for j,(model,label,color) in enumerate([('val_choice','vs. validation-selected rule','#05796f'),
                                            ('single','vs. single head','#b4562e')]):
        y=pick[pick.reference==model].set_index('dataset').loc[GROUPS].z_mae_gain
        ax[0].barh(np.arange(5)+(j-.5)*.34,y,height=.28,label=label,color=color)
        for i,val in enumerate(y):
            ax[0].text(max(val,0)+.12,i+(j-.5)*.34,f'{val:.2f}',va='center',fontsize=8)
    ax[0].set_xlim(-.3,7.9)
    ax[0].set_xlabel('V9 reduction in mean zMAE (%)',labelpad=8)
    ax[1].set_xlim(-9,17)
    ax[1].set_xticks([-8,-4,0,4,8,12,16])
    for j,(branch,label,color) in enumerate([('level','Absolute level','#345b94'),('change','Aligned change','#b56220')]):
        ax[1].barh(np.arange(5)+(j-.5)*.34,gap[branch],height=.28,label=label,color=color)
    ax[1].set_xlabel('Excess loss frequency at high vs. low spread (pp)',labelpad=8)
    for a in ax:
        a.legend(loc='lower left',bbox_to_anchor=(-.025,1.02),frameon=False,ncol=2,
                 fontsize=9,handlelength=1.4,columnspacing=1.25,borderaxespad=0)
    fig.text(.02,.035,'Development folds only. Loss means higher absolute error than the local forecast. Spread thresholds come from validation.',fontsize=9,color='#516478')
    for ext in ['png','pdf']:
        fig.savefig(OUT/f'comparison.{ext}',dpi=145)
    plt.close(fig)


if __name__=='__main__':
    main()
