"""Check coverage of completed V11 and V13 runs, publish full and paired tables."""
from utils.protocol import ROOT
import numpy as np
import pandas as pd
from experiments.reporting.figures_v14 import OUT, R, D, TEAL, INK, GREY, BLUE, ORANGE, plt, save

CORE=['MQPS','Humas','MicroSS']
NAME={'v9':'V9','single':'Shared ranking','tree':'LightGBM','tree_delta':'LightGBM + change',
      'kae':'KAE-Informer','patch':'PatchTST','raft':'RAFT','saraf':'SARAF',
      'cycle':'CycleNet','lstm':'LSTM','linear':'Linear','dlinear':'DLinear','nlinear':'NLinear',
      'rule':'Selected distance'}
IDX=['dataset','series','fold']
SCORES=['z_mae','z_rmse','mae','rmse','wape','under']


def build():
    dest=R/'v11/full'
    v11=pd.read_csv(dest/'runs.csv').query("group=='all'").copy()
    assert set(v11.model)=={'tree7','v9','single','kae','patch','raft','cycle','lstm','linear','dlinear','nlinear'}
    assert len(v11.query("model in ['patch','kae'] and protocol=='raw'"))==150
    v11['model']=v11.model.replace('tree7','tree')
    v11=v11.rename(columns={'under_pct':'under','wape_pct':'wape'})
    v13=pd.read_csv(D/'verified/runs.csv')
    first=v11.groupby(IDX+['protocol','model'])[SCORES].mean()
    second=v13[v13.dataset.isin(CORE)].groupby(IDX+['protocol','model'])[SCORES].mean()
    ix=first.index.intersection(second.index)
    assert len(ix)==100
    np.testing.assert_allclose(first.loc[ix],second.loc[ix],rtol=2e-6,atol=1e-8)
    folds=pd.concat([first,second.loc[second.index.difference(ix)]]).sort_index()
    folds.to_csv(OUT/'five_minute_folds.csv')
    means=folds.groupby(level=['dataset','protocol','model']).mean()
    means.to_csv(OUT/'five_minute_means.csv')
    z=folds.xs('cold',level='protocol').z_mae.unstack()
    assert z.shape==(25,14) and z.notna().all().all()
    rows=[]
    for ds,g in z.groupby(level=0):
        for m in z.columns.drop('v9'):
            rows.append(dict(dataset=ds,reference=m,gain=100*(1-g.v9.mean()/g[m].mean()),
                      wins=(g.v9<g[m]).sum(),folds=len(g),median=100*(1-g.v9/g[m]).median()))
    pd.DataFrame(rows).to_csv(OUT/'five_minute_contrasts.csv',index=False)
    print(z.groupby(level=0).mean().T.round(6))
    print(means.xs('cold',level='protocol').z_rmse.unstack().T.round(6))
    print('negative count',v13.query("dataset=='CGnew' and model=='v9' and protocol=='warm'").negative_pct.mean())
    return z.groupby(level=0).mean()


def comparison(z):
    peers=['linear','nlinear','dlinear','cycle','lstm','patch','kae','raft','saraf',
           'tree','tree_delta','rule','single']
    assert set(peers)==set(z.columns)-{'v9'}
    pct=(100*(1-z[peers].rdiv(z.v9,axis=0))).T[CORE]
    fig,ax=plt.subplots(figsize=(7.1,6.0))
    im=ax.imshow(pct.values,aspect='auto',vmin=-60,vmax=60,cmap='BrBG')
    ax.set_xticks(range(3),CORE)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(peers)),[NAME[k] for k in peers])
    ax.tick_params(pad=7)
    ax.set_title('Cold start   /   V9 reduction in zMAE (%)',loc='left',pad=16)
    for i in range(len(peers)):
        for j in range(3):
            val=pct.iloc[i,j]
            ax.text(j,i,f'{val:+.2f}%',color=('white' if abs(val)>=33 else INK),va='center',ha='center')
    fig.colorbar(im,ax=ax,fraction=.05,pad=.04,extend='both')
    ax.text(0,-.07,'Positive favors V9. Color saturates at ±60%.',transform=ax.transAxes,fontsize=9,color=GREY)
    save(fig,'06_benchmarks')


def efficiency():
    e=pd.read_csv(D/'efficiency.csv').sort_values('parameters')
    assert len(e)==9
    fig,axes=plt.subplots(1,2,figsize=(10.5,4.25))
    fig.subplots_adjust(bottom=.18,wspace=.36)
    for ax,metric,title in zip(axes,['parameters','amortized_us'],['Fitted coefficients and parameters','Prepared-input inference (µs / window)']):
        ax.barh(np.arange(len(e)),e[metric],color=[TEAL if m=='v9' else BLUE for m in e.model],height=.56)
        ax.set_xscale('log')
        ax.set_xlim(e[metric].min()/2,e[metric].max()*7)
        ax.set_yticks(range(len(e)),[NAME[m] for m in e.model])
        ax.set_title(title,loc='left',pad=12,fontsize=11)
        ax.grid(axis='x',color='#E1E7EB')
        for i,v in enumerate(e[metric]):
            ax.text(v*1.09,i,(f'{int(v):,}' if metric=='parameters' else f'{v:.2f}'),va='center',fontsize=8)
    fig.text(.02,.025,'MQPS app0, fold 1, seed 42. CPU batch medians. Retrieval features are precomputed. V9 includes feedback updates.',fontsize=9,color=GREY)
    save(fig,'07_efficiency')


if __name__=='__main__':
    comparison(build())
    efficiency()
