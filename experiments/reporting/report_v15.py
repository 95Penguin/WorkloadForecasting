"""Construct paper tables with one ChronoGraph dataset and separate time scopes."""
from experiments.study_v15 import OUT, N, pd, np
from pathlib import Path
import os
import hashlib
from zipfile import ZipFile,ZIP_DEFLATED

R=OUT.parent
SCORES=['z_mae','z_rmse','mae','rmse','wape','under']
KEY=['dataset','series','fold','model','protocol']


def group(df,keys):
    df=df[df.dataset!='CGnew'].copy()
    df['dataset']=df.dataset.replace('ChronoGraph30','ChronoGraph')
    assert not df.duplicated(keys+['series','fold']).any()
    a=df.groupby(keys)
    z=a[SCORES].mean()
    z['folds']=a.size()
    z['series_ids']=a.series.nunique()
    assert z.loc['ChronoGraph'].folds.eq(50).all()
    return z.reset_index()


def tables():
    raw=pd.read_csv(R/'v13/verified/folds.csv')
    other=pd.read_csv(R/'v14/five_minute_folds.csv')
    old=raw.query("dataset in ['ChronoGraph','ChronoGraph30'] and protocol=='cold'")
    combined=pd.concat([old,other.query("protocol=='cold'")])
    table=group(combined,['dataset','protocol','model'])
    table.to_csv(OUT/'baselines_cold.csv',index=False)
    group(raw.query("protocol=='warm'"),['dataset','protocol','model']).to_csv(OUT/'mechanisms_warm.csv',index=False)
    for n in [10,12]:
        d=pd.read_csv(R/f'v{n}/folds.csv').rename(columns={'under_pct':'under','wape_pct':'wape'})
        if n==12: d['protocol']='warm'
        group(d,['dataset','protocol','group','model']).to_csv(OUT/f'v{n}_merged.csv',index=False)
    # Reproduce the previous metrics and confirm cohort identities.
    z=raw.query("protocol=='warm' and model in ['select','v9','pooled']").set_index(KEY)
    previous=[]
    for scope in ['dev','review']:
        a=pd.read_csv(OUT/scope/'folds.csv')
        a['dataset']=a.source
        a['protocol']='warm'
        a=a.rename(columns={'method':'model','zmae':'z_mae','zrmse':'z_rmse'})
        previous.append(a[a.model.isin(['select','v9','pooled'])].set_index(KEY))
    check=pd.concat(previous)
    assert check.index.is_unique and len(check)==len(z)==945
    np.testing.assert_allclose(check.loc[z.index,SCORES],z[SCORES],rtol=1e-6,atol=1e-8)
    rows=[]
    for scope in N:
        a=pd.read_csv(OUT/scope/'folds.csv')
        for ds,v in a.groupby('dataset'):
            p=v.pivot(index=['series','fold'],columns='method',values='zmae')
            r=100*(1-p.B/p.v9)
            rows.append(dict(scope=scope,dataset=ds,folds=len(p),v9=p.v9.mean(),B=p.B.mean(),
                             gain=100*(1-p.B.mean()/p.v9.mean()),median=r.median(),
                             wins=(p.B<p.v9).sum(),ties=(p.B==p.v9).sum(),windows=v[v.method=='B'].windows.sum(),
                             peak_coverage=v[v.method=='B'].peak_under.notna().sum()))
    overview=pd.DataFrame(rows)
    overview.to_csv(OUT/'summary.csv',index=False)
    print(overview.round(5).to_string(index=False))
    order=['MQPS','Humas','MicroSS','ChronoGraph']
    for file,src in [('external',table),('ablation',pd.read_csv(OUT/'v12_merged.csv').query("group=='all'"))]:
        shared=src.pivot(index='model',columns='dataset',values=['z_mae','z_rmse'])
        shared=shared.reindex(columns=pd.MultiIndex.from_product([['z_mae','z_rmse'],order]))
        shared.columns=[' '.join(c) for c in shared.columns]
        shared.to_csv(OUT/f'paper_{file}.csv',na_rep='—')
    pd.concat([pd.read_csv(OUT/s/'means.csv').assign(scope=s) for s in N]).pivot(
        index='method',columns=['scope','dataset'],values='zmae').rename_axis(columns=[None,None]).to_csv(OUT/'paper_v15.csv')



def influence():
    from experiments.extend_v15 import FILE
    with np.load(FILE) as z:
        data=pd.DataFrame(z['values'],index=z['series'])
    tables=[]
    for tag,day in [('april',100),('late',148)]:
        d=pd.read_csv(OUT/tag/'folds.csv')
        z=d.pivot(index='series',columns='method',values='zmae')[['v9','B']].copy()
        assert z.index.equals(data.index)
        z['scope']=tag
        z['train_mean']=data.iloc[:,:60*48].mean(axis=1)
        z['train_std']=data.iloc[:,:60*48].std(axis=1,ddof=0)
        z['test_mean']=data.iloc[:,day*48:(day+20)*48].mean(axis=1)
        z['gain']=100*(1-z.B/z.v9)
        z['gain_without_service']=100*(1-(z.B.sum()-z.B)/(z.v9.sum()-z.v9))
        for r in d[d.method=='B'].itertuples():
            np.testing.assert_allclose(r.mae,z.loc[r.series,'train_std']*r.zmae,rtol=1e-6)
        tables.append(z)
    pd.concat(tables).to_csv(OUT/'influence.csv')
    os.environ.setdefault('MPLCONFIGDIR',str(R.parent/'.cache/mpl'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,
                         'axes.spines.left':False,'axes.spines.bottom':False,'axes.axisbelow':True,
                         'font.size':10,'text.color':'#18344c','axes.labelcolor':'#18344c'})
    fig,axes=plt.subplots(1,2,figsize=(10.4,4.3),sharey=True)
    fig.subplots_adjust(bottom=.24,top=.75,wspace=.13)
    for ax,q,label in zip(axes,tables,['Apr 11–30','May 29–Jun 17']):
        a=q.gain.sort_values()
        gain=100*(1-q.B.mean()/q.v9.mean())
        ax.bar(np.arange(len(a)),a,width=1,color=np.where(a>=0,'#07796e','#bc5026'),lw=0)
        ax.axhline(0,color='#18344c',lw=.8)
        ax.set_title(label+'   /   '+str((a>0).sum())+' of 290 improved',loc='left',pad=24,weight='bold',fontsize=11)
        ax.text(0,1.035,f'Median {a.median():+.2f}%     Reduction in mean zMAE {gain:+.2f}%',transform=ax.transAxes,fontsize=9.3)
        ax.set_xlim(-1,290)
        ax.grid(axis='y',color='#dfe7ec')
        ax.tick_params(length=0)
        ax.set_xticks([])
        ax.set_xlabel('Services ordered by relative improvement',labelpad=8)
    axes[0].set_ylabel('V15-B reduction in zMAE vs. V9 (%)')
    fig.text(.06,.046,'Each bar represents one service. Positive favors V15-B. The same 290 services appear in both periods.',fontsize=9)
    for ext in ('png','pdf'):
        fig.savefig(OUT/('temporal.'+ext),dpi=160,bbox_inches='tight',pad_inches=.15)
    plt.close(fig)


def package():
    target=R/'paper_v15.zip'
    with ZipFile(target.with_suffix('.tmp'),'w',compression=ZIP_DEFLATED) as z:
        for f in sorted(OUT.rglob('*')):
            if f.suffix in ('.csv','.png','.pdf','.md','.sha256'):
                z.write(f,f.relative_to(R))
        for f in [Path(__file__).resolve(),*sorted((R.parent/'experiments').glob('*_v15.py')),R.parent/'experiments/selection_probe.py',
                  R.parent/'models/selection_v15.py',R.parent/'tests/test_selection_v15.py']:
            z.write(f,Path('code')/f.relative_to(R.parent))
    with ZipFile(target.with_suffix('.tmp')) as z:
        assert z.testzip() is None and 'v15/report.md' in z.namelist()
        print(len(z.namelist()),'files')
    target.with_suffix('.tmp').replace(target)


if __name__=='__main__':
    import sys
    for line in (OUT/'protocol.sha256').read_text().splitlines():
        digest,name=line.split()
        assert hashlib.sha256((R.parent/name).read_bytes()).hexdigest()==digest
    tables()
    influence()
    if '--package' in sys.argv: package()
