"""Exploratory replay on previous development predictions only. No refitting."""
from pathlib import Path
import numpy as np
import pandas as pd
from models.calibration import matured

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/v14/selection_probe"


def combine(t, y, full, single, day):
    # Only labels with origin + lead <= t contribute. New accumulator at test start.
    decay = .5**(4/day)
    gain = matured(t, abs(y-full) - abs(y-single), decay)
    gap = matured(t, abs(full-single), decay)
    r = gain.sum(1,keepdims=True)/(gap.sum(1,keepdims=True)+1e-10)
    assert np.max(abs(r)) < 1.000001
    weight = .5 + .5*r.clip(-1,1)
    return full + weight*(single-full)


def replay():
    rows=[]
    for f in sorted((ROOT/'results/v13/main').glob('*.npz')):
        group=f.stem.split('_')[0]
        if group not in ['MQPS','Humas','MicroSS','ChronoGraph','ChronoGraph30']:
            continue
        day=48 if group.startswith('ChronoGraph') else 288
        with np.load(f) as z:
            t,y=z['t'],z['y']
            truth=y*z['scale']+z['mean']
            high=truth>z['peak']
            for seed in [42,7,2026]:
                a,b,c=[z[f'{k}_{seed}'] for k in ['v9','select','pooled']]
                pred=combine(t,y,a,b,day)
                cutoff=len(t)//2
                alt=y.copy()
                alt[t[:,None]+np.arange(1,13)>t[cutoff]]+=100
                np.testing.assert_allclose(combine(t,alt,a,b,day)[:cutoff+1],pred[:cutoff+1],rtol=0,atol=1e-12)
                methods=dict(v9=a,selected=b,pool=c,half=(a+b)/2,adaptive=pred)
                for k,q in methods.items():
                    def under(mask):
                        total=truth[mask].sum()
                        return 100*np.maximum((y-q)[mask],0).sum()*z['scale']/total if total>1e-9 else np.nan
                    rows.append(dict(group=group,fold=f.stem,method=k,seed=seed,
                        choice=str(z['select_name_'+str(seed)]),zmae=abs(q-y).mean(),
                        zrmse=np.sqrt(((q-y)**2).mean()),under=under(slice(None)),peak_under=under(high),
                        peak_zmae=abs(q-y)[high].mean() if high.any() else np.nan))
    df=pd.DataFrame(rows)
    assert len(df)==75*3*5 and df.fold.nunique()==75
    OUT.mkdir(exist_ok=True,parents=True)
    df.to_csv(OUT/'runs.csv',index=False)
    results=[]
    for metric in ['zmae','zrmse','under','peak_under','peak_zmae']:
        p=df.groupby(['group','fold','method'])[metric].mean().unstack().dropna()
        for group,g in p.groupby(level=0):
            for base in ['v9','half','selected','pool']:
                results.append(dict(group=group,metric=metric,baseline=base,baseline_mean=g[base].mean(),
                    adaptive_mean=g.adaptive.mean(),gain_pct=100*(1-g.adaptive.mean()/g[base].mean()),
                    wins=(g.adaptive<g[base]).sum(),n=len(g)))
    r=pd.DataFrame(results)
    r.to_csv(OUT/'comparison.csv',index=False)
    print(r.query("baseline=='v9'").pivot(index='group',columns='metric',values='gain_pct').round(3).to_string())
    print(r.groupby(['baseline','metric']).wins.sum().unstack())
    print(r.query("metric=='zmae' and baseline=='half'").to_string(index=False))
    print(r.query("metric=='peak_under' and baseline=='v9'").to_string(index=False))


if __name__=='__main__':
    replay()
