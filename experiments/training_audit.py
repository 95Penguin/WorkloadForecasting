"""Pair the selected baseline scores with earlier versions on the same seeds and folds."""
import pandas as pd
from utils.protocol import OUT


def audit(folder=OUT):
    codes={'lstm':'lstm','linear':'linear','nlinear':'nlinear','dlinear':'dlinear',
           'cycle':'cyclenet','raft':'raft'}
    def raw(path):
        frame=pd.read_csv(path)
        frame=frame[frame.group=='all'].copy()
        frame['seed']=frame.seed.astype(str)
        return frame
    old2=raw(OUT.parent/'v2/metrics.csv')
    old3=raw(OUT.parent/'v3/metrics.csv')
    current=raw(folder/'metrics.csv')
    records=[]
    for m,old_name in codes.items():
        old=old3 if m=='raft' else old2
        keys=['dataset','series','fold','seed']
        fields=keys+['windows','z_mae']
        new=current.loc[current.model=='net.'+m,fields]
        before=old.loc[old.model==old_name,fields]
        table=new.merge(before,on=keys,how='left',validate='one_to_one',suffixes=('_new','_old'))
        assert (table.windows_new==table.windows_old).all()
        for dataset,sub in table.groupby('dataset'):
            a,b=sub.z_mae_new.mean(),sub.z_mae_old.mean()
            records.append(dict(model=m,dataset=dataset,runs=len(sub),old=b,new=a,
                                gain_pct=100*(1-a/b),runs_better=int((sub.z_mae_new<sub.z_mae_old).sum())))
    result=pd.DataFrame(records)
    result.to_csv(folder/'baseline_audit.csv',index=False)
    return result.pivot(index='model',columns='dataset',values='gain_pct')
