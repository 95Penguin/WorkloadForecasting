"""Extract the same 290 services through day 168. Do not impute the May outage."""
from experiments.holdout_v13 import streams, cohort, external, DATA
from pathlib import Path
import csv
import numpy as np

FILE=DATA/'external'/'replication'/'extended.npz'


def extract(raw):
    old={s.name:s.values for s in [*external(),*external(True),*(job[0] for job in cohort())]}
    assert len(old)==290
    edges={(r['source'],r['target']) for r in csv.DictReader((raw/'edges.csv').open())}
    times=1735689600+np.arange(168*48)*1800
    valid=np.ones(len(times),bool)
    valid[5908:5967]=False
    result={name:np.zeros(valid.sum()) for name in old}
    for f in sorted(raw.glob('edge_features_part*.json')):
        for edge,series in streams(f):
            edges.remove(edge)
            if edge[1] not in old:
                continue
            t=np.asarray(series['steps'])
            idx=t.argsort()
            np.testing.assert_array_equal(t[idx],times[valid])
            v=np.asarray(series['values'])[idx]
            assert np.isfinite(v).all() and v.min()>=0
            result[edge[1]]+=v
        print(f.name,len(edges),flush=True)
    assert not edges
    names=sorted(old)
    x=np.full((len(names),len(times)),np.nan)
    for i,name in enumerate(names):
        x[i,valid]=result[name]
        np.testing.assert_allclose(x[i,:4800],old[name],rtol=1e-12,atol=1e-12)
    np.savez_compressed(FILE,series=names,values=x,clock=times,observed=valid)
    print('verified',x.shape)


if __name__=='__main__':
    import sys
    extract(Path(sys.argv[1]))
