"""Build a separate ChronoGraph evaluation cohort, leaving both development sets intact."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[k]='1'
from pathlib import Path
import hashlib,json,csv,re
import numpy as np
from utils.datasets import Series,external,DATA
from utils.protocol import ROOT,jobs

OUT=ROOT/'results/v13'
FILE=DATA/'external'/'replication'/'chronograph.npz'
CLOCK=1735689600+1800*np.arange(4800)
EDGE=re.compile(rb'^  "([^"]+)->([^"]+)": \{')


def streams(path):
    with path.open('rb') as inp:
        for line in inp:
            m=EDGE.match(line)
            if m:
                if next(inp).strip()!=b'"requests_total": {':
                    raise ValueError('Unexpected layout')
                block=[b'{']
                for line in inp:
                    if line.startswith(b'    },'):
                        break
                    block.append(line)
                yield tuple(z.decode() for z in m.groups()),json.loads(b''.join(block)+b'}')


def build(raw):
    with (raw/'edges.csv').open() as handle:
        edges={(r['source'],r['target']) for r in csv.DictReader(handle)}
    total={}
    files=sorted(raw.glob('edge_features_part*.json'))
    assert len(files)==3
    for path in files:
        for edge,item in streams(path):
            edges.remove(edge)
            t=np.asarray(item['steps'])
            idx=np.argsort(t)[:len(CLOCK)]
            np.testing.assert_array_equal(t[idx],CLOCK)
            v=np.asarray(item['values'])[idx]
            assert np.isfinite(v).all() and v.min()>=0
            total.setdefault(edge[1],np.zeros(len(CLOCK)))[:] += v
        print(path.name,len(edges),flush=True)
    assert not edges
    active={k for k,x in total.items() if np.std(x[:2880])>1e-8 and (x[:2880]>0).mean()>=.5}
    old=list(external())+list(external(True))
    used={s.name for s in old}
    for s in old:
        np.testing.assert_allclose(s.values,total[s.name],rtol=1e-12,atol=1e-12)
    names=sorted(active-used)
    assert (len(total),len(active),len(used),len(names))==(405,290,50,240)
    FILE.parent.mkdir(exist_ok=True)
    np.savez_compressed(FILE,names=np.array(names),values=np.stack([total[k] for k in names]),time=CLOCK)
    (OUT/'manifest.json').write_text(json.dumps(dict(sha256=hashlib.sha256(FILE.read_bytes()).hexdigest(),
        protocol=hashlib.sha256((OUT/'protocol.md').read_bytes()).hexdigest(),excluded=sorted(used),
        names=names,services=len(names)),indent=2))
    print(len(names),'new services, no overlap')


def cohort():
    meta=json.loads((OUT/'manifest.json').read_text())
    assert meta['sha256']==hashlib.sha256(FILE.read_bytes()).hexdigest()
    assert meta['protocol']==hashlib.sha256((OUT/'protocol.md').read_bytes()).hexdigest()
    with np.load(FILE) as f:
        np.testing.assert_array_equal(f['time'],CLOCK)
        names=f['names'].tolist()
        values=f['values']
    assert names==meta['names'] and len(set(names))==240 and not set(names)&set(meta['excluded'])
    for name,x in zip(names,values):
        s=Series('CGnew',name,np.datetime64('2025-01-01T00:00'),x,((60,80,100),))
        yield s,1,s.splits[0],48


def key(job):
    return f'{job[0].dataset}_{job[0].name}_{job[1]}'


if __name__=='__main__':
    import sys
    build(Path(sys.argv[1]))
