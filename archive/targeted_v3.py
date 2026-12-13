# /// script
# requires-python = ">=3.11"
# dependencies = ["torch>=2.6","lightgbm==4.6.0","numpy==2.4.6"]
# ///
"""Additional retrieval and tree baselines. Single CPU thread per worker."""
import os
for key in ('VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from datasets import DAY,HORIZON as H,check_files,mqps,humas,micross
from adaptive import external
from forecast import make_windows
from kae import dtw
import torch
from torch import nn
import sys

ROOT=Path(__file__).resolve().parent/'results'/'v3'
CACHE=ROOT/'cache'
SEEDS=(42,7,2026)
PERIODS=(4,2,1)
L=96


def jobs():
    check_files()
    for s in [*humas(),*mqps(),*micross(),*external(),*external(True)]:
        day=48 if s.dataset.startswith('ChronoGraph') else DAY
        for i,split in enumerate(s.splits,1):
            yield s,i,split,day


def pool(x,g):
    return x.reshape(len(x),-1,g).mean(-1)


def retrieval(w):
    """Univariate RAFT. Pearson correlation over pooled keys. Blocked top-k.
    Train dictionary only. Exclude train samples with overlapping support.
    """
    idx=np.flatnonzero(w.train|w.validation|w.test)
    count=int(w.train.sum())
    x=torch.tensor(w.history[idx,-L:],dtype=torch.float32)
    target=torch.tensor(w.target[w.train],dtype=torch.float32)
    times=torch.tensor(w.origins[w.train])
    future=[]
    for g in PERIODS:
        q=pool(x,g)
        q=nn.functional.normalize(q-q.mean(1,keepdim=True),dim=1)
        y=pool(target,g)
        y=y-y[:,-1:]
        pieces=[]
        for i in range(0,len(x),256):
            block=q[i:i+256]@q[:count].T
            if i<count:
                a=times[i:i+256]
                block[:len(a)].masked_fill_((a[:,None]-times).abs()<L+H,-torch.inf)
            sim,ids=block.topk(20,dim=1)
            if not torch.isfinite(sim).all():
                raise ValueError("Insufficient disjoint keys")
            pieces.append((torch.softmax(sim/.1,1)[:,:,None]*y[ids]).sum(1))
        future.append(torch.cat(pieces))
    return x,future,target


class RAFT(nn.Module):
    """CPU shape adaptation of archon159/RAFT models/RAFT.py."""
    def __init__(self):
        super().__init__()
        self.local=nn.Linear(L,H)
        self.heads=nn.ModuleList([nn.Linear(H//g,H) for g in PERIODS])
        self.final=nn.Linear(2*H,H)

    def forward(self,x,values):
        level=x[:,-1:]
        local=self.local(x-level)
        retrieved=sum(head(v) for head,v in zip(self.heads,values))
        return level+self.final(torch.cat((local,retrieved),1))


def raft(w,inputs,seed):
    torch.manual_seed(seed)
    x,values,y=inputs
    n=len(y)
    nv=int(w.validation.sum())
    truth=torch.tensor(w.target[w.validation],dtype=torch.float32)
    m=RAFT()
    opt=torch.optim.Adam(m.parameters(),lr=.002)
    best=np.inf
    for epoch in range(1,41):
        for idx in torch.randperm(n).split(128):
            pred=m(x[idx],[v[idx] for v in values])
            loss=nn.functional.mse_loss(pred,y[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        with torch.no_grad():
            v=m(x[n:n+nv],[v[n:n+nv] for v in values])
            score=(v-truth).abs().mean().item()
            if score<best:
                best=score
                chosen=epoch
                state={k:a.clone() for k,a in m.state_dict().items()}
            if epoch-chosen>=6:
                break
    m.load_state_dict(state)
    with torch.no_grad():
        return m(x[n:],[v[n:] for v in values]).numpy(),chosen


def trees(w,day):
    import lightgbm as lgb
    # Direct horizon-wise prediction, relative to the most recent 3-bin level.
    level=w.recent[:,:3].mean(1)
    now=w.history[:,-24:]
    delta=w.paths-w.levels[:,:,None]
    phase=2*np.pi*w.origins/day
    common=np.column_stack((now-level[:,None],level,np.diff(now[:,-8:]),
                            w.levels-level[:,None],w.prefixes.reshape(len(now),-1),
                            np.sin(phase),np.cos(phase)))
    out=[]
    iterations=[]
    for h in range(H):
        x=np.column_stack((common,delta[:,:,h],delta[:,:,h].mean(1),delta[:,:,h].std(1),
                           delta[:,:,:h+1].mean(2),w.paths[:,:,h]))
        y=w.target[:,h]-level
        train=lgb.Dataset(x[w.train],label=y[w.train])
        valid=lgb.Dataset(x[w.validation],label=y[w.validation],reference=train)
        model=lgb.train(dict(objective='regression',metric='l1',learning_rate=.07,
                        num_leaves=15,min_data_in_leaf=18,max_bin=63,num_threads=1,
                        deterministic=True,force_col_wise=True,seed=42,verbosity=-1),
                        train,num_boost_round=180,valid_sets=[valid],
                        callbacks=[lgb.early_stopping(18,verbose=False)])
        use=w.validation|w.test
        out.append(model.predict(x[use],num_threads=1)+level[use])
        iterations.append(model.best_iteration)
    return np.stack(out,1),iterations


def neighbors(w,day):
    # Global training-only Euclidean KNN on 24-bin level-centered windows.
    use=w.validation|w.test
    level=w.recent[:,:3].mean(1)
    x=torch.tensor(w.history[:,-24:]-level[:,None],dtype=torch.float32)
    keys=x[w.train]
    delta=w.target[w.train]-level[w.train,None]
    choices=[]
    for batch in x[use].split(256):
        ids=torch.cdist(batch,keys).topk(20,largest=False).indices.numpy()
        choices.append(np.stack([delta[ids[:,:k]].mean(1) for k in (1,5,10,20)]))
    def choose(f):
        error=np.abs(f[:,:w.validation.sum()]-w.target[w.validation]).mean((1,2))
        i=error.argmin()
        return f[i],(1,5,10,20)[i]
    knn,k=choose(np.concatenate(choices,1)+level[use][None,:,None])
    # DTW with a fixed local search around three preceding daily anchors.
    origins=w.origins[use]
    radius=max(3,day//48)
    offsets=(-day*np.arange(1,4)[:,None]+np.arange(-radius,radius+1)).ravel()
    pieces=[]
    for t in np.array_split(origins,max(1,len(origins)//512)):
        ends=t[:,None]+offsets
        assert ends.min()>=11 and np.all(ends+H<=t[:,None])
        past=w.filled[ends[:,:,None]+np.arange(-11,1)]
        query=w.filled[t[:,None]+np.arange(-11,1)]
        base=query[:,-3:].mean(1)
        anchor=past[:,:,-3:].mean(2)
        cost=dtw(query-base[:,None],past-anchor[:,:,None])
        futures=w.filled[ends[:,:,None]+np.arange(1,H+1)]-anchor[:,:,None]
        nearest=np.take_along_axis(futures,cost.argsort(1)[:,:,None],axis=1)
        pieces.append(np.stack([nearest[:,:m].mean(1)+base[:,None] for m in (1,5,10,20)]))
    dynamic,k2=choose(np.concatenate(pieces,1))
    return dict(knn=knn,dtw_knn=dynamic,knn_k=k,dtw_k=k2)


def worker(args):
    job,part=args
    s,i,split,day=job
    torch.set_num_threads(1)
    w=make_windows(s.values,split,day)
    d={}
    if part=='tree':
        d['lightgbm'],d['tree_rounds']=trees(w,day)
    if part=='retrieval':
        d.update(neighbors(w,day))
        inputs=retrieval(w)
        for seed in SEEDS:
            d[f'raft_{seed}'],d[f'epoch_{seed}']=raft(w,inputs,seed)
    path=CACHE/f"{s.dataset}_{s.name}_{i}_{part}.npz"
    tmp=path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,origins=w.origins[w.validation|w.test],**d)
    tmp.replace(path)
    return path.stem


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    # On macOS, pass the PyTorch wheel's OpenMP runtime to spawned workers.
    omp=Path(torch.__file__).resolve().parent/'lib'
    if sys.platform=='darwin' and (omp/'libomp.dylib').is_file():
        os.environ['DYLD_LIBRARY_PATH']=os.pathsep.join(
            filter(None,(str(omp),os.environ.get('DYLD_LIBRARY_PATH'))))
    CACHE.mkdir(parents=True,exist_ok=True)
    work=[(j,part) for j in jobs() for part in ('tree','retrieval')
          if not args.resume or not (CACHE/f'{j[0].dataset}_{j[0].name}_{j[1]}_{part}.npz').exists()]
    with ProcessPoolExecutor(args.workers) as pool_executor:
        for key in pool_executor.map(worker,work):
            print(key,flush=True)
