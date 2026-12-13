"""Train validation-selected neural baselines. CPU, one thread per worker."""
import os
for key in ('VECLIB_MAXIMUM_THREADS', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[key] = '1'
from utils.protocol import ROOT, OUT, jobs
os.environ.setdefault('MPLCONFIGDIR', str(ROOT/'.cache/mpl'))
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import time
import numpy as np
import torch
from torch.nn import functional as F
from utils.windows import make_windows
from baselines.linear import Linear, DLinear, NLinear
from baselines.lstm import LSTM
from baselines.cycle import CycleNet
from baselines.patch import PatchTST
from baselines.raft import RAFT, retrieval
from baselines.kae import KAE, prepare

MODELS = dict(linear=Linear, dlinear=DLinear, nlinear=NLinear, lstm=LSTM,
              cycle=CycleNet, patch=PatchTST, raft=RAFT, kae=KAE)
CONFIG = json.loads((ROOT/'configs/baselines.json').read_text())
FILES = [ROOT/'train.py', ROOT/'configs/baselines.json', ROOT/'data/SHA256SUMS']
for folder in ['baselines','utils','vendor/kae']:
    FILES.extend(sorted((ROOT/folder).rglob('*.py')))
VERSION = hashlib.sha256(b''.join(p.read_bytes() for p in FILES)).hexdigest()
CACHE = OUT/'neural'


def inputs(w, s, split, day, name, config):
    valid = w.train | w.validation | w.test
    if name == 'kae':
        return tuple(x[valid] for x in prepare(s,w,split[0]*day))
    if name == 'raft':
        x, paths, _ = retrieval(w, config['length'])
        return (x,*paths)
    return (torch.tensor(w.history[valid,-config['length']:], dtype=torch.float32),
            torch.tensor(w.origins[valid]))


def fit(name, config, seed, xs, y, n, nv, budget):
    torch.manual_seed(seed)
    np.random.seed(seed)
    t0 = time.perf_counter()
    kw = config.copy()
    lr = kw.pop('lr',.001)
    net = MODELS[name](**kw)
    opt = torch.optim.Adam(net.parameters(),lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=.5, patience=3)
    batch = budget['batch']
    best, trace = float('inf'), []
    for epoch in range(1,budget['epochs']+1):
        net.train()
        for idx in torch.randperm(n).split(batch):
            data = [a[idx] for a in xs]
            if name == 'kae':
                net.update(data,y[idx],opt)
            else:
                opt.zero_grad(set_to_none=True)
                F.mse_loss(net(*data),y[idx]).backward()
                opt.step()
        pred = predict(net,xs,n,n+nv,batch)
        error = F.l1_loss(pred,y[n:n+nv]).item()
        if not np.isfinite(error):
            raise ValueError(f'Non-finite validation loss for {name}')
        trace.append(error)
        scheduler.step(error)
        if error < best:
            best, chosen = error, epoch
            state = {k:v.detach().clone() for k,v in net.state_dict().items()}
        elif epoch-chosen >= budget['patience']:
            break
    net.load_state_dict(state)
    info = dict(config=config, best_epoch=chosen, epochs=epoch, val=best,
                params=sum(p.numel() for p in net.parameters()),
                seconds=time.perf_counter()-t0, history=trace)
    return net, info


@torch.no_grad()
def predict(net,xs,start,end,batch):
    net.eval()
    return torch.cat([net(*(x[i:min(i+batch,end)] for x in xs))
                      for i in range(start,end,batch)])


def run(job):
    (s,i,split,day), name, seed, resume = job
    torch.set_num_threads(1)
    key = f'{s.dataset}_{s.name}_{i}_{name}_{seed}'
    path = CACHE/(key+'.npz')
    if resume and path.exists():
        with np.load(path) as z:
            if str(z['version']) == VERSION:
                return key+' cached'
    w = make_windows(s.values,split,day)
    n,nv = int(w.train.sum()),int(w.validation.sum())
    y = torch.tensor(w.target[w.train|w.validation],dtype=torch.float32)
    trials = []
    data = None
    for c in CONFIG['grid'][name]:
        if data is None or name != 'kae':
            data = inputs(w,s,split,day,name,c)
        model, trial = fit(name,c,seed,data,y,n,nv,CONFIG)
        trials.append(trial)
        if trial['val'] == min(t['val'] for t in trials):
            winner, selected, selected_data = model,len(trials)-1,data
        print(key,c,trial['best_epoch'],round(trial['val'],6),flush=True)
    pred = predict(winner,selected_data,n+nv,len(data[0]),CONFIG['batch']).numpy()
    assert pred.shape == w.target[w.test].shape and np.isfinite(pred).all()
    tmp=path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp, pred=pred, origins=w.origins[w.test], version=VERSION,
                        selected=selected, trials=json.dumps(trials), seed=seed, model=name)
    tmp.replace(path)
    return key+' complete'


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--scope',choices=['pilot','core'],default='pilot')
    p.add_argument('--models',nargs='+',choices=MODELS,default=list(MODELS))
    p.add_argument('--seeds',nargs='+',type=int,default=[42])
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--resume',action='store_true')
    args=p.parse_args()
    CACHE.mkdir(parents=True,exist_ok=True)
    todo=[(j,m,r,args.resume) for j in jobs(args.scope) for m in args.models for r in args.seeds]
    with ProcessPoolExecutor(args.workers) as pool:
        for status in pool.map(run,todo):
            print(status,flush=True)
