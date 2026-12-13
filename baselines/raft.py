import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from utils.datasets import DAY, HORIZON as H


PERIODS = (4,2,1)


def pool(x,g):
    return x.reshape(len(x),-1,g).mean(-1)


def retrieval(w, length=96, k=20):
    """Univariate RAFT. Pearson correlation over pooled keys. Blocked top-k.
    Train dictionary only. Exclude train samples with overlapping support.
    """
    idx=np.flatnonzero(w.train|w.validation|w.test)
    count=int(w.train.sum())
    x=torch.tensor(w.history[idx,-length:],dtype=torch.float32)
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
                block[:len(a)].masked_fill_((a[:,None]-times).abs()<length+H,-torch.inf)
            sim,ids=block.topk(k,dim=1)
            if not torch.isfinite(sim).all():
                raise ValueError("Insufficient disjoint keys")
            pieces.append((torch.softmax(sim/.1,1)[:,:,None]*y[ids]).sum(1))
        future.append(torch.cat(pieces))
    return x,future,target


class RAFT(nn.Module):
    """CPU shape adaptation of archon159/RAFT models/RAFT.py."""
    def __init__(self, length=96):
        super().__init__()
        self.local=nn.Linear(length,H)
        self.heads=nn.ModuleList([nn.Linear(H//g,H) for g in PERIODS])
        self.final=nn.Linear(2*H,H)

    def forward(self,x,*values):
        level=x[:,-1:]
        local=self.local(x-level)
        retrieved=sum(head(v) for head,v in zip(self.heads,values))
        return level+self.final(torch.cat((local,retrieved),1))


