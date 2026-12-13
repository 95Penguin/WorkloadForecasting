"""Small temporal encoders and an optional, out-of-fold calibration objective."""
import numpy as np
import torch
from torch import nn
from models.ranked_retrieval import Ranker, readout
from models.transfer import weights
from utils.windows import robust_ridge


def make_input(w, day, use):
    """[window, current + seven candidates, last eight points, most recent first]."""
    t=w.origins[use]
    end=t[:,None]-day*np.arange(8)
    idx=end[...,None]-np.arange(8)
    raw=w.filled[np.maximum(idx,0)]
    raw[end<7]=0.
    return torch.tensor(raw,dtype=torch.float32)


class TemporalDistance(nn.Module):
    """Shared convolution across dates, kernel 4, stride 2. Linear over unfolded
    patches implements Conv1d without allocating per-example convolution modules.
    """
    def __init__(self, centered):
        super().__init__()
        self.centered=centered
        self.filter=nn.Linear(4,4)

    def forward(self,x):
        if self.centered:
            x=x-x[...,:3].mean(-1,keepdim=True)
        code=nn.functional.silu(self.filter(x.unfold(-1,4,2)))
        return (code[:,1:]-code[:,:1]).abs().mean(2)


def scorer(n,hidden,outputs):
    return nn.Sequential(nn.Linear(n,hidden),nn.SiLU(),nn.Linear(hidden,outputs,bias=False))


class Siamese(nn.Module):
    """Raw shared encoder, or separate encoders on raw and centered inputs."""
    def __init__(self,split,plus):
        super().__init__()
        self.plus=plus
        self.split=split
        width=9 if plus else 4
        self.raw=TemporalDistance(False)
        if split:
            self.change=TemporalDistance(True)
            self.f=scorer(width,6,1)
            self.a=scorer(width,6,1)
        else:
            self.both=scorer(width,13,2)

    def forward(self,raw,hand,valid):
        def merge(distance):
            return torch.cat((distance,hand),-1) if self.plus else distance
        d=merge(self.raw(raw))
        if self.split:
            logits=torch.cat((self.f(d),self.a(merge(self.change(raw)))),dim=-1)
        else:
            logits=self.both(d)
        return logits.transpose(1,2).masked_fill(~valid[:,None,:],-1e9).log_softmax(-1)


def build(name):
    if name=='baseline_gain':
        return Ranker(2)
    return Siamese(name.startswith('split'),'plus' in name)


def gain_proxy(w,day):
    """Causal, fixed teacher for the loss only. No gradients through feedback.
    Use 5 chronological blocks and fit each local baseline on completed older
    targets only. Anchor calibration on the two simple three-day transfer rules.
    The first block is warm-up and contributes no auxiliary loss.
    """
    t=w.origins[w.train]
    y=w.target[w.train]
    x=np.column_stack((np.ones(len(t)),w.history[w.train,-24:]))
    blocks=np.array_split(np.arange(len(t)),5)
    base=np.zeros_like(y)
    for group in blocks[1:]:
        old=t+y.shape[1]<t[group[0]]
        if old.sum()<25:
            raise ValueError('Need enough matured training labels')
        for h in range(y.shape[1]):
            base[group,h]=x[group]@robust_ridge(x[old],y[old,h],.001)
    start=blocks[1][0]
    history=w.paths[w.train].mean(1)
    delta=history+(w.recent[w.train,:3].mean(1)-w.levels[w.train].mean(1))[:,None]
    u,v=weights(t[start:],y[start:],base[start:],history[start:],delta[start:],.5**(4/day))
    result=np.zeros((len(y),4,y.shape[1]))
    result[start:,0]=base[start:]
    result[start:,1]=u
    result[start:,2]=v
    result[start:,3]=1.
    return torch.tensor(result,dtype=torch.float32)


def fit(name,raw,hand,mask,paths,y,norm,n,nv,seed,cfg,aux):
    """Supervise both reference forecasts. Optionally train for reduced final
    absolute error with detached proxy coefficients from earlier windows.
    """
    if len(y)!=n+nv or nv==0 or (aux is not None and len(aux)!=n):
        raise ValueError('Unexpected label range')
    torch.manual_seed(seed)
    generator=torch.Generator().manual_seed(seed)
    net=build(name)
    opt=torch.optim.AdamW(net.parameters(),lr=cfg['lr'],weight_decay=.001)
    if aux is not None:
        scale=(((y[:n]-aux[:,0]).abs()*aux[:,3]).sum()/aux[:,3].sum()).clamp_min(1e-6)

    def loss(idx,training):
        if name=='baseline_gain':
            pred=net(hand[idx],mask[idx])
        else:
            pred=net(raw[idx],hand[idx],mask[idx])
        refs=readout(pred,paths[idx])
        cost=((refs-y[idx,None,:]).abs().mean((0,2))/norm).mean()
        if training and aux is not None:
            b,u,v,active=aux[idx].unbind(dim=1)
            combined=b+u*(refs[:,0]-b)+v*(refs[:,1]-b)
            # Relative to the local predictor, the omitted baseline loss is constant.
            absolute=((combined-y[idx]).abs()*active).sum()
            cost=cost+cfg['gain_weight']*absolute/(active.sum().clamp_min(1)*scale)
        return cost

    trace=[]
    best=np.inf
    for epoch in range(1,cfg['epochs']+1):
        net.train()
        for idx in torch.randperm(n,generator=generator).split(cfg['batch']):
            opt.zero_grad(set_to_none=True)
            value=loss(idx,True)
            value.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            val=loss(slice(n,n+nv),False).item()
        if not np.isfinite(val):
            raise ValueError('Non-finite tuning loss')
        trace.append(val)
        if val<best:
            best,chosen=val,epoch
            state={key:value.detach().clone() for key,value in net.state_dict().items()}
        elif epoch-chosen>=cfg['patience']:
            break
    return state,chosen,trace
