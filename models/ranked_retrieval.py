"""Task-specific retrieval for one absolute and one level-shifted reference."""
import numpy as np
import torch
from torch import nn


def candidates(w, day):
    """Return features, validity, [absolute, aligned] paths and train-only scales."""
    horizon = w.target.shape[1]
    if horizon >= day:
        raise ValueError('A continuation would extend beyond its query')
    end = w.origins[:, None] - day * np.arange(1, 8)
    valid = end >= 7
    if not valid.any(axis=1).all():
        raise ValueError('No candidate available')
    past = w.filled[np.maximum(end[..., None] - np.arange(8), 0)]
    future = w.filled[np.maximum(end[..., None] + np.arange(1, horizon+1), 0)]
    query = w.recent[:, None, :8]
    gap = past[..., :3].mean(2) - query[..., :3].mean(2)
    diff = past - query
    # All five features refer exclusively to the two observed prefixes.
    features = np.stack((
        np.abs(diff).mean(2),
        np.abs(diff-gap[..., None]).mean(2),
        np.abs(gap),
        np.abs(diff[..., 0]-diff[..., -1]),
        np.abs(np.diff(diff, axis=2)).mean(2),
    ), axis=-1)
    scale = np.maximum(np.median(features[w.train[:, None] & valid], axis=0), 1e-6)
    x = np.log1p(features / scale)
    x[~valid] = 0.
    paths = np.stack((future, future-gap[..., None]), axis=1)
    paths *= valid[:, None, :, None]
    return x, valid, paths, scale


class Ranker(nn.Module):
    """Equal parameter budget: 16*(6+1) or 14*(6+2) = 112."""
    def __init__(self, heads):
        super().__init__()
        if heads not in (1,2):
            raise ValueError('Expected one or two scoring heads')
        width = 16 if heads==1 else 14
        self.score = nn.Sequential(nn.Linear(5,width), nn.SiLU(),
                                   nn.Linear(width,heads,bias=False))

    def forward(self, x, valid):
        logits = self.score(x).transpose(1,2).expand(-1,2,-1)
        return logits.masked_fill(~valid[:,None,:], -1e9).log_softmax(-1)


def readout(logp, paths):
    return (logp.exp().unsqueeze(-1)*paths).sum(2)


def teacher(paths, y, valid):
    """Listwise target over days for each task. Training labels only."""
    error = (paths-y[:,None,None,:]).abs().mean(-1)
    mask = valid[:,None,:]
    spread = (error*mask).sum(2,keepdim=True)/mask.sum(2,keepdim=True)
    return (-error/spread.clamp_min(1e-6)).masked_fill(~mask,-1e9).softmax(-1)


def train_one(inputs, paths, labels, task_scale, n, nv, heads, rank_coef, seed,
              epochs=32, patience=6):
    """Inputs are ordered train, tuning, replay. No replay targets required."""
    x, valid = inputs
    if len(labels)!=n+nv or nv==0:
        raise ValueError('Only training and tuning targets expected')
    torch.manual_seed(seed)
    model = Ranker(heads)
    opt = torch.optim.AdamW(model.parameters(),lr=.012,weight_decay=.001)
    target = teacher(paths[:n],labels[:n],valid[:n]) if rank_coef else None
    generator = torch.Generator().manual_seed(seed)
    def loss(logp,idx):
        err = (readout(logp,paths[idx])-labels[idx,None,:]).abs().mean((0,2))
        return (err/task_scale).mean()
    best = float('inf')
    history=[]
    for epoch in range(1,epochs+1):
        model.train()
        for idx in torch.randperm(n,generator=generator).split(512):
            logp=model(x[idx],valid[idx])
            value=loss(logp,idx)
            if rank_coef:
                value=value-rank_coef*(target[idx]*logp).sum(-1).mean()
            opt.zero_grad(set_to_none=True)
            value.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            idx=slice(n,n+nv)
            val=loss(model(x[idx],valid[idx]),idx).item()
        if not np.isfinite(val):
            raise ValueError('Non-finite tuning loss')
        history.append(val)
        if val<best:
            best,chosen=val,epoch
            state={k:v.detach().clone() for k,v in model.state_dict().items()}
        elif epoch-chosen>=patience:
            break
    return state, chosen, history
