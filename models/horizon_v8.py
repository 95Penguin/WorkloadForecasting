"""Two lead-conditioned ways to select historical continuations."""
import torch
from torch import nn


class HorizonRanker(nn.Module):
    """Return weights [origin, task, day, group]. Groups are contiguous leads."""
    def __init__(self, mode):
        super().__init__()
        width, outputs = {'blocks': (9, 6), 'smooth': (11, 4)}[mode]
        self.score = nn.Sequential(nn.Linear(5, width), nn.SiLU(),
                                   nn.Linear(width, outputs, bias=False))
        self.mode = mode
        self.register_buffer('lead', torch.linspace(-1., 1., 12))

    def forward(self, x, valid):
        logits = self.score(x).reshape(len(x), x.shape[1], 2, -1).transpose(1, 2)
        if self.mode == 'smooth':
            logits = logits[..., :1] + logits[..., 1:] * self.lead
        return logits.masked_fill(~valid[:, None, :, None], -torch.inf).softmax(2)


def readout(p, paths):
    """No duplicate day selection or mixing across lead groups."""
    grouped = paths.unflatten(-1, (p.shape[-1], -1))
    return (p.unsqueeze(-1) * grouped).sum(2).flatten(-2)


def fit(mode, seed, x, valid, paths, y, scale, n, config):
    if not 0 < n < len(y) == len(x):
        raise ValueError('Expected only train and tuning windows')
    torch.manual_seed(seed)
    model = HorizonRanker(mode)
    opt = torch.optim.AdamW(model.parameters(), lr=.012, weight_decay=.001)
    rng = torch.Generator().manual_seed(seed)

    def loss(idx):
        pred = readout(model(x[idx], valid[idx]), paths[idx])
        return ((pred - y[idx, None]).abs().mean((0, 2)) / scale).mean()

    best, trace = float('inf'), []
    for epoch in range(1, config['epochs'] + 1):
        model.train()
        for idx in torch.randperm(n, generator=rng).split(512):
            opt.zero_grad(set_to_none=True)
            loss(idx).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            val = loss(slice(n, None)).item()
        if not 0 <= val < float('inf'):
            raise ValueError('Invalid loss')
        trace.append(val)
        if val < best:
            best, chosen = val, epoch
            state = {k: v.clone() for k, v in model.state_dict().items()}
        elif epoch - chosen >= config['patience']:
            break
    return state, chosen, trace
