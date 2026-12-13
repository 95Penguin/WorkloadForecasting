import torch
from torch import nn
from torch.nn import functional as F
from utils.datasets import DAY, HORIZON as H


class CycleNet(nn.Module):
    def __init__(self, length, hidden=0):
        super().__init__()
        self.cycle = nn.Parameter(torch.zeros(DAY))
        self.head = (nn.Sequential(nn.Linear(length, hidden), nn.ReLU(), nn.Linear(hidden, H))
                     if hidden else nn.Linear(length, H))
        self.register_buffer("offsets", torch.arange(1-length, H+1))

    def forward(self, x, t):
        curve = self.cycle[(t[:, None] + self.offsets) % DAY]
        mu = x.mean(1, keepdim=True)
        sd = (x.var(1, unbiased=False, keepdim=True) + 1e-5).sqrt()
        pred = self.head((x - mu) / sd - curve[:, :-H]) + curve[:, -H:]
        return mu + pred * sd


