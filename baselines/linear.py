import torch
from torch import nn
from torch.nn import functional as F
from utils.datasets import DAY, HORIZON as H


class DLinear(nn.Module):
    def __init__(self, length):
        super().__init__()
        self.trend = nn.Linear(length, H)
        self.residual = nn.Linear(length, H)
        for layer in (self.trend, self.residual):
            nn.init.constant_(layer.weight, 1 / length)
            nn.init.zeros_(layer.bias)

    def forward(self, x, t):
        smooth = F.avg_pool1d(F.pad(x[:, None], (12, 12), mode="replicate"), 25, 1)[:, 0]
        return self.trend(smooth) + self.residual(x - smooth)


class NLinear(nn.Module):
    def __init__(self, length):
        super().__init__()
        self.head = nn.Linear(length, H)

    def forward(self, x, t):
        return self.head(x - x[:, -1:]) + x[:, -1:]


class Linear(nn.Module):
    def __init__(self, length):
        super().__init__()
        self.head = nn.Linear(length, H)

    def forward(self, x, t):
        return self.head(x)


