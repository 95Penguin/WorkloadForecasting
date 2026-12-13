import torch
from torch import nn
from torch.nn import functional as F
from utils.datasets import DAY, HORIZON as H


class PatchTST(nn.Module):
    def __init__(self, length, width=16, depth=1):
        super().__init__()
        count = (length - 48) // 24 + 1
        self.project = nn.Linear(48, width)
        self.position = nn.Parameter(torch.randn(1, count, width) * .02)
        layer = nn.TransformerEncoderLayer(width, 2 if width == 16 else 4, 2*width, dropout=.1,
                                                  activation="gelu", batch_first=True)
        self.encoder = layer if depth == 1 else nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.head = nn.Linear(width * count, H)

    def forward(self, x, t):
        mu = x.mean(1, keepdim=True)
        sd = (x.var(1, unbiased=False, keepdim=True) + 1e-5).sqrt()
        patches = ((x - mu) / sd).unfold(1, 48, 24)
        y = self.encoder(self.project(patches) + self.position)
        return mu + self.head(y.flatten(1)) * sd


