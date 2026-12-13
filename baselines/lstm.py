import torch
from torch import nn
from torch.nn import functional as F
from utils.datasets import DAY, HORIZON as H


class LSTM(nn.Module):
    def __init__(self, length, hidden=16):
        super().__init__()
        self.rnn = nn.LSTM(1, hidden, batch_first=True)
        self.head = nn.Linear(hidden, H)

    def forward(self, x, t):
        return self.head(self.rnn(x[:, :, None])[0][:, -1])


