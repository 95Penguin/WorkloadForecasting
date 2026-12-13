# /// script
# requires-python = ">=3.11"
# dependencies = ["torch==2.14.1", "numpy==2.4.6", "prophet==1.3.0"]
# ///
"""Train lightweight baselines and cache held-out predictions per fold."""
import argparse
import copy
import os
from pathlib import Path
from time import perf_counter

os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from datasets import DAY, HORIZON as H, check_files, humas, micross, mqps
from forecast import make_windows

CACHE = Path(__file__).resolve().parent / "results" / "predictions"
BATCH = 256
EPOCHS = 12
SEED = 42


class LSTM(nn.Module):
    def __init__(self, length):
        super().__init__()
        self.rnn = nn.LSTM(1, 16, batch_first=True)
        self.head = nn.Linear(16, H)

    def forward(self, x, t):
        return self.head(self.rnn(x[:, -48:, None])[0][:, -1])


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


class CycleNet(nn.Module):
    def __init__(self, length):
        super().__init__()
        self.cycle = nn.Parameter(torch.zeros(DAY))
        self.head = nn.Linear(length, H)
        self.register_buffer("offsets", torch.arange(1-length, H+1))

    def forward(self, x, t):
        curve = self.cycle[(t[:, None] + self.offsets) % DAY]
        mu = x.mean(1, keepdim=True)
        sd = (x.var(1, unbiased=False, keepdim=True) + 1e-5).sqrt()
        pred = self.head((x - mu) / sd - curve[:, :-H]) + curve[:, -H:]
        return mu + pred * sd


class PatchTST(nn.Module):
    def __init__(self, length):
        super().__init__()
        count = (length - 48) // 24 + 1
        self.project = nn.Linear(48, 16)
        self.position = nn.Parameter(torch.randn(1, count, 16) * .02)
        self.encoder = nn.TransformerEncoderLayer(16, 2, 32, dropout=.1,
                                                  activation="gelu", batch_first=True)
        self.head = nn.Linear(16 * count, H)

    def forward(self, x, t):
        mu = x.mean(1, keepdim=True)
        sd = (x.var(1, unbiased=False, keepdim=True) + 1e-5).sqrt()
        patches = ((x - mu) / sd).unfold(1, 48, 24)
        y = self.encoder(self.project(patches) + self.position)
        return mu + self.head(y.flatten(1)) * sd


MODELS = dict(lstm=LSTM, dlinear=DLinear, nlinear=NLinear,
              cyclenet=CycleNet, patchtst_small=PatchTST, kae_informer_small=None)


def fit(name, series, split, w):
    start = perf_counter()
    torch.manual_seed(SEED)
    if name == "kae_informer_small":
        import kae
        xs = kae.prepare(series, w, split[0] * DAY)
        model = kae.KAE()
    else:
        xs = (torch.tensor(w.history, dtype=torch.float32), torch.tensor(w.origins))
        model = MODELS[name](w.history.shape[1])
    y = torch.tensor(w.target, dtype=torch.float32)
    train, val, test = [torch.tensor(np.flatnonzero(part)) for part in
                        (w.train, w.validation, w.test)]
    optimizer = torch.optim.Adam(model.parameters(), lr=.003 if name == "lstm" else .001)

    @torch.no_grad()
    def evaluate(ids):
        model.eval()
        return torch.cat([model(*(x[batch] for x in xs)) for batch in ids.split(BATCH)])

    best = np.inf
    for epoch in range(1, EPOCHS + 1):
        model.train()
        for ids in train[torch.randperm(len(train))].split(BATCH):
            batch = [x[ids] for x in xs]
            if name == "kae_informer_small":
                model.update(batch, y[ids], optimizer)
            else:
                optimizer.zero_grad(set_to_none=True)
                loss = F.mse_loss(model(*batch), y[ids])
                loss.backward()
                optimizer.step()
        score = F.l1_loss(evaluate(val), y[val]).item()
        if not np.isfinite(score):
            raise ValueError(f"Non-finite validation MAE for {name}")
        if score < best:
            state = copy.deepcopy(model.state_dict())
            best, selected = score, epoch
        elif epoch - selected >= 3:
            break
    model.load_state_dict(state)
    pred = evaluate(test).numpy()
    return dict(pred=pred, origins=w.origins[w.test], split=split,
                best_epoch=selected, epochs=epoch, val_mae=best, seed=SEED,
                params=sum(p.numel() for p in model.parameters()), seconds=perf_counter()-start)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", choices=list(MODELS), nargs="+", default=list(MODELS))
    parser.add_argument("--resume", action="store_true", help="Skip existing per-fold files")
    args = parser.parse_args()
    check_files()
    torch.set_num_threads(1)
    CACHE.mkdir(parents=True, exist_ok=True)
    for s in [*mqps(), *humas(), *micross()]:
        for fold, split in enumerate(s.splits, 1):
            w = make_windows(s.values, split)
            for name in args.models:
                path = CACHE / f"{s.dataset}_{s.name}_{fold}_{name}.npz"
                if args.resume and path.exists():
                    continue
                result = fit(name, s, split, w)
                tmp = path.with_suffix(".tmp.npz")
                np.savez_compressed(tmp, **result)
                tmp.replace(path)
                print(f"{path.stem} val={result['val_mae']:.4f} time={result['seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
