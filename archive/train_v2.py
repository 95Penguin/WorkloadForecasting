# /// script
# requires-python = ">=3.11"
# dependencies = ["torch==2.14.1", "numpy==2.4.6", "prophet==1.3.0"]
# ///
"""Three-seed validation. Never overwrite the pilot predictions."""
import argparse
from concurrent.futures import ProcessPoolExecutor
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
from baselines import MODELS
from datasets import DAY, HORIZON as H, check_files, mqps, humas, micross
from forecast import make_windows

CACHE = Path(__file__).resolve().parent / "results" / "v2" / "cache"
SEEDS = (42, 7, 2026)
BATCH = 256
EPOCHS = 24


class Linear(nn.Module):
    def __init__(self, length):
        super().__init__()
        self.head = nn.Linear(length, H)

    def forward(self, x, t):
        return self.head(x)


class ConvMLP(nn.Module):
    """Model the next changes around the local level using aligned history."""
    def __init__(self, length):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(4, 16, 3, padding=1), nn.GELU(),
                                  nn.Conv1d(16, 8, 3, padding=1), nn.GELU())
        self.head = nn.Sequential(nn.Linear(8*24 + 3*H, 32), nn.GELU(), nn.Linear(32, H))

    def forward(self, x, t):
        past = torch.stack([x[:, -24-d*DAY: x.size(1)-d*DAY] for d in range(4)], 1)
        levels = past[:, :, -3:].mean(-1, keepdim=True)
        paths = torch.stack([x[:, -d*DAY:-d*DAY+H] for d in (1,2,3)], 1)
        changes = paths - levels[:, 1:]
        code = self.conv(past-levels).flatten(1)
        correction = self.head(torch.cat((code, changes.flatten(1)), 1))
        return levels[:, 0] + changes.mean(1) + correction


NETS = {**MODELS, "linear": Linear, "cnn_mlp": ConvMLP}


def train(job):
    series, fold, name, seed = job
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)
    start = perf_counter()
    split = series.splits[fold-1]
    w = make_windows(series.values, split)
    if name == "kae_informer_small":
        import kae
        xs = kae.prepare(series, w, split[0]*DAY)
        model = kae.KAE()
    else:
        xs = (torch.tensor(w.history, dtype=torch.float32), torch.tensor(w.origins))
        model = NETS[name](w.history.shape[1])
    y = torch.tensor(w.target, dtype=torch.float32)
    train_ids, val_ids, test_ids = [torch.tensor(np.flatnonzero(a))
                                     for a in (w.train, w.validation, w.test)]
    lr = .003 if name in ("lstm", "cnn_mlp") else .001
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=.35, patience=2)

    @torch.no_grad()
    def predict(ids):
        model.eval()
        return torch.cat([model(*(a[sub] for a in xs)) for sub in ids.split(BATCH)])

    best = np.inf
    for epoch in range(1, EPOCHS+1):
        model.train()
        for ids in train_ids[torch.randperm(len(train_ids))].split(BATCH):
            batch = [a[ids] for a in xs]
            if name == "kae_informer_small":
                model.update(batch, y[ids], optimizer)
            else:
                optimizer.zero_grad(set_to_none=True)
                F.mse_loss(model(*batch), y[ids]).backward()
                optimizer.step()
        val = predict(val_ids)
        error = F.l1_loss(val, y[val_ids]).item()
        if not np.isfinite(error):
            raise ValueError("Nonfinite loss")
        scheduler.step(error)
        if error < best:
            best, selected = error, epoch
            state, val_pred = copy.deepcopy(model.state_dict()), val.numpy()
        elif epoch-selected >= 5:
            break
    model.load_state_dict(state)
    seconds = perf_counter()-start
    pred = predict(test_ids).numpy()
    with torch.no_grad():
        sample = tuple(x[test_ids[:1]] for x in xs)
        for _ in range(5):
            model(*sample)
        times = []
        for _ in range(50):
            tick = perf_counter()
            model(*sample)
            times.append((perf_counter()-tick)*1000)
    path = filename(job)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, pred=pred, val=val_pred, split=split,
                        origins=w.origins[w.test | w.validation], seed=seed,
                        best_epoch=selected, epochs=epoch, val_mae=best, train_seconds=seconds,
                        params=sum(p.numel() for p in model.parameters()), forward_ms=np.median(times))
    tmp.replace(path)
    return f"{path.stem} epoch {selected}/{epoch} {seconds:.1f}s"


def filename(job):
    s, fold, name, seed = job
    return CACHE / f"{s.dataset}_{s.name}_{fold}_{name}_{seed}.npz"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", choices=NETS, default=list(NETS))
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    check_files()
    CACHE.mkdir(exist_ok=True, parents=True)
    jobs = [(s, f, m, r) for s in [*humas(), *mqps(), *micross()]
            for f in range(len(s.splits), 0, -1) for m in args.models for r in SEEDS]
    if args.resume:
        jobs = [j for j in jobs if not filename(j).exists()]
    with ProcessPoolExecutor(args.workers) as pool:
        for status in pool.map(train, jobs):
            print(status, flush=True)


if __name__ == "__main__":
    main()
