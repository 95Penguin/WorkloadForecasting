"""Compact KAE-Informer adaptation for 5-minute univariate forecasting."""
import logging
import numpy as np
import torch
from torch.nn import functional as F

from utils.datasets import DAY, HORIZON as H
from vendor.kae.models.model import KAEInformer

L = 22


def dtw(x, y):
    """Batch squared DTW costs, with the last axis representing time."""
    previous = np.full((x.shape[-1] + 1, *y.shape[:-1]), np.inf)
    previous[0] = 0.
    current = np.full_like(previous, np.inf)
    for xi in x.T:
        for j in range(y.shape[-1]):
            current[j+1] = ((xi[:, None] - y[..., j]) ** 2 +
                            np.minimum(np.minimum(previous[j], previous[j+1]), current[j]))
        previous, current = current, previous
        current[0] = np.inf
    return previous[-1]


def prepare(series, w, train_end):
    import pandas as pd
    from prophet import Prophet
    logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
    dates = pd.date_range(str(series.start), periods=len(w.filled), freq="5min")
    frame = pd.DataFrame({"ds": dates, "y": w.filled})
    # Fit seasonal profile on training data only. No re-estimation on held-out data.
    model = Prophet(growth="flat", daily_seasonality=True, weekly_seasonality=False,
                    yearly_seasonality=False, uncertainty_samples=0)
    model.fit(frame.iloc[:train_end])
    base = model.predict(frame[["ds"]]).yhat.to_numpy()
    residual = w.filled - base
    marks = np.column_stack([dates.minute / 59, dates.hour / 23, dates.dayofweek / 6,
                             (dates.day - 1) / 30, (dates.dayofyear - 1) / 365]) - .5
    t = w.origins
    offsets = np.arange(1-L, 1)
    x = residual[t[:, None] + offsets]
    chosen, costs = [], []
    for day in (1, 2, 3):
        candidates = t[:, None] - day * DAY + np.arange(-2, 3)
        cost = dtw(x[:, -12:], residual[candidates[..., None] + offsets[-12:]])
        best = cost.argmin(1)
        chosen.append(candidates[np.arange(len(t)), best])
        costs.append(cost.min(1))
    order = np.argsort(np.stack(costs, 1), axis=1)
    events = np.take_along_axis(np.stack(chosen, 1), order, axis=1)
    assert np.all(events + H <= t[:, None]) and events.min() >= L-1
    ends = np.column_stack((t, events))
    past = residual[ends[:, None, :] + offsets[None, :, None]]
    known = residual[events[:, None, :] + np.arange(1, H+1)[None, :, None]]
    # Only calendar marks, the fitted profile, and observed events extend after t.
    arrays = (past, marks[t[:, None]+offsets], marks[t[:, None]+np.arange(1-H, H+1)],
              marks[ends], known, base[t[:, None]+np.arange(1, H+1)])
    return tuple(torch.tensor(a, dtype=torch.float32) for a in arrays)


class KAE(torch.nn.Module):
    def __init__(self, width=16):
        super().__init__()
        self.net = KAEInformer(4, 4, 4, L, H, H, 3, 2, 1,
            ts_factor=3, ts_d_model=width, ts_n_heads=2, ts_e_layers=1, ts_d_layers=1,
            ts_d_ff=2*width, ts_embed="timeF", ts_distil=False, ts_qvk_kernel_size=3,
            event_d_model=width, event_n_heads=2, event_e_layers=1, event_d_layers=1,
            event_d_ff=2*width, event_distil=False, freq="t", device=torch.device("cpu"))

    def temporal(self, past, enc, dec):
        context = past[:, -H:]
        decoder = torch.cat((context, torch.zeros_like(context)), 1)
        return self.net.ts_informer(past, enc, decoder, dec)

    def forward(self, past, enc, dec, event_marks, known, base):
        return self.temporal(past, enc, dec)[:, :, 0] + base

    def event(self, trajectories, marks):
        x = trajectories.transpose(1, 2).flip(1)
        dec = torch.cat((x[:, -2:], torch.zeros_like(x[:, :1])), 1)
        times = marks.flip(1)
        return self.net.event_informer(x, times[:, :-1], dec, times[:, -3:])[:, 0]

    def update(self, batch, target, optim):
        past, enc, dec, marks, known, base = batch
        truth = target - base
        event = self.net.event_informer
        optim.zero_grad(set_to_none=True)
        ref = F.mse_loss(self.event(known, marks), truth)
        ref.backward()
        optim.step()
        event.requires_grad_(False)
        optim.zero_grad(set_to_none=True)
        pred = self.temporal(past, enc, dec)
        aux = F.mse_loss(self.event(pred[:, :, 1:], marks), truth)
        labels = torch.cat((truth.unsqueeze(-1), known), 2)
        loss = F.smooth_l1_loss(pred, labels) + .1 * (aux - ref.detach()).abs()
        loss.backward()
        optim.step()
        event.requires_grad_(True)

