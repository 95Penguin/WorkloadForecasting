"""Run the V5 training and replay pipeline on deterministic synthetic data."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from experiments import retrieval as train
from experiments import retrieval_controls as controls
from utils.datasets import Series, DAY
import numpy as np
import torch


def main():
    torch.set_num_threads(1)
    rng = np.random.default_rng(2026)
    t = np.arange(15 * DAY)
    values = 100 + 25*np.sin(t * (2*np.pi / DAY)) + rng.normal(0,2,len(t))
    series = Series('Demo','synthetic',np.datetime64('2020-01-01'),values,((9,12,15),))
    job = (series,1,series.splits[0],DAY)
    with TemporaryDirectory() as tmp, patch.object(train,'OUT',Path(tmp)), patch.object(controls,'OUT',Path(tmp)):
        for sub in ('checkpoints','validation','test'):
            (Path(tmp)/sub).mkdir()
        train.execute((job,False,False))
        train.execute((job,True,False))
        errors, replay = controls.replay(job,42)
        result = replay['forecasts']*replay['train_std'] + replay['train_mean']
        assert np.isfinite(result).all() and result.shape[1]==12
        print('Synthetic smoke test only. Test windows:', len(result))
        print('First 12-step prediction:', result[0].round(2))
        print('Seed 42 dual-head zMAE:', round(errors['dual'],6))


if __name__ == '__main__':
    main()
