# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.6"]
# ///
"""Evaluate classical forecasts, ablations, and cached neural predictions."""
import argparse
import csv
import os
from pathlib import Path
from time import perf_counter

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import numpy as np

from datasets import HORIZON, check_files, humas, micross, mqps
from forecast import ANCHOR, forecast, make_windows
from matching import improved

OUTPUT = Path(__file__).resolve().parent / "results"
CACHE = OUTPUT / "predictions"
NEURAL = ("lstm", "dlinear", "nlinear", "cyclenet", "patchtst_small", "kae_informer_small")
METRICS = ("z_mae", "z_rmse", "mae", "rmse", "mape_pct", "wape_pct")


def write_table(name, rows):
    path = OUTPUT / name
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def scores(predictions, windows):
    level = windows.recent[:, :ANCHOR].mean(axis=1)
    shift = np.abs(level - np.median(windows.levels, axis=1))
    fluctuation = np.abs(np.diff(windows.recent, axis=1)).mean(axis=1)

    def high(x, q):
        return x[windows.test] > np.quantile(x[windows.train], q)

    high_shift = high(shift, .75)
    volatile = high(fluctuation, .75)
    groups = {"all": slice(None), "higher_shift": high_shift, "lower_shift": ~high_shift,
              "high_load": high(level, .9), "high_volatility": volatile, "low_volatility": ~volatile}
    groups.update({f"lead_{m}min": (slice(None), m // 5 - 1) for m in (15, 30, 60)})
    truth = windows.target[windows.test]
    actual = np.abs(truth * windows.scale + windows.mean)
    for name, prediction in predictions.items():
        if prediction.shape != truth.shape or not np.isfinite(prediction).all():
            raise ValueError(f"Invalid forecast for {name}")
        errors = prediction - truth
        for group, ix in groups.items():
            error, raw = errors[ix], actual[ix]
            if not error.size:
                continue
            mae = np.mean(np.abs(error))
            rmse = np.sqrt(np.mean(error ** 2))
            valid = raw > 1e-8
            absolute = np.abs(error) * windows.scale
            yield dict(model=name, group=group, windows=len(error), mape_n=valid.sum(),
                       z_mae=mae, z_rmse=rmse, mae=mae * windows.scale, rmse=rmse * windows.scale,
                       mape_pct=100 * (absolute[valid] / raw[valid]).mean() if valid.any() else np.nan,
                       wape_pct=100 * absolute.sum() / raw.sum() if raw.sum() > 1e-8 else np.nan)


def summarize(records):
    buckets = {}
    for row in records:
        key = row["dataset"], row["model"], row["group"]
        buckets.setdefault(key, []).append([row[m] for m in METRICS])
    for (dataset, model, group), values in buckets.items():
        yield dict(dataset=dataset, model=model, group=group, series_splits=len(values),
                   **dict(zip(METRICS, np.nanmean(values, axis=0))))


def cached(path, w, split):
    with np.load(path, allow_pickle=False) as file:
        if not (np.array_equal(file["origins"], w.origins[w.test]) and
                np.array_equal(file["split"], split)):
            raise ValueError(f"Mismatched data split: {path}")
        return file["pred"], {k: file[k].item() for k in file.files if k not in ("origins", "pred", "split")}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--classical-only", action="store_true")
    args = parser.parse_args()
    start = perf_counter()
    check_files()
    records, partitions, gates, training = [], [], [], []
    for series in [*mqps(), *humas(), *micross()]:
        for fold, split in enumerate(series.splits, start=1):
            windows = make_windows(series.values, split)
            info = dict(dataset=series.dataset, series=series.name, fold=fold)
            t = windows.origins[windows.test]
            partitions.append({
                **info, "train_days": split[0], "validation_end_day": split[1],
                "test_end_day": split[2], "missing_bins": np.isnan(series.values).sum(),
                "train_n": windows.train.sum(), "validation_n": windows.validation.sum(),
                "test_n": len(t), "train_std": windows.scale,
                "first_test_target": str(series.start + np.timedelta64(int(t[0]+1)*5, "m")),
                "last_test_target": str(series.start + np.timedelta64(int(t[-1]+HORIZON)*5, "m")),
            })
            key = f"{series.dataset}_{series.name}_{fold}"
            print(f"{key}: {len(t)} test windows", flush=True)
            predictions = {}
            if not args.classical_only:
                for name in NEURAL:
                    path = CACHE / f"{key}_{name}.npz"
                    if not path.exists():
                        raise SystemExit(f"Missing {path.name}. Run baselines.py first.")
                    predictions[name], details = cached(path, windows, split)
                    training.append(dict(**info, model=name, **details))
            predictions.update(forecast(windows))
            new, details = improved(windows)
            predictions.update(new)
            gates.extend({**info, **row} for row in details)
            records.extend({**info, **row} for row in scores(predictions, windows))

    summary = list(summarize(records))
    OUTPUT.mkdir(exist_ok=True)
    prefix = "classical_" if args.classical_only else ""
    for name, rows in (("partitions", partitions), ("metrics", records), ("summary", summary),
                       ("gates", gates), ("training", training)):
        if rows:
            write_table(prefix + name + ".csv", rows)
    print(f"Finished in {perf_counter()-start:.1f}s")


if __name__ == "__main__":
    main()
