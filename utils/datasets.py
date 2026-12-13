"""Read the local snapshots and align every series to five-minute intervals."""
import csv
import hashlib
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[1] / "data"
DAY = 288
HORIZON = 12


@dataclass(frozen=True)
class Series:
    dataset: str
    name: str
    start: np.datetime64
    values: np.ndarray
    # Cumulative train, validation and test endpoints, in days.
    splits: tuple[tuple[int, int, int], ...]


def check_files():
    for line in (DATA / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split()
        digest = hashlib.sha256((DATA / name).read_bytes()).hexdigest()
        if digest != expected:
            raise ValueError(f"Source file changed: {name}")


def align(times, values, start, days, minutes=1):
    """Preserve gaps. A partial five-minute bucket is invalid, never zero-filled."""
    times = np.asarray(times, dtype="datetime64[m]")
    offsets = (times - start).astype(int)
    if np.any(np.diff(offsets) <= 0) or np.any(offsets % minutes):
        raise ValueError("Timestamps must be ordered, unique and on the sampling grid")
    indices = offsets // minutes
    slots = np.full(days * 1440 // minutes, np.nan)
    use = (indices >= 0) & (indices < len(slots))
    slots[indices[use]] = np.asarray(values, dtype=float)[use]
    return slots.reshape(-1, 5 // minutes)


def mqps():
    # Common interval across the ten files. app8 starts one minute earlier.
    start = np.datetime64("2022-05-29T23:59")
    for index in range(10):
        name = f"app{index}"
        with (DATA / f"{name}.csv").open() as source:
            rows = list(csv.DictReader(source))
        buckets = align([r["ds"] for r in rows], [r["y"] for r in rows], start, 21)
        yield Series("MQPS", name, start + np.timedelta64(4, "m"),
                     buckets.mean(axis=1), ((9, 12, 16), (12, 16, 21)))


def humas():
    with (DATA / "humas.csv").open() as source:
        rows = list(csv.DictReader(source))
    times = [datetime.strptime(r["sample_time_n"], "%Y-%m-%d %H:%M:%S") for r in rows]
    start = np.datetime64("2022-08-01T00:04")
    slots = align(times, [r["total_qps"] or np.nan for r in rows], start, 85, minutes=5)
    yield Series("Humas", "MS0", start, slots[:, 0],
                 ((35, 42, 56), (49, 56, 70), (63, 70, 85)))


def micross():
    with (DATA / "micross.csv").open() as source:
        rows = list(csv.DictReader(source))
    times = [datetime.fromisoformat(r["timestamp_utc"]).replace(tzinfo=None) for r in rows]
    counts = [r["request_count"] for r in rows]
    # July 1 is incomplete and July 19 is missing. Do not bridge the gap.
    for day, split in [(2, (9, 12, 17)), (20, (6, 8, 12))]:
        start = np.datetime64(f"2021-07-{day:02d}T00:00")
        buckets = align(times, counts, start, split[-1])
        yield Series("MicroSS", f"login_jul{day:02d}", start + np.timedelta64(4, "m"),
                     buckets.sum(axis=1), (split,))


def external(reserve=False):
    folder = DATA/'external'
    if reserve:
        folder = folder/'holdout'
    digest, filename = (folder/'SHA256SUMS').read_text().split()
    path = folder/filename
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError("Invalid ChronoGraph subset")
    table = np.genfromtxt(path, delimiter=",", names=True)
    np.testing.assert_array_equal(table['unix_time'], 1735689600+1800*np.arange(4800))
    for name in table.dtype.names[1:]:
        yield Series('ChronoGraph30' if reserve else 'ChronoGraph', name, np.datetime64('2025-01-01T00:00'),
                     table[name], ((60,80,100),))
