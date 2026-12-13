"""Common chronological splits. Pilot picks the first fold before seeing scores."""
from pathlib import Path
from .datasets import DAY, check_files, mqps, humas, micross, external

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results' / 'v4'


def jobs(scope):
    check_files()
    for loader in (mqps, micross, humas):
        for s in loader():
            for i, split in enumerate(s.splits, 1):
                yield s, i, split, DAY
                if scope == 'pilot':
                    break
            if scope == 'pilot':
                break
    if scope == 'all':
        for reserve in (False, True):
            for s in external(reserve):
                yield s, 1, s.splits[0], 48
