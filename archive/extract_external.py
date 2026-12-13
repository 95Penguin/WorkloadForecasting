"""Build a compact ChronoGraph holdout from original edge files, with no interpolation."""
import csv
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np
from datasets import DATA

SLOTS = 48
DAYS = 100
TRAIN = 60
COUNT = 20
EDGE = re.compile(rb'^  "([^"]+)->([^"]+)": \{')


def streams(path):
    with path.open("rb") as f:
        for line in f:
            m = EDGE.match(line)
            if m:
                if next(f).strip() != b'"requests_total": {':
                    raise ValueError("Unexpected first metric")
                block = [b'{']
                for part in f:
                    if part.startswith(b'    },'):
                        break
                    block.append(part)
                yield tuple(v.decode() for v in m.groups()), json.loads(b''.join(block)+b'}')


def build(folder, reserve=False):
    with (folder/'edges.csv').open() as fp:
        edges = {(r['source'], r['target']) for r in csv.DictReader(fp)}
    total = {}
    times = 1735689600 + 1800*np.arange(SLOTS*DAYS)
    for path in sorted(folder.glob('edge_features_part*.json')):
        for edge, raw in streams(path):
            edges.remove(edge)
            t, v = np.array(raw['steps']), np.array(raw['values'])
            idx = np.argsort(t)[:len(times)]
            np.testing.assert_array_equal(t[idx], times)
            if not np.isfinite(v[idx]).all() or (v[idx] < 0).any():
                raise ValueError(edge)
            total.setdefault(edge[1], np.zeros(len(times)))[:] += v[idx]
    if edges:
        raise ValueError(f"Missing {len(edges)} edges")
    # Freeze selection before viewing test performance. Each eligible service
    # has some variation and nonzero aggregate activity in >=50% of train bins.
    active = []
    for name in sorted(total):
        x = total[name][:TRAIN*SLOTS]
        if np.std(x)>1e-8 and (x>0).mean()>=.5:
            active.append(name)
    names = sorted(np.random.default_rng(42).choice(active, COUNT, replace=False))
    out = DATA / 'external'
    if reserve:
        pool = sorted(set(active)-set(names))
        names = sorted(np.random.default_rng(2026).choice(pool,30,replace=False))
        out = out / 'holdout'
    out.mkdir(exist_ok=True, parents=True)
    path = out/'chronograph.csv'
    with path.open("w", newline="") as fp:
        writer = csv.writer(fp, lineterminator="\n")
        writer.writerow(["unix_time", *names])
        writer.writerows(zip(times, *(total[n] for n in names)))
    (out/'SHA256SUMS').write_text(hashlib.sha256(path.read_bytes()).hexdigest()+"  chronograph.csv\n")
    print(len(total), len(active), names)


if __name__ == "__main__":
    build(Path(sys.argv[1]), '--holdout' in sys.argv[2:])
