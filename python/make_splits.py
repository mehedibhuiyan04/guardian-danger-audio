"""Rebuild the ten recording-disjoint splits from splits/clips.csv.

The recording key is "<class>|<filename prefix>", where the prefix is the part of the
file name before the first underscore. It groups a recording with all of its augmented
copies. For each seed and class, 20% of the keys are drawn for testing. The draw equals
MATLAB's rng(seed*100 + class); randperm(n) for the recordings in sorted order.

Usage: python make_splits.py          (checks splits/recording_splits.csv)
       python make_splits.py --write  (writes it)
"""
import csv, os, sys
import numpy as np

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "splits")
CLASSES = ("Child", "Normal", "Women")
SEEDS = range(1, 11)


def recordings():
    keys = {c: set() for c in CLASSES}
    with open(os.path.join(HERE, "clips.csv"), newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            keys[r["class"]].add(r["recording_key"])
    return {c: np.array(sorted(k)) for c, k in keys.items()}


def test_keys(seed, keys, test_fraction=0.20):
    out = set()
    for c, name in enumerate(CLASSES, start=1):
        u = keys[name]
        order = np.random.RandomState(seed * 100 + c).rand(len(u)).argsort(kind="stable")
        out |= set(u[order[: int(len(u) * test_fraction + 0.5)]])
    return out


def table():
    keys = recordings()
    te = {s: test_keys(s, keys) for s in SEEDS}
    rows = [["recording_key", "class"] + [f"split_{s}" for s in SEEDS]]
    for c in CLASSES:
        for k in keys[c]:
            rows.append([k, c] + ["test" if k in te[s] else "train" for s in SEEDS])
    return rows


if __name__ == "__main__":
    path = os.path.join(HERE, "recording_splits.csv")
    rows = table()
    if "--write" in sys.argv:
        with open(path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows(rows)
        print("written", len(rows) - 1, "recordings")
    else:
        with open(path, newline="", encoding="utf-8") as f:
            same = [r for r in csv.reader(f)] == rows
        print("splits match the file" if same else "MISMATCH")
        sys.exit(0 if same else 1)
