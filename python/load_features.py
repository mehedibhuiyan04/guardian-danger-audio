"""Load the 99 features (z-score of the full matrix undone), labels, and clip names."""
import csv, os
import h5py
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def load(path=None):
    path = path or os.path.join(ROOT, "data", "Danger_Audio_Features.mat")
    with h5py.File(path, "r") as h:
        Z = np.array(h["FeatureMatrix"]).T
        mu, sig = np.array(h["mu"]).ravel(), np.array(h["sig"]).ravel()
        y = np.array(h["labels"]).ravel().astype(int)
    with open(os.path.join(ROOT, "splits", "clips.csv"), newline="", encoding="utf-8") as f:
        names = [r["file_name"] for r in csv.DictReader(f)]
    assert len(names) == len(y)
    return Z * sig + mu, y, names
