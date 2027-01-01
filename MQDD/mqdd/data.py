"""Trusted benchmark dictionaries and a portable, single-entity NPZ format."""

from pathlib import Path
import pickle
import numpy as np
import torch
from sklearn.preprocessing import MinMaxScaler


def read_pickle(path):
    class Reader(pickle.Unpickler):
        def find_class(self, mod, key):
            if mod in (
                "numpy",
                "numpy.core.multiarray",
                "numpy._core.multiarray",
                "numpy.core.numeric",
                "numpy._core.numeric",
            ) and key in ("_reconstruct", "ndarray", "dtype", "scalar", "_frombuffer"):
                return super().find_class(mod, key)
            if (mod, key) in [("collections", "defaultdict"), ("builtins", "dict")]:
                return super().find_class(mod, key)
            raise ValueError((mod, key))

    with path.open("rb") as stream:
        return Reader(stream).load()


def load(path):
    path = Path(path)
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as data:
            return {path.stem: {k: data[k] for k in ("train", "test", "test_label")}}
    if path.suffix == ".pkl":
        return read_pickle(path)
    raise ValueError("Pass a numeric .npz or a trusted benchmark .pkl file.")


def scale(entry, device, channels, *, wadi=False):
    def numeric(a):
        a = np.asarray(a)
        return a if a.dtype.kind in "fbiu" else a.astype(np.float64)

    train, test = map(numeric, (entry["train"], entry["test"]))
    labels = numeric(entry["test_label"]).reshape(-1)
    for split in (train, test):
        if (
            split.ndim != 2
            or split.shape[1] != channels
            or len(split) == 0
            or not np.isfinite(split).all()
        ):
            raise ValueError(f"Expected a nonempty, finite [time, {channels}] array.")
    if len(test) != len(labels) or not np.isfinite(labels).all():
        raise ValueError("Expected a finite label for each test observation.")
    if not wadi and not np.isin(labels, [0, 1]).all():
        raise ValueError("Use binary labels (0 for normal, 1 for anomalous).")
    scaler = MinMaxScaler().fit(train)

    def tensor(array):
        return torch.as_tensor(
            scaler.transform(array), dtype=torch.float32, device=device
        )

    return tensor(train), tensor(test), labels.astype(int)
