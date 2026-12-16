"""Read the original Fashion-MNIST IDX files and build matched training sets."""

import gzip
import hashlib
import struct
import urllib.request
from pathlib import Path

import numpy as np
import torch

DATA = Path(__file__).resolve().parent / "data"
URL = "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"
DIGESTS = {
    "train-images-idx3-ubyte.gz": "3aede38d61863908ad78613f6a32ed271626dd12800ba2636569512369268a84",
    "train-labels-idx1-ubyte.gz": "a04f17134ac03560a47e3764e11b92fc97de4d1bfaf8ba1a3aa29af54cc90845",
    "t10k-images-idx3-ubyte.gz": "346e55b948d973a97e58d2351dde16a484bd415d4595297633bb08f03db6a073",
    "t10k-labels-idx1-ubyte.gz": "67da17c76eaffca5446c3361aaab5c3cd6d1c2608764d35dfb1850b086bf8dd5",
}


def verify(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != DIGESTS[path.name]:
        raise ValueError(f"SHA-256 mismatch for {path.name}. Remove it and download again.")


def download():
    DATA.mkdir(exist_ok=True)
    for name in DIGESTS:
        path = DATA / name
        if not path.exists():
            with urllib.request.urlopen(URL + name, timeout=90) as response:
                data = response.read()
            if hashlib.sha256(data).hexdigest() != DIGESTS[name]:
                raise ValueError(f"Bad download: {name}")
            path.write_bytes(data)
        verify(path)
        print(f"Verified {name}")


def read_idx(partition):
    n = {"train": 60000, "t10k": 10000}[partition]
    arrays = []
    for suffix, shape in [("images-idx3-ubyte", (n, 28, 28)), ("labels-idx1-ubyte", (n,))]:
        path = DATA / f"{partition}-{suffix}.gz"
        verify(path)
        with gzip.open(path) as handle:
            header = struct.pack(">I" + "I" * len(shape), 2048 + len(shape), *shape)
            if handle.read(len(header)) != header:
                raise ValueError(f"Invalid IDX header in {path.name}")
            arrays.append(np.frombuffer(handle.read(), dtype=np.uint8).reshape(shape))
    return arrays[0].reshape(n, 784), arrays[1]


def indices(labels, cfg):
    rng = np.random.default_rng(cfg["split_seed"])
    n, m = cfg["train_per_class"], cfg["validation_per_class"]
    train, val = [], []
    for label in range(10):
        pool = rng.permutation(np.flatnonzero(labels == label))
        if len(pool) < n + m:
            raise ValueError("Insufficient examples for the requested split")
        train.extend(pool[:n])
        val.extend(pool[n:n + m])
    return np.array(train), np.array(val)


def tensors(images, labels):
    return torch.tensor(images, dtype=torch.float32).div_(255), torch.tensor(labels, dtype=torch.long)


def training_data(cfg):
    x, y = read_idx("train")
    train, val = indices(y, cfg)
    return *tensors(x[train], y[train]), *tensors(x[val], y[val])


def corrupt(labels, rate, seed):
    """Flip a fixed number in every class. Offsets 1..9 exclude the true label."""
    rng = np.random.default_rng([seed, 1])
    true = labels.numpy()
    observed = true.copy()
    for label in range(10):
        pool = np.flatnonzero(true == label)
        idx = rng.choice(pool, size=round(rate * len(pool)), replace=False)
        observed[idx] = (label + rng.integers(1, 10, size=len(idx))) % 10
    return torch.from_numpy(observed)


if __name__ == "__main__":
    download()
