"""Raw MNIST *training* IDX loading, fixed split, exact rot90 views, guarded pilot access.

Only the official training files are ever opened. The t10k files are never referenced.
"""
import hashlib
import struct

import numpy as np
import torch

from .config import N_TRANSFORMS

IDX_IMAGES_MAGIC = 2051
IDX_LABELS_MAGIC = 2049


class DataIntegrityError(RuntimeError):
    pass


class PhaseError(RuntimeError):
    """Raised when pilot-evaluation data is requested before the training phase is complete."""


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_array(a):
    a = np.ascontiguousarray(a)
    h = hashlib.sha256()
    h.update(str(a.dtype).encode())
    h.update(str(a.shape).encode())
    h.update(a.tobytes())
    return h.hexdigest()


def read_idx(path, expected_magic, expected_count, expected_item_shape):
    with open(path, "rb") as f:
        raw = f.read()
    if len(raw) < 8:
        raise DataIntegrityError(f"{path}: truncated header")
    magic, count = struct.unpack(">II", raw[:8])
    if magic != expected_magic:
        raise DataIntegrityError(f"{path}: magic {magic} != {expected_magic}")
    if count != expected_count:
        raise DataIntegrityError(f"{path}: count {count} != {expected_count}")
    offset = 8
    dims = []
    for _ in expected_item_shape:
        (d,) = struct.unpack(">I", raw[offset:offset + 4])
        dims.append(d)
        offset += 4
    if tuple(dims) != tuple(expected_item_shape):
        raise DataIntegrityError(f"{path}: item shape {tuple(dims)} != {tuple(expected_item_shape)}")
    n_bytes = count * int(np.prod(expected_item_shape, dtype=np.int64))
    if len(raw) - offset != n_bytes:
        raise DataIntegrityError(f"{path}: payload {len(raw) - offset} bytes != {n_bytes}")
    arr = np.frombuffer(raw, dtype=np.uint8, offset=offset).reshape((count,) + tuple(expected_item_shape))
    return arr.copy()


def load_mnist_train(data_cfg):
    images = read_idx(data_cfg["images_path"], IDX_IMAGES_MAGIC, data_cfg["n_source"], (28, 28))
    labels = read_idx(data_cfg["labels_path"], IDX_LABELS_MAGIC, data_cfg["n_source"], ())
    if labels.max() > 9:
        raise DataIntegrityError("label outside 0..9")
    hashes = {
        "images_sha256": sha256_file(data_cfg["images_path"]),
        "labels_sha256": sha256_file(data_cfg["labels_path"]),
    }
    return images, labels.astype(np.int64), hashes


def make_split(labels, data_cfg):
    """Single fixed stratified original-ID split, then a disjoint 32-ID technical set."""
    rng = np.random.default_rng(data_cfg["split_seed"])
    pc = data_cfg["per_class"]
    parts = {"train": [], "val": [], "pilot": []}
    for c in range(10):
        ids_c = np.flatnonzero(labels == c)
        perm = rng.permutation(ids_c)
        a, b, d = pc["train"], pc["train"] + pc["val"], pc["train"] + pc["val"] + pc["pilot"]
        if len(perm) < d:
            raise DataIntegrityError(f"class {c} has only {len(perm)} originals")
        parts["train"].append(perm[:a])
        parts["val"].append(perm[a:b])
        parts["pilot"].append(perm[b:d])
    split = {k: np.sort(np.concatenate(v)).astype(np.int64) for k, v in parts.items()}
    used = np.concatenate([split["train"], split["val"], split["pilot"]])
    unused = np.setdiff1d(np.arange(len(labels)), used)
    rng_t = np.random.default_rng(data_cfg["technical_seed"])
    split["technical"] = np.sort(rng_t.choice(unused, size=data_cfg["n_technical"], replace=False)).astype(np.int64)
    return split


def split_hashes(split):
    return {k: sha256_array(v) for k, v in sorted(split.items())}


def normalize(images_u8, data_cfg):
    x = images_u8.astype(np.float32) / np.float32(255.0)
    return (x - np.float32(data_cfg["norm_mean"])) / np.float32(data_cfg["norm_std"])


def make_views(x):
    """x: (N, 28, 28) float32 -> torch (N, 4, 1, 28, 28); view t = rot90(x, k=t)."""
    t = torch.from_numpy(np.ascontiguousarray(x)).unsqueeze(1)
    return torch.stack([torch.rot90(t, k, dims=(-2, -1)) for k in range(N_TRANSFORMS)], dim=1).contiguous()


class ViewSet:
    """All four exact rot90 views of a set of original IDs (views created after splitting)."""

    def __init__(self, name, ids, labels, views):
        self.name = name
        self.ids = np.asarray(ids, dtype=np.int64)
        self.labels = np.asarray(labels, dtype=np.int64)
        self.views = views  # torch (N, 4, 1, 28, 28) float32
        assert self.views.shape == (len(self.ids), N_TRANSFORMS, 1, 28, 28)

    def __len__(self):
        return len(self.ids)

    @property
    def n_views(self):
        return len(self.ids) * N_TRANSFORMS

    def to(self, device):
        return ViewSet(self.name, self.ids, self.labels, self.views.to(device))


class PilotAccessToken:
    """Issued only by campaign.authorize_pilot_access after verifying all runs completed.

    API-discipline guard against accidental early pilot access within this code base; it is not a
    security boundary (Python code could construct one deliberately)."""

    def __init__(self, run_dir, verified_runs, _issuer):
        if _issuer != "campaign.authorize_pilot_access":
            raise PhaseError("pilot tokens are issued only by campaign.authorize_pilot_access")
        self.run_dir = str(run_dir)
        self.verified_runs = tuple(verified_runs)


class DataProvider:
    """Scientific or technical data roles. Pilot images are materialised only on guarded request."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.mode = cfg["mode"]
        dcfg = cfg["data"]
        images, labels, self.file_hashes = load_mnist_train(dcfg)
        self.split = make_split(labels, dcfg)
        self.split_hashes = split_hashes(self.split)
        if self.mode == "scientific":
            roles = {"train": self.split["train"], "val": self.split["val"], "pilot": self.split["pilot"]}
        elif self.mode == "technical_smoke":
            tech = self.split["technical"]
            roles = {"train": tech[:16], "val": tech[16:24], "pilot": tech[24:32]}
        else:
            raise ValueError(f"unknown mode {self.mode}")
        self.role_ids = roles
        self._labels = labels
        # Explicit copies: the retained state holds no reference to the full array (and so no pilot pixels).
        # Pilot images are re-read from disk only after authorisation. This is an API-discipline guard
        # against accidental early access, not a security boundary.
        keep = np.concatenate([roles["train"], roles["val"], self.split["technical"]])
        self._images = {int(i): images[i].copy() for i in keep}
        del images

    def _viewset(self, name, ids, images_lookup):
        x = normalize(np.stack([images_lookup[int(i)] for i in ids]), self.cfg["data"])
        return ViewSet(name, ids, self._labels[ids], make_views(x))

    def train_views(self):
        return self._viewset("train", self.role_ids["train"], self._images)

    def val_views(self):
        return self._viewset("val", self.role_ids["val"], self._images)

    def technical_views(self):
        return self._viewset("technical", self.split["technical"], self._images)

    def pilot_views(self, token):
        if not isinstance(token, PilotAccessToken):
            raise PhaseError("pilot-evaluation data requires a PilotAccessToken from a completed campaign")
        images, labels, hashes = load_mnist_train(self.cfg["data"])
        if hashes != self.file_hashes:
            raise DataIntegrityError("MNIST training files changed between training and pilot evaluation")
        ids = self.role_ids["pilot"]
        return ViewSet("pilot", ids, labels[ids], make_views(normalize(images[ids], self.cfg["data"])))
