"""Shared fixtures for the unittest suite. Synthetic tensors only; no scientific data."""
import copy
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from mts.config import technical_smoke_config  # noqa: E402
from mts.data import PhaseError, PilotAccessToken, ViewSet, make_views  # noqa: E402


def tiny_viewset(n, seed=0, name="tiny", id_offset=0):
    g = np.random.default_rng(seed)
    x = g.normal(size=(n, 28, 28)).astype(np.float32)
    labels = g.integers(0, 10, size=n)
    return ViewSet(name, np.arange(n) + id_offset, labels, make_views(x))


def tiny_config(**train_overrides):
    cfg = copy.deepcopy(technical_smoke_config())
    cfg["train"].update(train_overrides)
    return cfg


class StubProvider:
    """In-memory provider with the same interface/guard as DataProvider (synthetic images)."""

    def __init__(self, n_train=4, n_val=3, n_pilot=3):
        self.train = tiny_viewset(n_train, 1, "train", 0)
        self.val = tiny_viewset(n_val, 2, "val", 100)
        self.pilot = tiny_viewset(n_pilot, 3, "pilot", 200)
        self.tech = tiny_viewset(32, 4, "technical", 300)
        self.file_hashes = {"images_sha256": "stub", "labels_sha256": "stub"}
        self.split = {"train": self.train.ids, "val": self.val.ids, "pilot": self.pilot.ids, "technical": self.tech.ids}
        self.split_hashes = {k: "stub-" + k for k in self.split}
        self.role_ids = {"train": self.train.ids, "val": self.val.ids, "pilot": self.pilot.ids}
        self.pilot_requests = 0

    def train_views(self):
        return self.train

    def val_views(self):
        return self.val

    def technical_views(self):
        return self.tech

    def pilot_views(self, token):
        if not isinstance(token, PilotAccessToken):
            raise PhaseError("token required")
        self.pilot_requests += 1
        return self.pilot


def stub_manifest(cfg, out_dir, provider):
    return {"config": cfg, "output_dir": os.path.abspath(out_dir), "mode": cfg["mode"],
            "data_file_sha256": provider.file_hashes, "split_sha256": provider.split_hashes,
            "_manifest_sha256": "stub"}


def mps_available():
    return torch.backends.mps.is_available()
