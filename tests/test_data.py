import os
import struct
import tempfile
import unittest

import numpy as np
import torch

from helpers import ROOT  # noqa: F401
from mts.config import scientific_config
from mts.data import (DataIntegrityError, DataProvider, PhaseError, PilotAccessToken, load_mnist_train, make_split,
                      make_views, normalize, read_idx, split_hashes)


def _write_idx(path, magic, count, dims, payload):
    with open(path, "wb") as f:
        f.write(struct.pack(">II", magic, count))
        for d in dims:
            f.write(struct.pack(">I", d))
        f.write(payload)


class TestIdx(unittest.TestCase):
    def test_valid_and_invalid_headers(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "x")
            data = np.arange(2 * 3 * 3, dtype=np.uint8)
            _write_idx(p, 2051, 2, (3, 3), data.tobytes())
            a = read_idx(p, 2051, 2, (3, 3))
            np.testing.assert_array_equal(a, data.reshape(2, 3, 3))
            with self.assertRaises(DataIntegrityError):
                read_idx(p, 2049, 2, (3, 3))          # wrong magic
            with self.assertRaises(DataIntegrityError):
                read_idx(p, 2051, 3, (3, 3))          # wrong count
            with self.assertRaises(DataIntegrityError):
                read_idx(p, 2051, 2, (3, 4))          # wrong shape
            _write_idx(p, 2051, 2, (3, 3), data.tobytes()[:-1])
            with self.assertRaises(DataIntegrityError):
                read_idx(p, 2051, 2, (3, 3))          # truncated payload


class TestRealSplit(unittest.TestCase):
    """Uses the read-only official MNIST *training* labels; never the t10k files."""

    @classmethod
    def setUpClass(cls):
        cls.cfg = scientific_config()
        _, cls.labels, cls.hashes = load_mnist_train(cls.cfg["data"])
        cls.split = make_split(cls.labels, cls.cfg["data"])

    def test_source_counts(self):
        self.assertEqual(len(self.labels), 60000)
        self.assertEqual(sorted(self.hashes), ["images_sha256", "labels_sha256"])

    def test_stratified_counts(self):
        for name, n in (("train", 300), ("val", 100), ("pilot", 200)):
            self.assertEqual(np.bincount(self.labels[self.split[name]], minlength=10).tolist(), [n] * 10, name)
        self.assertEqual(len(self.split["technical"]), 32)

    def test_original_id_disjointness_and_coverage(self):
        sets = {k: set(v.tolist()) for k, v in self.split.items()}
        names = list(sets)
        for i, a in enumerate(names):
            self.assertEqual(len(sets[a]), len(self.split[a]), f"duplicates in {a}")
            for b in names[i + 1:]:
                self.assertFalse(sets[a] & sets[b], f"{a} and {b} overlap")
        self.assertEqual(len(set().union(*sets.values())), 6032)
        self.assertTrue(all(0 <= i < 60000 for s in sets.values() for i in s))

    def test_split_deterministic(self):
        again = make_split(self.labels, self.cfg["data"])
        self.assertEqual(split_hashes(again), split_hashes(self.split))
        other = dict(self.cfg["data"], split_seed=self.cfg["data"]["split_seed"] + 1)
        self.assertNotEqual(split_hashes(make_split(self.labels, other))["train"], split_hashes(self.split)["train"])


class TestRot90(unittest.TestCase):
    def test_c4_group_inverse_and_composition(self):
        x = torch.randn(3, 1, 28, 28)
        r = lambda t, k: torch.rot90(t, k, dims=(-2, -1))  # noqa: E731
        self.assertTrue(torch.equal(r(x, 4), x))
        for a in range(4):
            self.assertTrue(torch.equal(r(r(x, a), -a), x))          # exact inverse
            for b in range(4):
                self.assertTrue(torch.equal(r(r(x, a), b), r(x, (a + b) % 4)))   # composition

    def test_rot90_pixel_convention(self):
        m = torch.arange(9.0).view(3, 3)
        # k=1 is counter-clockwise: out[i, j] = in[j, W-1-i]
        expect = torch.tensor([[2.0, 5, 8], [1, 4, 7], [0, 3, 6]])
        self.assertTrue(torch.equal(torch.rot90(m, 1, dims=(-2, -1)), expect))

    def test_views_after_split_are_exact(self):
        x = np.random.default_rng(0).normal(size=(5, 28, 28)).astype(np.float32)
        v = make_views(x)
        self.assertEqual(tuple(v.shape), (5, 4, 1, 28, 28))
        for t in range(4):
            self.assertTrue(torch.equal(v[:, t, 0], torch.rot90(torch.from_numpy(x), t, dims=(-2, -1))))
        # rotation is a pixel permutation: multiset of values is preserved exactly
        self.assertTrue(torch.equal(v[:, 1].flatten(1).sort(1).values, v[:, 0].flatten(1).sort(1).values))

    def test_normalisation_constants(self):
        u8 = np.array([[0, 255]], dtype=np.uint8)
        out = normalize(u8, scientific_config()["data"])
        np.testing.assert_allclose(out, [[(0 - 0.1307) / 0.3081, (1 - 0.1307) / 0.3081]], rtol=1e-6)
        self.assertEqual(out.dtype, np.float32)


class TestPilotGuard(unittest.TestCase):
    def test_pilot_requires_token(self):
        p = DataProvider.__new__(DataProvider)  # no data loaded: the guard must fire first
        with self.assertRaises(PhaseError):
            p.pilot_views(None)
        with self.assertRaises(PhaseError):
            p.pilot_views(object())

    def test_token_issuer_restricted(self):
        with self.assertRaises(PhaseError):
            PilotAccessToken("/tmp/x", [], _issuer="somebody")


if __name__ == "__main__":
    unittest.main()
