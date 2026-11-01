import math
import unittest

import numpy as np
import torch

from helpers import ROOT  # noqa: F401
from mts.config import ARMS, EXPECTED_PARAMS, MATCHED_CONTROLS
from mts.models import build_model, count_params, identity_hashes
from mts.rng import gumbel_schedule, order_schedule, schedule_hashes, stream_seed, uniform_to_gumbel


class TestStreams(unittest.TestCase):
    def test_stream_seeds_distinct_and_stable(self):
        names = ["order", "gumbel", "init/gate", "init/expert0", "init/expert1"]
        seeds = {(s, n): stream_seed(s, n) for s in (17, 29, 43, 9001) for n in names}
        self.assertEqual(len(set(seeds.values())), len(seeds))
        self.assertEqual(stream_seed(17, "order"), stream_seed(17, "order"))

    def test_bounded_gumbel_extremes(self):
        lo, hi = 1e-7, 1.0 - 1e-7
        u = torch.tensor([0.0, 1e-30, 1e-7, 0.5, 1 - 1e-7, 1.0], dtype=torch.float32)
        g = uniform_to_gumbel(u, lo, hi)
        self.assertTrue(torch.isfinite(g).all())
        self.assertTrue(bool((g[1:] >= g[:-1]).all()))  # monotone, clamped ends equal
        ref_lo = -math.log(-math.log(1e-7))
        hi32 = float(torch.tensor(hi, dtype=torch.float32))
        ref_hi = -math.log(-math.log(hi32))
        self.assertAlmostEqual(float(g[0]), ref_lo, places=4)
        self.assertAlmostEqual(float(g[-1]), ref_hi, delta=1e-3 * abs(ref_hi))
        self.assertLess(hi32, 1.0)  # FP32 upper clamp stays strictly below 1

    def test_schedules_identity_and_independence_from_global_rng(self):
        torch.manual_seed(0)
        a_o, a_g = order_schedule(17, 40, 3), gumbel_schedule(17, 40, 3, (1e-7, 1 - 1e-7))
        torch.manual_seed(123)
        torch.rand(1000)
        build_model("Cwide", 17)  # model construction must not perturb schedules
        b_o, b_g = order_schedule(17, 40, 3), gumbel_schedule(17, 40, 3, (1e-7, 1 - 1e-7))
        self.assertEqual(schedule_hashes(a_o, a_g), schedule_hashes(b_o, b_g))
        for e in range(3):
            self.assertEqual(sorted(a_o[e].tolist()), list(range(40)))
        c_o = order_schedule(29, 40, 3)
        self.assertFalse(torch.equal(a_o, c_o))

    def test_build_does_not_consume_global_rng(self):
        torch.manual_seed(5)
        before = torch.get_rng_state().clone()
        for a in ARMS:
            build_model(a, 17)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))


class TestModels(unittest.TestCase):
    def test_parameter_counts(self):
        for a in ARMS:
            self.assertEqual(count_params(build_model(a, 17)), EXPECTED_PARAMS[a], a)
        for c in MATCHED_CONTROLS:
            self.assertLessEqual(abs(EXPECTED_PARAMS[c] / EXPECTED_PARAMS["S"] - 1), 0.05, c)
        self.assertGreater(abs(EXPECTED_PARAMS["Csmall"] / EXPECTED_PARAMS["S"] - 1), 0.05)  # explicitly unmatched

    def test_pairing(self):
        for seed in (17, 29, 43):
            m = {a: build_model(a, seed) for a in ARMS}
            h = {a: identity_hashes(m[a]) for a in ARMS}
            self.assertEqual(h["U"]["full"], h["S"]["full"])                       # U/S exactly identical
            for a in ("Cwide", "Csmall"):
                self.assertEqual(h[a]["gate"], h["S"]["gate"])                   # shared gate init
            self.assertEqual(h["Csmall"]["h"], h["S"]["experts.0"])               # Csmall h == S expert0
            self.assertEqual(len({h["U"][f"experts.{e}"] for e in range(4)}), 4)  # U experts distinct
            e0 = m["S"].experts[0].trunk
            for a, trunk in (("Cwide", m["Cwide"].h.trunk), ("Baux", m["Baux"].trunk), ("Bplain", m["Bplain"].trunk)):
                for name in ("conv1", "conv2"):
                    self.assertTrue(torch.equal(getattr(trunk, name).weight, getattr(e0, name).weight), a)
            for name in ("trunk", "hidden", "class_head"):
                self.assertEqual(h["Baux"][name], h["Bplain"][name])              # B backbone + class head paired
            self.assertIn("rot_head", h["Baux"])
            self.assertNotIn("rot_head", h["Bplain"])
        g = {s: identity_hashes(build_model("S", s))["gate"] for s in (17, 29, 43)}
        self.assertEqual(len(set(g.values())), 3)                                 # seeds differ

    def test_construction_order_irrelevant(self):
        alone = identity_hashes(build_model("U", 29))
        for a in ("Bplain", "Cwide", "Baux"):
            build_model(a, 29)
        self.assertEqual(identity_hashes(build_model("U", 29)), alone)

    def test_init_bounds(self):
        m = build_model("Baux", 17)
        for mod in m.modules():
            if isinstance(mod, (torch.nn.Linear, torch.nn.Conv2d)):
                b = 1 / math.sqrt(mod.weight[0].numel())
                self.assertLessEqual(float(mod.weight.abs().max()), b)
                self.assertLessEqual(float(mod.bias.abs().max()), b)
                self.assertGreater(float(mod.weight.abs().max()), 0.9 * b)

    def test_tied_expert_is_inverse_rotated_shared_classifier(self):
        for arm in ("Cwide", "Csmall"):
            m = build_model(arm, 17).eval()
            x0 = torch.randn(6, 1, 28, 28)
            with torch.no_grad():
                for e in range(4):
                    ref = m.h(torch.rot90(x0, -e, dims=(-2, -1)))
                    torch.testing.assert_close(m(x0)["expert_logits"][:, e], ref, rtol=0, atol=1e-6)
                for t in range(4):  # true expert sees the canonical image
                    xt = torch.rot90(x0, t, dims=(-2, -1))
                    torch.testing.assert_close(m(xt)["expert_logits"][:, t], m.h(x0), rtol=0, atol=1e-6)

    def test_joint_channel_expert_relabel_invariance(self):
        from mts.metrics import moe_logits
        from mts.train import mix_logits
        for arm in ("U", "S"):
            m = build_model(arm, 43).eval()
            x = torch.randn(64, 1, 28, 28)
            for perm in ([1, 2, 3, 0], [3, 1, 0, 2], [2, 3, 0, 1]):
                p = build_model(arm, 43).eval()
                with torch.no_grad():
                    p.gate.fc2.weight.copy_(m.gate.fc2.weight[perm])
                    p.gate.fc2.bias.copy_(m.gate.fc2.bias[perm])
                    for new, old in enumerate(perm):
                        p.experts[new].load_state_dict(m.experts[old].state_dict())
                    a, b = m(x), p(x)
                    for tau in (0.7, 1.0):
                        sa = mix_logits(a["expert_logits"], torch.softmax(a["gate_logits"] / tau, 1))
                        sb = mix_logits(b["expert_logits"], torch.softmax(b["gate_logits"] / tau, 1))
                        self.assertLessEqual(float((sa - sb).abs().max()), 1e-5)
                for mode in ("soft", "hard"):
                    la = moe_logits(a["gate_logits"].numpy(), a["expert_logits"].numpy(), mode)
                    lb = moe_logits(b["gate_logits"].numpy(), b["expert_logits"].numpy(), mode)
                    self.assertLessEqual(float(np.abs(la - lb).max()), 1e-5)


if __name__ == "__main__":
    unittest.main()
