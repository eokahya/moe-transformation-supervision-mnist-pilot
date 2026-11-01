"""Real-MPS technical checks. If MPS is unavailable these are SKIPPED and must be reported as not run."""
import unittest

import torch

from helpers import mps_available, tiny_config, tiny_viewset
from mts.config import ARMS, scientific_config
from mts.models import build_model
from mts.train import compute_losses

TOL = scientific_config()["technical"]


@unittest.skipUnless(mps_available(), "MPS unavailable: real-MPS checks NOT RUN (do not report as passed)")
class TestMPS(unittest.TestCase):
    def test_rot90_exact_on_mps(self):
        x = torch.randn(4, 1, 28, 28)
        for k in range(-3, 4):
            self.assertTrue(torch.equal(torch.rot90(x.to("mps"), k, dims=(-2, -1)).cpu(),
                                        torch.rot90(x, k, dims=(-2, -1))))

    def test_forward_agreement_within_predeclared_tolerance(self):
        from mts.technical import cpu_mps_agreement
        x = tiny_viewset(16, seed=5).views.reshape(-1, 1, 28, 28)
        for arm in ARMS:
            rep = cpu_mps_agreement(build_model(arm, 17), x, TOL["cpu_mps_atol"], TOL["cpu_mps_rtol"])
            self.assertTrue(rep["ok"], (arm, rep))

    def test_one_training_step_loss_and_gradient_agree(self):
        cfg = tiny_config()["train"]
        vs = tiny_viewset(8, seed=6)
        x = vs.views.reshape(-1, 1, 28, 28)
        y = torch.as_tensor(vs.labels).repeat_interleave(4)
        t = torch.arange(4).repeat(8)
        g = torch.randn(32, 4)
        for arm in ARMS:
            out = {}
            for dev in ("cpu", "mps"):
                m = build_model(arm, 29).to(dev)
                comps, _, _ = compute_losses(arm, m(x.to(dev)), y.to(dev), t.to(dev), g.to(dev), 1.1, cfg)
                comps["total"].backward()
                out[dev] = (float(comps["total"]), torch.cat([p.grad.flatten().cpu() for p in m.parameters()]))
            self.assertAlmostEqual(out["cpu"][0], out["mps"][0], delta=1e-4 * max(1, abs(out["cpu"][0])))
            d = (out["cpu"][1] - out["mps"][1]).abs().max()
            self.assertLessEqual(float(d), 1e-4 * max(1.0, float(out["cpu"][1].abs().max())), arm)


if __name__ == "__main__":
    unittest.main()
