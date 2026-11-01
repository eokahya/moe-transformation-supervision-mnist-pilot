import csv
import json
import math
import os
import tempfile
import unittest

import numpy as np
import torch

from helpers import tiny_config, tiny_viewset
from mts.models import build_model
from mts.rng import gumbel_schedule, order_schedule
from mts.train import NonFiniteError, compute_losses, mix_logits, tau_for_epoch, train_run

CPU = torch.device("cpu")


class TestLossesAndGradients(unittest.TestCase):
    def setUp(self):
        self.tcfg = tiny_config()["train"]
        g = torch.Generator().manual_seed(0)
        self.z = torch.randn(5, 4, generator=g, dtype=torch.float64)
        self.lg = torch.randn(5, 4, 10, generator=g, dtype=torch.float64)
        self.noise = torch.randn(5, 4, generator=g, dtype=torch.float64)
        self.y = torch.tensor([0, 3, 9, 3, 1])
        self.t = torch.tensor([0, 1, 2, 3, 1])

    def test_manual_mixture_and_loss_reference(self):
        tau = 0.9
        comps, _, mixed = compute_losses("S", {"gate_logits": self.z, "expert_logits": self.lg},
                                         self.y, self.t, self.noise, tau, self.tcfg)
        z, lg, n = self.z.numpy(), self.lg.numpy(), self.noise.numpy()
        task = ce = ent = 0.0
        qs = []
        for i in range(5):
            a = (z[i] + n[i]) / tau
            w = np.exp(a - a.max()) / np.exp(a - a.max()).sum()
            mix = sum(w[e] * lg[i, e] for e in range(4))
            np.testing.assert_allclose(mixed[i].detach().numpy(), mix, atol=1e-12)
            task += -(mix[self.y[i]] - math.log(np.exp(mix).sum())) / 5
            q = np.exp(z[i]) / np.exp(z[i]).sum()
            qs.append(q)
            ce += -math.log(q[self.t[i]]) / 5
            ent += -(q * np.log(q)).sum() / 5
        bal = ((np.mean(qs, axis=0) - 0.25) ** 2).mean()
        self.assertAlmostEqual(float(comps["task_ce"]), task, places=10)
        self.assertAlmostEqual(float(comps["gate_ce"]), ce, places=10)
        self.assertAlmostEqual(float(comps["entropy"]), ent, places=10)
        self.assertAlmostEqual(float(comps["balance"]), bal, places=12)
        self.assertAlmostEqual(float(comps["total"]), task + ce + 0.1 * bal + 0.01 * ent, places=10)

    def test_analytic_gradient_wrt_expert_logits(self):
        lg = self.lg.clone().requires_grad_(True)
        tau = 1.2
        comps, _, mixed = compute_losses("S", {"gate_logits": self.z, "expert_logits": lg},
                                         self.y, self.t, self.noise, tau, self.tcfg)
        comps["task_ce"].backward()
        w = torch.softmax((self.z + self.noise) / tau, 1)
        p = torch.softmax(mixed.detach(), 1)
        onehot = torch.nn.functional.one_hot(self.y, 10).double()
        expected = w.unsqueeze(-1) * (p - onehot).unsqueeze(1) / 5
        torch.testing.assert_close(lg.grad, expected, rtol=1e-10, atol=1e-12)

    def test_gradient_flow_and_gate_ce_has_no_expert_gradient(self):
        m = build_model("S", 17)
        x = torch.randn(8, 1, 28, 28)
        y, t = torch.randint(0, 10, (8,)), torch.randint(0, 4, (8,))
        out = m(x)
        comps, _, _ = compute_losses("S", out, y, t, torch.zeros(8, 4), 1.0, self.tcfg)
        expert_params = [p for p in m.experts.parameters()]
        grads = torch.autograd.grad(comps["gate_ce"], expert_params, allow_unused=True, retain_graph=True)
        self.assertTrue(all(g is None or float(g.abs().max()) == 0 for g in grads))
        comps["total"].backward()
        for name, p in m.named_parameters():
            self.assertIsNotNone(p.grad, name)
            self.assertGreater(float(p.grad.abs().sum()), 0, name)

    def test_u_objective_ignores_transform_labels(self):
        m = build_model("U", 17)
        x = torch.randn(8, 1, 28, 28)
        y = torch.randint(0, 10, (8,))
        totals = []
        for t in (torch.zeros(8, dtype=torch.long), torch.full((8,), 3)):
            comps, _, _ = compute_losses("U", m(x), y, t, torch.zeros(8, 4), 1.0, self.tcfg)
            totals.append(float(comps["total"]))
            self.assertFalse(comps["gate_ce"].requires_grad)
        self.assertEqual(totals[0], totals[1])

    def test_baux_rotation_loss_reaches_shared_trunk_only_in_baux(self):
        x = torch.randn(8, 1, 28, 28)
        y, t = torch.randint(0, 10, (8,)), torch.randint(0, 4, (8,))
        m = build_model("Baux", 17)
        comps, _, _ = compute_losses("Baux", m(x), y, t, None, 1.0, self.tcfg)
        g = torch.autograd.grad(comps["rot_ce"], [m.trunk.conv1.weight, m.class_head.weight], allow_unused=True)
        self.assertGreater(float(g[0].abs().sum()), 0)
        self.assertTrue(g[1] is None or float(g[1].abs().sum()) == 0)
        comps_p, _, _ = compute_losses("Bplain", build_model("Bplain", 17)(x), y, t, None, 1.0, self.tcfg)
        self.assertNotIn("rot_ce", comps_p)

    def test_tau_schedule(self):
        taus = [tau_for_epoch(e, 20, 1.5, 0.7) for e in range(1, 21)]
        self.assertAlmostEqual(taus[0], 1.5)
        self.assertAlmostEqual(taus[-1], 0.7)
        np.testing.assert_allclose(np.diff(taus), -0.8 / 19)


class TestCounterfactualControl(unittest.TestCase):
    """PROTOCOL amendment 5: U and S with the auxiliary weight forced to 0 are the same intervention."""

    def _one_update(self, arm, gate_w, device=CPU):
        cfg = tiny_config(batch_size=64)  # 16 originals x 4 views = 64 -> exactly one update
        cfg["train"]["gate_ce_w"][arm] = gate_w
        vs = tiny_viewset(16, seed=8).to(device)
        m = build_model(arm, 17)
        with tempfile.TemporaryDirectory() as d:
            summary = train_run(m, arm, 17, vs, cfg, device, d, epochs=1)
            with open(os.path.join(d, "epochs.csv")) as f:
                row = next(csv.DictReader(f))
        opt = summary["optimizer"]
        adam = [opt.state[p] for p in m.parameters()]
        return m, row, adam, summary

    def _loss_and_grads(self, arm, gate_w):
        cfg = tiny_config()["train"]
        cfg["gate_ce_w"] = dict(cfg["gate_ce_w"], **{arm: gate_w})
        m = build_model(arm, 17)
        vs = tiny_viewset(6, seed=9)
        x = vs.views.reshape(-1, 1, 28, 28)
        y = torch.as_tensor(vs.labels).repeat_interleave(4)
        t = torch.arange(4).repeat(6)
        g = gumbel_schedule(17, 24, 1, cfg["gumbel_clamp"])[0]
        comps, _, _ = compute_losses(arm, m(x), y, t, g, 1.3, cfg)
        comps["total"].backward()
        return comps, {n: p.grad.clone() for n, p in m.named_parameters()}

    def test_u_equals_s_with_lambda_zero(self):
        cu, gu = self._loss_and_grads("U", 0.0)
        cs, gs = self._loss_and_grads("S", 0.0)
        self.assertEqual(float(cu["total"]), float(cs["total"]))      # identical loss (exact, CPU)
        for n in gu:
            self.assertTrue(torch.equal(gu[n], gs[n]), n)              # identical gradients
        mu, ru, au, su = self._one_update("U", 0.0)
        ms, rs, as_, ss = self._one_update("S", 0.0)
        self.assertEqual(su["schedule"], ss["schedule"])               # same order and Gumbel noise
        self.assertEqual(su["initial_state_sha256"], ss["initial_state_sha256"])
        self.assertEqual(su["final_state_sha256"], ss["final_state_sha256"])   # identical Adam update
        for a, b in zip(au, as_):
            self.assertTrue(torch.equal(a["exp_avg"], b["exp_avg"]) and torch.equal(a["exp_avg_sq"], b["exp_avg_sq"]))
        self.assertEqual(ru["total"], rs["total"])

    def test_lambda_one_changes_gate_gradients_but_not_raw_expert_gradients(self):
        """Gate CE has no direct expert gradient: pre-clipping expert grads are identical for lambda 0 and 1.
        The UPDATES can still differ slightly because clip_grad_norm_ uses one global norm over all
        parameters (an indirect coupling, documented in IMPLEMENTATION_REPORT)."""
        _, g0 = self._loss_and_grads("S", 0.0)
        _, g1 = self._loss_and_grads("S", 1.0)
        for n in g0:
            if n.startswith("experts."):
                self.assertTrue(torch.equal(g0[n], g1[n]), n)
        self.assertFalse(torch.equal(g0["gate.fc2.weight"], g1["gate.fc2.weight"]))

    @unittest.skipUnless(torch.backends.mps.is_available(), "MPS unavailable: MPS identity check NOT RUN")
    def test_u_equals_s_with_lambda_zero_on_mps(self):
        _, _, _, su = self._one_update("U", 0.0, torch.device("mps"))
        _, _, _, ss = self._one_update("S", 0.0, torch.device("mps"))
        self.assertEqual(su["final_state_sha256"], ss["final_state_sha256"])


class TestGumbelOnCpu(unittest.TestCase):
    def test_schedule_built_on_cpu_and_finite(self):
        noise = gumbel_schedule(17, 100, 2, (1e-7, 1 - 1e-7))
        self.assertEqual(noise.device.type, "cpu")
        self.assertEqual(noise.dtype, torch.float32)
        self.assertTrue(torch.isfinite(noise).all())


class TestTrainLoop(unittest.TestCase):
    def test_in_run_deadline_saves_interrupt_checkpoint(self):
        import time
        from mts.train import CampaignInterrupted
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(CampaignInterrupted):
                train_run(build_model("Csmall", 1), "Csmall", 1, tiny_viewset(2), tiny_config(), CPU, d,
                          epochs=1, deadline=time.perf_counter() - 1)
            ck = torch.load(os.path.join(d, "interrupted.pt"), weights_only=False)
            self.assertEqual(ck["info"]["status"], "INTERRUPTED")

    def test_sample_weighted_epoch_losses_with_unequal_last_batch(self):
        """lr=0 keeps weights fixed, so the logged epoch mean can be replayed by hand: batches 3,3,2."""
        cfg = tiny_config(batch_size=3, lr=0.0)
        vs = tiny_viewset(2, seed=7)
        with tempfile.TemporaryDirectory() as d:
            m = build_model("S", 9001)
            train_run(m, "S", 9001, vs, cfg, CPU, d, epochs=1)
            with open(os.path.join(d, "epochs.csv")) as f:
                row = next(csv.DictReader(f))
        ref = build_model("S", 9001)
        order = order_schedule(9001, 8, 1)[0]
        noise = gumbel_schedule(9001, 8, 1, cfg["train"]["gumbel_clamp"])[0]
        tau = tau_for_epoch(1, 1, 1.5, 0.7)
        total, correct, batch_means = 0.0, 0, []
        for sl in (slice(0, 3), slice(3, 6), slice(6, 8)):
            v = order[sl]
            o, t = v // 4, v % 4
            x = vs.views[o, t]
            y = torch.as_tensor(vs.labels)[o]
            with torch.no_grad():
                comps, _, logits = compute_losses("S", ref(x), y, t, noise[sl], tau, cfg["train"])
            total += float(comps["task_ce"]) * len(v)
            batch_means.append(float(comps["task_ce"]))
            correct += int((logits.argmax(1) == y).sum())
        self.assertAlmostEqual(float(row["task_ce"]), total / 8, places=5)
        self.assertAlmostEqual(float(row["train_stochastic_acc"]), correct / 8)
        self.assertNotAlmostEqual(np.mean(batch_means), total / 8, places=5)  # batch-mean averaging would differ
        self.assertEqual(int(row["steps"]), 3)


class TestNonFinite(unittest.TestCase):
    def _run(self, where, arm="S"):
        cfg = tiny_config(batch_size=4)
        vs = tiny_viewset(3, seed=1)
        d = tempfile.mkdtemp()
        m = build_model(arm, 9001)
        with self.assertRaises(NonFiniteError) as ctx:
            train_run(m, arm, 9001, vs, cfg, CPU, d, epochs=2, inject_nonfinite={"step": 1, "where": where})
        return ctx.exception, d

    def test_input_injection_writes_complete_checkpoint_and_raises(self):
        err, d = self._run("input")
        self.assertEqual(err.tensor_name, "input")
        ck = torch.load(err.checkpoint_path, weights_only=False)
        for key in ("model_state", "optimizer_state", "grads", "torch_cpu_rng_state", "batch", "info"):
            self.assertIn(key, ck)
        info = ck["info"]
        self.assertEqual(info["global_step"], 1)
        self.assertEqual(len(info["sample_original_ids"]), 4)
        self.assertEqual(set(info["loss_components"]), {"task_ce", "gate_ce", "balance", "entropy", "total"})
        self.assertTrue(math.isnan(info["loss_components"]["task_ce"]))
        self.assertTrue(ck["optimizer_state"]["state"])  # one finite update already happened
        for v in ck["model_state"].values():
            self.assertTrue(torch.isfinite(v).all())  # pre-update weights preserved
        with open(os.path.join(d, "failure", "first_nonfinite.json")) as f:
            self.assertEqual(json.load(f)["first_nonfinite_tensor"], "input")

    def test_param_injection_names_first_bad_forward_tensor(self):
        err, _ = self._run("param")  # gate.fc1.weight = inf
        self.assertEqual(err.tensor_name, "gate.hidden")
        err_b, _ = self._run("param", arm="Bplain")  # trunk.conv1.weight = inf
        self.assertEqual(err_b.tensor_name, "trunk.conv1")

    def test_intermediate_feature_injection_detected_before_backward(self):
        cfg = tiny_config(batch_size=4)
        vs = tiny_viewset(3, seed=1)
        for arm, module_path, expected in (("S", ("experts", 2, "trunk", "conv2"), "experts.2.conv2"),
                                           ("Cwide", ("h", "fc1"), "h.fc1"),
                                           ("Baux", ("hidden",), "hidden")):
            m = build_model(arm, 9001)
            mod = m
            for part in module_path:
                mod = mod[part] if isinstance(part, int) else getattr(mod, part)
            mod.register_forward_hook(lambda _m, _i, out: out * float("nan"))
            with tempfile.TemporaryDirectory() as d:
                with self.assertRaises(NonFiniteError) as ctx:
                    train_run(m, arm, 9001, vs, cfg, CPU, d, epochs=1)
                self.assertEqual(ctx.exception.tensor_name, expected, arm)
                ck = torch.load(ctx.exception.checkpoint_path, weights_only=False)
                self.assertEqual(ck["info"]["stage"], "forward/loss (before backward)")
                self.assertTrue(all(g is None for g in ck["grads"].values()))  # backward never ran
                self.assertFalse(ck["optimizer_state"]["state"])               # no update happened
                self.assertEqual(tuple(ck["batch"]["x"].shape), (4, 1, 28, 28))

    def test_grad_injection(self):
        err, _ = self._run("grad")
        self.assertTrue(err.tensor_name.startswith("grad."), err.tensor_name)

    def test_first_checkpoint_never_overwritten(self):
        from mts.train import write_failure_checkpoint
        m = build_model("Bplain", 1)
        opt = torch.optim.Adam(m.parameters())
        with tempfile.TemporaryDirectory() as d:
            p1 = write_failure_checkpoint(d, m, opt, {"n": 1})
            write_failure_checkpoint(d, m, opt, {"n": 2})
            self.assertEqual(torch.load(p1, weights_only=False)["info"]["n"], 1)

    def test_nonfinite_eval_is_rejected_before_prediction(self):
        from mts.infer import NonFiniteEvalError, evaluate_viewset
        m = build_model("S", 1)
        with torch.no_grad():
            m.experts[2].head.bias[0] = float("nan")
        with self.assertRaises(NonFiniteEvalError) as ctx:
            evaluate_viewset(m, tiny_viewset(2), CPU, 3)
        self.assertEqual(ctx.exception.tensor_name, "expert_logits")
        self.assertEqual(ctx.exception.view_range, (0, 3))

    def test_finite_raw_logits_that_overflow_are_rejected_before_prediction(self):
        """Raw FP32 logits are finite, but scaling by 1/0.7 or the mixture reduction overflows."""
        from mts.infer import NonFiniteEvalError, evaluate_viewset

        class Overflow(torch.nn.Module):
            kind = "moe"

            def __init__(self, gate_value, expert_value):
                super().__init__()
                self.gate_value, self.expert_value = gate_value, expert_value

            def forward(self, x, collect=False):
                b = x.shape[0]
                z = torch.zeros(b, 4)
                z[:, 0] = self.gate_value
                lg = torch.full((b, 4, 10), self.expert_value)
                out = {"gate_logits": z, "expert_logits": lg}
                if collect:
                    out["features"] = []
                return out

        big = torch.finfo(torch.float32).max / 1.2  # finite, but big / 0.7 overflows to inf -> softmax NaN
        model = Overflow(big, 1.0)
        self.assertTrue(torch.isfinite(model(torch.zeros(1, 1, 28, 28))["gate_logits"]).all())
        with self.assertRaises(NonFiniteEvalError) as ctx:
            evaluate_viewset(model, tiny_viewset(2), CPU, 3)
        self.assertEqual(ctx.exception.tensor_name, "routing_q_tau_primary")
        # z / 1.0 stays finite, so the secondary routing is fine: the primary scaling alone triggers rejection
        self.assertTrue(torch.isfinite(torch.softmax(torch.tensor([[big, 0.0, 0.0, 0.0]]), 1)).all())

        # A convex mixture of finite logits cannot overflow beyond rounding, so the mixed-logit check is
        # verified by wiring: a mixer returning inf must be caught before any argmax.
        from unittest import mock
        with mock.patch("mts.infer.mix_logits", lambda lg, w: torch.full(lg.shape[:1] + lg.shape[2:], float("inf"))):
            with self.assertRaises(NonFiniteEvalError) as ctx:
                evaluate_viewset(Overflow(1.0, 1.0), tiny_viewset(2), CPU, 3)
        self.assertEqual(ctx.exception.tensor_name, "mixed_logits_tau_primary")

    def test_nonfinite_validation_diagnostic_writes_checkpoint(self):
        cfg = tiny_config(batch_size=8)
        m = build_model("Bplain", 9001)

        def hook(_m, _i, out):  # finite in training mode, NaN in eval mode
            return out if _m.training else out * float("nan")
        m.hidden.register_forward_hook(hook)
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(NonFiniteError) as ctx:
                train_run(m, "Bplain", 9001, tiny_viewset(2), cfg, CPU, d, epochs=1, val_set=tiny_viewset(2, seed=3))
            self.assertEqual(ctx.exception.tensor_name, "hidden")
            ck = torch.load(ctx.exception.checkpoint_path, weights_only=False)
            self.assertEqual(ck["info"]["stage"], "validation diagnostic evaluation")


class TestEvalWeighting(unittest.TestCase):
    def test_eval_batch_size_invariance_and_hand_count(self):
        from mts.infer import evaluate_viewset
        from mts.metrics import accuracy, device_correctness

        class Stub(torch.nn.Module):
            kind = "single"

            def forward(self, x, collect=False):  # predicts class = round(top-left pixel) mod 10
                c = x[:, 0, 0, 0].round().long() % 10
                out = {"class_logits": torch.nn.functional.one_hot(c, 10).float()}
                if collect:
                    out["features"] = []
                return out

        vs = tiny_viewset(3)
        vs.views.zero_()
        labels = np.array([1, 2, 3])
        vs.labels = labels
        # views: original 0 correct on t=0,1; original 1 correct on t=3; original 2 correct on all 4 -> 7/12
        for o, ts in ((0, (0, 1)), (1, (3,)), (2, (0, 1, 2, 3))):
            for t in ts:
                vs.views[o, t, 0, 0, 0] = float(labels[o])
        accs = []
        for bs in (5, 12, 7):  # 5,5,2 and 7,5: unequal last batches
            res = evaluate_viewset(Stub(), vs, CPU, bs)
            accs.append(accuracy(device_correctness(res, labels, "soft07")))
        self.assertEqual(accs, [7 / 12] * 3)
        flat = device_correctness(res, labels, "soft07").ravel()
        batch_avg = np.mean([flat[0:5].mean(), flat[5:10].mean(), flat[10:12].mean()])
        self.assertNotAlmostEqual(batch_avg, 7 / 12)


if __name__ == "__main__":
    unittest.main()
