import itertools
import unittest

import numpy as np

from helpers import tiny_config
from mts.metrics import (DERANGEMENTS_4, PERMUTATIONS_4, accuracy, bootstrap_indices, cluster_bootstrap,
                         contrast_summary, correctness, decide, derangement_drops, envelope_summary,
                         expert_transform_matrix, fit_channel_mapping, gate_accuracy, mismatch_flag, moe_logits,
                         no_support_upper_level, true_route_accuracy)

ACFG = tiny_config()["analysis"]


def specialised_outputs(n=6, mapping=(0, 1, 2, 3), labels=None, rng=None):
    """Expert mapping[t] is correct on transform t only; gate puts mass on mapping[t]."""
    rng = rng or np.random.default_rng(0)
    labels = labels if labels is not None else rng.integers(0, 10, n)
    gate = np.zeros((n, 4, 4))
    expert = np.zeros((n, 4, 4, 10))
    for t in range(4):
        gate[:, t, mapping[t]] = 5.0
        for e in range(4):
            wrong = (labels + 1 + e) % 10
            expert[np.arange(n), t, e, wrong] = 3.0
        expert[np.arange(n), t, mapping[t], labels] = 10.0
    return {"gate_logits": gate, "expert_logits": expert}, labels


class TestMixtures(unittest.TestCase):
    def test_soft_and_hard_against_loops(self):
        rng = np.random.default_rng(1)
        gate, expert = rng.normal(size=(3, 4, 4)), rng.normal(size=(3, 4, 4, 10))
        for tau in (0.7, 1.0):
            soft = moe_logits(gate, expert, "soft", tau)
            for i, t in itertools.product(range(3), range(4)):
                q = np.exp(gate[i, t] / tau) / np.exp(gate[i, t] / tau).sum()
                np.testing.assert_allclose(soft[i, t], sum(q[e] * expert[i, t, e] for e in range(4)), atol=1e-12)
        hard = moe_logits(gate, expert, "hard")
        for i, t in itertools.product(range(3), range(4)):
            np.testing.assert_array_equal(hard[i, t], expert[i, t, gate[i, t].argmax()])

    def test_derangements(self):
        self.assertEqual(len(DERANGEMENTS_4), 9)
        self.assertEqual(len(set(DERANGEMENTS_4)), 9)
        self.assertTrue(all(all(p[i] != i for i in range(4)) for p in DERANGEMENTS_4))
        res, labels = specialised_outputs()
        d = derangement_drops(res, labels)
        self.assertEqual(d["identity_hard_acc"], 1.0)
        for r in d["derangements"]:
            self.assertEqual(r["hard_acc"], 0.0)
            self.assertAlmostEqual(r["hard_drop_pp"], 100.0)

    def test_expert_transform_matrix_and_true_route(self):
        res, labels = specialised_outputs(mapping=(2, 0, 3, 1))
        acc, ce = expert_transform_matrix(res["expert_logits"], labels)
        expect = np.zeros((4, 4))
        for t, e in enumerate((2, 0, 3, 1)):
            expect[t, e] = 1
        np.testing.assert_array_equal(np.array(acc), expect)
        self.assertLess(np.array(ce)[0, 2], np.array(ce)[0, 0])
        self.assertEqual(true_route_accuracy(res["expert_logits"], labels, (2, 0, 3, 1)), 1.0)
        self.assertEqual(true_route_accuracy(res["expert_logits"], labels), 0.0)


class TestChannelMapping(unittest.TestCase):
    def test_recovers_permutation_and_matches_brute_force(self):
        rng = np.random.default_rng(3)
        for true in [(2, 0, 3, 1), (0, 1, 2, 3), (3, 2, 1, 0)]:
            res, _ = specialised_outputs(n=50, mapping=true, rng=rng)
            gate = res["gate_logits"] + rng.normal(scale=2.0, size=res["gate_logits"].shape)
            best, score, conf = fit_channel_mapping(gate)
            brute = max(PERMUTATIONS_4, key=lambda p: (sum(conf[t, p[t]] for t in range(4)), -PERMUTATIONS_4.index(p)))
            self.assertEqual(best, brute)
            self.assertEqual(best, true)
            self.assertAlmostEqual(gate_accuracy(gate, best), score / gate[..., 0].size)

    def test_tie_break_lexicographic(self):
        gate = np.zeros((4, 4, 4))  # every argmax is channel 0 -> all 24 tie at score 4*... pick first
        best, _, _ = fit_channel_mapping(gate)
        self.assertEqual(best, PERMUTATIONS_4[0])


class TestBootstrap(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(11)
        self.n = 40
        self.counts = {a: rng.integers(0, 5, size=(3, self.n)) for a in ("S", "U", "Cwide", "Baux", "Bplain")}

    def test_vectorised_equals_naive_reference(self):
        boot = cluster_bootstrap(self.counts, 300, 99)
        arms = boot["arms"]
        ref = np.empty_like(boot["acc_boot"])
        for start, idx in bootstrap_indices(self.n, 300, 99):
            for r in range(idx.shape[0]):
                for ai, a in enumerate(arms):
                    for s in range(3):
                        ref[start + r, ai, s] = self.counts[a][s, idx[r]].sum() / (4 * self.n)
        np.testing.assert_allclose(boot["acc_boot"], ref, atol=1e-12)

    def test_identical_arms_give_zero_and_pairing_cancels_shared_noise(self):
        c = dict(self.counts)
        c["S"] = np.maximum(c["S"], 1)
        c["Baux"] = c["S"] - 1  # every original: S has exactly one more correct view
        boot = cluster_bootstrap(c, 500, 5)
        z = contrast_summary(c, boot, "S", "S")
        self.assertEqual(z["ci_pp"], [0.0, 0.0])
        d = contrast_summary(c, boot, "S", "Baux")
        self.assertAlmostEqual(d["mean_pp"], 25.0)
        self.assertAlmostEqual(d["ci_pp"][0], 25.0)   # paired resampling: degenerate interval
        self.assertAlmostEqual(d["ci_pp"][1], 25.0)

    def test_cluster_level_standard_error(self):
        rng = np.random.default_rng(2)
        n = 400
        s = rng.integers(0, 5, size=(1, n))
        u = rng.integers(0, 5, size=(1, n))
        boot = cluster_bootstrap({"S": s, "U": u}, 4000, 7)
        dist = 100 * (boot["acc_boot"][:, 0] - boot["acc_boot"][:, 1]).mean(axis=1)
        d_orig = 100 * (s - u)[0] / 4
        analytic = d_orig.std(ddof=0) / np.sqrt(n)  # originals are the resampling unit, not views
        self.assertAlmostEqual(dist.std() / analytic, 1.0, delta=0.08)

    def test_envelope_uses_per_seed_max(self):
        boot = cluster_bootstrap(self.counts, 200, 1)
        e = envelope_summary(self.counts, boot)
        n4 = 4 * self.n
        for s in range(3):
            best = max(self.counts[c][s].sum() for c in ("Cwide", "Baux", "Bplain"))
            self.assertAlmostEqual(e["per_seed_pp"][s], 100 * (self.counts["S"][s].sum() - best) / n4)


UPPER = no_support_upper_level(ACFG)


def _contrast(mean, per_seed, ci, upper=None):
    """upper: Bonferroni one-sided upper bound; defaults to the two-sided 95% upper end."""
    return {"mean_pp": mean, "per_seed_pp": per_seed, "ci_pp": ci,
            "upper_one_sided_pp": ci[1] if upper is None else upper, "upper_one_sided_level": UPPER}


class TestDecision(unittest.TestCase):
    def _inputs(self, su=(1.0, [1, 1, 1], [0.2, 1.8]), ctrl=(2.0, [2, 2, 2], [1.0, 3.0]), env=2.0, acc=None):
        contrasts = {"S-U": _contrast(*su)}
        for c in ("Cwide", "Baux", "Bplain"):
            contrasts[f"S-{c}"] = _contrast(*ctrl)
        envelope = {"mean_pp": env}
        acc = acc or {"S": [95, 95, 95], "Cwide": [93, 93, 93], "Baux": [93, 93, 93], "Bplain": [93, 93, 93]}
        return contrasts, envelope, acc

    def test_go(self):
        self.assertEqual(decide(True, *self._inputs(), ACFG)["label"], "GO_CONFIRMATORY")

    def test_invalid_takes_precedence(self):
        self.assertEqual(decide(False, *self._inputs(), ACFG)["label"], "INVALID_OR_INCOMPLETE")

    def test_envelope_can_block_go(self):
        self.assertEqual(decide(True, *self._inputs(env=0.9), ACFG)["label"], "INCONCLUSIVE")

    def test_one_negative_seed_blocks_go(self):
        c, e, a = self._inputs(ctrl=(2.0, [3, 3.1, -0.1], [1.0, 3.0]))
        self.assertEqual(decide(True, c, e, a, ACFG)["label"], "INCONCLUSIVE")

    def test_su_ci_must_exclude_zero(self):
        self.assertEqual(decide(True, *self._inputs(su=(1.0, [1, 1, 1], [-0.1, 2])), ACFG)["label"], "INCONCLUSIVE")

    def test_no_support(self):
        c, e, a = self._inputs(ctrl=(-0.5, [-0.5, -0.4, -0.6], [-1.2, 0.3]), env=-0.6)
        a = {"S": [95, 95, 95], "Cwide": [95.5, 95.4, 95.6], "Baux": [93, 93, 93], "Bplain": [93, 93, 93]}
        self.assertEqual(decide(True, c, e, a, ACFG)["label"], "NO_SUPPORT_FOR_BANK")
        c["S-Cwide"]["upper_one_sided_pp"] = 1.1  # adjusted upper bound not below 1pp -> not NO_SUPPORT
        self.assertEqual(decide(True, c, e, a, ACFG)["label"], "INCONCLUSIVE")

    def test_no_support_uses_bonferroni_not_unadjusted_95(self):
        self.assertAlmostEqual(UPPER, 1 - 0.05 / 3)
        c, e, a = self._inputs(ctrl=(-0.5, [-0.5, -0.4, -0.6], [-1.2, 0.9]), env=-0.6)
        a = {"S": [95, 95, 95], "Cwide": [95.5, 95.4, 95.6], "Baux": [93, 93, 93], "Bplain": [93, 93, 93]}
        for k in ("S-Cwide", "S-Baux", "S-Bplain"):
            c[k]["upper_one_sided_pp"] = 1.05  # unadjusted 95% upper 0.9 < 1, adjusted 98.33% upper 1.05 >= 1
        d = decide(True, c, e, a, ACFG)
        self.assertEqual(d["label"], "INCONCLUSIVE")
        self.assertEqual(d["no_support_criteria"]["Cwide"]["bonferroni_upper_pp"], 1.05)
        c["S-Cwide"]["upper_one_sided_level"] = 0.975  # a contrast without the adjusted bound is rejected
        with self.assertRaises(ValueError):
            decide(True, c, e, a, ACFG)

    def test_one_sided_upper_percentile_from_bootstrap(self):
        rng = np.random.default_rng(4)
        counts = {k: rng.integers(0, 5, size=(3, 60)) for k in ("S", "Cwide")}
        boot = cluster_bootstrap(counts, 3000, 3)
        c = contrast_summary(counts, boot, "S", "Cwide", 0.95, upper_level=UPPER)
        dist = 100 * (boot["acc_boot"][:, 0] - boot["acc_boot"][:, 1]).mean(axis=1)
        self.assertAlmostEqual(c["upper_one_sided_pp"], float(np.percentile(dist, 100 * (1 - 0.05 / 3))))
        self.assertGreater(c["upper_one_sided_pp"], c["ci_pp"][1])  # 98.33% one-sided > 97.5% quantile

    def test_mismatch_flag(self):
        self.assertTrue(mismatch_flag(1.0, 0.25, ACFG)["MISMATCH_CONSISTENT"])
        self.assertFalse(mismatch_flag(0.99, 0.0, ACFG)["MISMATCH_CONSISTENT"])
        self.assertFalse(mismatch_flag(2.0, 0.26, ACFG)["MISMATCH_CONSISTENT"])


class TestAccuracyUnits(unittest.TestCase):
    def test_fraction_units(self):
        res, labels = specialised_outputs()
        a = accuracy(correctness(res, labels, "soft"))
        self.assertTrue(0 <= a <= 1)


if __name__ == "__main__":
    unittest.main()
