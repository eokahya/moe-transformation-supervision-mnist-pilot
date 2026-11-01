import json
import os
import shutil
import tempfile
import unittest

from helpers import ROOT, StubProvider, stub_manifest, tiny_config
from mts.campaign import authorize_pilot_access, run_campaign
from mts.data import PhaseError
from mts.freeze import FreezeError, create_freeze, verify_freeze


def _copy_project(dst):
    for d in ("mts", "tests"):
        shutil.copytree(os.path.join(ROOT, d), os.path.join(dst, d),
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    os.makedirs(os.path.join(dst, "docs"))
    for f in ("protocol_candidate.txt", "implementation_handoff.txt", "final_pro_amendment.txt"):
        shutil.copy(os.path.join(ROOT, "docs", f), os.path.join(dst, "docs", f))
    shutil.copy(os.path.join(ROOT, "PROTOCOL.txt"), os.path.join(dst, "PROTOCOL.txt"))


class TestFreeze(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.root = os.path.join(self.tmp, "proj")
        _copy_project(self.root)
        self.manifest = os.path.join(self.tmp, "freeze.json")
        self.out = os.path.join(self.tmp, "out")
        self.m = create_freeze(self.root, "scientific", self.manifest, self.out, data_provider=StubProvider())

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def test_clean_verification(self):
        m = verify_freeze(self.manifest, self.root)
        self.assertFalse(m["contains_scientific_metrics"])
        self.assertIn("mts/train.py", m["files"])
        for f in ("PROTOCOL.txt", "docs/protocol_candidate.txt", "docs/final_pro_amendment.txt",
                  "docs/implementation_handoff.txt"):
            self.assertIn(f, m["files"])

    def _assert_rejected(self, fragment):
        with self.assertRaises(FreezeError) as ctx:
            verify_freeze(self.manifest, self.root)
        self.assertIn(fragment, str(ctx.exception))

    def test_mutated_code_rejected(self):
        with open(os.path.join(self.root, "mts", "metrics.py"), "a") as f:
            f.write("\n# change\n")
        self._assert_rejected("mutated: mts/metrics.py")

    def test_mutated_protocol_rejected(self):
        with open(os.path.join(self.root, "PROTOCOL.txt"), "a") as f:
            f.write("x")
        self._assert_rejected("mutated: PROTOCOL.txt")

    def test_extra_and_missing_rejected(self):
        with open(os.path.join(self.root, "mts", "sneaky.py"), "w") as f:
            f.write("")
        self._assert_rejected("extra: mts/sneaky.py")
        os.remove(os.path.join(self.root, "mts", "sneaky.py"))
        os.remove(os.path.join(self.root, "tests", "test_metrics.py"))
        self._assert_rejected("missing: tests/test_metrics.py")

    def test_config_tamper_rejected(self):
        with open(self.manifest) as f:
            m = json.load(f)
        m["config"]["train"]["epochs"] = 19
        with open(self.manifest, "w") as f:
            json.dump(m, f)
        self._assert_rejected("config differs")

    def test_refuses_overwrite_and_existing_output(self):
        with self.assertRaises(FreezeError):
            create_freeze(self.root, "scientific", self.manifest, self.out + "2", data_provider=StubProvider())
        os.makedirs(self.out)
        with self.assertRaises(FreezeError):
            create_freeze(self.root, "scientific", self.manifest + "b", self.out, data_provider=StubProvider())

    def test_pycache_ignored(self):
        os.makedirs(os.path.join(self.root, "mts", "__pycache__"), exist_ok=True)
        with open(os.path.join(self.root, "mts", "__pycache__", "x.cpython-311.pyc"), "w") as f:
            f.write("")
        verify_freeze(self.manifest, self.root)


class TestCampaignPhases(unittest.TestCase):
    """Tiny synthetic campaigns (technical_smoke config, 1 seed, 1 epoch) on the default device."""

    def _manifest(self, d, **overrides):
        cfg = tiny_config(epochs=1, batch_size=8)
        cfg["runtime"].update(overrides)
        cfg["analysis"]["bootstrap_n"] = 200
        prov = StubProvider()
        return stub_manifest(cfg, os.path.join(d, "run"), prov), prov

    def test_full_campaign_pilot_once_and_guards(self):
        from mts.analysis import analyze
        with tempfile.TemporaryDirectory() as d:
            m, prov = self._manifest(d)
            with self.assertRaises(PhaseError):
                authorize_pilot_access(m["output_dir"])  # before any training
            st = run_campaign(m, m["output_dir"], provider=prov, require_mps=False)
            self.assertTrue(st["training_complete"])
            self.assertIs(st["pilot_evaluated"], True)
            self.assertEqual(prov.pilot_requests, 1)
            self.assertEqual(sorted(os.listdir(os.path.join(m["output_dir"], "pilot")))[-1], "seed9001_U.npz")
            with self.assertRaises(PhaseError):
                authorize_pilot_access(m["output_dir"])  # second evaluation refused
            with self.assertRaises(FreezeError):
                run_campaign(m, m["output_dir"], provider=prov, require_mps=False)  # existing output dir
            res = analyze(m["output_dir"])
            self.assertEqual(res["decision"]["label"], "NOT_APPLICABLE_TECHNICAL_SMOKE")
            self.assertIn("contrasts_soft07", res)
            self.assertTrue(os.path.exists(os.path.join(m["output_dir"], "analysis", "RAPOR_TR.md")))
            with self.assertRaises(FileExistsError):
                analyze(m["output_dir"])

    def test_checkpoint_tamper_blocks_pilot(self):
        with tempfile.TemporaryDirectory() as d:
            m, prov = self._manifest(d)
            out = m["output_dir"]
            # train only: block the automatic pilot step by making the campaign think a run is incomplete
            run_campaign(m, out, provider=prov, require_mps=False)
            shutil.rmtree(os.path.join(out, "pilot"))
            st_path = os.path.join(out, "campaign_status.json")
            with open(st_path) as f:
                st = json.load(f)
            st["pilot_evaluated"] = False
            with open(st_path, "w") as f:
                json.dump(st, f)
            with open(os.path.join(out, "runs", "seed9001_S", "final.pt"), "ab") as f:
                f.write(b"tamper")
            with self.assertRaises(PhaseError):
                authorize_pilot_access(out)

    def test_cap_interrupt_is_incomplete_and_never_reaches_pilot(self):
        from mts.analysis import analyze
        with tempfile.TemporaryDirectory() as d:
            m, prov = self._manifest(d, train_wallclock_cap_s=0.0)
            st = run_campaign(m, m["output_dir"], provider=prov, require_mps=False)
            self.assertTrue(all(r["status"] == "NOT_STARTED_CAP_REACHED" for r in st["runs"].values()))
            self.assertTrue(st["cap_exceeded"])
            self.assertFalse(st["training_complete"])
            self.assertFalse(st["pilot_evaluated"])
            self.assertEqual(prov.pilot_requests, 0)
            with self.assertRaises(PhaseError):
                authorize_pilot_access(m["output_dir"])
            res = analyze(m["output_dir"])
            self.assertEqual(res["decision"]["rule_output_on_technical_data"]["label"], "INVALID_OR_INCOMPLETE")
            self.assertNotIn("primary_soft07_acc_pp", res)


if __name__ == "__main__":
    unittest.main()
