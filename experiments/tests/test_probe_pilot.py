"""End-to-end diagnostic on two layouts, when the simulation stack is installed."""

import os
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.evaluation import evaluate
from experiments.verifiers import CenterVerifier


@unittest.skipUnless(
    all(find_spec(name) for name in ("mujoco", "PIL", "numpy"))
    and (os.name == "nt" or os.getenv("DISPLAY") or os.getenv("MUJOCO_GL") in ("egl", "osmesa")),
    "Requires MuJoCo and a rendering backend",
)
class ProbePilotTests(unittest.TestCase):
    def test_two_complementary_probes_and_retry_cost(self):
        from experiments.pilot.probe_pilot import prepare_pilot

        with TemporaryDirectory() as temp:
            root = Path(temp)
            data = root / "data"
            prepare_pilot(data, seed=30, pairs_per_condition=1)
            policies = ("passive", "fixed_side", "fixed_wait", "preferred_probe", "side_or_retry")
            rows = evaluate(data, root / "out", CenterVerifier(), policies, 0.8, None, {})
            results = {r["policy"]: r for r in rows if r["task"] == "all"}
            for name, difference in zip(policies, (0, 0.5, 0.5, 1, 0.5)):
                row = results[name]
                self.assertEqual(row["true_release_rate"] - row["false_release_rate"], difference)
            for name, duration in (("preferred_probe", 1.742), ("side_or_retry", 1.574)):
                self.assertEqual(results[name]["false_releases"], 0)
                self.assertAlmostEqual(results[name]["mean_sim_seconds"], duration)
