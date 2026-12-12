import json
import os
import unittest
from contextlib import redirect_stdout
from importlib.util import find_spec
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from experiments.guardian.jobs import export
from experiments.guardian.run import inputs
from experiments.mixed.evaluate import (_nearest_answer, collect, nearest, observation_key, paired_audit,
                                        read_splits, replay, summarize)
from experiments.verifiers import Assessment, Observation


class MixedTests(unittest.TestCase):
    def test_cache_uses_visible_content_and_model_not_filenames(self):
        with TemporaryDirectory() as temp:
            first, second = Path(temp) / "positive.png", Path(temp) / "negative.png"
            first.write_bytes(b"same")
            second.write_bytes(b"same")

            def key(path, frame="post", model="model_a"):
                return observation_key(Observation("task", "Verify.", ((frame, path),)), {"model": model})

            self.assertEqual(key(first), key(second))
            self.assertNotEqual(key(first), key(second, "side"))
            self.assertNotEqual(key(first), key(second, model="model_b"))
            second.write_bytes(b"different")
            self.assertNotEqual(key(first), key(second))

    def test_tied_opposite_labels_are_uncertain_in_either_order(self):
        rows = [("pair", (4, 120), True), ("pair", (4, 120), False)]
        for order in (rows, rows[::-1]):
            self.assertEqual(_nearest_answer(order, (4, 119)), Assessment(0.5, "wait"))

    @unittest.skipUnless(
        all(find_spec(name) for name in ("mujoco", "PIL", "numpy"))
        and (os.name == "nt" or os.getenv("DISPLAY") or os.getenv("MUJOCO_GL") in ("egl", "osmesa")),
        "Requires MuJoCo and a rendering backend",
    )
    def test_mixed_pairs_cache_and_intervention(self):
        from experiments.mixed.generate import prepare_mixed

        with TemporaryDirectory(dir=Path.cwd()) as temp, redirect_stdout(StringIO()):
            root = Path(temp) / "mixed"
            # Include 41-place_close-motion-0001, which exposed Mesa shading
            # differences for roundoff-sized rotations in the post frame.
            prepare_mixed(root, 41, dev_pairs=2, test_pairs=1)
            splits = read_splits(root, 1)
            self.assertEqual([len(splits[s]) for s in ("dev", "test", "stress")], [18, 18, 6])
            anonymous = Path(temp) / "guardian"
            export(root, 1, anonymous)
            jobs = inputs(anonymous)
            self.assertEqual(len(jobs), 30)
            self.assertEqual({h for job in jobs for h in job["frames"]},
                             {p.stem for p in (anonymous / "images").glob("*.png")})
            with patch("experiments.mixed.evaluate.OpenRouterVerifier.__init__", return_value=None), \
                    patch("experiments.mixed.evaluate.query", return_value=Assessment(0.5, "side")) as query:
                first = collect(root, splits, root / "cache", "test", "local")
                self.assertEqual(query.call_count, 87)
                self.assertEqual(first, collect(root, splits, root / "cache", "test", "local"))
                self.assertEqual(query.call_count, 87)

            answers = nearest(root, splits)
            policies = ("adaptive", "confirm_go", "confirm_side")
            metrics = {
                split: {p: summarize(replay(splits[split], answers, p, 0.8), p) for p in policies}
                for split in ("test", "stress")
            }
            audit = paired_audit(metrics)
            self.assertEqual(audit["paired"]["adaptive"]["stress_false_releases"], 3)
            self.assertEqual(audit["paired"]["confirm_go"]["stress_false_releases"], 0)
            mix = audit["expected_equal_mix_confirm_side_confirm_go"]["test"]
            self.assertAlmostEqual(mix["probes_per_episode"], 2 / 3)
            self.assertEqual(mix["true_releases"], 7.5)
            self.assertEqual(mix["false_releases"], 0)

            path = root / "dev" / "manifest.json"
            dev = json.loads(path.read_text(encoding="utf-8"))
            for e in dev["episodes"]:
                e["layout_id"] = e["layout_id"].replace("41-", "42-", 1)
            path.write_text(json.dumps(dev), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "disjoint"):
                read_splits(root, 1)
