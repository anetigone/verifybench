import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from experiments.mixed.evaluate import collect
from experiments.panel.compare import triple_scores
from experiments.verifiers import Assessment


class PanelTests(unittest.TestCase):
    def test_triple_requires_both_probes(self):
        episodes = [dict(layout_id="t", episode_id=kind, condition=kind)
                    for kind in ("stable", "depth", "slide")]
        predictions = {}
        for kind in ("stable", "depth", "slide"):
            for probe in ("none", "side", "wait", "both"):
                detected = (kind == "depth" and probe in ("side", "both") or
                            kind == "slide" and probe in ("wait", "both"))
                predictions[kind, probe] = Assessment(float(not detected), "wait")
        summary, _ = triple_scores(episodes, predictions)
        self.assertEqual(summary["both"]["fully_correct"], 1)
        for probe in ("side", "wait", "preferred"):
            self.assertEqual(summary[probe]["fully_correct"], 0)
        predictions["slide", "side"] = Assessment(0, "wait")
        with self.assertRaisesRegex(ValueError, "Inconsistent shared observation"):
            triple_scores(episodes, predictions)

    def test_offline_does_not_call_model(self):
        with TemporaryDirectory() as temp, patch("experiments.mixed.evaluate.OpenRouterVerifier") as verifier:
            root = Path(temp)
            (root / "frame").write_bytes(b"rgb")
            verifier.prompt_version = "test"
            e = dict(task="stack_three", instruction="verify", episode_id="x",
                     frames={"before": "frame", "post": "frame"})
            with self.assertRaises(FileNotFoundError):
                collect(root, {".": [e]}, root / "cache", "test", None, offline=True)
            verifier.assert_not_called()
