import base64
import io
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from experiments.evaluation import _run_policy, evaluate
from experiments.verifiers import Assessment, Observation, OpenRouterVerifier


class ProtocolTests(unittest.TestCase):
    def test_adaptive_skips_both_decimal_boundaries(self):
        for score, threshold in ((0.1, 0.9), (0.2, 0.8), (0.9, 0.9)):
            decision = "retry" if score < threshold else "go"
            episode = {
                "episode_id": "test", "layout_id": "l", "task": "stack_three", "ready": False,
                "continuations": {"none": {decision: {"success": False, "sim_seconds_since_release": 1}}},
            }
            record = _run_policy(episode, Path("."), "adaptive", None, threshold,
                                 {"none": Assessment(score, "wait")})
            self.assertEqual((record["probe"], record["decision"]), ("none", decision))

    def test_project_key_is_a_fallback_only(self):
        with TemporaryDirectory() as temp, patch.dict("os.environ", {}, clear=True):
            root = Path(temp)
            (root / ".env").write_text("IGNORED=x\nOPENROUTER_API_KEY = 'file-key'\n", encoding="utf-8-sig")
            with patch("experiments.verifiers.__file__", str(root / "experiments" / "verifiers.py")):
                self.assertEqual(OpenRouterVerifier("test").key, "file-key")
                with patch.dict("os.environ", {"OPENROUTER_API_KEY": "process-key"}):
                    self.assertEqual(OpenRouterVerifier("test").key, "process-key")

    def test_preferred_probe_uses_the_recommendation_even_for_confident_scores(self):
        episode = {
            "episode_id": "e", "layout_id": "l", "task": "stack_three",
            "instruction": "Verify stable support.", "ready": False, "wait_sim_seconds": 0.7,
            "frames": {name: f"{name}.png" for name in ("before", "post", "wait", "side")},
            "continuations": {
                "none": {
                    "go": {"success": False, "sim_seconds_since_release": 1.0},
                    "retry": {"success": True, "sim_seconds_since_release": 1.7},
                },
                "wait": {"retry": {"success": True, "sim_seconds_since_release": 2.4}},
            },
        }
        verifier = Mock(spec=OpenRouterVerifier)
        verifier.assess.side_effect = [Assessment(1.0, "wait"), Assessment(0.0, "side")]
        cache = {}
        adaptive = _run_policy(episode, Path("."), "adaptive", verifier, 0.8, cache)
        forced = _run_policy(episode, Path("."), "preferred_probe", verifier, 0.8, cache)
        no_wait = _run_policy(episode, Path("."), "side_or_retry", verifier, 0.8, cache)
        self.assertEqual((adaptive["probe"], adaptive["decision"]), ("none", "go"))
        self.assertEqual((forced["probe"], forced["decision"]), ("wait", "retry"))
        self.assertEqual((no_wait["probe"], no_wait["decision"]), ("none", "retry"))
        self.assertEqual(forced["model_calls"], 2)
        self.assertEqual(verifier.assess.call_count, 2)

    def test_paired_policies_share_observations_and_score_their_actual_branches(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            episode = {
                "episode_id": "paired-0", "layout_id": "paired", "task": "stack_three",
                "instruction": "Verify stable support.", "ready": False, "wait_sim_seconds": 0.7,
                "frames": {name: f"{name}.png" for name in ("before", "post", "wait", "side")},
                "continuations": {
                    "none": {"go": {"success": False, "sim_seconds_since_release": 1.0}},
                    "wait": {"retry": {"success": True, "sim_seconds_since_release": 2.4}},
                },
            }
            (root / "manifest.json").write_text(json.dumps({"format_version": 1, "seed": 27, "episodes": [episode]}))
            calls = []

            class TestVerifier:
                def assess(self, observation):
                    calls.append(tuple(name for name, _ in observation.frames))
                    if observation.frames[-1][0] == "wait":
                        return Assessment(0.05, "side")
                    return Assessment(0.5, "wait")

            summary = evaluate(root, root / "out", TestVerifier(), ("always_go", "fixed_wait", "adaptive"), 0.8, None, {})
            self.assertCountEqual(calls, [("before", "post"), ("before", "post", "wait")])
            total = {row["policy"]: row for row in summary if row["task"] == "all"}
            self.assertEqual(total["always_go"]["release_risk"], 1)
            self.assertIsNone(total["adaptive"]["release_risk"])
            self.assertEqual(total["always_go"]["false_releases"], 1)
            self.assertEqual(total["adaptive"]["retries"], 1)
            self.assertEqual(total["adaptive"]["retries_when_ready"], 0)
            self.assertEqual(total["adaptive"]["task_success"], 1)
            self.assertEqual(total["adaptive"]["model_calls_per_episode"], 2)
            self.assertEqual(total["adaptive"]["mean_observation_seconds"], 0.7)

    def test_openrouter_request_sends_only_the_selected_rgb_observations(self):
        with TemporaryDirectory() as temp, patch.dict("os.environ", {"OPENROUTER_API_KEY": "test-key"}):
            root = Path(temp)
            frame = root / "private-episode-id.png"
            frame.write_bytes(b"fake-png-bytes")
            reply = {"model": "qwen/test", "provider": "Parasail", "choices": [{"message": {
                "content": '```json\n{"success_probability": 0.94, "preferred_probe": "wait"}\n```'
            }}]}
            with patch("experiments.verifiers.urlopen", return_value=io.BytesIO(json.dumps(reply).encode())) as send:
                assessment = OpenRouterVerifier("qwen/test", "parasail").assess(
                    Observation("stack_three", "Verify stable support.", (("post", frame),))
                )
            self.assertEqual(assessment.score, 0.94)
            self.assertEqual(assessment.served_provider, "Parasail")
            payload = json.loads(send.call_args.args[0].data)
            self.assertNotIn('"success_probability": 0.5', payload["messages"][0]["content"][0]["text"])
            self.assertEqual(payload["provider"], {"only": ["parasail"], "allow_fallbacks": False})
            images = [part for part in payload["messages"][0]["content"] if part["type"] == "image_url"]
            self.assertEqual(len(images), 1)
            self.assertEqual(base64.b64decode(images[0]["image_url"]["url"].split(",")[1]), b"fake-png-bytes")
            self.assertNotIn(frame.name, json.dumps(payload))
