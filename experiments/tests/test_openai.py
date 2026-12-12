import io
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch
from urllib.error import HTTPError

from experiments.mixed.evaluate import collect, query, request_config
from experiments.panel.compare import billing
from experiments.verifiers import Observation, OpenAIVerifier, OpenRouterVerifier, _NoRedirect


def response():
    return io.BytesIO(json.dumps({
        "model": "gpt-5.4-mini-2026-03-17",
        "choices": [{"message": {"content": '{"success_probability":0.7,"preferred_probe":"wait"}'}}],
        "usage": {"prompt_tokens": 300, "completion_tokens": 25},
    }).encode())


class OpenAITests(unittest.TestCase):
    def test_same_images_and_prompt_different_keys_and_endpoints(self):
        with TemporaryDirectory() as temp, patch.dict("os.environ", {}, clear=True):
            root = Path(temp)
            (root / ".env").write_text("OPENAI_API_KEY=direct\nOPENROUTER_API_KEY=routed\n"
                                       "OPENAI_PROXY=http://127.0.0.1:7897\n", encoding="utf-8")
            f = root / "hidden-id.png"
            f.write_bytes(b"png")
            obs = Observation("place_close", "Assess.", tuple((name, f) for name in ("before", "post", "side", "wait")))
            with patch("experiments.verifiers.__file__", str(root / "experiments" / "verifiers.py")), \
                    patch("experiments.verifiers.build_opener") as build, patch("experiments.verifiers.urlopen") as route:
                build.return_value.open.return_value = response()
                route.return_value = response()
                answer = OpenAIVerifier("gpt-5.4-mini-2026-03-17").assess(obs)
                OpenRouterVerifier("openai/gpt-5.4-mini", "openai").assess(obs)
            self.assertEqual(build.call_args.args[0].proxies, {"https": "http://127.0.0.1:7897"})
            self.assertIsInstance(build.call_args.args[1], _NoRedirect)
            official = build.return_value.open.call_args.args[0]
            routed = route.call_args.args[0]
            self.assertEqual(official.full_url, "https://api.openai.com/v1/chat/completions")
            self.assertEqual(official.get_header("Authorization"), "Bearer direct")
            self.assertEqual(routed.get_header("Authorization"), "Bearer routed")
            payload = json.loads(official.data)
            self.assertNotIn("provider", payload)
            self.assertNotIn(f.name, str(payload))
            self.assertEqual(payload["messages"], json.loads(routed.data)["messages"])
            self.assertEqual(payload["reasoning_effort"], "none")
            self.assertFalse(payload["store"])
            self.assertEqual((answer.score, answer.served_provider), (0.7, "OpenAI"))

    def test_cache_isolation_and_offline_replay(self):
        with TemporaryDirectory(dir=Path.cwd()) as temp, patch.dict("os.environ", {"OPENAI_API_KEY": "direct"}):
            root = Path(temp)
            frame = root / "img.png"
            frame.write_bytes(b"png")
            splits = {".": [dict(episode_id="e", task="bridge_load", instruction="Assess.",
                                 frames={"before": frame.name, "post": frame.name})]}
            args = (root, splits, root / "cache", "gpt-5.4-mini-2026-03-17", None, ("none",))
            with patch("experiments.verifiers.build_opener") as build:
                build.return_value.open.return_value = response()
                answers = collect(*args, backend="openai")
                self.assertEqual(answers, collect(*args, offline=True, backend="openai"))
                self.assertEqual(build.return_value.open.call_count, 1)
                with self.assertRaises(FileNotFoundError):
                    collect(*args, offline=True, backend="openrouter")
            with self.assertRaises(ValueError):
                request_config("gpt-4.1-mini", "openai", "openai")

    def test_no_fallback_to_openrouter_key(self):
        with TemporaryDirectory() as root, patch.dict("os.environ", {"OPENROUTER_API_KEY": "other"}, clear=True), \
                patch("experiments.verifiers.__file__", str(Path(root) / "experiments" / "verifiers.py")):
            with self.assertRaisesRegex(ValueError, "OPENAI_API_KEY"):
                OpenAIVerifier("test")

    def test_quota_errors_stop_and_never_log_response_body(self):
        with patch.dict("os.environ", {"OPENAI_API_KEY": "test-secret"}):
            verifier = OpenAIVerifier("gpt-4.1-mini")
        verifier.opener = Mock()
        error = b'{"error":{"message":"test-secret","code":"insufficient_quota"}}'
        verifier.opener.open.side_effect = HTTPError(verifier.endpoint, 429, "Quota", {}, io.BytesIO(error))
        with self.assertRaisesRegex(RuntimeError, "insufficient_quota") as err:
            query(verifier, Observation("t", "Assess.", (("post", Path(__file__)),)))
        self.assertNotIn("test-secret", str(err.exception))
        self.assertEqual(verifier.opener.open.call_count, 1)

    def test_estimate_tracks_cached_input_separately(self):
        usage = dict(prompt_tokens=1000, completion_tokens=100, prompt_tokens_details={"cached_tokens": 500})
        result = billing("oai41mini", [{"assessment": {"usage": usage}}])
        self.assertIsNone(result["cost_usd"])
        self.assertAlmostEqual(result["estimated_cost_usd"], 0.00041)
