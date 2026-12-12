import json
import subprocess
import sys
import unittest
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from experiments.guardian.jobs import export, score
from experiments.guardian.run import INPUTS, REVISIONS, checkpoint, inputs, request_digest, run


class GuardianTests(unittest.TestCase):
    def test_inputs_reject_missing_and_modified_images(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            with self.assertRaisesRegex(FileNotFoundError, "guardian.jobs export"):
                inputs(root)
            (root / "test").mkdir()
            frame = root / "test" / "frame"
            frame.write_bytes(b"sample")
            e = dict(task="stack_three", frames=dict.fromkeys(("before", "post", "wait"), frame.name))
            with patch("experiments.guardian.jobs.read_splits", return_value={"test": [e], "stress": []}):
                export(root, 1, root / INPUTS)
            jobs = inputs(root / INPUTS)
            self.assertEqual(len(jobs), 1)
            self.assertEqual(set(jobs[0]), {"key", "task", "subtask", "frames"})
            image, = (root / INPUTS / "images").glob("*.png")
            image.write_bytes(b"altered")
            with self.assertRaisesRegex(ValueError, "Frame mismatch"):
                inputs(root / INPUTS)

    def test_guardian_uses_only_complete_pinned_local_snapshot(self):
        hub = Mock()
        with TemporaryDirectory() as temp, patch.dict(sys.modules, {"huggingface_hub": hub}):
            root = Path(temp)
            hub.snapshot_download.return_value = temp
            index = {"weight_map": {"layer.lora_A.weight": "shard.safetensors"}}
            (root / "model.safetensors.index.json").write_text(json.dumps(index))
            for name in ("config.json", "tokenizer_config.json"):
                (root / name).write_text("{}")
            with self.assertRaisesRegex(FileNotFoundError, "shard.safetensors"):
                checkpoint("vanilla")
            hub.snapshot_download.assert_called_once_with(
                repo_id="paulpacaud/guardian-vanilla", revision=REVISIONS["vanilla"], local_files_only=True)
            (root / "shard.safetensors").touch()
            self.assertEqual(checkpoint("vanilla"), root)
            with self.assertRaisesRegex(ValueError, "adapter"):
                checkpoint("thinking")

    def test_blind_export_resume_and_scoring(self):
        with TemporaryDirectory(dir=Path.cwd()) as temp:
            root = Path(temp)
            (root / "test").mkdir()
            frames = {"before": "start", "post": "post", "wait": "settled"}
            for name in frames.values():
                (root / "test" / name).write_bytes(name.encode())
            e = dict(task="stack_three", episode_id="private-id", condition="private-condition",
                     frames=frames, ready=True)
            bundle = root / "bundle.zip"
            with patch("experiments.guardian.jobs.read_splits", return_value={"test": [e], "stress": []}):
                export(root, 1, bundle)
                export(root, 1, root / "anonymous")
                with zipfile.ZipFile(bundle) as archive:
                    archive.extractall(root / "cloud")
                self.assertTrue((root / "cloud" / "experiments" / "guardian" / "README.md").is_file())
                cloud_inputs = root / "cloud" / "data" / "guardian"
                jobs = inputs(cloud_inputs)
                self.assertEqual(jobs, inputs(root / "anonymous"))
                subprocess.run([sys.executable, "-S", "-m", "experiments.guardian.run", "--check"],
                               cwd=root / "cloud", check=True, capture_output=True)
                self.assertFalse((root / "cloud" / "results").exists())
                for word in ("private-id", "private-condition", "ready", ".env"):
                    self.assertNotIn(word, json.dumps(jobs))
                with patch("experiments.guardian.run.build_predictor") as build:
                    build.return_value.return_value = {"answer": True, "category": "success",
                                                       "peak_allocated_bytes": 0}
                    output = root / "cloud" / "results" / "guardian"
                    answers = output / "answers-vanilla.jsonl"
                    run(cloud_inputs, root, "vanilla", 1, output_dir=output)
                    with self.assertRaisesRegex(ValueError, "Incomplete"):
                        score(root, 1, answers, root / "metrics.json")
                    run(cloud_inputs, root, "vanilla", output_dir=output)
                    run(cloud_inputs, root, "vanilla", output_dir=output)
                    self.assertEqual(build.return_value.call_count, 2)
                    result = score(root, 1, answers, root / "metrics.json")
                    self.assertEqual(result["test/post/all"]["true_releases"], 1)
                    summary = json.loads((root / "metrics.json").read_text())
                    self.assertEqual(summary["requests"], 2)
                    self.assertEqual(summary["request_sha256"], request_digest(j["key"] for j in reversed(jobs)))
                    with patch("experiments.guardian.jobs.RESULTS", output):
                        score(root, 1, answers)
                        self.assertEqual(json.loads((output / "metrics-vanilla.json").read_text()), summary)
