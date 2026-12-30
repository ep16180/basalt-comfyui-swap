import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import setup


class SetupTests(unittest.TestCase):
    def test_prepare_files_creates_starter_and_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            workflow_path, profile_path = setup.prepare_files(
                directory, "test-model.safetensors"
            )
            workflow = json.loads(workflow_path.read_text())
            profile = json.loads(profile_path.read_text())
        self.assertEqual(
            workflow["1"]["inputs"]["ckpt_name"], "test-model.safetensors"
        )
        self.assertEqual(profile["prompt_targets"][0]["node_id"], "2")
        self.assertEqual(profile["output"]["class_type"], "SaveImage")

    def test_prepare_files_does_not_overwrite_existing_files(self):
        with tempfile.TemporaryDirectory() as directory:
            workflow_path = Path(directory) / "workflow.api.json"
            profile_path = Path(directory) / "profile.json"
            workflow_path.write_text("custom workflow")
            profile_path.write_text("custom profile")
            setup.prepare_files(directory, "new-model.safetensors")
            self.assertEqual(workflow_path.read_text(), "custom workflow")
            self.assertEqual(profile_path.read_text(), "custom profile")

    def test_mcp_command_uses_comfyui_only_mode_without_credentials(self):
        command = setup.mcp_command(
            "http://localhost:8188", "/tmp/workflow.json", "/tmp/profile.json"
        )
        self.assertIn("INFERENCE_OWNER=none", command)
        self.assertFalse(any("API_KEY" in part for part in command))
        self.assertTrue(command[-1].endswith("core/mcp_server.py"))


if __name__ == "__main__":
    unittest.main()
