import importlib.util
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "opencode_mcp_adapter", ROOT / "adapters/opencode/mcp_server.py"
)
adapter = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(adapter)


class OpenCodeAdapterTests(unittest.TestCase):
    def test_state_paths_match_existing_opencode_handoff(self):
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            with patch.object(adapter, "HOME", home), patch.dict(
                os.environ, {}, clear=True
            ):
                adapter.use_opencode_state_paths()
                self.assertEqual(
                    os.environ["COMFYUI_BRIDGE_STATE"],
                    str(home / ".local/state/opencode/comfyui-gpu-switch-state.json"),
                )
                self.assertEqual(
                    os.environ["COMFYUI_BRIDGE_LOCK"],
                    str(home / ".local/state/opencode/comfyui-gpu-switch.lock"),
                )

    def test_explicit_state_paths_are_preserved(self):
        with patch.dict(
            os.environ,
            {
                "COMFYUI_BRIDGE_STATE": "/custom/state.json",
                "COMFYUI_BRIDGE_LOCK": "/custom/lock",
            },
            clear=True,
        ):
            adapter.use_opencode_state_paths()
            self.assertEqual(os.environ["COMFYUI_BRIDGE_STATE"], "/custom/state.json")
            self.assertEqual(os.environ["COMFYUI_BRIDGE_LOCK"], "/custom/lock")


if __name__ == "__main__":
    unittest.main()
