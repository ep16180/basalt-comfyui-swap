import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "core"))

import comfyui_bridge as bridge
import mcp_server
from owners.basalt import BasaltInferenceOwner


class WorkflowProfileTests(unittest.TestCase):
    def test_profile_updates_prompt_seed_and_defaults(self):
        workflow = {
            "1": {
                "class_type": "TextEncodeQwenImage21",
                "inputs": {"prompt": "old", "negative_prompt": ""},
            },
            "2": {"class_type": "KSampler", "inputs": {"seed": 1}},
            "3": {
                "class_type": "TextGenerateV2",
                "inputs": {"prompt": "old", "sampling_mode.seed": 1},
            },
            "4": {"class_type": "ComfySwitchNode", "inputs": {"on_false": "old"}},
        }
        profile = {
            "prompt_targets": [
                {"class_type": "TextEncodeQwenImage21", "field": "prompt"},
                {"class_type": "TextGenerateV2", "field": "prompt"},
                {"class_type": "ComfySwitchNode", "field": "on_false"},
            ],
            "seed_targets": [
                {"class_type": "KSampler", "field": "seed"},
                {"class_type": "TextGenerateV2", "field": "sampling_mode.seed"},
            ],
            "defaults": [
                {"class_type": "TextEncodeQwenImage21", "field": "images", "value": {}}
            ],
        }
        with tempfile.TemporaryDirectory() as directory:
            workflow_path = Path(directory) / "workflow.json"
            profile_path = Path(directory) / "profile.json"
            workflow_path.write_text(json.dumps(workflow))
            profile_path.write_text(json.dumps(profile))
            with patch.object(bridge, "WORKFLOW_PATH", workflow_path), patch.object(
                bridge, "WORKFLOW_PROFILE_PATH", profile_path
            ):
                result = bridge.workflow_for_prompt("new prompt", 42)
        self.assertEqual(result["1"]["inputs"]["prompt"], "new prompt")
        self.assertEqual(result["1"]["inputs"]["images"], {})
        self.assertEqual(result["2"]["inputs"]["seed"], 42)
        self.assertEqual(result["3"]["inputs"]["prompt"], "new prompt")
        self.assertEqual(result["3"]["inputs"]["sampling_mode.seed"], 42)
        self.assertEqual(result["4"]["inputs"]["on_false"], "new prompt")

    def test_extract_outputs_uses_profile_mapping(self):
        with tempfile.TemporaryDirectory() as directory:
            workflow_path = Path(directory) / "workflow.json"
            profile_path = Path(directory) / "profile.json"
            workflow_path.write_text(
                json.dumps(
                    {"2": {"class_type": "KSampler", "inputs": {"seed": 1}}}
                )
            )
            profile_path.write_text(
                json.dumps({"output": {"class_type": "KSampler", "field": "seed"}})
            )
            history = {"abc": {"outputs": {"2": {"seed": 42}}}}
            with patch.object(bridge, "WORKFLOW_PATH", workflow_path), patch.object(
                bridge, "WORKFLOW_PROFILE_PATH", profile_path
            ):
                result = bridge.extract_outputs(history, "abc")
        self.assertEqual(result, {"2": 42})

    def test_flux2_profile_updates_text_seed_defaults_and_output(self):
        workflow = {
            "1": {"class_type": "CLIPTextEncode", "inputs": {"text": "old"}},
            "2": {"class_type": "RandomNoise", "inputs": {"noise_seed": 1}},
            "3": {
                "class_type": "Flux2Scheduler",
                "inputs": {"width": 1024, "height": 1024},
            },
            "4": {"class_type": "CFGGuider", "inputs": {}},
            "5": {"class_type": "SaveImage", "inputs": {"images": ["1", 0]}},
        }
        profile_path = ROOT / "examples/workflows/flux2-klein-9b.profile.json"
        with tempfile.TemporaryDirectory() as directory:
            workflow_path = Path(directory) / "workflow.json"
            workflow_path.write_text(json.dumps(workflow))
            with patch.object(bridge, "WORKFLOW_PATH", workflow_path), patch.object(
                bridge, "WORKFLOW_PROFILE_PATH", profile_path
            ):
                result = bridge.workflow_for_prompt("new prompt", 42)
                history = {"abc": {"outputs": {"5": {"images": ["image.png"]}}}}
                outputs = bridge.extract_outputs(history, "abc")
        self.assertEqual(result["1"]["inputs"]["text"], "new prompt")
        self.assertEqual(result["2"]["inputs"]["noise_seed"], 42)
        self.assertEqual(result["3"]["inputs"]["steps"], 4)
        self.assertEqual(result["4"]["inputs"]["cfg"], 1)
        self.assertEqual(outputs, {"5": ["image.png"]})

    def test_wan_video_profile_updates_prompt_seed_defaults_and_output(self):
        workflow = json.loads(
            (ROOT / "examples/workflows/wan2.2-ti2v-5b.api.json").read_text()
        )
        profile_path = ROOT / "examples/workflows/wan2.2-ti2v-5b.profile.json"
        for node in workflow.values():
            for value in node["inputs"].values():
                if (
                    isinstance(value, list)
                    and len(value) == 2
                    and isinstance(value[0], str)
                ):
                    self.assertIn(value[0], workflow)

        workflow["6"]["inputs"]["text"] = "old"
        workflow["7"]["inputs"]["text"] = "keep negative"
        workflow["3"]["inputs"]["seed"] = 1
        for field in ("width", "height", "length", "batch_size"):
            workflow["55"]["inputs"].pop(field)
        for field in ("steps", "cfg", "sampler_name", "scheduler", "denoise"):
            workflow["3"]["inputs"].pop(field)
        workflow["48"]["inputs"].pop("shift")
        workflow["57"]["inputs"].pop("fps")

        prompt_id = "28e0ef34-da2d-4cd2-ae5f-5b89b4df3fcb"
        history = json.loads(
            (ROOT / "tests/fixtures/wan_video_history.json").read_text()
        )
        with tempfile.TemporaryDirectory() as directory:
            temporary_workflow = Path(directory) / "workflow.json"
            temporary_workflow.write_text(json.dumps(workflow))
            with patch.object(bridge, "WORKFLOW_PATH", temporary_workflow), patch.object(
                bridge, "WORKFLOW_PROFILE_PATH", profile_path
            ):
                result = bridge.workflow_for_prompt("new monkey prompt", 123)
                outputs = bridge.extract_outputs(history, prompt_id)

        self.assertEqual(result["6"]["inputs"]["text"], "new monkey prompt")
        self.assertEqual(result["7"]["inputs"]["text"], "keep negative")
        self.assertEqual(result["3"]["inputs"]["seed"], 123)
        self.assertEqual(result["55"]["inputs"]["width"], 832)
        self.assertEqual(result["55"]["inputs"]["height"], 480)
        self.assertEqual(result["55"]["inputs"]["length"], 121)
        self.assertEqual(result["55"]["inputs"]["batch_size"], 1)
        self.assertEqual(result["3"]["inputs"]["steps"], 20)
        self.assertEqual(result["3"]["inputs"]["cfg"], 5)
        self.assertEqual(result["3"]["inputs"]["sampler_name"], "uni_pc")
        self.assertEqual(result["3"]["inputs"]["scheduler"], "simple")
        self.assertEqual(result["3"]["inputs"]["denoise"], 1)
        self.assertEqual(result["48"]["inputs"]["shift"], 8)
        self.assertEqual(result["57"]["inputs"]["fps"], 24)
        video_output = history[prompt_id]["outputs"]["58"]
        self.assertEqual(
            outputs,
            {
                "58": {
                    "images": video_output["images"],
                    "animated": video_output["animated"],
                }
            },
        )
        self.assertEqual(outputs["58"]["images"][0]["metadata"]["frame_count"], 121)

    def test_state_migration_uses_generic_fields(self):
        with tempfile.TemporaryDirectory() as directory:
            state_path = Path(directory) / "state.json"
            state_path.write_text(
                json.dumps(
                    {
                        "owner": "basalt",
                        "basalt_paused": True,
                        "prompt_id": "abc",
                        "phase": "running",
                    }
                )
            )
            with patch.object(bridge, "STATE_PATH", state_path):
                state = bridge.load_state()
        self.assertEqual(state["owner"], "inference")
        self.assertTrue(state["inference_paused"])
        self.assertNotIn("basalt_paused", state)


class ConfigurationTests(unittest.TestCase):
    def test_legacy_environment_fallbacks(self):
        with patch.dict(
            bridge.os.environ,
            {
                "BASALT_URL": "http://legacy.example",
                "COMFYUI_SWITCH_STATE": "legacy-state",
                "COMFYUI_SWITCH_LOCK": "legacy-lock",
            },
            clear=True,
        ):
            self.assertEqual(
                bridge.env_or("INFERENCE_URL", "BASALT_URL", default="default"),
                "http://legacy.example",
            )
            self.assertEqual(
                bridge.env_or(
                    "COMFYUI_BRIDGE_STATE",
                    "COMFYUI_SWITCH_STATE",
                    default="default",
                ),
                "legacy-state",
            )
            self.assertEqual(
                bridge.env_or(
                    "COMFYUI_BRIDGE_LOCK",
                    "COMFYUI_SWITCH_LOCK",
                    default="default",
                ),
                "legacy-lock",
            )

    def test_owner_selection_supports_both_modes(self):
        with patch.object(bridge, "INFERENCE_OWNER_NAME", "basalt"):
            self.assertEqual(bridge.get_owner().name, "basalt")
        with patch.object(bridge, "INFERENCE_OWNER_NAME", "none"):
            self.assertEqual(bridge.get_owner().name, "none")


class OwnerPreconditionTests(unittest.TestCase):
    def test_invalid_workflow_prevents_pause(self):
        with tempfile.TemporaryDirectory() as directory:
            state_path = Path(directory) / "state.json"
            lock_path = Path(directory) / "lock"
            with patch.object(bridge, "STATE_PATH", state_path), patch.object(
                bridge, "LOCK_PATH", lock_path
            ), patch.object(
                bridge, "workflow_for_prompt", side_effect=bridge.SwitchError("bad workflow")
            ), patch.object(bridge.owner, "pause") as pause:
                with self.assertRaises(bridge.SwitchError):
                    bridge.command_run_comfyui("prompt", None)
            pause.assert_not_called()

    def test_offline_comfyui_prevents_pause(self):
        calls = []

        def preflight():
            raise bridge.SwitchError("offline")

        def inference(*args, **kwargs):
            calls.append((args, kwargs))
            return {}

        owner = BasaltInferenceOwner(inference, preflight, bridge.SwitchError, 1, 0)
        with self.assertRaises(bridge.SwitchError):
            owner.pause()
        self.assertEqual(calls, [])

    def test_prompt_completion_states(self):
        self.assertEqual(
            bridge.prompt_complete({"id": {"status": {"completed": True}}}, "id")[0],
            True,
        )
        self.assertEqual(
            bridge.prompt_complete({"id": {"status": {"status_str": "error"}}}, "id")[0],
            True,
        )
        self.assertFalse(bridge.prompt_complete({"id": {"status": {}}}, "id")[0])


class McpTests(unittest.TestCase):
    def test_initialize_and_tool_discovery(self):
        initialized = mcp_server.handle_message(
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}
        )
        self.assertEqual(initialized["result"]["serverInfo"]["name"], "comfyui-bridge")
        listed = mcp_server.handle_message(
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list"}
        )
        self.assertEqual(
            {tool["name"] for tool in listed["result"]["tools"]},
            {"comfyui_status", "comfyui_run", "comfyui_history", "comfyui_restore"},
        )

    def test_history_forwards_profile(self):
        with patch.object(bridge, "command_history", return_value={"id": {}}) as command:
            result = mcp_server.call_tool(
                "comfyui_history", {"prompt_id": "id", "profile": "profile.json"}
            )
        command.assert_called_once_with("id", "profile.json")
        self.assertEqual(result, {"id": {}})


class SupirWorkflowTests(unittest.TestCase):
    def test_supir_5k_hybrid_avoids_direct_5k_tiling(self):
        workflow = json.loads(
            (ROOT / "examples/workflows/supir-5k.api.json").read_text()
        )
        profile = json.loads(
            (ROOT / "examples/workflows/supir-5k.profile.json").read_text()
        )
        result = bridge.apply_profile(workflow, profile, prompt="test", seed=456)
        inputs = result["2"]["inputs"]
        self.assertEqual(inputs["scale_by"], 2.0)
        self.assertEqual(inputs["seed"], 456)
        self.assertEqual(inputs["a_prompt"], "test")
        self.assertGreaterEqual(inputs["encoder_tile_size_pixels"], 512)
        self.assertGreaterEqual(inputs["decoder_tile_size_latent"], 64)
        self.assertGreaterEqual(inputs["sampler_tile_size"], 1024)
        self.assertGreaterEqual(inputs["sampler_tile_stride"], 512)
        self.assertEqual(result["3"]["class_type"], "ImageScaleBy")
        self.assertAlmostEqual(result["3"]["inputs"]["scale_by"], 5120 / 3136)
        self.assertEqual(result["4"]["inputs"]["images"], ["3", 0])
        self.assertEqual(profile["output"]["node_id"], "4")
        for node in result.values():
            for value in node["inputs"].values():
                if (
                    isinstance(value, list)
                    and len(value) == 2
                    and isinstance(value[0], str)
                ):
                    self.assertIn(value[0], result)

    def test_run_workflow_restores_and_downloads_output(self):
        workflow = {
            "1": {"class_type": "LoadImage", "inputs": {"image": "01.jpg"}},
            "2": {
                "class_type": "SUPIR_Upscale",
                "inputs": {"image": ["1", 0], "seed": 1},
            },
            "3": {
                "class_type": "SaveImage",
                "inputs": {"images": ["2", 0]},
            },
        }
        profile = {
            "seed_targets": [{"node_id": "2", "field": "seed"}],
            "output": {"node_id": "3", "field": "images"},
        }
        history = {
            "abc": {
                "outputs": {
                    "3": {
                        "images": [
                            {
                                "filename": "out.png",
                                "subfolder": "",
                                "type": "output",
                            }
                        ]
                    }
                },
                "status": {"status_str": "success", "completed": True},
            }
        }

        class Response:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return b"image-data"

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            workflow_path = root / "workflow.json"
            profile_path = root / "profile.json"
            workflow_path.write_text(json.dumps(workflow))
            profile_path.write_text(json.dumps(profile))

            def comfy(path, method="GET", payload=None):
                if path == "/prompt":
                    return {"prompt_id": "abc"}
                if path == "/history/abc":
                    return history
                raise AssertionError(path)

            with patch.object(bridge, "STATE_PATH", root / "state.json"), patch.object(
                bridge, "LOCK_PATH", root / "lock"
            ), patch.object(bridge.owner, "pause", return_value={"status": "paused"}), patch.object(
                bridge, "comfy", side_effect=comfy
            ), patch.object(
                bridge, "wait_for_prompt", return_value={"status_str": "success"}
            ), patch.object(
                bridge,
                "restore_inference_owner",
                return_value={"owner": "inference", "inference_paused": False},
            ), patch.object(
                bridge.request, "urlopen", return_value=Response()
            ):
                result = bridge.command_run_workflow(
                    workflow_path,
                    profile_path=profile_path,
                    seed=42,
                    output_dir=root / "outputs",
                    timeout_seconds=1,
                )

            self.assertEqual(result["prompt_id"], "abc")
            self.assertEqual(result["submission"]["prompt_id"], "abc")
            self.assertEqual(result["outputs"]["3"][0]["filename"], "out.png")
            self.assertEqual((root / "outputs/out.png").read_bytes(), b"image-data")
            self.assertEqual(result["files"][0]["bytes"], len(b"image-data"))

    def test_run_workflow_reports_error_after_restore(self):
        workflow = {"1": {"class_type": "SaveImage", "inputs": {}}}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            workflow_path = root / "workflow.json"
            workflow_path.write_text(json.dumps(workflow))
            status = {
                "status_str": "error",
                "messages": [
                    ["execution_error", {"exception_message": "boom"}]
                ],
            }
            with patch.object(bridge, "STATE_PATH", root / "state.json"), patch.object(
                bridge, "LOCK_PATH", root / "lock"
            ), patch.object(bridge.owner, "pause", return_value={"status": "paused"}), patch.object(
                bridge, "comfy", return_value={"prompt_id": "abc"}
            ), patch.object(
                bridge, "wait_for_prompt", return_value=status
            ), patch.object(
                bridge, "restore_inference_owner", return_value={}
            ) as restore:
                with self.assertRaisesRegex(bridge.SwitchError, "boom"):
                    bridge.command_run_workflow(workflow_path, timeout_seconds=1)
            restore.assert_called_once()


if __name__ == "__main__":
    unittest.main()
