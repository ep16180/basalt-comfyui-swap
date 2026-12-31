#!/usr/bin/env python3
"""OpenCode adapter for loading existing Basalt settings before MCP startup."""

import json
import os
import runpy
from pathlib import Path

HOME = Path.home()
CONFIG_PATH = Path(
    os.environ.get("OPENCODE_CONFIG", str(HOME / ".config/opencode/opencode.json"))
)


def resolve_config_value(value):
    if not isinstance(value, str) or not value:
        return None
    if value.startswith("{env:") and value.endswith("}"):
        return os.environ.get(value[5:-1])
    if value.startswith("{file:") and value.endswith("}"):
        path = Path(value[6:-1]).expanduser()
        if not path.is_absolute():
            path = CONFIG_PATH.parent / path
        return path.read_text().strip()
    return value


def use_opencode_state_paths():
    """Share state and locking with the existing OpenCode handoff CLI.

    The portable core uses a harness-neutral state directory by default. The
    OpenCode adapter must instead use the paths used by the existing plugin and
    CLI, otherwise the two interfaces can pause or restore the GPU independently.
    Explicit environment settings always win.
    """
    for name, legacy_name, filename in (
        (
            "COMFYUI_BRIDGE_STATE",
            "COMFYUI_SWITCH_STATE",
            "comfyui-gpu-switch-state.json",
        ),
        (
            "COMFYUI_BRIDGE_LOCK",
            "COMFYUI_SWITCH_LOCK",
            "comfyui-gpu-switch.lock",
        ),
    ):
        if not os.environ.get(name) and not os.environ.get(legacy_name):
            os.environ[name] = str(
                HOME / ".local/state/opencode" / filename
            )


def main():
    config = json.loads(CONFIG_PATH.read_text())
    providers = config.get("providers") or config.get("provider") or {}
    basalt = providers.get("basalt") or {}
    settings = basalt.get("settings") or basalt.get("options") or {}

    os.environ.setdefault("INFERENCE_OWNER", "basalt")
    base_url = settings.get("baseURL")
    if base_url and not os.environ.get("INFERENCE_URL"):
        os.environ["INFERENCE_URL"] = base_url

    if not os.environ.get("INFERENCE_API_KEY") and not os.environ.get("BASALT_API_KEY"):
        key = resolve_config_value(settings.get("apiKey"))
        if key:
            os.environ["INFERENCE_API_KEY"] = key

    use_opencode_state_paths()

    profile = Path(__file__).resolve().parents[2] / "examples/workflows/qwen-image-2.1.profile.json"
    os.environ.setdefault("COMFYUI_WORKFLOW_PROFILE", str(profile))

    server = Path(__file__).resolve().parent.parent.parent / "core/mcp_server.py"
    runpy.run_path(str(server), run_name="__main__")


if __name__ == "__main__":
    main()
