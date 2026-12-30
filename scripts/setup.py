#!/usr/bin/env python3
"""Prepare a new ComfyUI Bridge user without handling credentials."""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
STARTER_WORKFLOW = REPO_ROOT / "examples/workflows/starter.api.json"
STARTER_PROFILE = REPO_ROOT / "examples/workflows/starter.profile.json"
DEFAULT_CONFIG_DIR = Path.home() / ".config/comfyui-bridge"


def prepare_files(config_dir, checkpoint_name):
    config_dir = Path(config_dir)
    config_dir.mkdir(parents=True, exist_ok=True)
    workflow_path = config_dir / "workflow.api.json"
    profile_path = config_dir / "profile.json"

    if not workflow_path.exists():
        workflow = json.loads(STARTER_WORKFLOW.read_text())
        for node in workflow.values():
            if node.get("class_type") == "CheckpointLoaderSimple":
                node["inputs"]["ckpt_name"] = checkpoint_name
        workflow_path.write_text(json.dumps(workflow, indent=2) + "\n")
    if not profile_path.exists():
        shutil.copy2(STARTER_PROFILE, profile_path)
    return workflow_path, profile_path


def mcp_command(comfyui_url, workflow_path, profile_path):
    return [
        "opencode",
        "mcp",
        "add",
        "comfyui",
        "--global",
        "--env",
        f"COMFYUI_URL={comfyui_url}",
        "--env",
        "INFERENCE_OWNER=none",
        "--env",
        f"COMFYUI_WORKFLOW_PATH={workflow_path}",
        "--env",
        f"COMFYUI_WORKFLOW_PROFILE={profile_path}",
        "--",
        sys.executable,
        str(REPO_ROOT / "core/mcp_server.py"),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--comfyui-url",
        default=os.environ.get("COMFYUI_URL", "http://127.0.0.1:8188"),
    )
    parser.add_argument("--checkpoint-name", default="model.safetensors")
    parser.add_argument("--config-dir", type=Path, default=DEFAULT_CONFIG_DIR)
    parser.add_argument(
        "--opencode",
        action="store_true",
        help="Register the MCP server globally with OpenCode.",
    )
    args = parser.parse_args()

    workflow_path, profile_path = prepare_files(
        args.config_dir, args.checkpoint_name
    )
    print(f"Workflow: {workflow_path}")
    print(f"Profile: {profile_path}")
    print("Install a checkpoint in ComfyUI's models/checkpoints directory.")

    if args.opencode:
        if shutil.which("opencode") is None:
            raise SystemExit("OpenCode CLI not found; install it or omit --opencode.")
        subprocess.run(
            mcp_command(args.comfyui_url, workflow_path, profile_path),
            check=True,
        )
        print("OpenCode MCP server registered.")

    print("Start ComfyUI before generating images.")


if __name__ == "__main__":
    main()
