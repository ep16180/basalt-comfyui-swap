# ComfyUI Bridge

A harness-neutral runtime for ComfyUI image generation with cooperative GPU ownership handoff. The project provides a shared Python core, a stdio MCP server, a portable skill, workflow profiles, and a thin OpenCode adapter.

## Architecture

- `core/comfyui_bridge.py` — environment-based runtime, locking, ComfyUI API access, workflow profiles, and inference-owner adapters.
- `core/mcp_server.py` — stdio MCP server exposing `comfyui_status`, `comfyui_run`, `comfyui_history`, and `comfyui_restore`.
- `skills/comfyui/SKILL.md` — portable agent instructions.
- `adapters/opencode/` — thin OpenCode MCP configuration.
- `opencode/plugins/comfyui-api.js` — optional OpenCode native-plugin adapter.
- `scripts/setup.py` — new-user file setup and optional OpenCode MCP registration.
- `examples/workflows/` — starter workflow/profile and a Qwen profile example.

The core does not read OpenCode configuration and does not require a particular coding harness. Basalt support is an optional adapter, not a requirement of the core.

## Quick start for a new user

1. Clone the repository and install Python 3.
2. Install ComfyUI and a checkpoint in its `models/checkpoints` directory.
3. Run the setup script with your checkpoint filename:

```sh
python3 scripts/setup.py --opencode --checkpoint-name your-model.safetensors
```

The script copies the starter workflow and profile to `~/.config/comfyui-bridge`, sets `INFERENCE_OWNER=none`, and registers the MCP server globally with OpenCode. It does not read or print credentials. Omit `--opencode` if you only want the local files.

Start ComfyUI before generating images. If you do not need agent integration, you can skip the repository and use the ComfyUI UI directly.

## Configuration

Set these environment variables in the process that runs the CLI or MCP server:

| Variable | Purpose |
| --- | --- |
| `COMFYUI_URL` | ComfyUI base URL, for example `http://<comfyui-host>:8188` |
| `INFERENCE_OWNER` | `basalt` (default for compatibility), or `none` for ComfyUI-only use |
| `INFERENCE_URL` | Inference-server base URL; `BASALT_URL` is accepted as a legacy fallback |
| `INFERENCE_API_KEY` | Inference credential; `BASALT_API_KEY` is also accepted for compatibility |
| `COMFYUI_WORKFLOW_PATH` | Path to an API-format ComfyUI workflow JSON file |
| `COMFYUI_WORKFLOW_PROFILE` | Path to a workflow profile JSON file |
| `COMFYUI_BRIDGE_STATE` | Optional state-file path; `COMFYUI_SWITCH_STATE` is accepted as a legacy fallback |
| `COMFYUI_BRIDGE_LOCK` | Optional lock-file path; `COMFYUI_SWITCH_LOCK` is accepted as a legacy fallback |

Do not commit credentials, local state, logs, or private workflow content.

## Usage

### MCP

Register `core/mcp_server.py` as a stdio MCP server from the repository root, or use an absolute path to it. The server exposes:

- `comfyui_status` — ownership, reachability, queue, and sanitized statistics.
- `comfyui_run` — synchronous generation and inference-owner restoration; returns profile-mapped `outputs`.
- `comfyui_history` — read-only execution status and output metadata; an optional `profile` adds `profile_outputs`.
- `comfyui_restore` — restoration for non-waiting submissions only.

### OpenCode

Use `adapters/opencode/opencode.jsonc` as an MCP configuration example, adjusting `cwd` and the script path for your checkout. Alternatively, use the native plugin at `opencode/plugins/comfyui-api.js`.

### CLI

The compatibility command is `opencode/scripts/comfyui_gpu_switch.py`. It supports `status`, `to-comfyui`, `run-comfyui --wait`, `history`, and `restore` (with `to-basalt` retained as a legacy alias).

## Workflow profiles

A profile declares prompt targets, seed targets, default inputs, and output mappings. This keeps model-specific node knowledge out of the runtime. Synchronous runs include profile-mapped `outputs`; history calls with a `profile` include `profile_outputs`. See `examples/workflows/starter.api.json` and `starter.profile.json` for a minimal standard-node starter, or `qwen-image-2.1.profile.json` for the Qwen format. Replace the starter's `model.safetensors` checkpoint name with a checkpoint installed in ComfyUI. Custom nodes and models must be supplied and validated by the user.

## Safety

- ComfyUI must already be active before the inference owner is unloaded.
- Never stop or restart either server as part of the runtime or skill.
- Basalt and ComfyUI share a GPU; do not run concurrent workloads.
- If ComfyUI becomes unreachable, do not blindly wake the inference owner. Inspect actual GPU ownership and saved state first.
- The lock and state file are cooperative; direct clients can bypass them.

## Harness support

The OpenCode adapter is included as the first thin adapter. Other harnesses can use the same stdio MCP server and portable skill without maintaining separate runtime copies. Compatibility with additional harnesses should be verified individually and recorded in a support matrix.

## Development

Run the standard-library unit tests with:

```sh
python3 -m unittest discover -s tests -v
```
