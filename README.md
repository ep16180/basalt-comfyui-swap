# ComfyUI + Basalt for OpenCode

OpenCode skill and local integration for running ComfyUI image generation while handing GPU ownership between Basalt and ComfyUI.

> **Status:** Documentation only; not published. The current handoff implementation is OpenCode-specific and Basalt-specific. Model-agnostic design is under evaluation.

## What it does

The skill describes a safe image-generation workflow for OpenCode agents. The accompanying local implementation:

- Checks that ComfyUI is active before unloading Basalt.
- Pauses and unloads Basalt without stopping its server process.
- Submits the configured API-format ComfyUI workflow.
- Waits for generation to complete.
- Releases ComfyUI models and verifies VRAM recovery.
- Wakes Basalt before returning control to the agent.

## Current files

- `SKILL.md` — agent instructions for using the workflow.
- `README.md` — this overview.
- `opencode/plugins/comfyui-api.js` — OpenCode plugin.
- `opencode/scripts/comfyui_gpu_switch.py` — GPU handoff CLI.
- `<home>/Downloads/<workflow>.json` — current API-format workflow.

## Usage

1. Confirm ComfyUI is running and reachable at `http://<comfyui-host>:8188`.
2. Call `comfyui_run` with an image `prompt` and optional `seed`.
3. The synchronous run restores Basalt before returning.
4. Use `comfyui_history` only when status or output metadata is needed. It is read-only.
5. Retrieve and display the generated image from the history output metadata.

If ComfyUI is offline, stop and report the precondition failure. Do not unload Basalt or start/stop either server implicitly.

## Safety

- Basalt and ComfyUI share a GPU; do not run concurrent workloads.
- Never stop or restart either server as part of the skill.
- If ComfyUI becomes unreachable, do not blindly wake Basalt. Inspect actual GPU ownership and saved state first.
- The lock and state file are cooperative and local to the Mac; direct ComfyUI clients can bypass them.
- Never commit or include API keys, tokens, credentials, local state, or logs.

## Model agnosticism

The skill interface is agent-independent within OpenCode. The current implementation is not model-agnostic: it explicitly manages Basalt and a Qwen Image workflow. Research is needed to determine whether root-level abstractions or harness-specific files are the better approach for a model-agnostic version.
