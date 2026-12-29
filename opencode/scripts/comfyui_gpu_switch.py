#!/usr/bin/env python3
"""Cooperative Basalt/ComfyUI GPU handoff without stopping either server process.

This script only calls HTTP APIs. It never starts or stops a server. The local
lock and state file serialize cooperative callers; direct ComfyUI clients can
still bypass the lock. Basalt credentials are read from the environment or the
existing OpenCode config and are never written to the state file or logs.
"""

import argparse
import fcntl
import json
import os
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from urllib import error, request
from urllib.parse import quote

HOME = Path.home()
CONFIG_PATH = Path(
    os.environ.get("OPENCODE_CONFIG", str(HOME / ".config/opencode/opencode.json"))
)
STATE_PATH = Path(
    os.environ.get(
        "COMFYUI_SWITCH_STATE",
        str(HOME / ".local/state/opencode/comfyui-gpu-switch-state.json"),
    )
)
LOCK_PATH = Path(
    os.environ.get(
        "COMFYUI_SWITCH_LOCK",
        str(HOME / ".local/state/opencode/comfyui-gpu-switch.lock"),
    )
)
BASALT_URL = os.environ.get("BASALT_URL", "http://127.0.0.1:8082").rstrip("/")
if BASALT_URL.endswith("/v1"):
    BASALT_URL = BASALT_URL[:-3]
COMFYUI_URL = os.environ.get(
    "COMFYUI_URL", "http://127.0.0.1:8188"
).rstrip("/")
WORKFLOW_PATH = Path(
    os.environ.get(
        "COMFYUI_WORKFLOW_PATH",
        str(HOME / "Downloads/image_qwen_image_2_1_t2i.json"),
    )
)
POLL_SECONDS = 2
TIMEOUT_SECONDS = 120
GENERATION_TIMEOUT_SECONDS = 600
VRAM_TOLERANCE_BYTES = 64 * 1024 * 1024


class SwitchError(RuntimeError):
    pass


def default_state():
    return {
        "owner": "unknown",
        "basalt_paused": False,
        "prompt_id": None,
        "phase": "idle",
    }


def load_state():
    if not STATE_PATH.exists():
        return default_state()
    try:
        state = json.loads(STATE_PATH.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise SwitchError(f"Cannot read switch state: {exc}") from exc
    if not isinstance(state, dict):
        raise SwitchError("Switch state is not a JSON object")
    result = default_state()
    result.update(state)
    return result


def save_state(state):
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(
        prefix=STATE_PATH.name + ".", dir=str(STATE_PATH.parent)
    )
    try:
        with os.fdopen(fd, "w") as handle:
            json.dump(state, handle, indent=2)
            handle.write("\n")
        os.replace(temporary, STATE_PATH)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


@contextmanager
def locked():
    LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOCK_PATH.open("a+") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def resolve_config_value(value):
    if not isinstance(value, str):
        return None
    if value.startswith("{env:") and value.endswith("}"):
        return os.environ.get(value[5:-1], "")
    if value.startswith("{file:") and value.endswith("}"):
        path = Path(value[6:-1]).expanduser()
        if not path.is_absolute():
            path = CONFIG_PATH.parent / path
        return path.read_text().strip()
    return value


def basalt_api_key():
    environment_key = os.environ.get("BASALT_API_KEY")
    if environment_key:
        return environment_key
    try:
        config = json.loads(CONFIG_PATH.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise SwitchError(f"Cannot read OpenCode config for Basalt key: {exc}") from exc
    providers = config.get("providers") or config.get("provider") or {}
    basalt = providers.get("basalt") or {}
    settings = basalt.get("settings") or basalt.get("options") or {}
    key = resolve_config_value(settings.get("apiKey"))
    if not key:
        raise SwitchError("Basalt API key not found; set BASALT_API_KEY")
    return key


def decode_body(raw, secret=None):
    text = raw.decode("utf-8", "replace")
    if secret:
        text = text.replace(secret, "[redacted]")
    return text


def api(base, path, method="GET", payload=None, auth=False, timeout=30):
    key = basalt_api_key() if auth else None
    data = None
    headers = {"Accept": "application/json"}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    if key:
        headers["Authorization"] = f"Bearer {key}"
    req = request.Request(
        base + path, data=data, headers=headers, method=method
    )
    try:
        with request.urlopen(req, timeout=timeout) as response:
            raw = response.read()
    except error.HTTPError as exc:
        body = decode_body(exc.read(), key)
        raise SwitchError(
            f"{method} {base + path} returned HTTP {exc.code}: {body[:500]}"
        ) from exc
    except (error.URLError, TimeoutError, OSError) as exc:
        reason = getattr(exc, "reason", str(exc))
        raise SwitchError(f"{method} {base + path} is unavailable: {reason}") from exc
    text = decode_body(raw, key)
    if not text:
        return {}
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def basalt(path, method="GET", payload=None):
    return api(BASALT_URL, path, method, payload, auth=True)


def comfy(path, method="GET", payload=None):
    return api(COMFYUI_URL, path, method, payload)


def queue_active(queue):
    if not isinstance(queue, dict):
        raise SwitchError("Unexpected ComfyUI queue response")
    return bool(queue.get("queue_running") or queue.get("queue_pending"))


def comfy_preflight():
    queue = comfy("/queue")
    if queue_active(queue):
        raise SwitchError("ComfyUI queue is not idle; refusing to switch")
    # Avoid querying device memory while a prompt is running.
    stats = comfy("/system_stats")
    return {"queue": queue, "stats": stats}


def sanitized_stats(stats):
    if not isinstance(stats, dict):
        return stats
    result = dict(stats)
    system = result.get("system")
    if isinstance(system, dict):
        system = dict(system)
        # ComfyUI can include launch arguments, which may contain credentials.
        system.pop("argv", None)
        result["system"] = system
    return result


def vram_free_by_device(stats):
    if not isinstance(stats, dict):
        return {}
    result = {}
    for index, device in enumerate(stats.get("devices") or []):
        if not isinstance(device, dict):
            continue
        value = device.get("vram_free")
        if isinstance(value, (int, float)):
            key = str(device.get("index", index))
            result[key] = float(value)
    return result


def wait_for_vram_release(before_stats):
    before = vram_free_by_device(before_stats)
    if not before:
        raise SwitchError(
            "ComfyUI did not report numeric vram_free values; "
            "refusing to wake Basalt"
        )
    deadline = time.monotonic() + TIMEOUT_SECONDS
    while True:
        stats = comfy("/system_stats")
        after = vram_free_by_device(stats)
        recovered = all(
            key in after and after[key] + VRAM_TOLERANCE_BYTES >= value
            for key, value in before.items()
        )
        if recovered:
            return sanitized_stats(stats)
        if time.monotonic() >= deadline:
            raise SwitchError(
                "ComfyUI /free did not release enough VRAM; Basalt remains paused"
            )
        time.sleep(POLL_SECONDS)


def pause_basalt():
    # Every Basalt unload path must prove ComfyUI is active first. In
    # particular, direct callers must not be able to bypass this precondition.
    comfy_preflight()
    deadline = time.monotonic() + TIMEOUT_SECONDS
    last = None
    while True:
        result = basalt("/pause", "POST", {"unload": True})
        last = result
        if isinstance(result, dict):
            unload = result.get("unload")
            if unload in ("unloaded", "not loaded"):
                return result
            if unload == "busy" or result.get("status") == "paused":
                if time.monotonic() < deadline:
                    time.sleep(POLL_SECONDS)
                    continue
        else:
            raise SwitchError(f"Unexpected Basalt pause response: {result}")
        break
    raise SwitchError(
        f"Basalt did not finish unloading; last response: {last}. "
        "It may remain paused."
    )


def wake_basalt():
    result = basalt("/wake", "POST", {})
    if isinstance(result, dict) and result.get("status") not in (None, "awake"):
        raise SwitchError(f"Unexpected Basalt wake response: {result}")
    return result


def workflow_for_prompt(prompt, seed):
    try:
        workflow = json.loads(WORKFLOW_PATH.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise SwitchError(f"Cannot read ComfyUI workflow: {exc}") from exc
    if not isinstance(workflow, dict):
        raise SwitchError("ComfyUI workflow is not a JSON object")
    for node in workflow.values():
        if not isinstance(node, dict) or not isinstance(node.get("inputs"), dict):
            continue
        inputs = node["inputs"]
        if node.get("class_type") == "TextEncodeQwenImage21":
            # The API schema requires this autogrow input even when there are
            # no reference images. Its executor accepts an empty mapping.
            inputs.setdefault("images", {})
        if (
            isinstance(inputs.get("prompt"), str)
            and node.get("class_type")
            in ("TextGenerateV2", "TextEncodeQwenImage21", "CLIPTextEncode")
        ):
            inputs["prompt"] = prompt
        if (
            node.get("class_type") == "ComfySwitchNode"
            and isinstance(inputs.get("on_false"), str)
        ):
            inputs["on_false"] = prompt
        if (
            seed is not None
            and node.get("class_type") == "KSampler"
            and isinstance(inputs.get("seed"), (int, float))
        ):
            inputs["seed"] = seed
        if (
            seed is not None
            and node.get("class_type") == "TextGenerateV2"
            and isinstance(inputs.get("sampling_mode.seed"), (int, float))
        ):
            inputs["sampling_mode.seed"] = seed
    return workflow


def prompt_complete(history, prompt_id):
    if not isinstance(history, dict) or not isinstance(history.get(prompt_id), dict):
        return False, {}
    status = history[prompt_id].get("status") or {}
    if not isinstance(status, dict):
        return False, {}
    if status.get("completed") is True:
        return True, status
    if status.get("status_str") in ("success", "error"):
        return True, status
    return False, status


def result_with_state(state, **extra):
    result = dict(state)
    result.update(extra)
    return result


def command_status():
    with locked():
        state = load_state()
        result = {"saved_state": state}
        try:
            queue = comfy("/queue")
            comfy_result = {"reachable": True, "queue": queue}
            if not queue_active(queue):
                comfy_result["stats"] = sanitized_stats(comfy("/system_stats"))
            result["comfyui"] = comfy_result
        except SwitchError as exc:
            result["comfyui"] = {"reachable": False, "error": str(exc)}
        try:
            result["basalt"] = {
                "reachable": True,
                "status": basalt("/v1/status"),
            }
        except SwitchError as exc:
            result["basalt"] = {"reachable": False, "error": str(exc)}
        return result


def command_to_comfyui():
    with locked():
        state = load_state()
        if state.get("owner") == "comfyui" and state.get("basalt_paused"):
            if state.get("phase") in ("running", "submitting", "freeing", "unknown"):
                raise SwitchError("ComfyUI handoff is already in progress")
        # Saved state can be stale after a server restart. Always revalidate
        # and pause Basalt before allowing ComfyUI to use the GPU.
        pause = pause_basalt()
        state.update(
            owner="comfyui", basalt_paused=True, prompt_id=None, phase="ready"
        )
        save_state(state)
        return result_with_state(state, pause=pause)


def wait_for_prompt(prompt_id):
    deadline = time.monotonic() + GENERATION_TIMEOUT_SECONDS
    last_status = {}
    while True:
        history = comfy(f"/history/{quote(prompt_id, safe='')}")
        complete, status = prompt_complete(history, prompt_id)
        if complete:
            return status
        last_status = status
        if time.monotonic() >= deadline:
            raise SwitchError(
                f"ComfyUI prompt {prompt_id} did not complete before timeout: "
                f"{last_status}. Basalt remains paused."
            )
        time.sleep(POLL_SECONDS)


def restore_basalt(state, prompt_id):
    if state.get("owner") != "comfyui" or not state.get("basalt_paused"):
        raise SwitchError(
            "Refusing to wake Basalt: saved state does not show ComfyUI ownership"
        )
    saved_prompt_id = state.get("prompt_id")
    if prompt_id and saved_prompt_id != prompt_id:
        raise SwitchError("prompt_id does not match saved ComfyUI ownership state")
    prompt_id = saved_prompt_id or prompt_id
    if prompt_id:
        history = comfy(f"/history/{quote(prompt_id, safe='')}")
        complete, status = prompt_complete(history, prompt_id)
        if not complete:
            raise SwitchError(
                f"ComfyUI prompt {prompt_id} is not complete: {status}"
            )
    elif state.get("phase") == "running":
        raise SwitchError("Running ComfyUI prompt has no saved prompt_id")
    queue = comfy("/queue")
    if queue_active(queue):
        raise SwitchError("ComfyUI queue is not idle; refusing to wake Basalt")
    before_stats = comfy("/system_stats")
    state["phase"] = "freeing"
    save_state(state)
    comfy("/free", "POST", {"unload_models": True})
    after_stats = wait_for_vram_release(before_stats)
    wake = wake_basalt()
    state.update(owner="basalt", basalt_paused=False, prompt_id=None, phase="idle")
    save_state(state)
    return result_with_state(state, wake=wake, comfyui_stats=after_stats)


def command_run_comfyui(prompt, seed, wait=False):
    with locked():
        state = load_state()
        if (
            state.get("owner") == "comfyui"
            and state.get("basalt_paused")
            and state.get("phase") in ("running", "submitting", "freeing", "unknown")
        ):
            raise SwitchError(
                "A ComfyUI handoff is already in progress; use status/history"
            )
        # Do not trust saved ownership after a restart: Basalt may have loaded
        # its model again while the state file still says ComfyUI owns the GPU.
        pause = pause_basalt()
        state.update(
            owner="comfyui", basalt_paused=True, prompt_id=None, phase="ready"
        )
        save_state(state)
        workflow = workflow_for_prompt(prompt, seed)
        state.update(
            owner="comfyui", basalt_paused=True, prompt_id=None, phase="submitting"
        )
        save_state(state)
        submission = comfy("/prompt", "POST", {"prompt": workflow})
        if not isinstance(submission, dict) or not submission.get("prompt_id"):
            state["phase"] = "unknown"
            save_state(state)
            raise SwitchError(
                "ComfyUI /prompt did not return a prompt_id; inspect the queue"
            )
        state.update(prompt_id=submission["prompt_id"], phase="running")
        save_state(state)
        if wait:
            wait_for_prompt(submission["prompt_id"])
            restored = restore_basalt(state, submission["prompt_id"])
            return result_with_state(
                restored, pause=pause, submission=submission
            )
        return result_with_state(state, pause=pause, submission=submission)


def command_to_basalt(prompt_id):
    with locked():
        return restore_basalt(load_state(), prompt_id)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("status")
    commands.add_parser("to-comfyui")
    run_parser = commands.add_parser("run-comfyui")
    run_parser.add_argument("--prompt", required=True)
    run_parser.add_argument("--seed", type=int)
    run_parser.add_argument("--wait", action="store_true")
    restore_parser = commands.add_parser("to-basalt")
    restore_parser.add_argument("--prompt-id")
    args = parser.parse_args()
    try:
        if args.command == "status":
            result = command_status()
        elif args.command == "to-comfyui":
            result = command_to_comfyui()
        elif args.command == "run-comfyui":
            result = command_run_comfyui(args.prompt, args.seed, wait=args.wait)
        else:
            result = command_to_basalt(args.prompt_id)
        print(json.dumps(result, indent=2))
    except SwitchError as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
