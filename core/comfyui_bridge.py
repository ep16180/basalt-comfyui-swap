#!/usr/bin/env python3
"""Harness-neutral ComfyUI GPU handoff and workflow runtime.

The core uses environment-based configuration and never starts or stops a
server. Inference-server support is provided by owner adapters. The local lock
and state file serialize cooperative callers; direct clients can bypass them.
"""

import argparse
import copy
import fcntl
import json
import os
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from urllib import error, request
from urllib.parse import quote, urlencode

def env_or(*names, default):
    for name in names:
        value = os.environ.get(name)
        if value:
            return value
    return default


HOME = Path.home()
STATE_PATH = Path(
    env_or(
        "COMFYUI_BRIDGE_STATE",
        "COMFYUI_SWITCH_STATE",
        default=str(HOME / ".local/state/comfyui-bridge/state.json"),
    )
)
LOCK_PATH = Path(
    env_or(
        "COMFYUI_BRIDGE_LOCK",
        "COMFYUI_SWITCH_LOCK",
        default=str(HOME / ".local/state/comfyui-bridge/lock"),
    )
)
INFERENCE_OWNER_NAME = os.environ.get("INFERENCE_OWNER", "basalt")
INFERENCE_URL = env_or(
    "INFERENCE_URL",
    "BASALT_URL",
    default="http://127.0.0.1:8082",
).rstrip("/")
if INFERENCE_URL.endswith("/v1"):
    INFERENCE_URL = INFERENCE_URL[:-3]
COMFYUI_URL = os.environ.get(
    "COMFYUI_URL", "http://127.0.0.1:8188"
).rstrip("/")
WORKFLOW_PATH = Path(
    os.environ.get(
        "COMFYUI_WORKFLOW_PATH", str(HOME / "Downloads/workflow.api.json")
    )
)
WORKFLOW_PROFILE_PATH = Path(
    os.environ.get(
        "COMFYUI_WORKFLOW_PROFILE",
        str(HOME / ".config/comfyui-bridge/workflow.profile.json"),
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
        "inference_paused": False,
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
    # Migrate the original Basalt-specific state shape without retaining it in
    # newly written state files.
    if "basalt_paused" in state and "inference_paused" not in state:
        result["inference_paused"] = state["basalt_paused"]
    if result.get("owner") == "basalt":
        result["owner"] = "inference"
    result.pop("basalt_paused", None)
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


def inference_api_key():
    return os.environ.get("INFERENCE_API_KEY") or os.environ.get(
        "BASALT_API_KEY"
    )


def decode_body(raw, secret=None):
    text = raw.decode("utf-8", "replace")
    if secret:
        text = text.replace(secret, "[redacted]")
    return text


def api(base, path, method="GET", payload=None, auth=False, timeout=30):
    key = inference_api_key() if auth else None
    if auth and not key:
        raise SwitchError(
            "Inference API key not found; set INFERENCE_API_KEY or BASALT_API_KEY"
        )
    data = None
    headers = {"Accept": "application/json"}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    if key:
        headers["Authorization"] = f"Bearer {key}"
    req = request.Request(base + path, data=data, headers=headers, method=method)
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


def inference(path, method="GET", payload=None):
    return api(INFERENCE_URL, path, method, payload, auth=True)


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
            "refusing to wake the inference owner"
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
                "ComfyUI /free did not release enough VRAM; "
                "the inference owner remains paused"
            )
        time.sleep(POLL_SECONDS)


class InferenceOwner:
    name = "generic"

    def status(self):
        raise NotImplementedError

    def pause(self):
        raise NotImplementedError

    def wake(self):
        raise NotImplementedError


class NullInferenceOwner(InferenceOwner):
    """Explicit ComfyUI-only mode for users without an inference owner."""

    name = "none"

    def status(self):
        return {"status": "disabled"}

    def pause(self):
        comfy_preflight()
        return {"status": "disabled"}

    def wake(self):
        return {"status": "disabled"}


def get_owner():
    if INFERENCE_OWNER_NAME == "basalt":
        from owners.basalt import BasaltInferenceOwner

        return BasaltInferenceOwner(
            inference,
            comfy_preflight,
            SwitchError,
            TIMEOUT_SECONDS,
            POLL_SECONDS,
        )
    if INFERENCE_OWNER_NAME in ("none", "null"):
        return NullInferenceOwner()
    raise SwitchError(
        f"Unsupported INFERENCE_OWNER '{INFERENCE_OWNER_NAME}'; "
        "use 'basalt' or 'none'"
    )


owner = get_owner()


def read_json(path, description):
    try:
        value = json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise SwitchError(f"Cannot read {description}: {exc}") from exc
    if not isinstance(value, dict):
        raise SwitchError(f"{description} is not a JSON object")
    return value


def matching_nodes(workflow, target):
    for node_id, node in workflow.items():
        if not isinstance(node, dict) or not isinstance(node.get("inputs"), dict):
            continue
        if target.get("node_id") is not None and str(node_id) != str(target["node_id"]):
            continue
        if (
            target.get("class_type") is not None
            and node.get("class_type") != target["class_type"]
        ):
            continue
        yield node_id, node


def apply_profile(workflow, profile, prompt=None, seed=None):
    if prompt is not None:
        for target in profile.get("prompt_targets", []):
            field = target.get("field")
            if not field:
                raise SwitchError("Workflow profile prompt target is missing 'field'")
            for _, node in matching_nodes(workflow, target):
                inputs = node["inputs"]
                if target.get("only_if_string", True) and not isinstance(
                    inputs.get(field), str
                ):
                    continue
                inputs[field] = prompt
    if seed is not None:
        for target in profile.get("seed_targets", []):
            field = target.get("field")
            if not field:
                raise SwitchError("Workflow profile seed target is missing 'field'")
            for _, node in matching_nodes(workflow, target):
                inputs = node["inputs"]
                if target.get("only_if_number", True) and not isinstance(
                    inputs.get(field), (int, float)
                ):
                    continue
                inputs[field] = seed
    for default in profile.get("defaults", []):
        field = default.get("field")
        if not field or "value" not in default:
            raise SwitchError("Workflow profile default is incomplete")
        for _, node in matching_nodes(workflow, default):
            node["inputs"].setdefault(field, copy.deepcopy(default["value"]))
    return workflow


def workflow_for_prompt(prompt, seed, profile_path=None):
    workflow = read_json(WORKFLOW_PATH, "ComfyUI workflow")
    profile = read_json(profile_path or WORKFLOW_PROFILE_PATH, "workflow profile")
    return apply_profile(workflow, profile, prompt, seed)


def extract_outputs(history, prompt_id, profile_path=None, workflow_path=None):
    profile = read_json(profile_path or WORKFLOW_PROFILE_PATH, "workflow profile")
    entry = history.get(prompt_id) or {}
    outputs = entry.get("outputs") or {}
    target = profile.get("output")
    if not target:
        return outputs
    workflow = read_json(workflow_path or WORKFLOW_PATH, "ComfyUI workflow")
    field_names = target.get("fields")
    multiple_fields = field_names is not None
    if multiple_fields:
        if target.get("field"):
            raise SwitchError(
                "Workflow profile output cannot specify both 'field' and 'fields'"
            )
        if (
            not isinstance(field_names, list)
            or not field_names
            or any(not isinstance(name, str) or not name for name in field_names)
        ):
            raise SwitchError(
                "Workflow profile output 'fields' must be a non-empty list of strings"
            )
    else:
        field = target.get("field")
        if not field:
            raise SwitchError("Workflow profile output target is missing 'field'")
        field_names = [field]
    result = {}
    for node_id, _ in matching_nodes(workflow, target):
        node_output = outputs.get(node_id)
        if isinstance(node_output, dict):
            selected = {
                name: node_output[name] for name in field_names if name in node_output
            }
            if selected:
                result[node_id] = selected if multiple_fields else selected[field_names[0]]
    return result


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
        result = {"saved_state": state, "inference_owner": owner.name}
        try:
            queue = comfy("/queue")
            comfy_result = {"reachable": True, "queue": queue}
            if not queue_active(queue):
                comfy_result["stats"] = sanitized_stats(comfy("/system_stats"))
            result["comfyui"] = comfy_result
        except SwitchError as exc:
            result["comfyui"] = {"reachable": False, "error": str(exc)}
        try:
            result["inference"] = {"reachable": True, "status": owner.status()}
        except SwitchError as exc:
            result["inference"] = {"reachable": False, "error": str(exc)}
        return result


def command_history(prompt_id, profile_path=None):
    history = comfy(f"/history/{quote(prompt_id, safe='')}")
    if profile_path and isinstance(history, dict) and prompt_id in history:
        history[prompt_id]["profile_outputs"] = extract_outputs(
            history, prompt_id, profile_path
        )
    return history


def command_to_comfyui():
    with locked():
        state = load_state()
        if state.get("owner") == "comfyui" and state.get("inference_paused"):
            if state.get("phase") in ("running", "submitting", "freeing", "unknown"):
                raise SwitchError("ComfyUI handoff is already in progress")
        pause = owner.pause()
        state.update(owner="comfyui", inference_paused=True, prompt_id=None, phase="ready")
        save_state(state)
        return result_with_state(state, pause=pause)


def wait_for_prompt(prompt_id, timeout_seconds=None):
    if timeout_seconds is None:
        timeout_seconds = GENERATION_TIMEOUT_SECONDS
    deadline = time.monotonic() + timeout_seconds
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
                f"{last_status}. The inference owner remains paused."
            )
        time.sleep(POLL_SECONDS)


def prompt_error(status):
    errors = [
        message[1].get("exception_message", "unknown error")
        for message in status.get("messages", [])
        if message[0] == "execution_error"
    ]
    return "; ".join(errors or ["unknown error"])


def download_outputs(history, prompt_id, output_dir):
    entry = history.get(prompt_id) or {}
    destination_dir = Path(output_dir)
    destination_dir.mkdir(parents=True, exist_ok=True)
    files = []
    for node_id, output in (entry.get("outputs") or {}).items():
        if not isinstance(output, dict):
            continue
        for descriptor in output.get("images", []):
            if not isinstance(descriptor, dict) or not descriptor.get("filename"):
                continue
            filename = descriptor["filename"]
            subfolder = descriptor.get("subfolder", "")
            output_type = descriptor.get("type", "output")
            query = urlencode(
                {
                    "filename": filename,
                    "subfolder": subfolder,
                    "type": output_type,
                }
            )
            try:
                with request.urlopen(
                    f"{COMFYUI_URL}/view?{query}", timeout=60
                ) as response:
                    data = response.read()
            except (error.URLError, TimeoutError, OSError) as exc:
                raise SwitchError(f"Cannot download ComfyUI output {filename}: {exc}") from exc
            destination = destination_dir / Path(filename).name
            destination.write_bytes(data)
            files.append(
                {
                    "node_id": node_id,
                    "path": str(destination),
                    "filename": filename,
                    "subfolder": subfolder,
                    "type": output_type,
                    "bytes": len(data),
                }
            )
    return files


def restore_inference_owner(state, prompt_id):
    if state.get("owner") != "comfyui" or not state.get("inference_paused"):
        raise SwitchError(
            "Refusing to wake the inference owner: saved state does not show ComfyUI ownership"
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
        raise SwitchError("ComfyUI queue is not idle; refusing to wake the inference owner")
    before_stats = comfy("/system_stats")
    state["phase"] = "freeing"
    save_state(state)
    comfy("/free", "POST", {"unload_models": True})
    after_stats = wait_for_vram_release(before_stats)
    wake = owner.wake()
    state.update(owner="inference", inference_paused=False, prompt_id=None, phase="idle")
    save_state(state)
    return result_with_state(state, wake=wake, comfyui_stats=after_stats)


def command_run_comfyui(prompt, seed, wait=False, profile_path=None):
    with locked():
        state = load_state()
        if (
            state.get("owner") == "comfyui"
            and state.get("inference_paused")
            and state.get("phase") in ("running", "submitting", "freeing", "unknown")
        ):
            raise SwitchError(
                "A ComfyUI handoff is already in progress; use status/history"
            )
        # Validate the local workflow before changing GPU ownership. A missing
        # or malformed profile must not leave Basalt paused without a submission.
        workflow = workflow_for_prompt(prompt, seed, profile_path)
        # Revalidate actual ownership after any server restart.
        pause = owner.pause()
        state.update(owner="comfyui", inference_paused=True, prompt_id=None, phase="ready")
        save_state(state)
        state.update(
            owner="comfyui", inference_paused=True, prompt_id=None, phase="submitting"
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
            history = comfy(f"/history/{quote(submission['prompt_id'], safe='')}")
            outputs = extract_outputs(history, submission["prompt_id"], profile_path)
            restored = restore_inference_owner(state, submission["prompt_id"])
            return result_with_state(
                restored,
                pause=pause,
                submission=submission,
                outputs=outputs,
            )
        return result_with_state(state, pause=pause, submission=submission)


def command_run_workflow(
    workflow_path,
    profile_path=None,
    seed=None,
    output_dir=None,
    timeout_seconds=None,
):
    """Run an API workflow end-to-end without requiring an LLM during handoff."""
    workflow = read_json(workflow_path, "ComfyUI workflow")
    profile = read_json(profile_path, "workflow profile") if profile_path else None
    if profile is not None:
        workflow = apply_profile(workflow, profile, prompt=None, seed=seed)

    paused = False
    prompt_id = None
    pause = None
    try:
        with locked():
            state = load_state()
            if (
                state.get("owner") == "comfyui"
                and state.get("inference_paused")
                and state.get("phase") in ("running", "submitting", "freeing", "unknown")
            ):
                raise SwitchError("A ComfyUI handoff is already in progress")
            pause = owner.pause()
            paused = True
            state.update(
                owner="comfyui",
                inference_paused=True,
                prompt_id=None,
                phase="submitting",
            )
            save_state(state)
            submission = comfy("/prompt", "POST", {"prompt": workflow})
            if not isinstance(submission, dict) or not submission.get("prompt_id"):
                state["phase"] = "unknown"
                save_state(state)
                raise SwitchError(
                    "ComfyUI /prompt did not return a prompt_id; inspect the queue"
                )
            prompt_id = submission["prompt_id"]
            state.update(prompt_id=prompt_id, phase="running")
            save_state(state)

        status = wait_for_prompt(prompt_id, timeout_seconds)
        if status.get("status_str") == "error":
            raise SwitchError(f"ComfyUI prompt failed: {prompt_error(status)}")
        with locked():
            state = load_state()
            restored = restore_inference_owner(state, prompt_id)
        paused = False
    except Exception as exc:
        recovery_error = None
        if paused:
            try:
                with locked():
                    state = load_state()
                    restore_inference_owner(state, prompt_id)
                paused = False
            except Exception as first_recovery_error:
                recovery_error = str(first_recovery_error)
                if prompt_id:
                    try:
                        comfy("/interrupt", "POST", {})
                        deadline = time.monotonic() + 60
                        while time.monotonic() < deadline:
                            queue = comfy("/queue")
                            if not queue_active(queue):
                                break
                            time.sleep(POLL_SECONDS)
                        with locked():
                            state = load_state()
                            restore_inference_owner(state, prompt_id)
                        paused = False
                        recovery_error = None
                    except Exception as second_recovery_error:
                        recovery_error += (
                            f"; interrupt recovery failed: {second_recovery_error}"
                        )
        message = str(exc)
        if recovery_error:
            message += f"; recovery also failed: {recovery_error}"
        raise SwitchError(message) from exc

    history = comfy(f"/history/{quote(prompt_id, safe='')}")
    if profile_path:
        outputs = extract_outputs(history, prompt_id, profile_path, workflow_path)
    else:
        outputs = (history.get(prompt_id) or {}).get("outputs") or {}
    files = download_outputs(history, prompt_id, output_dir) if output_dir else []
    return result_with_state(
        restored,
        prompt_id=prompt_id,
        pause=pause,
        submission=submission,
        status=status,
        outputs=outputs,
        files=files,
    )


def command_restore(prompt_id):
    with locked():
        return restore_inference_owner(load_state(), prompt_id)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("status")
    commands.add_parser("to-comfyui")
    history_parser = commands.add_parser("history")
    history_parser.add_argument("--prompt-id", required=True)
    history_parser.add_argument("--profile")
    run_parser = commands.add_parser("run-comfyui")
    run_parser.add_argument("--prompt", required=True)
    run_parser.add_argument("--seed", type=int)
    run_parser.add_argument("--wait", action="store_true")
    run_parser.add_argument("--profile")
    workflow_parser = commands.add_parser("run-workflow")
    workflow_parser.add_argument("--workflow", required=True)
    workflow_parser.add_argument("--profile")
    workflow_parser.add_argument("--seed", type=int)
    workflow_parser.add_argument("--output-dir")
    workflow_parser.add_argument("--timeout", type=int)
    restore_parser = commands.add_parser("restore")
    restore_parser.add_argument("--prompt-id")
    legacy_parser = commands.add_parser("to-basalt")
    legacy_parser.add_argument("--prompt-id")
    args = parser.parse_args()
    try:
        if args.command == "status":
            result = command_status()
        elif args.command == "to-comfyui":
            result = command_to_comfyui()
        elif args.command == "history":
            result = command_history(args.prompt_id, args.profile)
        elif args.command == "run-comfyui":
            result = command_run_comfyui(
                args.prompt, args.seed, wait=args.wait, profile_path=args.profile
            )
        elif args.command == "run-workflow":
            result = command_run_workflow(
                args.workflow,
                profile_path=args.profile,
                seed=args.seed,
                output_dir=args.output_dir,
                timeout_seconds=args.timeout,
            )
        else:
            result = command_restore(args.prompt_id)
        print(json.dumps(result, indent=2))
    except SwitchError as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
