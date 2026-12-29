"""Optional Basalt inference-owner adapter."""

import time


class BasaltInferenceOwner:
    name = "basalt"

    def __init__(self, inference, preflight, error_type, timeout, poll_seconds):
        self._inference = inference
        self._preflight = preflight
        self._error_type = error_type
        self._timeout = timeout
        self._poll_seconds = poll_seconds

    def status(self):
        return self._inference("/v1/status")

    def pause(self):
        self._preflight()
        deadline = time.monotonic() + self._timeout
        last = None
        while True:
            result = self._inference("/pause", "POST", {"unload": True})
            last = result
            if isinstance(result, dict):
                unload = result.get("unload")
                if unload in ("unloaded", "not loaded"):
                    return result
                if unload == "busy" or result.get("status") == "paused":
                    if time.monotonic() < deadline:
                        time.sleep(self._poll_seconds)
                        continue
            else:
                raise self._error_type(f"Unexpected inference pause response: {result}")
            break
        raise self._error_type(
            f"Inference owner did not finish unloading; last response: {last}. "
            "It may remain paused."
        )

    def wake(self):
        result = self._inference("/wake", "POST", {})
        if isinstance(result, dict) and result.get("status") not in (None, "awake"):
            raise self._error_type(f"Unexpected inference wake response: {result}")
        return result
