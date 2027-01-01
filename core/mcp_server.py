#!/usr/bin/env python3
"""Stdio MCP server for the portable ComfyUI Bridge runtime."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import comfyui_bridge as bridge


TOOLS = [
    {
        "name": "comfyui_status",
        "description": "Check ComfyUI and inference-owner reachability, queue state, and saved GPU ownership.",
        "inputSchema": {
            "type": "object",
            "properties": {},
            "required": [],
            "additionalProperties": False,
        },
    },
    {
        "name": "comfyui_run",
        "description": "Generate an image or video with a ComfyUI workflow and restore the inference owner before returning.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {"type": "string", "description": "Image or video prompt."},
                "seed": {"type": "integer", "minimum": 0, "description": "Optional seed."},
                "profile": {"type": "string", "description": "Optional workflow profile path."},
            },
            "required": ["prompt"],
            "additionalProperties": False,
        },
    },
    {
        "name": "comfyui_history",
        "description": "Get ComfyUI execution status and output metadata for a prompt ID.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt_id": {"type": "string"},
                "profile": {"type": "string", "description": "Optional workflow profile path."},
            },
            "required": ["prompt_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "comfyui_restore",
        "description": "Release ComfyUI models and wake the inference owner after a non-waiting submission completes.",
        "inputSchema": {
            "type": "object",
            "properties": {"prompt_id": {"type": "string"}},
            "required": ["prompt_id"],
            "additionalProperties": False,
        },
    },
]


def text_result(value):
    return {
        "content": [
            {
                "type": "text",
                "text": value if isinstance(value, str) else json.dumps(value, indent=2),
            }
        ]
    }


def call_tool(name, arguments):
    if name == "comfyui_status":
        return bridge.command_status()
    if name == "comfyui_run":
        return bridge.command_run_comfyui(
            arguments["prompt"],
            arguments.get("seed"),
            wait=True,
            profile_path=arguments.get("profile"),
        )
    if name == "comfyui_history":
        return bridge.command_history(
            arguments["prompt_id"], arguments.get("profile")
        )
    if name == "comfyui_restore":
        return bridge.command_restore(arguments["prompt_id"])
    raise bridge.SwitchError(f"Unknown tool: {name}")


def error_response(message_id, code, message):
    return {
        "jsonrpc": "2.0",
        "id": message_id,
        "error": {"code": code, "message": message},
    }


def handle_message(message):
    message_id = message.get("id")
    method = message.get("method", "")
    if method.startswith("notifications/"):
        return None
    if method == "initialize":
        params = message.get("params") or {}
        return {
            "jsonrpc": "2.0",
            "id": message_id,
            "result": {
                "protocolVersion": params.get("protocolVersion", "2024-11-05"),
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "comfyui-bridge", "version": "0.3.0"},
            },
        }
    if method == "ping":
        return {"jsonrpc": "2.0", "id": message_id, "result": {}}
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": message_id, "result": {"tools": TOOLS}}
    if method == "tools/call":
        params = message.get("params") or {}
        try:
            result = call_tool(params.get("name", ""), params.get("arguments") or {})
            return {
                "jsonrpc": "2.0",
                "id": message_id,
                "result": text_result(result),
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": message_id,
                "result": {
                    "content": [{"type": "text", "text": str(exc)}],
                    "isError": True,
                },
            }
    return error_response(message_id, -32601, f"Method not found: {method}")


def main():
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            message = json.loads(line)
        except json.JSONDecodeError as exc:
            response = error_response(None, -32700, f"Parse error: {exc}")
        else:
            response = handle_message(message)
        if response is not None:
            sys.stdout.write(json.dumps(response, separators=(",", ":")) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
