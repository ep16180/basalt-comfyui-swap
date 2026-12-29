import { Plugin } from "@opencode/plugin";
import { execFile } from "node:child_process";
import { promisify } from "node:util";
import { fileURLToPath } from "node:url";

const execFileAsync = promisify(execFile);
const BASE_URL = (
  process.env.COMFYUI_URL || "http://127.0.0.1:8188"
).replace(/\/+$/, "");
const SWITCH_SCRIPT = fileURLToPath(
  new URL("../scripts/comfyui_gpu_switch.py", import.meta.url),
);

function textResult(value) {
  return {
    content:
      typeof value === "string" ? value : JSON.stringify(value, null, 2),
  };
}

async function runSwitch(args, context) {
  const { stdout } = await execFileAsync(
    "python3",
    [SWITCH_SCRIPT, ...args],
    {
      signal: context.signal,
      timeout: 1200000,
      maxBuffer: 1024 * 1024,
    },
  );
  return JSON.parse(stdout);
}

async function api(path, context, options = {}) {
  const response = await fetch(`${BASE_URL}${path}`, {
    ...options,
    signal: context.signal,
    headers: options.body
      ? { "content-type": "application/json", ...options.headers }
      : options.headers,
  });
  const text = await response.text();
  if (!response.ok) {
    throw new Error(
      `ComfyUI ${options.method || "GET"} ${path} failed: HTTP ${response.status} ${text.slice(0, 500)}`,
    );
  }
  if (!text) return {};
  try {
    return JSON.parse(text);
  } catch {
    return text;
  }
}

export default Plugin.define({
  id: "local.comfyui-api",
  async setup(ctx) {
    await ctx.tool.transform((editor) => {
      editor.namespace({
        name: "comfyui",
        description: "ComfyUI/Basalt GPU handoff and HTTP API tools",
      });

      editor.add({
        name: "status",
        description:
          "Check saved GPU ownership plus Basalt and ComfyUI reachability, queue state, and sanitized ComfyUI statistics.",
        input: {
          type: "object",
          properties: {},
          required: [],
          additionalProperties: false,
        },
        options: { namespace: "comfyui", codemode: false },
        execute: async (_input, context) =>
          textResult(await runSwitch(["status"], context)),
      });

      editor.add({
        name: "run",
        description:
          "For ComfyUI image generation only; do not use for code-generated SVG/canvas images. Pauses and unloads Basalt, submits the configured API-format workflow with the image prompt, waits for completion, releases ComfyUI models, and wakes Basalt before returning the prompt_id and result.",
        input: {
          type: "object",
          properties: {
            prompt: {
              type: "string",
              description: "Description of the image to generate.",
            },
            seed: {
              type: "integer",
              minimum: 0,
              description: "Optional sampler seed; omitted keeps the workflow seed.",
            },
          },
          required: ["prompt"],
          additionalProperties: false,
        },
        options: { namespace: "comfyui", codemode: false },
        execute: async ({ prompt, seed }, context) => {
          const args = ["run-comfyui", "--wait", "--prompt", prompt];
          if (seed !== undefined) args.push("--seed", String(seed));
          return textResult(await runSwitch(args, context));
        },
      });

      editor.add({
        name: "history",
        description:
          "Get ComfyUI execution status and output metadata for a prompt_id. The synchronous comfyui_run operation restores Basalt automatically; use comfyui_restore only for non-waiting CLI submissions.",
        input: {
          type: "object",
          properties: {
            prompt_id: {
              type: "string",
              description: "ComfyUI prompt ID returned when the workflow was queued.",
            },
          },
          required: ["prompt_id"],
          additionalProperties: false,
        },
        options: { namespace: "comfyui", codemode: false },
        execute: async ({ prompt_id }, context) =>
          textResult(
            await api(`/history/${encodeURIComponent(prompt_id)}`, context),
          ),
      });

      editor.add({
        name: "restore",
        description:
          "For non-waiting CLI submissions only: after the specified prompt is complete and its queue is idle, release ComfyUI models, verify VRAM recovery, and wake Basalt. Do not call after the synchronous comfyui_run operation or while a workflow is running.",
        input: {
          type: "object",
          properties: {
            prompt_id: {
              type: "string",
              description: "Completed ComfyUI prompt ID from comfyui_run.",
            },
          },
          required: ["prompt_id"],
          additionalProperties: false,
        },
        options: { namespace: "comfyui", codemode: false },
        execute: async ({ prompt_id }, context) =>
          textResult(
            await runSwitch(["to-basalt", "--prompt-id", prompt_id], context),
          ),
      });
    });
  },
});
