import { Plugin } from "@opencode/plugin";
import { execFile } from "node:child_process";
import { promisify } from "node:util";
import { fileURLToPath } from "node:url";
import { readFile } from "node:fs/promises";
import { homedir } from "node:os";
import path from "node:path";

const execFileAsync = promisify(execFile);
const SWITCH_SCRIPT = fileURLToPath(
  new URL("../scripts/comfyui_gpu_switch.py", import.meta.url),
);

function textResult(value) {
  return {
    content:
      typeof value === "string" ? value : JSON.stringify(value, null, 2),
  };
}

function expandHome(file) {
  if (file === "~") return homedir();
  if (file.startsWith("~/")) return path.join(homedir(), file.slice(2));
  return file;
}

async function resolveOpenCodeApiKey(key, configPath) {
  if (typeof key !== "string" || !key) return undefined;
  if (key.startsWith("{env:") && key.endsWith("}")) {
    return process.env[key.slice(5, -1)];
  }
  if (key.startsWith("{file:") && key.endsWith("}")) {
    const file = expandHome(key.slice(6, -1));
    const resolved = path.isAbsolute(file)
      ? file
      : path.resolve(path.dirname(configPath), file);
    return (await readFile(resolved, "utf8")).trim();
  }
  return key;
}

async function adapterEnvironment() {
  const env = {
    ...process.env,
    INFERENCE_OWNER: process.env.INFERENCE_OWNER || "basalt",
  };
  if (!env.INFERENCE_API_KEY && !env.BASALT_API_KEY) {
    const configPath = path.join(homedir(), ".config/opencode/opencode.json");
    let config;
    try {
      config = JSON.parse(await readFile(configPath, "utf8"));
    } catch {
      return env;
    }
    const providers = config.providers || config.provider || {};
    const basalt = providers.basalt || {};
    const settings = basalt.settings || basalt.options || {};
    const key = await resolveOpenCodeApiKey(settings.apiKey, configPath);
    if (key) env.INFERENCE_API_KEY = key;
  }
  return env;
}

async function runSwitch(args, context) {
  const { stdout } = await execFileAsync(
    "python3",
    [SWITCH_SCRIPT, ...args],
    {
      signal: context.signal,
      timeout: 1200000,
      maxBuffer: 1024 * 1024,
      env: await adapterEnvironment(),
    },
  );
  return JSON.parse(stdout);
}

export default Plugin.define({
  id: "local.comfyui-api",
  async setup(ctx) {
    await ctx.tool.transform((editor) => {
      editor.namespace({
        name: "comfyui",
        description: "ComfyUI GPU handoff and HTTP API tools (OpenCode adapter)",
      });

      editor.add({
        name: "status",
        description:
          "Check saved GPU ownership plus inference-owner and ComfyUI reachability, queue state, and sanitized ComfyUI statistics.",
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
          "For ComfyUI image or video generation; do not use for code-generated SVG/canvas images. Pauses the inference owner, submits the configured API-format workflow with the image or video prompt, waits for completion, releases ComfyUI models, and wakes the inference owner before returning the prompt_id, result, and profile-mapped outputs.",
        input: {
          type: "object",
          properties: {
            prompt: {
              type: "string",
              description: "Description of the image or video to generate.",
            },
            seed: {
              type: "integer",
              minimum: 0,
              description: "Optional sampler seed; omitted keeps the workflow seed.",
            },
            profile: {
              type: "string",
              description: "Optional workflow profile path.",
            },
          },
          required: ["prompt"],
          additionalProperties: false,
        },
        options: { namespace: "comfyui", codemode: false },
        execute: async ({ prompt, seed, profile }, context) => {
          const args = ["run-comfyui", "--wait", "--prompt", prompt];
          if (seed !== undefined) args.push("--seed", String(seed));
          if (profile !== undefined) args.push("--profile", profile);
          return textResult(await runSwitch(args, context));
        },
      });

      editor.add({
        name: "history",
        description:
          "Get ComfyUI execution status and output metadata for a prompt_id. The synchronous comfyui_run operation restores the inference owner automatically; use comfyui_restore only for non-waiting CLI submissions. An optional profile adds profile_outputs.",
        input: {
          type: "object",
          properties: {
            prompt_id: {
              type: "string",
              description: "ComfyUI prompt ID returned when the workflow was queued.",
            },
            profile: {
              type: "string",
              description: "Optional workflow profile path for mapped outputs.",
            },
          },
          required: ["prompt_id"],
          additionalProperties: false,
        },
        options: { namespace: "comfyui", codemode: false },
        execute: async ({ prompt_id, profile }, context) => {
          const args = ["history", "--prompt-id", prompt_id];
          if (profile !== undefined) args.push("--profile", profile);
          return textResult(await runSwitch(args, context));
        },
      });

      editor.add({
        name: "restore",
        description:
          "For non-waiting CLI submissions only: after the specified prompt is complete and its queue is idle, release ComfyUI models, verify VRAM recovery, and wake the inference owner. Do not call after the synchronous comfyui_run operation or while a workflow is running.",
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
            await runSwitch(["restore", "--prompt-id", prompt_id], context),
          ),
      });
    });
  },
});
