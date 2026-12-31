/**
 * EngramDB for pi: registers the MCP server and runs `engramdb hook` on pi's
 * lifecycle events, in the JSON those hooks expect.
 *
 * Every hook fails open: without `engramdb` on PATH, or without a store in the
 * project, pi behaves as if this extension were not there.
 */

import { spawn } from "node:child_process";
import { existsSync, readFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import type { ExtensionAPI, ExtensionContext } from "@earendil-works/pi-coding-agent";

const HOOK_TIMEOUT_MS = 10_000;
const MESSAGE_TYPE = "engramdb";
const RULES = readFileSync(
  fileURLToPath(new URL("../rules/engramdb.md", import.meta.url)),
  "utf8",
);

type Json = Record<string, unknown>;

/** Run one hook and return the JSON it printed, or undefined. Never rejects. */
function runHook(event: string, ctx: ExtensionContext, payload: Json): Promise<any> {
  return new Promise((done) => {
    const child = spawn("engramdb", ["hook", event, "--dir", ctx.cwd], {
      stdio: ["pipe", "pipe", "ignore"],
      timeout: HOOK_TIMEOUT_MS,
    });
    let stdout = "";
    child.stdout.setEncoding("utf8").on("data", (chunk) => (stdout += chunk));
    child.on("error", () => done(undefined));
    child.on("close", () => {
      try {
        done(JSON.parse(stdout));
      } catch {
        done(undefined);
      }
    });
    // A hook that exits without reading its input closes the pipe.
    child.stdin.on("error", () => {});
    child.stdin.end(
      JSON.stringify({
        session_id: ctx.sessionManager.getSessionId(),
        transcript_path: ctx.sessionManager.getSessionFile(),
        cwd: ctx.cwd,
        ...payload,
      }),
    );
  });
}

async function hookContext(
  event: string,
  ctx: ExtensionContext,
  payload: Json,
): Promise<string | undefined> {
  const output = await runHook(event, ctx, payload);
  return output?.hookSpecificOutput?.additionalContext;
}

function hasStore(ctx: ExtensionContext): boolean {
  return existsSync(join(ctx.cwd, ".engramdb"));
}

function textOf(content: unknown): string {
  if (!Array.isArray(content)) return "";
  return content.map((block) => block?.text ?? "").join("\n");
}

function message(content: string) {
  return { customType: MESSAGE_TYPE, content, display: true };
}

const FILE_TOOLS: Record<string, string> = { read: "Read", write: "Write", edit: "Edit" };
const HANDOFF_TOOL = /^mcp__engramdb__handoff_(save|load)$/;

/** pi's reasons for a session to start and to end, as Claude Code names them. */
const START_SOURCE: Record<string, string> = {
  startup: "startup",
  new: "clear",
  resume: "resume",
  fork: "fork",
};
const END_REASON: Record<string, string> = {
  quit: "prompt_input_exit",
  new: "clear",
  resume: "resume",
  fork: "other",
};

export default function (pi: ExtensionAPI) {
  pi.registerMcpServer("engramdb", {
    command: "engramdb",
    // pi starts the server in the session's directory.
    args: ["serve", "--dir", "."],
    description: "Persistent memory of this project: decisions, hazards, conventions, handoffs.",
    toolExposure: {
      query: "direct",
      get: "direct",
      create: "direct",
      update: "direct",
      challenge: "direct",
    },
  });

  pi.on("session_start", async (event, ctx) => {
    const source = START_SOURCE[event.reason];
    if (!source) return;
    const context = await hookContext("session-start", ctx, { source });
    if (context) pi.sendMessage(message(context), { deliverAs: "nextTurn" });
  });

  pi.on("before_agent_start", async (event, ctx) => {
    if (hasStore(ctx)) {
      event.systemPromptOptions.sections = {
        ...event.systemPromptOptions.sections,
        engramdb: RULES,
      };
    }
    if (event.messageType === "custom") return;
    const context = await hookContext("user-prompt-submit", ctx, { prompt: event.prompt });
    if (context) return { message: message(context) };
  });

  // The MCP server does not know pi's session id, and the handoff tools need it.
  pi.on("tool_call", (event, ctx) => {
    const input = event.input as Json;
    if (HANDOFF_TOOL.test(event.toolName) && !input.session_id) {
      input.session_id = ctx.sessionManager.getSessionId();
    }
  });

  // pi lets a hook add text to a tool's result, not to the call before it
  // runs, so the memories about a file arrive with the result.
  pi.on("tool_result", async (event, ctx) => {
    if (!hasStore(ctx)) return;
    const input = event.input as Json;
    const found: (string | undefined)[] = [];
    const fileTool = FILE_TOOLS[event.toolName];
    if (fileTool && typeof input.path === "string" && !event.isError) {
      const payload = {
        tool_name: fileTool,
        tool_input: { file_path: resolve(ctx.cwd, input.path) },
      };
      found.push(await hookContext("pre-tool-use", ctx, payload));
      if (fileTool !== "Read") found.push(await hookContext("post-tool-use", ctx, payload));
    } else if (event.toolName === "bash") {
      const payload = {
        hook_event_name: event.isError ? "PostToolUseFailure" : "PostToolUse",
        tool_name: "Bash",
        tool_input: { command: input.command },
        tool_response: { stdout: textOf(event.content), stderr: "" },
      };
      found.push(await hookContext("post-tool-use", ctx, payload));
    } else if (HANDOFF_TOOL.test(event.toolName)) {
      await runHook("post-tool-use", ctx, {
        hook_event_name: "PostToolUse",
        tool_name: event.toolName,
        tool_response: { isError: event.isError },
      });
    }
    const context = found.filter(Boolean).join("\n\n");
    if (context) return { content: [...event.content, { type: "text", text: context }] };
  });

  // Compaction drops what the hooks injected, so they may show it again.
  pi.on("session_compact", async (_event, ctx) => {
    await runHook("pre-compact", ctx, {});
    const context = await hookContext("session-start", ctx, { source: "compact" });
    if (context) pi.sendMessage(message(context));
  });

  // Asks once per session to save a handoff, after enough work without one.
  pi.on("agent_before_settle", async (event, ctx) => {
    if (!ctx.hasUI || !hasStore(ctx)) return;
    const answer = await runHook("stop", ctx, {});
    if (answer?.decision !== "block") return;
    const nudge = { type: "custom_message" as const, ...message(answer.reason) };
    return { entries: [...event.entries, nudge], continue: true };
  });

  pi.on("session_shutdown", async (event, ctx) => {
    const reason = END_REASON[event.reason];
    if (reason) await runHook("session-end", ctx, { reason });
  });
}
