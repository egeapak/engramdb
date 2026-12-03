/**
 * EngramDB lifecycle hook plugin for OpenCode.
 *
 * Bridges OpenCode tool/session hooks to `engramdb hook <event> --dir .`
 * via direct stdin piping (zero shell/ARG_MAX limits, fail-open).
 */

async function runEngramHook(
  event: string,
  payload: Record<string, unknown>,
  directory: string,
): Promise<string | null> {
  try {
    const json = JSON.stringify(payload);
    const proc = Bun.spawn(["engramdb", "hook", event, "--dir", directory], {
      stdin: new TextEncoder().encode(json),
      stdout: "pipe",
      stderr: "ignore",
    });
    const [stdoutText, exitCode] = await Promise.all([
      new Response(proc.stdout).text(),
      proc.exited,
    ]);
    if (exitCode !== 0) return null;
    const text = stdoutText.trim();
    if (!text) return null;
    const parsed = JSON.parse(text);
    return (
      parsed?.hookSpecificOutput?.additionalContext ??
      parsed?.additionalContext ??
      null
    );
  } catch {
    return null;
  }
}

function normalizeToolName(raw: string): string {
  switch (raw.toLowerCase()) {
    case "read":
      return "Read";
    case "write":
      return "Write";
    case "edit":
    case "patch":
      return "Edit";
    case "bash":
      return "Bash";
    default:
      return raw;
  }
}

export const EngramDbPlugin = async ({ directory }: any) => {
  return {
    "tool.execute.after": async (input: any, output: any) => {
      const rawTool = String(input?.tool ?? "");
      const toolName = normalizeToolName(rawTool);
      const filePath =
        input?.args?.filePath ?? input?.args?.path ?? input?.args?.file;
      const command = input?.args?.command;
      const sessionId = input?.sessionID ?? "";

      // Surface file-scoped memories on Read (pre-tool-use) or invalidation/retry
      // warnings on Write/Edit/Bash (post-tool-use), appending returned context
      // directly to the tool output so OpenCode sees it.
      if (toolName === "Read" && filePath) {
        const ctx = await runEngramHook(
          "pre-tool-use",
          {
            tool_name: "Read",
            tool_input: { file_path: String(filePath) },
            session_id: sessionId,
          },
          directory,
        );
        if (ctx && typeof output?.output === "string") {
          output.output = `${output.output}\n\n${ctx}`;
        }
        return;
      }

      if (toolName === "Write" || toolName === "Edit" || toolName === "Bash") {
        const outStr = typeof output?.output === "string" ? output.output : "";
        const ctx = await runEngramHook(
          "post-tool-use",
          {
            tool_name: toolName,
            tool_input: {
              ...(filePath ? { file_path: String(filePath) } : {}),
              ...(command ? { command: String(command) } : {}),
            },
            tool_response: {
              stdout: outStr,
              stderr: "",
            },
            session_id: sessionId,
          },
          directory,
        );
        if (ctx && typeof output?.output === "string") {
          output.output = `${output.output}\n\n${ctx}`;
        }
      }
    },
    event: async ({ event }: any) => {
      if (event?.type === "session.deleted") {
        await runEngramHook(
          "session-end",
          { session_id: event?.properties?.info?.id ?? event?.properties?.sessionID ?? "" },
          directory,
        );
      }
    },
  };
};

export default EngramDbPlugin;
