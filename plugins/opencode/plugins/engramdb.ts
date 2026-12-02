/**
 * EngramDB lifecycle hook plugin for OpenCode.
 *
 * Bridges OpenCode tool/session hooks to `engramdb hook <event> --dir .`
 * (fail-open: hook failures never block the OpenCode session).
 */

async function runEngramHook(
  $: any,
  event: string,
  payload: Record<string, unknown>,
  directory: string,
): Promise<string | null> {
  try {
    const json = JSON.stringify(payload);
    const out = await $`printf %s ${json} | engramdb hook ${event} --dir ${directory}`
      .quiet()
      .nothrow();
    if (out.exitCode !== 0) return null;
    const text = out.stdout.toString().trim();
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

export const EngramDbPlugin = async ({ $, directory }: any) => {
  return {
    "tool.execute.before": async (input: any, output: any) => {
      const tool = String(input?.tool ?? "");
      if (!/^(read|write|edit|patch)$/i.test(tool)) return;
      const filePath =
        output?.args?.filePath ?? output?.args?.path ?? output?.args?.file;
      if (!filePath) return;
      await runEngramHook(
        $,
        "pre-tool-use",
        {
          tool_name: tool,
          tool_input: { file_path: String(filePath) },
          session_id: input?.sessionID ?? "",
        },
        directory,
      );
    },
    "tool.execute.after": async (input: any, output: any) => {
      const tool = String(input?.tool ?? "");
      if (!/^(write|edit|patch|bash)$/i.test(tool)) return;
      const filePath =
        input?.args?.filePath ?? input?.args?.path ?? input?.args?.file;
      const command = input?.args?.command;
      await runEngramHook(
        $,
        "post-tool-use",
        {
          tool_name: tool,
          tool_input: {
            ...(filePath ? { file_path: String(filePath) } : {}),
            ...(command ? { command: String(command) } : {}),
          },
          tool_response: {
            output: typeof output?.output === "string" ? output.output : "",
          },
          session_id: input?.sessionID ?? "",
        },
        directory,
      );
    },
    event: async ({ event }: any) => {
      if (event?.type === "session.created") {
        await runEngramHook(
          $,
          "session-start",
          { session_id: event?.properties?.info?.id ?? "" },
          directory,
        );
      } else if (event?.type === "session.idle") {
        await runEngramHook(
          $,
          "session-end",
          { session_id: event?.properties?.sessionID ?? "" },
          directory,
        );
      }
    },
  };
};

export default EngramDbPlugin;
