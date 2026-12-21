// Local MCP programs on the Mac, over the host's process bindings. The host runs only a program approved in Settings
// for that server, exactly as approved; this side only connects its pipes to pi-mcp's `PipeTransport`.

import type { McpPipe, McpPipeHandlers } from "@earendil-works/pi-mcp";
import { native } from "./native.ts";

type Handlers = McpPipeHandlers & { exit(code: number | null, error?: string): void };

const running = new Map<number, Handlers>();
let next = 1;

/** Dispatches `__piHost.programEvent`. */
export function programEvent(handle: number, type: "stdout" | "stderr" | "exit" | "error", payload: unknown): void {
	const handlers = running.get(handle);
	if (handlers === undefined) return;
	if (type === "stdout") handlers.onStdout(payload as Uint8Array);
	else if (type === "stderr") handlers.onStderr(payload as Uint8Array);
	else {
		running.delete(handle);
		handlers.exit(type === "exit" ? (payload as number | null) : null, type === "error" ? String(payload) : undefined);
	}
}

/** Starts server `serverId`'s approved program and returns its pipe. */
export async function openProgram(serverId: string, handlers: McpPipeHandlers): Promise<McpPipe> {
	const handle = next++;
	let settle!: (value: unknown) => void;
	let fail!: (error: Error) => void;
	const exited = new Promise<unknown>((resolve, reject) => {
		settle = resolve;
		fail = reject;
	});
	running.set(handle, {
		...handlers,
		exit: (code, error) => (error === undefined ? settle(code) : fail(new Error(error))),
	});
	try {
		native.programOpen(handle, serverId);
	} catch (error) {
		running.delete(handle);
		throw error;
	}
	return {
		write: (data) => native.programWrite(handle, typeof data === "string" ? native.utf8Encode(data) : data),
		closeStdin: () => native.programCloseStdin(handle),
		close: () => native.programKill(handle),
		exited,
	};
}
