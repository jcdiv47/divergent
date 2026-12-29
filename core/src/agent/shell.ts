// The local shell on the Mac (capabilities.md "Local shell"): `shell_bash`, `shell_read`, `shell_edit` and
// `shell_worktree`, served by a helper in a dedicated macOS account, never the user's own. Each operation always asks,
// only operator and coder tasks in a run the user started can request one, results taint the run, and nothing replays.

import { defineTool, type ToolRegistration } from "@earendil-works/pi-durable";
import { obj, str } from "@earendil-works/pi-schema";
import { native } from "../host/native.ts";
import { RoleDoc, type RoleState } from "./state.ts";
import { fence } from "./tools.ts";
import { said, type Said } from "./said.ts";

let bootRaw: string | undefined;
let bootPlatform: string | undefined;

/** The local shell exists only where the agent runs on the Mac itself. */
export const shellHere = (): boolean => {
	const raw = globalThis.__hostBoot;
	if (raw !== bootRaw) {
		bootRaw = raw;
		bootPlatform = JSON.parse(raw).device.platform;
	}
	return bootPlatform === "macos";
};

export const SHELL_TOOLS = new Set(["shell_bash", "shell_read", "shell_edit", "shell_worktree"]);

export type ShellStatus = { enabled: boolean; user: string | null; revision: string | null };

export function shellStatus(): ShellStatus {
	try {
		return JSON.parse(native.shellStatus()) as ShellStatus;
	} catch {
		return { enabled: false, user: null, revision: null };
	}
}

const waiting = new Map<number, (reply: Record<string, unknown>) => void>();
let nextHandle = 1;

/** Dispatches `__piHost.shellResult`. */
export function shellResult(handle: number, json: string): void {
	const settle = waiting.get(handle);
	waiting.delete(handle);
	settle?.(JSON.parse(json));
}

function ask(request: Record<string, unknown>): Promise<Record<string, unknown>> {
	return new Promise((resolve) => {
		const handle = nextHandle++;
		waiting.set(handle, resolve);
		native.shellRequest(handle, JSON.stringify(request));
	});
}

/** The gate's shell rules, before class decisions (every shell tool is also on the always-ask list). */
export function checkShell(tool: string, role: RoleState): string | undefined {
	if (!SHELL_TOOLS.has(tool)) return undefined;
	if (role.role !== "operator" && role.role !== "coder") return "Only an operator or coder task can use the local shell.";
	if (tool === "shell_worktree" && role.role !== "coder") return "Only a coder task can make a worktree.";
	if (role.role === "coder" && role.host !== undefined) return `This task works on ${role.host}; it can't switch to the local shell.`;
	if (role.origin !== "user") return "The local shell works only in a request the user started. It was not done.";
	if (!shellStatus().enabled) return "The local shell is off. The user can set it up in Settings → This Mac's Tools → Local Shell.";
	return undefined;
}

const text = (value: string, isError = false) => ({ output: [{ type: "text" as const, text: value }], isError });

async function taint(api: { conversationId: unknown; commit: unknown }, context: unknown): Promise<void> {
	await (api.commit as (fn: (tx: import("@earendil-works/pi-durable").Tx) => Promise<void>, ctx: unknown) => Promise<void>)(async (tx) => {
		(await tx.doc(RoleDoc, api.conversationId as never)).tainted = true;
	}, context);
}

const where = () => `${shellStatus().user ?? said("approval.dedicated")}'s workspace`;

const shellBash = defineTool({
	name: "shell_bash",
	description: "Run one Bash command in the dedicated Mac account's workspace (asks the user every time). 60-second limit, 16 KiB of output.",
	parameters: obj({ command: str({ description: "The command; it starts in the workspace folder" }) }),
	async execute(args, api, context) {
		await taint(api, context);
		const reply = await ask({ op: "bash", command: args.command });
		if (typeof reply.error === "string") return text(reply.error, true);
		const status = reply.timedOut === true ? "It was stopped after 60 seconds." : `Exit code ${reply.exitCode ?? "unknown"}.`;
		const cut = reply.truncated === true ? " Output after the first 16 KiB was cut." : "";
		const output = String(reply.output ?? "");
		return text(`${status}${cut}${output ? `\n${fence(where(), output)}` : ""}`, reply.timedOut === true || reply.exitCode !== 0);
	},
});

const shellRead = defineTool({
	name: "shell_read",
	description: "Read a UTF-8 text file (at most 16 KiB) in the dedicated Mac account's workspace (asks the user every time).",
	parameters: obj({ path: str({ description: "Relative to the workspace" }) }),
	async execute(args, api, context) {
		await taint(api, context);
		const reply = await ask({ op: "read", path: args.path });
		if (typeof reply.error === "string") return text(reply.error, true);
		return text(fence(`${where()}/${args.path}`, String(reply.text ?? "")));
	},
});

const shellEdit = defineTool({
	name: "shell_edit",
	description: "Replace one exact, unique passage in a UTF-8 text file in the dedicated Mac account's workspace (asks the user every time). Read the file first.",
	parameters: obj({ path: str({ description: "Relative to the workspace" }), old_text: str({ description: "The exact passage; it must occur once" }), new_text: str({ description: "What replaces it" }) }),
	async execute(args, api, context) {
		await taint(api, context);
		const reply = await ask({ op: "edit", path: args.path, old: args.old_text, new: args.new_text });
		if (typeof reply.error === "string") return text(reply.error, true);
		return text(`Saved ${args.path} (${reply.bytes} bytes).`);
	},
});

const shellWorktree = defineTool({
	name: "shell_worktree",
	description: "Make a fresh detached Git worktree at HEAD of a repository folder in the dedicated Mac account's workspace (asks the user). Returns the new folder; work there.",
	parameters: obj({ repository: str({ description: "The repository folder, relative to the workspace" }) }),
	async execute(args, api, context) {
		await taint(api, context);
		const reply = await ask({ op: "worktree", repository: args.repository });
		if (typeof reply.error === "string") return text(reply.error, true);
		const folder = String(reply.folder);
		return text(`Created the worktree ${folder} (detached at HEAD of ${args.repository}). Prefix paths with ${folder}/ and start commands with cd ${folder} &&. Leave it for the user to review.`);
	},
});

export const SHELL_TOOL_LIST: ToolRegistration[] = [shellBash, shellRead, shellEdit, shellWorktree] as unknown as ToolRegistration[];

/** What an approval card says for a shell call: the account and the exact action. */
export function describeShell(tool: string, args: Record<string, unknown>): { title: Said; detail: Said } | undefined {
	if (!SHELL_TOOLS.has(tool)) return undefined;
	const user = shellStatus().user ?? said("approval.dedicated");
	switch (tool) {
		case "shell_bash":
			return { title: said("approval.shellRun", { user }), detail: String(args.command ?? "") };
		case "shell_read":
			return { title: said("approval.shellRead", { user }), detail: String(args.path ?? "") };
		case "shell_edit":
			return { title: said("approval.shellEdit", { user }), detail: said("approval.edit", { path: String(args.path ?? ""), old: String(args.old_text ?? ""), new: String(args.new_text ?? "") }) };
		default:
			return { title: said("approval.shellWorktree", { user }), detail: said("approval.atHead", { repository: String(args.repository ?? "") }) };
	}
}
