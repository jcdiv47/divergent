// The `beforeTool` gate: trust policy on every call, by run origin and capability class (trust.md "Policy matrix").
// An `ask` parks the call on a durable signal keyed by the exact arguments; the user answers on this device, and Allow
// needs device authentication in the app. Safety lives here in code, never in prompts.

import { defineDoc, defineExtension, defineSignal, hook, ToolTask } from "@earendil-works/pi-durable";
import { bool, obj, opt } from "@earendil-works/pi-schema";
import { native } from "../host/native.ts";
import { PLAN_STAMP, PLANNED_TOOLS, planDataset } from "./datasets.ts";
import { env } from "./env.ts";
import { asked, ownWords } from "./judge.ts";
import { type Policy, type RoleState, TasksDoc } from "./state.ts";
import { mcpHub } from "./mcp.ts";
import { attended, checkDevice, describeDevice, groupOf } from "./device.ts";
import { checkShell, describeShell, SHELL_TOOLS, shellStatus } from "./shell.ts";
import { describeSsh, SSH_WORKSPACE, sshHub } from "./ssh.ts";
import { botAllows, classOf } from "./tools.ts";
import { english, said, type Said } from "./said.ts";

export const ApprovalSignal = defineSignal({ name: "app.approval", version: 1, schema: obj({ allow: bool(), always: opt(bool()) }) });

export type PendingApproval = {
	id: string;
	taskId: number;
	key: string;
	botId: string;
	conversationId: number;
	tool: string;
	title: Said;
	detail: Said;
	admin: boolean;
	canAlways: boolean;
	origin: string;
	until: number;
	createdAt: number;
};

/** Calls parked on the user, by approval id. Each parked gate registers itself again whenever it runs, and the list is
 * saved (`ApprovalsDoc`), since a parked gate doesn't run again until it is answered. */
export const pendingApprovals = new Map<string, PendingApproval>();

export type ApprovalsState = { pending: Record<string, PendingApproval>; [key: string]: any };

export const ApprovalsDoc = defineDoc<ApprovalsState>({
	kind: "app.approvals",
	version: 1,
	scope: "session",
	initial: () => ({ pending: {} }),
	checkpointWhen: () => false,
});
/** Answers given this session, so the card can say Allowed or Denied. */
export const answeredApprovals = new Map<string, { title: Said; detail: Said; allowed: boolean }>();

/** The one always-ask list (trust.md "Always ask"), for the tools this device has. */
const ALWAYS_ASK = new Set([
	"messages_send",
	"shortcuts_run",
	"calendar_update_event",
	"health_query",
	"photos_search",
	"alarms_set",
	"alarms_cancel",
	...SSH_WORKSPACE,
	"shell_bash",
	"shell_read",
	"shell_edit",
	"shell_worktree",
]);

function sortKeys(value: unknown): unknown {
	if (Array.isArray(value)) return value.map(sortKeys);
	if (value === null || typeof value !== "object") return value;
	return Object.fromEntries(Object.keys(value as object).sort().map((k) => [k, sortKeys((value as Record<string, unknown>)[k])]));
}

/** What an approval is for: this tool with exactly these arguments. A device signs it, so nobody may be able to find
 * other arguments with the same one. */
export function digest(name: string, args: unknown): string {
	return native.sha256Hex(JSON.stringify([name, sortKeys(args)]));
}

type Decision = { kind: "allow" } | { kind: "block"; reason: string } | { kind: "ask"; admin: boolean; canAlways: boolean; /** What may answer in the user's place: their words in this run, or the mandate they left. */ review?: "own" | "mandate" };

/** A group of device tools goes ahead unless its page says otherwise. */
function devicePolicy(name: string, policies: Record<string, Policy>): Policy | undefined {
	const group = groupOf(name);
	return group === undefined ? undefined : (policies[group] ?? "allow");
}

export function decide(name: string, args: Record<string, unknown>, role: RoleState): Decision {
	const cls = classOf(name, args);
	if (cls === "read" || cls === "draft") return { kind: "allow" };
	if (cls === "admin") {
		if (role.origin !== "user" || role.role !== "orchestrator") return { kind: "block", reason: "Only the user can confirm this, in a conversation they started. It was not done." };
		return { kind: "ask", admin: true, canAlways: false };
	}
	// write
	if (ALWAYS_ASK.has(name)) return { kind: "ask", admin: false, canAlways: false };
	if (!attended(role)) return { kind: "ask", admin: false, canAlways: false, ...(role.origin === "routine" ? { review: "mandate" as const } : {}) };
	const prefs = env().prefs();
	const granted = prefs.grants.some((g) => g.botId === role.botId && g.tool === name);
	// An MCP server's tools follow the server's policy (default Ask).
	const policy = mcpHub.policy(name) ?? sshHub.policy(name, args) ?? devicePolicy(name, prefs.toolPolicies) ?? "ask";
	const goes = granted || policy === "allow";
	if (goes && !role.tainted) return { kind: "allow" };
	return { kind: "ask", admin: false, canAlways: true, ...(goes || policy === "review" ? { review: "own" as const } : {}) };
}

/** The user's own words that a run goes back to: those in the Thread's run, or for a task those it was delegated on. */
async function wordsFor(conversationId: number, role: RoleState): Promise<string> {
	if (role.taskId === undefined) return ownWords(conversationId);
	const e = env();
	return (await e.harness.snapshot(TasksDoc, e.context))?.tasks[role.taskId]?.asked ?? "";
}

/** What the card says: the exact action, in readable words. */
export function describe(name: string, args: Record<string, unknown>): { title: Said; detail: Said } {
	if (name === "remember") return { title: said("approval.persona"), detail: String(args.text ?? "") };
	if (name === "skill_propose") return { title: said("approval.skill", { name: String(args.name ?? "") }), detail: `${args.description ?? ""}\n\n${args.body ?? ""}`.trim() };
	if (name === "routine") {
		const op = String(args.op);
		const verb = op === "delete" || op === "resume" || op === "edit" ? op : "update";
		const changes = Object.entries(args)
			.filter(([k, v]) => !["op", "id"].includes(k) && v !== undefined)
			.map(([k, v]) => `${k}: ${Array.isArray(v) ? v.join(", ") : String(v)}`)
			.join("\n");
		return { title: said(`approval.routine.${verb}`, { id: String(args.id ?? "") }), detail: changes };
	}
	const ssh = describeSsh(name, args) ?? describeShell(name, args) ?? describeDevice(name, args);
	if (ssh !== undefined) return ssh;
	const owner = mcpHub.owners.get(name);
	if (owner !== undefined) {
		const server = mcpHub.server(owner.serverId)?.name ?? "MCP server";
		const values = Object.entries(args)
			.map(([k, v]) => `${k}: ${typeof v === "string" ? v : JSON.stringify(v)}`)
			.join("\n");
		return { title: `${server}: ${owner.tool}`, detail: values || said("approval.noValues") };
	}
	const detail = Object.entries(args)
		.map(([k, v]) => `${k}: ${typeof v === "string" ? v : JSON.stringify(v)}`)
		.join("\n");
	return { title: name.replace(/_/g, " "), detail };
}

export const ApprovalGate = defineExtension({
	name: "divergent.gate",
	hooks: [
		hook(ToolTask, {
			beforeTool: async (call, api, context) => {
				const e = env();
				const role = await e.role(api.conversationId as number);
				const args = (call.arguments ?? {}) as Record<string, unknown>;
				// The orchestrator's scripts may call only read-class tools (orchestration.md "The orchestrator seat").
				if (call.parent !== undefined && (role.role === "orchestrator" || role.role === "check") && classOf(call.name, args) !== "read") {
					return { block: role.role === "check" ? "A check can only read. What it returns starts the run, which can act." : "Scripts can only read. Delegate anything that writes or changes things." };
				}
				// A server may be limited to some bots (capabilities.md "Which bots may use a connection"), applied on the
				// next call.
				if (!botAllows(role.botId, call.name)) {
					return { block: "The user limited that server to other bots. They can change that on its page in Settings → MCP Servers." };
				}
				// The saved index grants nothing: an MCP tool needs a current connection even to ask (capabilities.md
				// "MCP servers").
				if (mcpHub.owners.has(call.name) || call.name.startsWith("mcp__")) {
					// While its server is connecting the call waits; installing its tools again wakes it.
					if (mcpHub.connecting(call.name)) return { sleep: { until: api.now() + 30_000 } };
					const callable = mcpHub.callable(call.name);
					if (!callable.ok) return { block: callable.reason };
				}
				// SSH: the host exists and this bot may use it, a task stays on its host, workspace tools only in a run the
				// user started (capabilities.md "SSH hosts").
				const refused = sshHub.check(call.name, args, role);
				if (refused !== undefined) return { block: refused };
				const shellRefused = checkShell(call.name, role);
				if (shellRefused !== undefined) return { block: shellRefused };
				// What is refused anyway isn't asked. One that waits was checked, and its card says what was there.
				const deviceRefused = pendingApprovals.has(`${api.taskId}:${digest(call.name, args)}`) ? undefined : checkDevice(call.name, args);
				if (deviceRefused !== undefined && (await api.readSignal(ApprovalSignal, digest(call.name, args), context)) === undefined) return { block: deviceRefused };
				const decision = decide(call.name, args, role);
				if (decision.kind === "allow") return undefined;
				if (decision.kind === "block") return { block: decision.reason };
				const key = digest(call.name, args);
				const id = `${api.taskId}:${key}`;
				const state = await api.readSignal(ApprovalSignal, key, context);
				if (decision.review !== undefined && state === undefined && !pendingApprovals.has(id)) {
					// Once per call: a restart finds the answer there was.
					let passed = await api.memo<boolean>(`review.${key}`, context);
					if (passed === undefined) {
						const words = decision.review === "own" ? await wordsFor(api.conversationId as number, role) : ((await e.away())?.text ?? "");
						const action = describe(call.name, args);
						passed = await api.memo(`review.${key}`, await asked(api.conversationId as number, words, `${call.name}: ${english(action.title)}\n${english(action.detail)}`, decision.review === "mandate"), context);
						if (passed && decision.review === "mandate") await e.awayDid(action.title, "done");
					}
					if (passed) return undefined;
				}
				const until = await api.memo(`approval.until.${key}`, api.now() + (attended(role) ? 24 * 3600_000 : 30 * 60_000), context);
				// A dataset change is checked before it asks, so you never confirm one that can't be done, and again after:
				// the approval covers what the card showed (an import's rows, the rows to delete), not only the arguments.
				let plan: ReturnType<typeof planDataset>;
				if (PLANNED_TOOLS.has(call.name)) {
					try {
						await e.materialize();
						plan = planDataset(call.name, args);
					} catch (error) {
						if (pendingApprovals.delete(id)) e.keepApproval(id, undefined);
						e.changed();
						return { block: `Refused: ${error instanceof Error ? error.message : String(error)}. It was not done.` };
					}
				}
				const waiting = groupOf(call.name) === undefined ? undefined : pendingApprovals.get(id);
				const { title, detail } = plan ?? waiting ?? describe(call.name, args);
				const askedStamp = plan === undefined ? undefined : (await api.memo(PLAN_STAMP, plan.stamp, context));
				// A host saved again while its call waited: the call isn't sent (capabilities.md "SSH hosts").
				const sshHost = sshHub.host(args.host);
				const askedRev = sshHost && call.name.startsWith("ssh_") ? await api.memo(`ssh.rev.${key}`, sshHost.rev, context) : undefined;
				// Setting the local shell up again invalidates every earlier approval (trust.md "Shell and hosts").
				const askedShell = SHELL_TOOLS.has(call.name) ? await api.memo(`shell.rev.${key}`, shellStatus().revision ?? "", context) : undefined;
				if (state === undefined) {
					const fresh = !pendingApprovals.has(id);
					const entry: PendingApproval = {
						id,
						taskId: api.taskId as number,
						key,
						botId: role.botId,
						conversationId: api.conversationId as number,
						tool: call.name,
						title,
						detail,
						admin: decision.admin,
						canAlways: decision.canAlways && attended(role),
						origin: role.origin,
						until,
						createdAt: api.now(),
					};
					pendingApprovals.set(id, entry);
					if (fresh) {
						e.keepApproval(id, entry);
						const posted = await api.memo<boolean>(`approval.posted.${key}`, context);
						if (posted === undefined) {
							await api.memo(`approval.posted.${key}`, true, context);
							await e.postCard(role.botId, { type: "approval", approvalId: id }, `approval:${id}`);
							e.notify(role.botId, decision.admin ? said("approval.confirm") : said("approval.needed"), title, "approval");
						}
					}
					e.changed();
					return { sleep: { signals: [ApprovalSignal.key(key)], until } };
				}
				if (pendingApprovals.delete(id)) e.keepApproval(id, undefined);
				const allowed = state.kind === "value" && state.value.allow;
				answeredApprovals.set(id, { title, detail, allowed });
				e.changed();
				if (state.kind !== "value" && role.origin === "routine") await e.awayDid(title, "expired");
				if (state.kind !== "value") return { block: "No answer in time, so it was not done. Tell the user it wasn't done; don't retry." };
				if (!state.value.allow) return { block: "The user declined this. It was not done; don't retry." };
				if (plan !== undefined && plan.stamp !== askedStamp) return { block: "The data changed while this waited, so it was not done. Ask the user before trying again." };
				if (askedShell !== undefined && shellStatus().revision !== askedShell) return { block: "The local shell was turned off or set up again while this waited, so it was not run." };
				if (askedRev !== undefined && sshHub.host(args.host)?.rev !== askedRev) return { block: "The host's settings changed while this waited, so it was not sent. Ask the user before trying again." };
				return undefined;
			},
		}),
	],
});
