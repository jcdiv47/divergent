// What tools, tasks and hooks reach of the app: one object the App fills in at open.

import type { Context } from "@earendil-works/chord/context";
import type { Harness } from "@earendil-works/pi-durable";
import type { ModelSetup } from "./models.ts";
import type { Away, Prefs, RoleState } from "./state.ts";
import type { Vault } from "./vault.ts";
import type { Said } from "./said.ts";

export type Card =
	| { type: "weather"; place: Said; source: string; sourceUrl: string; localTime: string; current?: { temp: number; code: number; label: string; wind?: number; feels?: number }; days: { date: string; min: number; max: number; code: number; label: string; rain?: number }[] }
	| { type: "task"; taskId: string }
	/** A playback action that was done, with what is known of the track. */
	| { type: "music"; action: string; title?: string; artist?: string; device: string }
	/** What a search of a device's photos was for, which that device can do again and show. */
	| { type: "photos"; count: number; device: string; deviceId: string; ask: { query: string } }
	| { type: "routine-created"; routineId: string; name: string; schedule: Said; draft: boolean; /** The devices' data it reads. */ needs?: string[] }
	| { type: "reminder"; routineId: string; text: string; at: number }
	| { type: "routine-result"; routineId: string; name: string; text: string; at: number }
	| { type: "decision"; decisionId: string }
	| { type: "approval"; approvalId: string }
	| { type: "persona-suggested"; proposalId: string; text: string }
	| { type: "vault-conflict"; path: string; copy: string }
	| { type: "kit-applied"; name: Said; set: Said[]; waiting: Said[] }
	| { type: "notice"; title: Said; text: Said; tone?: "warning" | "danger" | "neutral" }
	| { type: "memory"; text: string; kind: "fact" | "persona" }
	| { type: "handoff"; handoffId: string; direction: "asked" | "reply" };

export interface AppEnv {
	readonly harness: Harness;
	readonly models: ModelSetup;
	readonly vault: Vault;
	readonly context: Context;
	prefs(): Prefs;
	/** The conversation's role record (orchestrator when none). */
	role(conversationId: number): Promise<RoleState>;
	/** The Thread conversation of a bot. */
	threadOf(botId: string): number;
	/** Appends a card to a bot's Thread; `requestId` keeps a retry from posting twice. */
	postCard(botId: string, card: Card, requestId: string): Promise<void>;
	/** Writes pending vault entries and refreshes what the UI shows. */
	afterCommit(): void;
	/** Writes pending vault entries now, so what follows reads them from the files. */
	materialize(): Promise<void>;
	/** How a queued dataset change went, once `materialize` resolved. */
	datasetOutcome(id: string): Promise<{ status: "written" | "waiting" } | { status: "failed"; reason: string }>;
	/** Something the UI shows changed; send fresh views soon. */
	changed(): void;
	/** Asks the device to post a local notification, when no window shows the Thread. */
	notify(botId: string, title: Said, body: Said, kind: "answer" | "approval" | "decision" | "reminder" | "routine", id?: string): void;
	/** (Re)arms a routine's sleeping task after its record changed. */
	rearmRoutine(routineId: string): Promise<void>;
	/** Whether a bot's Thread has a run now (busy bots refuse handoffs). */
	isBusy(botId: string): boolean;
	/** Saves (or, without an entry, drops) an approval that waits on the user, so it survives a restart. */
	keepApproval(id: string, entry: import("./approvals.ts").PendingApproval | undefined): void;
	/** Aborts a task by its Durable ID (stop_task, routine changes). */
	abortTask(taskId: number): Promise<void>;
	/** Searches the part of a bot's Thread compaction moved out of context (memory.md "Context assembly"). */
	recallSearch(botId: string, query: string, limit: number): Promise<{ id: string; date: string; who: string; text: string }[]>;
	/** One archived message of a bot's Thread in full, with its neighbours, as text. */
	recallZoom(botId: string, id: string): Promise<string | undefined>;
	/** The mandate away mode runs under now, if it does (trust.md "Away mode"). Time and spending end it here. */
	away(): Promise<Away | undefined>;
	/** Something a routine did under the mandate, or that nobody answered in time, for the return brief. */
	awayDid(title: Said, how: "done" | "expired"): Promise<void>;
	/** A device's read answered from what one shared ahead of time, when none is there (shared.ts). */
	sharedAhead(tool: string, args: Record<string, unknown>): { device: string; deviceId: string; at: number; result: Record<string, unknown> } | undefined;
	/** Whether the user's daily limit for routines is reached; says so in the bot's Thread, once a day. */
	dayIsSpent(botId: string): Promise<boolean>;
	/** What a conversation's own model calls cost, in dollars. */
	costOf(conversationId: number): Promise<number>;
	/** The month it is where the user is, as `2026-12`. */
	month(): string;
	log(message: string): void;
}

let current: AppEnv | undefined;

export function setEnv(env: AppEnv): void {
	current = env;
}

export function env(): AppEnv {
	if (current === undefined) throw new Error("The agent is not open");
	return current;
}
