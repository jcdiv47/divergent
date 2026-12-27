// The app's own runtime state, stored as Durable documents beside the Thread so every change is one atomic commit
// with the run that made it (docs/ARCHITECTURE.md, constraint 5). Knowledge lives in the vault, not here.

import { defineDoc } from "@earendil-works/pi-durable";
import { type Said } from "./said.ts";

const never = () => false;

export type Tier = "fast" | "smart" | "cheap" | "classifier";
export type ModelRef = { provider: string; modelId: string };
export type Origin = "user" | "worker" | "routine" | "event" | "bot";
export type Policy = "allow" | "ask" | "review";

/** How a bot is drawn: the names of a color and, in place of its initial, a symbol the UI knows (docs/DESIGN.md "Bot
 * avatars"). */
export type BotLook = { color: string; symbol?: string };

export type BotRecord = {
	id: string;
	name: string;
	/** A one-line "how other bots see me", used to choose whom to ask. */
	description: string;
	/** What the user wrote on its page, **Persona**: how it speaks, and the standing rules it follows. */
	persona: string;
	/** Absent until one is chosen: the UI then draws one from its ID. */
	look?: BotLook;
	conversationId: number;
	createdAt: number;
	/** Its vault folder, found by the stable ID in its `Bot.md`; never reused by another bot. */
	folder?: string;
	/** Ask and Answer Other Bots: needed on both sides of a handoff (bots.md "Bot-to-bot"). */
	handoffs?: boolean;
	/** Only in a store from before every bot had the same tools: the groups turned on or off for this one. */
	access?: Record<string, boolean>;
	[key: string]: any;
};

export type Prefs = {
	bots: BotRecord[];
	/** The primary bot (bots.md "The primary bot"). Absent only in a store from before there was one. */
	primary?: string;
	/** The provider chosen on the welcome screen; tiers default to its models. */
	primaryProvider?: string;
	/** Saved tier choices; a saved choice always wins over the default. */
	tiers: Partial<Record<Tier, ModelRef>>;
	/** The Tasks provider chosen on this device; its account is signed in to here. */
	tasksProvider?: "apple-reminders" | "google-tasks" | "caldav";
	/** Non-reminder routines pause after this many days without a message. */
	inactivityDays: number;
	/** Write policy per device tool group. */
	toolPolicies: Record<string, Policy>;
	/** Device tool groups turned off (`false`) or on; one that isn't here is on. */
	toolGroups: Record<string, boolean>;
	/** The tools each of the user's devices named when it last said hello, by device. */
	served?: Record<string, string[]>;
	/** The time zone of the device the user used last, once one has said its own. */
	zone?: string;
	/** What each device shares ahead of time, by device (shared.ts). */
	sharing?: Record<string, string[]>;
	/** Names of the devices that share, for when they aren't there. */
	deviceNames?: Record<string, string>;
	/** Grants made with "Always Allow This for …": tool names, per bot. */
	grants: { botId: string; tool: string; createdAt: number }[];
	/** The last time the user wrote, per bot (the Inactivity pause). */
	lastUserMessageAt: Record<string, number>;
	dailyCapUsd?: number;
	[key: string]: any;
};

export const PrefsDoc = defineDoc<Prefs>({
	kind: "app.prefs",
	version: 1,
	scope: "session",
	initial: () => ({
		bots: [],
		tiers: {},
		inactivityDays: 7,
		toolPolicies: {},
		toolGroups: { weather: true, location: true, maps: true },
		grants: [],
		lastUserMessageAt: {},
	}),
	checkpointWhen: never,
});

/** The last entry of each bot's Thread that came to the user and that they have seen, by bot: a later one is unread. */
export type SeenState = { seen: Record<string, number>; [key: string]: any };

export const SeenDoc = defineDoc<SeenState>({
	kind: "app.seen",
	version: 1,
	scope: "session",
	initial: () => ({ seen: {} }),
	checkpointWhen: never,
});

export type TaskStatus = "queued" | "running" | "needs_decision" | "blocked" | "done" | "failed" | "stopped";
export type Report = {
	status: "done" | "blocked" | "needs_decision" | "failed";
	summary: string;
	result?: any;
	artifacts?: string[];
	at: number;
};
export type TaskRecord = {
	id: string;
	botId: string;
	role: string;
	title: string;
	brief: string;
	resultSchema?: any;
	origin: Origin;
	status: TaskStatus;
	tier: Tier;
	conversationId?: number;
	anchorTaskId?: number;
	/** The worker's current round; a steer starts the next. */
	round: number;
	reports: Report[];
	createdAt: number;
	updatedAt: number;
	/** Set while an `await` tool call waits on this task, so the report goes to it instead of a follow-up. */
	awaited?: boolean;
	/** Reports already delivered to the Thread, by round. */
	delivered: number[];
	latestStep?: string;
	tainted?: boolean;
	/** What the user themselves wrote in the run that delegated it, for `review` (trust.md "Policy matrix"). */
	asked?: string;
	costUsd?: number;
};

export type TasksState = { next: number; tasks: Record<string, TaskRecord>; [key: string]: any };

export const TasksDoc = defineDoc<TasksState>({
	kind: "app.tasks",
	version: 1,
	scope: "session",
	initial: () => ({ next: 1, tasks: {} }),
	checkpointWhen: never,
});

/** What a conversation is for: its role, bot, origin and task. Read by sections, tools and the gate. */
export type RoleState = {
	role: string;
	botId: string;
	origin: Origin;
	taskId?: string;
	routineId?: string;
	/** An operator's or coder's SSH host, by alias: its SSH tools work only there (absent: a coder works locally). */
	host?: string;
	/** The device the user's latest message came from: its tools are asked first. */
	device?: string;
	/** Set once web or other untrusted content entered this conversation (trust.md "Web taint"). */
	tainted?: boolean;
	[key: string]: any;
};

export const RoleDoc = defineDoc<RoleState>({
	kind: "app.role",
	version: 1,
	scope: "conversation",
	history: "latest",
	fork: "initial",
	initial: () => ({ role: "orchestrator", botId: "jarvis", origin: "user" }),
	checkpointWhen: never,
});

export type Trigger =
	| { kind: "at"; at: string }
	| { kind: "every"; every: string; at?: string; days?: number[] }
	| { kind: "cron"; time: string; days?: number[] }
	/** A signed webhook to `/hooks/<space>/<source>` whose top-level fields equal `filter`'s text values. */
	| { kind: "event"; source: string; filter?: Record<string, string> };

export type RoutineRecord = {
	id: string;
	botId: string;
	name: string;
	trigger: Trigger;
	tz: string;
	/** `notify` posts the text with no model; `run` has a routine worker follow the instruction. */
	action: { kind: "notify"; text: string } | { kind: "run"; instruction: string; tier?: Tier };
	/** A question about what it found, or the event: it acts only on a yes (judge.ts). */
	screen?: string;
	/** A script that decides whether it acts at all, and on what (checks.ts). */
	check?: string;
	delivery: "direct" | "assistant" | "silent";
	status: "enabled" | "paused" | "draft" | "done";
	createdBy: Origin;
	createdAt: number;
	nextAt?: number;
	lastAt?: number;
	lastOutcome?: Said;
	runs: number;
	sleeperTaskId?: number;
	costUsd?: number;
	/** What its runs may cost in a month, in dollars; `ROUTINE_CAP` when the user chose nothing. */
	capUsd?: number;
	/** What they cost in the month of its last run (`2026-12`). `reached`: that paused it. */
	month?: { key: string; usd: number; reached?: true };
	/** An event routine's one queued event: later ones coalesce into it until it starts. */
	pendingEvent?: RoutineEvent;
	/** Counts queued events; the sleeper waits on the next one's signal. */
	eventSeq?: number;
};

/** What each routine's check keeps with `store()`, by routine. */
export const CheckStoreDoc = defineDoc<{ values: Record<string, Record<string, any>>; [key: string]: any }>({
	kind: "app.routine-checks",
	version: 1,
	scope: "session",
	initial: () => ({ values: {} }),
	checkpointWhen: never,
});

/** Whether it is a plain reminder: its time alone decides, so a phone can show it by itself. */
export const isReminder = (r: RoutineRecord): boolean => r.action.kind === "notify" && r.check === undefined && r.screen === undefined;

/** The monthly limit of a routine nobody chose one for (runtime.md "Cost controls"). */
export const ROUTINE_CAP = 5;

/** Whether its runs have used up this month's limit. */
export const overCap = (r: RoutineRecord, month: string): boolean => r.month?.key === month && r.month.usd >= (r.capUsd ?? ROUTINE_CAP);

/** The meter behind the user's own limits: what everything had cost when the day and the month began. */
export type Spend = { dailyUsd?: number; day?: { key: string; from: number; told?: true }; month?: { key: string; from: number } };
export const SpendDoc = defineDoc<Spend & { [key: string]: any }>({
	kind: "app.spend",
	version: 1,
	scope: "session",
	initial: () => ({}),
	checkpointWhen: never,
});

/** Away mode (trust.md "Away mode"): the mandate, verbatim, and what happened under it. `ended`: it has no authority any
 * more, and waits to be told about when the user is back. */
export type Away = {
	text: string;
	from: number;
	until: number;
	/** What may be spent meanwhile, and what had been when it began, in dollars. */
	capUsd?: number;
	spentUsd: number;
	ended?: "time" | "cap";
	acts: { title: Said; how: "done" | "expired"; at: number }[];
};
export const AwayDoc = defineDoc<{ current?: Away; [key: string]: any }>({
	kind: "app.away",
	version: 1,
	scope: "session",
	initial: () => ({}),
	checkpointWhen: never,
});

export type RoutineEvent = { source: string; id: string; payload: Record<string, unknown>; at: number };

/** Recent webhook deliveries (the 512 newest survive restarts), so a redelivery never fires a routine twice. */
export type DeliveriesState = { deliveries: { key: string; hash: string; routines: string[]; at: number }[]; [key: string]: any };
export const DeliveriesDoc = defineDoc<DeliveriesState>({
	kind: "app.webhook-deliveries",
	version: 1,
	scope: "session",
	initial: () => ({ deliveries: [] }),
	checkpointWhen: never,
});

export type RoutinesState = { next: number; routines: Record<string, RoutineRecord>; [key: string]: any };

export const RoutinesDoc = defineDoc<RoutinesState>({
	kind: "app.routines",
	version: 1,
	scope: "session",
	initial: () => ({ next: 1, routines: {} }),
	checkpointWhen: never,
});

export type ArtifactRecord = {
	id: string;
	botId: string;
	title: string;
	icon?: string;
	blueprint?: string;
	status: "active" | "archived";
	pin?: { order: number; size: "small" | "medium" | "large" };
	schema: any;
	data: any;
	logic?: string;
	views: { card: any; page?: any; widget?: any; components?: Record<string, any> };
	/** An HTML page, shown in place of `views.page` (artifacts.md "HTML pages"). */
	html?: string;
	tainted?: boolean;
	rev: number;
	/** The revision that last changed the definition, so the UI knows when to read the page again. */
	definedAt?: number;
	createdAt: number;
	updatedAt: number;
	createdBy: Origin;
};

export type ArtifactsState = { next: number; artifacts: Record<string, ArtifactRecord>; [key: string]: any };

export const ArtifactsDoc = defineDoc<ArtifactsState>({
	kind: "app.artifacts",
	version: 1,
	scope: "session",
	initial: () => ({ next: 1, artifacts: {} }),
	checkpointWhen: never,
});

/** Request IDs the agent already answered, so a retried UI request never doubles (constraint 4). */
export type ReceiptsState = { ids: string[]; [key: string]: any };
export const ReceiptsDoc = defineDoc<ReceiptsState>({
	kind: "app.receipts",
	version: 1,
	scope: "session",
	initial: () => ({ ids: [] }),
	checkpointWhen: never,
});

/** A handoff between two of the user's bots (bots.md "Bot-to-bot"): the asker's run sleeps until the asked bot's
 * submission settles and reads only its answer. */
export type HandoffRecord = {
	id: string;
	from: string;
	to: string;
	request: string;
	expectedOutput?: string;
	acceptance?: string;
	status: "waiting" | "answered" | "unanswered";
	answer?: string;
	at: number;
	answeredAt?: number;
	[key: string]: any;
};

/** Handoffs, and the hop count since the user last wrote (at most 8). */
export type HandoffsState = { next: number; hops: number; handoffs: Record<string, HandoffRecord>; [key: string]: any };

export const HandoffsDoc = defineDoc<HandoffsState>({
	kind: "app.handoffs",
	version: 1,
	scope: "session",
	initial: () => ({ next: 1, hops: 0, handoffs: {} }),
	checkpointWhen: never,
});

/** A record as a stored document takes it: strict JSON. A field with no value is left out, since the store refuses a
 * record that holds `undefined`. */
export const stored = <T>(record: T): T => JSON.parse(JSON.stringify(record)) as T;
