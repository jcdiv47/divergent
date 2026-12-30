// The agent on this device: one Harness over the runtime store, the bots' Threads, and the client protocol the UI
// speaks in process (docs/architecture/host.md "Client protocol").

import { BACKGROUND_CONTEXT } from "@earendil-works/chord/context";
import type { WatchHandle } from "@earendil-works/chord/watch";
import {
	type Conversation,
	createRegistry,
	defineExtension,
	GenerationTask,
	Harness,
	hook,
	type LiveState,
	section,
	UsageDoc,
	type Wake,
} from "@earendil-works/pi-durable";
import { SqliteStorage } from "@earendil-works/pi-durable/storage/sqlite";
import { createCodemodeExtension } from "@earendil-works/pi-durable/codemode";
import { createToolSearchExtension } from "@earendil-works/pi-durable/tool-search";
import { programEvent } from "../host/process.ts";
import type { CodemodeSandboxBase } from "@earendil-works/pi-codemode/portable";
import { CHECK_MODEL } from "./checks.ts";
import { MOST_SHARED, SHAREABLE, type Shareable, Shared } from "./shared.ts";
import { codemodeSandbox, sandboxEvent } from "../host/sandboxes.ts";
import { native } from "../host/native.ts";
import { localZone, setLocalZone, zoneOffset } from "../host/zone.ts";
import { openHostSqliteDatabase } from "../host/sqlite.ts";
import { ApprovalGate, ApprovalSignal, ApprovalsDoc, type ApprovalsState, answeredApprovals, type PendingApproval, pendingApprovals } from "./approvals.ts";
import { citedFrom, readCitations } from "./citations.ts";
import { actionNames, ArtifactViews, logicContext } from "./artifacts.ts";
import { applyWrite, datasetIndex, type DatasetWrite, listDatasets, transient } from "./datasets.ts";
import { type AppEnv, type Card, setEnv } from "./env.ts";
import { addRule, checkedPersona, foldDirections } from "./persona.ts";
import { MODEL_PROVIDERS, ModelSetup, SERVICE_KEYS } from "./models.ts";
import { BLUEPRINTS, HTML_PAGES, personaText, ROLE_PROMPTS, workerPersona } from "./prompts.ts";
import { describeTrigger, matchesEvent, nextDue, parseTrigger } from "./schedule.ts";
import {
	ArtifactsDoc,
	type ArtifactsState,
	DeliveriesDoc,
	type BotLook,
	type BotRecord,
	HandoffsDoc,
	type HandoffsState,
	type ModelRef,
	type Prefs,
	type Policy,
	PrefsDoc,
	ReceiptsDoc,
	RoleDoc,
	type RoleState,
	type RoutineRecord,
	type Away, AwayDoc, CheckStoreDoc, isReminder, overCap, ROUTINE_CAP, type Spend, SpendDoc, RoutinesDoc,
	type RoutinesState,
	SeenDoc,
	type SeenState,
	type Tier,
	TasksDoc,
	type TasksState,
} from "./state.ts";
import { MCP_LIMITS, McpDoc, mcpHub, type McpServer, type McpState } from "./mcp.ts";
import { applies, type Kit, type KitContext, planKit, summary } from "./kits.ts";
import { DEVICE_GROUPS, groupOn } from "./device.ts";
import { SshDoc, sshHub, sshResult, type SshState } from "./ssh.ts";
import { shellResult, shellHere, shellStatus } from "./shell.ts";
import { setWebhooks, ALL_TOOLS, answeredDecisions, DecisionSignal, ORCHESTRATOR_OFFERED, pendingDecisions, ROLES, runAction, toolsFor } from "./tools.ts";
import { serves, type SharedConnection } from "./connections.ts";
import { addUsage, applyFlush, compacted, compactionHooks, FACTS_BUDGET, type Flush, MemoryDoc, type MemoryState, OPEN_LIMIT } from "./memory.ts";
import { Recall, RECALL_LIMIT, recallDoc, type RecallDoc, type RecallEntry } from "./recall.ts";
import { type Attached, attachedInput, PART_CHARS, Uploads } from "./attachments.ts";
import { FILE_LIMIT, LibraryDoc, type LibraryLink, type LibraryState, linksSaid, STAR_LIMIT, starrable } from "./library.ts";
import { StowTask } from "./stow.ts";
import { hash, OutboxDoc, type OutboxEntry, parseFacts, serializeFacts, shortId, Vault, VAULT_FOLDERS } from "./vault.ts";
import { plainText } from "./plain.ts";
import { buildThread, failureText, type Item, lastSaid, type LastSaid, ThreadBuilder } from "./view.ts";
import { EventSignal, RoutineTask, WorkerTask } from "./workers.ts";
import { DiscussionTask, PAGE, POST_LIMIT, type RoomLog, RoomLogDoc, type RoomMessage, ROOM_MAX, ROOM_MIN, RoomsDoc, type RoomsState, route } from "./rooms.ts";
import { english, Refusal, refuse, said, saidOf, type Said } from "./said.ts";

const context = BACKGROUND_CONTEXT;

/** Whether a request is new, noted in the commit that carries it out: one sent again after its answer was lost is done
 * once. */
async function once(tx: import("@earendil-works/pi-durable").Tx, requestId: string | undefined): Promise<boolean> {
	if (requestId === undefined) return true;
	const doc = await tx.doc(ReceiptsDoc);
	if (doc.ids.includes(requestId)) return false;
	doc.ids.push(requestId);
	if (doc.ids.length > 500) doc.ids.splice(0, doc.ids.length - 500);
	return true;
}
/** The bot a new device starts with; from then on it is a bot like any other. */
const FIRST_BOT = { id: "jarvis", name: "Jarvis", description: "Your assistant", folder: "Jarvis" };

type ClientMessage = { type: string; requestId?: string; [key: string]: unknown };

type ThreadValue = { entries: unknown[]; docs: Record<string, unknown>; before?: unknown };

/** One bot's Thread as the app follows it: the conversation, its watch, and what was last sent to the UI. */
type BotThread = {
	conversation: Conversation;
	watch?: WatchHandle<unknown>;
	value?: ThreadValue;
	readonly builder: ThreadBuilder;
	/** What the clients last got: the rows, as built and as JSON, and the live part. */
	sentItems?: Item[];
	lastItemsJson: string;
	lastLiveJson: string;
	dirty: boolean;
	busy: boolean;
	runStartedAt?: number;
	/** The last thing said in it, and the entry of the last one that came to the user. */
	last?: LastSaid;
	arrived: number;
};

function emit(message: Record<string, unknown>): void {
	native.emit(JSON.stringify(message));
}

/** The device a message came from; its connection says so, not the message. */
const deviceOf = (m: ClientMessage) => (typeof m.client === "string" && m.client.startsWith("device:") ? m.client.slice("device:".length) : undefined);

/** What a ledger adds up to, in dollars. */
function dollars(usage: { models: Record<string, unknown>; tools: Record<string, unknown> }): number {
	return [...Object.values(usage.models), ...Object.values(usage.tools)].reduce<number>((sum, one) => sum + ((one as { cost?: { total?: number } }).cost?.total ?? 0), 0);
}

const BLUEPRINT_VIEWS = BLUEPRINTS.map((b) => ({ name: b.name, description: b.description, title: b.definition.title, icon: b.definition.icon }));

function localIso(now: number): string {
	const tz = localZone();
	const offset = zoneOffset(tz, now);
	const local = new Date(now + offset * 60_000).toISOString().slice(0, 19);
	const sign = offset >= 0 ? "+" : "-";
	const abs = Math.abs(offset);
	return `${local}${sign}${String(Math.floor(abs / 60)).padStart(2, "0")}:${String(abs % 60).padStart(2, "0")}`;
}

/** A bot's folder name in the vault: its name without the characters file systems refuse. */
function folderName(name: string): string {
	return name.replace(/[\\/:*?"<>|]/g, " ").replace(/\s+/g, " ").trim();
}

/** The look a client chose for a bot: only names, which the UI matches against the colors and symbols it draws. */
function botLook(value: unknown): BotLook | undefined {
	const { color, symbol } = (value ?? {}) as { color?: unknown; symbol?: unknown };
	const isName = (x: unknown): x is string => typeof x === "string" && /^[a-z][a-z0-9-]{0,31}$/.test(x);
	if (!isName(color)) return undefined;
	return isName(symbol) ? { color, symbol } : { color };
}

/** The most messages one search of a Thread gives. As many as this may mean there are more, before the last of them. */
const SEARCH_LIMIT = 30;

export class App implements AppEnv {
	harness!: Harness;
	readonly models = new ModelSetup();
	readonly vault: Vault;
	readonly context = context;
	private prefsCache: Prefs = PrefsDoc.definition.initial() as Prefs;
	private tasks: TasksState = { next: 1, tasks: {} };
	private routines: RoutinesState = { next: 1, routines: {} };
	private artifacts: ArtifactsState = { next: 1, artifacts: {} };
	private readonly artifactViews = new ArtifactViews();
	private handoffs: HandoffsState = { next: 1, hops: 0, handoffs: {} };
	private rooms: RoomsState = { next: 1, rooms: {} };
	private memory: MemoryState = MemoryDoc.definition.initial() as MemoryState;
	private rootId = 0;
	private threads = new Map<string, BotThread>();
	/** What each client has on screen: `on`, a Thread or the list of bots, and the bot whose Thread it is. `app` is the
	 * app's own windows; a paired device has its client address (devices.md "Using a hub's bots"). */
	/** Where webhooks arrive, and whether they are on; null when they aren't available. */
	private webhooks: { port: number; space: string; on: boolean } | null = null;
	private awayNow: Away | undefined;
	private spend: Spend = {};
	private cost = { today: 0, month: 0 };
	/** Runs the scripts; a test's own in its place. */
	sandbox: CodemodeSandboxBase = codemodeSandbox;
	private readonly attending = new Map<string, { on: boolean; botId?: string }>();
	/** The time zone each client said it is in, since this process began. */
	private readonly zones = new Map<string, string>();
	private seen: Record<string, number> = {};
	private emitTimer: ReturnType<typeof setTimeout> | undefined;
	private stateDirty = true;
	private wakeTimer: ReturnType<typeof setTimeout> | undefined;
	/** How often a long wait looks at the clock (ms). */
	clockStep = 30_000;
	private status: "starting" | "running" | "needs-key" | "failed" = "starting";
	private failure: string | undefined;
	private hello = false;
	private recall: Recall | undefined;
	/** Each Thread's indexing for recall, so two never run at once. */
	private readonly indexing = new Map<number, Promise<void>>();
	/** When `lastUserMessageAt` was last committed for each bot, so rapid turns avoid rewriting `PrefsDoc`. */
	private readonly lastUserAt = new Map<string, number>();

	constructor() {
		this.vault = new Vault((botId) => this.botFolder(botId));
	}

	private botFolder(botId: string): string {
		const bot = this.prefsCache.bots.find((b) => b.id === botId);
		return bot?.folder ?? (folderName(bot?.name ?? "") || botId);
	}

	private bot(botId: string): BotRecord | undefined {
		return this.prefsCache.bots.find((b) => b.id === botId);
	}

	/** The primary bot, which also has what belongs to the device rather than one bot. */
	private primaryBot(): string {
		const { bots, primary } = this.prefsCache;
		return (bots.find((b) => b.id === primary) ?? bots[0])?.id ?? FIRST_BOT.id;
	}

	isBusy(botId: string): boolean {
		const live = this.threads.get(botId)?.value?.docs["pi.live"] as LiveState | undefined;
		return live?.run !== undefined;
	}

	prefs(): Prefs {
		return this.prefsCache;
	}

	async role(conversationId: number): Promise<RoleState> {
		const role = await this.harness.snapshot(RoleDoc, conversationId as never, context);
		return (role ?? RoleDoc.definition.initial()) as RoleState;
	}

	threadOf(botId: string): number {
		const bot = this.bot(botId) ?? this.bot(this.primaryBot());
		if (bot === undefined) throw new Error("No bot");
		return bot.conversationId;
	}

	/** Cards posted while the agent opens. Posting one starts the harness's waiting runs, so they are held until the files
	 * hold every committed write. */
	private heldCards: Parameters<App["postCard"]>[] | undefined = [];

	async postCard(botId: string, posted: Card & { at?: number }, requestId: string): Promise<void> {
		// When it came, for the Thread: an entry keeps no time of its own.
		const card = { ...posted, at: posted.at ?? Date.now() };
		if (this.heldCards !== undefined) {
			this.heldCards.push([botId, card, requestId]);
			return;
		}
		const conversation = await this.harness.conversation(this.threadOf(botId) as never, context);
		await conversation?.submit({ type: "write", entry: { kind: "app.card", data: card as never }, requestId }, context);
	}

	private notices = 0;

	/** `id`: which it is, when a device may have the same one already. */
	notify(botId: string, title: Said, body: Said, kind: string, id = `${kind}-${botId}-${Date.now()}-${++this.notices}`): void {
		// Every device that isn't looking is told, unless one of them has the Thread on screen.
		if ((this.reads(botId) || this.attending.get("app")?.on) && kind !== "reminder") return;
		emit({ type: "notify", id, botId, title, body: typeof body === "string" ? plainText(body) : body, kind });
	}

	changed(): void {
		this.stateDirty = true;
		this.schedule();
	}

	afterCommit(): void {
		void this.materialize();
		this.changed();
	}

	keepApproval(id: string, entry: PendingApproval | undefined): void {
		void this.harness
			.commit(async (tx) => {
				const doc = (await tx.doc(ApprovalsDoc)) as ApprovalsState;
				if (entry === undefined) delete doc.pending[id];
				else doc.pending[id] = entry;
				for (const [key, value] of Object.entries(doc.pending)) if (value.until < Date.now()) delete doc.pending[key];
			}, context)
			.catch((error) => native.log("warn", `approvals: ${String(error)}`));
	}

	async abortTask(taskId: number): Promise<void> {
		await this.harness.abortTask(taskId as never, context);
	}

	// ---- open ---------------------------------------------------------------

	async open(): Promise<void> {
		setEnv(this);
		const registry = createRegistry();
		registry.install(defineExtension({ name: "divergent.tools", tools: ALL_TOOLS as never, tasks: [WorkerTask, RoutineTask, DiscussionTask, StowTask] as never }));
		(globalThis as { __sandboxEvent?: unknown }).__sandboxEvent = sandboxEvent;
		registry.install(createCodemodeExtension({ sandbox: this.sandbox, models: false }));
		registry.install(createToolSearchExtension());
		(globalThis as { __programEvent?: unknown }).__programEvent = programEvent;
		(globalThis as { __sshResult?: unknown }).__sshResult = sshResult;
		(globalThis as { __shellResult?: unknown }).__shellResult = shellResult;
		(globalThis as { __webhookEvent?: unknown }).__webhookEvent = (handle: number, json: string) => void this.webhookEvent(handle, json);
		registry.install(this.promptExtension());
		registry.install(this.memoryExtension());
		registry.install(ApprovalGate);
		const storage = await SqliteStorage.open(openHostSqliteDatabase("store/runtime.sqlite"), { prefix: "pi_" });
		this.harness = await Harness.open(
			storage,
			{
				models: this.models.models,
				registry,
				onWake: (wake) => this.onWake(wake),
				onReport: ({ error, ...info }) => native.log("warn", `report ${JSON.stringify(info)} ${error instanceof Error ? error.message : String(error)}`),
				settings: {
					toolExecution: "parallel",
					afterFailedRun: "continue",
					retry: { maxRetries: 6 },
				},
				identity: { attribution: { name: "Divergent", url: "https://divergent.dev" } },
			},
			context,
		);
		this.openRecall();
		const prefs = await this.harness.snapshot(PrefsDoc, context);
		if (prefs) this.prefsCache = prefs as Prefs;
		await this.ensureFirstBot();
		await this.loadDocs();
		mcpHub.attach({
			registry,
			platform: JSON.parse(globalThis.__hostBoot).device.platform,
			commit: (change) => this.harness.commit(async (tx) => change((await tx.doc(McpDoc)) as McpState), context),
			changed: () => this.changed(),
			toolsChanged: () => void this.configureBots(),
		});
		sshHub.attach({
			platform: JSON.parse(globalThis.__hostBoot).device.platform,
			commit: (change) => this.harness.commit(async (tx) => change((await tx.doc(SshDoc)) as SshState), context),
			changed: () => this.changed(),
		});
		this.openShared();
		await this.levelBots();
		await this.harness.commit(async (tx) => {
			await foldDirections(tx, this.vault);
			// The coordinates an earlier version kept as the home area.
			const prefs = await tx.doc(PrefsDoc);
			if (prefs.homeArea !== undefined) delete prefs.homeArea;
		}, context);
		this.prefsCache = (await this.harness.snapshot(PrefsDoc, context)) as Prefs;
		setLocalZone(this.prefsCache.zone);
		await this.watch();
		await this.configureBots();
		void mcpHub.refresh();
		this.status = this.models.keyed().length > 0 ? "running" : "needs-key";
		// Runs go on only once the files hold every committed write.
		await this.materialize();
		for (const bot of this.prefsCache.bots) {
			try {
				this.vault.gatherSkills(bot);
			} catch (error) {
				// What couldn't be moved stays where it is until the next start.
				native.log("warn", `skills of ${bot.id}: ${String(error)}`);
			}
		}
		const held = this.heldCards ?? [];
		this.heldCards = undefined;
		for (const card of held) await this.postCard(...card);
		this.harness.resume();
		this.onWake(this.harness.wake());
		await this.rearmAll();
		await this.meter();
		await this.armStow();
		this.changed();
		for (const bot of this.prefsCache.bots) void this.indexRecall(bot.conversationId);
	}

	/** The nightly `stow` pass has a live sleeper, in the user's time zone. */
	private async armStow(): Promise<void> {
		const tz = localZone();
		const id = this.memory.stowTaskId;
		const task = id === undefined ? undefined : await this.harness.getTask(id as never, context);
		if (task !== undefined && task.state.status !== "terminal" && (task.input as { tz?: string }).tz === tz) return;
		if (task !== undefined && task.state.status !== "terminal") await this.harness.abortTask(id as never, context).catch(() => {});
		await this.harness.commit(async (tx) => {
			const created = await tx.createTask(StowTask, { tz }, { ownership: { kind: "conversation" }, conversationId: this.rootId as never, background: true });
			((await tx.doc(MemoryDoc)) as MemoryState).stowTaskId = created as number;
		}, context);
	}

	log(message: string): void {
		native.log("warn", message);
	}

	/** The recall index: its own SQLite file beside the runtime store, derived from the Threads and rebuilt from them
	 * when it is missing or after a restore. Without it, requests simply get no recall. */
	private openRecall(): void {
		try {
			const handle = native.sqliteOpen("store/recall.sqlite");
			this.recall = new Recall({
				exec: (sql) => native.sqliteExec(handle, sql),
				run: (sql, params) => void native.sqliteRun(handle, sql, params),
				all: (sql, params) => native.sqliteAll(handle, sql, params),
			});
			if (JSON.parse(globalThis.__hostBoot).restored === true) this.recall.reset();
		} catch (error) {
			native.log("warn", `recall: ${String(error)}`);
		}
	}

	private shared: Shared | undefined;
	private sharedAt: Record<string, Record<string, number>> = {};
	private openShared(): void {
		try {
			const handle = native.sqliteOpen("store/shared.sqlite");
			this.shared = new Shared({
				exec: (sql) => native.sqliteExec(handle, sql),
				run: (sql, params) => void native.sqliteRun(handle, sql, params),
				all: (sql, params) => native.sqliteAll(handle, sql, params),
			});
			this.tidyShared();
		} catch (error) {
			native.log("warn", `shared data: ${String(error)}`);
		}
	}

	/** Deletes the copies nobody shares any more. */
	private tidyShared(prefs = this.prefsCache): void {
		this.shared?.keepOnly((device, kind) => prefs.sharing?.[device]?.includes(kind) === true && groupOn(prefs, kind));
		this.sharedAt = this.shared?.times() ?? {};
		this.changed();
	}

	sharedAhead(tool: string, args: Record<string, unknown>) {
		const found = this.shared?.answer(tool, args);
		return found && { ...found, device: this.prefsCache.deviceNames?.[found.deviceId] ?? "the user's device" };
	}

	/** Brings a Thread's recall index up to date with its transcript. */
	private indexRecall(conversationId: number): Promise<void> {
		const running = this.indexing.get(conversationId);
		const next = (running ?? Promise.resolve()).then(async () => {
			const recall = this.recall;
			if (!recall) return;
			let conversation: Conversation | undefined;
			for (const t of this.threads.values()) {
				if ((t.conversation.id as number) === conversationId) {
					conversation = t.conversation;
					break;
				}
			}
			conversation ??= await this.harness.conversation(conversationId as never, context);
			if (!conversation) return;
			const from = recall.progress(conversationId).last + 1;
			let cursor: unknown;
			do {
				const page = await conversation.entries({ minEntryId: from as never, order: "ascending" }, 500, cursor as never, context);
				recall.add(conversationId, page.items as unknown as RecallEntry[]);
				cursor = page.next;
			} while (cursor !== undefined);
		}).catch((error) => native.log("warn", `recall index: ${String(error)}`));
		this.indexing.set(conversationId, next);
		void next.finally(() => {
			if (this.indexing.get(conversationId) === next) this.indexing.delete(conversationId);
		});
		return next;
	}

	async recallSearch(botId: string, query: string, limit: number) {
		const conversationId = this.bot(botId)?.conversationId;
		if (conversationId === undefined || this.recall === undefined) return [];
		await this.indexRecall(conversationId);
		return this.recall.search(conversationId, query, limit).map((h) => ({ id: h.id, date: localIso(h.at).slice(0, 10), who: h.who, text: h.text }));
	}

	/** The links said in a bot's Thread, from the same index, which holds every message of it. */
	private async links(botId: string): Promise<LibraryLink[]> {
		const conversationId = this.bot(botId)?.conversationId;
		if (conversationId === undefined || this.recall === undefined) throw refuse("error.linksUnavailable");
		await this.indexRecall(conversationId);
		return linksSaid(this.recall.holding(conversationId, "://", 4000));
	}

	/** Whether the model that answers in a Thread takes photos. */
	private seesImages(keyed = this.models.keyed()): boolean {
		return this.models.acceptsImages(this.models.resolve(this.prefsCache, "fast", keyed));
	}

	/** A photo or a document for the screen, in parts a line of the tunnel holds; or a photo's small picture. */
	private async assetPart(botId: string, id: string, part: number, thumb: boolean) {
		let read = this.lastRead;
		if (thumb || part === 0 || read?.key !== `${botId}/${id}`) {
			const asset = this.vault.asset(botId, id);
			if (asset === undefined) throw refuse("error.fileGone");
			if (thumb) return { data: asset.kind === "photo" ? await this.vault.assetThumb(asset, 120) : null };
			if (asset.kind === "document") return { name: asset.name, kind: asset.kind, type: asset.type, parts: 1, text: asset.text.slice(0, PART_CHARS) };
			// One put in the folder by hand may be any size.
			const data = asset.size <= 8 * 1024 * 1024 ? this.vault.assetData(asset) : null;
			if (data === null) throw refuse("error.fileGone");
			read = this.lastRead = { key: `${botId}/${id}`, name: asset.name, type: asset.type, data };
		}
		const parts = Math.ceil(read.data.length / PART_CHARS);
		if (!Number.isInteger(part) || part < 0 || part >= parts) throw refuse("error.fileGone");
		const data = read.data.slice(part * PART_CHARS, (part + 1) * PART_CHARS);
		if (part === parts - 1) this.lastRead = undefined;
		return { name: read.name, kind: "photo", type: read.type, parts, data };
	}
	private readonly uploads = new Uploads();
	/** The photo being sent to a screen in parts. */
	private lastRead: { key: string; name: string; type: string; data: string } | undefined;

	async recallZoom(botId: string, id: string): Promise<string | undefined> {
		const conversationId = this.bot(botId)?.conversationId;
		if (conversationId === undefined || this.recall === undefined) return undefined;
		await this.indexRecall(conversationId);
		const found = this.recall.zoom(conversationId, id);
		if (found === undefined) return undefined;
		const line = (d: { entry: number; who: string; at: number; text: string }) => `r${d.entry} · ${localIso(d.at).slice(0, 16).replace("T", " ")} · ${d.who}:\n${d.text}`;
		return [found.before && `(before)\n${line(found.before)}`, line(found.doc), found.after && `(after)\n${line(found.after)}`].filter(Boolean).join("\n\n");
	}

	/** Stops the timers with the harness: either one firing later would use a closed session. */
	async close(): Promise<void> {
		this.hello = false; // Nothing schedules a view from here on.
		clearTimeout(this.emitTimer);
		clearTimeout(this.wakeTimer);
		await this.harness.close(context);
	}

	private onWake(wake: Wake): void {
		this.wakeAt(wake.at);
		emit({ type: "wake", at: wake.at ?? null, active: wake.active });
	}

	/** Goes on with what sleeps until `at`. A timer stands still while the device sleeps, so one set for the morning would
	 * come as much later as the device slept: a long wait looks at the clock in between. */
	private wakeAt(at: number | undefined): void {
		clearTimeout(this.wakeTimer);
		if (at === undefined) return;
		const left = Math.max(0, at - Date.now()) + 50;
		this.wakeTimer = setTimeout(() => (at <= Date.now() ? this.harness.resume() : this.wakeAt(at)), Math.min(left, this.clockStep));
	}

	/** Whether a bot answers, or a task or a routine runs or is due. A bot that waits for you isn't working. */
	private working(): boolean {
		const asking = new Set([...pendingApprovals.values(), ...pendingDecisions.values()].map((p) => p.botId));
		const now = Date.now();
		const works = (botId: string) =>
			this.isBusy(botId) ||
			Object.values(this.tasks.tasks).some((t) => t.botId === botId && (t.status === "running" || t.status === "queued")) ||
			Object.values(this.routines.routines).some((r) => r.botId === botId && r.status === "enabled" && r.trigger.kind !== "event" && r.nextAt !== undefined && r.nextAt <= now);
		return this.prefsCache.bots.some((b) => !asking.has(b.id) && works(b.id));
	}

	/** When the next routine is due that needs the agent. The system shows reminders by itself (host.md "Reminders"). */
	private nextRun(): number | null {
		const due = Object.values(this.routines.routines).flatMap((r) => (r.status === "enabled" && !isReminder(r as never) && r.trigger.kind !== "event" && r.nextAt !== undefined ? [r.nextAt] : []));
		return due.length > 0 ? Math.min(...due) : null;
	}

	/** A background refresh (host.md "In the background"): runs what came due, and answers once nothing works any more. A
	 * bot takes up what a task or routine hands it a moment later, so nothing has to work for a second. */
	private async catchUp(): Promise<{ next: number | null }> {
		this.harness.resume();
		for (let quiet = 0; quiet < 5; ) {
			await new Promise((resolve) => setTimeout(resolve, 200));
			quiet = this.working() ? 0 : quiet + 1;
		}
		return { next: this.nextRun() };
	}

	private async ensureFirstBot(): Promise<void> {
		const root = await this.harness.root(context);
		this.rootId = root.id as number;
		if (this.prefsCache.bots.length === 0) {
			await this.harness.commit(async (tx) => {
				const prefs = await tx.doc(PrefsDoc);
				prefs.bots.push({ ...FIRST_BOT, persona: "", conversationId: root.id as number, createdAt: Date.now() });
				prefs.primary = FIRST_BOT.id;
				Object.assign(await tx.doc(RoleDoc, root.id), { role: "orchestrator", botId: FIRST_BOT.id, origin: "user" });
			}, context);
			this.prefsCache = (await this.harness.snapshot(PrefsDoc, context)) as Prefs;
		}
		for (const bot of this.prefsCache.bots) this.vault.ensureBot(bot.id, bot.name);
	}

	/** A store from before every bot had the same tools: the first bot is the primary one, as it was in all but name. A
	 * server or host that some bot had turned off stays with the ones that had it on, so no bot gains one unasked. */
	private async levelBots(): Promise<void> {
		if (this.prefsCache.primary !== undefined) return;
		const amap = mcpHub.servers().find((s) => s.builtin === "amap");
		await this.harness.commit(async (tx) => {
			const prefs = await tx.doc(PrefsDoc);
			prefs.primary = prefs.bots[0]!.id;
			// Then, the first bot's tools were on unless turned off, and another's off unless turned on.
			const had = (group: string) => prefs.bots.filter((b) => b.access?.[group] ?? b.id === FIRST_BOT.id).map((b) => b.id);
			const all = prefs.bots.length;
			const mcp = (await tx.doc(McpDoc)) as McpState;
			if (amap && had("mcp:amap").length < all && !mcp.servers.some((s) => s.id === amap.id)) mcp.servers.unshift({ ...amap });
			for (const server of mcp.servers) if (had(`mcp:${server.id}`).length < all) server.bots = had(`mcp:${server.id}`);
			for (const host of ((await tx.doc(SshDoc)) as SshState).hosts) if (had(`ssh:${host.id}`).length < all) host.bots = had(`ssh:${host.id}`);
			for (const bot of prefs.bots) delete bot.access;
		}, context);
		this.prefsCache = (await this.harness.snapshot(PrefsDoc, context)) as Prefs;
		mcpHub.state = ((await this.harness.snapshot(McpDoc, context)) as McpState | undefined) ?? mcpHub.state;
		sshHub.state = ((await this.harness.snapshot(SshDoc, context)) as SshState | undefined) ?? sshHub.state;
	}

	private async loadDocs(): Promise<void> {
		// Watches attach only to documents that exist, so every one is created at open.
		await this.harness.commit(async (tx) => {
			await tx.doc(TasksDoc);
			await tx.doc(RoutinesDoc);
			// Earlier versions of the app kept each artifact's old ones.
			for (const artifact of Object.values((await tx.doc(ArtifactsDoc)).artifacts)) delete (artifact as { history?: unknown }).history;
			await tx.doc(OutboxDoc);
			await tx.doc(ReceiptsDoc);
			await tx.doc(HandoffsDoc);
			await tx.doc(McpDoc);
			await tx.doc(SshDoc);
			await tx.doc(DeliveriesDoc);
			await tx.doc(ApprovalsDoc);
			await tx.doc(MemoryDoc);
			await tx.doc(AwayDoc);
			await tx.doc(SpendDoc);
			await tx.doc(CheckStoreDoc);
			await tx.doc(SeenDoc);
			await tx.doc(LibraryDoc);
			await tx.doc(RoomsDoc, this.rootId as never);
		}, context);
		// Approvals still waiting when the app last stopped: their calls stay parked until answered.
		const saved = (await this.harness.snapshot(ApprovalsDoc, context)) as ApprovalsState | undefined;
		for (const entry of Object.values(saved?.pending ?? {})) if (entry.until > Date.now()) pendingApprovals.set(entry.id, entry);
		if (JSON.parse(globalThis.__hostBoot).restored === true) await this.resetAfterRestore();
		mcpHub.state = ((await this.harness.snapshot(McpDoc, context)) as McpState | undefined) ?? mcpHub.state;
		sshHub.state = ((await this.harness.snapshot(SshDoc, context)) as SshState | undefined) ?? sshHub.state;
		this.tasks = ((await this.harness.snapshot(TasksDoc, context)) as TasksState | undefined) ?? this.tasks;
		this.routines = ((await this.harness.snapshot(RoutinesDoc, context)) as RoutinesState | undefined) ?? this.routines;
		this.artifacts = ((await this.harness.snapshot(ArtifactsDoc, context)) as ArtifactsState | undefined) ?? this.artifacts;
		this.handoffs = ((await this.harness.snapshot(HandoffsDoc, context)) as HandoffsState | undefined) ?? this.handoffs;
		this.rooms = ((await this.harness.snapshot(RoomsDoc, this.rootId as never, context)) as RoomsState | undefined) ?? this.rooms;
		this.memory = ((await this.harness.snapshot(MemoryDoc, context)) as MemoryState | undefined) ?? this.memory;
		this.seen = { ...((await this.harness.snapshot(SeenDoc, context)) as SeenState | undefined)?.seen };
	}

	/** The first open of a restored store (host.md "Backups") resets what shouldn't carry over unreviewed: tool grants,
	 * SSH policies (back to Ask), MCP servers (off, their saved tool index cleared). The host already turned webhooks
	 * off, deleted their key and withdrew local program approvals. */
	private async resetAfterRestore(): Promise<void> {
		await this.harness.commit(async (tx) => {
			const prefs = await tx.doc(PrefsDoc);
			prefs.grants = [];
			const ssh = (await tx.doc(SshDoc)) as SshState;
			for (const host of ssh.hosts) {
				host.policy = "ask";
				host.rev += 1;
			}
			const mcp = (await tx.doc(McpDoc)) as McpState;
			for (const server of mcp.servers) server.enabled = false;
			if (!mcp.servers.some((s) => s.builtin === "amap") && native.hasSecret("amap"))
				mcp.servers.unshift({ id: "amap", name: "Amap", kind: "http", policy: "ask", enabled: false, builtin: "amap", createdAt: 0 });
			mcp.index = {};
			// What the administrator shares is said anew, and asks like everything else.
			mcp.choices = {};
			ssh.choices = {};
			delete (await tx.doc(AwayDoc)).current;
		}, context);
		this.prefsCache = ((await this.harness.snapshot(PrefsDoc, context)) as Prefs | undefined) ?? this.prefsCache;
		native.log("info", "restored store: grants and away mode cleared, SSH hosts set to Ask, MCP servers turned off");
	}

	private async watch(): Promise<void> {
		const docs: [unknown, (value: never) => void][] = [
			[PrefsDoc, (v) => (this.prefsCache = v)],
			[TasksDoc, (v) => (this.tasks = v)],
			[RoutinesDoc, (v) => (this.routines = v)],
			[
				ArtifactsDoc,
				(v: ArtifactsState) => {
					this.artifacts = v;
					this.artifactViews.retain(v.artifacts);
				},
			],
			[SpendDoc, (v) => (this.spend = v)],
			[AwayDoc, (v: { current?: Away }) => (this.awayNow = v.current)],
			[HandoffsDoc, (v) => (this.handoffs = v)],
			[MemoryDoc, (v) => (this.memory = v)],
			[McpDoc, (v) => (mcpHub.state = v)],
			[SshDoc, (v) => (sshHub.state = v)],
		];
		for (const [token, set] of docs) {
			const watch = await this.harness.watchDoc(token as never, context);
			if (watch === undefined) continue;
			if (watch.value !== undefined) set(watch.value as never);
			watch.start(async (call) => {
				if (call.kind !== "value") return;
				set(call.value as never);
				if (token === PrefsDoc) {
					await this.followBots();
					void this.configureBots();
				}
				if (token === McpDoc) {
					mcpHub.install();
					// Which bots a server is for may have changed, and nothing else of it.
					void this.configureBots();
				}
				this.changed();
			});
		}
		const rooms = await this.harness.watchDoc(RoomsDoc, this.rootId as never, context);
		if (rooms !== undefined) {
			if (rooms.value !== undefined) this.rooms = rooms.value as RoomsState;
			rooms.start(async (call) => {
				if (call.kind !== "value") return;
				this.rooms = call.value as RoomsState;
				this.changed();
			});
		}
		await this.followBots();
	}

	/** Follows every bot's Thread, and stops following removed ones. */
	private following = false;
	private async followBots(): Promise<void> {
		if (this.following) return;
		this.following = true;
		try {
			const ids = new Set(this.prefsCache.bots.map((b) => b.id));
			for (const [id, thread] of this.threads) {
				if (ids.has(id)) continue;
				this.threads.delete(id);
				void thread.watch?.stop();
			}
			for (const bot of this.prefsCache.bots) {
				if (this.threads.has(bot.id)) continue;
				const conversation = bot.conversationId === this.rootId ? await this.harness.root(context) : await this.harness.conversation(bot.conversationId as never, context);
				if (conversation === undefined) continue;
				const thread: BotThread = { conversation, builder: new ThreadBuilder(), lastItemsJson: "", lastLiveJson: "", dirty: true, busy: false, arrived: 0 };
				this.threads.set(bot.id, thread);
				const watch = await conversation.watch(context, { min: 120, max: 240 });
				thread.watch = watch as never;
				thread.value = watch.value as unknown as ThreadValue;
				thread.busy = (thread.value?.docs["pi.live"] as LiveState | undefined)?.run !== undefined;
				watch.start(async (call) => {
					if (call.kind !== "value") return;
					thread.value = call.value as never;
					thread.dirty = true;
					this.schedule();
				});
			}
		} finally {
			this.following = false;
		}
	}

	/** Applies the orchestrator role to each bot's Thread: its tier's model, tools and step limit. */
	private configuring = false;
	private configs = new Map<string, string>();
	private reconfigure = false;
	async configureBots(): Promise<void> {
		if (this.harness === undefined) return;
		if (this.configuring) {
			this.reconfigure = true;
			return;
		}
		this.configuring = true;
		this.reconfigure = false;
		try {
			for (const bot of this.prefsCache.bots) {
				const model = this.models.resolve(this.prefsCache, "fast");
				const tools = toolsFor("orchestrator", bot.id);
				const offered = ORCHESTRATOR_OFFERED.filter((name) => tools.includes(name));
				const config = JSON.stringify({ model, tools, offered });
				if (config === this.configs.get(bot.id)) continue;
				const root = this.threads.get(bot.id)?.conversation ?? (await this.harness.conversation(bot.conversationId as never, context));
				if (root === undefined) continue;
				await root.configure(
					{
						model: model ?? null,
						thinkingLevel: model ? this.models.thinking(model, "fast") : null,
						tools: tools.map((name) => ({ name })) as never,
						modelTools: offered.map((name) => ({ name })) as never,
						maxTurns: ROLES.orchestrator!.maxTurns,
					} as never,
					context,
				);
				this.configs.set(bot.id, config);
			}
		} finally {
			this.configuring = false;
		}
		if (this.reconfigure) await this.configureBots();
	}

	// ---- prompt -------------------------------------------------------------

	private promptExtension() {
		const roleCache = new WeakMap<object, Promise<RoleState>>();
		const roleOf = (input: { conversationId: number; read: { snapshot: (...args: never[]) => Promise<unknown> } }) => {
			let pending = roleCache.get(input.read);
			if (pending === undefined) {
				pending = (input.read.snapshot as (t: unknown, id: unknown, c: unknown) => Promise<RoleState | undefined>)(RoleDoc, input.conversationId, context).then(
					(r) => (r ?? RoleDoc.definition.initial()) as RoleState,
				);
				roleCache.set(input.read, pending);
			}
			return pending;
		};
		const bot = (botId: string) => this.prefsCache.bots.find((b) => b.id === botId);
		return defineExtension({
			name: "divergent.prompt",
			sections: [
				section(
					"persona",
					async (input) => {
						const role = await roleOf(input as never);
						if (role.role === "reader") return undefined;
						const b = bot(role.botId);
						const speaks = role.role === "orchestrator" || role.role === "routine";
						return speaks ? personaText(b?.name ?? "Divergent", b?.persona ?? "") : workerPersona(b?.persona ?? "");
					},
					{ tag: false },
				),
				section("role", async (input) => ROLE_PROMPTS[(await roleOf(input as never)).role] ?? ROLE_PROMPTS.worker, { tag: false }),
				section("facts", async (input) => {
					const role = await roleOf(input as never);
					if (role.role === "reader") return undefined;
					const facts = this.vault.facts(role.botId, await this.pendingOutbox());
					if (facts.length === 0) return undefined;
					let out = "";
					for (const f of facts) {
						const line = `- ${f.text} (${f.tag === "perishable" ? `until ${f.until}` : f.tag}, ${f.date}) ^${f.id}\n`;
						if (out.length + line.length > FACTS_BUDGET) break;
						out += line;
					}
					return out.trim();
				}),
				section("datasets", async (input) => {
					const role = await roleOf(input as never);
					if (!(ROLES[role.role] ?? ROLES.worker!).tools.includes("vault_query")) return undefined;
					return datasetIndex() || undefined;
				}),
				section("bots", async (input) => {
					const role = await roleOf(input as never);
					if (role.role !== "orchestrator") return undefined;
					const self = bot(role.botId);
					const others = this.prefsCache.bots.filter((b) => b.id !== role.botId);
					if (others.length === 0) return undefined;
					const lines = others.map((b) => `- ${b.name}: ${b.description || "no description"}${b.handoffs === true ? "" : " (doesn't take handoffs)"}`);
					const note = self?.handoffs === true ? "Use message_bot to hand one of them a request that belongs there." : "Handoffs are off for you, so you can't ask them; the user can turn on Ask and Answer Other Bots on your page.";
					return `You are ${self?.name ?? "Divergent"}. The user's other bots on this device:\n${lines.join("\n")}\n${note}`;
				}),
				section("ssh_hosts", async (input) => {
					const role = await roleOf(input as never);
					if (!sshHub.enabled || !["orchestrator", "operator", "coder"].includes(role.role)) return undefined;
					const hosts = sshHub.hosts().filter((h) => serves(h, role.botId));
					if (hosts.length === 0) return undefined;
					const policy = { read: "read-only account, commands run without asking", allow: "runs without asking in requests the user starts", ask: "asks each time", review: "asks unless the call clearly matches the request" };
					const lines = hosts.map((h) => `- ${h.alias} (as ${h.user}): ${policy[h.policy]}`);
					const note = role.role === "orchestrator" ? "Delegate work on them to an operator (homelab and terminal work) or a coder (code changes), with the host." : role.host ? `This task works on ${role.host}.` : "";
					return `SSH hosts the user added:\n${lines.join("\n")}${note ? `\n${note}` : ""}`;
				}),
				section("local_shell", async (input) => {
					const role = await roleOf(input as never);
					if (!shellHere() || (role.role !== "operator" && role.role !== "coder")) return undefined;
					const shell = shellStatus();
					if (!shell.enabled) return "The local Mac shell is off; shell_* tools are refused.";
					return `The local Mac shell is on: shell_* tools work as the dedicated account ${shell.user}, in its ~/Divergent workspace.`;
				}),
				section("skills", async (input) => {
					const role = await roleOf(input as never);
					if (role.role === "reader") return undefined;
					const skills = this.vault.skills();
					if (skills.length === 0) return undefined;
					return skills.map((s) => `- ${s.name}: ${s.description}`).join("\n");
				}),
				section("artifacts", async (input) => {
					const role = await roleOf(input as never);
					if (role.role === "reader" || role.role === "researcher") return undefined;
					const list = Object.values(this.artifacts.artifacts).filter((a) => a.botId === role.botId && a.status === "active");
					const index = list.length ? list.map((a) => `${a.id} · ${a.title} · ${a.blueprint ?? "custom"}`).join("\n") : "(none yet)";
					const blueprints = BLUEPRINTS.map((b) => `## ${b.name}: ${b.description}\n${b.skill}`).join("\n\n");
					// Bespoke pages are a worker's to build (artifacts.md "Who builds them").
					const pages = role.role === "worker" ? `\n\n${HTML_PAGES}` : "";
					return `Existing artifacts:\n${index}\n\nBlueprints for artifact_create:\n\n${blueprints}${pages}`;
				}),
			],
			hooks: [
				hook(GenerationTask, {
					beforeRequest: async (request, api) => {
						const role = await this.role(api.conversationId as number);
						// A check's request is its script (checks.ts).
						if (role.role === "check") return undefined;
						const messages = [...request.messages];
						const last = messages[messages.length - 1] as { role: string; content: unknown } | undefined;
						if (last === undefined || last.role !== "user") return undefined;
						const thread = role.role === "orchestrator" && this.bot(role.botId)?.conversationId === (api.conversationId as number);
						const open = thread ? (((await this.harness.snapshot(MemoryDoc, context)) as MemoryState | undefined)?.bots[role.botId]?.open ?? []) : [];
						const input = typeof last.content === "string" ? last.content : (last.content as { type: string; text?: string }[]).filter((c) => c.type === "text").map((c) => c.text ?? "").join("\n");
						const recalled = thread ? await this.recallSearch(role.botId, input, RECALL_LIMIT) : [];
						const note = this.turnNote(role, open, recalled, compacted(messages as never));
						const content = typeof last.content === "string" ? [{ type: "text", text: last.content }] : [...(last.content as unknown[])];
						content.push({ type: "text", text: note });
						messages[messages.length - 1] = { ...last, content } as never;
						return { messages };
					},
				}),
			],
		});
	}

	/** Compaction of the bots' Threads on the `cheap` tier, after a memory flush (memory.md "Compaction"). */
	private memoryExtension() {
		return defineExtension({
			name: "divergent.memory",
			hooks: [
				compactionHooks({
					models: this.models.models,
					cheap: () => {
						const ref = this.models.resolve(this.prefsCache, "cheap");
						return ref === undefined ? undefined : { ref, thinking: this.models.thinking(ref, "cheap") };
					},
					threadBot: async (conversationId) => {
						const role = await this.role(conversationId);
						return role.role === "orchestrator" && this.bot(role.botId)?.conversationId === conversationId ? role.botId : undefined;
					},
					facts: async (botId) => this.vault.facts(botId, await this.pendingOutbox()),
					open: async (botId) => (((await this.harness.snapshot(MemoryDoc, context)) as MemoryState | undefined)?.bots[botId]?.open ?? []),
					saveFlush: (botId, flush) => this.saveFlush(botId, flush),
					charge: async (conversationId, message) => {
						await this.harness.commit(async (tx) => {
							const usage = await tx.doc(UsageDoc, conversationId as never);
							const key = `${message.provider}/${message.model}`;
							const total = { ...(usage.models[key] ?? {}) } as Record<string, unknown>;
							addUsage(total, message.usage);
							usage.models[key] = total as never;
						}, context);
					},
					today: () => localIso(Date.now()).slice(0, 10),
					log: (text) => native.log("warn", text),
				}),
			],
		});
	}

	/** Saves a memory flush: new and corrected Facts through the vault layer, the open threads beside them. */
	private async saveFlush(botId: string, flush: Flush): Promise<void> {
		const today = localIso(Date.now()).slice(0, 10);
		await this.harness.commit(async (tx) => {
			const outbox = await tx.doc(OutboxDoc);
			const path = this.vault.factsPath(botId);
			const current = this.vault.read(path, outbox.entries as OutboxEntry[]) ?? "";
			const result = applyFlush(parseFacts(current), flush, today, shortId);
			if (result.changed) await this.vault.queue(tx, botId, path, serializeFacts(result.facts), hash(current));
			if (flush.open !== undefined) {
				const memory = (await tx.doc(MemoryDoc)) as MemoryState;
				memory.bots[botId] = { ...memory.bots[botId], open: flush.open.slice(0, OPEN_LIMIT) };
			}
		}, context);
		this.afterCommit();
	}

	/** The volatile, uncached block at the end of a request: time, open work and what waits on the user. It isn't kept in
	 * the transcript, so each request carries the whole state; after a compaction it says to trust it over the summary. */
	private turnNote(role: RoleState, open: readonly string[], recalled: readonly { id: string; date: string; who: string; text: string }[], folded: boolean): string {
		const now = Date.now();
		const tz = localZone();
		const weekday = new Intl.DateTimeFormat("en-US", { timeZone: tz, weekday: "long" }).format(now);
		const lines = [`now: ${localIso(now)} (${weekday}, ${tz})`];
		if (role.role === "orchestrator") {
			const tasks = Object.values(this.tasks.tasks).filter((t) => t.botId === role.botId && !["done", "failed", "stopped"].includes(t.status));
			if (tasks.length) lines.push(`open tasks: ${tasks.map((t) => `${t.id} "${t.title}" ${t.status}`).join("; ")}`);
			const approvals = [...pendingApprovals.values()].filter((a) => a.botId === role.botId);
			if (approvals.length) lines.push(`waiting for the user's approval: ${approvals.map((a) => english(a.title)).join("; ")}`);
			const upcoming = Object.values(this.routines.routines)
				.filter((r) => r.botId === role.botId && r.status === "enabled" && r.nextAt !== undefined)
				.sort((a, b) => a.nextAt! - b.nextAt!)
				.slice(0, 5);
			if (upcoming.length) lines.push(`upcoming routines: ${upcoming.map((r) => `${r.id} "${r.name}" at ${localIso(r.nextAt!)}`).join("; ")}`);
			if (open.length) lines.push(`open threads: ${open.join("; ")}`);
			if (recalled.length) lines.push(`recall (older messages matching this input; recall_zoom opens one):\n${recalled.map((r) => `- ${r.id} · ${r.date} · ${r.who}: ${r.text}`).join("\n")}`);
			const pinned = Object.values(this.artifacts.artifacts).filter((a) => a.botId === role.botId && a.pin && a.status === "active");
			const ctx = logicContext(now);
			for (const artifact of pinned.slice(0, 8)) {
				try {
					// What someone else may have written stays out of the note, which isn't fenced: reading it marks the run.
					lines.push(`${artifact.id} ${artifact.title}: ${artifact.tainted ? "(from the web; read it with artifacts_get)" : this.artifactViews.view(artifact, ctx).summary}`);
				} catch {}
			}
		}
		const away = this.awayNow;
		if (role.origin === "routine" && away !== undefined && away.ended === undefined && away.until > now) lines.push(`the user is away until ${localIso(away.until)}. What they left you to do meanwhile, in their words:\n---\n${away.text}\n---\nWhat it clearly covers is done without asking. Anything else waits for them.`);
		if (folded && role.role === "orchestrator") lines.push("FOLD_RECOVERY: older messages were compacted into the summary above; where it disagrees with this note about tasks, approvals, routines or open threads, trust this note.");
		return `<turn-note>\n${lines.join("\n")}\n</turn-note>`;
	}

	// ---- vault --------------------------------------------------------------

	private materializing: Promise<void> | undefined;
	private materializeAgain = false;
	/** Writes the outbox. A call while one is running makes it look again, and resolves once that is done, so an entry
	 * committed before the call is always written when it resolves. */
	materialize(): Promise<void> {
		if (this.harness === undefined) return Promise.resolve();
		if (this.materializing !== undefined) {
			this.materializeAgain = true;
			return this.materializing;
		}
		const run = async () => {
			do {
				this.materializeAgain = false;
				const hasData = await this.writeFiles();
				if (hasData) await this.writeDatasets();
			} while (this.materializeAgain);
		};
		this.materializing = run().finally(() => (this.materializing = undefined));
		return this.materializing;
	}

	/** Applies the outbox's dataset changes in order, each done before the next. One that can't work is dropped with a
	 * card that says so; one the disk is too busy or full for waits, and those after it with it. */
	private async writeDatasets(): Promise<void> {
		try {
			for (const entry of ((await this.harness.snapshot(OutboxDoc, context))?.data ?? []) as DatasetWrite[]) {
				let failure: string | undefined;
				try {
					applyWrite(entry);
				} catch (error) {
					failure = error instanceof Error ? error.message : String(error);
					native.log("warn", `dataset ${entry.dataset}: ${failure}`);
					if (transient(error)) return;
				}
				await this.harness.commit(async (tx) => {
					const doc = await tx.doc(OutboxDoc);
					doc.data = ((doc.data ?? []) as DatasetWrite[]).filter((e) => e.id !== entry.id) as never;
					const queued = doc.queued?.find((q) => q.id === entry.id);
					if (queued !== undefined && failure !== undefined) queued.failed = failure;
				}, context);
				if (failure !== undefined) {
					await this.postCard(entry.botId, { type: "notice", title: said("notice.dataset", { dataset: entry.dataset }), text: `${failure}.`, tone: "warning" }, `dataset:${entry.id}`);
				}
			}
		} catch (error) {
			native.log("error", `datasets: ${String(error)}`);
		}
	}

	async datasetOutcome(id: string): Promise<{ status: "written" | "waiting" } | { status: "failed"; reason: string }> {
		const outbox = await this.harness.snapshot(OutboxDoc, context);
		const reason = outbox?.queued?.find((q) => q.id === id)?.failed;
		if (reason !== undefined) return { status: "failed", reason };
		return { status: outbox?.data?.some((e) => e.id === id) ? "waiting" : "written" };
	}

	private async writeFiles(): Promise<boolean> {
		try {
			const outbox = await this.harness.snapshot(OutboxDoc, context);
			const entries = (outbox?.entries ?? []) as OutboxEntry[];
			const hasData = (outbox?.data?.length ?? 0) > 0;
			if (entries.length === 0) return hasData;
			const conflicts = this.vault.materialize(entries);
			const done = new Set(entries.map((e) => e.id));
			let moreData = hasData;
			await this.harness.commit(async (tx) => {
				const doc = await tx.doc(OutboxDoc);
				doc.entries = (doc.entries as OutboxEntry[]).filter((e) => !done.has(e.id)) as never;
				moreData = (doc.data?.length ?? 0) > 0;
			}, context);
			for (const c of conflicts) await this.postCard(c.botId, { type: "vault-conflict", path: c.path, copy: c.copy }, `conflict:${c.copy}`);
			emit({ type: "memory-changed" });
			return moreData;
		} catch (error) {
			native.log("error", `materialize: ${String(error)}`);
			return true;
		}
	}

	private async pendingOutbox(): Promise<OutboxEntry[]> {
		return (((await this.harness.snapshot(OutboxDoc, context))?.entries ?? []) as OutboxEntry[]);
	}

	// ---- routines -----------------------------------------------------------

	async rearmRoutine(id: string): Promise<void> {
		const test = id.endsWith("!test");
		const routineId = test ? id.slice(0, -5) : id;
		const record = this.routines.routines[routineId] ?? ((await this.harness.snapshot(RoutinesDoc, context)) as RoutinesState | undefined)?.routines[routineId];
		if (record === undefined) return;
		const thread = this.threadOf(record.botId);
		if (test) {
			await this.harness.commit((tx) => tx.createTask(RoutineTask, { routineId, test: true }, { ownership: { kind: "conversation" }, conversationId: thread as never, background: true }), context);
			return;
		}
		if (record.sleeperTaskId !== undefined) {
			try {
				await this.harness.abortTask(record.sleeperTaskId as never, context);
			} catch {}
		}
		await this.harness.commit(async (tx) => {
			const state = await tx.doc(RoutinesDoc);
			const r = state.routines[routineId];
			if (r === undefined) return;
			r.sleeperTaskId = undefined;
			if (r.status === "done") delete (await tx.doc(CheckStoreDoc)).values[routineId];
			if (r.status === "enabled" && r.trigger.kind === "event") {
				delete r.nextAt;
				const task = await tx.createTask(RoutineTask, { routineId }, { ownership: { kind: "conversation" }, conversationId: thread as never, background: true });
				r.sleeperTaskId = task as number;
			} else if (r.status === "enabled") {
				if (r.nextAt === undefined || r.nextAt < Date.now() - 60_000) r.nextAt = nextDue(r.trigger as never, r.tz, Date.now(), r.lastAt);
				if (r.nextAt !== undefined) {
					const task = await tx.createTask(RoutineTask, { routineId }, { ownership: { kind: "conversation" }, conversationId: thread as never, background: true });
					r.sleeperTaskId = task as number;
				} else if (r.trigger.kind === "at") r.status = "done";
			}
		}, context);
		this.changed();
	}

	/** A signed webhook delivery the host verified (routines.md "Event sources"): deduped by source and delivery ID,
	 * then queued on every enabled event routine it matches, all in one commit with its receipt. */
	async webhookEvent(handle: number, json: string): Promise<void> {
		const reply = (status: number, body: unknown) => native.webhookReply(handle, JSON.stringify({ status, body }));
		try {
			const event = JSON.parse(json) as { source: string; id: string; body: string; hash: string };
			const payload = JSON.parse(event.body) as Record<string, unknown>;
			const key = `${event.source}\n${event.id}`;
			const result = await this.harness.commit(async (tx) => {
				const receipts = await tx.doc(DeliveriesDoc);
				const seen = receipts.deliveries.find((d) => d.key === key);
				if (seen !== undefined) return seen.hash === event.hash ? { status: 200, routines: [...seen.routines] } : { status: 409, routines: [] as string[] };
				const state = await tx.doc(RoutinesDoc);
				const matched: string[] = [];
				for (const r of Object.values(state.routines)) {
					if (r.status !== "enabled" || !matchesEvent(r.trigger as never, event.source, payload)) continue;
					matched.push(r.id);
					const queued = { source: event.source, id: event.id, payload, at: Date.now() };
					if (r.pendingEvent !== undefined) {
						// Already queued: later events coalesce into the one queued run.
						r.pendingEvent = queued;
						continue;
					}
					r.pendingEvent = queued;
					r.eventSeq = (r.eventSeq ?? 0) + 1;
					if (r.sleeperTaskId !== undefined) await tx.signal(r.sleeperTaskId as never, EventSignal, `e${r.eventSeq}`, {});
				}
				receipts.deliveries.push({ key, hash: event.hash, routines: [...matched], at: Date.now() });
				if (receipts.deliveries.length > 512) receipts.deliveries.splice(0, receipts.deliveries.length - 512);
				return { status: 200, routines: matched };
			}, context);
			if (result.status === 409) reply(409, { error: "This delivery ID was already used with a different body." });
			else reply(200, { routines: result.routines });
			this.changed();
		} catch (error) {
			native.log("warn", `webhook: ${error instanceof Error ? error.message : String(error)}`);
			reply(400, { error: "The event couldn't be read." });
		}
	}

	/** At open: every enabled routine has a live sleeper. */
	private async rearmAll(): Promise<void> {
		for (const routine of Object.values(this.routines.routines)) {
			if (routine.status !== "enabled") continue;
			const task = routine.sleeperTaskId === undefined ? undefined : await this.harness.getTask(routine.sleeperTaskId as never, context);
			if (task === undefined || task.state.status === "terminal") await this.rearmRoutine(routine.id);
		}
	}

	// ---- views --------------------------------------------------------------

	/** Sends what changed in a moment, so a burst of commits makes one view. */
	private schedule(ms = 60): void {
		if (!this.hello || this.emitTimer !== undefined) return;
		this.emitTimer = setTimeout(() => {
			this.emitTimer = undefined;
			try {
				this.flush();
			} catch (error) {
				native.log("error", `view: ${error instanceof Error ? `${error.message}\n${error.stack}` : String(error)}`);
			}
		}, ms);
	}

	private flush(): void {
		for (const [botId, state] of this.threads) {
			if (!state.dirty) continue;
			state.dirty = false;
			const value = state.value;
			const live = value?.docs["pi.live"] as LiveState | undefined;
			const busy = live?.run !== undefined;
			// One already going when the agent started counts from now.
			if (busy && (!state.busy || state.runStartedAt === undefined)) state.runStartedAt = Date.now();
			const thread = state.builder.build((value?.entries ?? []) as never, live, value?.before !== undefined, state.runStartedAt, (id) => this.bot(id)?.name ?? said("bot.another"));
			const ended = !busy && state.busy;
			if (busy !== state.busy) this.stateDirty = true;
			state.busy = busy;
			if (ended) void this.onRunEnded(botId, thread.items, thread.failure?.reason).catch((error) => native.log("warn", `run end: ${String(error)}`));
			const itemsJson = thread.items === state.sentItems ? state.lastItemsJson : JSON.stringify(thread.items);
			state.sentItems = thread.items;
			if (itemsJson !== state.lastItemsJson) {
				state.lastItemsJson = itemsJson;
				native.emit(`{"type":"thread","botId":${JSON.stringify(botId)},"items":${itemsJson},"hasEarlier":${thread.hasEarlier}}`);
				const { last, arrived } = lastSaid(thread.items, (value?.entries ?? []) as never, (card) => this.cardText(card));
				state.last = last;
				state.arrived = arrived;
				this.stateDirty = true;
				// A Thread first followed by this version, or a new bot's: what is there already isn't news.
				if (this.seen[botId] === undefined || this.reads(botId)) this.markSeen(botId);
			}
			const liveJson = JSON.stringify({
				type: "live",
				botId,
				live: thread.live ?? null,
				busy: thread.busy,
				failure: thread.failure ? { ...thread.failure, text: failureText(thread.failure.reason) } : null,
			});
			// The same again tells no client anything; one that connects says hello, after which everything goes out again.
			if (liveJson !== state.lastLiveJson) {
				state.lastLiveJson = liveJson;
				native.emit(liveJson);
			}
		}
		if (this.stateDirty) {
			this.stateDirty = false;
			emit({ type: "state", ...this.stateView() });
		}
	}

	/** Whether a client has this bot's Thread on screen. */
	private reads(botId: string): boolean {
		return [...this.attending.values()].some((a) => a.on && a.botId === botId);
	}

	/** Everything that came to the user in a Thread so far is seen. */
	private markSeen(botId: string): void {
		const arrived = this.threads.get(botId)?.arrived ?? 0;
		if ((this.seen[botId] ?? -1) >= arrived) return;
		this.seen[botId] = arrived;
		// What told of it goes from every device.
		emit({ type: "seen", botId });
		this.changed();
		void this.harness
			.commit(async (tx) => void ((await tx.doc(SeenDoc)).seen[botId] = arrived), context)
			.catch((error) => native.log("warn", `seen: ${String(error)}`));
	}

	/** A card in one line, for the list of bots: what it is about. */
	private cardText(card: unknown): Said | undefined {
		const c = card as { type?: string; [key: string]: unknown };
		if (c.type === "task") return this.tasks.tasks[String(c.taskId)]?.title;
		if (c.type === "approval") return (pendingApprovals.get(String(c.approvalId)) ?? answeredApprovals.get(String(c.approvalId)))?.title;
		if (c.type === "decision") return (pendingDecisions.get(String(c.decisionId)) ?? answeredDecisions.get(String(c.decisionId)))?.question;
		return (c.text || c.title || c.name || c.place) as Said | undefined;
	}

	/** Tells someone who left what they didn't wait for: the answer, or why there is none (`failed`; a run they stopped has
	 * no failure). What another bot asked for is told to that bot. */
	private async onRunEnded(botId: string, items: Item[], failed?: string): Promise<void> {
		void this.meter().catch((error) => native.log("warn", `spending: ${String(error)}`));
		const away = !this.reads(botId) && !this.attending.get("app")?.on;
		const tell = (body: Said) => this.notify(botId, this.bot(botId)?.name ?? "Divergent", body, "answer");
		const last = items[items.length - 1];
		if (away && failed === undefined && last?.kind === "answer" && last.text && !last.forBot) tell(plainText(last.text, 180));
		const conversationId = this.bot(botId)?.conversationId;
		if (conversationId === undefined) return;
		const role = await this.role(conversationId);
		if (away && failed !== undefined && role.origin !== "bot") tell(failureText(failed));
		// A run another bot started is over: the Thread is the user's again.
		if (role.origin === "bot" && !this.isBusy(botId)) {
			await this.harness.commit(async (tx) => {
				Object.assign(await tx.doc(RoleDoc, conversationId as never), { origin: "user" });
			}, context);
		}
	}

	private stateView() {
		const prefs = this.prefsCache;
		const keyed = this.models.keyed();
		const ctx = logicContext();
		const tiers = Object.fromEntries((["fast", "smart", "cheap", "classifier"] as Tier[]).map((t) => {
			const choice = this.models.choice(prefs, t, keyed);
			// What the tier runs on with no saved choice, for the model page's Default row.
			const fallback = this.models.choice({ ...prefs, tiers: { ...prefs.tiers, [t]: undefined } }, t, keyed);
			return [t, choice ? { provider: choice.provider, modelId: choice.modelId, name: this.models.modelName(choice), saved: choice.saved, defaultName: fallback ? this.models.modelName(fallback) : null } : null];
		}));
		const artifacts = Object.values(this.artifacts.artifacts)
			.sort((a, b) => (a.pin?.order ?? 999) - (b.pin?.order ?? 999) || b.updatedAt - a.updatedAt)
			.map((a) => this.artifactViews.view(a, ctx));
		const now = Date.now();
		const reminders: { id: string; at: number; title: Said; body: string; botId: string }[] = [];
		for (const r of Object.values(this.routines.routines)) {
			if (r.status !== "enabled" || r.action.kind !== "notify" || !isReminder(r as never)) continue;
			let at = r.nextAt;
			let n = 0;
			while (at !== undefined && at < now + 7 * 86_400_000 && reminders.length < 48 && n < 48) {
				reminders.push({ id: `${r.id}@${at}`, at, title: r.name === r.action.text ? said("card.reminder") : r.name, body: r.action.text, botId: r.botId });
				at = nextDue(r.trigger as never, r.tz, at, at);
				n++;
			}
		}
		return {
			status: this.status === "running" && keyed.length === 0 ? "needs-key" : keyed.length > 0 && this.status === "needs-key" ? "running" : this.status,
			failure: this.failure,
			bots: prefs.bots.map((b) => ({
				id: b.id,
				name: b.name,
				description: b.description,
				persona: b.persona,
				look: b.look ?? null,
				handoffs: b.handoffs === true,
				busy: this.isBusy(b.id),
				folder: b.folder ?? folderName(b.name),
				at: this.threads.get(b.id)?.last?.at || b.createdAt,
				last: this.threads.get(b.id)?.last ?? null,
				unread: (this.threads.get(b.id)?.arrived ?? 0) > (this.seen[b.id] ?? 0),
			})),
			primary: this.primaryBot(),
			mcp: mcpHub.view(),
			ssh: sshHub.enabled ? sshHub.view() : null,
			shell: shellHere() ? { enabled: shellStatus().enabled, user: shellStatus().user } : null,
			rooms: Object.values(this.rooms.rooms)
				.filter((r) => r.status === "open")
				.map((r) => ({
					id: r.id,
					name: r.name,
					members: r.members.map((id) => ({ id, name: this.bot(id)?.name ?? said("bot.removed") })),
					rev: r.rev ?? 0,
					discussion: r.discussion
						? {
								status: r.discussion.status,
								round: r.discussion.round,
								turns: r.discussion.turns,
								current: r.discussion.current ?? null,
								currentName: r.discussion.current ? (this.bot(r.discussion.current)?.name ?? null) : null,
								endedReason: r.discussion.endedReason ?? null,
							}
						: null,
				})),
			handoffs: Object.fromEntries(
				Object.values(this.handoffs.handoffs)
					.sort((a, b) => b.at - a.at)
					.slice(0, 60)
					.map((h) => [h.id, { id: h.id, from: h.from, to: h.to, fromName: this.bot(h.from)?.name ?? said("bot.removed"), toName: this.bot(h.to)?.name ?? said("bot.removed"), request: h.request, answer: h.answer ?? null, status: h.status, at: h.at }]),
			),
			keyed,
			tiers,
			models: this.models.available(keyed),
			seesImages: this.seesImages(keyed),
			primaryProvider: prefs.primaryProvider ?? null,
			toolGroups: Object.fromEntries(Object.keys(DEVICE_GROUPS).map((group) => [group, groupOn(prefs, group)])),
			served: prefs.served ?? {},
			sharing: prefs.sharing ?? {},
			shared: this.sharedAt,
			toolPolicies: prefs.toolPolicies,
			tasksProvider: prefs.tasksProvider ?? null,
			inactivityDays: prefs.inactivityDays,
			webhooks: this.webhooks,
			spending: { ...this.cost, dailyUsd: this.spend.dailyUsd ?? null, routineUsd: ROUTINE_CAP },
			away: this.awayNow && this.awayNow.ended === undefined && this.awayNow.until > Date.now() ? { text: this.awayNow.text, until: this.awayNow.until, capUsd: this.awayNow.capUsd ?? null } : null,
			grants: prefs.grants,
			tasks: Object.values(this.tasks.tasks)
				.sort((a, b) => b.updatedAt - a.updatedAt)
				.slice(0, 80)
				.map((t) => ({ ...t, brief: t.brief.slice(0, 2000), resultSchema: undefined })),
			routines: Object.values(this.routines.routines)
				.filter((r) => r.status !== "done")
				.map((r) => ({ ...r, schedule: describeTrigger(r.trigger) })),
			artifacts,
			approvals: [...pendingApprovals.values()],
			answeredApprovals: Object.fromEntries(answeredApprovals),
			decisions: [...pendingDecisions.values()],
			answeredDecisions: Object.fromEntries(answeredDecisions),
			proposals: Object.fromEntries(Object.entries(this.memory.proposals).map(([id, p]) => [id, p.status])),
			reminders,
			refreshAt: this.nextRun(),
			vault: { location: this.vault.location() },
			blueprints: BLUEPRINT_VIEWS,
		};
	}

	// ---- client protocol --------------------------------------------------

	async client(message: ClientMessage): Promise<void> {
		// A reply goes only to the client that asked: the native side routes one addressed to a paired device to it.
		const to = typeof message.client === "string" && message.client.startsWith("device:") ? { client: message.client } : {};
		const reply = (body: Record<string, unknown>) => emit({ type: "reply", requestId: message.requestId, ...to, ...body });
		try {
			const result = await this.handle(message);
			if (message.requestId !== undefined) reply({ ok: true, result: result ?? null });
		} catch (error) {
			const text = error instanceof Error ? error.message : String(error);
			native.log("warn", `client ${message.type}: ${text}${error instanceof Error && error.stack ? `\n${error.stack}` : ""}`);
			if (message.requestId !== undefined) reply({ ok: false, error: saidOf(error) });
		}
	}

	/** Keeps which tools a device lends, so they are offered while it is away too. */
	private async serves(m: ClientMessage): Promise<void> {
		const id = deviceOf(m);
		if (id === undefined) return;
		const tools = (Array.isArray(m.serves) ? m.serves : []).filter((t): t is string => typeof t === "string" && t.length <= 40).slice(0, 64);
		if (JSON.stringify(this.prefsCache.served?.[id] ?? []) === JSON.stringify(tools)) return;
		await this.harness.commit(async (tx) => {
			const prefs = await tx.doc(PrefsDoc);
			prefs.served = { ...prefs.served, [id]: tools };
		}, context);
		await this.configureBots();
	}

	/** The user is at this device: what is said about time from now on is in its zone. Routines there are keep theirs. */
	private async usedOn(client: unknown): Promise<void> {
		const zone = this.zones.get(String(client));
		if (zone === undefined || zone === this.prefsCache.zone) return;
		await this.harness.commit(async (tx) => {
			(await tx.doc(PrefsDoc)).zone = zone;
		}, context);
		setLocalZone(zone);
		await this.armStow();
		this.changed();
	}

	/** What was spent so far, by every bot, in dollars. */
	private async spent(): Promise<number> {
		return dollars(await this.harness.usage(context));
	}

	async costOf(conversationId: number): Promise<number> {
		const usage = await this.harness.snapshot(UsageDoc, conversationId as never, context);
		return usage === undefined ? 0 : dollars(usage);
	}

	month(): string {
		return localIso(Date.now()).slice(0, 7);
	}

	/** Reads the meter: what today and this month cost. The first look in either begins it. */
	private async meter(): Promise<{ today: number; month: number }> {
		const total = await this.spent();
		const day = localIso(Date.now()).slice(0, 10);
		const month = this.month();
		const current = (await this.harness.snapshot(SpendDoc, context)) as Spend | undefined;
		let was: number;
		let now: number;
		if (current?.day?.key === day && current?.month?.key === month) {
			was = current.day.from;
			now = current.month.from;
		} else {
			({ was, now } = await this.harness.commit(async (tx) => {
				const spend = await tx.doc(SpendDoc);
				if (spend.day?.key !== day) spend.day = { key: day, from: total };
				if (spend.month?.key !== month) spend.month = { key: month, from: total };
				return { was: spend.day.from, now: spend.month.from };
			}, context));
		}
		const cost = { today: Math.max(0, total - was), month: Math.max(0, total - now) };
		if (cost.today !== this.cost.today || cost.month !== this.cost.month) {
			this.cost = cost;
			this.changed();
		}
		return cost;
	}

	async dayIsSpent(botId: string): Promise<boolean> {
		const { today } = await this.meter();
		const cap = this.spend.dailyUsd;
		if (cap === undefined || today < cap) return false;
		const first = await this.harness.commit(async (tx) => {
			const day = (await tx.doc(SpendDoc)).day!;
			if (day.told) return false;
			return (day.told = true);
		}, context);
		if (first) await this.postCard(botId, { type: "notice", title: said("notice.dayLimit"), text: said("notice.dayLimitDetail", { amount: `$${cap}` }), tone: "warning" }, `day-limit:${this.spend.day?.key}:${cap}`);
		return true;
	}

	async away(): Promise<Away | undefined> {
		const now = (await this.harness.snapshot(AwayDoc, context))?.current as Away | undefined;
		if (now === undefined || now.ended !== undefined) return undefined;
		const ended = now.until <= Date.now() ? "time" : now.capUsd !== undefined && (await this.spent()) - now.spentUsd >= now.capUsd ? "cap" : undefined;
		if (ended === undefined) return now;
		await this.harness.commit(async (tx) => {
			const doc = await tx.doc(AwayDoc);
			if (doc.current?.from === now.from) doc.current.ended = ended;
		}, context);
		this.changed();
		return undefined;
	}

	async awayDid(title: Said, how: "done" | "expired"): Promise<void> {
		await this.harness.commit(async (tx) => {
			(await tx.doc(AwayDoc)).current?.acts.push({ title, how, at: Date.now() });
		}, context);
	}

	/** The user is back: the mandate ends at once, and a card says what happened and what waits for them. */
	private async back(botId: string): Promise<void> {
		if (this.awayNow === undefined) return;
		const away = await this.harness.commit(async (tx) => {
			const doc = await tx.doc(AwayDoc);
			const was = doc.current === undefined ? undefined : (JSON.parse(JSON.stringify(doc.current)) as Away);
			delete doc.current;
			return was;
		}, context);
		this.awayNow = undefined;
		if (away === undefined) return;
		const list = (how: string) => away.acts.filter((a) => a.how === how).map((a) => a.title).slice(-20);
		const ran = Object.values(this.routines.routines).filter((r) => (r.lastAt ?? 0) >= away.from).map((r) => r.name);
		const waiting = pendingApprovals.size + pendingDecisions.size;
		const lines = [
			away.ended === "cap" && said("back.cap"),
			ran.length > 0 && said("back.ran", { list: { list: ran } }),
			list("done").length > 0 && said("back.done", { list: { list: list("done") } }),
			list("expired").length > 0 && said("back.expired", { list: { list: list("expired") } }),
			waiting > 0 && said("back.waiting", { count: waiting }),
		].filter((line): line is Said => line !== false);
		await this.postCard(botId, { type: "notice", title: said("back.title"), text: lines.length > 0 ? { lines } : said("back.quiet"), tone: "neutral" }, `back:${away.from}`);
		this.changed();
	}

	private async receipt(requestId: string | undefined): Promise<boolean> {
		if (requestId === undefined) return true;
		return this.harness.commit((tx) => once(tx, requestId), context);
	}

	private async handle(m: ClientMessage, botId: string = this.primaryBot()): Promise<unknown> {
		const thread = this.threads.get(botId);
		if (thread === undefined) throw refuse("error.botGone");
		const root = thread.conversation;
		switch (m.type) {
			case "bot-request": {
				// Bot routing (host.md "Client protocol"): an unknown bot is refused, never the default Thread.
				const target = String(m.botId ?? "");
				const command = m.command as ClientMessage | undefined;
				if (this.bot(target) === undefined) throw refuse("error.noBot");
				if (command === undefined || typeof command.type !== "string" || command.type === "bot-request") throw new Error("Nothing to do");
				return this.handle({ ...command, requestId: m.requestId, authenticated: m.authenticated, client: m.client }, target);
			}
			case "kit-preview":
				return planKit(m.kit as Kit, this.kitContext([]));
			case "kit-apply":
				// Sent only by the native side, after device authentication, with the kit it parsed and previewed
				// (setup-kits.md "Applying a kit"); the UI can't send it.
				if (m.authenticated !== true) throw new Error("Applying a setup kit needs device authentication");
				return this.applyKit(m.kit as Kit, ((m.keys as { written?: string[] } | undefined)?.written ?? []).map(String), String(m.digest ?? ""));
			case "bot-save":
				return this.botSave(m);
			case "room":
				return this.room(m);
			case "bye":
				this.attending.delete(String(m.client ?? "app"));
				return;
			case "devices": {
				// Only from the space's own process: the devices there are, when that may have changed.
				const ids = new Set((Array.isArray(m.ids) ? m.ids : []).map(String));
				if (Object.keys({ ...this.prefsCache.served, ...this.prefsCache.sharing }).every((id) => ids.has(id))) return;
				await this.harness.commit(async (tx) => {
					const prefs = await tx.doc(PrefsDoc);
					for (const field of ["served", "sharing", "deviceNames"] as const) prefs[field] = Object.fromEntries(Object.entries(prefs[field] ?? {}).filter(([id]) => ids.has(id))) as never;
				}, context);
				this.tidyShared((await this.harness.snapshot(PrefsDoc, context)) as Prefs);
				await this.configureBots();
				return;
			}
			case "away": {
				if (m.authenticated !== true) throw new Error("Away mode needs device authentication");
				const text = String(m.text ?? "").trim();
				const until = Number(m.until);
				const cap = m.capUsd === undefined || m.capUsd === null ? undefined : Number(m.capUsd);
				if (!text || text.length > 2_000) throw refuse("away.text");
				if (!(until > Date.now() && until <= Date.now() + 31 * 86_400_000)) throw refuse("away.until");
				if (cap !== undefined && !(cap > 0 && cap <= 10_000)) throw refuse("away.cap");
				const spentUsd = await this.spent();
				const nextAway: Away = { text, from: Date.now(), until, ...(cap === undefined ? {} : { capUsd: cap }), spentUsd, acts: [] };
				await this.harness.commit(async (tx) => {
					(await tx.doc(AwayDoc)).current = nextAway;
				}, context);
				this.awayNow = nextAway;
				this.changed();
				return;
			}
			case "limits-save": {
				const cap = m.dailyUsd === null ? undefined : Number(m.dailyUsd);
				if (cap !== undefined && !(cap > 0 && cap <= 10_000)) throw refuse("away.cap");
				const total = await this.spent();
				await this.harness.commit(async (tx) => {
					const spend = await tx.doc(SpendDoc);
					// Turned on, the day's meter begins here, so what was spent before doesn't stop today's routines.
					if (spend.dailyUsd === undefined && cap !== undefined) spend.day = { key: localIso(Date.now()).slice(0, 10), from: total };
					if (cap === undefined) delete spend.dailyUsd;
					else spend.dailyUsd = cap;
					if (spend.day !== undefined) delete spend.day.told;
				}, context);
				await this.meter();
				this.changed();
				return;
			}
			case "away-end":
				await this.back(botId);
				return;
			// The connections the administrator shares, and that what the space may reach has changed.
			case "shared": {
				const list = (Array.isArray(m.connections) ? m.connections : []) as SharedConnection[];
				sshHub.share(list);
				await mcpHub.share(list);
				this.changed();
				return;
			}
			case "webhooks":
				// Only from the space's own process: where a webhook can arrive (routines.md "Event sources").
				this.webhooks = (m.webhooks ?? null) as typeof this.webhooks;
				setWebhooks(this.webhooks?.on === true);
				this.changed();
				return;
			case "share-save": {
				// A device's own switch: what it shares ahead of time.
				if (m.authenticated !== true) throw new Error("Sharing a device's data needs device authentication.");
				const device = deviceOf(m);
				const group = String(m.group ?? "");
				if (device === undefined || !(SHAREABLE as readonly string[]).includes(group)) throw new Error("There is nothing to share");
				await this.harness.commit(async (tx) => {
					const prefs = await tx.doc(PrefsDoc);
					const rest = (prefs.sharing?.[device] ?? []).filter((one) => one !== group);
					prefs.sharing = { ...prefs.sharing, [device]: m.on === true ? [...rest, group] : rest };
					prefs.deviceNames = { ...prefs.deviceNames, [device]: String(m.name ?? "").slice(0, 80) || "the user's device" };
				}, context);
				this.tidyShared((await this.harness.snapshot(PrefsDoc, context)) as Prefs);
				return;
			}
			case "tool-data": {
				const device = deviceOf(m);
				const group = String(m.group ?? "") as Shareable;
				// It may have been on its way as the switch went off.
				if (device === undefined || this.prefsCache.sharing?.[device]?.includes(group) !== true || !groupOn(this.prefsCache, group)) return;
				const { status, ...data } = (m.result ?? {}) as { status?: string };
				if (status === "granted" && JSON.stringify(data).length <= MOST_SHARED) this.shared?.put(device, group, Date.now(), { status, ...data });
				// The person took the permission back.
				else if (status === "denied") this.shared?.remove(device, group);
				else return;
				this.sharedAt = this.shared?.times() ?? {};
				this.changed();
				return;
			}
			case "tools-save": {
				if (m.authenticated !== true) throw new Error("Changing what bots can use needs device authentication.");
				const group = String(m.group ?? "");
				if (!Object.hasOwn(DEVICE_GROUPS, group)) throw new Error("There is no such group of tools");
				const policy = m.policy as Policy | undefined;
				if (policy !== undefined && !["allow", "review", "ask"].includes(policy)) throw refuse("mcp.badPolicy");
				await this.harness.commit(async (tx) => {
					const prefs = await tx.doc(PrefsDoc);
					if (typeof m.on === "boolean") prefs.toolGroups[group] = m.on;
					if (policy !== undefined) prefs.toolPolicies[group] = policy;
				}, context);
				this.tidyShared((await this.harness.snapshot(PrefsDoc, context)) as Prefs);
				await this.configureBots();
				return;
			}
			case "hello": {
				await this.serves(m);
				if (typeof m.zone === "string") {
					this.zones.set(String(m.client), m.zone);
					// The first one there is; after that, using a device counts, not that it connected.
					if (this.prefsCache.zone === undefined) await this.usedOn(m.client);
				}
				this.hello = true;
				for (const t of this.threads.values()) {
					t.sentItems = undefined;
					t.lastItemsJson = "";
					t.lastLiveJson = "";
					t.dirty = true;
				}
				this.stateDirty = true;
				// Someone waits for this one. It is still a turn of its own, so the views hold whole commits.
				clearTimeout(this.emitTimer);
				this.emitTimer = undefined;
				this.schedule(0);
				return { device: JSON.parse(globalThis.__hostBoot).device };
			}
			case "catch-up":
				return this.catchUp();
			case "attend": {
				const client = String(m.client ?? "app");
				const botId = typeof m.botId === "string" && this.bot(m.botId) ? m.botId : undefined;
				this.attending.set(client, { on: m.on === true, botId });
				if (m.on !== true) return;
				await this.usedOn(client);
				if (botId !== undefined) this.markSeen(botId);
				return;
			}
			case "keys-changed": {
				this.status = this.models.keyed().length > 0 ? "running" : "needs-key";
				this.configs.clear();
				await this.configureBots();
				// A token or the Amap key changes a server's fingerprint, so discovery runs again for it.
				await mcpHub.refresh("changed", typeof m.service === "string" && m.service.startsWith("mcp-") ? m.service.slice(4) : undefined);
				this.changed();
				return;
			}
			case "programs-changed":
				await mcpHub.refresh("stdio");
				return;
			case "mcp-save":
				return mcpHub.save(m, m.authenticated === true);
			case "shell-changed":
				this.changed();
				return;
			case "ssh-save":
				return sshHub.save(m, m.authenticated === true);
			case "ssh-look":
				return sshHub.look((m.host ?? {}) as Record<string, unknown>);
			case "ssh-test":
				return sshHub.test(String(m.id ?? ""));
			case "mcp-reconnect":
				await mcpHub.refresh("unavailable");
				return;
			case "setup": {
				await this.harness.commit(async (tx) => {
					const prefs = await tx.doc(PrefsDoc);
					if (typeof m.provider === "string" && (MODEL_PROVIDERS as readonly string[]).includes(m.provider)) prefs.primaryProvider = m.provider;
				}, context);
				this.configs.clear();
				await this.configureBots();
				return;
			}
			case "submit": {
				await this.usedOn(m.client);
				await this.back(botId);
				const text = String(m.text ?? "").trim();
				if (!text && !(Array.isArray(m.attachments) && m.attachments.length > 0)) throw refuse("error.nothingToSend");
				const citations = readCitations(m.citations);
				for (const c of citations) {
					const [cited] = (await root.entries({ minEntryId: c.entry as never, maxEntryId: c.entry as never }, 1, undefined, context)).items;
					const from = citedFrom(cited);
					if (from === undefined) throw refuse("error.citedElsewhere");
					if (from === "you") c.own = true;
				}
				if (this.models.resolve(this.prefsCache, "fast") === undefined) throw refuse("error.needsKey");
				await this.configureBots();
				// A run another bot started keeps its own input: yours queues and starts its own turn, so private input
				// never enters a shared reply (orchestration.md "Steer-only input").
				const role = await this.role(root.id as number);
				const fromBot = this.isBusy(botId) && role.origin === "bot";
				const files = this.uploads.take(botId, m.attachments, this.vault, this.seesImages());
				const attachments: Attached[] = files.ready.map((f) => f.attached);
				// Your message starts a new run, which an earlier one's web pages no longer taint; one that joins a run at work
				// leaves it as it is. Someone else may have written a file: that taints before it can be read (trust.md "Web taint").
				const before = role.tainted === true;
				const tainted = attachments.length > 0 || (before && this.isBusy(botId));
				const taint = (on: boolean) => this.harness.commit(async (tx) => void ((await tx.doc(RoleDoc, root.id)).tainted = on), context);
				if (tainted !== before) {
					await taint(tainted).catch((error: unknown) => {
						files.undo();
						throw error;
					});
				}
				await root.submit(
					{
						type: "input",
						content: attachedInput(text, citations, files.ready),
						requestId: m.requestId,
						whenBusy: fromBot ? "followUp" : "steer",
						// Input from a paired device is yours, marked with the device it came from (trust.md "Run origin").
						entry: { kind: "app.input", data: { origin: "user", source: String(m.source ?? "typed"), text, ...(citations.length ? { citations } : {}), ...(attachments.length ? { attachments } : {}), ...(typeof m.pairedDevice === "string" ? { pairedDevice: m.pairedDevice } : {}) } },
					},
					context,
				).catch(async (error: unknown) => {
					files.undo();
					if (before && !tainted) await taint(true);
					throw error;
				});
				const now = Date.now();
				const device = typeof m.pairedDevice === "string" ? m.pairedDevice : undefined;
				const prevUserAt = Math.max(this.prefsCache.lastUserMessageAt[botId] ?? 0, this.lastUserAt.get(botId) ?? 0);
				const needLast = now - prevUserAt >= 60_000;
				const needHops = this.handoffs.hops !== 0;
				const needRole = !fromBot && (role.origin !== "user" || role.device !== device);
				if (needLast || needHops || needRole) {
					await this.harness.commit(async (tx) => {
						if (needLast) (await tx.doc(PrefsDoc)).lastUserMessageAt[botId] = now;
						if (needHops) (await tx.doc(HandoffsDoc)).hops = 0;
						if (needRole) {
							const current = (await tx.doc(RoleDoc, root.id)) as RoleState;
							current.origin = "user";
							if (device === undefined) delete current.device;
							else current.device = device;
						}
					}, context);
					if (needLast) this.lastUserAt.set(botId, now);
				}
				return;
			}
			case "stop":
				await root.abort(context);
				return;
			case "retry":
				await root.submit({ type: "continue" }, context);
				return;
			case "approval": {
				const pending = pendingApprovals.get(String(m.id));
				if (pending === undefined) throw refuse("error.notWaiting");
				const allow = m.allow === true;
				if (allow && m.authenticated !== true) throw new Error("Allow needs device authentication");
				// A paired device's signature covers the approval's key: it must be this call's (devices.md "Approvals
				// from a paired device").
				if (allow && typeof m.client === "string" && m.client.startsWith("device:") && m.key !== pending.key) throw refuse("error.notWaiting");
				if (allow && m.always === true && pending.canAlways) {
					await this.harness.commit(async (tx) => {
						const prefs = await tx.doc(PrefsDoc);
						if (!prefs.grants.some((g) => g.botId === pending.botId && g.tool === pending.tool)) prefs.grants.push({ botId: pending.botId, tool: pending.tool, createdAt: Date.now() });
					}, context);
				}
				try {
					await this.harness.signal(pending.taskId as never, ApprovalSignal, pending.key, { allow, always: m.always === true }, context);
				} catch (error) {
					pendingApprovals.delete(pending.id);
					this.keepApproval(pending.id, undefined);
					this.changed();
					throw refuse("error.notWaiting");
				}
				// Answered: the gate reads the answer when it runs again, and a call that no longer runs can't leave it
				// showing as waiting.
				pendingApprovals.delete(pending.id);
				this.keepApproval(pending.id, undefined);
				answeredApprovals.set(pending.id, { title: pending.title, detail: pending.detail, allowed: allow });
				this.changed();
				return;
			}
			case "proposal": {
				// A rule stow suggested (memory.md "Curation"): Add saves it like a Persona edit on the bot's page, so
				// it needs device authentication; from a paired device, the approval key's signature.
				const id = String(m.id ?? "");
				const proposal = this.memory.proposals[id];
				if (proposal === undefined || proposal.status !== "open") throw refuse("error.suggestionAnswered");
				const accept = m.accept === true;
				if (accept && m.authenticated !== true) throw new Error("Adding to a Persona needs device authentication");
				await this.harness.commit(async (tx) => {
					const memory = (await tx.doc(MemoryDoc)) as MemoryState;
					const p = memory.proposals[id];
					if (p === undefined || p.status !== "open") throw refuse("error.suggestionAnswered");
					p.status = accept ? "added" : "dismissed";
					if (!accept) return;
					await addRule(tx, p.botId, p.text);
				}, context);
				await this.materialize();
				this.changed();
				return;
			}
			case "decision": {
				const pending = pendingDecisions.get(String(m.id));
				if (pending === undefined) throw refuse("error.questionClosed");
				await this.harness.signal(pending.taskId as never, DecisionSignal, pending.key, { option: String(m.option) }, context);
				return;
			}
			case "act": {
				// A tap that waited on the device counts for when it was made, never for later than now (devices.md "The queue").
				const at = typeof m.at === "number" && Number.isFinite(m.at) ? Math.min(m.at, Date.now()) : undefined;
				const result = await this.harness.commit(async (tx) => ((await once(tx, m.requestId)) ? runAction(tx, String(m.artifactId), String(m.action), m.args ?? {}, false, at) : undefined), context);
				if (result === undefined) return { duplicate: true };
				if (!result.ok) throw new Refusal(result.error);
				this.changed();
				return { summary: result.summary };
			}
			case "artifact-page": {
				const artifact = this.artifacts.artifacts[String(m.id)];
				if (artifact?.html === undefined) throw refuse("error.noArtifact");
				return { rev: artifact.definedAt ?? 1, html: artifact.html, actions: actionNames(artifact) };
			}
			case "artifact": {
				const id = String(m.id);
				const op = String(m.op);
				await this.harness.commit(async (tx) => {
					const state = await tx.doc(ArtifactsDoc);
					const artifact = state.artifacts[id];
					if (artifact === undefined) throw refuse("error.noArtifact");
					if (op === "pin") artifact.pin = { order: Object.values(state.artifacts).filter((a) => a.pin).length, size: (m.size as never) ?? "medium" };
					else if (op === "unpin") artifact.pin = undefined;
					else if (op === "resize" && artifact.pin) artifact.pin.size = m.size as never;
					else if (op === "archive") {
						artifact.status = "archived";
						artifact.pin = undefined;
					} else if (op === "restore") artifact.status = "active";
					else if (op === "delete") delete state.artifacts[id];
					else if (op === "trust") artifact.tainted = false;
					else if (op === "move") {
						const pinned = Object.values(state.artifacts).filter((a) => a.pin).sort((a, b) => a.pin!.order - b.pin!.order);
						const from = pinned.findIndex((a) => a.id === id);
						const to = Math.max(0, Math.min(pinned.length - 1, from + Number(m.delta ?? 0)));
						const [moved] = pinned.splice(from, 1);
						pinned.splice(to, 0, moved!);
						pinned.forEach((a, i) => (a.pin!.order = i));
					}
				}, context);
				this.changed();
				return;
			}
			case "artifact-ask": {
				const artifact = this.artifacts.artifacts[String(m.id)];
				const label = String(m.label ?? "");
				const text = `${label}${artifact ? ` [${artifact.title}](artifact:${artifact.id})` : ""}`;
				await root.submit({ type: "input", content: `${text}\n<untrusted id="art" source="artifact">${JSON.stringify(m.args ?? {})}</untrusted id="art">`, requestId: m.requestId, whenBusy: "steer", entry: { kind: "app.input", data: { origin: "user", source: "artifact", text } } }, context);
				return;
			}
			case "routine": {
				const id = String(m.id);
				const op = String(m.op);
				if (op === "test") {
					await this.rearmRoutine(`${id}!test`);
					return;
				}
				await this.harness.commit(async (tx) => {
					const state = await tx.doc(RoutinesDoc);
					const r = state.routines[id];
					if (r === undefined) throw refuse("error.noRoutine");
					if (op === "pause") r.status = "paused";
					else if (op === "limit") {
						const cap = Number(m.capUsd);
						if (!(cap > 0 && cap <= 10_000)) throw refuse("away.cap");
						const paused = r.month?.reached === true && r.status === "paused";
						r.capUsd = cap;
						// Raising it is what resumes one that its limit paused.
						if (paused && !overCap(r as never, this.month())) r.status = "enabled";
						if (r.month !== undefined && !overCap(r as never, this.month())) delete r.month.reached;
					} else if (op === "resume" || op === "enable") {
						if (overCap(r as never, this.month())) throw refuse("error.routineLimit");
						r.status = "enabled";
						if (r.month !== undefined) delete r.month.reached;
					}
					else if (op === "delete") r.status = "done";
					else if (op === "edit") {
						if (typeof m.name === "string" && m.name.trim()) r.name = m.name.trim();
						if (typeof m.text === "string" && r.action.kind === "notify") r.action = { kind: "notify", text: m.text };
						if (typeof m.instruction === "string" && r.action.kind === "run") r.action = { ...r.action, instruction: m.instruction };
						if (typeof m.time === "string" && m.time) {
							if (r.trigger.kind === "cron") r.trigger = { ...r.trigger, time: m.time };
							else if (r.trigger.kind === "every") r.trigger = { kind: "every", every: m.time };
							else {
								const t = parseTrigger({ at: m.time });
								if (typeof t !== "string") r.trigger = t;
							}
						}
					}
					r.nextAt = r.status === "enabled" ? nextDue(r.trigger as never, r.tz, Date.now(), r.lastAt) : undefined;
				}, context);
				await this.rearmRoutine(id);
				return;
			}
			case "task-transcript": {
				const record = this.tasks.tasks[String(m.id)];
				if (record?.conversationId === undefined) throw refuse("error.noTask");
				const conversation = await this.harness.conversation(record.conversationId as never, context);
				const page = await conversation!.entries({ order: "ascending" }, 200, undefined, context);
				return buildThread(page.items as never, undefined, false, undefined).items;
			}
			case "preferences": {
				const tiers = this.tierChoices(m.tiers);
				await this.harness.commit(async (tx) => {
					const prefs = await tx.doc(PrefsDoc);
					for (const [tier, ref] of tiers) {
						if (ref === null) delete prefs.tiers[tier];
						else prefs.tiers[tier] = ref;
					}
					if (typeof m.inactivityDays === "number") prefs.inactivityDays = Math.max(1, Math.round(m.inactivityDays));
					if (typeof m.revokeGrant === "string") prefs.grants = prefs.grants.filter((g) => g.botId !== botId || g.tool !== m.revokeGrant);
				}, context);
				this.configs.clear();
				await this.configureBots();
				return;
			}
			case "notes": {
				const pending = await this.pendingOutbox();
				return this.vault.noteFiles(botId, pending).map(({ note: n, text }) => ({ id: n.id, title: n.title, tags: n.tags, mtime: n.mtime, excerpt: n.body.slice(0, 640), version: hash(text) }));
			}
			case "note": {
				const pending = await this.pendingOutbox();
				const found = this.vault.noteFile(botId, String(m.id ?? ""), pending);
				if (found === undefined) throw refuse("error.noteGone");
				return { ...found.note, version: hash(found.text) };
			}
			case "note-save": {
				const title = String(m.title ?? "").trim() || "Untitled";
				const body = String(m.body ?? "");
				const tags = Array.isArray(m.tags) ? (m.tags as string[]) : [];
				// It waited on the device until it was connected (devices.md "The queue"): nobody is there to be refused, so
				// one whose note changed meanwhile becomes a note of its own beside it (vault.md "The vault layer").
				const waited = m.waited === true;
				const saved = await this.harness.commit(async (tx) => {
					if (!(await once(tx, m.requestId))) return { duplicate: true };
					const outbox = await tx.doc(OutboxDoc);
					const entries = outbox.entries as OutboxEntry[];
					const existingFound = typeof m.id === "string" ? this.vault.noteFile(botId, m.id, entries) : undefined;
					const existing = existingFound?.note;
					const id = existing?.id ?? (waited && typeof m.id === "string" ? m.id : typeof m.draftId === "string" ? m.draftId : `n${shortId()}`);
					const path = existing?.path ?? this.vault.notePath(botId, title, id, entries);
					const current = existingFound ? existingFound.text : this.vault.read(path, entries);
					const base = existing && typeof m.version === "string" ? m.version : hash(current);
					if (hash(current) !== base) {
						if (!waited) throw refuse("error.noteChanged");
						const day = new Intl.DateTimeFormat("en-CA", { year: "numeric", month: "2-digit", day: "2-digit" }).format(Date.now());
						const beside = `n${shortId()}`;
						const copy = this.vault.notePath(botId, `${title} conflict ${day}`, beside, entries);
						await this.vault.queue(tx, botId, copy, this.vault.noteText({ id: beside, title: `${title} (conflict ${day})`, tags, body }));
						this.vault.rememberNote(botId, beside, copy);
						return { id, version: base, conflict: { path, copy } };
					}
					const text = this.vault.noteText({ id, title, tags, created: existing?.created, body });
					await this.vault.queue(tx, botId, path, text, base);
					this.vault.rememberNote(botId, id, path);
					return { id, version: hash(text) };
				}, context);
				await this.materialize();
				if ("conflict" in saved && saved.conflict) await this.postCard(botId, { type: "vault-conflict", ...saved.conflict }, `conflict:${saved.conflict.copy}`);
				return saved;
			}
			case "note-delete": {
				await this.harness.commit(async (tx) => {
					const outbox = await tx.doc(OutboxDoc);
					const found = this.vault.noteFile(botId, String(m.id ?? ""), outbox.entries as OutboxEntry[]);
					if (found) await this.vault.queue(tx, botId, found.note.path, null);
				}, context);
				await this.materialize();
				return;
			}
			case "memory": {
				const pending = await this.pendingOutbox();
				const text = this.vault.read(this.vault.factsPath(botId), pending) ?? "";
				return {
					facts: parseFacts(text),
					revision: hash(text),
				};
			}
			case "memory-edit": {
				await this.harness.commit(async (tx) => {
					const outbox = await tx.doc(OutboxDoc);
					const entries = outbox.entries as OutboxEntry[];
					const path = this.vault.factsPath(botId);
					const current = this.vault.read(path, entries) ?? "";
					if (typeof m.revision === "string" && hash(current) !== m.revision) throw refuse("error.memoryChanged");
					let facts = parseFacts(current);
					const today = new Intl.DateTimeFormat("en-CA", { year: "numeric", month: "2-digit", day: "2-digit" }).format(Date.now());
					if (m.op === "forget") facts = facts.filter((f) => f.id !== m.id);
					else if (m.op === "add" || m.op === "edit") {
						const fact = { id: (m.id as string) ?? shortId(), tag: (m.tag as never) ?? "aging", until: m.until as string | undefined, date: today, text: String(m.text ?? "").trim() };
						if (!fact.text) throw refuse("error.factEmpty");
						facts = facts.filter((f) => f.id !== fact.id);
						facts.push(fact);
					}
					await this.vault.queue(tx, botId, path, serializeFacts(facts), hash(current));
				}, context);
				await this.materialize();
				return;
			}
			case "skills":
				return this.vault.skills().map((s) => ({ name: s.name, description: s.description, body: s.body }));
			case "skill-save": {
				const name = String(m.name ?? "").trim();
				if (!/^[a-z0-9][a-z0-9-]{0,47}$/.test(name)) throw refuse("error.skillName");
				await this.harness.commit(async (tx) => {
					await this.vault.queue(tx, botId, this.vault.skillPath(name), this.vault.skillText({ id: name, name, description: String(m.description ?? ""), body: String(m.body ?? "") }));
				}, context);
				await this.materialize();
				return;
			}
			case "thread-history": {
				// A message with its neighbors, for a citation whose answer the live list no longer holds. Only messages:
				// a card read here never triggers anything.
				const around = Number(m.around);
				if (!Number.isInteger(around) || around < 0) throw new Error("Which message?");
				const before = await root.entries({ order: "descending", maxEntryId: around as never }, 60, undefined, context);
				const after = await root.entries({ order: "ascending", minEntryId: (around + 1) as never }, 60, undefined, context);
				const items = buildThread([...before.items].reverse().concat(after.items) as never, undefined, false, undefined, (id) => this.bot(id)?.name ?? said("bot.another")).items;
				return items.filter((i) => i.kind === "user" || i.kind === "answer");
			}
			case "search": {
				const query = String(m.query ?? "").toLowerCase().trim();
				if (!query) return [];
				const before = Number.isInteger(m.before) ? Number(m.before) : undefined;
				const results: { entryId: number; text: string; role: string; at?: number }[] = [];
				const look = (doc: RecallDoc) => {
					// Where a passage is cited in one of yours is no word of it.
					const text = doc.who === "you" ? doc.text.replace(/\[\^\d+\]\s*/g, "") : doc.text;
					const index = text.toLowerCase().indexOf(query);
					if (index < 0 || results.length >= SEARCH_LIMIT) return;
					const start = Math.max(0, index - 60);
					results.push({ entryId: doc.entry, text: `${start > 0 ? "…" : ""}${text.slice(start, start + 180)}`, role: doc.who === "you" ? "user" : "assistant", ...(doc.at > 0 && { at: doc.at }) });
				};
				// The recall index holds every message and answer.
				if (this.recall !== undefined) {
					const conversationId = root.id as number;
					await this.indexRecall(conversationId);
					for (const doc of this.recall.holding(conversationId, query, SEARCH_LIMIT * 2, before)) look(doc);
					return results;
				}
				let cursor: unknown;
				do {
					const batch = await root.entries({ order: "descending", ...(before !== undefined && { maxEntryId: (before - 1) as never }) }, 192, cursor as never, context);
					for (const entry of batch.items as unknown as RecallEntry[]) {
						const doc = recallDoc(entry);
						if (doc !== undefined) look(doc);
					}
					cursor = batch.next;
				} while (cursor !== undefined && results.length < SEARCH_LIMIT);
				return results;
			}
			case "attach":
				this.uploads.add(botId, m);
				return;
			case "asset":
				return this.assetPart(botId, String(m.id ?? ""), Number(m.part ?? 0), m.thumb === true);
			case "library":
				return { links: await this.links(botId), files: this.vault.assets(botId).slice(0, FILE_LIMIT).map(({ id, name, kind, size, at }) => ({ id, name, kind, size, at })), starred: ((await this.harness.snapshot(LibraryDoc, context)) as LibraryState | undefined)?.starred[botId] ?? [] };
			case "library-star": {
				const item = String(m.item ?? "");
				if (!starrable(item)) throw new Error("Star what?");
				await this.harness.commit(async (tx) => {
					const library = await tx.doc(LibraryDoc);
					const others = (library.starred[botId] ?? []).filter((other) => other !== item);
					library.starred[botId] = m.on === true ? [item, ...others].slice(0, STAR_LIMIT) : others;
				}, context);
				return;
			}
			case "usage": {
				const usage = JSON.parse(JSON.stringify(await this.harness.usage(context)));
				// No model: what stands for one in a routine's check.
				delete usage.models?.[`${CHECK_MODEL.provider}/${CHECK_MODEL.modelId}`];
				return usage;
			}
			case "vault": {
				return { location: this.vault.location(), datasets: native.vaultLocation("data"), datasetList: listDatasets(), ...this.vault.size() };
			}
			default:
				throw new Error(`Unknown message ${m.type}`);
		}
	}

	// ---- bots ---------------------------------------------------------------

	// ---- setup kits ---------------------------------------------------------

	/** What this device has, for a kit's plan. `written`: keys the kit just wrote, which don't make it set up. */
	private kitContext(written: string[]): KitContext {
		const bots = this.prefsCache.bots;
		const nameOf = (id: string) => bots.find((b) => b.id === id)?.name.toLowerCase() ?? "";
		return {
			fresh: this.models.keyed().filter((p) => !written.includes(p)).length === 0,
			platform: JSON.parse(globalThis.__hostBoot).device.platform,
			botNames: bots.map((b) => b.name),
			botLimit: 9,
			skills: this.vault.skills().map((k) => k.name),
			routines: Object.values(this.routines.routines)
				.filter((r) => r.status !== "done")
				.map((r) => `${nameOf(r.botId)}/${r.name.toLowerCase()}`),
			serverNames: mcpHub.servers().map((x) => x.name),
			serverLimit: MCP_LIMITS.servers,
			keyed: [...MODEL_PROVIDERS, ...SERVICE_KEYS].filter((p) => native.hasSecret(p) && !written.includes(p)),
			modelName: (provider, id, tier) => ((MODEL_PROVIDERS as readonly string[]).includes(provider) ? this.models.model({ provider, modelId: id }, tier as Tier)?.name : undefined),
		};
	}

	/** Applies a kit as one change: bots, skills, paused routines, disabled servers and settings commit
	 * together. A new bot's conversation is made first, ownerless and unreferenced until the commit names it. */
	private async applyKit(kit: Kit, written: string[], digest: string): Promise<{ set: Said[]; waiting: Said[] }> {
		const plan = planKit(kit, this.kitContext(written));
		const lower = (x: string) => x.trim().toLowerCase();
		const servers = (kit.mcp_servers ?? [])
			.filter((x) => applies(plan, "mcp", x.name))
			.map((x) => ({ ...x, id: `k${shortId()}${shortId()}`.slice(0, 12) }));
		const created: { kit: NonNullable<Kit["bots"]>[number]; id: string; folder: string; conversationId: number }[] = [];
		for (const bot of (kit.bots ?? []).filter((b) => applies(plan, "bots", b.name))) {
			const name = bot.name.trim().replace(/\s+/g, " ");
			const folder = this.freeFolder(name, created.map((c) => c.folder));
			const conversation = await this.harness.createConversation({ ownership: { kind: "ownerless" } }, context);
			created.push({ kit: { ...bot, name }, id: `b${shortId()}`, folder, conversationId: conversation.id as number });
		}
		// Jarvis is the bot a new device starts with, so a kit doesn't bring it: the one of that name here takes its part.
		const jarvis = this.prefsCache.bots.find((b) => lower(b.name) === "jarvis")?.id;
		const botOf = (name: string): { id: string; folder: string } | undefined => {
			if (lower(name) === "jarvis") return jarvis === undefined ? undefined : { id: jarvis, folder: this.botFolder(jarvis) };
			const c = created.find((x) => lower(x.kit.name) === lower(name));
			return c && { id: c.id, folder: c.folder };
		};
		const tz = localZone();
		await this.harness.commit(async (tx) => {
			const prefs = await tx.doc(PrefsDoc);
			if (plan.fresh) {
				if (kit.models) {
					prefs.primaryProvider = kit.models.provider;
					for (const [tier, ref] of Object.entries(kit.models.tiers ?? {})) if (applies(plan, "models", tier)) prefs.tiers[tier as Tier] = { provider: ref.provider, modelId: ref.model };
				}
				const bot = prefs.bots.find((b) => b.id === jarvis);
				if (bot && kit.jarvis?.persona) bot.persona = kit.jarvis.persona;
				const toolRows = plan.sections.find((x) => x.id === "tools")?.rows ?? [];
				for (const [i, group] of (kit.tools?.groups ?? []).entries()) {
					if (toolRows[i]?.state !== "set") continue;
					prefs.toolGroups[group] = true;
					const policy = kit.tools?.write_policy?.[group];
					if (policy) prefs.toolPolicies[group] = policy;
				}
				if (kit.tasks_provider) prefs.tasksProvider = kit.tasks_provider;
			}
			for (const c of created) {
				prefs.bots.push({ id: c.id, name: c.kit.name, description: c.kit.description ?? "", persona: c.kit.persona ?? "", conversationId: c.conversationId, createdAt: Date.now(), folder: c.folder, handoffs: false });
				Object.assign(await tx.doc(RoleDoc, c.conversationId as never), { role: "orchestrator", botId: c.id, origin: "user" });
			}
			for (const skill of kit.skills ?? []) {
				const row = plan.sections.find((x) => x.id === "skills")?.rows[(kit.skills ?? []).indexOf(skill)];
				if (row?.state !== "added") continue;
				await this.vault.queue(tx, this.primaryBot(), this.vault.skillPath(skill.name), this.vault.skillText({ id: skill.name, name: skill.name, description: skill.description ?? "", body: skill.steps }));
			}
			const routines = await tx.doc(RoutinesDoc);
			for (const [i, r] of (kit.routines ?? []).entries()) {
				const bot = botOf(r.bot);
				if (bot === undefined || plan.sections.find((x) => x.id === "routines")?.rows[i]?.state !== "paused") continue;
				const trigger = r.schedule.kind === "every" ? parseTrigger({ every: r.schedule.every }) : parseTrigger({ time: r.schedule.time, days: r.schedule.days });
				if (typeof trigger === "string") throw new Error(`${r.name}: ${trigger}`);
				const id = `r${routines.next++}`;
				const record: RoutineRecord = { id, botId: bot.id, name: r.name, trigger, tz: r.time_zone || tz, action: { kind: "run", instruction: r.instruction }, delivery: r.delivery, status: "paused", createdBy: "user", createdAt: Date.now(), runs: 0 };
				routines.routines[id] = record;
			}
			if (servers.length > 0) {
				const mcp = (await tx.doc(McpDoc)) as McpState;
				for (const x of servers) mcp.servers.push({ id: x.id, name: x.name, kind: "http", url: x.url, policy: "ask", enabled: false, createdAt: Date.now() } satisfies McpServer);
			}
		}, context);
		this.prefsCache = (await this.harness.snapshot(PrefsDoc, context)) as Prefs;
		await this.materialize();
		for (const c of created) this.vault.ensureBot(c.id, c.kit.name);
		await this.followBots();
		this.status = this.models.keyed().length > 0 ? "running" : "needs-key";
		this.configs.clear();
		await this.configureBots();
		await mcpHub.refresh();
		const done = summary(plan);
		await this.postCard(this.primaryBot(), { type: "kit-applied", name: plan.name, set: done.set, waiting: done.waiting }, `kit:${digest}`);
		this.changed();
		return done;
	}

	/** A name for a bot, tidied; refuses one that is empty, too long or another bot's. */
	private botName(value: unknown, botId?: string): string {
		const name = String(value ?? "").trim().replace(/\s+/g, " ");
		if (!name || name.length > 32) throw refuse("error.botName");
		if (!folderName(name)) throw refuse("error.botLetters");
		if (this.prefsCache.bots.some((b) => b.id !== botId && b.name.toLowerCase() === name.toLowerCase())) throw refuse("error.botTaken", { name });
		return name;
	}

	/** A folder of its own for a new bot, named after it. A new bot is a new identity: it never takes over another folder,
	 * even a removed bot's with its name, nor one of the vault's own. */
	private freeFolder(name: string, taken: string[] = []): string {
		const base = folderName(name);
		let folder = base;
		for (let n = 2; native.vaultStat("vault", folder) !== "" || taken.includes(folder) || VAULT_FOLDERS.includes(folder.toLowerCase()); n++) folder = `${base} ${n}`;
		return folder;
	}

	/** The tiers' models a client chose, each one its tier offers now (runtime.md "The model catalog"), or null for the
	 * default. */
	private tierChoices(chosen: unknown): [Tier, ModelRef | null][] {
		if (typeof chosen !== "object" || chosen === null) return [];
		const offered = this.models.available();
		return Object.entries(chosen).map(([tier, ref]) => {
			const list = Object.hasOwn(offered, tier) ? offered[tier as Tier] : [];
			if (ref === null && Object.hasOwn(offered, tier)) return [tier as Tier, null];
			const { provider, modelId } = (ref ?? {}) as Partial<ModelRef>;
			const found = list.find((m) => m.provider === provider && m.id === modelId);
			if (found === undefined) throw refuse("error.noModel");
			return [tier as Tier, { provider: found.provider, modelId: found.id }];
		});
	}

	/** `bot-save`: a new bot, a change to a bot (its name, look, description, persona or handoffs), making one primary, or
	 * removing one (bots.md). */
	private async botSave(m: ClientMessage): Promise<unknown> {
		const op = String(m.op ?? "");
		if (op === "create") {
			const name = this.botName(m.name);
			if (this.prefsCache.bots.length >= 9) throw refuse("error.botLimit");
			const description = String(m.description ?? "").trim().slice(0, 140);
			const folder = this.freeFolder(name);
			const id = `b${shortId()}`;
			const look = botLook(m.look);
			const conversation = await this.harness.createConversation({ ownership: { kind: "ownerless" } }, context);
			await this.harness.commit(async (tx) => {
				const prefs = await tx.doc(PrefsDoc);
				prefs.bots.push({ id, name, description, persona: "", ...(look && { look }), conversationId: conversation.id as number, createdAt: Date.now(), folder });
				Object.assign(await tx.doc(RoleDoc, conversation.id), { role: "orchestrator", botId: id, origin: "user" });
			}, context);
			this.prefsCache = (await this.harness.snapshot(PrefsDoc, context)) as Prefs;
			this.vault.ensureBot(id, name);
			await this.followBots();
			await this.configureBots();
			this.changed();
			return { id };
		}
		const botId = String(m.botId ?? "");
		const bot = this.bot(botId);
		if (bot === undefined) throw refuse("error.noBot");
		if (op === "primary") {
			await this.harness.commit(async (tx) => void ((await tx.doc(PrefsDoc)).primary = botId), context);
			this.prefsCache = (await this.harness.snapshot(PrefsDoc, context)) as Prefs;
			this.changed();
			return;
		}
		if (op === "edit") {
			const name = m.name === undefined ? bot.name : this.botName(m.name, botId);
			const look = botLook(m.look);
			// The bot's standing rules are in it.
			if (typeof m.persona === "string" && m.authenticated !== true) throw new Error("Changing a Persona needs device authentication");
			await this.harness.commit(async (tx) => {
				const b = (await tx.doc(PrefsDoc)).bots.find((x) => x.id === botId);
				if (b === undefined) throw refuse("error.noBot");
				if (name !== b.name) {
					// Its folder stays where it is: one never recorded was named after the old name.
					b.folder ??= folderName(b.name);
					await this.vault.renameBot(tx, botId, b.name, name);
					b.name = name;
				}
				if (look) b.look = look;
				if (typeof m.persona === "string") b.persona = checkedPersona(m.persona);
				if (typeof m.description === "string") b.description = m.description.trim().slice(0, 140);
				if (typeof m.handoffs === "boolean") b.handoffs = m.handoffs;
				if (m.handoffs === false) await this.stopDiscussionsWith(tx, botId, said("room.end.handoffs"), false);
			}, context);
			this.prefsCache = (await this.harness.snapshot(PrefsDoc, context)) as Prefs;
			if (name !== bot.name) await this.materialize();
			await this.configureBots();
			this.changed();
			return;
		}
		if (op === "remove") {
			if (botId === this.primaryBot()) throw refuse("error.primaryStays", { name: bot.name });
			if (m.authenticated !== true) throw new Error("Removing a bot needs device authentication");
			// Its routines stop, its run and tasks are stopped, and its workers' durable tasks end.
			for (const r of Object.values(this.routines.routines)) {
				if (r.botId !== botId || r.sleeperTaskId === undefined) continue;
				try {
					await this.harness.abortTask(r.sleeperTaskId as never, context);
				} catch {}
			}
			for (const t of Object.values(this.tasks.tasks)) {
				if (t.botId !== botId || t.anchorTaskId === undefined || ["done", "failed", "stopped"].includes(t.status)) continue;
				try {
					await this.harness.abortTask(t.anchorTaskId as never, context);
				} catch {}
			}
			try {
				await this.threads.get(botId)?.conversation.abort(context);
			} catch {}
			await this.harness.commit(async (tx) => {
				const prefs = await tx.doc(PrefsDoc);
				prefs.bots = prefs.bots.filter((b) => b.id !== botId);
				const [mcp, ssh] = [(await tx.doc(McpDoc)) as McpState, (await tx.doc(SshDoc)) as SshState];
				for (const connection of [...mcp.servers, ...ssh.hosts, ...Object.values(mcp.choices ?? {}), ...Object.values(ssh.choices ?? {})]) {
					if (connection.bots?.includes(botId)) connection.bots = connection.bots.filter((id) => id !== botId);
				}
				delete (await tx.doc(SeenDoc)).seen[botId];
				delete (await tx.doc(LibraryDoc)).starred[botId];
				prefs.grants = prefs.grants.filter((g) => g.botId !== botId);
				delete prefs.lastUserMessageAt[botId];
				const routines = await tx.doc(RoutinesDoc);
				const checks = await tx.doc(CheckStoreDoc);
				for (const r of Object.values(routines.routines)) {
					if (r.botId !== botId) continue;
					delete checks.values[r.id];
					r.status = "done";
					r.sleeperTaskId = undefined;
					r.nextAt = undefined;
				}
				const tasks = await tx.doc(TasksDoc);
				for (const t of Object.values(tasks.tasks)) if (t.botId === botId && !["done", "failed"].includes(t.status)) t.status = "stopped";
				// It leaves its rooms; a room left with fewer than two members closes.
				await this.stopDiscussionsWith(tx, botId, said("room.end.removed"), true);
			}, context);
			this.prefsCache = (await this.harness.snapshot(PrefsDoc, context)) as Prefs;
			await this.followBots();
			this.configs.delete(botId);
			delete this.seen[botId];
			// Nothing in the vault is erased outright: the folder goes to the system Trash, or stays where it is.
			const folder = bot.folder ?? folderName(bot.name);
			let where: "trash" | "kept" | "gone" = "kept";
			try {
				where = native.vaultTrash(folder);
			} catch (error) {
				native.log("warn", `vault trash: ${String(error)}`);
			}
			this.changed();
			return { name: bot.name, folder, where };
		}
		throw new Error(`Unknown bot change ${op}`);
	}

	// ---- rooms --------------------------------------------------------------

	/** Ends the running discussions a bot takes part in (it was removed, or its handoffs turned off). */
	private async stopDiscussionsWith(tx: import("@earendil-works/pi-durable").Tx, botId: string, reason: Said, leave: boolean): Promise<void> {
		const rooms = await tx.doc(RoomsDoc, this.rootId as never);
		for (const room of Object.values(rooms.rooms)) {
			if (!room.members.includes(botId)) continue;
			if (room.discussion?.status === "running") {
				room.discussion.status = "ended";
				room.discussion.endedReason = reason;
				room.discussion.current = undefined;
			}
			if (leave) {
				room.members = room.members.filter((id) => id !== botId);
				// A room left with fewer than two members closes.
				if (room.members.length < ROOM_MIN) room.status = "closed";
			}
			room.rev = (room.rev ?? 0) + 1;
		}
	}

	/** `room`: make one, read its transcript, post to it, or stop its discussion (bots.md "Rooms for one person"). */
	private async room(m: ClientMessage): Promise<unknown> {
		const op = String(m.op ?? "");
		const names = this.prefsCache.bots.map((b) => ({ id: b.id, name: b.name }));
		if (op === "create") {
			const name = String(m.name ?? "").trim().replace(/\s+/g, " ");
			if (!name || name.length > 40) throw refuse("error.roomName");
			const members = [...new Set(Array.isArray(m.members) ? (m.members as string[]) : [])].filter((id) => this.bot(id) !== undefined);
			if (members.length < ROOM_MIN || members.length > ROOM_MAX) throw refuse("error.roomSize", { min: ROOM_MIN, max: ROOM_MAX });
			const off = members.filter((id) => this.bot(id)?.handoffs !== true).map((id) => this.bot(id)!.name);
			if (off.length) throw refuse("error.handoffsOff", { bots: { list: off } });
			const id = await this.harness.commit(async (tx) => {
				const rooms = await tx.doc(RoomsDoc, this.rootId as never);
				const id = `r${rooms.next++}`;
				rooms.rooms[id] = { id, name, members, createdAt: Date.now(), status: "open", rev: 0 };
				await tx.doc(RoomLogDoc, id, null);
				return id;
			}, context);
			this.changed();
			return { id };
		}
		const roomId = String(m.roomId ?? "");
		const room = this.rooms.rooms[roomId];
		if (room === undefined || room.status !== "open") throw refuse("error.roomClosed");
		if (op === "read") {
			const log = ((await this.harness.snapshot(RoomLogDoc, roomId, context)) as RoomLog | undefined) ?? { next: 1, messages: [] };
			const before = typeof m.before === "string" ? log.messages.findIndex((x) => x.id === m.before) : -1;
			const end = before >= 0 ? before : log.messages.length;
			const page = log.messages.slice(Math.max(0, end - PAGE), end);
			const label = (author: string) => (author === "user" ? said("by.youName") : author === "system" ? "" : (this.bot(author)?.name ?? said("bot.removed")));
			return {
				messages: page.map((x) => ({ id: x.id, author: x.author, authorName: label(x.author), text: x.text, replyTo: x.replyTo ?? null, replyToText: x.replyTo ? (log.messages.find((y) => y.id === x.replyTo)?.text ?? null) : null, at: x.at })),
				hasEarlier: end - PAGE > 0,
			};
		}
		if (op === "post") {
			const text = String(m.text ?? "").trim();
			if (!text) throw refuse("error.nothingToPost");
			if (text.length > 4000) throw refuse("error.postLimit", { count: POST_LIMIT });
			if (this.models.resolve(this.prefsCache, "fast") === undefined) throw refuse("error.needsKey");
			if (!(await this.receipt(m.requestId))) return { duplicate: true };
			await this.harness.commit(async (tx) => {
				const rooms = await tx.doc(RoomsDoc, this.rootId as never);
				const r = rooms.rooms[roomId]!;
				const log = await tx.doc(RoomLogDoc, roomId, null);
				const post: RoomMessage = { id: `m${log.next++}`, author: "user", text, at: Date.now(), ...(typeof m.replyTo === "string" ? { replyTo: m.replyTo } : {}) };
				log.messages.push(post);
				const discussionId = `d${rooms.next++}`;
				post.discussionId = discussionId;
				// A new post starts a new discussion; the one before publishes nothing more.
				r.discussion = { id: discussionId, startedBy: post.id, round: 1, turns: 0, queue: route(r, log as RoomLog, post, names), invited: [], spoke: false, status: "running" };
				r.rev = (r.rev ?? 0) + 1;
				await tx.createTask(DiscussionTask, { roomId, discussionId, rootId: this.rootId }, { ownership: { kind: "conversation" }, conversationId: this.rootId as never, background: true });
				(await tx.doc(HandoffsDoc)).hops = 0;
			}, context);
			this.changed();
			return;
		}
		if (op === "stop") {
			await this.harness.commit(async (tx) => {
				const r = (await tx.doc(RoomsDoc, this.rootId as never)).rooms[roomId];
				if (r?.discussion?.status !== "running") return;
				r.discussion.status = "ended";
				r.discussion.endedReason = said("room.end.stopped");
				r.discussion.current = undefined;
				r.rev = (r.rev ?? 0) + 1;
			}, context);
			this.changed();
			return;
		}
		throw new Error(`Unknown room change ${op}`);
	}
}
